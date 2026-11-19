//! Constrained fact choice (design §24.3): the legal candidates in order of inclusion probability
//! (raw fact identity on ties), the top k with the k that maximises expected F1 (`decision`).
//! Without a binding constraint the output is exactly that top k. Within a constrained component
//! the feasible subset of its top-k facts maximising Σ (probability − F*/2) is chosen, F* the
//! expected F1 of the top k: F*/2 is the inclusion probability at which adding a fact leaves the
//! ratio 2 Σ p / (|S| + E[C]) unchanged.
use std::collections::BTreeMap;
use dre_relations::factor_constraints::{ComponentReport,ComponentStatus,SolverLimits};
use super::{ExtractError,decision::{Decision,decide},terminal::Inventory};

pub(super) struct Selection {
    pub chosen:Vec<bool>,
    /// The expected-F1 top k (before constraints), and its size and expected F1.
    pub decided:Vec<bool>,
    pub decision:Decision,
    /// Facts of the top k left out by a hard constraint, linking or the duplicate rule.
    pub repaired:Vec<bool>,
    /// Components over fact indices (`ComponentReport::slots` holds facts here).
    pub components:Vec<ComponentReport>,
}

/// `count_law` is the trajectory-mean P(C = c); each fact carries its P(g ∈ X, C = c).
/// `keys[i]` are fact i's entity keys: facts sharing a key form one component, which conservatively
/// holds every possible ontology interaction. `feasible` checks a complete chosen set of facts;
/// every rule only forbids, so a subset of a feasible set is feasible.
pub(super) fn select<F>(inventory:&Inventory,count_law:&[f64],legal:&[bool],keys:&[Vec<usize>],limits:SolverLimits,mut feasible:F)
    ->Result<Selection,ExtractError>
where F:FnMut(&[usize])->Result<bool,ExtractError> {
    let n=inventory.facts.len();
    if legal.len()!=n||keys.len()!=n||count_law.iter().any(|p|!p.is_finite()||*p<0.0)
        ||inventory.facts.iter().any(|fact|!fact.score.is_finite()||fact.count_joint.iter().any(|p|!p.is_finite()||*p<0.0)) {
        return Err(ExtractError::Output("candidate selection shape, count law or nonfinite score".into()));
    }
    let raw_key=|i:usize|{let fact=&inventory.facts[i];(fact.subject,fact.relation,fact.object)};
    let mut eligible=(0..n).filter(|&i|legal[i]).collect::<Vec<_>>();
    eligible.sort_by(|&a,&b|inventory.facts[b].score.total_cmp(&inventory.facts[a].score).then_with(||raw_key(a).cmp(&raw_key(b))));
    let decision=decide(count_law,&eligible.iter().map(|&i|&*inventory.facts[i].count_joint).collect::<Vec<_>>());
    eligible.truncate(decision.size);
    let mut decided=vec![false;n];
    for &i in &eligible {decided[i]=true;}
    let gain=|i:usize|f64::from(inventory.facts[i].score)-decision.expected_f1/2.0;
    let mut parent:Vec<_>=(0..n).collect();
    fn root(parent:&mut [usize],mut i:usize)->usize{while parent[i]!=i{parent[i]=parent[parent[i]];i=parent[i];}i}
    let mut by_key=BTreeMap::new();
    for &i in &eligible {for &key in &keys[i] {
        match by_key.get(&key) {Some(&other)=>{let a=root(&mut parent,i);let b=root(&mut parent,other);parent[b]=a;},None=>{by_key.insert(key,i);}}
    }}
    let mut grouped=BTreeMap::<usize,Vec<usize>>::new();
    for &i in &eligible {let key=root(&mut parent,i);grouped.entry(key).or_default().push(i);}
    let mut selected=Vec::with_capacity(eligible.len());
    let mut valid=|chosen:&[bool]|->Result<bool,ExtractError>{
        selected.clear();selected.extend((0..n).filter(|&i|chosen[i]));feasible(&selected)
    };
    // A feasible independent decision is also the exact document optimum, irrespective of
    // component size; this avoids incremental neural pair work for a conflict-free document.
    let mut chosen=vec![false;n];
    for &i in &eligible {chosen[i]=true;}
    if valid(&chosen)? {
        let components=grouped.into_values().map(|slots|ComponentReport{slots,status:ComponentStatus::Exact,assignments:1}).collect();
        return Ok(Selection{chosen,decided,decision,repaired:vec![false;n],components});
    }
    chosen.fill(false);
    let mut components=Vec::new();let mut remaining=limits.max_total_assignments;
    for facts in grouped.into_values() {
        let count=u32::try_from(facts.len()).ok().and_then(|len|1usize.checked_shl(len));
        let exact=if facts.len()<=limits.max_component_slots {count.filter(|&count|count<=limits.max_assignments&&count<=remaining)}else{None};
        let mut assignments=0;
        let status=if let Some(count)=exact {
            remaining-=count;
            // Ties keep the smaller set of raw facts in key order; the empty set scores zero.
            let (mut best,mut best_facts)=(0.0,Vec::new());
            for code in 0..count {
                let members=facts.iter().enumerate().filter(|(bit,_)|code>>bit&1==1).map(|(_,&i)|i).collect::<Vec<_>>();
                let score=members.iter().map(|&i|gain(i)).sum::<f64>();
                let mut keys=members.iter().map(|&i|raw_key(i)).collect::<Vec<_>>();keys.sort();
                let mut best_keys=best_facts.iter().map(|&i|raw_key(i)).collect::<Vec<_>>();best_keys.sort();
                assignments+=1;
                if !(score>best||(score==best&&keys<best_keys)) {continue;}
                for &i in &members {chosen[i]=true;}
                if valid(&chosen)? {best=score;best_facts=members.clone();}
                for &i in &members {chosen[i]=false;}
            }
            for i in best_facts {chosen[i]=true;}
            ComponentStatus::Exact
        }else{
            // Add facts in order of value while the set stays feasible; limits never masquerade
            // as exact decoding.
            let budget=limits.max_assignments.min(remaining);
            for &i in &facts {
                if assignments>=budget {break;}
                chosen[i]=true;assignments+=1;
                if !valid(&chosen)? {chosen[i]=false;}
            }
            remaining-=assignments;
            ComponentStatus::FallbackSizeLimit
        };
        components.push(ComponentReport{slots:facts,status,assignments});
    }
    if !valid(&chosen)?{return Err(ExtractError::Output("candidate projection violated a mandatory hard rule".into()));}
    let repaired=(0..n).map(|i|decided[i]&&!chosen[i]).collect();
    Ok(Selection{chosen,decided,decision,repaired,components})
}
