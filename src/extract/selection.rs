//! Constrained fact choice (design §24.3): every candidate fact is emitted or not. Without a binding
//! constraint a fact is emitted exactly when its inclusion probability exceeds the threshold, the
//! per-fact Bayes decision; within a constrained component the feasible set maximising
//! Σ (probability − threshold) is chosen.
use std::collections::BTreeMap;
use dre_relations::factor_constraints::{ComponentReport,ComponentStatus,SolverLimits};
use super::{ExtractError,terminal::Inventory};

pub(super) struct Selection {
    pub chosen:Vec<bool>,
    /// Legal facts above the threshold left out by a hard constraint, linking or the duplicate rule.
    pub repaired:Vec<bool>,
    /// Components over fact indices (`ComponentReport::slots` holds facts here).
    pub components:Vec<ComponentReport>,
}

/// `keys[i]` are fact i's entity keys: facts sharing a key form one component, which conservatively
/// holds every possible ontology interaction. `feasible` checks a complete chosen set of facts;
/// every rule only forbids, so a subset of a feasible set is feasible.
pub(super) fn select<F>(inventory:&Inventory,threshold:f32,legal:&[bool],keys:&[Vec<usize>],limits:SolverLimits,mut feasible:F)
    ->Result<Selection,ExtractError>
where F:FnMut(&[usize])->Result<bool,ExtractError> {
    let n=inventory.facts.len();
    if legal.len()!=n||keys.len()!=n||!threshold.is_finite()||inventory.facts.iter().any(|fact|!fact.score.is_finite()) {
        return Err(ExtractError::Output("candidate selection shape, threshold or nonfinite score".into()));
    }
    let gain=|i:usize|f64::from(inventory.facts[i].score)-f64::from(threshold);
    let raw_key=|i:usize|{let fact=&inventory.facts[i];(fact.subject,fact.relation,fact.object)};
    // Only legal facts above the threshold can raise the objective; most valuable first.
    let mut eligible=(0..n).filter(|&i|legal[i]&&gain(i)>0.0).collect::<Vec<_>>();
    eligible.sort_by(|&a,&b|gain(b).total_cmp(&gain(a)).then_with(||raw_key(a).cmp(&raw_key(b))));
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
        return Ok(Selection{chosen,repaired:vec![false;n],components});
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
    let repaired=(0..n).map(|i|legal[i]&&gain(i)>0.0&&!chosen[i]).collect();
    Ok(Selection{chosen,repaired,components})
}
