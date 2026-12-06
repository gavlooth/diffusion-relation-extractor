//! Constrained fact choice: the exact expected-F1 output of the pooled final samples
//! (`decision`, GFM), kept whole when the document's hard rules accept it. Otherwise the best
//! feasible subset of that output under the same law: for every size j the subset of size j
//! maximising Σ f_ij (E[F1] = 2 Σ_{i∈S} f_{i,|S|}), with feasible subsets per component and
//! components combined exactly by size; the best size wins. Components join facts sharing an
//! entity key and hold every interaction of the rules. Proposed entities share one component:
//! removing a fact can change the induced clusters and invalidate an otherwise feasible subset.
use std::collections::BTreeMap;
use dre_relations::factor_constraints::{ComponentReport,ComponentStatus,SolverLimits};
use super::{ExtractError,decision::{Decision,SizeJoint,decide}};

pub(super) struct Selection {
    pub chosen:Vec<bool>,
    /// The unconstrained expected-F1 output and its expected F1.
    pub decided:Vec<bool>,
    pub decision:Decision,
    /// Facts of the decided output left out by a hard rule or linking.
    pub repaired:Vec<bool>,
    /// Components over fact indices (`ComponentReport::slots` holds facts here).
    pub components:Vec<ComponentReport>,
}

/// `law` is the pooled samples' size joint over the `legal.len()` facts; `keys[i]` are fact i's
/// entity keys; `feasible` checks a complete chosen set of facts.
pub(super) fn select<F>(law:&SizeJoint,legal:&[bool],keys:&[Vec<usize>],limits:SolverLimits,mut feasible:F)
    ->Result<Selection,ExtractError>
where F:FnMut(&[usize])->Result<bool,ExtractError> {
    let n=legal.len();
    if law.joint.len()!=n||keys.len()!=n||!law.empty.is_finite()||law.joint.iter().flatten().any(|p|!p.is_finite()||*p<0.0) {
        return Err(ExtractError::Output("candidate selection shape or nonfinite size joint".into()));
    }
    let decision=decide(law,legal);
    let mut decided=vec![false;n];
    for &i in &decision.chosen {decided[i]=true;}
    if feasible(&decision.chosen)? {
        let components=components(&decision.chosen,keys).into_iter()
            .map(|slots|ComponentReport{slots,status:ComponentStatus::Exact,assignments:1}).collect();
        return Ok(Selection{chosen:decided.clone(),decided,decision,repaired:vec![false;n],components});
    }
    // Feasible families per component: every feasible subset when the component is small enough,
    // else the subsets of one greedily grown feasible set (added in order of f at the decided size).
    let size=decision.chosen.len();
    let ranks=law.tie_ranks();
    let mut reports=Vec::new();let mut families=Vec::new();let mut remaining=limits.max_total_assignments;
    for mut facts in components(&decision.chosen,keys) {
        facts.sort_by(|&a,&b|law.column(b,size).total_cmp(&law.column(a,size)).then(ranks[a].cmp(&ranks[b])));
        let count=u32::try_from(facts.len()).ok().and_then(|len|1usize.checked_shl(len));
        // Simplification X05 (operational limit): when exact subset enumeration exceeds solver budgets, only prefixes of one greedy feasible set are searched; reports mark this fallback, so constrained expected-F1 optimality is no longer guaranteed.
        let exact=if facts.len()<=limits.max_component_slots {count.filter(|&count|count<=limits.max_assignments&&count<=remaining)} else {None};
        let mut assignments=0;let mut family=Vec::new();
        let status=if let Some(count)=exact {
            remaining-=count;
            for code in 0..count {
                let members=facts.iter().enumerate().filter(|(bit,_)|code>>bit&1==1).map(|(_,&i)|i).collect::<Vec<_>>();
                assignments+=1;
                if feasible(&members)? {family.push(members);}
            }
            ComponentStatus::Exact
        } else {
            let budget=limits.max_assignments.min(remaining);
            let mut grown=Vec::new();
            for &i in &facts {
                if assignments>=budget {break;}
                grown.push(i);assignments+=1;
                if !feasible(&grown)? {grown.pop();}
            }
            remaining-=assignments;
            // Only tested feasible prefixes compete. Other subsets can have different clusters.
            family.extend((0..=grown.len()).map(|length|grown[..length].to_vec()));
            ComponentStatus::FallbackSizeLimit
        };
        reports.push(ComponentReport{slots:facts,status,assignments});
        families.push(family);
    }
    let mut best=(law.empty,Vec::new());
    for target in 1..=size {
        if let Some((value,members))=best_by_size(law,&families,target,&ranks) {
            let value=2.0*value;
            if value>best.0 {best=(value,members);}
        }
    }
    let mut chosen=vec![false;n];
    for &i in &best.1 {chosen[i]=true;}
    if !feasible(&best.1)? {return Err(ExtractError::Output("candidate projection violated a mandatory hard rule".into()));}
    let repaired=(0..n).map(|i|decided[i]&&!chosen[i]).collect();
    Ok(Selection{chosen,decided,decision,repaired,components:reports})
}

/// Facts grouped by shared entity keys (union–find), each group in ascending order.
fn components(facts:&[usize],keys:&[Vec<usize>])->Vec<Vec<usize>> {
    let mut parent:BTreeMap<usize,usize>=facts.iter().map(|&i|(i,i)).collect();
    fn root(parent:&mut BTreeMap<usize,usize>,mut i:usize)->usize {while parent[&i]!=i {let up=parent[&parent[&i]];parent.insert(i,up);i=up;}i}
    let mut by_key=BTreeMap::new();
    for &i in facts {for &key in &keys[i] {
        match by_key.get(&key) {Some(&other)=>{let a=root(&mut parent,i);let b=root(&mut parent,other);parent.insert(b,a);},None=>{by_key.insert(key,i);}}
    }}
    let mut grouped=BTreeMap::<usize,Vec<usize>>::new();
    for &i in facts {let key=root(&mut parent,i);grouped.entry(key).or_default().push(i);}
    grouped.into_values().collect()
}

/// The largest Σ_{i∈S} f_{i,target} over unions S of one feasible subset per component with
/// |S| = target (a knapsack over components by size), with its members.
fn best_by_size(law:&SizeJoint,families:&[Vec<Vec<usize>>],target:usize,ranks:&[usize])->Option<(f64,Vec<usize>)> {
    // table[t] = best (value, members) of total size t over the components seen so far.
    let mut table:Vec<Option<(f64,Vec<usize>)>>=vec![None;target+1];
    table[0]=Some((0.0,Vec::new()));
    for family in families {
        let mut next:Vec<Option<(f64,Vec<usize>)>>=vec![None;target+1];
        for (total,entry) in table.iter().enumerate() {
            let Some((value,members))=entry else {continue};
            for subset in family {
                let size=total+subset.len();
                if size>target {continue;}
                let gain=value+subset.iter().map(|&i|law.column(i,target)).sum::<f64>();
                if next[size].as_ref().is_some_and(|(old,_)|gain<*old) {continue;}
                let mut joined=members.clone();joined.extend(subset);
                joined.sort_unstable_by_key(|&i|ranks[i]);
                if next[size].as_ref().is_none_or(|(old,existing)|gain>*old
                    ||joined.iter().map(|&i|ranks[i]).cmp(existing.iter().map(|&i|ranks[i])).is_lt()) {
                    next[size]=Some((gain,joined));
                }
            }
        }
        table=next;
    }
    table.swap_remove(target).map(|(value,mut members)|{members.sort_unstable();(value,members)})
}

#[cfg(test)]
#[path="selection_tests.rs"]
mod tests;
