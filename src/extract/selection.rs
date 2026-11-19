//! Circuit log-odds choices: one retained candidate or EMPTY per slot.
use std::collections::BTreeMap;
use dre_relations::factor_constraints::{ComponentReport,ComponentStatus,SolverLimits};
use super::{ExtractError,terminal::Inventory};

pub(super) struct Selection {
    pub chosen:Vec<Option<usize>>,
    pub repaired:Vec<bool>,
    pub components:Vec<ComponentReport>,
    pub duplicate_removed:u64,
}

fn duplicate_removals(inventory:&Inventory,empty:&[f32],legal:&[bool],chosen:&[Option<usize>],duplicates:&[(usize,usize)])->u64{
    let mut selected=vec![false;inventory.facts.len()];
    let mut raw=std::collections::BTreeSet::new();
    for &index in chosen.iter().flatten(){
        selected[index]=true;let fact=&inventory.facts[index];
        raw.insert((fact.subject,fact.relation,fact.object));
    }
    let mut removed=vec![false;chosen.len()];
    let mut mark=|index:usize|{
        let fact=&inventory.facts[index];
        if legal[index]&&chosen[fact.query].is_none()&&fact.score>empty[fact.query]{removed[fact.query]=true;}
    };
    for (index,fact) in inventory.facts.iter().enumerate(){
        if !selected[index]&&raw.contains(&(fact.subject,fact.relation,fact.object)){mark(index);}
    }
    for &(a,b) in duplicates{
        if selected[a]{mark(b);}if selected[b]{mark(a);}
    }
    removed.into_iter().filter(|&value|value).count() as u64
}

/// Entity-sharing components conservatively include every possible ontology interaction.
/// Only concrete duplicate edges forbid coexistence; component connectivity is not a ban.
pub(super) fn select<F>(inventory:&Inventory,empty:&[f32],legal:&[bool],
    keys:&[Vec<usize>],duplicates:&[(usize,usize)],limits:SolverLimits,mut feasible:F)
    ->Result<Selection,ExtractError>
where F:FnMut(&[usize])->Result<bool,ExtractError> {
    // An EMPTY at -∞ is exact: EMPTY is structurally impossible for that slot. NaN (a missing
    // EMPTY record) and +∞ are not scores; retained facts are finite.
    let q=empty.len();let n=inventory.facts.len();
    if legal.len()!=n||keys.len()!=n||empty.iter().any(|score|score.is_nan()||*score==f32::INFINITY)
        ||inventory.facts.iter().any(|fact|fact.query>=q||!fact.score.is_finite()) {
        return Err(ExtractError::Output("candidate selection shape, missing EMPTY or nonfinite score".into()));
    }
    // A repeated fact is one event, never independent evidence. Keep the legal
    // slot with greatest odds against its own EMPTY and preserve that slot's logP.
    let mut winners=BTreeMap::new();
    for (index,fact) in inventory.facts.iter().enumerate().filter(|(index,_)|legal[*index]) {
        let key=(fact.subject,fact.relation,fact.object);
        let gain=f64::from(fact.score)-f64::from(empty[fact.query]);
        let replace=winners.get(&key).is_none_or(|&previous: &usize|{
            let other=&inventory.facts[previous];
            let other_gain=f64::from(other.score)-f64::from(empty[other.query]);
            gain>other_gain||(gain==other_gain&&(fact.query,index)<(other.query,previous))
        });
        if replace{winners.insert(key,index);}
    }
    let mut eligible=vec![false;n];
    for index in winners.into_values(){eligible[index]=true;}
    let original_legal=legal;
    let legal=eligible;
    let mut domains=vec![Vec::new();q];
    for (i,fact) in inventory.facts.iter().enumerate(){if legal[i]{domains[fact.query].push(i);}}
    let raw_key=|index:Option<usize>|index.map(|i|{let fact=&inventory.facts[i];(fact.subject,fact.relation,fact.object)});
    for domain in &mut domains {domain.sort_by(|&a,&b|inventory.facts[b].score.total_cmp(&inventory.facts[a].score)
        .then_with(||raw_key(Some(a)).cmp(&raw_key(Some(b)))));}
    let mut parent:Vec<_>=(0..q).collect();
    fn root(parent:&mut [usize],mut i:usize)->usize{while parent[i]!=i{parent[i]=parent[parent[i]];i=parent[i];}i}
    let mut by_key=BTreeMap::new();
    for (i,fact) in inventory.facts.iter().enumerate().filter(|(i,_)|legal[*i]) {
        for &key in &keys[i] {if let Some(&other)=by_key.get(&key){let a=root(&mut parent,fact.query);let b=root(&mut parent,other);parent[b]=a;}else{by_key.insert(key,fact.query);}}
    }
    for &(a,b) in duplicates {let a=root(&mut parent,inventory.facts[a].query);let b=root(&mut parent,inventory.facts[b].query);parent[b]=a;}
    let mut grouped=BTreeMap::<usize,Vec<usize>>::new();
    for owner in 0..q {let key=root(&mut parent,owner);grouped.entry(key).or_default().push(owner);}
    let mut chosen=vec![None;q];let mut components=Vec::new();let mut remaining=limits.max_total_assignments;
    let mut selected=Vec::with_capacity(q);let mut active=vec![false;if duplicates.is_empty(){0}else{n}];
    let mut valid=|choices:&[Option<usize>]|->Result<bool,ExtractError>{
        selected.clear();active.fill(false);
        for index in choices.iter().flatten(){selected.push(*index);if !active.is_empty(){active[*index]=true;}}
        if duplicates.iter().any(|&(a,b)|active[a]&&active[b]){return Ok(false);}
        feasible(&selected)
    };
    // A feasible independent maximizer is also the exact document optimum,
    // irrespective of component size. This avoids incremental neural pair work
    // for the common conflict-free document.
    let independent=domains.iter().enumerate().map(|(owner,domain)|domain.first().copied()
        .filter(|&i|inventory.facts[i].score>empty[owner])).collect::<Vec<_>>();
    if valid(&independent)? {
        let components=grouped.into_values().map(|slots|ComponentReport{slots,status:ComponentStatus::Exact,assignments:1}).collect();
        let duplicate_removed=duplicate_removals(inventory,empty,original_legal,&independent,duplicates);
        return Ok(Selection{chosen:independent,repaired:vec![false;n],components,duplicate_removed});
    }
    for owners in grouped.into_values() {
        let count=owners.iter().try_fold(1usize,|count,&owner|count.checked_mul(domains[owner].len()+1));
        let exact=if owners.len()<=limits.max_component_slots {count.filter(|&count|count<=limits.max_assignments&&count<=remaining)}else{None};
        let mut assignments=0;
        let status=if let Some(count)=exact {
            remaining-=count;
            let mut trial=chosen.clone();let mut best=owners.iter().map(|&owner|f64::from(empty[owner])).sum::<f64>();
            let mut best_choices=vec![None;owners.len()];
            for mut code in 0..count {
                let mut score=0.0;
                for &owner in owners.iter().rev(){let choice=code%(domains[owner].len()+1);code/=domains[owner].len()+1;
                    trial[owner]=domains[owner].get(choice).copied();
                    score+=trial[owner].map_or(f64::from(empty[owner]),|i|f64::from(inventory.facts[i].score));}
                assignments+=1;
                let better=score>best||(score==best&&owners.iter().map(|&owner|raw_key(trial[owner]))
                    .cmp(best_choices.iter().copied().map(raw_key)).is_lt());
                if better&&valid(&trial)? {best=score;best_choices=owners.iter().map(|&owner|trial[owner]).collect();}
            }
            if !best.is_finite(){return Err(ExtractError::Output("candidate component has no feasible EMPTY assignment".into()));}
            for (&owner,choice) in owners.iter().zip(best_choices){chosen[owner]=choice;}
            ComponentStatus::Exact
        }else{
            // Start at EMPTY and improve complete feasible choices. Every legal runner-up
            // remains in its owner's domain; limits never masquerade as exact decoding.
            let mut priority=owners.clone();priority.sort_by(|&a,&b|{
                let gain=|owner:usize|domains[owner].first().map_or(0.0,|&i|inventory.facts[i].score-empty[owner]);
                gain(b).total_cmp(&gain(a)).then(a.cmp(&b))});
            let budget=limits.max_assignments.min(remaining);
            let mut changed=true;
            while changed&&assignments<budget {
                changed=false;
                for &owner in &priority {
                    let previous=chosen[owner];let current=previous.map_or(empty[owner],|i|inventory.facts[i].score);
                    for &index in &domains[owner] {
                        if inventory.facts[index].score<=current {break;}
                        if assignments>=budget {break;}
                        chosen[owner]=Some(index);assignments+=1;
                        if valid(&chosen)?{changed=true;break;}chosen[owner]=previous;
                    }
                }
            }
            remaining-=assignments;
            ComponentStatus::FallbackSizeLimit
        };
        components.push(ComponentReport{slots:owners,status,assignments});
    }
    if !valid(&chosen)?{return Err(ExtractError::Output("candidate projection violated a mandatory hard rule".into()));}
    let repaired=inventory.facts.iter().enumerate().map(|(i,fact)|legal[i]&&chosen[fact.query]!=Some(i)
        &&fact.score>chosen[fact.query].map_or(empty[fact.query],|j|inventory.facts[j].score)).collect();
    let duplicate_removed=duplicate_removals(inventory,empty,original_legal,&chosen,duplicates);
    Ok(Selection{chosen,repaired,components,duplicate_removed})
}
