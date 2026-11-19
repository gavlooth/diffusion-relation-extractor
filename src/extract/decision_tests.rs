use super::*;
use dre_relations::count_node::CountPosterior;
use dre_relations::fact_inclusion::log_inclusion;

/// A small circuit law in the count node's form: root/count weights `weights[z][c]` (c = 0..=slots)
/// and per slot and root a distribution over values; `facts[v]` is value v's canonical fact (`None`
/// for a positive value that is no valid fact). Facts `0..candidates` are the candidates.
struct Law {weights:Vec<Vec<f64>>,leaves:Vec<Vec<Vec<f64>>>,facts:Vec<Option<usize>>,candidates:usize}

impl Law {
    fn posterior(&self)->CountPosterior {
        let total=self.weights.iter().flatten().sum::<f64>();
        CountPosterior{log_mass:0.0,log_probability:self.weights.iter().map(|row|row.iter().map(|w|(w/total).ln()).collect()).collect()}
    }
    /// The readout as extraction computes it (`fact_inclusion::log_inclusion`): P(C = c), and per
    /// candidate P(g ∈ X | s) with P(g ∈ X, C = c | s) by c.
    fn readout(&self)->(Vec<f64>,Vec<(f64,Vec<f64>)>) {
        let posterior=self.posterior();
        let facts=(0..self.candidates).map(|fact|{
            let slot_log_p=self.leaves.iter().map(|slot|slot.iter().map(|values|values.iter().zip(&self.facts)
                .filter(|(_,of)|**of==Some(fact)).map(|(p,_)|p).sum::<f64>().ln()).collect()).collect::<Vec<Vec<f64>>>();
            let inclusion=log_inclusion(&posterior,&slot_log_p);
            (inclusion.log_probability.exp(),inclusion.log_joint.iter().map(|value|value.exp()).collect())
        }).collect();
        (posterior.counts(),facts)
    }
    /// The candidates in output order: inclusion probability descending, index on ties.
    fn ranked(&self)->(Vec<f64>,Vec<usize>,Vec<Vec<f64>>) {
        let (count,facts)=self.readout();
        let mut order=(0..facts.len()).collect::<Vec<_>>();
        order.sort_by(|&a,&b|facts[b].0.total_cmp(&facts[a].0).then(a.cmp(&b)));
        let joints=facts.into_iter().map(|(_,joint)|joint).collect();
        (count,order,joints)
    }
    /// Exact reference: the average F1 of every candidate subset (bit mask) against the complete
    /// clean documents of the law — root and count, then every slot below the count drawn from its
    /// leaf — with the true facts the distinct valid facts of the document. This is the limit of the
    /// average over sampled clean documents of the reverse process, enumerated so that it carries
    /// no Monte Carlo error. Empty output against an empty document scores 1.
    fn reference(&self)->Vec<f64> {
        let total=self.weights.iter().flatten().sum::<f64>();
        let values=self.facts.len();
        let mut f1=vec![0.0;1<<self.candidates];
        for (z,row) in self.weights.iter().enumerate() {for (count,&weight) in row.iter().enumerate() {
            if weight==0.0 {continue;}
            for code in 0..values.pow(count as u32) {
                let (mut probability,mut rest,mut truth)=(weight/total,code,std::collections::BTreeSet::new());
                for slot in &self.leaves[..count] {
                    let value=rest%values;rest/=values;
                    probability*=slot[z][value];
                    truth.extend(self.facts[value]);
                }
                if probability==0.0 {continue;}
                for (subset,sum) in f1.iter_mut().enumerate() {
                    let size=subset.count_ones() as usize;
                    let hits=truth.iter().filter(|&&fact|fact<self.candidates&&subset>>fact&1==1).count();
                    *sum+=probability*if size+truth.len()==0 {1.0} else {2.0*hits as f64/(size+truth.len()) as f64};
                }
            }
        }}
        f1
    }
}

/// E[F1] of an arbitrary candidate subset by the production expression.
fn expression(count:&[f64],joints:&[Vec<f64>],mask:usize)->f64 {
    let members=(0..joints.len()).filter(|&fact|mask>>fact&1==1).map(|fact|joints[fact].as_slice()).collect::<Vec<_>>();
    expected_f1_by_size(count,&members)[members.len()]
}
fn mask(facts:&[usize])->usize {facts.iter().map(|fact|1<<fact).sum()}

/// Strong dependence and no fact on two slots: a and b occur together (root 0), c and d together
/// (root 1), a and c exclude each other on slot 0; slot 2 holds a valid fact e that is no candidate.
fn dependent()->Law {
    Law{weights:vec![vec![0.05,0.05,0.25,0.15],vec![0.05,0.1,0.2,0.15]],
        leaves:vec![vec![vec![0.95,0.05,0.0,0.0,0.0],vec![0.1,0.9,0.0,0.0,0.0]],
            vec![vec![0.0,0.0,0.95,0.05,0.0],vec![0.0,0.0,0.1,0.9,0.0]],
            vec![vec![0.0,0.0,0.0,0.0,1.0];2]],
        facts:vec![Some(0),Some(2),Some(1),Some(3),Some(4)],candidates:4}
}

#[test]
fn expected_f1_of_every_subset_equals_enumeration_under_strong_dependence_cpu(){
    let law=dependent();
    let (count,order,joints)=law.ranked();
    let reference=law.reference();
    for (subset,&exact) in reference.iter().enumerate() {
        let value=expression(&count,&joints,subset);
        assert!((value-exact).abs()<1e-12,"subset {subset:04b}: {value} != {exact}");
    }
    // The chosen set is the best top-k, and the expression needs no independence between facts:
    // the a/b and c/d pairs are perfectly dependent here.
    let ranked=order.iter().map(|&fact|joints[fact].as_slice()).collect::<Vec<_>>();
    let decision=decide(&count,&ranked);
    let top=|k:usize|reference[mask(&order[..k])];
    let best=(0..=order.len()).max_by(|&a,&b|top(a).total_cmp(&top(b)).then(b.cmp(&a))).unwrap();
    assert_eq!(decision.size,best);
    assert!((decision.expected_f1-top(best)).abs()<1e-12);
    let subsets=reference.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    eprintln!("dependence fixture: count law {count:?}; ranked {order:?}; chosen k {} expected F1 {:.6}; reference F1 of the chosen set {:.6}; best subset of any form {subsets:.6}",
        decision.size,decision.expected_f1,top(best));
}

/// A fact that can occur on two slots, and a positive value that is no valid fact: the true facts
/// number fewer than C, so the expression is a lower bound of the reference for every non-empty
/// output. The gap and the decision's loss against the best top-k are measured.
#[test]
fn repeated_and_invalid_slot_values_make_the_expression_a_lower_bound_cpu(){
    let mut law=dependent();
    law.facts.push(None);
    for slot in &mut law.leaves {for leaf in slot.iter_mut() {leaf.push(0.0);}}
    law.leaves[1][0]=vec![0.4,0.0,0.5,0.1,0.0,0.0];
    law.leaves[2]=vec![vec![0.3,0.0,0.0,0.0,0.3,0.4];2];
    let (count,order,joints)=law.ranked();
    let reference=law.reference();
    let mut largest=0.0f64;
    for (subset,&exact) in reference.iter().enumerate() {
        let value=expression(&count,&joints,subset);
        assert!(value<=exact+1e-12,"subset {subset:04b}: the expression {value} exceeds the reference {exact}");
        largest=largest.max(exact-value);
    }
    let ranked=order.iter().map(|&fact|joints[fact].as_slice()).collect::<Vec<_>>();
    let decision=decide(&count,&ranked);
    let top=|k:usize|reference[mask(&order[..k])];
    let best=(0..=order.len()).map(top).fold(f64::NEG_INFINITY,f64::max);
    let loss=best-top(decision.size);
    eprintln!("repeat fixture: largest gap expression vs reference {largest:.6}; chosen k {} (expected F1 {:.6}, reference {:.6}); best top-k reference {best:.6}; loss {loss:.6}",
        decision.size,decision.expected_f1,top(decision.size));
    assert!(largest>0.0,"the fixture has repeated facts");
    assert!(loss<=largest+1e-12,"the decision loses at most the expression's largest gap");
}

#[test]
fn a_probably_empty_document_outputs_nothing_cpu(){
    // Surely empty: nothing has any probability, the empty output scores 1.
    let decision=decide(&[1.0,0.0,0.0],&[&[0.0,0.0,0.0]]);
    assert_eq!(decision,Decision{size:0,expected_f1:1.0});
    // Probably empty: one slot with probability 0.1, holding the candidate g with 0.6.
    let law=Law{weights:vec![vec![0.9,0.1]],leaves:vec![vec![vec![0.6,0.4]]],facts:vec![Some(0),Some(1)],candidates:1};
    let (count,order,joints)=law.ranked();
    let decision=decide(&count,&[joints[order[0]].as_slice()]);
    let reference=law.reference();
    assert_eq!(decision.size,0);
    assert!((decision.expected_f1-0.9).abs()<1e-12&&(reference[0]-0.9).abs()<1e-12);
    assert!((expression(&count,&joints,1)-reference[1]).abs()<1e-12&&reference[1]<0.9);
}

/// One fact at inclusion probability 0.4 and nothing else: emitted when the document is probably
/// not empty (E[F1] 0.4 against P(no fact) 0.1), not emitted when it probably is (0.4 against 0.6).
/// The fixed 0.5 threshold never emitted it.
#[test]
fn a_single_fact_at_0_4_follows_the_probability_of_an_empty_document_cpu(){
    for (empty,emitted) in [(0.1,true),(0.6,false)] {
        let held=0.4/(1.0-empty);
        let law=Law{weights:vec![vec![empty,1.0-empty]],leaves:vec![vec![vec![held,1.0-held]]],facts:vec![Some(0),Some(1)],candidates:1};
        let (count,_,joints)=law.ranked();
        let probability=joints[0].iter().sum::<f64>();
        assert!((probability-0.4).abs()<1e-12);
        let decision=decide(&count,&[joints[0].as_slice()]);
        assert_eq!(decision.size==1,emitted,"P(no fact) {empty}");
        let reference=law.reference();
        assert!((decision.expected_f1-reference[usize::from(emitted)]).abs()<1e-12);
        assert!((decision.expected_f1-if emitted {0.4} else {empty}).abs()<1e-12);
    }
}

/// Raising one fact's joint probabilities never removes it from the output, on random laws.
#[test]
fn raising_one_fact_never_removes_it_cpu(){
    let mut state=0x9e37_79b9_7f4a_7c15u64;
    let mut uniform=||{state^=state<<13;state^=state>>7;state^=state<<17;(state>>11) as f64/(1u64<<53) as f64};
    let choose=|count:&[f64],joints:&[Vec<f64>]|{
        let mut order=(0..joints.len()).collect::<Vec<_>>();
        let p=|fact:usize|joints[fact].iter().sum::<f64>();
        order.sort_by(|&a,&b|p(b).total_cmp(&p(a)).then(a.cmp(&b)));
        let decision=decide(count,&order.iter().map(|&fact|joints[fact].as_slice()).collect::<Vec<_>>());
        order[..decision.size].to_vec()
    };
    let mut checked=0;
    for _ in 0..2000 {
        let mut count=(0..7).map(|_|uniform()).collect::<Vec<_>>();
        let total=count.iter().sum::<f64>();count.iter_mut().for_each(|p|*p/=total);
        // P(g ∈ X, C = c) ≤ P(C = c), zero at c = 0, and the facts' sum at c at most c P(C = c).
        let facts=6;
        let joints=(0..facts).map(|_|count.iter().enumerate().map(|(c,p)|if c==0 {0.0} else {p*uniform()*(c as f64/facts as f64).min(1.0)}).collect::<Vec<_>>()).collect::<Vec<_>>();
        let chosen=choose(&count,&joints);
        for &fact in &chosen {
            let mut raised=joints.clone();
            let step=uniform();
            for (c,value) in raised[fact].iter_mut().enumerate() {if c>0 {*value+=step*(count[c]-*value);}}
            assert!(choose(&count,&raised).contains(&fact),"raising fact {fact} removed it: {count:?} {joints:?}");
            checked+=1;
        }
    }
    assert!(checked>1000,"the random laws choose facts: {checked}");
}
