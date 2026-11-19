//! Fact readout as inclusion probability (design §24.3, review finding 2).
//!
//! A canonical fact g is read out by the probability that it occurs anywhere in the document under
//! one call's circuit with its count node,
//!   P(g ∈ X | s) = 1 − Σ_{z,C} P(z, C | s) Π_{i<C} [1 − p_i(g | z, s)],
//! summing g's disjoint alternatives inside each slot's event, and by its joint probability with
//! each count, P(g ∈ X, C | s), which the expected-F1 decision reads. Both are averaged over the
//! independent reverse trajectories before any log, ranking or decision. The circuit decides (D8);
//! there is no learned scorer.
use std::collections::{BTreeMap,BTreeSet};
use dre_relations::SourcePointerContext;
use dre_relations::count_node::{CountInputs,CountPosterior};
use dre_relations::fact_inclusion::{log_inclusion,log_mean_probability};
use dre_relations::joint_circuit::JointGoldEvents;
use dre_relations::triplet_head::TripletStep;

/// Alternative rows per event contraction, contracted as one tile: one launch sequence per call
/// instead of one per 2048 rows (the values do not depend on the tile).
const EVENT_ROWS_PER_CALL:usize=262144;
const CIRCUIT_FIELDS:usize=5;

/// Counts above the computed slots are omitted only while their mass stays below the f32 unit
/// roundoff 2^-24 in which the readout is reported: the omitted mass bounds the change of every
/// inclusion probability, so it cannot move a reported probability by more than its last bit.
pub(super) fn log_omitted_tolerance()->f64 {-24.0*std::f64::consts::LN_2}

/// One canonical fact's disjoint alternatives as complete raw events: every token encoding with
/// its byte alternatives, for every subject mention times every object mention. The rows are the
/// whole legal alias closure of the fact's raw spans in token order with sorted bytes, so the
/// circuit reads them without closing them again (`count_canonical_event_factors`).
#[derive(Debug,Clone,PartialEq)]
pub(super) struct FactEvent {rows:Vec<([usize;CIRCUIT_FIELDS],Vec<[usize;4]>)>}

impl FactEvent {
    pub(super) fn new(context:&SourcePointerContext,label:usize,subjects:&[(usize,usize)],objects:&[(usize,usize)])->Self {
        let mut rows=BTreeMap::<[usize;CIRCUIT_FIELDS],BTreeSet<[usize;4]>>::new();
        for &(start,end) in subjects {for s in context.span_endpoints(0,0,start,end) {
            for &(start,end) in objects {for o in context.span_endpoints(0,0,start,end) {
                rows.entry([label,s[0].token,s[1].token,o[0].token,o[1].token]).or_default()
                    .insert([s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset]);
            }}
        }}
        Self {rows:rows.into_iter().map(|(tokens,bytes)|(tokens,bytes.into_iter().collect())).collect()}
    }
    pub(super) fn is_empty(&self)->bool {self.rows.is_empty()}
}
/// One trajectory's circuit at one call, on slots 0..S that cover its count law.
pub(super) struct CircuitReadout<'a> {
    pub frame:&'a TripletStep,
    /// The call's count-node inputs and its unconstrained law P(z, C | s).
    pub inputs:&'a CountInputs,
    pub posterior:&'a CountPosterior,
    /// Owner of logical slot i, i < S.
    pub owners:Vec<usize>,
}

/// One fact under one trajectory's circuit.
#[derive(Debug,Clone,PartialEq)]
pub(super) struct FactReadout {
    pub log_inclusion:f64,
    /// log P(g ∈ X, C = c | s) for every count c of the count law's support.
    pub log_joint:Vec<f64>,
    /// log P(C > S | s): counts beyond the computed slots, an upper bound on the omitted probability.
    pub log_omitted:f64,
    /// The slot most likely to hold the fact, log Σ_z P(z, C > i | s) p_i(g | z, s) maximal.
    pub slot:usize,
}

/// Every fact's readout under `readout`. Slot factors come from the circuit's exact raw-event
/// contraction: a materialised slot's factor carries its evidence and is divided by its positive
/// mass; an unmaterialised slot's factor is its bare leaf probability.
pub(super) fn read_facts(readout:&CircuitReadout,facts:&[FactEvent])->Result<Vec<FactReadout>,String> {
    let slots=readout.owners.len();
    let roots=readout.inputs.roots();
    let device=readout.frame.hidden.device();
    let mut factors=Vec::with_capacity(facts.len()*slots*roots);
    let (mut owners,mut values,mut groups,mut known,mut bytes)=(Vec::new(),Vec::new(),Vec::new(),Vec::new(),Vec::new());
    let mut group_count=0;
    let mut flush=|owners:&mut Vec<i64>,values:&mut Vec<i64>,groups:&mut Vec<i64>,known:&mut Vec<bool>,bytes:&mut Vec<Vec<[usize;4]>>,group_count:&mut usize|
        ->Result<(),String> {
        if *group_count==0 {return Ok(());}
        let _phase=dre_core::profile::component("extract_readout_contraction",||device.clone());
        let events=JointGoldEvents::from_host(std::mem::take(owners),std::mem::take(values),std::mem::take(groups),
            std::mem::take(known),*group_count,&device);
        let rows=readout.frame.count_canonical_event_factors(&events,bytes,EVENT_ROWS_PER_CALL).to_data().try_to_vec_as::<f32>()
            .map_err(|error|format!("{error:?}"))?;
        factors.extend(rows.into_iter().map(f64::from));
        bytes.clear();*group_count=0;Ok(())
    };
    for fact in facts {
        for &owner in &readout.owners {
            if group_count>0&&owners.len()+fact.rows.len()>EVENT_ROWS_PER_CALL {
                flush(&mut owners,&mut values,&mut groups,&mut known,&mut bytes,&mut group_count)?;
            }
            for (tokens,alternatives) in &fact.rows {
                owners.push(owner as i64);values.extend(tokens.map(|value|value as i64));groups.push(group_count as i64);
                bytes.push(alternatives.clone());
            }
            known.extend([true;CIRCUIT_FIELDS]);group_count+=1;
        }
    }
    flush(&mut owners,&mut values,&mut groups,&mut known,&mut bytes,&mut group_count)?;
    if factors.len()!=facts.len()*slots*roots {return Err("fact readout factors have the wrong shape".into());}
    let materialised=readout.inputs.materialised();
    let _phase=dre_core::profile::component("extract_readout_inclusion",||device.clone());
    let tails=readout.posterior.log_positive_roots(slots);
    Ok(factors.chunks_exact(slots*roots).map(|fact|{
        // log p_i(g | z): the slot factor against the slot's positive factor.
        let slot_log_p=(0..slots).map(|slot|(0..roots).map(|z|{
            let factor=fact[slot*roots+z];
            let positive=if slot<materialised {readout.inputs.positive[slot][z]} else {readout.inputs.unmaterialised};
            if positive==f64::NEG_INFINITY {f64::NEG_INFINITY} else {(factor-positive).min(0.0)}
        }).collect::<Vec<_>>()).collect::<Vec<_>>();
        let inclusion=log_inclusion(&readout.posterior,&slot_log_p);
        let slot=(0..slots).map(|slot|(slot,dre_relations::count_field::log_sum_exp((0..roots).map(|z|tails[slot][z]+slot_log_p[slot][z]))))
            .fold((0,f64::NEG_INFINITY),|best,(slot,value)|if value>best.1 {(slot,value)} else {best}).0;
        FactReadout {log_inclusion:inclusion.log_probability,log_joint:inclusion.log_joint,log_omitted:inclusion.log_omitted,slot}
    }).collect())
}

/// The trajectory means (probability space) of each fact's inclusion probability and of its joint
/// probability with each count, with the mean over facts of the inclusion probability's Monte
/// Carlo variance across trajectories divided by their number.
pub(super) fn average(trajectories:&[Vec<FactReadout>])->(Vec<f64>,Vec<Vec<f64>>,f64) {
    let facts=trajectories.first().map_or(0,Vec::len);
    let count=trajectories.len() as f64;
    let mut variance=0.0;
    let (means,joints)=(0..facts).map(|fact|{
        let logs=trajectories.iter().map(|readouts|readouts[fact].log_inclusion).collect::<Vec<_>>();
        let mean=log_mean_probability(&logs).exp();
        if trajectories.len()>1 {
            variance+=logs.iter().map(|value|(value.exp()-mean).powi(2)).sum::<f64>()/(count-1.0)/count;
        }
        let support=trajectories.iter().map(|readouts|readouts[fact].log_joint.len()).max().unwrap_or(0);
        let mut joint=vec![0.0;support];
        for readouts in trajectories {
            for (total,value) in joint.iter_mut().zip(&readouts[fact].log_joint) {*total+=value.exp()/count;}
        }
        (mean,joint)
    }).unzip();
    (means,joints,if facts==0 {0.0} else {variance/facts as f64})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trajectory_means_are_probabilities_with_monte_carlo_variance_cpu() {
        let readout=|p:f64|FactReadout {log_inclusion:p.ln(),log_joint:vec![f64::NEG_INFINITY,p.ln()],log_omitted:f64::NEG_INFINITY,slot:0};
        let (means,joints,variance)=average(&[vec![readout(0.9),readout(0.2)],vec![readout(0.1),readout(0.2)]]);
        assert!((means[0]-0.5).abs()<1e-15&&(means[1]-0.2).abs()<1e-15);
        assert!(joints[0][0]==0.0&&(joints[0][1]-0.5).abs()<1e-15,"the joint by count is averaged in probability space too");
        // Fact 0: sample variance 0.32 over two trajectories gives 0.16; fact 1 none.
        assert!((variance-0.08).abs()<1e-12,"{variance}");
    }
}
