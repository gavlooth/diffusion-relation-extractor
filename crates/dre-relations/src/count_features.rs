//! The count network's state inputs (H095): label-free measures of one document's slots at a
//! pre-opening pass, computed by this one function in training exposure, extraction and the count
//! fit's reader, and turned into the network's scalar inputs. Never inputs: recall, a trusted count,
//! the operational slot or call limits.
//!
//! Each measure comes from what the pass already has: every slot's P(EMPTY) at the pass and its
//! revealed fields in the state. A slot is in the answer when it is more likely a fact than EMPTY
//! (P(EMPTY) < 1/2). The caller supplies the noise level, the call index and the previous pass's
//! measures of the same row (none on a rollout's first pass and on forward-corrupted states, whose
//! change and last-batch measures are then 0).
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use crate::field_state::MaskedState;

/// One row's measures at a pass.
#[derive(Debug,Clone,Copy,Default,PartialEq)]
pub struct StateMeasures {
    /// Slots in the answer, and the sum of their fact probabilities 1 − P(EMPTY) (expected correct facts).
    pub answer_slots:f64,
    pub answer_expected:f64,
    /// Slots the previous pass's call opened (the slots past its count), and their summed fact probability.
    pub opened:f64,
    pub opened_expected:f64,
    /// Resolved slots that are facts and repeat another resolved slot's five values.
    pub duplicates:f64,
    /// Slots with all five fields revealed, slots with at least one hidden field, all of the row's slots.
    pub resolved:f64,
    pub unresolved:f64,
    pub slots:f64,
    /// Σ P(EMPTY) over the row's slots.
    pub empty_mass:f64,
}

impl StateMeasures {
    /// `self − previous` field by field.
    pub fn minus(self,previous:Self)->Self {
        Self{answer_slots:self.answer_slots-previous.answer_slots,answer_expected:self.answer_expected-previous.answer_expected,
            opened:self.opened-previous.opened,opened_expected:self.opened_expected-previous.opened_expected,
            duplicates:self.duplicates-previous.duplicates,resolved:self.resolved-previous.resolved,
            unresolved:self.unresolved-previous.unresolved,slots:self.slots-previous.slots,empty_mass:self.empty_mass-previous.empty_mass}
    }
}

/// What the caller knows about a pass besides the state: its noise level, the row's call index and
/// the previous pass's measures of the same row.
#[derive(Debug,Clone,Copy,Default,PartialEq)]
pub struct CountContext {
    pub level:f64,
    pub call:usize,
    pub previous:Option<StateMeasures>,
}

impl CountContext {
    /// Carries a pass to the row's next one: its measures become the previous. Training exposure
    /// and extraction both call this, for rows that go on.
    pub fn carry(&mut self,measures:StateMeasures) {
        self.previous=Some(measures);
    }
}

/// The measures of a row's slots `owners` (owner indices of `state`) with their P(EMPTY) `slot_empty`.
pub fn state_measures(state:&MaskedState,owners:&[usize],slot_empty:&[f32],previous:Option<&StateMeasures>)->StateMeasures {
    // Simplification R09 (design choice): the count feature uses a hard P(fact)>0.5 slot count and counts duplicates only among fully revealed exact field tuples, ignoring uncertain/partial duplicate evidence.
    let present=slot_empty.iter().map(|&empty|1.0-f64::from(empty)).collect::<Vec<_>>();
    let answer=present.iter().filter(|&&p|p>0.5);
    let opened_from=previous.map_or(present.len(),|previous|previous.slots as usize).min(present.len());
    let mut seen=std::collections::BTreeSet::new();
    let (mut resolved,mut duplicates)=(0usize,0usize);
    for &owner in owners {
        let fields=state.owner_conditioning(owner);
        if fields.iter().all(Option::is_some) {
            resolved+=1;
            if fields[0]!=Some(state.no_relation)&&!seen.insert(fields) {duplicates+=1;}
        }
    }
    StateMeasures{answer_slots:answer.clone().count() as f64,answer_expected:answer.sum(),
        opened:(present.len()-opened_from) as f64,opened_expected:present[opened_from..].iter().sum(),
        duplicates:duplicates as f64,resolved:resolved as f64,unresolved:(owners.len()-resolved) as f64,
        slots:owners.len() as f64,empty_mass:slot_empty.iter().map(|&empty|f64::from(empty)).sum()}
}

/// Input groups, each with one learned gate in the network: answer confidence, last-batch yield,
/// duplicates, resolution and EMPTY mass, noise level and call, change since the previous pass.
pub const COUNT_GROUPS:usize=6;
/// The scalar inputs and the group of each.
pub const COUNT_SCALARS:usize=21;
pub const COUNT_SCALAR_GROUPS:[usize;COUNT_SCALARS]=[0,0,0, 1,1,1, 2, 3,3,3,3, 4,4, 5,5,5,5,5,5,5,5];
pub(crate) const COUNT_CONDITIONING_WIDTH:usize=4;

fn signed_log(value:f64)->f64 {value.signum()*value.abs().ln_1p()}
fn ratio(numerator:f64,denominator:f64)->f64 {if denominator>0.0 {numerator/denominator} else {0.0}}

/// The network's scalar inputs from a pass's measures, their change and its context: counts and
/// masses on a log scale (ln(1 + x), signed for changes), the answer's expected precision and the
/// last batch's yield as ratios, the noise level as is. Fixed transforms; no fitted statistics.
pub fn count_scalars(measures:&StateMeasures,change:&StateMeasures,context:&CountContext)->[f32;COUNT_SCALARS] {
    let log=|x:f64|x.max(0.0).ln_1p();
    [log(measures.answer_slots),log(measures.answer_expected),ratio(measures.answer_expected,measures.answer_slots),
     log(measures.opened),log(measures.opened_expected),ratio(measures.opened_expected,measures.opened),
     log(measures.duplicates),
     log(measures.resolved),log(measures.unresolved),log(measures.slots),log(measures.empty_mass),
     context.level,(context.call as f64).ln_1p(),
     signed_log(change.answer_slots),signed_log(change.answer_expected),signed_log(change.duplicates),signed_log(change.resolved),
     signed_log(change.unresolved),signed_log(change.slots),signed_log(change.empty_mass),signed_log(change.opened_expected)]
        .map(|value|value as f32)
}

/// P(EMPTY) per physical owner and the sum of pairwise positive-label overlaps per document.
/// Owners outside a document accumulate in a discarded row.
pub(crate) fn count_relation_features(relation:Tensor<3>,owners:&[i32],documents:usize,no_relation:usize)
    ->Result<(Vec<f32>,Vec<f32>),String>{
    let [batch,queries,labels]=relation.dims();
    let slots=batch*queries;
    let relation=relation.inner().reshape([slots,labels]);
    let device=relation.device();
    let empty=relation.clone().narrow(1,no_relation,1).reshape([slots]);
    let positive=relation.slice_assign([0..slots,no_relation..no_relation+1],Tensor::zeros([slots,1],&device));
    let at=crate::plan::int(owners.to_vec(),[slots],&device);
    let total=Tensor::<2>::zeros([documents+1,labels],&device).select_assign(0,at.clone(),positive.clone(),IndexingUpdateOp::Add);
    let squares=Tensor::<2>::zeros([documents+1,1],&device).select_assign(0,at,positive.square().sum_dim(1),IndexingUpdateOp::Add);
    let pairs=((total.square().sum_dim(1)-squares)*0.5).clamp_min(0.0).narrow(0,0,documents).reshape([documents]);
    let mut features=Tensor::cat(vec![empty,pairs],0).into_data().try_to_vec_as::<f32>()
        .map_err(|error|format!("cannot read pre-opening relation features: {error}"))?;
    let collisions=features.split_off(slots);
    Ok((features,collisions))
}

/// Additional document features, separate from the archived gated scalar inputs.
/// The two collision terms approximate overlap of independently drawn slot marginals.
/// Only matching observed fields support the partial-tuple term.
pub(crate) fn count_conditioning(tokens:usize,legal_labels:usize,labels:usize,
    observed:&[[Option<usize>;crate::chain_circuit::CHAIN_FIELDS]],slot_empty:&[f32],relation_collisions:f32)
    ->[f32;COUNT_CONDITIONING_WIDTH] {
    let active_fraction=ratio(legal_labels.saturating_sub(1) as f64,labels.saturating_sub(1) as f64);
    let mut partial_collisions=0.0;
    for (right,&empty) in slot_empty.iter().enumerate() {
        let current_present=1.0-f64::from(empty);
        if current_present<=0.0 {continue;}
        for (other,&previous_empty) in observed[..right].iter().zip(&slot_empty[..right]) {
            let mut matching=0;
            for (known,other) in observed[right].iter().zip(other) {
                if let (Some(a),Some(b))=(known,other) {
                    if a!=b {matching=0;break;}
                    matching+=1;
                }
            }
            let coverage=matching as f64/crate::chain_circuit::CHAIN_FIELDS as f64;
            partial_collisions+=coverage*current_present*(1.0-f64::from(previous_empty)).max(0.0);
        }
    }
    let slots=slot_empty.len();
    let pairs=slots.saturating_mul(slots.saturating_sub(1)) as f64/2.0;
    // Distinct repeated pairs tend to grow with slots, so express them per slot.
    [(tokens as f64).ln_1p(),active_fraction,ratio(f64::from(relation_collisions),pairs),ratio(partial_collisions,slots as f64)]
        .map(|value|value as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A carried pass becomes the next pass's previous measures; level and call are the caller's.
    #[test]
    fn carry_keeps_the_previous_measures_only() {
        let mut context=CountContext{level:0.5,call:3,..CountContext::default()};
        for expected in [0.7,2.0,1.5] {context.carry(StateMeasures{answer_expected:expected,..StateMeasures::default()});}
        assert_eq!((context.level,context.call,context.previous.map(|m|m.answer_expected)),(0.5,3,Some(1.5)));
    }

    #[test]
    fn h160_head_count_features_exclude_empty_and_conflicting_observations_cpu() {
        let observed=[
            [Some(0),Some(7),None,None,None],
            [Some(0),Some(7),None,None,None],
            [Some(1),Some(7),None,None,None],
        ];
        let measured=count_conditioning(9,2,3,&observed,&[0.3,0.5,0.2],0.41);
        assert_eq!(measured[0],10.0_f32.ln());
        assert_eq!(measured[1],0.5);
        assert!((measured[2]-0.41/3.0).abs()<1e-7);
        assert!((measured[3]-(2.0/5.0)*0.7*0.5/3.0).abs()<1e-7);
        assert_eq!(count_conditioning(9,1,3,&observed[..2],&[1.0,1.0],0.0)[1..],[0.0;3]);
        assert_eq!(count_conditioning(9,0,3,&[],&[],0.0)[1..],[0.0;3]);
    }

    #[test]
    fn wave4b_relation_collisions_match_pairwise_positive_overlap_cpu() {
        let device=Device::cpu();
        let laws=[[0.6,0.1,0.3],[0.4,0.1,0.5],[0.0,0.8,0.2],
            [0.1,0.1,0.8],[0.3,0.3,0.4],[0.9,0.0,0.1]];
        let owners=[0,0,0,1,1,2];
        let tensor=crate::plan::float(laws.into_iter().flatten().collect(),[2,3,3],&device);
        let (empty,pairs)=count_relation_features(tensor,&owners,2,2).unwrap();
        assert_eq!(empty,laws.map(|row|row[2]));
        for (document,&actual) in pairs.iter().enumerate() {
            let mut expected=0.0;
            for (right,b) in laws.iter().enumerate().filter(|(i,_)|owners[*i]==document as i32) {
                for a in laws[..right].iter().zip(&owners[..right]).filter_map(|(a,&d)|(d==document as i32).then_some(a)) {
                    expected+=a[0]*b[0]+a[1]*b[1];
                }
            }
            assert!((actual-expected).abs()<2e-6);
        }
    }

    #[test]
    fn wave4b_partial_duplicate_pairs_are_scaled_per_slot() {
        let feature=|pairs:usize| {
            let observed=(0..pairs).flat_map(|i|[[Some(i),Some(0),None,None,None];2]).collect::<Vec<_>>();
            count_conditioning(9,3,3,&observed,&vec![0.0;2*pairs],0.0)[3]
        };
        assert_eq!(feature(2),feature(16));
        assert_eq!(feature(16),0.2);
    }
}
