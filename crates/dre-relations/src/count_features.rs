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

/// What the caller knows about a pass besides the state: its noise level, the row's call index,
/// the previous pass's measures of the same row, and the row's answer progress (H097): the best
/// expected correct count of its earlier passes and how many passes in a row have not exceeded it.
#[derive(Debug,Clone,Copy,Default,PartialEq)]
pub struct CountContext {
    pub level:f64,
    pub call:usize,
    pub previous:Option<StateMeasures>,
    pub best_answer:Option<f64>,
    pub stalled:usize,
}

impl CountContext {
    /// Consecutive pre-opening passes, this one (`measures`) included, whose answer's expected
    /// correct count has not exceeded the best of the row's earlier passes; 0 on an improving pass.
    /// A pass counts only once that best is non-empty (H098, R1): ties at an empty answer are not
    /// futility, and a row without facts stops through the c*/U branch instead.
    pub fn stalled(&self,measures:&StateMeasures)->usize {
        match self.best_answer {
            Some(best) if best>0.0&&measures.answer_expected<=best => self.stalled+1,
            _ => 0,
        }
    }
    /// Carries a pass to the row's next one: its measures become the previous, the best and the
    /// stalled count advance. Training exposure and extraction both call this, for rows that go on.
    pub fn carry(&mut self,measures:StateMeasures) {
        self.stalled=self.stalled(&measures);
        self.best_answer=Some(self.best_answer.map_or(measures.answer_expected,|best|best.max(measures.answer_expected)));
        self.previous=Some(measures);
    }
}

/// The measures of a row's slots `owners` (owner indices of `state`) with their P(EMPTY) `slot_empty`.
pub fn state_measures(state:&MaskedState,owners:&[usize],slot_empty:&[f32],previous:Option<&StateMeasures>)->StateMeasures {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// H097: the stalled count includes the current pass, counts consecutive passes that do not
    /// exceed the best of the earlier ones, and resets on a new best.
    #[test]
    fn answer_progress_counts_consecutive_passes_without_a_new_best() {
        let mut context=CountContext::default();
        let mut seen=Vec::new();
        for expected in [0.0,0.0,0.0,0.7,2.0,1.5,2.0,3.0,2.9,2.9,2.8] {
            let measures=StateMeasures{answer_expected:expected,..StateMeasures::default()};
            seen.push(context.stalled(&measures));
            context.carry(measures);
        }
        assert_eq!(seen,[0,0,0,0,0,1,2,0,1,2,3],"passes with an empty best never stall (R1)");
        assert_eq!((context.best_answer,context.stalled,context.previous.map(|m|m.answer_expected)),(Some(3.0),3,Some(2.8)));
    }
}
