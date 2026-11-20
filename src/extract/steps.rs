//! Paired first/last circuit readouts and per-call soft-masked state diagnostics.
use dre_text::ByteSpan;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
/// One legal candidate fact of a recorded call: `fact_probability` is its inclusion probability
/// averaged over the trajectories (design §24.3); `query` is its most likely slot in trajectory 0;
/// `emitted` says whether the call's decision and constraints output it.
#[derive(Clone,Debug,Serialize,PartialEq)]
pub struct StepFact {
    pub query:usize,pub subject_span:Option<ByteSpan>,pub object_span:Option<ByteSpan>,
    pub predicate_id:String,pub emitted:bool,
    pub fact_probability:f64,
}
/// Recorded steps use their current exact circuit and the same projection; samples are proposals,
/// never commitments of predicted annotation fields. `chosen_size` is the expected-F1 output size
/// before document constraints and `expected_f1` its expected F1 under the model; `mentions` are
/// the emitted facts' spans.
#[derive(Clone,Debug,Serialize,PartialEq)]
pub struct StepReadout {pub step:usize,pub facts:Vec<StepFact>,pub mentions:Vec<ByteSpan>,pub chosen_size:usize,pub expected_f1:f64}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct StepStatistics {
    pub step:usize,pub executed_slots:u64,
    pub invalid_draws:u64,pub total_draws:u64,pub probability_clamps:u64,
    pub unsupported_token_byte_draws:u64,pub invalid_raw_span_draws:u64,
    pub supplied_inventory_draws:u64,pub unavailable_positive_draws:u64,
    /// Cumulative distinct positive (slot, raw tuple) events, not independent facts.
    pub valid_unique_slot_candidates:u64,
    pub modal_attempts:u64,pub valid_modal_proposals:u64,
    /// Recorded-call readout (design §24.3), trajectory 0's slots and count law: the slots read
    /// and Σ_i P(C > i | s). These are event probabilities, not correctness.
    pub measured_circuit_slots:u64,pub positive_mass_sum:f64,
    /// Σ over the candidate facts of their trajectory-mean inclusion probability, and the mean over
    /// facts of its Monte Carlo variance (sample variance across trajectories over their number).
    pub inclusion_probability_sum:f64,pub inclusion_trajectory_variance:f64,
    /// Distinct legal facts proposed so far by all trajectories (the candidate union, oracle rows
    /// excluded) and the drawn counts C* summed over trajectories: their ratio is the valid unique
    /// facts per sampled positive slot.
    pub distinct_valid_facts:u64,pub sampled_positive_slots:u64,
    /// Largest P(C > S | s) over trajectories: count mass beyond the slots read, at most 2^-24.
    pub omitted_count_mass:f64,
    /// Count node (design §B6), trajectory 0: slots with a denoiser row at this call, slots computed
    /// only for the count draw (phase 2), the drawn count C*, its posterior mean, and the count
    /// limits of the revealed fields at the call (upper limit Q when no EMPTY is revealed).
    pub rows:u64,pub phase_two_slots:u64,pub count_draw:u64,pub count_mean:f64,
    pub count_lower:u64,pub count_upper:u64,
    /// Masked state (design §B4), trajectory 0: predicted fields revealed when the call starts,
    /// fields this call's reverse step newly revealed, revealed fields it re-masked, and newly
    /// revealed fields that an earlier call had re-masked and that came back with another value.
    pub revealed_fields:u64,pub newly_revealed:u64,pub remasked:u64,pub returned_changed:u64,
    /// Of the same: newly revealed fields that came back with the value they were re-masked with;
    /// re-masked fields that held a positive value (relation ≠ EMPTY, endpoint ≠ ⊥); reveals of
    /// EMPTY or ⊥; revealed fields left implied by the chosen EMPTY (their slots leave the set);
    /// places of n left empty because the candidates ran out.
    #[serde(default)]
    pub returned_same:u64,
    #[serde(default)]
    pub remasked_positive:u64,
    #[serde(default)]
    pub empty_reveals:u64,
    #[serde(default)]
    pub implied_reveals:u64,
    #[serde(default)]
    pub unfilled_places:u64,
    /// Dependence score δ (S2 Eq.(12), diagnostic only) of the fields this call newly revealed in
    /// its slot set: their count, the sum and the maximum of |log P(v | other revealed and newly
    /// revealed fields) − log P(v | revealed fields)| under the call's circuit.
    pub dependence_fields:u64,pub dependence_sum:f64,pub dependence_max:f64,
    /// Soft-mask strength λ and entropy of the hidden fields read through a soft mask (design §B1).
    pub soft_mask:SoftMaskStatistics,
    /// Scores of the re-masking competition at this call (design §B4 step 4), trajectory 0.
    #[serde(default)]
    pub reveal_scores:RevealScores,
}
/// The re-masking competition's two regimes: a revealed field's leave-one-out score now (its leaf
/// computed by a network that sees its value) beside the proposal score it had when it was
/// revealed (same value, its leaf computed with the field masked); split by whether the field
/// stays or is re-masked; and the proposal scores of the hidden fields that took places.
#[derive(Clone,Copy,Debug,Default,PartialEq,Serialize,Deserialize)]
pub struct RevealScores {
    /// Revealed fields that stay, with a recorded reveal score: count, Σ score at reveal,
    /// Σ leave-one-out score now, and how many score lower now than at reveal.
    pub kept_fields:u64,pub kept_reveal_sum:f64,pub kept_now_sum:f64,pub kept_lower:u64,
    /// The same for revealed fields this call re-masks.
    pub remasked_fields:u64,pub remasked_reveal_sum:f64,pub remasked_now_sum:f64,pub remasked_lower:u64,
    /// Hidden fields newly revealed by score (not forced by a mark): count and Σ proposal score.
    pub newly_fields:u64,pub newly_sum:f64,
}
impl RevealScores {
    pub(crate) fn add(&mut self,other:&Self) {
        self.kept_fields+=other.kept_fields;self.kept_reveal_sum+=other.kept_reveal_sum;
        self.kept_now_sum+=other.kept_now_sum;self.kept_lower+=other.kept_lower;
        self.remasked_fields+=other.remasked_fields;self.remasked_reveal_sum+=other.remasked_reveal_sum;
        self.remasked_now_sum+=other.remasked_now_sum;self.remasked_lower+=other.remasked_lower;
        self.newly_fields+=other.newly_fields;self.newly_sum+=other.newly_sum;
    }
}
/// Per family (relation; the four endpoints): hidden fields with a soft mask, and the sums of
/// their λ and of their soft-mask entropy (divide by `fields` for the means).
#[derive(Clone,Copy,Debug,Default,Serialize,Deserialize)]
pub struct SoftMaskFamily {pub fields:u64,pub strength_sum:f64,pub entropy_sum:f64}
#[derive(Clone,Copy,Debug,Default,Serialize,Deserialize)]
pub struct SoftMaskStatistics {pub relation:SoftMaskFamily,pub endpoint:SoftMaskFamily}
impl SoftMaskStatistics {
    fn add(&mut self,other:&Self) {
        for (total,family) in [(&mut self.relation,&other.relation),(&mut self.endpoint,&other.endpoint)] {
            total.fields+=family.fields;total.strength_sum+=family.strength_sum;total.entropy_sum+=family.entropy_sum;
        }
    }
}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RefinementDiagnostics {
    pub slots:u64,pub executed_step_sum:u64,pub steps:Vec<StepStatistics>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub oracle:Option<Value>,
}
impl RefinementDiagnostics {
    pub fn add(&mut self,other:&Self){
        self.slots+=other.slots;self.executed_step_sum+=other.executed_step_sum;
        for incoming in &other.steps {
            if let Some(step)=self.steps.iter_mut().find(|step|step.step==incoming.step) {
                step.executed_slots+=incoming.executed_slots;
                step.invalid_draws+=incoming.invalid_draws;step.total_draws+=incoming.total_draws;
                step.probability_clamps+=incoming.probability_clamps;
                step.unsupported_token_byte_draws+=incoming.unsupported_token_byte_draws;
                step.invalid_raw_span_draws+=incoming.invalid_raw_span_draws;
                step.supplied_inventory_draws+=incoming.supplied_inventory_draws;
                step.unavailable_positive_draws+=incoming.unavailable_positive_draws;
                step.valid_unique_slot_candidates+=incoming.valid_unique_slot_candidates;
                step.modal_attempts+=incoming.modal_attempts;step.valid_modal_proposals+=incoming.valid_modal_proposals;
                step.measured_circuit_slots+=incoming.measured_circuit_slots;
                step.positive_mass_sum+=incoming.positive_mass_sum;
                step.inclusion_probability_sum+=incoming.inclusion_probability_sum;
                step.inclusion_trajectory_variance+=incoming.inclusion_trajectory_variance;
                step.distinct_valid_facts+=incoming.distinct_valid_facts;
                step.sampled_positive_slots+=incoming.sampled_positive_slots;
                step.omitted_count_mass=step.omitted_count_mass.max(incoming.omitted_count_mass);
                step.rows+=incoming.rows;step.phase_two_slots+=incoming.phase_two_slots;
                step.count_draw+=incoming.count_draw;step.count_mean+=incoming.count_mean;
                step.count_lower+=incoming.count_lower;step.count_upper+=incoming.count_upper;
                step.revealed_fields+=incoming.revealed_fields;step.newly_revealed+=incoming.newly_revealed;step.remasked+=incoming.remasked;
                step.returned_changed+=incoming.returned_changed;step.returned_same+=incoming.returned_same;
                step.remasked_positive+=incoming.remasked_positive;step.empty_reveals+=incoming.empty_reveals;
                step.implied_reveals+=incoming.implied_reveals;step.unfilled_places+=incoming.unfilled_places;
                step.dependence_fields+=incoming.dependence_fields;step.dependence_sum+=incoming.dependence_sum;
                step.dependence_max=step.dependence_max.max(incoming.dependence_max);
                step.soft_mask.add(&incoming.soft_mask);step.reveal_scores.add(&incoming.reveal_scores);
            }else{self.steps.push(incoming.clone());}
        }
        self.steps.sort_by_key(|step|step.step);
    }
    pub fn report(&self)->Value{
        json!({"slots":self.slots,"mean_executed_steps":(self.slots>0).then(||self.executed_step_sum as f64/self.slots as f64),
            "steps":self.steps,"semantics":"twelve_soft_masked_calls;joint_circuit_draw;bernoulli_one_over_j_reveal_count;top_n_by_exact_leave_one_out_or_marginal_with_remasking;one_empty_candidate_at_drawn_count;places_filled_with_fields_that_stay;previous_call_soft_mask_full_support;count_limits_from_revealed_relations;dependence_score_diagnostic_only",
            "probability_clamps":self.steps.iter().map(|step|step.probability_clamps).sum::<u64>(),
            "candidate_selection":crate::config::CANDIDATE_SELECTION_POLICY,
            "candidate_score":"inclusion_probability_of_the_canonical_fact_anywhere_in_the_document_under_the_call_circuit_and_count_node;mean_over_independent_trajectories_in_probability_space;top_k_of_largest_expected_f1_under_the_count_law;candidates_are_the_union_over_calls_and_trajectories",
            "inclusion_trajectory_variance":"summed_over_documents;divide_by_documents_for_the_mean_per_document",
            "relation_confidence":"inclusion_probability_under_the_model;uncalibrated;not_fact_correctness"})
    }
}
