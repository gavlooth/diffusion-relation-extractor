//! Per-call statistics of the reverse process and the first-call and final readouts (D9).
use dre_text::ByteSpan;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};

/// One candidate fact of a readout: its trajectory frequency and whether the readout's decision
/// and document rules output it; `query` is the slot that held it first.
#[derive(Clone,Debug,Serialize,PartialEq)]
pub struct StepFact {
    pub query:usize,pub subject_span:Option<ByteSpan>,pub object_span:Option<ByteSpan>,
    pub predicate_id:String,pub emitted:bool,
    pub fact_probability:f64,
}
/// The first and actual terminal completed legal document readouts. Both include constraint
/// projection and label-free linking; a completed empty list is a prediction, not a failure.
/// `chosen_size` is the size of the unconstrained expected-F1 output and `expected_f1` its
/// expected F1 under the pooled samples; `mentions` are the emitted facts' spans.
#[derive(Clone,Debug,Serialize,PartialEq)]
pub struct StepReadout {
    pub step:usize,pub facts:Vec<StepFact>,pub mentions:Vec<ByteSpan>,pub chosen_size:usize,pub expected_f1:f64,
    pub completed_ms:f64,pub predictions:Vec<[String;3]>,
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

/// Frozen label-free pre-opening law and decision, before any newborn exists.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct OpeningTrace {
    pub trajectory:usize,pub existing_slots:usize,pub n_hat:usize,pub max_slots:usize,
    pub level:f64,pub next_level:f64,pub content_change:f64,pub expected_missing:f64,pub expected_f1:f64,
    pub probabilities:Vec<f64>,pub prior_probabilities:Vec<f64>,pub count_draws:[usize;4],
    pub count_uniforms:[f64;4],pub represented_facts:Vec<([usize;2],String,[usize;2])>,
    pub executed_openings:usize,pub executed_next_level:f64,
    pub tail_cut:usize,pub at_call_cap:bool,
    /// No slot was left before this call's decision, so the count law held only zero missing.
    #[serde(default)]
    pub capacity_reached:bool,
    /// H070 prior mass of totals the remaining slots cannot hold, given the occupied estimate.
    #[serde(default)]
    pub prior_mass_beyond_capacity:f64,
    /// The answer's expected correct count at this decision, and the smallest stored reveal level
    /// over the row's hidden fields the stop read (H113; none when no field was hidden).
    #[serde(default)]
    pub answer_expected:f64,
    #[serde(default)]
    pub lowest_hidden:Option<f64>,
    pub prior_openings:usize,pub prior_next_level:f64,pub prior_kind:String,
    pub prior_expected_f1:f64,pub prior_tail_cut:usize,pub prior_count_draws:[usize;4],
    pub prior_executed_openings:usize,pub prior_executed_next_level:f64,
    pub openings:usize,pub kind:String,pub elapsed_ms:f64,
}

/// What one reverse call did, summed over trajectories (`reverse::CallReport` per document).
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct StepStatistics {
    pub step:usize,
    /// Counts over the document's trajectories, never a fixed canvas or block; `due` counts the
    /// hidden fields whose stored reveal level reached the call's next level (H113).
    pub trajectories:u64,pub hidden:u64,pub width:u64,pub revealed:u64,
    #[serde(default)]
    pub due:u64,
    pub preopening_slots:u64,pub openings:u64,pub slot_calls:u64,
    pub natural_stops:u64,pub call_caps:u64,pub capacity_exits:u64,pub deadline_exits:u64,
    /// Trajectories whose pre-opening state had no slot left while the prior held mass beyond it.
    #[serde(default)]
    pub capacity_reached:u64,
    pub pressure:Vec<OpeningTrace>,
    /// Re-masked fields and of them positive values; candidates 𝒞; committed; deferred by δ.
    pub remasked:u64,pub remasked_positive:u64,pub candidates:u64,pub committed:u64,pub deferred:u64,
    /// Local EMPTY reveals and revisions of previously re-masked values.
    pub empty_commits:u64,pub returned_changed:u64,pub returned_same:u64,
    /// δ over the candidates (sum, maximum) and over the committed ones (sum).
    pub dependence_sum:f64,pub dependence_max:f64,pub committed_dependence_sum:f64,
    /// Kept reveals and candidate log probabilities.
    pub kept_fields:u64,
    /// Selected subject pairs, object pairs and whole facts, in that order.
    #[serde(default)]
    pub revised_units:[u64;3],
    #[serde(default)]
    pub drawn_same_units:u64,
    #[serde(default)]
    pub drawn_changed_units:u64,
    #[serde(default)]
    pub committed_same_units:u64,
    #[serde(default)]
    pub committed_changed_units:u64,
    pub candidate_sum:f64,
    /// The drawn fact count of the call's joint draws, summed.
    pub drawn_facts:u64,
    /// Non-EMPTY facts in all draws available to the readout, including stopped trajectories.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub pooled_drawn_facts:Option<u64>,
    /// Hidden fields with a positive drawn value; the largest c among them and among the hidden ∅
    /// fields, with sums and counts across calls.
    pub positive_hidden:u64,pub best_positive_sum:f64,pub best_positive_calls:u64,
    pub best_empty_sum:f64,pub best_empty_calls:u64,
    /// Soft-mask strength λ and entropy of the hidden fields read through a soft mask (S1 Eq.(3)).
    pub soft_mask:SoftMaskStatistics,
    /// Wall time of the call's trajectory passes, and of the legal readout that follows them.
    #[serde(default)]
    pub call_ms:f64,
    #[serde(default)]
    pub readout_ms:f64,
}
impl StepStatistics {
    pub(crate) fn add_call(&mut self,report:&crate::reverse::CallReport,drawn:usize) {
        self.trajectories+=1;self.hidden+=report.hidden as u64;self.width+=report.width as u64;self.revealed+=report.revealed as u64;
        self.due+=report.due as u64;
        self.remasked+=report.remasked.len() as u64;self.remasked_positive+=report.remasked_positive as u64;
        self.candidates+=report.candidates as u64;self.committed+=report.committed.len() as u64;self.deferred+=report.deferred as u64;
        self.empty_commits+=report.empty_commits as u64;
        self.returned_changed+=report.returned_changed as u64;self.returned_same+=report.returned_same as u64;
        self.dependence_sum+=report.dependence_sum;self.dependence_max=self.dependence_max.max(report.dependence_max);
        self.committed_dependence_sum+=report.committed_dependence_sum;
        self.kept_fields+=report.kept_fields as u64;
        for (total, count) in self.revised_units.iter_mut().zip(report.revised_units) { *total += count as u64; }
        self.drawn_same_units += report.drawn_same_units as u64;
        self.drawn_changed_units += report.drawn_changed_units as u64;
        self.committed_same_units += report.committed_same_units as u64;
        self.committed_changed_units += report.committed_changed_units as u64;
        self.candidate_sum+=report.candidate_sum;self.drawn_facts+=drawn as u64;
        self.positive_hidden+=report.positive_hidden as u64;
        for (value,sum,calls) in [(report.best_positive,&mut self.best_positive_sum,&mut self.best_positive_calls),
            (report.best_empty,&mut self.best_empty_sum,&mut self.best_empty_calls)] {
            if let Some(value)=value {*sum+=value;*calls+=1;}
        }
    }
    fn add(&mut self,other:&Self) {
        self.trajectories+=other.trajectories;self.hidden+=other.hidden;self.width+=other.width;self.revealed+=other.revealed;
        self.preopening_slots+=other.preopening_slots;self.openings+=other.openings;self.slot_calls+=other.slot_calls;
        self.due+=other.due;
        self.natural_stops+=other.natural_stops;self.call_caps+=other.call_caps;self.capacity_exits+=other.capacity_exits;
        self.deadline_exits+=other.deadline_exits;self.capacity_reached+=other.capacity_reached;self.pressure.extend_from_slice(&other.pressure);
        self.remasked+=other.remasked;self.remasked_positive+=other.remasked_positive;self.candidates+=other.candidates;
        self.committed+=other.committed;self.deferred+=other.deferred;self.empty_commits+=other.empty_commits;
        self.returned_changed+=other.returned_changed;self.returned_same+=other.returned_same;
        self.dependence_sum+=other.dependence_sum;self.dependence_max=self.dependence_max.max(other.dependence_max);
        self.committed_dependence_sum+=other.committed_dependence_sum;
        self.kept_fields+=other.kept_fields;
        for (total, count) in self.revised_units.iter_mut().zip(other.revised_units) { *total += count; }
        self.drawn_same_units += other.drawn_same_units;
        self.drawn_changed_units += other.drawn_changed_units;
        self.committed_same_units += other.committed_same_units;
        self.committed_changed_units += other.committed_changed_units;
        self.candidate_sum+=other.candidate_sum;self.drawn_facts+=other.drawn_facts;self.soft_mask.add(&other.soft_mask);
        if let Some(draws)=other.pooled_drawn_facts {*self.pooled_drawn_facts.get_or_insert(0)+=draws;}
        self.positive_hidden+=other.positive_hidden;
        self.best_positive_sum+=other.best_positive_sum;self.best_positive_calls+=other.best_positive_calls;
        self.best_empty_sum+=other.best_empty_sum;self.best_empty_calls+=other.best_empty_calls;
        self.call_ms+=other.call_ms;self.readout_ms+=other.readout_ms;
    }
}

#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RefinementDiagnostics {pub documents:u64,pub steps:Vec<StepStatistics>}
impl RefinementDiagnostics {
    pub fn add(&mut self,other:&Self){
        self.documents+=other.documents;
        for incoming in &other.steps {
            match self.steps.iter_mut().find(|step|step.step==incoming.step) {
                Some(step)=>step.add(incoming),
                None=>self.steps.push(incoming.clone()),
            }
        }
        self.steps.sort_by_key(|step|step.step);
    }
    pub fn report(&self)->Value{
        json!({"documents":self.documents,"steps":self.steps,
            "semantics":"H070_frozen_preopening_normalized_count_law;four_keyed_count_draws;adaptive_births_and_clock;unit_temperature_weighted_joint_over_materialized_slots;coupled_revisions_at_scheduled_calls;local_revisable_empty;supplied_fields_fixed;full_legal_soft_masks;first_and_actual_terminal_legal_readout;deadline_without_readout_is_failure",
            "candidate_selection":crate::config::CANDIDATE_SELECTION_POLICY,
            "fact_probability":"frequency_of_the_canonical_fact_over_the_trajectories_final_documents;uncalibrated;not_fact_correctness",
            "decision":"exact_expected_f1_maximiser_over_the_pooled_final_documents_dembczynski_2011"})
    }
}
