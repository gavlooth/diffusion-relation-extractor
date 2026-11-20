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
/// A readout of pooled documents, one per trajectory: call 1 reads the first call's joint draws,
/// call K the final committed documents; both decide the output with the exact expected-F1
/// maximiser and the same document rules, so the two are comparable side by side (D9).
/// `chosen_size` is the size of the unconstrained expected-F1 output and `expected_f1` its
/// expected F1 under the pooled samples; `mentions` are the emitted facts' spans.
#[derive(Clone,Debug,Serialize,PartialEq)]
pub struct StepReadout {pub step:usize,pub facts:Vec<StepFact>,pub mentions:Vec<ByteSpan>,pub chosen_size:usize,pub expected_f1:f64}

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

/// What one reverse call did, summed over trajectories (`reverse::CallReport` per document).
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct StepStatistics {
    pub step:usize,
    /// Trajectories, Σ active block index, hidden fields of the active block at the call's start,
    /// the schedule's width w_k, revealed predicted fields of the active block at the start.
    pub trajectories:u64,pub block:u64,pub hidden:u64,pub width:u64,pub revealed:u64,
    /// Re-masked fields and of them positive values; candidates 𝒞; committed; deferred by δ.
    pub remasked:u64,pub remasked_positive:u64,pub candidates:u64,pub committed:u64,pub deferred:u64,
    /// Committed ∅ values, fields newly implied by them, committed fields that an earlier call had
    /// re-masked (with another value; with the same value).
    pub empty_commits:u64,pub implied:u64,pub returned_changed:u64,pub returned_same:u64,
    /// δ over the candidates (sum, maximum) and over the committed ones (sum).
    pub dependence_sum:f64,pub dependence_max:f64,pub committed_dependence_sum:f64,
    /// Re-masking competition: kept revealed fields (count, Σ c at commit, Σ held-row r now), the
    /// re-masked ones (Σ c at commit, Σ r now), and the candidates' Σ c.
    pub kept_fields:u64,pub kept_commit_sum:f64,pub kept_now_sum:f64,
    pub remasked_commit_sum:f64,pub remasked_now_sum:f64,pub candidate_sum:f64,
    /// The drawn fact count of the call's joint draws, summed.
    pub drawn_facts:u64,
    /// Hidden fields with a positive drawn value; the largest c among them and among the hidden ∅
    /// fields, and the score of the last place: sums and the calls that had one.
    pub positive_hidden:u64,pub best_positive_sum:f64,pub best_positive_calls:u64,
    pub best_empty_sum:f64,pub best_empty_calls:u64,pub place_cutoff_sum:f64,pub place_cutoff_calls:u64,
    /// Soft-mask strength λ and entropy of the hidden fields read through a soft mask (S1 Eq.(3)).
    pub soft_mask:SoftMaskStatistics,
}
impl StepStatistics {
    pub(crate) fn add_call(&mut self,report:&crate::reverse::CallReport,drawn:usize) {
        self.trajectories+=1;self.block+=report.block as u64;self.hidden+=report.hidden as u64;self.width+=report.width as u64;self.revealed+=report.revealed as u64;
        self.remasked+=report.remasked.len() as u64;self.remasked_positive+=report.remasked_positive as u64;
        self.candidates+=report.candidates as u64;self.committed+=report.committed.len() as u64;self.deferred+=report.deferred as u64;
        self.empty_commits+=report.empty_commits as u64;self.implied+=report.implied as u64;
        self.returned_changed+=report.returned_changed as u64;self.returned_same+=report.returned_same as u64;
        self.dependence_sum+=report.dependence_sum;self.dependence_max=self.dependence_max.max(report.dependence_max);
        self.committed_dependence_sum+=report.committed_dependence_sum;
        self.kept_fields+=report.kept_fields as u64;self.kept_commit_sum+=report.kept_commit_sum;self.kept_now_sum+=report.kept_now_sum;
        self.remasked_commit_sum+=report.remasked_commit_sum;self.remasked_now_sum+=report.remasked_now_sum;
        self.candidate_sum+=report.candidate_sum;self.drawn_facts+=drawn as u64;
        self.positive_hidden+=report.positive_hidden as u64;
        for (value,sum,calls) in [(report.best_positive,&mut self.best_positive_sum,&mut self.best_positive_calls),
            (report.best_empty,&mut self.best_empty_sum,&mut self.best_empty_calls),
            (report.place_cutoff,&mut self.place_cutoff_sum,&mut self.place_cutoff_calls)] {
            if let Some(value)=value {*sum+=value;*calls+=1;}
        }
    }
    fn add(&mut self,other:&Self) {
        self.trajectories+=other.trajectories;self.block+=other.block;self.hidden+=other.hidden;self.width+=other.width;self.revealed+=other.revealed;
        self.remasked+=other.remasked;self.remasked_positive+=other.remasked_positive;self.candidates+=other.candidates;
        self.committed+=other.committed;self.deferred+=other.deferred;self.empty_commits+=other.empty_commits;self.implied+=other.implied;
        self.returned_changed+=other.returned_changed;self.returned_same+=other.returned_same;
        self.dependence_sum+=other.dependence_sum;self.dependence_max=self.dependence_max.max(other.dependence_max);
        self.committed_dependence_sum+=other.committed_dependence_sum;
        self.kept_fields+=other.kept_fields;self.kept_commit_sum+=other.kept_commit_sum;self.kept_now_sum+=other.kept_now_sum;
        self.remasked_commit_sum+=other.remasked_commit_sum;self.remasked_now_sum+=other.remasked_now_sum;
        self.candidate_sum+=other.candidate_sum;self.drawn_facts+=other.drawn_facts;self.soft_mask.add(&other.soft_mask);
        self.positive_hidden+=other.positive_hidden;
        self.best_positive_sum+=other.best_positive_sum;self.best_positive_calls+=other.best_positive_calls;
        self.best_empty_sum+=other.best_empty_sum;self.best_empty_calls+=other.best_empty_calls;
        self.place_cutoff_sum+=other.place_cutoff_sum;self.place_cutoff_calls+=other.place_cutoff_calls;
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
            "semantics":"blocks_of_32_chain_positions;block_steps_calls_per_block;completed_blocks_fixed;exact_joint_chain_draw_at_decoding_temperature;confidence_and_held_row_leave_one_out_ranked_together_within_the_active_block;schedule_width_ceil_block_hidden_over_block_calls_left;candidates_below_dependence_threshold_commit_else_the_lowest;revealed_empty_implies_the_tail;block_last_call_commits_every_hidden_field_of_the_block;next_block_opens_unless_the_list_ended",
            "candidate_selection":crate::config::CANDIDATE_SELECTION_POLICY,
            "fact_probability":"frequency_of_the_canonical_fact_over_the_trajectories_final_documents;uncalibrated;not_fact_correctness",
            "decision":"exact_expected_f1_maximiser_over_the_pooled_final_documents_dembczynski_2011"})
    }
}
