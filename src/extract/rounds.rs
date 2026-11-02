//! Final selected-tuple readouts and scalar diagnostics of ten GPU refinement rounds.
use dre_text::ByteSpan;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
#[derive(Clone,Debug,Serialize,PartialEq,Eq)]
pub struct RoundFact {
    pub query:usize,pub subject_span:Option<ByteSpan>,pub object_span:Option<ByteSpan>,
    pub predicate_id:String,pub emitted:bool,
}
/// Candidate coordinates are materialized only at the final round; this readout
/// never fabricates intermediate winners from the soft-feedback episode.
#[derive(Clone,Debug,Serialize,PartialEq,Eq)]
pub struct RoundReadout {pub round:usize,pub facts:Vec<RoundFact>,pub mentions:Vec<ByteSpan>}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RoundStatistics {
    pub round:usize,pub executed_slots:u64,
    pub invalid_draws:u64,pub total_draws:u64,pub probability_clamps:u64,
}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RefinementDiagnostics {
    pub slots:u64,pub executed_round_sum:u64,pub rounds:Vec<RoundStatistics>,
}
impl RefinementDiagnostics {
    pub fn add(&mut self,other:&Self){
        self.slots+=other.slots;self.executed_round_sum+=other.executed_round_sum;
        for incoming in &other.rounds {
            if let Some(round)=self.rounds.iter_mut().find(|round|round.round==incoming.round) {
                round.executed_slots+=incoming.executed_slots;
                round.invalid_draws+=incoming.invalid_draws;round.total_draws+=incoming.total_draws;
                round.probability_clamps+=incoming.probability_clamps;
            }else{self.rounds.push(incoming.clone());}
        }
        self.rounds.sort_by_key(|round|round.round);
    }
    pub fn report(&self)->Value{
        json!({"slots":self.slots,"mean_executed_rounds":(self.slots>0).then(||self.executed_round_sum as f64/self.slots as f64),
            "rounds":self.rounds,"semantics":"ten_actual_gpu_sampled_pool_rounds;complete_tuple_softfeedback;all_alternatives_revisable",
            "probability_clamps":self.rounds.iter().map(|round|round.probability_clamps).sum::<u64>(),
            "candidate_selection":crate::config::CANDIDATE_SELECTION_POLICY,
            "candidate_score":"uncalibrated_shared_whole_triplet_mlp_energy;not_probability_or_fact_correctness",
            "relation_confidence":"complete_raw_tuple_event_probability;uncalibrated;not_fact_correctness"})
    }
}
