//! Count score of the chain's stop law: −log P(C = L | s) at a document's true count L, for an
//! exhaustively annotated document (the count is the chain's stopping time, plan §A1.2). The clean
//! target is the canonical gold prefix (slots at or above L are EMPTY); the states are the
//! all-hidden state and one keyed masked corruption of that target at every nonterminal time
//! j = 1..K−1 (each field hidden iff its keyed reveal time u ≤ j, no soft mask). Corruptions are
//! keyed by the document and time only, so every checkpoint scores the same states. The scored law
//! is conditioned on the revealed fields of the state, never on the observed count. The start law
//! is the geometric count of the stop weights' initialisation, hazard 1/(1 + mean C) (plan §B4).
//! Nothing here changes extraction.
use super::*;
use dre_relations::field_state::FieldAssignment;
use dre_relations::triplet_head::TRIPLET_STEPS;
use dre_relations::triplet::indexed_uniform;
use crate::train::production_loop::gold_likelihood::canonical_gold_prefix;

/// Channel of the keyed reveal times of the masked corruption.
const REVEAL_TIME_CHANNEL:usize=44;

/// One document's count scores (natural logarithms).
#[derive(Debug,Clone,Serialize)]
pub struct DocumentCountScore {
    /// True count L: distinct positive gold facts.
    pub count:usize,
    /// Chain slots Q, the capacity of the count.
    pub capacity:usize,
    pub tokens:usize,
    /// −log P(C = L | all-hidden state).
    pub hidden_nll:f64,
    /// −log P(C = L) under the geometric start law truncated at Q.
    pub start_law_nll:f64,
    /// −log P(C = L | s_j) for j = 1..K−1, in time order.
    pub corrupted_nll:Vec<f64>,
}

/// Whether field `field` of slot `slot` is revealed at time j: its keyed reveal time
/// u ∈ {1..K} exceeds j (P = 1 − j/K).
fn revealed_at(seed:u64,key:u64,slot:usize,field:usize,time:usize)->bool {
    let reveal=(f64::from(indexed_uniform(seed,key,0,slot,field,REVEAL_TIME_CHANNEL))*TRIPLET_STEPS as f64) as usize+1;
    reveal>time
}

/// −log P(C = L) of the geometric count with hazard h = 1/(1 + mean C) truncated at Q:
/// P(C = c) = (1 − h)^c h for c < Q and (1 − h)^Q at Q.
pub(crate) fn start_law_nll(mean_facts:f64,count:usize,capacity:usize)->f64 {
    let hazard=1.0/(1.0+mean_facts);
    let tail=count as f64*(1.0-hazard).ln();
    -(if count<capacity {tail+hazard.ln()} else {tail})
}

impl Extractor {
    pub(crate) fn count_score(&self,example:&ProductionExample,relations:&Tensor<2>)->Result<DocumentCountScore,ExtractError>{
        let output=|error:String|ExtractError::Output(error);
        let ontology=PreparedExtractionOntology::native(&self.config,&example.output_schema)?;
        let raw=example.record.text.as_bytes();
        let source=SourceText::from_bytes(raw).map_err(|e|ExtractError::InvalidUtf8{valid_up_to:e.valid_up_to})?;
        let frame=self.document_frame(&source,None)?;
        let CanvasFrame{plan,context,domains,slots,reference}=self.canvas_frame(&frame,&ontology,frame.queries,CanvasEnd::Cap)?;
        let DocumentFrame{tokenized,source_context,cache,queries,..}=frame;
        let clean=canonical_gold_prefix(&self.config,example,&source_context,queries).map_err(output)?;
        let count=clean.len();
        let mut identity=example.record.id.as_bytes().to_vec();identity.extend_from_slice(&sha256(raw));identity.extend_from_slice(ontology.identity.as_bytes());
        let key=u64::from_le_bytes(sha256(&identity)[..8].try_into().expect("eight hash bytes"));
        let seed=self.config.train.sampling_seed;
        let labels=ontology.labels.len();
        let score=|state:&MaskedState|->Result<f64,ExtractError>{
            let step=self.model.denoiser.step(&plan,&slots,&cache,&context,relations,&domains,state,&reference,1.0).map_err(output)?;
            let evidence=state.to_chain_evidence(step.call.documents());
            let law=f64::from(step.call.marginals(&evidence).stop.slice([0..1,count..count+1]).into_scalar::<f32>());
            let nll=-law.ln();
            if nll.is_nan(){return Err(ExtractError::Output(format!("count score is not a number in {}",example.record.id)));}
            Ok(nll)
        };
        let hidden_nll=score(&MaskedState::hidden(&plan,&domains,&reference,labels,ontology.no_relation).map_err(output)?)?;
        let empty=FieldAssignment{relation:ontology.no_relation,endpoints:[PointerEndpoint{token:0,byte_offset:0};4]};
        let mut corrupted_nll=Vec::with_capacity(TRIPLET_STEPS-1);
        for time in 1..TRIPLET_STEPS {
            // Slots at or above L are EMPTY; the first of them with a revealed field implies the rest.
            let first_empty=(count..queries).find(|&slot|(0..CHAIN_FIELDS).any(|field|revealed_at(seed,key,slot,field,time)));
            let mut assignments=vec![None;queries];let mut reveal=vec![[false;CHAIN_FIELDS];queries];
            for slot in 0..first_empty.map_or(count,|slot|slot+1) {
                if slot>=count&&Some(slot)!=first_empty {continue;}
                assignments[slot]=Some(clean.get(slot).cloned().unwrap_or_else(||empty.clone()));
                reveal[slot]=std::array::from_fn(|field|revealed_at(seed,key,slot,field,time));
            }
            let state=MaskedState::revealed(&plan,&domains,&reference,labels,ontology.no_relation,&assignments,&reveal).map_err(output)?;
            corrupted_nll.push(score(&state)?);
        }
        Ok(DocumentCountScore{count,capacity:queries,tokens:tokenized.len(),hidden_nll,
            start_law_nll:start_law_nll(self.config.denoiser.mean_facts,count,queries),corrupted_nll})
    }
}
