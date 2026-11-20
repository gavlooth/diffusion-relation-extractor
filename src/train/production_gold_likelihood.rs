//! Validation-only gold likelihood of one extracted document on its actual call frames (D9):
//! the exact −log P(labelled facts) under each measured call's circuit (plan §A1.7): on an
//! exhaustive document of its exhaustive event (facts at slots 0..L−1, END at L), otherwise of the
//! labelled-subsequence event with the known negatives absent; with the alignment and alternatives
//! its posterior draws. The same gold tuple sets and absence sets as training (`chain_gold`).
//! Nothing here samples extraction state or changes output.
use super::*;
use dre_relations::chain_circuit::{ChainUniforms,TupleSet};
use dre_relations::field_state::{FieldReference,MaskedState};
use dre_relations::pointer::SourcePointerContext;
use dre_relations::triplet_head::TripletStep;
use dre_relations::SlotPlan;

/// The posterior draw's seed: fixed, so every checkpoint reports the same draw stream.
const MEASURE_SEED: u64 = 0x676f_6c64;

/// The gold facts in source order as one canonical assignment each (the first alternative), for a
/// document on row 0 with `capacity` slots: the clean exhaustive target of the count score.
pub(crate) fn canonical_gold_prefix(config: &RelationExtractorConfig, example: &ProductionExample,
    context: &SourcePointerContext, capacity: usize) -> Result<Vec<FieldAssignment>, String> {
    let document = Document { example: 0, row: 0, document: 0, first_token: 0 };
    Ok(gold_triplets(example, config, context, &document, capacity)?.iter().map(|gold| {
        let first = &gold.alternatives[0];
        FieldAssignment { relation: gold.label, endpoints: std::array::from_fn(|field|
            PointerEndpoint { token: first.tokens[field + 1], byte_offset: first.bytes[field] }) }
    }).collect())
}

/// One measured call.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct GoldCall {
    pub call: usize,
    /// Exact log P(labelled facts): the exhaustive event on an exhaustive document, otherwise the
    /// labelled facts ⊂ the document as an ordered subsequence with no negative present.
    pub log_probability: f64,
    /// The posterior draw: the slot of each labelled fact.
    pub positions: Vec<usize>,
    /// Revealed fields of the measured state (predicted and supplied).
    pub revealed_fields: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct DocumentGoldLikelihood {
    pub labelled_facts: usize,
    pub absent_sets: usize,
    pub exhaustive: bool,
    pub calls: Vec<GoldCall>,
}

pub(crate) struct GoldLikelihoodRun {
    gold: Vec<TupleSet>,
    absent: Vec<TupleSet>,
    result: DocumentGoldLikelihood,
}

impl GoldLikelihoodRun {
    /// One document on a one-document plan (`SlotPlan::logical` with slots 0..Q); the reference
    /// is the plan's field support, unused by the subsequence event.
    pub(crate) fn new(config: &RelationExtractorConfig, example: &ProductionExample, plan: &SlotPlan,
        context: &SourcePointerContext, _reference: &FieldReference) -> Result<Self, String> {
        if plan.batch() != 1 || plan.documents_in_row(0) != 1 { return Err("gold likelihood measures one document".into()); }
        let (gold, absent) = chain_gold(example, config, context, 0, 0, 0)?;
        let result = DocumentGoldLikelihood { labelled_facts: gold.len(), absent_sets: absent.len(),
            exhaustive: exhaustive_source(&example.record.source), calls: Vec::new() };
        Ok(Self { gold, absent, result })
    }
    pub(crate) fn measure(&mut self, call: usize, step: &TripletStep, state: &MaskedState) -> Result<(), String> {
        let documents = step.call.documents();
        if documents.len() != 1 { return Err("gold likelihood measures one chain document".into()); }
        let draw = step.call.subsequence(&[self.gold.clone()], &[self.absent.clone()], &[self.result.exhaustive],
            &ChainUniforms::from_seed(MEASURE_SEED, documents));
        let log_probability = draw.log_probability[0];
        if log_probability.is_nan() { return Err("gold likelihood is not a number".into()); }
        let revealed_fields = state.revealed_indices().iter().chain(state.supplied_indices()).flatten().filter(|value| value.is_some()).count();
        self.result.calls.push(GoldCall { call, log_probability, positions: draw.positions[0].clone(), revealed_fields });
        Ok(())
    }
    pub(crate) fn finish(self) -> DocumentGoldLikelihood { self.result }
}
