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

/// One measured call. The model's law is the call's circuit at temperature 1, the temperature it
/// is trained at (plan §A2.1, §A4 "training is at 1"); the `decoding` pair is the same call at the
/// decoding temperature γ, the circuit the extraction draws from (ψ^{1/γ}, S2 §5).
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct GoldCall {
    pub call: usize,
    /// Exact log P(labelled facts) at temperature 1: the exhaustive event on an exhaustive
    /// document, otherwise the labelled facts ⊂ the document as an ordered subsequence with no
    /// negative present.
    pub log_probability: f64,
    /// The posterior draw at temperature 1: the slot of each labelled fact.
    pub positions: Vec<usize>,
    /// Revealed fields of the measured state (predicted and supplied).
    pub revealed_fields: usize,
    /// Exhaustive documents: the same −log P split by field kind.
    pub fields: Option<FieldBreakdown>,
    /// The decoding temperature γ and the same log P and split under it.
    pub decoding_temperature: f32,
    pub decoding_log_probability: f64,
    pub decoding_fields: Option<FieldBreakdown>,
    /// At temperature 1, the per-fact slot scores of `slot_scores` summed over the labelled facts:
    /// [at the fact's own source-order slot, at its best slot].
    pub slot_scores: Option<[f64; 2]>,
}

/// −log of the product of the five field marginals of fact `k`'s value sets at slot j (each
/// field's all-hidden marginal of "slot j holds a fact with a value in the set"; within-slot
/// coupling ignored), for every labelled fact, at its own slot k and at the slot of largest
/// product: the old head's per-triple slot measure (soft-mask-b `fixed_target_gold_log_p` and
/// `rematched_gold_log_p`) in field-marginal form. Measures whether the network puts gold facts
/// at their source-order slots or elsewhere.
fn slot_scores(call: &dre_relations::chain_circuit::ChainCall, gold: &[TupleSet]) -> [f64; 2] {
    use dre_relations::chain_circuit::ChainEvidence;
    let slots = call.documents()[0].slots.clone();
    let marginals = call.marginals(&[ChainEvidence::hidden(slots.len())]);
    let host = |tensor: burn::prelude::Tensor<3>| {
        let classes = tensor.dims()[2];
        (classes, tensor.into_data().convert::<f32>().to_vec::<f32>().expect("marginals"))
    };
    let fields = [host(marginals.relation)].into_iter().chain(marginals.endpoints.map(host)).collect::<Vec<_>>();
    let score = |set: &TupleSet, slot: usize| -> f64 {
        let mut values: Vec<Vec<usize>> = vec![set.relations.clone()];
        values.extend((0..2).map(|end| set.subjects.iter().map(|pair| pair[end]).collect()));
        values.extend((0..2).map(|end| set.objects.iter().map(|pair| pair[end]).collect()));
        fields.iter().zip(&values).map(|((classes, mass), values)| {
            let mut values = values.clone(); values.sort_unstable(); values.dedup();
            -values.iter().map(|&value| f64::from(mass[slots[slot] * classes + value])).sum::<f64>().ln()
        }).sum()
    };
    gold.iter().enumerate().fold([0.0, 0.0], |[own, best], (k, set)| {
        let at = (0..slots.len()).map(|slot| score(set, slot)).collect::<Vec<_>>();
        [own + if k < at.len() { at[k] } else { f64::INFINITY }, best + at.iter().copied().fold(f64::INFINITY, f64::min)]
    })
}

/// −log P(labelled facts) of an exhaustive document split along nested events: the count (positive
/// slots 0..L−1, END at L), then the relations, the subject endpoints, the object endpoints; each
/// increment as [nats, uniform nats] with the uniform guess's ln of the support size (ln(Q + 1) for
/// the count; per fact ln of the schema's relations, 2 ln of the source tokens per pair). The
/// endpoint steps reveal each field's value set, which bounds a fact with several alternative pairs
/// from below; `pair_coupling` is the rest: the exact −log P minus the last nested event's.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct FieldBreakdown {
    pub count: [f64; 2],
    pub relation: [f64; 2],
    pub subject: [f64; 2],
    pub object: [f64; 2],
    pub pair_coupling: f64,
}

fn field_breakdown(call: &dre_relations::chain_circuit::ChainCall, gold: &[TupleSet], slots: usize, exact: f64,
    [relations, tokens]: [usize; 2]) -> FieldBreakdown {
    use dre_relations::chain_circuit::{ChainEvidence,FieldEvidence};
    let labelled = gold.len();
    let mut evidence = ChainEvidence::hidden(slots);
    evidence.stopped_by = Some(labelled);
    evidence.continues_through = labelled.checked_sub(1);
    let mut nested = vec![evidence.clone()];
    let values = |list: Vec<usize>| { let mut list = list; list.sort_unstable(); list.dedup(); FieldEvidence::Values(list) };
    for fields in [[0, 0], [1, 2], [3, 4]] {
        for (slot, set) in gold.iter().enumerate() {
            for field in fields {
                evidence.fields[slot][field] = match field {
                    0 => values(set.relations.clone()),
                    1 | 2 => values(set.subjects.iter().map(|pair| pair[field - 1]).collect()),
                    _ => values(set.objects.iter().map(|pair| pair[field - 3]).collect()),
                };
            }
        }
        nested.push(evidence.clone());
    }
    // The call holds one document: one forward pass per nested event.
    let log = nested.iter().map(|event| f64::from(call.log_evidence(std::slice::from_ref(event)).into_data().convert::<f32>()
        .try_to_vec::<f32>().expect("nested log evidence")[0])).collect::<Vec<_>>();
    let (facts, relations, tokens) = (labelled as f64, (relations as f64).ln(), (tokens as f64).ln());
    FieldBreakdown { count: [-log[0], ((slots + 1) as f64).ln()], relation: [log[0] - log[1], facts * relations],
        subject: [log[1] - log[2], facts * 2.0 * tokens], object: [log[2] - log[3], facts * 2.0 * tokens],
        pair_coupling: log[3] - exact }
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
    /// The uniform guess's supports: the schema's relations and the source tokens.
    supports: [usize; 2],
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
        let supports = [config.ontology.relations.len() - 1, context.token_offsets[0].iter().flatten().count()];
        Ok(Self { gold, absent, supports, result })
    }
    pub(crate) fn measure(&mut self, call: usize, step: &TripletStep, state: &MaskedState) -> Result<(), String> {
        let documents = step.call.documents();
        if documents.len() != 1 { return Err("gold likelihood measures one chain document".into()); }
        let slots = documents[0].slots.len();
        let measure = |circuit: &dre_relations::chain_circuit::ChainCall| -> Result<_, String> {
            let draw = circuit.subsequence(&[self.gold.clone()], &[self.absent.clone()], &[self.result.exhaustive],
                &ChainUniforms::from_seed(MEASURE_SEED, documents))?;
            let log_probability = draw.log_probability[0];
            let fields = (self.result.exhaustive && self.gold.len() <= slots && log_probability.is_finite())
                .then(|| field_breakdown(circuit, &self.gold, slots, log_probability, self.supports));
            Ok((log_probability, draw.positions[0].clone(), fields))
        };
        let unit = step.call.untempered();
        let (log_probability, positions, fields) = measure(&unit)?;
        let (decoding_log_probability, _, decoding_fields) = measure(&step.call)?;
        if log_probability.is_nan() || decoding_log_probability.is_nan() { return Err("gold likelihood is not a number".into()); }
        let slot_scores = (!self.gold.is_empty()).then(|| slot_scores(&unit, &self.gold));
        let revealed_fields = state.revealed_indices().iter().chain(state.supplied_indices()).flatten().filter(|value| value.is_some()).count();
        self.result.calls.push(GoldCall { call, log_probability, positions, revealed_fields, fields,
            decoding_temperature: step.call.temperature(), decoding_log_probability, decoding_fields, slot_scores });
        Ok(())
    }
    pub(crate) fn finish(self) -> DocumentGoldLikelihood { self.result }
}
