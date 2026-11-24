//! One homogeneous hidden Markov chain per document over every slot's five fields
//! (plan §A1.2). Positions run R, s₀, s₁, o₀, o₁ of slot 0, then slot 1, … in gold
//! source order. One transition W is shared by every edge between positive states;
//! an absorbing END state is entered only at slot boundaries through a stop node
//! with per-state weights s(z) and a per-slot stop gate (Eq. (11)). Leaves follow
//! Eq. (10): g(v) ∝ π_z(v) ψ(v)^{1/γ} over the slot's positive support; END emits
//! EMPTY and ⊥ with probability one, so the number of facts is the stopping time.
//!
//! The chain's documents are read from the encoder context: every physical row is
//! split into its documents by `slot_documents`, each document's slots in row order.
//! Every per-document list in this module (evidence, uniforms, samples, scores)
//! follows `ChainCall::documents()`.
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;

use crate::chain_kernels::{ChainInputs, Intrinsic, Transfer, log_product};
pub use crate::plan::{BLOCK_POSITIONS, CanvasEnd};
use crate::plan::{boolean, float, int};
use crate::pointer::SourcePointerContext;

/// Fields of a slot in chain order.
pub const CHAIN_FIELDS: usize = 5;
pub const RELATION: usize = 0;

#[derive(Config, Debug)]
pub struct ChainCircuitConfig {
    pub hidden: usize,
    #[config(default = 1024)]
    pub states: usize,
    /// Eq. (11) gate groups per axis (S2 Table 5: 32).
    #[config(default = 32)]
    pub gate_groups: usize,
}

impl ChainCircuitConfig {
    /// `mean_facts` is the mean fact count of the exhaustive training documents; the
    /// stop weights start at the maximum-likelihood constant hazard 1/(1 + mean C)
    /// of a geometric count (plan §B4).
    pub fn init(&self, mean_facts: f64, device: &Device) -> ChainCircuit {
        assert!(self.hidden > 0 && self.states > 0 && self.gate_groups > 0);
        assert_eq!(self.states % self.gate_groups, 0, "gate groups must divide the states (b = S/G)");
        assert!(mean_facts.is_finite() && mean_facts >= 0.0);
        let small = Initializer::Normal { mean: 0.0, std: 0.01 / (self.hidden as f64).sqrt() };
        let projection = || LinearConfig::new(self.hidden, self.states).with_bias(false)
            .with_initializer(small.clone()).init(device);
        let uniform = -(self.states as f32).ln();
        let hazard = 1.0 / (1.0 + mean_facts);
        let stop_logit = (hazard / (1.0 - hazard)).ln() as f32;
        ChainCircuit {
            initial: Param::from_tensor(Tensor::full([self.states], uniform, device)),
            transition: Param::from_tensor(Tensor::full([self.states, self.states], uniform, device)),
            stop: Param::from_tensor(Tensor::full([self.states], stop_logit, device)),
            stop_initial: Param::from_tensor(Tensor::full([1], stop_logit, device)),
            relation_projection: projection(),
            endpoint_projection: std::array::from_fn(|_| projection()),
            gate_groups: self.gate_groups,
        }
    }
}

/// Intrinsic ω (ρ, W, s, s₀; trained by Eq. (9) flows) and the leaf projections
/// w^R, w^f (trained with the network).
#[derive(Module, Debug)]
pub struct ChainCircuit {
    /// log ρ `[S]`, normalised.
    pub initial: Param<Tensor<1>>,
    /// log W `[S,S]`, rows normalised; every positive-state edge.
    pub transition: Param<Tensor<2>>,
    /// logit s(z) `[S]`: stop at a slot boundary after state z.
    pub stop: Param<Tensor<1>>,
    /// logit s₀ `[1]`: stop before slot 0.
    pub stop_initial: Param<Tensor<1>>,
    /// w^R: H → S, applied to the encoded relation definitions.
    pub relation_projection: Linear,
    /// w^f for s₀, s₁, o₀, o₁: H → S, applied to the encoder's source values.
    pub endpoint_projection: [Linear; 4],
    pub gate_groups: usize,
}

/// Byte conditionals inside an endpoint token, unchanged from the head: per field
/// queries `[4,D·Q,C]` and the source term `[D,N+1,C]`. The chain draws and scores
/// token coordinates; the byte factor Σ_b P(b|t)^{1/γ} of the leaf ψ(t)·P(b|t) enters the
/// token's potential (`ChainCall::byte_sums`), and the byte inside a drawn token follows
/// P(b|t)^{1/γ} normalised (`tempered_law`).
#[derive(Debug, Clone)]
pub struct ByteConditionals {
    pub queries: Tensor<3>,
    pub source: Tensor<3>,
}

/// κλ log m for hidden fields (soft evidence after normalisation, plan §A2.5 (ii)).
/// Applied only at fields hidden in the conditioning state. `relation_empty` and
/// `endpoint_missing` are the factors of EMPTY and ⊥, carried by END.
#[derive(Debug, Clone)]
pub struct FieldLogFactors {
    /// `[D,Q,|R|]` positive relations.
    pub relation: Tensor<3>,
    /// `[D,Q]` EMPTY.
    pub relation_empty: Tensor<2>,
    /// `[D,Q,N+1]` per endpoint field, NONE included.
    pub endpoints: [Tensor<3>; 4],
    /// `[D,Q,4]` ⊥ per endpoint field.
    pub endpoint_missing: Tensor<3>,
}

/// What WP2's head produces at every call, for all Q slots.
#[derive(Debug, Clone)]
pub struct HeadOutputs {
    /// `[|R|,H]` encoded relation definitions (e_r of the relation leaf).
    pub relations: Tensor<2>,
    /// `[D,Q,|R|]` log ψ; −∞ outside the document's domain and at the inventory's
    /// no-relation index (EMPTY is carried by END, never by ψ).
    pub relation_log_potential: Tensor<3>,
    /// `[D,Q,N+1]` log ψ incl. NONE; −∞ on padding and other documents; no ⊥.
    pub endpoint_log_potential: [Tensor<3>; 4],
    pub byte_conditionals: ByteConditionals,
    /// `[D,Q,G,G]` Eq. (11) log-gates on the edges into and inside slot i.
    pub transition_log_gates: Tensor<4>,
    /// `[D,Q,G]` stop log-gates per row group at the boundary before slot i; unused
    /// at each document's first slot.
    pub stop_log_gates: Tensor<3>,
    /// `[D,Q,G+1]` ρ group gates, then the s₀ gate, read at each document's first
    /// slot (a physical row may pack several documents; other slots are unused).
    pub initial_log_gates: Tensor<3>,
    /// κλ log m per hidden field; None at call 1.
    pub virtual_evidence: Option<FieldLogFactors>,
}

/// One document of the call: its physical row and its slots in chain order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainDocument {
    pub row: usize,
    pub slots: Vec<usize>,
}

/// Evidence on one field: hidden, or a canonical set of positive coordinates
/// (alias boundaries summed once). Relation coordinates index `relations`;
/// endpoint coordinates index the source axis with NONE at N.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldEvidence { Hidden, Values(Vec<usize>) }

/// A set of positive tuples: relation set × subject (start, end) pairs × object
/// (start, end) pairs; mention alternatives of one fact factorise at the s₁ → o₀ edge.
/// Pairs inside one list must be distinct, so the set is a disjoint union.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TupleSet {
    pub relations: Vec<usize>,
    pub subjects: Vec<[usize; 2]>,
    pub objects: Vec<[usize; 2]>,
}

/// The variable c of plan §A1.7 on a document with labelled facts at known slots:
/// every gap slot before `positions[k]` avoids `facts[k]`. Absence of 𝒩 is in
/// `ChainEvidence::absent` of the same evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GapConstraint {
    pub facts: Vec<TupleSet>,
    pub positions: Vec<usize>,
}

/// Evidence for one document (chain order of its slots).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainEvidence {
    pub fields: Vec<[FieldEvidence; CHAIN_FIELDS]>,
    /// A revealed EMPTY at slot e: the chain stopped at a boundary ≤ e.
    pub stopped_by: Option<usize>,
    /// A revealed positive field at slot i: the chain continues through boundary i.
    pub continues_through: Option<usize>,
    /// Known-false tuples 𝒩: no slot holds any of them.
    pub absent: Vec<TupleSet>,
    pub gap_constraint: Option<GapConstraint>,
    /// Supplied entity mentions (S0 mode 1, plan §A1.6): every positive slot's
    /// (s₀, s₁) and (o₀, o₁) is one of these (start, end) token pairs. Exact as the
    /// pair transfer Σ_m D_{s₀}(m.start) W D_{s₁}(m.end); revealed endpoint fields
    /// restrict the pairs further. Pairs must be distinct.
    pub supplied_mentions: Option<Vec<[usize; 2]>>,
}

impl ChainEvidence {
    /// Every field hidden, nothing known about the count.
    pub fn hidden(slots: usize) -> Self {
        Self { fields: vec![std::array::from_fn(|_| FieldEvidence::Hidden); slots], stopped_by: None,
            continues_through: None, absent: Vec::new(), gap_constraint: None, supplied_mentions: None }
    }
}

/// Identifies one field of one document's slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldRef { pub slot: usize, pub field: usize }

/// Detached uniforms for exact draws, one stream per document. A draw consumes
/// at most `ChainUniforms::per_document(slots)` values.
#[derive(Debug, Clone)]
pub struct ChainUniforms { pub documents: Vec<Vec<f64>> }

/// One joint draw per document: the number of facts and each fact's five
/// coordinates; slots from `count` on are EMPTY. On an open canvas (H054) a count equal to
/// the document's slot count means "the list continues past the canvas", not a stop: no
/// EMPTY is drawn, and the last slot's fields past the edge are the canvas's draw of
/// unobserved positions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainSample { pub documents: Vec<DocumentSample> }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentSample {
    pub count: usize,
    pub facts: Vec<[usize; CHAIN_FIELDS]>,
}

/// Exact marginals under a condition. Positive masses are joint with "the slot
/// holds a fact"; `empty` is P(slot is EMPTY); `stop` is the law of the count.
#[derive(Debug, Clone)]
pub struct FieldMarginals {
    /// `[D,Q,|R|]`
    pub relation: Tensor<3>,
    /// `[D,Q,N+1]` per endpoint field.
    pub endpoints: [Tensor<3>; 4],
    /// `[D,Q]`
    pub empty: Tensor<2>,
    /// `[Dd,Qm+1]` per chain document (order of `ChainCall::documents()`): P(count = c);
    /// entries past a document's slot count are zero. On an open canvas the entry at the slot
    /// count is P(count ≥ slot count), the mass that continues past the canvas (H054).
    pub stop: Tensor<2>,
    /// `[Dd]` log Z of the condition per chain document.
    pub log_evidence: Tensor<1>,
}

/// Held log ψ rows of revealed predicted fields (plan §A4.5), same shapes as the
/// head's potentials, with per-document flags of the fields that have one, and the byte
/// sums of the calls the endpoint rows were held at (`ChainCall::byte_sums`; None at γ = 1).
#[derive(Debug, Clone)]
pub struct HeldRows {
    pub relation: Tensor<3>,
    pub endpoints: [Tensor<3>; 4],
    pub held: Vec<Vec<[bool; CHAIN_FIELDS]>>,
    pub byte_sums: Option<[Tensor<3>; 4]>,
}

/// Per document, per slot and field: `confidence` c_i = log C(x̂_i | revealed) for
/// fields hidden in the condition (EMPTY and ⊥ of slots past the drawn count score
/// log P(count ≤ slot)); `remask` r_f = held-row leave-one-out log probability of a
/// revealed predicted field's value.
#[derive(Debug, Clone)]
pub struct CallScores {
    pub confidence: Vec<Vec<[Option<f64>; CHAIN_FIELDS]>>,
    pub remask: Vec<Vec<[Option<f64>; CHAIN_FIELDS]>>,
}

/// Eq. (9) flows (expected edge counts) of one evidence, summed over documents with
/// the caller's weights: transition `[S,S]` over every positive edge, initial `[S]`,
/// stop and continue `[S]` per state, and the slot-0 stop / continue pair `[2]`.
#[derive(Debug, Clone)]
pub struct FlowSet {
    pub initial: Tensor<1>,
    pub transition: Tensor<2>,
    pub stop: Tensor<1>,
    pub cont: Tensor<1>,
    pub stop_initial: Tensor<1>,
}

/// F⁺ from target ∧ condition, F⁻ from the condition (S2 Algorithm 2).
#[derive(Debug, Clone)]
pub struct ChainFlows { pub positive: FlowSet, pub negative: FlowSet }

pub use crate::chain_likelihood::EventFlowLeaves;
pub use crate::chain_queries::ConditionPass;

/// Exact −log P(E) of the labelled facts as an ordered subsequence avoiding 𝒩
/// (plan §A1.7), and one posterior draw of the alignment and each fact's alternative.
#[derive(Debug, Clone)]
pub struct SubsequenceDraw {
    /// Per document log P(E).
    pub log_probability: Vec<f64>,
    /// Per document the slot p_k of each labelled fact.
    pub positions: Vec<Vec<usize>>,
    /// Per document each labelled fact's drawn tuple: relation, subject pair, object pair.
    pub alternatives: Vec<Vec<[usize; CHAIN_FIELDS]>>,
}

/// Soft evidence gathered to the chain's documents: κλ log m per field value
/// `[Dd,Qm,V_f]` and each field's EMPTY / ⊥ factor `[Dd,Qm,5]`.
#[derive(Debug, Clone)]
pub(crate) struct VirtualEvidence {
    pub values: [Tensor<3>; CHAIN_FIELDS],
    pub end: Tensor<3>,
}

/// One circuit call: the leaf tables and gates of this network pass at temperature γ,
/// gathered per document (Dd documents, Qm slots, past a document's count its last
/// slot repeated and never reached).
#[derive(Debug, Clone)]
pub struct ChainCall {
    pub(crate) documents: Vec<ChainDocument>,
    /// Q_d per document.
    pub(crate) counts: Vec<usize>,
    /// How each document's computed chain ends: the cap, or an open canvas end (H054).
    pub(crate) ends: Vec<CanvasEnd>,
    /// log ψ / γ `[Dd,Qm,V_f]` in field order R, s₀, s₁, o₀, o₁.
    pub(crate) potentials: [Tensor<3>; CHAIN_FIELDS],
    /// log π (unnormalised, its normaliser cancels in Eq. (10)) `[Dd,V_f,S]`.
    pub(crate) tables: [Tensor<3>; CHAIN_FIELDS],
    /// exp of the transition log-gates `[Dd,Qm,G,G]`.
    pub(crate) gates: Tensor<4>,
    pub(crate) stop_gates: Tensor<3>,
    pub(crate) initial_gates: Tensor<2>,
    pub(crate) stop_initial_gate: Tensor<1>,
    pub(crate) virtual_evidence: Option<VirtualEvidence>,
    /// Stored ω, detached: log ρ, log W, stop logits.
    pub(crate) log_initial: Tensor<1>,
    pub(crate) log_transition: Tensor<2>,
    pub(crate) stop: Tensor<1>,
    pub(crate) stop_initial: Tensor<1>,
    pub(crate) groups: usize,
    /// Physical rows and slots per row of the head's tensors; γ of this call.
    pub(crate) rows: usize,
    pub(crate) queries: usize,
    pub(crate) temperature: f32,
    /// log Σ_b P(b|t)^{1/γ} per endpoint field `[rows, queries, N+1]` (head layout), folded into
    /// the endpoint potentials; None at γ = 1, where it is zero.
    pub(crate) byte_sums: Option<[Tensor<3>; 4]>,
}

/// log Σ_b P(b|t)^{1/γ} per endpoint field, owner and token `[rows, queries, N+1]`: the leaf is
/// ψ(t)·P(b|t) and S2 §5 tempers the whole potential, so the token's leaf at γ carries
/// ψ(t)^{1/γ}·Σ_b P(b|t)^{1/γ}. Zero at a token without bytes (NONE, padding).
fn tempered_byte_sums(bytes: &ByteConditionals, outside: &Tensor<3, Bool>, rows: usize, queries: usize, temperature: f32)
    -> [Tensor<3>; 4] {
    let [_, width, classes] = bytes.source.dims();
    let source = bytes.source.clone().detach().reshape([rows, 1, width, classes]);
    let outside = outside.clone().reshape([rows, 1, width, classes]).expand([rows, queries, width, classes]);
    let bare = outside.clone().all_dim(3);
    std::array::from_fn(|field| {
        let query = bytes.queries.clone().detach().slice([field..field + 1]).reshape([rows, queries, 1, classes]);
        let logits = (query + source.clone()).mask_fill(outside.clone(), f32::NEG_INFINITY)
            .mask_fill(bare.clone().expand([rows, queries, width, classes]), 0.0);
        let tempered = burn::tensor::activation::log_softmax(logits, 3) / f64::from(temperature);
        let maximum = tempered.clone().max_dim(3);
        ((tempered - maximum.clone()).exp().sum_dim(3).log() + maximum).mask_fill(bare.clone(), 0.0).reshape([rows, queries, width])
    })
}

/// The law ∝ exp(w/γ) of candidates with log-weights `w` (the byte inside a drawn token at
/// temperature γ: P(b|t)^{1/γ} normalised).
pub fn tempered_law(log_weights: &[f64], temperature: f32) -> Vec<f64> {
    let top = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mass: Vec<f64> = log_weights.iter().map(|weight| ((weight - top) / f64::from(temperature)).exp()).collect();
    let total: f64 = mass.iter().sum();
    mass.into_iter().map(|m| m / total).collect()
}

/// Repeat each group's value over its b states: `[N,G]` → `[N,S]`.
fn by_state(gates: Tensor<2>, width: usize) -> Tensor<2> {
    let [rows, groups] = gates.dims();
    gates.unsqueeze_dim::<3>(2).expand([rows, groups, width]).reshape([rows, groups * width])
}

impl ChainCircuit {
    pub fn states(&self) -> usize { self.transition.dims()[0] }

    pub fn call(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32) -> ChainCall {
        assert!(temperature > 0.0 && temperature.is_finite());
        let device = heads.relation_log_potential.device();
        let [rows, queries, relations] = heads.relation_log_potential.dims();
        let [_, positions, _] = encoder.values.dims();
        let (states, groups) = (self.states(), self.gate_groups);
        let width = states / groups;
        if queries==0 {
            let groups=self.gate_groups;
            let potentials=std::array::from_fn(|field|if field==RELATION {Tensor::zeros([0,0,relations],&device)}
                else {Tensor::zeros([0,0,positions],&device)});
            let tables=std::array::from_fn(|field|if field==RELATION {Tensor::zeros([0,relations,states],&device)}
                else {Tensor::zeros([0,positions,states],&device)});
            return ChainCall {
                documents:Vec::new(),counts:Vec::new(),ends:Vec::new(),potentials,tables,
                gates:Tensor::zeros([0,0,groups,groups],&device),
                stop_gates:Tensor::zeros([0,0,states],&device),
                initial_gates:Tensor::zeros([0,states],&device),
                stop_initial_gate:Tensor::zeros([0],&device),virtual_evidence:None,
                log_initial:self.initial.val().detach(),log_transition:self.transition.val().detach(),
                stop:self.stop.val().detach(),stop_initial:self.stop_initial.val().detach(),groups,
                rows,queries,temperature,byte_sums:None,
            };
        }
        let mut documents = Vec::new();
        for (row, slots) in encoder.slot_documents.iter().enumerate() {
            let mut order: Vec<(usize, Vec<usize>)> = Vec::new();
            for (slot, document) in slots.iter().enumerate() {
                let Some(document) = *document else { continue };
                match order.iter_mut().find(|(id, _)| *id == document) {
                    Some((_, list)) => list.push(slot),
                    None => order.push((document, vec![slot])),
                }
            }
            documents.extend(order.into_iter().map(|(_, slots)| ChainDocument { row, slots }));
        }
        let counts: Vec<usize> = documents.iter().map(|document| document.slots.len()).collect();
        let ends: Vec<CanvasEnd> = documents.iter().map(|document| {
            let id = encoder.slot_documents[document.row][document.slots[0]].expect("a chain document's slot has its document");
            encoder.canvas_ends[document.row][id]
        }).collect();
        let slots = counts.iter().copied().max().unwrap_or(0);
        let count = documents.len();
        let index = int((0..count * slots).map(|flat| {
            let document = &documents[flat / slots];
            let slot = document.slots[(flat % slots).min(document.slots.len() - 1)];
            i32::try_from(document.row * queries + slot).expect("slot index fits i32")
        }).collect(), [count * slots], &device);
        let gather3 = |tensor: Tensor<3>| {
            let [_, _, columns] = tensor.dims();
            tensor.reshape([rows * queries, columns]).select(0, index.clone()).reshape([count, slots, columns])
        };
        let scale = 1.0 / temperature as f64;
        let byte_sums = (temperature != 1.0).then(|| tempered_byte_sums(&heads.byte_conditionals, &encoder.byte_outside, rows, queries, temperature));
        let potentials = std::array::from_fn(|field| if field == RELATION { gather3(heads.relation_log_potential.clone()) * scale } else {
            let potential = heads.endpoint_log_potential[field - 1].clone() * scale;
            gather3(match &byte_sums { Some(sums) => potential + sums[field - 1].clone(), None => potential })
        });
        // Physical padding has no source token; NONE (the last position) is always legal.
        let missing = boolean((0..rows).flat_map(|row| (0..positions).map(move |position|
            position != encoder.none && encoder.token_offsets[row][position].is_none())).collect(),
            [rows, positions, 1], &device);
        let values = encoder.values.clone().mask_fill(missing.clone(), 0.0);
        let document_rows = int(documents.iter().map(|document| document.row as i32).collect(), [count], &device);
        let relation_table = self.relation_projection.forward(heads.relations.clone()).unsqueeze_dim::<3>(0)
            .expand([count, relations, states]);
        let tables = std::array::from_fn(|field| if field == RELATION { relation_table.clone() } else {
            self.endpoint_projection[field - 1].forward(values.clone()).mask_fill(missing.clone(), f32::NEG_INFINITY)
                .select(0, document_rows.clone())
        });
        let gates = heads.transition_log_gates.clone().reshape([rows * queries, groups * groups]).select(0, index.clone())
            .reshape([count, slots, groups, groups]).exp();
        let stop_gates = by_state(gather3(heads.stop_log_gates.clone()).reshape([count * slots, groups]), width)
            .reshape([count, slots, states]);
        let first = int(documents.iter().map(|document| i32::try_from(document.row * queries + document.slots[0])
            .expect("slot index fits i32")).collect(), [count], &device);
        let initial = heads.initial_log_gates.clone().reshape([rows * queries, groups + 1]).select(0, first);
        let initial_gates = by_state(initial.clone().slice([0..count, 0..groups]), width);
        let stop_initial_gate = initial.slice([0..count, groups..groups + 1]).reshape([count]);
        let virtual_evidence = heads.virtual_evidence.as_ref().map(|factors| {
            let missing = gather3(factors.endpoint_missing.clone());
            let empty = factors.relation_empty.clone().reshape([rows * queries, 1]).select(0, index.clone())
                .reshape([count, slots, 1]);
            VirtualEvidence {
                values: std::array::from_fn(|field| if field == RELATION { gather3(factors.relation.clone()) }
                    else { gather3(factors.endpoints[field - 1].clone()) }),
                end: Tensor::cat(vec![empty, missing], 2),
            }
        });
        ChainCall { documents, counts, ends: Vec::new(), potentials, tables, gates, stop_gates, initial_gates, stop_initial_gate, virtual_evidence,
            log_initial: self.initial.val().detach(), log_transition: self.transition.val().detach(),
            stop: self.stop.val().detach(), stop_initial: self.stop_initial.val().detach(), groups,
            rows, queries, temperature, byte_sums }.with_ends(ends)
    }
}

/// END entered at boundary c needs slots c..count EMPTY: blocked past the count, by
/// any revealed field at or after c (other than `except`), and by the count limits.
pub(crate) fn end_blocked(evidence: &ChainEvidence, count: usize, boundary: usize, except: Option<FieldRef>) -> bool {
    let revealed = evidence.fields.iter().enumerate().skip(boundary).any(|(slot, fields)| fields.iter().enumerate()
        .any(|(field, value)| matches!(value, FieldEvidence::Values(_)) && except != Some(FieldRef { slot, field })));
    boundary > count || revealed
        || evidence.stopped_by.is_some_and(|slot| boundary > slot)
        || evidence.continues_through.is_some_and(|slot| boundary <= slot)
}

/// Field-wise union of two evidences on one document: value sets intersect, count
/// limits combine, constraints add.
pub(crate) fn conjunction(target: &ChainEvidence, condition: &ChainEvidence) -> ChainEvidence {
    assert_eq!(target.fields.len(), condition.fields.len(), "target and condition cover the same slots");
    let fields = target.fields.iter().zip(&condition.fields).map(|(target, condition)| std::array::from_fn(|field|
        match (&target[field], &condition[field]) {
            (FieldEvidence::Hidden, other) | (other, FieldEvidence::Hidden) => other.clone(),
            (FieldEvidence::Values(left), FieldEvidence::Values(right)) =>
                FieldEvidence::Values(left.iter().copied().filter(|value| right.contains(value)).collect()),
        })).collect();
    let either = |left: Option<usize>, right: Option<usize>, pick: fn(usize, usize) -> usize|
        match (left, right) { (Some(a), Some(b)) => Some(pick(a, b)), (a, b) => a.or(b) };
    let gap_constraint = match (&target.gap_constraint, &condition.gap_constraint) {
        (Some(a), Some(b)) => { assert_eq!(a, b, "one gap constraint per document"); Some(a.clone()) }
        (a, b) => a.clone().or_else(|| b.clone()),
    };
    let supplied_mentions = match (&target.supplied_mentions, &condition.supplied_mentions) {
        (Some(a), Some(b)) => { assert_eq!(a, b, "one supplied mention set per document"); Some(a.clone()) }
        (a, b) => a.clone().or_else(|| b.clone()),
    };
    ChainEvidence { fields,
        stopped_by: either(target.stopped_by, condition.stopped_by, usize::min),
        continues_through: either(target.continues_through, condition.continues_through, usize::max),
        absent: target.absent.iter().chain(&condition.absent).cloned().collect(),
        gap_constraint, supplied_mentions }
}

/// One field's leaf ingredients under a condition: log ψ/γ (gradient-masked where
/// asked), the condition's soft evidence, log π and the Eq. (10) normaliser `[Dd,Qm,S]`.
pub(crate) struct FieldBank {
    pub potential: Tensor<3>,
    pub soft: Option<Tensor<3>>,
    pub table: Tensor<3>,
    pub normaliser: Tensor<3>,
}

impl ChainCall {
    pub fn documents(&self) -> &[ChainDocument] { &self.documents }
    /// Each document's canvas end (order of `documents()`).
    pub fn ends(&self) -> &[CanvasEnd] { &self.ends }

    /// The call with these canvas ends (H054). Positions past an open edge are unobserved: their
    /// soft evidence (κλ log m and the EMPTY / ⊥ factors) is removed here, once, so every query
    /// reads the same leaves. At the last boundary an open document's alive mass is the outcome
    /// "the list continues past the canvas"; a capped document stops there.
    pub(crate) fn with_ends(mut self, ends: Vec<CanvasEnd>) -> Self {
        assert_eq!(ends.len(), self.documents.len(), "one canvas end per chain document");
        for (end, &count) in ends.iter().zip(&self.counts) {
            if let CanvasEnd::Open { edge } = *end {
                assert!(edge > CHAIN_FIELDS * (count - 1) && edge <= CHAIN_FIELDS * count, "an open edge lies in the last computed slot");
            }
        }
        self.ends = ends;
        if let (Some(virtual_evidence), Some(off)) = (self.virtual_evidence.as_mut(), Self::off_canvas(&self.ends, &self.counts, &self.gates.device())) {
            let [documents, slots, _] = off.dims();
            for field in 0..CHAIN_FIELDS {
                let classes = virtual_evidence.values[field].dims()[2];
                let mask = off.clone().slice([0..documents, 0..slots, field..field + 1]).expand([documents, slots, classes]);
                virtual_evidence.values[field] = virtual_evidence.values[field].clone().mask_fill(mask, 0.0);
            }
            virtual_evidence.end = virtual_evidence.end.clone().mask_fill(off, 0.0);
        }
        self
    }

    /// Positions past each document's open edge `[Dd,Qm,5]`, None when every position is on a canvas.
    fn off_canvas(ends: &[CanvasEnd], counts: &[usize], device: &Device) -> Option<Tensor<3, Bool>> {
        let slots = counts.iter().copied().max().unwrap_or(0);
        let off: Vec<bool> = ends.iter().flat_map(|&end| (0..slots).flat_map(move |slot|
            (0..CHAIN_FIELDS).map(move |field| !end.holds(slot, field)))).collect();
        off.iter().any(|&o| o).then(|| boolean(off, [ends.len(), slots, CHAIN_FIELDS], device))
    }
    pub fn temperature(&self) -> f32 { self.temperature }

    /// The byte sums folded into this call's endpoint potentials (head layout), None at γ = 1.
    pub fn byte_sums(&self) -> Option<&[Tensor<3>; 4]> { self.byte_sums.as_ref() }

    /// The same call at temperature 1: log ψ with no byte sums; nothing else changes (γ acts on
    /// the leaf ψ(t)·P(b|t) only, S2 §5).
    pub fn untempered(&self) -> ChainCall {
        let temperature = f64::from(self.temperature);
        let potentials = std::array::from_fn(|field| match &self.byte_sums {
            Some(sums) if field != RELATION => (self.potentials[field].clone() - self.to_chain(sums[field - 1].clone())) * temperature,
            _ => self.potentials[field].clone() * temperature,
        });
        ChainCall { potentials, temperature: 1.0, byte_sums: None, ..self.clone() }
    }

    /// Head-layout rows `[rows, queries, V]` gathered to the chain's documents `[Dd,Qm,V]`
    /// (past a document's count its last slot repeated).
    pub(crate) fn to_chain(&self, rows: Tensor<3>) -> Tensor<3> {
        let (documents, slots, _) = self.dims();
        let classes = rows.dims()[2];
        let index = int(self.documents.iter().flat_map(|document| (0..slots)
            .map(move |k| (document.row * self.queries + document.slots[k.min(document.slots.len() - 1)]) as i32)).collect(),
            [documents * slots], &rows.device());
        rows.reshape([self.rows * self.queries, classes]).select(0, index).reshape([documents, slots, classes])
    }

    pub(crate) fn dims(&self) -> (usize, usize, usize) {
        let [documents, slots, _] = self.potentials[0].dims();
        (documents, slots, self.log_transition.dims()[0])
    }

    pub(crate) fn intrinsic(&self) -> Intrinsic {
        Intrinsic::from_parameters(self.log_initial.clone(), self.log_transition.clone(), self.stop.clone(), self.stop_initial.clone())
    }

    pub(crate) fn transfer(&self, intrinsic: &Intrinsic) -> Transfer { Transfer::new(intrinsic.log_transition.clone(), self.groups) }

    /// Host masks of one evidence list: per field `revealed [Dd,Qm]` and `allowed [Dd,Qm,V]`.
    pub(crate) fn field_masks(&self, evidence: &[ChainEvidence], field: usize) -> (Tensor<3, Bool>, Tensor<3, Bool>) {
        let (documents, slots, _) = self.dims();
        let classes = self.potentials[field].dims()[2];
        let device = self.gates.device();
        let mut revealed = vec![false; documents * slots];
        let mut allowed = vec![false; documents * slots * classes];
        for (document, evidence) in evidence.iter().enumerate() {
            for (slot, fields) in evidence.fields.iter().enumerate() {
                if let FieldEvidence::Values(values) = &fields[field] {
                    revealed[document * slots + slot] = true;
                    for &value in values {
                        assert!(value < classes, "field {field} value {value} outside its axis {classes}");
                        allowed[(document * slots + slot) * classes + value] = true;
                    }
                }
            }
        }
        (boolean(revealed, [documents, slots, 1], &device), boolean(allowed, [documents, slots, classes], &device))
    }

    /// The Eq. (10) leaf ingredients of every field under a conditioning state.
    pub(crate) fn banks(&self, condition: &[ChainEvidence]) -> [FieldBank; CHAIN_FIELDS] {
        let (documents, slots, _) = self.dims();
        std::array::from_fn(|field| {
            let classes = self.potentials[field].dims()[2];
            let (fixed, _) = self.field_masks(condition, field);
            let fixed_values = fixed.expand([documents, slots, classes]);
            let potential = self.potentials[field].clone();
            let soft = self.virtual_evidence.as_ref().map(|v| v.values[field].clone().mask_fill(fixed_values, 0.0));
            let table = self.tables[field].clone();
            FieldBank { normaliser: log_product(potential.clone(), table.clone()), potential, soft, table }
        })
    }

    /// Slots past each document's count `[Dd,Qm,1]`.
    pub(crate) fn padded(&self) -> Tensor<3, Bool> {
        let (documents, slots, _) = self.dims();
        boolean((0..documents * slots).map(|flat| flat % slots >= self.counts[flat / slots]).collect(),
            [documents, slots, 1], &self.gates.device())
    }

    /// One field's leaf before its normaliser: the event's value weights (log ψ/γ, −∞
    /// outside a revealed set, plus the condition's soft evidence) and the slots whose
    /// leaf is one `[Dd,Qm,1]` (hidden without soft evidence, or padding).
    pub(crate) fn leaf_event(&self, bank: &FieldBank, evidence: &[ChainEvidence], field: usize, padded: &Tensor<3, Bool>)
        -> (Tensor<3>, Tensor<3, Bool>) {
        let (documents, slots, _) = self.dims();
        let classes = bank.potential.dims()[2];
        let (revealed, allowed) = self.field_masks(evidence, field);
        let revealed_values = revealed.clone().expand([documents, slots, classes]);
        let event = bank.potential.clone().mask_fill(revealed_values.bool_and(allowed.bool_not()), f32::NEG_INFINITY);
        match &bank.soft {
            Some(soft) => (event + soft.clone(), padded.clone()),
            None => (event, revealed.bool_not().bool_or(padded.clone())),
        }
    }

    /// Chain inputs of one evidence list (one per document) under the conditioning
    /// state `condition` (evidence ⊇ condition): soft evidence weighs the fields hidden
    /// in the condition.
    pub(crate) fn inputs(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence]) -> ChainInputs {
        let (documents, slots, states) = self.dims();
        assert_eq!(evidence.len(), documents, "one evidence per chain document");
        assert_eq!(condition.len(), documents, "one condition per chain document");
        let device = self.gates.device();
        for ((evidence, &count), &end) in evidence.iter().zip(&self.counts).zip(&self.ends) {
            assert_eq!(evidence.fields.len(), count, "evidence covers the document's slots");
            assert!(evidence.fields.iter().enumerate().all(|(slot, fields)| fields.iter().enumerate()
                .all(|(field, value)| end.holds(slot, field) || *value == FieldEvidence::Hidden)), "no evidence past an open canvas edge");
        }
        let padded = self.padded();
        let banks = self.banks(condition);
        let leaves = std::array::from_fn(|field| {
            let bank = &banks[field];
            let (event, unit) = self.leaf_event(bank, evidence, field, &padded);
            (log_product(event, bank.table.clone()) - bank.normaliser.clone()).mask_fill(unit.expand([documents, slots, states]), 0.0)
        });
        let programs = crate::chain_partial::slot_programs(self, evidence, &banks, &leaves);
        let mut impossible = vec![false; documents * (slots + 1)];
        let mut last = vec![false; documents * (slots + 1)];
        for (document, evidence) in evidence.iter().enumerate() {
            let count = self.counts[document];
            for boundary in 0..=slots {
                impossible[document * (slots + 1) + boundary] = end_blocked(evidence, count, boundary, None);
            }
            last[document * (slots + 1) + count] = true;
        }
        let impossible = boolean(impossible, [documents, slots + 1], &device);
        let soft_end = match &self.virtual_evidence {
            Some(virtual_evidence) => {
                let suffix = end_suffix(slots, &device);
                virtual_evidence.end.clone().sum_dim(2).reshape([documents, slots]).mask_fill(padded.clone().reshape([documents, slots]), 0.0).matmul(suffix)
            }
            None => Tensor::zeros([documents, slots + 1], &device),
        };
        ChainInputs { leaves, end: soft_end.clone().mask_fill(impossible, f32::NEG_INFINITY), soft_end,
            gates: self.gates.clone(), stop_gates: self.stop_gates.clone(),
            initial_gates: self.initial_gates.clone(), stop_initial_gate: self.stop_initial_gate.clone(),
            last: boolean(last, [documents, slots + 1], &device), programs }
    }
    /// The same call with every tensor detached and off the autodiff backend.
    pub(crate) fn without_autodiff(&self) -> Self {
        fn plain<const D: usize>(t: &Tensor<D>) -> Tensor<D> { t.clone().detach().inner() }
        Self {
            documents: self.documents.clone(), counts: self.counts.clone(), ends: self.ends.clone(),
            potentials: self.potentials.each_ref().map(plain), tables: self.tables.each_ref().map(plain),
            gates: plain(&self.gates), stop_gates: plain(&self.stop_gates),
            initial_gates: plain(&self.initial_gates), stop_initial_gate: plain(&self.stop_initial_gate),
            virtual_evidence: self.virtual_evidence.as_ref().map(|v| VirtualEvidence {
                values: v.values.each_ref().map(plain), end: plain(&v.end) }),
            log_initial: plain(&self.log_initial), log_transition: plain(&self.log_transition),
            stop: plain(&self.stop), stop_initial: plain(&self.stop_initial),
            groups: self.groups, rows: self.rows, queries: self.queries, temperature: self.temperature,
            byte_sums: self.byte_sums.as_ref().map(|sums| sums.each_ref().map(plain)),
        }
    }
}

/// The END factor's suffix sums `[Q,Q+1]`: boundary c collects the slots c..Q.
pub(crate) fn end_suffix(slots: usize, device: &Device) -> Tensor<2> {
    float((0..slots).flat_map(|slot| (0..=slots).map(move |boundary| (slot >= boundary) as u8 as f32)).collect(), [slots, slots + 1], device)
}
