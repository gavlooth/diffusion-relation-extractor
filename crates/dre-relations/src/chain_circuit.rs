//! Exact normalized slot chain. EMPTY is local and retains the hidden state.
//!
//! The chain's documents are read from the encoder context: every physical row is
//! split into its documents by `slot_documents`, each document's slots in row order.
//! Every per-document list in this module (evidence, uniforms, samples, scores)
//! follows `ChainCall::documents()`.
// Simplification R14 (design choice): EMPTY is a local relation value and the chain continues through later slots; count/birth decisions live outside this circuit rather than in an absorbing END state.
use std::sync::Arc;

use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;

use crate::chain_kernels::{AliasEntry, ChainInputs, Intrinsic, Transfer, finite_shift};
use crate::chain_log_product::log_product;
use crate::field_state::FieldReference;
use crate::plan::{boolean, int};
use crate::pointer::PointerEndpoint;
use crate::pointer::SourcePointerContext;

#[path = "chain_endpoints.rs"]
pub(crate) mod endpoints;
use endpoints::EndpointLayout;

// Simplification R12 (task adaptation): the joint is represented as five fields per slot (relation plus four source-pointer endpoints), not as a token-sequence language-model state space.
/// Fields of a slot in chain order.
pub const CHAIN_FIELDS: usize = 5;
pub const RELATION: usize = 0;
const FIELD_EDGES: usize = CHAIN_FIELDS - 1;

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
    pub fn init(&self, device: &Device) -> ChainCircuit {
        assert!(self.hidden > 0 && self.states > 0 && self.gate_groups > 0);
        assert_eq!(self.states % self.gate_groups, 0, "gate groups must divide the states (b = S/G)");
        let small = Initializer::Normal { mean: 0.0, std: 0.01 / (self.hidden as f64).sqrt() };
        let projection = || LinearConfig::new(self.hidden, self.states).with_bias(false)
            .with_initializer(small.clone()).init(device);
        let uniform = -(self.states as f32).ln();
        ChainCircuit {
            initial: Param::from_tensor(Tensor::full([self.states], uniform, device)),
            transition: Param::from_tensor(Tensor::full([self.states, self.states], uniform, device)),
            transition_log_delta: Initializer::Zeros.init([FIELD_EDGES, self.states, self.states], device),
            transition_gate_delta: LinearConfig::new(self.hidden, FIELD_EDGES * self.gate_groups * self.gate_groups)
                .with_initializer(Initializer::Zeros).init(device),
            relation_projection: projection(),
            endpoint_projection: std::array::from_fn(|_| projection()),
            endpoint_position_hidden: LinearConfig::new(2 * self.hidden, self.hidden).init(device),
            endpoint_position_out: std::array::from_fn(|_| {
                LinearConfig::new(self.hidden, self.states).with_bias(false)
                    .with_initializer(Initializer::Zeros).init(device)
            }),
            gate_groups: self.gate_groups,
        }
    }
}

// Simplification R13 (design choice): inter-slot and within-slot dependencies pass through one finite S-state chain; it supplies no exact global all-different/duplicate constraint.
/// Intrinsic ω (ρ and the shared W trained by Eq. (9)), role residuals,
/// and the neural projections of the relation and endpoint leaves.
#[derive(Module, Debug)]
pub struct ChainCircuit {
    /// log ρ `[S]`, normalised.
    pub initial: Param<Tensor<1>>,
    /// log W `[S,S]`, rows normalised; every positive-state edge.
    pub transition: Param<Tensor<2>>,
    /// H149 extra adaptation: neural log-weight residuals over the shared W, [4,S,S].
    pub transition_log_delta: Param<Tensor<3>>,
    /// H149 gate-logit residuals for the four edges inside a slot.
    pub transition_gate_delta: Linear,
    /// w^R: H → S, applied to the encoded relation definitions.
    pub relation_projection: Linear,
    /// w^f for s₀, s₁, o₀, o₁: H → S, applied to the encoder's source values.
    pub endpoint_projection: [Linear; 4],
    /// H149 extra adaptation: local source position and token features jointly shape π.
    pub endpoint_position_hidden: Linear,
    pub endpoint_position_out: [Linear; 4],
    pub gate_groups: usize,
}

/// Byte logits inside an endpoint token: per-field queries `[4,D·Q,C]` and
/// shared source `[D,N+1,C]`. The whole token/byte potential is tempered;
/// the resulting token partition and conditional enter every circuit query.
#[derive(Debug, Clone)]
pub struct ByteConditionals {
    pub queries: Tensor<3>,
    pub source: Tensor<3>,
}

/// κλ log m for hidden fields (soft evidence after normalisation, plan §A2.5 (ii), H146).
/// Applied only at fields hidden in the conditioning state. EMPTY receives its single factor from
/// `relation[..., no_relation]` (no redundant endpoint copies); positive endpoints receive
/// state-independent Rényi-centered conditional factors.
#[derive(Debug, Clone)]
pub struct FieldLogFactors {
    /// `[D,Q,|R|]` all relations including EMPTY at `no_relation`.
    pub relation: Tensor<3>,
    /// `[D,Q,M]` per endpoint: one factor per canonical boundary.
    pub endpoints: EndpointLogFactors,
}

#[derive(Debug, Clone)]
pub struct EndpointLogFactors {
    pub(crate) canonical: [Tensor<3>; 4],
    pub(crate) reference: FieldReference,
}

/// What WP2's head produces at every call, for all Q slots.
#[derive(Debug, Clone)]
pub struct HeadOutputs {
    /// `[|R|,H]` encoded relation definitions (e_r of the relation leaf).
    pub relations: Tensor<2>,
    /// `[D,Q,|R|]` log ψ, including the ordinary EMPTY relation.
    pub relation_log_potential: Tensor<3>,
    pub no_relation: usize,
    /// `[D,Q,N+1]` log ψ incl. NONE; −∞ on padding and other documents; no ⊥.
    pub endpoint_log_potential: [Tensor<3>; 4],
    pub byte_conditionals: ByteConditionals,
    /// `[D,Q,G,G]` Eq. (11) log-gates on the edges into and inside slot i.
    pub transition_log_gates: Tensor<4>,
    /// `[D,Q,G]` initial-state gates, read at each document’s first slot.
    pub initial_log_gates: Tensor<3>,
    /// κλ log m per hidden field; None at call 1.
    pub virtual_evidence: Option<FieldLogFactors>,
}

/// One document of the call: its physical row and its slots in chain order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainDocument {
    pub row: usize,
    pub source_document: usize,
    pub slots: Vec<usize>,
}

/// Evidence on one field. `Values` is for relation classes or endpoint token classes;
/// `EndpointValues` constrains exact canonical token/byte boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldEvidence { Hidden, Values(Vec<usize>), EndpointValues(Vec<PointerEndpoint>) }

/// A set of positive tuples: relation set × exact subject/object byte-boundary pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TupleSet {
    pub relations: Vec<usize>,
    pub subjects: Vec<[PointerEndpoint; 2]>,
    pub objects: Vec<[PointerEndpoint; 2]>,
}

/// Evidence for one document (chain order of its slots).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainEvidence {
    pub fields: Vec<[FieldEvidence; CHAIN_FIELDS]>,
    /// Known-false tuples 𝒩: no slot holds any of them.
    pub absent: Vec<TupleSet>,
    /// Per-slot known-false tuples: slot q holds none of `slot_absent[q]`. Empty, or one entry per
    /// slot (`slot_absent`); the same per-slot exclusion program as `absent`, at that slot only.
    pub slot_absent: Vec<Vec<TupleSet>>,
    /// Joint allowed start/end byte endpoints, restricted as pairs for each positive slot.
    pub supplied_endpoint_mentions: Option<Vec<[PointerEndpoint;2]>>,
    /// Positive pair unions in slot order, then subject and object order. A missing union imposes
    /// no restriction. An empty union excludes the positive event and does not stand for EMPTY.
    pub slot_endpoint_pairs: Vec<[Option<Vec<[PointerEndpoint; 2]>>; 2]>,
    /// Restrict complete positive spans to ordered endpoints. NONE remains an incomplete outcome.
    /// Wide all-hidden rows can have O(tokens) disjoint rectangles per slot.
    pub ordered_endpoints: bool,
}

impl ChainEvidence {
    /// Every field hidden, nothing known about the count.
    pub fn hidden(slots:usize)->Self {
        Self { fields: vec![std::array::from_fn(|_| FieldEvidence::Hidden); slots], absent: Vec::new(),
            slot_absent: Vec::new(), supplied_endpoint_mentions: None, slot_endpoint_pairs: Vec::new(),
            ordered_endpoints: false }
    }

    pub fn endpoint_pairs(&self, slot: usize, role: usize) -> Option<&[[PointerEndpoint; 2]]> {
        self.slot_endpoint_pairs.get(slot).and_then(|pairs| pairs[role].as_deref())
    }

    pub fn set_slot_endpoint_pairs(&mut self, slot: usize, role: usize, mut pairs: Vec<[PointerEndpoint; 2]>) {
        assert!(slot < self.fields.len() && role < 2, "endpoint pair slot or role is outside evidence");
        pairs.sort_unstable();
        pairs.dedup();
        if self.slot_endpoint_pairs.is_empty() {
            self.slot_endpoint_pairs.resize_with(self.fields.len(), || [None, None]);
        }
        self.slot_endpoint_pairs[slot][role] = Some(pairs);
    }
    /// The tuples slot `slot` alone may not hold (besides `absent`).
    pub fn slot_absent(&self, slot: usize) -> &[TupleSet] {
        self.slot_absent.get(slot).map_or(&[], Vec::as_slice)
    }
    /// Every tuple set slot `slot` may not hold: the document's `absent` and its own.
    pub fn absent_at(&self, slot: usize) -> impl Iterator<Item = &TupleSet> {
        self.absent.iter().chain(self.slot_absent(slot))
    }
}

/// Identifies one field of one document's slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldRef { pub slot: usize, pub field: usize }

/// Detached uniforms for exact draws, one stream per document. A draw consumes
/// at most `ChainUniforms::per_document(slots)` values.
#[derive(Debug, Clone)]
pub struct ChainUniforms { pub documents: Vec<Vec<f64>> }

/// One tuple per slot, including interior EMPTY. Count is the number of positive slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainSample { pub documents: Vec<DocumentSample> }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentSample {
    pub count: usize,
    pub facts: Vec<[usize; CHAIN_FIELDS]>,
    pub endpoints:Vec<[PointerEndpoint;4]>,
}

/// Exact token marginals under a condition, with positive NONE distinct from inactive.
#[derive(Debug, Clone)]
pub struct FieldMarginals {
    /// `[D,Q,|R|]`
    pub relation: Tensor<3>,
    /// `[D,Q,N+2]` per endpoint: tokens, positive NONE, inactive.
    pub endpoints: [Tensor<3>; 4],
    /// `[D,Q]`
    pub empty: Tensor<2>,
    /// `[Dd]` log Z of the condition per chain document.
    pub log_evidence: Tensor<1>,
}

/// Canonical endpoint laws in physical slot order, as log masses: −∞ only on values outside the
/// law's support, so a legal value keeps its mass however far below f32's range it lies. The
/// positive token/byte alias laws are retained for the denoiser's expected embedding; inactive
/// has no alias.
#[derive(Debug, Clone)]
pub struct CanonicalFieldMarginals {
    pub log_relation: Tensor<3>,
    pub log_endpoints: [Tensor<3>; 4],
    pub log_aliases: [Tensor<4>; 4],
}

/// Held log ψ rows of revealed predicted fields (plan §A4.5), same shapes as the
/// head's potentials, with per-document flags of the fields that have one, and the byte
/// sums of the calls the endpoint rows were held at (`ChainCall::byte_sums`; None at γ = 1).
#[derive(Debug, Clone)]
pub struct HeldRows {
    pub relation: Tensor<3>,
    pub endpoints: [Tensor<3>; 4],
    pub byte_queries: [Tensor<3>; 4],
    pub held: Vec<Vec<[bool; CHAIN_FIELDS]>>,
    pub byte_sums: Option<[Tensor<3>; 4]>,
}

/// Event log probabilities in chain document, slot and field order.
pub type FieldLogProbabilities = Vec<Vec<[Option<f64>; CHAIN_FIELDS]>>;

/// Eq. (9) expected counts in the initial law and the shared transition.
#[derive(Debug, Clone)]
pub struct FlowSet {
    pub initial: Tensor<1>,
    pub transition: Tensor<2>,
}

/// F⁺ from target ∧ condition, F⁻ from the condition (S2 Algorithm 2).
#[derive(Debug, Clone)]
pub struct ChainFlows { pub positive: FlowSet, pub negative: FlowSet }

pub use crate::chain_likelihood::EventFlowLeaves;
pub use crate::chain_queries::{ConditionPass,EvidencePosterior,SlotAnswers,SlotQuery};

/// Soft evidence gathered to the chain's documents: κλ log m per field value `[Dd,Qm,V_f]`.
/// EMPTY receives its single factor from `values[RELATION][..., no_relation]` (H146).
#[derive(Debug, Clone)]
pub(crate) struct VirtualEvidence {
    pub values: [Tensor<3>; CHAIN_FIELDS],
    pub byte_factors: Option<ByteFactors>,
}

#[derive(Debug, Clone, Copy)]
struct BoundaryAlias {
    // NONE remains at the end of the token axis when the call selects documents.
    token: Option<usize>,
    byte: usize,
    boundary: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct CanonicalByteFactors {
    canonical: [Tensor<3>; 4],
    aliases: Vec<Arc<[BoundaryAlias]>>,
}

#[derive(Debug, Clone)]
pub(crate) enum ByteFactors {
    Canonical(CanonicalByteFactors),
    Applied,
    #[cfg(test)]
    Dense([Tensor<4>; 4]),
}

impl ByteFactors {
    pub(crate) fn select(&self, documents: impl Iterator<Item=usize>,
        canonical: impl Fn(&Tensor<3>) -> Tensor<3>, _dense: impl Fn(&Tensor<4>) -> Tensor<4>) -> Self {
        match self {
            Self::Canonical(factors) => Self::Canonical(CanonicalByteFactors {
                canonical: factors.canonical.each_ref().map(canonical),
                aliases: documents.map(|doc| factors.aliases[doc].clone()).collect(),
            }),
            Self::Applied => Self::Applied,
            #[cfg(test)]
            Self::Dense(factors) => Self::Dense(factors.each_ref().map(_dense)),
        }
    }

    #[cfg(test)]
    pub(crate) fn dense(&self) -> &[Tensor<4>; 4] {
        let Self::Dense(factors) = self else { panic!("expected dense byte test factors") };
        factors
    }

    #[cfg(test)]
    pub(crate) fn dense_mut(&mut self) -> &mut [Tensor<4>; 4] {
        let Self::Dense(factors) = self else { panic!("expected dense byte test factors") };
        factors
    }
}

/// One circuit call: the leaf tables and gates of this network pass at temperature γ,
/// gathered per document (Dd documents, Qm slots, past a document's count its last
/// slot repeated and never reached).
#[derive(Debug, Clone)]
pub struct ChainCall {
    pub(crate) documents: Vec<ChainDocument>,
    /// Q_d per document.
    pub(crate) counts: Vec<usize>,
    /// log ψ / γ `[Dd,Qm,V_f]` in field order R, s₀, s₁, o₀, o₁.
    pub(crate) potentials: [Tensor<3>; CHAIN_FIELDS],
    /// log π (unnormalised, its normaliser cancels in Eq. (10)) `[Dd,V_f,S]`.
    pub(crate) tables: [Tensor<3>; CHAIN_FIELDS],
    /// Transition log-gates `[Dd,Qm,1|5,G,G]`. A single bank is shared by all edges.
    pub(crate) gates: Tensor<5>,
    pub(crate) initial_gates: Tensor<2>,
    pub(crate) virtual_evidence: Option<VirtualEvidence>,
    /// Stored ω, detached: log ρ and log W.
    pub(crate) log_initial: Tensor<1>,
    pub(crate) log_transition: Tensor<2>,
    /// Typed log weights before each edge's normalizer, `[5,S,S]`.
    pub(crate) role_log_transitions: Option<Tensor<3>>,
    pub(crate) groups: usize,
    pub(crate) no_relation: usize,
    /// Physical rows and slots per row of the head's tensors; γ of this call.
    pub(crate) rows: usize,
    pub(crate) queries: usize,
    pub(crate) temperature: f32,
    /// log Σ_b P(b|t)^{1/γ} per endpoint field `[Dd,Qm,N+1]` (document layout), folded into
    /// the endpoint potentials; None at γ = 1, where it is zero.
    pub(crate) byte_sums: Option<[Tensor<3>; 4]>,
    /// Untempered log P(byte offset | token), differentiable, `[Dd,Qm,N+1,C]`.
    pub(crate) byte_log_probabilities:[Tensor<4>;4],
    /// Only queries use source metadata (for canonical aliases and held byte rows).
    pub(crate) query_source: Option<QuerySource>,
    pub(crate) endpoint_layout: Option<EndpointLayout>,
    pub(crate) endpoint_order: Option<EndpointOrder>,
}

#[derive(Debug, Clone)]
pub(crate) struct EndpointOrder {
    tokens: Arc<Vec<Arc<Vec<Option<crate::pointer::SourceToken>>>>>,
    ranges: Vec<(usize, usize, usize)>,
}

impl EndpointOrder {
    pub(crate) fn new(tokens: Arc<Vec<Arc<Vec<Option<crate::pointer::SourceToken>>>>>,
        ranges: Vec<(usize, usize, usize)>) -> Self {
        Self { tokens, ranges }
    }

    pub(crate) fn subset(&self, documents: &[usize]) -> Self {
        Self { tokens: self.tokens.clone(), ranges: documents.iter().map(|&d| self.ranges[d]).collect() }
    }

    fn coordinates(&self, document: usize) -> Vec<(PointerEndpoint, usize)> {
        let (row, first, last) = self.ranges[document];
        (first..=last).flat_map(|token| {
            let source = self.tokens[row][token].as_ref().expect("a real document token");
            source.valid_offsets.iter().copied().map(move |byte_offset| {
                (PointerEndpoint { token: token - first, byte_offset }, source.start + byte_offset)
            })
        }).collect()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct QuerySource {
    pub source: Tensor<3>,
    pub outside: Tensor<3, Bool>,
    pub tokens: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<crate::pointer::SourceToken>>>>>,
}

/// Simplification R18 (design choice): each offset distribution is conditioned on its endpoint
/// token, then marginalized into that token's potential; byte offsets are not chain-state variables.
/// Shared byte normalization for current and held rows. All-masked padding is
/// finite while computing log_softmax, but has no legal byte in the result.
pub(crate) fn byte_log_law(query: Tensor<3>, source: Tensor<3>, outside: Tensor<3, Bool>) -> Tensor<4> {
    let [rows, queries, classes] = query.dims();
    let width = source.dims()[1];
    let shape = [rows, queries, width, classes];
    let outside = outside.reshape([rows, 1, width, classes]).expand(shape);
    let logits = (query.reshape([rows, queries, 1, classes]) + source.reshape([rows, 1, width, classes]))
        .mask_fill(outside.clone(), f32::NEG_INFINITY)
        .mask_fill(outside.clone().all_dim(3).expand(shape), 0.0);
    burn::tensor::activation::log_softmax(logits, 3).mask_fill(outside, f32::NEG_INFINITY)
}

/// The log byte partition of each tempered token. No byte support gives −∞.
/// NONE has one legal offset and a zero correction.
fn tempered_byte_sum(log: Tensor<4>, temperature: f32) -> Tensor<3> {
    let [rows, queries, width, _] = log.dims();
    crate::chain_kernels::log_sum_dim(log / f64::from(temperature), 3).reshape([rows, queries, width])
}

fn tilt_byte_law(log: Tensor<4>, u: Tensor<4>, base: Option<Tensor<3>>, temperature: f32)
    -> (Tensor<3>, Tensor<4>) {
    let [documents, slots, tokens, _] = log.dims();
    let gamma = f64::from(temperature);
    let partition = tempered_byte_sum(log.clone() / gamma + u.clone(), 1.0);
    let token = match base {
        Some(base) => partition - finite_shift(base),
        None => partition,
    };
    let law = log + (u - finite_shift(token.clone()).reshape([documents, slots, tokens, 1])) * gamma;
    (token, law)
}

#[cfg(test)]
mod byte_partition_tests {
    use super::*;

    #[test]
    fn wave4a_tempered_byte_tilt_keeps_impossible_tokens_at_zero_mass_cpu() {
        let device = Device::cpu();
        let missing = f32::NEG_INFINITY;
        let probabilities = [0.5_f32, 0.5, 0.0, 0.0, 0.75, 0.25];
        let law = crate::plan::float(probabilities.into_iter().map(f32::ln).collect(), [1, 1, 3, 2], &device);
        let base = tempered_byte_sum(law.clone(), 0.5);
        let factors = crate::plan::float(vec![missing, missing, 0.0, 0.0, 2.0_f32.ln(), 0.0], [1, 1, 3, 2], &device);
        let (token, tilted) = tilt_byte_law(law, factors, Some(base.clone()), 0.5);
        let host = |value: Tensor<3>| value.into_data().to_vec::<f32>().unwrap();
        assert_eq!(host(base.clone())[1], missing);
        let token = host(token);
        assert_eq!(&token[..2], &[missing, missing]);
        assert!((token[2] - 1.9_f32.ln()).abs() < 3e-6);
        let partitions = host(tempered_byte_sum(tilted, 0.5));
        assert_eq!(&partitions[..2], &[missing, missing]);
        assert!((partitions[2] - host(base)[2]).abs() < 3e-6);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "untemper the base circuit before applying byte evidence")]
    fn wave4a_untempered_requires_base_byte_law_cpu() {
        let (call, _) = crate::chain_oracle::RawToy::new(0.5, true).call(&Device::cpu());
        let _ = call.conditioned_bytes(&[ChainEvidence::hidden(1)]).untempered();
    }
}

/// Repeat each group's value over its b states: `[N,G]` → `[N,S]`.
fn by_state(gates: Tensor<2>, width: usize) -> Tensor<2> {
    let [rows, groups] = gates.dims();
    gates.unsqueeze_dim::<3>(2).expand([rows, groups, width]).reshape([rows, groups * width])
}

#[derive(Debug, Clone)]
pub(crate) struct ProjectedChainSource {
    tables: [Tensor<3>; CHAIN_FIELDS],
}

fn chain_documents(encoder: &SourcePointerContext) -> Vec<ChainDocument> {
    encoder.document_ranges.iter().enumerate().flat_map(|(row, range)|
        (0..range.len()).map(move |source_document| {
            let slots = encoder.slot_documents[row].iter().enumerate()
                .filter_map(|(slot, document)| (*document == Some(source_document)).then_some(slot)).collect();
            ChainDocument { row, source_document, slots }
        })).collect()
}

fn call_endpoint_layout(encoder: &SourcePointerContext, documents: &[ChainDocument]) -> EndpointLayout {
    EndpointLayout::new(encoder.values.dims()[1], documents.iter().map(|document| {
        let (first, last) = encoder.document_ranges[document.row][document.source_document];
        (first, last - first + 1)
    }).collect())
}

impl ChainCircuit {
    pub fn states(&self) -> usize { self.transition.dims()[0] }

    pub fn call(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32) -> ChainCall {
        self.call_with_source(encoder, heads, temperature, None)
    }

    /// H149 logits in edge order. Edge zero uses the shared affine unchanged.
    pub fn edge_log_gates(&self, hidden: &Tensor<3>, shared: &Tensor<4>) -> Tensor<5> {
        let [rows, queries, groups, _] = shared.dims();
        if queries == 0 {
            return Tensor::zeros([rows, 0, CHAIN_FIELDS, groups, groups], &shared.device());
        }
        let shared = shared.clone().unsqueeze_dim::<5>(2);
        let shape = [rows, queries, FIELD_EDGES, groups, groups];
        let residual = self.transition_gate_delta.forward(hidden.clone()).reshape(shape);
        Tensor::cat(vec![shared.clone(), shared.expand(shape) + residual], 2)
    }

    /// A typed call using the head's pre-projection slot features.
    pub fn call_with_slot_hidden(&self, encoder: &SourcePointerContext, heads: &HeadOutputs,
        temperature: f32, hidden: &Tensor<3>) -> ChainCall {
        self.call_with_source_and_hidden(encoder, heads, temperature, None, hidden)
    }

    pub(crate) fn call_with_source_and_hidden(&self, encoder: &SourcePointerContext, heads: &HeadOutputs,
        temperature: f32, projected: Option<&ProjectedChainSource>, hidden: &Tensor<3>) -> ChainCall {
        let gates = self.edge_log_gates(hidden, &heads.transition_log_gates);
        self.call_with_gates(encoder, heads, temperature, projected, gates, true)
    }

    pub(crate) fn project_source(&self, encoder: &SourcePointerContext, relations: &Tensor<2>) -> ProjectedChainSource {
        let documents = chain_documents(encoder);
        let layout = call_endpoint_layout(encoder, &documents);
        let (indices, padding) = layout.source_indices(&documents, &encoder.values.device());
        ProjectedChainSource { tables: self.project_tables(encoder, relations, relations.dims()[0],
            &layout, documents.len(), indices, padding) }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_tables(&self, encoder: &SourcePointerContext, relations: &Tensor<2>, relation_classes: usize, layout: &EndpointLayout,
        documents: usize, source_indices: Tensor<1, Int>, source_padding: Tensor<3, Bool>) -> [Tensor<3>; CHAIN_FIELDS] {
        let [rows, physical_width, hidden] = encoder.values.dims();
        let values = encoder.values.clone().reshape([rows * physical_width, hidden])
            .select(0, source_indices).reshape([documents, layout.width, hidden])
            .mask_fill(source_padding.clone(), 0.0);
        let relation_table = self.relation_projection.forward(relations.clone()).unsqueeze_dim::<3>(0)
            .expand([documents, relation_classes, self.states()]);
        // Local positions restart at each packed document. NONE has no source position.
        let positions = crate::plan::float((0..layout.width - 1)
            .flat_map(|token| crate::pointer::position_features(token, hidden))
            .chain(std::iter::repeat_n(0.0, hidden)).collect(),
            [1, layout.width, hidden], &values.device()).expand([documents, layout.width, hidden])
            .mask_fill(source_padding.clone(), 0.0);
        let positioned = burn::tensor::activation::gelu(
            self.endpoint_position_hidden.forward(Tensor::cat(vec![values.clone(), positions], 2)),
        );
        std::array::from_fn(|field| if field == RELATION { relation_table.clone() } else {
            (self.endpoint_projection[field - 1].forward(values.clone())
                + self.endpoint_position_out[field - 1].forward(positioned.clone()))
                .mask_fill(source_padding.clone(), f32::NEG_INFINITY)
        })
    }

    pub(crate) fn call_with_source(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32,
        projected: Option<&ProjectedChainSource>) -> ChainCall {
        self.call_with_gates(encoder, heads, temperature, projected,
            heads.transition_log_gates.clone().unsqueeze_dim::<5>(2), false)
    }

    fn call_with_gates(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32,
        projected: Option<&ProjectedChainSource>, gates: Tensor<5>, typed: bool) -> ChainCall {
        assert!(temperature > 0.0 && temperature.is_finite());
        let device = heads.relation_log_potential.device();
        let [rows, queries, relations] = heads.relation_log_potential.dims();
        let [_, physical_width, _] = encoder.values.dims();
        let (states, groups) = (self.states(), self.gate_groups);
        let width = states / groups;
        let documents = chain_documents(encoder);
        let endpoint_layout = call_endpoint_layout(encoder, &documents);
        let positions = endpoint_layout.width;
        let log_transition = self.transition.val().detach();
        let role_log_transitions = typed.then(|| {
            let base = log_transition.clone().unsqueeze_dim::<3>(0);
            Tensor::cat(vec![base.clone(),
                base.expand([FIELD_EDGES, states, states]) + self.transition_log_delta.val()], 0)
        });
        let edges = gates.dims()[2];
        let endpoint_order = Some(EndpointOrder::new(encoder.token_offsets.clone(),
            documents.iter().map(|doc| {
                let (first, last) = encoder.document_ranges[doc.row][doc.source_document];
                (doc.row, first, last)
            }).collect()));
        let counts: Vec<usize> = documents.iter().map(|document| document.slots.len()).collect();
        let slots = counts.iter().copied().max().unwrap_or(0);
        if slots==0 {
            let count=documents.len();let byte_classes=encoder.byte_classes;
            let potentials=std::array::from_fn(|field|if field==RELATION {Tensor::zeros([count,0,relations],&device)}
                else {Tensor::zeros([count,0,positions],&device)});
            let tables=std::array::from_fn(|field|if field==RELATION {Tensor::zeros([count,relations,states],&device)}
                else {Tensor::zeros([count,positions,states],&device)});
            let byte_log_probabilities=std::array::from_fn(|_|Tensor::zeros([count,0,positions,byte_classes],&device));
            return ChainCall {documents,counts,potentials,tables,
                gates:Tensor::zeros([count,0,edges,groups,groups],&device),initial_gates:Tensor::zeros([count,states],&device),
                virtual_evidence:None,log_initial:self.initial.val().detach(),log_transition,role_log_transitions,
                groups,no_relation:heads.no_relation,rows,queries,temperature,byte_sums:None,
                byte_log_probabilities,query_source:None,endpoint_layout:Some(endpoint_layout),endpoint_order};
        }
        let count = documents.len();
        let live: Vec<_> = (0..count).filter(|&d| counts[d] != 0).collect();
        let live_count = live.len();
        let live_documents = (live_count != count).then(|| int(
            live.iter().map(|&d| i32::try_from(d).expect("document index fits i32")).collect(), [live_count], &device));
        let index = int(live.iter().flat_map(|&d| {
            let document = &documents[d];
            (0..slots).map(move |slot| {
                let at = document.row * queries + document.slots[slot.min(document.slots.len() - 1)];
                i32::try_from(at).expect("slot index fits i32")
            })
        }).collect(), [live_count * slots], &device);
        let include_empty_documents = |tensor: Tensor<3>, fill| {
            let Some(live) = &live_documents else { return tensor; };
            let [_, slots, columns] = tensor.dims();
            Tensor::full([count, slots, columns], fill, (&tensor.device(), tensor.dtype()))
                .select_assign(0, live.clone(), tensor, IndexingUpdateOp::Assign)
        };
        let gather3 = |tensor: Tensor<3>, fill| {
            let [_, _, columns] = tensor.dims();
            let live = tensor.reshape([rows * queries, columns]).select(0, index.clone())
                .reshape([live_count, slots, columns]);
            include_empty_documents(live, fill)
        };
        let scale = 1.0 / temperature as f64;
        let byte_classes = heads.byte_conditionals.source.dims()[2];
        let (source_indices, source_padding) = endpoint_layout.source_indices(&documents, &device);
        let endpoint_gather = (!endpoint_layout.shares_physical_axis())
            .then(||endpoint_layout.slot_indices(&documents, queries, slots, &device));
        let source = heads.byte_conditionals.source.clone().reshape([rows * physical_width, byte_classes])
            .select(0, source_indices.clone()).reshape([count, positions, byte_classes]);
        let mut outside = encoder.byte_outside.clone().reshape([rows * physical_width, byte_classes])
            .select(0, source_indices.clone()).reshape([count, positions, byte_classes])
            .bool_or(source_padding.clone().expand([count, positions, byte_classes]));
        if live_documents.is_some() {
            let empty = boolean(counts.iter().map(|&slots| slots == 0).collect(), [count, 1, 1], &device);
            outside = outside.bool_or(empty.expand([count, positions, byte_classes]));
        }
        let byte_log_probabilities = std::array::from_fn(|field| byte_log_law(
            gather3(heads.byte_conditionals.queries.clone().slice([field..field+1]).reshape([rows,queries,byte_classes]), 0.0),
            source.clone(), outside.clone()));
        let byte_sums = (temperature != 1.0).then(|| byte_log_probabilities.each_ref().map(|log|tempered_byte_sum(log.clone(),temperature)));
        let potentials = std::array::from_fn(|field| if field == RELATION { gather3(heads.relation_log_potential.clone(), f32::NEG_INFINITY) * scale } else {
            let potential = heads.endpoint_log_potential[field - 1].clone();
            let potential=match &endpoint_gather {
                Some((indices,padding))=> {
                    let size = rows * queries * physical_width;
                    let indices = match &live_documents {
                        Some(live) => indices.clone().reshape([count, slots, positions]).select(0, live.clone())
                            .reshape([live_count * slots * positions]),
                        None => indices.clone(),
                    };
                    let live = potential.reshape([size]).select(0, indices).reshape([live_count, slots, positions]);
                    include_empty_documents(live, f32::NEG_INFINITY).mask_fill(padding.clone(), f32::NEG_INFINITY)
                }
                None=>gather3(potential, f32::NEG_INFINITY),
            }*scale;
            match &byte_sums { Some(sums) => potential + sums[field - 1].clone(), None => potential }
        });
        let tables = match projected {
            Some(projected) => projected.tables.clone(),
            None => self.project_tables(encoder, &heads.relations, relations, &endpoint_layout, count, source_indices, source_padding),
        };
        // Eq. (11) gates are invariant to a constant added to a source group's row (it cancels in the
        // normaliser n): exponentiate each row after moving its largest entry to zero, so no learned
        // value leaves f32's exponential range. The shift carries no gradient (its derivative is zero).
        let log_gates = gather3(gates.reshape([rows, queries, edges * groups * groups]), 0.0)
            .reshape([count, slots, edges, groups, groups]);
        let gates = log_gates.clone() - finite_shift(log_gates.max_dim(4).detach());
        let first = int(live.iter().map(|&d| {
            let document = &documents[d];
            i32::try_from(document.row * queries + document.slots[0]).expect("slot index fits i32")
        }).collect(), [live_count], &device);
        let initial = heads.initial_log_gates.clone().reshape([rows * queries, groups]).select(0, first);
        let initial = include_empty_documents(initial.reshape([live_count, 1, groups]), 0.0).reshape([count, groups]);
        let initial_gates = by_state(initial, width);
        let virtual_evidence = heads.virtual_evidence.as_ref().map(|factors| {
            let layout = &endpoint_layout;
            let aliases = documents.iter().enumerate().map(|(d, doc)| {
                let Some(&first_slot) = doc.slots.first() else { return Arc::<[BoundaryAlias]>::from([]); };
                let owner = doc.row * queries + first_slot;
                let Some(slot) = factors.endpoints.reference.owner_slot(owner) else {
                    return Arc::<[BoundaryAlias]>::from([]);
                };
                factors.endpoints.reference.document_aliases(slot.row, slot.document)
                    .iter().enumerate().flat_map(|(boundary, aliases)| aliases.iter().filter_map(move |&point| {
                        if point.token + 1 == physical_width {
                            Some(BoundaryAlias { token: None, byte: point.byte_offset, boundary })
                        } else {
                            layout.point(d, point).map(|local| BoundaryAlias {
                                token: Some(local.token), byte: local.byte_offset, boundary,
                            })
                        }
                    })).collect::<Arc<[_]>>()
            }).collect();
            VirtualEvidence {
                values: std::array::from_fn(|field| if field == RELATION { gather3(factors.relation.clone(), 0.0) }
                    else { Tensor::zeros([count,slots,positions],&device) }),
                byte_factors: Some(ByteFactors::Canonical(CanonicalByteFactors {
                    canonical: factors.endpoints.canonical.each_ref().map(|factor| gather3(factor.clone(), 0.0)),
                    aliases,
                })),
            }
        });
        ChainCall { documents, counts, potentials, tables, gates, initial_gates, virtual_evidence,
            log_initial: self.initial.val().detach(), log_transition,role_log_transitions,
            groups,no_relation:heads.no_relation,
            rows, queries, temperature, byte_sums,byte_log_probabilities,
            query_source:Some(QuerySource {source:source.inner(), outside:outside.inner(),tokens:encoder.token_offsets.clone()}),
            endpoint_layout:Some(endpoint_layout),endpoint_order }
    }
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
            (FieldEvidence::EndpointValues(left), FieldEvidence::EndpointValues(right)) =>
                FieldEvidence::EndpointValues(left.iter().copied().filter(|value| right.contains(value)).collect()),
            (FieldEvidence::Values(tokens), FieldEvidence::EndpointValues(points))
            | (FieldEvidence::EndpointValues(points), FieldEvidence::Values(tokens)) =>
                FieldEvidence::EndpointValues(points.iter().copied().filter(|point| tokens.contains(&point.token)).collect()),
        })).collect();
    let pairs = |a: Option<&[[PointerEndpoint; 2]]>, b: Option<&[[PointerEndpoint; 2]]>| match (a, b) {
        (Some(a), Some(b)) => {
            let allowed = b.iter().copied().collect::<std::collections::BTreeSet<_>>();
            Some(a.iter().copied().filter(|pair| allowed.contains(pair)).collect())
        }
        (Some(one), None) | (None, Some(one)) => Some(one.to_vec()),
        (None, None) => None,
    };
    let supplied_endpoint_mentions = pairs(target.supplied_endpoint_mentions.as_deref(),
        condition.supplied_endpoint_mentions.as_deref());
    let slots = target.fields.len();
    let slot_absent = if target.slot_absent.is_empty() && condition.slot_absent.is_empty() { Vec::new() } else {
        (0..slots).map(|slot| target.slot_absent(slot).iter().chain(condition.slot_absent(slot)).cloned().collect()).collect()
    };
    let slot_endpoint_pairs = if target.slot_endpoint_pairs.is_empty() && condition.slot_endpoint_pairs.is_empty() {
        Vec::new()
    } else {
        (0..slots).map(|slot| std::array::from_fn(|role|
            pairs(target.endpoint_pairs(slot, role), condition.endpoint_pairs(slot, role)))).collect()
    };
    ChainEvidence { fields,
        absent: target.absent.iter().chain(&condition.absent).cloned().collect(),
        slot_absent, supplied_endpoint_mentions, slot_endpoint_pairs,
        ordered_endpoints: target.ordered_endpoints || condition.ordered_endpoints }
}

/// One field's leaf ingredients under a condition: log ψ/γ (gradient-masked where
/// asked), the condition's soft evidence, log π and the Eq. (10) normaliser `[Dd,Qm,S]`.
/// For the relation field `normaliser` is the positive leaves' n⁺ and `empty_normaliser`
/// the EMPTY leaf's N₁ (`relation_normalisers`).
#[derive(Debug, Clone)]
pub(crate) struct FieldBank {
    pub empty:Option<usize>,
    pub potential: Tensor<3>,
    pub soft: Option<Tensor<3>>,
    pub table: Tensor<3>,
    pub normaliser: Tensor<3>,
    /// Relation field: N₁, log Σ over every relation of ψ π at temperature 1. None for
    /// endpoints, and for the relation under the test-only reference `TEMPERED_PRESENCE`.
    pub empty_normaliser: Option<Tensor<3>>,
    pub byte_log_probabilities:Option<Tensor<4>>,
    pub byte_sum:Option<Tensor<3>>,
    pub byte_temperature:f32,
}

impl FieldBank {
    /// Select only the rows of π used by exact values or single-byte endpoints.
    pub(crate) fn table_rows(&self,entries:impl Iterator<Item=(usize,usize)>)->Tensor<2> {
        let [tables,classes,states]=self.table.dims();
        let indices=entries.map(|(document,value)| {
            let at=if tables==1 {value} else {document*classes+value};
            i32::try_from(at).expect("table index fits i32")
        }).collect::<Vec<_>>();
        let count=indices.len();
        self.table.clone().reshape([tables*classes,states]).select(0,int(indices,[count],&self.table.device()))
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: the relation leaf before the presence split, EMPTY tempered with the relation
    /// values against one normaliser; the reference the split is compared with at γ = 1.
    pub(crate) static TEMPERED_PRESENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl ChainCall {
    pub fn documents(&self) -> &[ChainDocument] { &self.documents }
    pub fn temperature(&self) -> f32 { self.temperature }

    /// Detached byte sums for the saved held laws in head layout. There are none at γ = 1.
    pub fn byte_sums(&self) -> Option<[Tensor<3>; 4]> {
        self.byte_sums.as_ref().map(|sums| sums.each_ref().map(|sum| {
            let width = self.physical_endpoint_width();
            self.unpack_endpoint_rows(sum.clone().inner().unsqueeze_dim::<4>(3), 0.0).reshape([self.rows, self.queries, width])
        }))
    }

    pub(crate) fn physical_endpoint_width(&self) -> usize {
        self.endpoint_layout.as_ref().map_or_else(||self.potentials[1].dims()[2], |layout|layout.physical)
    }

    pub(crate) fn compact_evidence<'a>(&self, evidence: &'a [ChainEvidence]) -> std::borrow::Cow<'a, [ChainEvidence]> {
        self.endpoint_layout.as_ref().filter(|layout|!layout.shares_physical_axis())
            .map_or(std::borrow::Cow::Borrowed(evidence), |layout|std::borrow::Cow::Owned(layout.evidence(evidence)))
    }

    /// Gather a held head-layout endpoint row into the current compact rectangle.
    pub(crate) fn pack_endpoint_rows(&self, values: Tensor<3>, fill: f32) -> Tensor<3> {
        let Some(layout) = self.endpoint_layout.as_ref().filter(|layout|!layout.shares_physical_axis()) else {
            return self.to_chain(values);
        };
        let (documents, slots, _) = self.dims();
        let (indices, padding) = layout.slot_indices(&self.documents, self.queries, slots, &values.device());
        values.reshape([self.rows*self.queries*layout.physical]).select(0,indices)
            .reshape([documents,slots,layout.width]).mask_fill(padding,fill)
    }

    pub(crate) fn unpack_endpoint_rows(&self, values: Tensor<4>, fill: f32) -> Tensor<4> {
        if let Some(layout) = self.endpoint_layout.as_ref().filter(|layout|!layout.shares_physical_axis()) {
            return layout.unpack(&self.documents, self.rows, self.queries, values, fill);
        }
        let [documents, slots, width, channels] = values.dims();
        self.to_rows_with_fill(values.reshape([documents,slots,width*channels]),fill).reshape([self.rows,self.queries,width,channels])
    }

    /// Apply raw-boundary virtual evidence after base leaf normalization. For each
    /// hidden endpoint with base tempered conditional p and log factor u, the token
    /// factor gains log E_p exp(u); its conditional becomes p exp(u)/E_p exp(u).
    /// The product is the original joint times exp(u), with no second tempering.
    pub(crate) fn conditioned_bytes(&self,condition:&[ChainEvidence])->Self {
        let mut result=self.clone();
        let (documents, slots, _) = self.dims();
        if documents == 0 || slots == 0 {return result;}
        let Some(virtuals)=result.virtual_evidence.as_mut() else{return result;};
        if matches!(virtuals.byte_factors, Some(ByteFactors::Applied)) {return result;}
        let Some(factors)=virtuals.byte_factors.take() else{return result;};
        virtuals.byte_factors=Some(ByteFactors::Applied);
        let [_, _, tokens, bytes] = self.byte_log_probabilities[0].dims();
        let device = self.gates.device();
        let alias_indices = match &factors {
            ByteFactors::Applied => unreachable!("byte evidence was already applied"),
            ByteFactors::Canonical(factors) => factors.aliases.iter().map(|aliases| {
                (!aliases.is_empty()).then(|| {
                    let at = |values| int(values, [aliases.len()], &device);
                    let token = |alias: &BoundaryAlias| alias.token.unwrap_or(tokens - 1);
                    (
                        at(aliases.iter().map(|alias| alias.boundary as i32).collect()),
                        at(aliases.iter().map(|alias| (token(alias) * bytes + alias.byte) as i32).collect()),
                    )
                })
            }).collect::<Vec<_>>(),
            #[cfg(test)]
            ByteFactors::Dense(_) => Vec::new(),
        };
        for f in 0..4 {
            let log=self.byte_log_probabilities[f].clone();
            let (fixed,_)=self.field_masks(condition,f+1);
            let base = self.byte_sums.as_ref().map(|sums| &sums[f]);
            let (token, law) = match &factors {
                ByteFactors::Applied => unreachable!("byte evidence was already applied"),
                ByteFactors::Canonical(factors) => {
                    let [_, _, boundaries] = factors.canonical[f].dims();
                    let canonical = factors.canonical[f].clone()
                        .mask_fill(fixed.reshape([documents, slots, 1]).expand([documents, slots, boundaries]), 0.0);
                    let mut partitions = Vec::with_capacity(documents);
                    let mut laws = Vec::with_capacity(documents);
                    for (doc, aliases) in alias_indices.iter().enumerate() {
                        // Only the document being conditioned gets a byte factor buffer. Keeping
                        // the full byte reduction here also preserves its gradient reduction order.
                        let u = if let Some((canonical_at, byte_at)) = aliases {
                            let values = canonical.clone().narrow(0, doc, 1).reshape([slots, boundaries])
                                .select(1, canonical_at.clone());
                            Tensor::<2>::zeros([slots, tokens * bytes], &device)
                                .select_assign(1, byte_at.clone(), values, IndexingUpdateOp::Assign)
                                .reshape([1, slots, tokens, bytes])
                        } else {
                            Tensor::<4>::zeros([1, 1, 1, 1], &device)
                        };
                        let (token, law) = tilt_byte_law(log.clone().narrow(0, doc, 1),
                            u, base.map(|sum| sum.clone().narrow(0, doc, 1)), self.temperature);
                        partitions.push(token);
                        laws.push(law);
                    }
                    (Tensor::cat(partitions, 0), Tensor::cat(laws, 0))
                }
                #[cfg(test)]
                ByteFactors::Dense(factors) => {
                    let u = factors[f].clone().mask_fill(fixed.reshape([documents, slots, 1, 1])
                        .expand([documents, slots, tokens, bytes]), 0.0);
                    tilt_byte_law(log, u, base.cloned(), self.temperature)
                }
            };
            virtuals.values[f+1]=virtuals.values[f+1].clone()+token;
            result.byte_log_probabilities[f]=law;
        }
        result
    }

    /// The same call at temperature 1: log ψ with no byte sums; nothing else changes (γ acts on
    /// the leaf ψ(t)·P(b|t) only, S2 §5).
    pub fn untempered(&self) -> ChainCall {
        debug_assert!(self.virtual_evidence.as_ref().is_none_or(|evidence|
            !matches!(evidence.byte_factors, Some(ByteFactors::Applied))),
            "untemper the base circuit before applying byte evidence");
        let temperature = f64::from(self.temperature);
        let potentials = std::array::from_fn(|field| match &self.byte_sums {
            Some(sums) if field != RELATION => (self.potentials[field].clone() - finite_shift(sums[field - 1].clone())) * temperature,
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
            .map(move |k| (document.row * self.queries + document.slots.get(k.min(document.slots.len().saturating_sub(1))).copied().unwrap_or(0)) as i32)).collect(),
            [documents * slots], &rows.device());
        rows.reshape([self.rows * self.queries, classes]).select(0, index).reshape([documents, slots, classes])
    }

    pub(crate) fn dims(&self) -> (usize, usize, usize) {
        let [documents, slots, _] = self.potentials[0].dims();
        (documents, slots, self.log_transition.dims()[0])
    }

    pub(crate) fn intrinsic(&self) -> Intrinsic {
        Intrinsic::from_parameters(self.log_initial.clone(), self.log_transition.clone())
    }

    pub(crate) fn transfer(&self, intrinsic: &Intrinsic) -> Transfer {
        match &self.role_log_transitions {
            Some(weights) => Transfer::new_typed(weights.clone(), self.groups),
            None => Transfer::new(intrinsic.log_transition.clone(), self.groups),
        }
    }

    pub(crate) fn endpoint_coordinates(&self, document: usize) -> Vec<(PointerEndpoint, usize)> {
        if let Some(order) = &self.endpoint_order {
            return order.coordinates(document);
        }
        // Tensor-only fixtures use disjoint byte ranges for their token classes.
        let [_, _, tokens, bytes] = self.byte_log_probabilities[0].dims();
        (0..tokens.saturating_sub(1)).flat_map(|token| (0..bytes).map(move |byte_offset|
            (PointerEndpoint { token, byte_offset }, token * bytes + byte_offset))).collect()
    }

    /// Host masks of one evidence list: per field `revealed [Dd,Qm]` and `allowed [Dd,Qm,V]`.
    pub(crate) fn field_masks(&self, evidence: &[ChainEvidence], field: usize) -> (Tensor<3, Bool>, Tensor<3, Bool>) {
        let (documents, slots, _) = self.dims();
        let classes = self.potentials[field].dims()[2];
        let device = self.gates.device();
        let mut revealed = vec![false; documents * slots];
        let mut allowed = vec![false; documents * slots * classes];
        for (document, evidence) in evidence.iter().enumerate() {
            for (slot, fields) in evidence.fields.iter().enumerate() {
                match &fields[field] {
                    FieldEvidence::Hidden => (),
                    FieldEvidence::Values(values) => {
                        revealed[document * slots + slot] = true;
                        for &value in values {
                            assert!(value < classes + usize::from(field != RELATION), "field value outside its support");
                            if value < classes { allowed[(document * slots + slot) * classes + value] = true; }
                        }
                    }
                    FieldEvidence::EndpointValues(points) => {
                        assert_ne!(field, RELATION, "relation evidence uses relation class values");
                        revealed[document * slots + slot] = true;
                        for point in points {
                            assert!(point.token < classes, "endpoint token outside its support");
                            allowed[(document * slots + slot) * classes + point.token] = true;
                        }
                    }
                }
            }
        }
        (boolean(revealed, [documents, slots, 1], &device), boolean(allowed, [documents, slots, classes], &device))
    }

    /// The Eq. (10) leaf ingredients of every field under a conditioning state.
    pub(crate) fn banks(&self, condition: &[ChainEvidence]) -> [FieldBank; CHAIN_FIELDS] {
        std::array::from_fn(|field| self.bank(condition, field))
    }

    /// The Eq. (10) leaf ingredients of one field under a conditioning state.
    pub(crate) fn bank(&self, condition: &[ChainEvidence], field: usize) -> FieldBank {
        let (documents, slots, _) = self.dims();
        let classes = self.potentials[field].dims()[2];
        let (fixed, _) = self.field_masks(condition, field);
        let fixed_values = fixed.expand([documents, slots, classes]);
        let potential = self.potentials[field].clone();
        let soft = self.virtual_evidence.as_ref().map(|v| v.values[field].clone().mask_fill(fixed_values, 0.0));
        let table = self.tables[field].clone();
        #[cfg(test)]
        let tempered_presence = TEMPERED_PRESENCE.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let tempered_presence = false;
        let (normaliser, empty_normaliser) = if field == RELATION && !tempered_presence {
            let (positive, all) = self.relation_normalisers(&potential, &table);
            (positive, Some(all))
        } else { (log_product(potential.clone(), table.clone()), None) };
        FieldBank { empty:(field==RELATION).then_some(self.no_relation), normaliser, empty_normaliser,
            potential, soft, table,byte_log_probabilities:(field!=RELATION).then(||self.byte_log_probabilities[field-1].clone()),
            byte_sum:if field==RELATION {None}else{self.byte_sums.as_ref().map(|sums|sums[field-1].clone())},
            byte_temperature:self.temperature }
    }

    /// Simplification R17 (design choice): temperature sharpens relation identity within positive
    /// mass but leaves EMPTY-versus-positive presence at temperature one, not fully tempered.
    ///
    /// The byte-offset conditional is token-conditioned only; offset is marginalized into the
    /// endpoint token potential rather than represented as a latent chain-state variable (R18).
    /// The relation leaf's normalisers. Extra adaptation (H107 candidate 1): exempt per-slot
    /// presence, not fact identity, from S2 §5 tempering. With a = log ψ/γ (the call's potential)
    /// and b = γa = log ψ, per chain state s the EMPTY leaf is b_E + t_E,s − N₁(s) = log P₁(E|s)
    /// and a positive event A has leaf log Σ_{r∈A} e^{a_r + t_r,s} − n⁺(s),
    ///   N₁ = log Σ_r e^{b_r + t_r,s},  N₁⁺ = log Σ_{r≠E} e^{b_r + t_r,s},  N_γ⁺ = log Σ_{r≠E} e^{a_r + t_r,s},
    ///   n⁺ = N_γ⁺ − N₁⁺ + N₁,
    /// so EMPTY against a fact is the temperature-1 split P₁(E|s) and γ sharpens only which
    /// relation given a fact; the leaf sums to one per state, and at γ = 1 n⁺ = N₁ and the leaf
    /// is Eq. (10) unchanged. A slot whose only legal relation is EMPTY (RelationDomains admits
    /// {EMPTY}; padding uses it) has N_γ⁺ = N₁⁺ = −∞ and no finite positive leaf: both shifts
    /// read 0, so n⁺ = N₁ there and −∞ − (−∞) is never formed. Returns (n⁺, N₁).
    fn relation_normalisers(&self, potential: &Tensor<3>, table: &Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        if self.temperature == 1.0 {
            let all = log_product(potential.clone(), table.clone());
            return (all.clone(), all);
        }
        let unit = potential.clone() * f64::from(self.temperature);
        let all = log_product(unit.clone(), table.clone());
        let unit_positive = log_product(self.without_empty(unit), table.clone());
        let tempered_positive = log_product(self.without_empty(potential.clone()), table.clone());
        (finite_shift(tempered_positive) - finite_shift(unit_positive) + all.clone(), all)
    }

    /// A relation tensor `[Dd,Qm,|R|]` with its EMPTY column at −∞.
    pub(crate) fn without_empty(&self, relation: Tensor<3>) -> Tensor<3> {
        let [documents, slots, _] = relation.dims();
        relation.slice_assign([0..documents, 0..slots, self.no_relation..self.no_relation + 1],
            Tensor::full([documents, slots, 1], f32::NEG_INFINITY, &self.gates.device()))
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
        let mut event = bank.potential.clone().mask_fill(revealed_values.bool_and(allowed.bool_not()), f32::NEG_INFINITY);
        if field==RELATION {event=event.slice_assign([0..documents,0..slots,self.no_relation..self.no_relation+1],
            Tensor::full([documents,slots,1],f32::NEG_INFINITY,&self.gates.device()));}
        match &bank.soft {
            Some(soft) => (event + soft.clone(), padded.clone()),
            None => (event, if field == RELATION { padded.clone() } else { revealed.bool_not().bool_or(padded.clone()) }),
        }
    }

    /// Local EMPTY leaf: relation Eq.(10) with presence at temperature 1 (`relation_normalisers`),
    /// deterministic null endpoints, and EMPTY's single soft factor when relation is hidden (H146).
    fn empty_leaves(&self, evidence:&[ChainEvidence], _condition:&[ChainEvidence], banks:&[FieldBank;CHAIN_FIELDS])->Tensor<3> {
        let (documents,slots,states)=self.dims();let device=self.gates.device();let bank=&banks[RELATION];
        let (potential,normaliser)=match &bank.empty_normaliser {
            Some(all)=>(bank.potential.clone()*f64::from(self.temperature),all.clone()),
            None=>(bank.potential.clone(),bank.normaliser.clone()),
        };
        let mut leaf=potential.slice([0..documents,0..slots,self.no_relation..self.no_relation+1])
            +bank.table.clone().slice([0..bank.table.dims()[0],self.no_relation..self.no_relation+1,0..states])
            -finite_shift(normaliser);
        if let Some(soft)=&bank.soft {leaf=leaf+soft.clone().slice([0..documents,0..slots,self.no_relation..self.no_relation+1]);}
        let blocked=boolean((0..documents*slots).map(|flat| {
            let (d,s)=(flat/slots,flat%slots);
            s>=self.counts[d] || (0..2).any(|role| evidence[d].endpoint_pairs(s, role).is_some())
                || (0..CHAIN_FIELDS).any(|f|match &evidence[d].fields[s][f] {
                FieldEvidence::Hidden=>false,
                FieldEvidence::Values(values)=>!values.contains(&if f==RELATION {self.no_relation}else{self.potentials[f].dims()[2]}),
                FieldEvidence::EndpointValues(_)=>true,
            })
        }).collect(),[documents,slots,1],&device);
        leaf.mask_fill(blocked.expand([documents,slots,states]),f32::NEG_INFINITY)
    }

    /// Chain inputs of one evidence list (one per document) under the conditioning
    /// state `condition` (evidence ⊇ condition): soft evidence weighs the fields hidden
    /// in the condition.
    pub(crate) fn inputs(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence]) -> ChainInputs {
        if self.dims().1==0 {return self.inputs_without_slots(evidence, condition);}
        self.inputs_with(evidence, condition, &self.banks(condition), None)
    }

    /// The inputs of a call without slots.
    fn inputs_without_slots(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence]) -> ChainInputs {
        let (documents, _, states) = self.dims();
        assert_eq!(evidence.len(), documents, "one evidence per chain document");
        assert_eq!(condition.len(), documents, "one condition per chain document");
        for evidence in evidence { assert!(evidence.fields.is_empty(), "evidence covers the document slots"); }
        let device = self.gates.device();
        let leaves=std::array::from_fn(|_|Tensor::zeros([documents,0,states],&device));
        ChainInputs {event_totals:leaves.clone(),leaves,
            empty:Tensor::zeros([documents,0,states],&device),gates:self.gates.clone(),initial_gates:self.initial_gates.clone(),
            padded:self.padded(),programs:Vec::new(),boundary:None}
    }

    /// `inputs` from this call's `banks` under `condition`. With `reuse = Some((base, field))`
    /// every field's leaf but `field`'s is `base`'s: for a call and evidence that differ from
    /// those of `base` only at `field` (and banks equal but at `field`).
    pub(crate) fn inputs_with(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS],
        reuse: Option<(&ChainInputs, usize)>) -> ChainInputs {
        let (documents, slots, states) = self.dims();
        if slots==0 {return self.inputs_without_slots(evidence, condition);}
        assert_eq!(evidence.len(), documents, "one evidence per chain document");
        assert_eq!(condition.len(), documents, "one condition per chain document");
        for (evidence, &count) in evidence.iter().zip(&self.counts) {
            assert_eq!(evidence.fields.len(), count, "evidence covers the document slots");
            assert!(evidence.slot_endpoint_pairs.is_empty() || evidence.slot_endpoint_pairs.len() == count,
                "endpoint pair evidence covers the document slots");
        }
        let padded = self.padded();
        let mut totals = Vec::with_capacity(CHAIN_FIELDS);
        let leaves = std::array::from_fn(|field| match reuse {
            Some((base, changed)) if changed != field => {
                totals.push(base.event_totals[field].clone());
                base.leaves[field].clone()
            }
            _ => {
                let bank = &banks[field];
                let (event, unit) = self.leaf_event(bank, evidence, field, &padded);
                let total = if field!=RELATION && bank.soft.is_none()
                    && evidence.iter().all(|doc|doc.fields.iter().all(|slot|matches!(slot[field],FieldEvidence::Hidden))) {
                    bank.normaliser.clone()
                } else {
                    log_product(event,bank.table.clone())
                };
                let leaf = (total.clone() - finite_shift(bank.normaliser.clone())).mask_fill(unit.expand([documents, slots, states]), 0.0);
                totals.push(total);
                with_alias_leaves(leaf, bank, evidence, field)
            }
        });
        let event_totals = totals.try_into().expect("one event total per field");
        let programs = crate::chain_partial::slot_programs(self, evidence, banks, &leaves);
        let empty = self.empty_leaves(evidence, condition, banks);
        ChainInputs { leaves, event_totals, empty, gates:self.gates.clone(), initial_gates:self.initial_gates.clone(), padded, programs, boundary:None }
    }
    /// The same call with every tensor detached and off the autodiff backend.
    pub fn without_autodiff(&self) -> Self {
        fn plain<const D: usize>(t: &Tensor<D>) -> Tensor<D> { t.clone().detach().inner() }
        Self {
            documents: self.documents.clone(), counts: self.counts.clone(),
            potentials: self.potentials.each_ref().map(plain), tables: self.tables.each_ref().map(plain),
            gates: plain(&self.gates),
            initial_gates: plain(&self.initial_gates),
            virtual_evidence: self.virtual_evidence.as_ref().map(|v| VirtualEvidence {
                values: v.values.each_ref().map(plain),
                byte_factors:v.byte_factors.as_ref().map(|f| f.select(0..self.documents.len(), plain, plain)) }),
            log_initial: plain(&self.log_initial), log_transition: plain(&self.log_transition),
            role_log_transitions: self.role_log_transitions.as_ref().map(plain),
            no_relation:self.no_relation,
            groups: self.groups, rows: self.rows, queries: self.queries, temperature: self.temperature,
            byte_sums: self.byte_sums.as_ref().map(|sums| sums.each_ref().map(plain)),
            byte_log_probabilities:self.byte_log_probabilities.each_ref().map(plain),
            query_source:self.query_source.clone(),
            endpoint_layout:self.endpoint_layout.clone(),
            endpoint_order:self.endpoint_order.clone(),
        }
    }

    /// The call on its documents `listed` (indices into `documents()`, ascending) alone: every
    /// per-document tensor gathered to them and cut to the widest listed document's slots; the
    /// head layout (rows, queries and source metadata) unchanged, so `to_chain` and
    /// `to_rows` map as before and unlisted rows read zero. Every document is its own chain (its
    /// own gates, padded slots identities), so each listed document's laws, draws and scores are
    /// the full call's.
    pub fn documents_subset(&self, listed: &[usize]) -> Self {
        assert!(listed.windows(2).all(|pair| pair[0] < pair[1]) && listed.last().is_none_or(|&d| d < self.documents.len()),
            "listed documents ascend inside the call");
        let (_, slots, _) = self.dims();
        let counts = listed.iter().map(|&d| self.counts[d]).collect::<Vec<_>>();
        // A call with slots keeps at least one, the padded column its empty documents read.
        let width = counts.iter().copied().max().unwrap_or(0).max(slots.min(1));
        let index = int(listed.iter().map(|&d| d as i32).collect(), [listed.len()], &self.gates.device());
        let pick2 = |t: &Tensor<2>| t.clone().select(0, index.clone());
        let pick3 = |t: &Tensor<3>| { let [_, _, v] = t.dims(); t.clone().select(0, index.clone()).slice([0..listed.len(), 0..width, 0..v]) };
        let pick4 = |t: &Tensor<4>| { let [_, _, a, b] = t.dims(); t.clone().select(0, index.clone()).slice([0..listed.len(), 0..width, 0..a, 0..b]) };
        let endpoint_layout=self.endpoint_layout.as_ref().map(|layout| layout.subset(listed));
        let take_tokens=|device:&Device| {
            let old=self.endpoint_layout.as_ref()?;
            let new=endpoint_layout.as_ref()?;
            (new.width!=old.width).then(||int((0..new.width-1).chain([old.width-1]).map(|t|t as i32).collect(),[new.width],device))
        };
        let tokens=take_tokens(&self.gates.device());
        let endpoint3=|value:&Tensor<3>| {
            let value=pick3(value);
            if let Some(tokens)=&tokens {value.select(2,tokens.clone())} else {value}
        };
        let endpoint4=|value:&Tensor<4>| {
            let value=pick4(value);
            if let Some(tokens)=&tokens {value.select(2,tokens.clone())} else {value}
        };
        Self {
            documents: listed.iter().map(|&d| self.documents[d].clone()).collect(), counts,
            potentials: std::array::from_fn(|f|if f==RELATION {pick3(&self.potentials[f])} else {endpoint3(&self.potentials[f])}),
            tables: std::array::from_fn(|f|{
                let table=self.tables[f].clone().select(0,index.clone());
                if f!=RELATION && let Some(tokens)=&tokens {table.select(1,tokens.clone())} else {table}
            }),
            gates: self.gates.clone().select(0, index.clone()).slice([0..listed.len(), 0..width]),
            initial_gates: pick2(&self.initial_gates),
            virtual_evidence: self.virtual_evidence.as_ref().map(|v| VirtualEvidence {
                values: std::array::from_fn(|f|if f==RELATION {pick3(&v.values[f])} else {endpoint3(&v.values[f])}),
                byte_factors: v.byte_factors.as_ref().map(|f| f.select(listed.iter().copied(), pick3, endpoint4)) }),
            log_initial: self.log_initial.clone(), log_transition: self.log_transition.clone(),
            role_log_transitions: self.role_log_transitions.clone(),
            no_relation: self.no_relation, groups: self.groups, rows: self.rows, queries: self.queries, temperature: self.temperature,
            byte_sums: self.byte_sums.as_ref().map(|sums| sums.each_ref().map(endpoint3)),
            byte_log_probabilities: self.byte_log_probabilities.each_ref().map(endpoint4),
            query_source: self.query_source.as_ref().map(|source| {
                let device=source.source.device();
                let index = int(listed.iter().map(|&d| d as i32).collect(), [listed.len()], &device);
                let (mut value,mut outside)=(source.source.clone().select(0,index.clone()),source.outside.clone().select(0,index));
                if let Some(tokens)=take_tokens(&device) {value=value.select(1,tokens.clone());outside=outside.select(1,tokens);}
                QuerySource {source:value,outside,tokens:source.tokens.clone()}
            }),
            endpoint_layout,
            endpoint_order: self.endpoint_order.as_ref().map(|order| order.subset(listed)),
        }
    }
}

/// The alias sets of a field in document slots without a pair or exclusion program.
pub(crate) fn plain_aliases(evidence: &[ChainEvidence], field: usize) -> Vec<AliasEntry<'_>> {
    evidence.iter().enumerate().flat_map(|(document, evidence)| evidence.fields.iter().enumerate()
        .filter_map(move |(slot, fields)| match &fields[field] {
            FieldEvidence::EndpointValues(points) if !crate::chain_partial::program_document(evidence, slot) => {
                Some((document, slot, points.as_slice(), false))
            }
            _ => None,
        })).collect()
}

/// `leaf [D,Q,S]` of `field` with each plain slot's alias-set leaf replaced by its exact leaf
/// (`endpoint_leaves`: the aliases' own bytes), where the token-level leaf would sum every byte of
/// each allowed token. The same leaf a slot program gives the set (`Leaf::EndpointSet`).
fn with_alias_leaves(leaf: Tensor<3>, bank: &FieldBank, evidence: &[ChainEvidence], field: usize) -> Tensor<3> {
    if field == RELATION { return leaf; }
    let entries = plain_aliases(evidence, field);
    if entries.is_empty() { return leaf; }
    let _alias = dre_core::profile::columns(dre_core::profile::Column::AliasLeaves, 0);
    let [documents, slots, states] = leaf.dims();
    let device = leaf.device();
    let flat = int(entries.iter().map(|&(document, slot, _, _)| (document * slots + slot) as i32).collect(),
        [entries.len()], &device);
    leaf.reshape([documents * slots, states]).select_assign(0, flat,
        crate::chain_kernels::endpoint_leaves(bank, &entries) + 0.0, IndexingUpdateOp::Assign)
        .reshape([documents, slots, states])
}

