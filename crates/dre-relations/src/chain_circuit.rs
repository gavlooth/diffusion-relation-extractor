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
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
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
            transition: Param::from_tensor(Tensor::full([CHAIN_FIELDS, self.states, self.states], uniform, device)),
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
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
        }
    }
}

// Simplification R13 (design choice): inter-slot and within-slot dependencies pass through one finite S-state chain; it supplies no exact global all-different/duplicate constraint.
/// Intrinsic ω (ρ and the five W matrices trained by Eq. (9)) and the neural leaf projections.
#[derive(Module, Debug)]
pub struct ChainCircuit {
    /// log ρ `[S]`, normalised.
    pub initial: Param<Tensor<1>>,
    /// log W `[5,S,S]`, each edge matrix row normalised.
    pub transition: Param<Tensor<3>>,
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
    mixed: bool,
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

/// Eq. (9) expected counts in the initial law and each of the five edge families.
#[derive(Debug, Clone)]
pub struct FlowSet {
    pub initial: Tensor<1>,
    pub transition: Tensor<3>,
}

/// F⁺ from target ∧ condition, F⁻ from the condition (S2 Algorithm 2).
#[derive(Debug, Clone)]
pub struct ChainFlows { pub positive: FlowSet, pub negative: FlowSet }

pub use crate::chain_likelihood::EventFlowLeaves;
pub use crate::chain_queries::{ConditionPass, EvidencePosterior, HeldFieldLaws, SlotAnswers, SlotQuery, SlotRoleQuery};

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
    #[cfg(test)]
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
    pub laws: Option<[FactoredByteLaw; 4]>,
}

#[derive(Debug, Clone)]
pub(crate) struct ByteTilt {
    pub canonical: Tensor<3>,
    pub alias: Tensor<3, Int>,
    /// The change to the tempered token partition after applying the byte factors.
    pub log_partition: Tensor<3>,
    pub temperature: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct FactoredByteLaw {
    pub query: Tensor<3>,
    pub source: Tensor<3>,
    pub outside: Tensor<3, Bool>,
    pub tilt: Option<ByteTilt>,
}

#[derive(Debug, Clone)]
pub(crate) enum ByteLaw {
    Factored(FactoredByteLaw),
    #[cfg(test)]
    Dense(Tensor<4>),
}

pub(crate) type ByteEntry = (usize, usize, PointerEndpoint);

fn selected_byte_rows(entries:&[ByteEntry],bytes:usize)->(Vec<(usize,usize,usize)>,Vec<i32>) {
    let mut groups=std::collections::BTreeMap::new();
    let mut rows=Vec::new();
    let indices=entries.iter().map(|&(d,q,point)| {
        assert!(point.byte_offset<bytes,"byte offset outside token support");
        let coord=(d,q,point.token);
        let index=*groups.entry(coord).or_insert_with(|| {
            let index=rows.len();rows.push(coord);index
        });
        i32::try_from(index*bytes+point.byte_offset).expect("selected byte index fits i32")
    }).collect();
    (rows,indices)
}

pub(crate) struct ByteAdjoints {
    pub query: Tensor<3>,
    pub source: Tensor<3>,
    pub canonical: Option<Tensor<3>>,
    pub log_partition: Option<Tensor<3>>,
}

impl ByteAdjoints {
    pub(crate) fn combine(self, other: Self, combine: impl Fn(Tensor<3>, Tensor<3>) -> Tensor<3>) -> Self {
        Self {
            query: combine(self.query, other.query),
            source: combine(self.source, other.source),
            canonical: self.canonical.zip(other.canonical).map(|(a, b)| combine(a, b)),
            log_partition: self.log_partition.zip(other.log_partition).map(|(a, b)| combine(a, b)),
        }
    }

    pub(crate) fn join_documents(parts: &[Self]) -> Self {
        let join = |select: fn(&Self) -> &Tensor<3>| {
            Tensor::cat(parts.iter().map(|part| select(part).clone()).collect(), 0)
        };
        Self {
            query: join(|part| &part.query),
            source: join(|part| &part.source),
            canonical: parts[0].canonical.as_ref().map(|_| join(|part| part.canonical.as_ref().expect("byte tilt"))),
            log_partition: parts[0].log_partition.as_ref().map(|_| join(|part| part.log_partition.as_ref().expect("byte tilt"))),
        }
    }
}

impl FactoredByteLaw {
    pub(crate) fn dims(&self) -> [usize; 4] {
        let [documents, slots, bytes] = self.query.dims();
        [documents, slots, self.source.dims()[1], bytes]
    }

    pub(crate) fn with_query(&self, query: Tensor<3>) -> Self {
        Self { query, tilt: None, ..self.clone() }
    }

    pub(crate) fn tempered_sum(&self, temperature: f32) -> Tensor<3> {
        let [documents, slots, tokens, bytes] = self.dims();
        let device = self.query.device();
        self.partition(Tensor::zeros([documents, slots, 1], &device),
            Tensor::zeros([documents, tokens, bytes], &device), temperature)
    }

    fn partition(&self, canonical: Tensor<3>, alias: Tensor<3, Int>, temperature: f32) -> Tensor<3> {
        factored_partition::partition(self.query.clone(), self.source.clone(), canonical,
            alias.mask_fill(self.outside.clone(), -1), temperature)
    }

    pub(crate) fn select(&self, query: impl Fn(&Tensor<3>) -> Tensor<3>, source: impl Fn(&Tensor<3>) -> Tensor<3>,
        outside: impl Fn(&Tensor<3, Bool>) -> Tensor<3, Bool>, alias: impl Fn(&Tensor<3, Int>) -> Tensor<3, Int>) -> Self {
        Self { query: query(&self.query), source: source(&self.source), outside: outside(&self.outside),
            tilt: self.tilt.as_ref().map(|tilt| ByteTilt { canonical: query(&tilt.canonical), alias: alias(&tilt.alias),
                log_partition: query(&tilt.log_partition), temperature: tilt.temperature }) }
    }

    fn indices(&self, entries: &[(usize, usize, usize)]) -> (Tensor<1, Int>, Tensor<1, Int>, Tensor<1, Int>) {
        let [_, slots, tokens, _] = self.dims();
        let device = self.query.device();
        let at = |values| int(values, [entries.len()], &device);
        (at(entries.iter().map(|&(d, q, _)| (d * slots + q) as i32).collect()),
            at(entries.iter().map(|&(d, _, t)| (d * tokens + t) as i32).collect()),
            at(entries.iter().map(|&(d, q, t)| ((d * slots + q) * tokens + t) as i32).collect()))
    }

    fn base_rows(&self, q: Tensor<1, Int>, t: Tensor<1, Int>) -> Tensor<2> {
        let [documents, slots, tokens, bytes] = self.dims();
        let count = q.dims()[0];
        let query = self.query.clone().reshape([documents * slots, bytes]).select(0, q).reshape([count, 1, bytes]);
        let source = self.source.clone().reshape([documents * tokens, bytes]).select(0, t.clone()).reshape([count, 1, bytes]);
        let outside = self.outside.clone().reshape([documents * tokens, bytes]).select(0, t).reshape([count, 1, bytes]);
        byte_log_law(query, source, outside).reshape([count, bytes])
    }

    pub(crate) fn token_rows(&self, entries: &[(usize, usize, usize)]) -> Tensor<2> {
        let [documents, slots, tokens, bytes] = self.dims();
        let count = entries.len();
        if count == 0 { return Tensor::zeros([0, bytes], &self.query.device()); }
        let (q, t, at) = self.indices(entries);
        let log = self.base_rows(q.clone(), t.clone());
        let Some(tilt) = &self.tilt else { return log; };
        let classes = tilt.canonical.dims()[2];
        let alias = tilt.alias.clone().reshape([documents * tokens, bytes]).select(0, t)
            + q.reshape([count, 1]) * classes as i32;
        let factors = tilt.canonical.clone().reshape([documents * slots * classes])
            .select(0, alias.reshape([count * bytes])).reshape([count, bytes]);
        let partition = tilt.log_partition.clone().reshape([documents * slots * tokens]).select(0, at);
        log + (factors - finite_shift(partition).reshape([count, 1])) * f64::from(tilt.temperature)
    }

    /// Direct adjoint of the selected untempered byte law. The partition's own
    /// backward separately propagates its contribution to the byte factors.
    pub(crate) fn adjoint(&self, entries: &[ByteEntry], gradient: Tensor<1>) -> ByteAdjoints {
        if entries.is_empty() { return self.zero_adjoints(); }
        let bytes = self.dims()[3];
        let device = self.query.device();
        let (coords,offsets)=selected_byte_rows(entries,bytes);
        let count=coords.len();
        let row_gradient=Tensor::<1>::zeros([count*bytes],&device)
            .select_assign(0,int(offsets,[entries.len()],&device),gradient,IndexingUpdateOp::Add).reshape([count,bytes]);
        self.adjoint_rows(&coords, row_gradient)
    }

    pub(crate) fn zero_adjoints(&self) -> ByteAdjoints {
        let device = self.query.device();
        ByteAdjoints {
            query: Tensor::zeros(self.query.dims(), &device),
            source: Tensor::zeros(self.source.dims(), &device),
            canonical: self.tilt.as_ref().map(|tilt| Tensor::zeros(tilt.canonical.dims(), &device)),
            log_partition: self.tilt.as_ref().map(|tilt| Tensor::zeros(tilt.log_partition.dims(), &device)),
        }
    }

    /// Full token-byte rows for a tile of selected slots in one document.
    pub(crate) fn adjoint_slots(&self, slots: &[usize], gradient: Tensor<3>) -> ByteAdjoints {
        let [documents, _, tokens, bytes] = self.dims();
        assert_eq!(documents, 1);
        let coords = slots.iter().flat_map(|&slot| (0..tokens).map(move |token| (0, slot, token))).collect::<Vec<_>>();
        self.adjoint_rows(&coords, gradient.reshape([coords.len(), bytes]))
    }

    fn adjoint_rows(&self, coords: &[(usize, usize, usize)], row_gradient: Tensor<2>) -> ByteAdjoints {
        let [documents, slots, tokens, bytes] = self.dims();
        let device = self.query.device();
        let count = coords.len();
        let (q, t, at) = self.indices(coords);
        let prob=self.base_rows(q.clone(),t.clone()).exp();
        let total=row_gradient.clone().sum_dim(1);
        let occurrences=row_gradient.clone()-prob*total.clone();
        let accum = |shape: [usize; 3], index| Tensor::<2>::zeros([shape[0] * shape[1], bytes], &device)
            .select_assign(0, index, occurrences.clone(), IndexingUpdateOp::Add).reshape(shape);
        let query = accum([documents, slots, bytes], q.clone());
        let source = accum([documents, tokens, bytes], t.clone());
        let (canonical, log_partition) = self.tilt.as_ref().map_or((None, None), |tilt| {
            let classes = tilt.canonical.dims()[2];
            let alias=tilt.alias.clone().reshape([documents*tokens,bytes]).select(0,t)
                +q.reshape([count,1])*classes as i32;
            let gamma=f64::from(tilt.temperature);
            let canonical = Tensor::<1>::zeros([documents * slots * classes], &device)
                .select_assign(0,alias.reshape([count*bytes]),row_gradient.reshape([count*bytes])*gamma,IndexingUpdateOp::Add)
                .reshape([documents,slots,classes]);
            let partition = Tensor::<1>::zeros([documents * slots * tokens], &device)
                .select_assign(0,at,total.reshape([count])*(-gamma),IndexingUpdateOp::Add).reshape([documents,slots,tokens]);
            (Some(canonical), Some(partition))
        });
        ByteAdjoints { query, source, canonical, log_partition }
    }
}

impl ByteLaw {
    pub(crate) fn dims(&self) -> [usize; 4] {
        match self { Self::Factored(law) => law.dims(), #[cfg(test)] Self::Dense(law) => law.dims() }
    }

    fn document(&self, document: usize) -> Self {
        match self {
            Self::Factored(law) => Self::Factored(law.select(
                |value| value.clone().narrow(0, document, 1),
                |value| value.clone().narrow(0, document, 1),
                |value| value.clone().narrow(0, document, 1),
                |value| value.clone().narrow(0, document, 1),
            )),
            #[cfg(test)]
            Self::Dense(law) => Self::Dense(law.clone().narrow(0, document, 1)),
        }
    }

    pub(crate) fn token_rows(&self, entries: &[(usize, usize, usize)]) -> Tensor<2> {
        match self {
            Self::Factored(law) => law.token_rows(entries),
            #[cfg(test)] Self::Dense(law) => {
                let [documents, slots, tokens, bytes] = law.dims();
                let at = int(entries.iter().map(|&(d, q, t)| ((d * slots + q) * tokens + t) as i32).collect(),
                    [entries.len()], &law.device());
                law.clone().reshape([documents * slots * tokens, bytes]).select(0, at)
            }
        }
    }

    pub(crate) fn gather(&self, entries: &[ByteEntry]) -> Tensor<1> {
        let bytes=self.dims()[3];
        let (coords,offsets)=selected_byte_rows(entries,bytes);
        let rows=self.token_rows(&coords);
        let offsets=int(offsets,[entries.len()],&rows.device());
        rows.reshape([coords.len()*bytes]).select(0,offsets)
    }

    pub(crate) fn rows(&self, entries: &[(usize, usize)]) -> Tensor<3> {
        let [_, _, tokens, bytes] = self.dims();
        let coords = entries.iter().flat_map(|&(d, q)| (0..tokens).map(move |t| (d, q, t))).collect::<Vec<_>>();
        self.token_rows(&coords).reshape([entries.len(), tokens, bytes])
    }

    pub(crate) fn dense(&self) -> Tensor<4> {
        let [documents, slots, tokens, bytes] = self.dims();
        let coords=(0..documents).flat_map(|d|(0..slots).map(move |q|(d,q))).collect::<Vec<_>>();
        self.rows(&coords).reshape([documents, slots, tokens, bytes])
    }
}

mod factored_partition {
    use burn::backend::{Backend, DispatchKindConversion, DispatchTensor, TensorMetadata, backend_extension,
        autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients,
            ops::{Backward, Ops, OpsKind}}, fusion::custom::TensorSpec, ops::FloatTensorOps,
        tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
    use burn::cubecl::frontend::Tensor as View;
    use burn::cubecl::prelude::*;
    use burn::prelude::{Int, Shape, Tensor};
    use burn::tensor::{DType, IndexingUpdateOp};

    fn partition_meta(query: &TensorSpec, source: &TensorSpec, _canonical: &TensorSpec,
        _alias: &TensorSpec, _temperature: &f32) -> TensorSpec {
        TensorSpec::new(Shape::new([query.shape[0],query.shape[1],source.shape[1]]), query.dtype)
    }

    #[backend_extension(Cube, NdArray: cfg(any(test, feature="cpu-oracle")), Autodiff, Fusion)]
    trait PartitionOps: Backend {
        #[fusion(meta=partition_meta)]
        fn partition(query:FloatTensor<Self>,source:FloatTensor<Self>,canonical:FloatTensor<Self>,alias:IntTensor<Self>,
            temperature:f32)->FloatTensor<Self>;
    }

    pub(super) fn partition(query:Tensor<3>, source:Tensor<3>, canonical:Tensor<3>, alias:Tensor<3,Int>, temperature:f32)->Tensor<3> {
        let [documents,slots,_]=query.dims();
        let tokens=source.dims()[1];
        if documents==0 || slots==0 || tokens==0 {return Tensor::zeros([documents,slots,tokens],&query.device());}
        Tensor::from_dispatch(<burn::backend::Dispatch as PartitionOps>::partition(query.into_dispatch(),source.into_dispatch(),
            canonical.into_dispatch(),alias.cast(DType::I32).into_dispatch(),temperature))
    }

    #[cube(launch,address_type="dynamic")]
    fn partition_kernel(query:&View<f32>,source:&View<f32>,canonical:&View<f32>,alias:&View<i32>,
        output:&mut View<f32>,temperature:f32) {
        let index=ABSOLUTE_POS as usize;
        let (slots,tokens,bytes)=(query.shape(1),source.shape(1),source.shape(2));
        if index>=query.shape(0)*slots*tokens {terminate!();}
        let (doc,slot,token)=(index/(slots*tokens),index/tokens%slots,index%tokens);
        let qb=doc*query.stride(0)+slot*query.stride(1);
        let sb=doc*source.stride(0)+token*source.stride(1);
        let ub=doc*canonical.stride(0)+slot*canonical.stride(1);
        let ab=doc*alias.stride(0)+token*alias.stride(1);
        let missing=f32::cast_from(f32::NEG_INFINITY);
        let mut top=missing;
        for byte in 0usize..bytes {
            if alias[ab+byte*alias.stride(2)]>=0i32 {
                let score=query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)];
                top=f32::max(top,score);
            }
        }
        let mut result=missing;
        if top!=missing {
            let mut base=0.0f32;
            let mut peak=missing;
            let mut sum=0.0f32;
            for byte in 0usize..bytes {
                let factor=alias[ab+byte*alias.stride(2)];
                if factor>=0i32 {
                    let centered=(query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)])-top;
                    base+=centered.exp();
                    let score=centered/temperature+canonical[ub+usize::cast_from(factor)*canonical.stride(2)];
                    if score!=missing {
                        if score>peak {sum=sum*(peak-score).exp()+1.0f32;peak=score;}
                        else {sum+=(score-peak).exp();}
                    }
                }
            }
            if peak!=missing {result=peak+sum.ln()-base.ln()/temperature;}
        }
        let dst=doc*output.stride(0)+slot*output.stride(1)+token*output.stride(2);
        output[dst]=result;
    }

    impl PartitionOps for CubeBackend {
        fn partition(query:CubeTensor,source:CubeTensor,canonical:CubeTensor,alias:CubeTensor,temperature:f32)->CubeTensor {
            let shape=Shape::new([query.shape()[0],query.shape()[1],source.shape()[1]]);
            let output=Self::float_empty(shape.clone(),&query.device,query.dtype.into());
            let count=shape.num_elements();
            if count!=0 {
                let (max_x,max_y,_)=query.client.properties().hardware.max_cube_count;
                let blocks=count.div_ceil(256);
                let x=blocks.min(max_x.min(u16::MAX as u32) as usize);
                let y=blocks.div_ceil(x);
                assert!(y<=max_y as usize);
                let address=crate::cube_address::circuit_address_type([&query,&source,&canonical,&alias,&output]);
                partition_kernel::launch(&query.client,CubeCount::Static(x as u32,y as u32,1),CubeDim::new_1d(256),address,
                    query.clone().into_tensor_arg(),source.into_tensor_arg(),canonical.into_tensor_arg(),alias.into_tensor_arg(),
                    output.clone().into_tensor_arg(),temperature);
            }
            output
        }
    }

    #[cfg(any(test,feature="cpu-oracle"))]
    impl PartitionOps for burn::backend::NdArray {
        fn partition(query:FloatTensor<Self>,source:FloatTensor<Self>,canonical:FloatTensor<Self>,alias:IntTensor<Self>,
            temperature:f32)->FloatTensor<Self> {
            use burn::backend::ndarray::NdArrayTensor;
            let (NdArrayTensor::F32(query),NdArrayTensor::F32(source),NdArrayTensor::F32(canonical),NdArrayTensor::I32(alias))=
                (&query,&source,&canonical,&alias) else {panic!("FP32 byte logits and I32 aliases");};
            let (query,source,canonical,alias)=(query.view(),source.view(),canonical.view(),alias.view());
            let (docs,slots,tokens,bytes)=(query.shape()[0],query.shape()[1],source.shape()[1],source.shape()[2]);
            let mut result=Vec::with_capacity(docs*slots*tokens);
            let lse=|values:&[f64]| {
                let top=values.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                if top==f64::NEG_INFINITY {top} else {top+values.iter().map(|value|(value-top).exp()).sum::<f64>().ln()}
            };
            for d in 0..docs {for q in 0..slots {for t in 0..tokens {
                let mut raw=Vec::new();let mut weighted=Vec::new();
                for c in 0..bytes {
                    let k=alias[[d,t,c]];
                    if k>=0 {
                        let score=f64::from(query[[d,q,c]]+source[[d,t,c]]);
                        raw.push(score);
                        weighted.push(score/f64::from(temperature)+f64::from(canonical[[d,q,k as usize]]));
                    }
                }
                let base=lse(&raw);
                result.push(if base==f64::NEG_INFINITY {f32::NEG_INFINITY} else {(lse(&weighted)-base/f64::from(temperature)) as f32});
            }}}
            Self::float_from_data(burn::tensor::TensorData::new(result,[docs,slots,tokens]),&burn::backend::ndarray::NdArrayDevice::Cpu)
        }
    }

    impl<B:Backend+PartitionOps,C:CheckpointStrategy> PartitionOps for Autodiff<B,C>
    where DispatchTensor: DispatchKindConversion<B> {
        fn partition(query:FloatTensor<Self>,source:FloatTensor<Self>,canonical:FloatTensor<Self>,alias:IntTensor<Self>,
            temperature:f32)->FloatTensor<Self> {
            #[derive(Debug)] struct ByteBackward;
            impl<B:Backend> Backward<B,3> for ByteBackward where DispatchTensor: DispatchKindConversion<B> {
                type State=(FloatTensor<B>,FloatTensor<B>,FloatTensor<B>,IntTensor<B>,f32);
                fn backward(self,ops:Ops<Self::State,3>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                    let derivative=Tensor::<3>::from_primitive::<B>(grads.consume::<B>(&ops.node));
                    let (query,source,canonical,alias,temperature)=ops.state;
                    let (query,source,canonical)=(Tensor::<3>::from_primitive::<B>(query),Tensor::<3>::from_primitive::<B>(source),
                        Tensor::<3>::from_primitive::<B>(canonical));
                    let alias=Tensor::<3,Int>::from_primitive::<B>(alias);
                    let outputs=partition_adjoint(query,source,canonical,alias,derivative,temperature);
                    for (parent,gradient) in ops.parents.into_iter().zip(outputs) {
                        if let Some(parent)=parent {grads.register::<B>(parent.id,gradient.try_into_primitive::<B>().expect("byte partition backend"));}
                    }
                }
            }
            let nodes=[query.node(),source.node(),canonical.node()];
            let (query,source,canonical)=(query.into_primitive(),source.into_primitive(),canonical.into_primitive());
            let result=B::partition(query.clone(),source.clone(),canonical.clone(),alias.clone(),temperature);
            match ByteBackward.prepare::<C>(nodes).compute_bound().stateful() {
                OpsKind::Tracked(prep)=>prep.finish((query,source,canonical,alias,temperature),result),
                OpsKind::UnTracked(prep)=>prep.finish(result),
            }
        }
    }

    fn partition_adjoint(query:Tensor<3>,source:Tensor<3>,canonical:Tensor<3>,alias:Tensor<3,Int>,
        derivative:Tensor<3>,temperature:f32)->[Tensor<3>;3] {
        let [docs,slots,bytes]=query.dims();
        let tokens=source.dims()[1];
        let classes=canonical.dims()[2];
        let device=query.device();
        let query=query.reshape([docs*slots,bytes]);
        let source=source.reshape([docs*tokens,bytes]);
        let alias=alias.reshape([docs*tokens,bytes]);
        let canonical=canonical.reshape([docs*slots*classes]);
        let derivative=derivative.reshape([docs*slots*tokens]);
        let (mut dq,mut ds,mut du)=(Tensor::<2>::zeros([docs*slots,bytes],&device),
            Tensor::<2>::zeros([docs*tokens,bytes],&device),Tensor::<1>::zeros([docs*slots*classes],&device));
        let gamma=f64::from(temperature);
        // Each token cell holds two log laws and their difference during this sweep.
        let rows=(crate::chain_gated::GATED_ELEMENTS/3/bytes).max(1);
        for start in (0..docs*slots*tokens).step_by(rows) {
            let end=(start+rows).min(docs*slots*tokens);
            let count=end-start;
            let index=crate::plan::int((start..end).map(|row|(row/tokens) as i32).collect(),[count],&device);
            let at_source=crate::plan::int((start..end).map(|row|(row/(slots*tokens)*tokens+row%tokens) as i32).collect(),[count],&device);
            let raw=query.clone().select(0,index.clone())+source.clone().select(0,at_source.clone());
            let aliases=alias.clone().select(0,at_source.clone());
            let legal=aliases.clone().greater_equal_elem(0);
            let aliases=aliases.mask_fill(legal.clone().bool_not(),0).cast(index.dtype());
            let address=(aliases+index.clone().reshape([count,1])*classes as i32).reshape([count*bytes]);
            let weights=canonical.clone().select(0,address.clone()).reshape([count,bytes]);
            let raw=raw.mask_fill(legal.bool_not(),f32::NEG_INFINITY);
            let raw=raw.clone()-crate::chain_kernels::finite_shift(raw.max_dim(1));
            let normalise=|scores:Tensor<2>|{
                let total=crate::chain_kernels::log_sum_dim(scores.clone(),1);
                (scores-crate::chain_kernels::finite_shift(total)).exp()
            };
            let p=normalise(raw.clone());
            let tilted=normalise(raw/gamma+weights);
            let weight=derivative.clone().slice([start..end]).reshape([count,1])
                .mask_fill(tilted.clone().sum_dim(1).equal_elem(0.0),0.0);
            let delta=(tilted.clone()-p)*weight.clone()/gamma;
            dq=dq.select_assign(0,index,delta.clone(),IndexingUpdateOp::Add);
            ds=ds.select_assign(0,at_source,delta,IndexingUpdateOp::Add);
            du=du.select_assign(0,address,(tilted*weight).reshape([count*bytes]),IndexingUpdateOp::Add);
        }
        [dq.reshape([docs,slots,bytes]),ds.reshape([docs,tokens,bytes]),du.reshape([docs,slots,classes])]
    }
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
        .mask_fill(outside.clone(), f32::NEG_INFINITY);
    let unsupported=logits.clone().equal_elem(f32::NEG_INFINITY).all_dim(3).expand(shape);
    let log=burn::tensor::activation::log_softmax(logits.mask_fill(unsupported.clone(),0.0),3);
    log.mask_fill(outside.bool_or(unsupported),f32::NEG_INFINITY)
}

/// The log byte partition of each tempered token. No byte support gives −∞.
/// NONE has one legal offset and a zero correction.
#[cfg(test)]
fn tempered_byte_sum(log: Tensor<4>, temperature: f32) -> Tensor<3> {
    let [rows, queries, width, _] = log.dims();
    crate::chain_kernels::log_sum_dim(log / f64::from(temperature), 3).reshape([rows, queries, width])
}

#[cfg(test)]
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
    fn wave5a_factored_byte_partitions_gathers_and_gradients_match_dense_cpu() {
        for plain in [Device::ndarray(),Device::cpu()] { for temperature in [1.0f32,0.1] { for tilted in [false,true] {
            let device=plain.clone().autodiff();
            let query=crate::plan::float(vec![0.4,-0.5,0.6,0.1,0.9,-0.3],[1,2,3],&device).require_grad();
            let source=crate::plan::float(vec![0.7,-0.2,0.1,0.0,0.1,0.2,-0.8,0.4,0.2],[1,3,3],&device).require_grad();
            let outside=boolean(vec![false,false,false,true,true,true,false,true,true],[1,3,3],&device);
            let canonical=crate::plan::float(vec![0.2,-0.3,0.7,0.0,-0.4,0.6,0.3,0.0],[1,2,4],&device).require_grad();
            let addresses=[0,2,1,3,3,3,3,3,3];
            let alias=int(addresses.to_vec(),[1,3,3],&device);
            let mut law=FactoredByteLaw {query:query.clone(),source:source.clone(),outside:outside.clone(),tilt:None};
            let dense=byte_log_law(query.clone(),source.clone(),outside);
            let base_dense=tempered_byte_sum(dense.clone(),temperature);
            let base=law.tempered_sum(temperature);
            let host=|x:Tensor<3>|x.inner().into_data().to_vec::<f32>().unwrap();
            let compare=|l:Vec<f32>,r:Vec<f32>|for(a,b)in l.into_iter().zip(r) {
                assert!(a==b||(a-b).abs()<2e-5,"gamma {temperature}, soft {tilted}: {a} versus {b}");
            };
            compare(host(base.clone()),host(base_dense.clone()));
            let (relative,dense_relative,dense_law)=if tilted {
                let at=int((0..2).flat_map(|slot|addresses.map(|a|slot*4+a)).collect(),[18],&device);
                let u=canonical.clone().reshape([8]).select(0,at).reshape([1,2,3,3]);
                let denominator=(temperature!=1.0).then_some(base_dense);
                let (expected,reference)=tilt_byte_law(dense,u,denominator,temperature);
                let partition=law.partition(canonical.clone(),alias.clone(),temperature);
                let relative=if temperature==1.0 {partition} else {partition-finite_shift(base)};
                law.tilt=Some(ByteTilt {canonical:canonical.clone(),alias,log_partition:relative.clone(),temperature});
                (relative,expected,reference)
            } else {(base,base_dense,dense)};
            compare(host(relative.clone()),host(dense_relative.clone()));
            let entries=[(0,0,PointerEndpoint {token:0,byte_offset:2}),(0,1,PointerEndpoint {token:0,byte_offset:1}),
                (0,1,PointerEndpoint {token:2,byte_offset:0})];
            let reference=dense_law.reshape([18]).select(0,int(vec![2,10,15],[3],&device));
            let selected=ByteLaw::Factored(law.clone()).gather(&entries);
            compare(selected.clone().inner().into_data().to_vec::<f32>().unwrap(),reference.clone().inner().into_data().to_vec::<f32>().unwrap());
            let gradients=(finite_shift(relative).sum()-finite_shift(dense_relative).sum()+selected.sum()-reference.sum()).backward();
            for value in [query,source,canonical].iter().filter_map(|input|input.grad(&gradients)) {
                assert!(host(value).iter().all(|x|x.abs()<4e-5),"gamma {temperature}, soft {tilted}");
            }
        }}}
    }

    #[test]
    fn wave5a_sparse_byte_adjoint_sums_repeated_token_entries_cpu() {
        let device=Device::cpu().autodiff();
        let query=crate::plan::float(vec![0.4,-0.5,0.6,0.1,0.9,-0.3],[1,2,3],&device).require_grad();
        let source=crate::plan::float(vec![0.7,-0.2,0.1,0.0,0.1,0.2],[1,2,3],&device).require_grad();
        let canonical=crate::plan::float(vec![0.2,-0.3,0.7,0.0,-0.4,0.6,0.3,0.0],[1,2,4],&device).require_grad();
        let log_partition=crate::plan::float(vec![0.1,-0.4,0.3,0.2],[1,2,2],&device).require_grad();
        let law=FactoredByteLaw {query:query.clone(),source:source.clone(),outside:boolean(vec![false;6],[1,2,3],&device),
            tilt:Some(ByteTilt {canonical:canonical.clone(),alias:int(vec![0,1,2,1,2,0],[1,2,3],&device),
                log_partition:log_partition.clone(),temperature:0.1})};
        let entries=[(0,0,PointerEndpoint {token:0,byte_offset:2}),(0,0,PointerEndpoint {token:0,byte_offset:1}),
            (0,0,PointerEndpoint {token:0,byte_offset:2}),(0,1,PointerEndpoint {token:1,byte_offset:0})];
        let incoming=crate::plan::float(vec![0.4,0.8,-1.3,-0.2],[4],&device);
        let value=ByteLaw::Factored(law.clone()).gather(&entries);
        let expected=(value*incoming.clone()).sum().backward();
        let actual=law.adjoint(&entries,incoming);
        let compare=|value:Tensor<3>,original:Tensor<3>| {
            let a=value.inner().into_data().to_vec::<f32>().unwrap();
            let b=original.grad(&expected).unwrap().into_data().to_vec::<f32>().unwrap();
            for (a,b) in a.into_iter().zip(b) {assert!((a-b).abs()<4e-6,"{a} versus {b}");}
        };
        compare(actual.query,query);compare(actual.source,source);
        compare(actual.canonical.unwrap(),canonical);compare(actual.log_partition.unwrap(),log_partition);
    }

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
    pub fn states(&self) -> usize { self.transition.dims()[1] }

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
        self.call_with_gates(encoder, heads, temperature, projected, gates)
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
        let values = encoder.values.clone().cast(burn::tensor::DType::F32).reshape([rows * physical_width, hidden])
            .select(0, source_indices).reshape([documents, layout.width, hidden])
            .mask_fill(source_padding.clone(), 0.0);
        let mixed=self.mixed;
        let relation_table = dre_core::project(&self.relation_projection,relations.clone().cast(burn::tensor::DType::F32),mixed).unsqueeze_dim::<3>(0)
            .expand([documents, relation_classes, self.states()]);
        // Local positions restart at each packed document. NONE has no source position.
        let positions = crate::plan::float((0..layout.width - 1)
            .flat_map(|token| crate::pointer::position_features(token, hidden))
            .chain(std::iter::repeat_n(0.0, hidden)).collect(),
            [1, layout.width, hidden], &values.device()).expand([documents, layout.width, hidden])
            .mask_fill(source_padding.clone(), 0.0);
        let positioned = burn::tensor::activation::gelu(
            dre_core::project(&self.endpoint_position_hidden,Tensor::cat(vec![values.clone(),positions],2),mixed),
        );
        std::array::from_fn(|field| if field == RELATION { relation_table.clone() } else {
            (dre_core::project(&self.endpoint_projection[field-1],values.clone(),mixed)
                + dre_core::project(&self.endpoint_position_out[field-1],positioned.clone(),mixed))
                .mask_fill(source_padding.clone(), f32::NEG_INFINITY)
        })
    }

    pub(crate) fn call_with_source(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32,
        projected: Option<&ProjectedChainSource>) -> ChainCall {
        self.call_with_gates(encoder, heads, temperature, projected,
            heads.transition_log_gates.clone().unsqueeze_dim::<5>(2))
    }

    fn call_with_gates(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32,
        projected: Option<&ProjectedChainSource>, gates: Tensor<5>) -> ChainCall {
        assert!(temperature > 0.0 && temperature.is_finite());
        let device = heads.relation_log_potential.device();
        let [rows, queries, relations] = heads.relation_log_potential.dims();
        let [_, physical_width, _] = encoder.values.dims();
        let (states, groups) = (self.states(), self.gate_groups);
        let width = states / groups;
        let documents = chain_documents(encoder);
        let endpoint_layout = call_endpoint_layout(encoder, &documents);
        let positions = endpoint_layout.width;
        let role_weights = self.transition.val().detach();
        let log_transition = role_weights.clone().narrow(0,0,1).reshape([states,states]);
        let role_log_transitions = Some(role_weights);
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
            let source=Tensor::zeros([count,positions,byte_classes],&device);
            let outside=Tensor::<3,Bool>::zeros([count,positions,byte_classes],&device).bool_not();
            let laws=std::array::from_fn(|_| FactoredByteLaw {query:Tensor::zeros([count,0,byte_classes],&device),
                source:source.clone(),outside:outside.clone(),tilt:None});
            return ChainCall {documents,counts,potentials,tables,
                gates:Tensor::zeros([count,0,edges,groups,groups],&device),initial_gates:Tensor::zeros([count,states],&device),
                virtual_evidence:None,log_initial:self.initial.val().detach(),log_transition,role_log_transitions,
                groups,no_relation:heads.no_relation,rows,queries,temperature,byte_sums:None,
                #[cfg(test)] byte_log_probabilities:std::array::from_fn(|_|Tensor::zeros([0,0,0,0],&device)),
                query_source:Some(QuerySource {source:source.inner(),outside:outside.inner(),tokens:encoder.token_offsets.clone(),laws:Some(laws)}),
                endpoint_layout:Some(endpoint_layout),endpoint_order};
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
        let source = heads.byte_conditionals.source.clone().cast(burn::tensor::DType::F32).reshape([rows * physical_width, byte_classes])
            .select(0, source_indices.clone()).reshape([count, positions, byte_classes]);
        let mut outside = encoder.byte_outside.clone().reshape([rows * physical_width, byte_classes])
            .select(0, source_indices.clone()).reshape([count, positions, byte_classes])
            .bool_or(source_padding.clone().expand([count, positions, byte_classes]));
        if live_documents.is_some() {
            let empty = boolean(counts.iter().map(|&slots| slots == 0).collect(), [count, 1, 1], &device);
            outside = outside.bool_or(empty.expand([count, positions, byte_classes]));
        }
        let laws = std::array::from_fn(|field| FactoredByteLaw {
            query:gather3(heads.byte_conditionals.queries.clone().slice([field..field+1])
                .cast(burn::tensor::DType::F32).reshape([rows,queries,byte_classes]),0.0),
            source:source.clone(),outside:outside.clone(),tilt:None,
        });
        let byte_sums=(temperature!=1.0).then(|| {
            let query=Tensor::cat(laws.iter().map(|law|law.query.clone()).collect(),1);
            let packed=laws[0].with_query(query).tempered_sum(temperature);
            std::array::from_fn(|field|packed.clone().narrow(1,field*slots,slots))
        });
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
            rows, queries, temperature, byte_sums,
            #[cfg(test)] byte_log_probabilities:std::array::from_fn(|_|Tensor::zeros([0,0,0,0],&device)),
            query_source:Some(QuerySource {source:source.inner(), outside:outside.inner(),tokens:encoder.token_offsets.clone(),laws:Some(laws)}),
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
    pub byte_law:Option<ByteLaw>,
    pub byte_sum:Option<Tensor<3>>,
    pub byte_temperature:f32,
}

impl FieldBank {
    pub(crate) fn document(&self, document: usize) -> Self {
        let lane = |value: &Tensor<3>| value.clone().narrow(0, document, 1);
        Self {
            empty: self.empty,
            potential: lane(&self.potential),
            soft: self.soft.as_ref().map(lane),
            table: if self.table.dims()[0] == 1 { self.table.clone() } else { lane(&self.table) },
            normaliser: lane(&self.normaliser),
            empty_normaliser: self.empty_normaliser.as_ref().map(lane),
            byte_law: self.byte_law.as_ref().map(|law| law.document(document)),
            byte_sum: self.byte_sum.as_ref().map(lane),
            byte_temperature: self.byte_temperature,
        }
    }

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

    pub(crate) fn byte_law(&self, endpoint:usize)->ByteLaw {
        if let Some(laws)=self.query_source.as_ref().and_then(|source|source.laws.as_ref()) {
            return ByteLaw::Factored(laws[endpoint].clone());
        }
        #[cfg(test)]
        return ByteLaw::Dense(self.byte_log_probabilities[endpoint].clone());
        #[cfg(not(test))]
        panic!("a production circuit has a factored byte law");
    }

    pub(crate) fn byte_dims(&self,endpoint:usize)->[usize;4] { self.byte_law(endpoint).dims() }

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
        if !condition.iter().flat_map(|doc|&doc.fields).any(|fields|
            fields[1..].iter().any(|field| matches!(field,FieldEvidence::Hidden))) {
            return result;
        }
        let Some(virtuals)=result.virtual_evidence.as_mut() else{return result;};
        if matches!(virtuals.byte_factors, Some(ByteFactors::Applied)) {return result;}
        let Some(factors)=virtuals.byte_factors.take() else{return result;};
        virtuals.byte_factors=Some(ByteFactors::Applied);
        let [_,_,tokens,bytes]=self.byte_dims(0);
        let device=self.gates.device();
        if let ByteFactors::Canonical(factors)=&factors
            && let Some(laws)=result.query_source.as_mut().and_then(|source|source.laws.as_mut()) {
            let classes=factors.canonical[0].dims()[2];
            let mut addresses=vec![classes as i32;documents*tokens*bytes];
            for (document, aliases) in factors.aliases.iter().enumerate() {
                for alias in aliases.iter() {
                    let token=alias.token.unwrap_or(tokens-1);
                    addresses[(document*tokens+token)*bytes+alias.byte]=alias.boundary as i32;
                }
            }
            let alias=int(addresses,[documents,tokens,bytes],&device);
            let fixed: [Tensor<3,Bool>;4]=std::array::from_fn(|f| self.field_masks(condition,f+1).0);
            let canonical: [Tensor<3>;4]=std::array::from_fn(|f| {
                let canonical=factors.canonical[f].clone().mask_fill(fixed[f].clone().expand([documents,slots,classes]),0.0);
                Tensor::cat(vec![canonical,Tensor::zeros([documents,slots,1],&device)],2)
            });
            let query=Tensor::cat(laws.iter().map(|law|law.query.clone()).collect(),1);
            let partitions=laws[0].with_query(query).partition(Tensor::cat(canonical.to_vec(),1),alias.clone(),self.temperature);
            for (f,(law,canonical)) in laws.iter_mut().zip(canonical).enumerate() {
                let partition=partitions.clone().narrow(1,f*slots,slots);
                let token=match &self.byte_sums {
                    Some(base)=>partition-finite_shift(base[f].clone()),
                    None=>partition,
                }.mask_fill(fixed[f].clone().expand([documents,slots,tokens]),0.0);
                virtuals.values[f+1]=virtuals.values[f+1].clone()+token.clone();
                law.tilt=Some(ByteTilt {canonical,alias:alias.clone(),log_partition:token,temperature:self.temperature});
            }
            return result;
        }
        #[cfg(not(test))]
        unreachable!("production byte factors use a factored byte law");
        #[cfg(test)]
        {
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
            let log=self.byte_law(f).dense();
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
                    let u = factors[f].clone().mask_fill(fixed.clone().reshape([documents, slots, 1, 1])
                        .expand([documents, slots, tokens, bytes]), 0.0);
                    let (token, law) = tilt_byte_law(log, u, base.cloned(), self.temperature);
                    (token.mask_fill(fixed.reshape([documents, slots, 1]).expand([documents, slots, tokens]), 0.0), law)
                }
            };
            virtuals.values[f+1]=virtuals.values[f+1].clone()+token;
            result.byte_log_probabilities[f]=law;
        }
        if let Some(source)=result.query_source.as_mut() {source.laws=None;}
        result
        }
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
        Intrinsic::new(self.log_initial.clone())
    }

    pub(crate) fn transfer(&self, _intrinsic: &Intrinsic) -> Transfer {
        match &self.role_log_transitions {
            Some(weights) => Transfer::new_typed(weights.clone(), self.groups),
            None => Transfer::new(self.log_transition.clone(), self.groups),
        }
    }

    pub(crate) fn endpoint_coordinates(&self, document: usize) -> Vec<(PointerEndpoint, usize)> {
        if let Some(order) = &self.endpoint_order {
            return order.coordinates(document);
        }
        // Tensor-only fixtures use disjoint byte ranges for their token classes.
        let [_, _, tokens, bytes] = self.byte_dims(0);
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
            potential, soft, table,byte_law:(field!=RELATION).then(||self.byte_law(field-1)),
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
        self.inputs_with(evidence, condition, &self.banks(condition), None, #[cfg(test)] None)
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
            slot_counts:self.counts.clone(),padded:self.padded(),programs:Vec::new(),boundary:None}
    }

    /// `inputs` from this call's `banks` under `condition`. A field can reuse its leaf and
    /// event total from inputs with the same evidence, condition and bank for that field.
    pub(crate) fn inputs_with(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence],
        banks: &[FieldBank; CHAIN_FIELDS], reuse: Option<[Option<&ChainInputs>; CHAIN_FIELDS]>,
        #[cfg(test)] weighted: Option<&crate::chain_partial::WeightedBranches>) -> ChainInputs {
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
        let leaves = std::array::from_fn(|field| match reuse.and_then(|fields| fields[field]) {
            Some(base) => {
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
        let programs = crate::chain_partial::slot_programs(self, evidence, banks, &leaves, #[cfg(test)] weighted);
        let empty = self.empty_leaves(evidence, condition, banks);
        ChainInputs { leaves, event_totals, empty, gates:self.gates.clone(), initial_gates:self.initial_gates.clone(),
            slot_counts:self.counts.clone(), padded, programs, boundary:None }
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
            #[cfg(test)] byte_log_probabilities:self.byte_log_probabilities.each_ref().map(plain),
            query_source:self.query_source.as_ref().map(|source| QuerySource {
                laws:source.laws.as_ref().map(|laws|laws.each_ref().map(|law|
                    law.select(plain,plain,|value|value.clone().inner(),|value|value.clone().inner()))),
                ..source.clone()
            }),
            endpoint_layout:self.endpoint_layout.clone(),
            endpoint_order:self.endpoint_order.clone(),
        }
    }

    /// Evaluate held fields on independent one-slot rows from the listed documents.
    pub(crate) fn picked_slots_across(&self, rows: &[(usize, usize)], held: &HeldRows, field: usize) -> Self {
        let lists = rows.iter().map(|(document, slot)| (*document, std::slice::from_ref(slot))).collect::<Vec<_>>();
        self.picked_slot_lists(&lists, Some((held, field)))
    }

    /// Take each listed slot set as its own chain row. Source and table rows
    /// follow the document each set came from. A single shared table stays shared.
    pub(crate) fn picked_slot_lists(&self, lists: &[(usize, &[usize])], held: Option<(&HeldRows, usize)>) -> Self {
        let device = self.gates.device();
        let (_, slots, _) = self.dims();
        let rows = lists.len();
        let width = lists.iter().map(|(_, slots)| slots.len()).max().unwrap_or(0);
        let source_documents = lists.iter().map(|&(document, _)| document).collect::<Vec<_>>();
        let single_document = source_documents.first().copied()
            .filter(|&first| source_documents.iter().all(|&document| document == first));
        let documents_at = int(source_documents.iter().map(|&document| document as i32).collect(), [rows], &device);
        let flat_slots = lists.iter().flat_map(|&(document, list)| {
            (0..width).map(move |slot| (document, list[slot.min(list.len() - 1)]))
        }).collect::<Vec<_>>();
        let flat = int(flat_slots.iter().map(|&(document, slot)| (document * slots + slot) as i32).collect(),
            [rows * width], &device);
        let pick3 = |tensor: &Tensor<3>| {
            let [documents, slots, values] = tensor.dims();
            tensor.clone().reshape([documents * slots, values]).select(0, flat.clone()).reshape([rows, width, values])
        };
        let pick4 = |tensor: &Tensor<4>| {
            let [documents, slots, a, b] = tensor.dims();
            tensor.clone().reshape([documents * slots, a, b]).select(0, flat.clone()).reshape([rows, width, a, b])
        };
        let gates = {
            let [documents, slots, edges, groups, _] = self.gates.dims();
            self.gates.clone().reshape([documents * slots, edges, groups, groups])
                .select(0, flat.clone()).reshape([rows, width, edges, groups, groups])
        };
        let replacement = held.map(|(saved, field)| {
            let physical_owners = int(flat_slots.iter().map(|&(document, slot)| {
                let owner = &self.documents[document];
                (owner.row * self.queries + owner.slots[slot]) as i32
            }).collect(), [rows * width], &device);
            let selected = |values: &Tensor<3>| {
                let [batch, slots, classes] = values.dims();
                values.clone().inner().reshape([batch * slots, classes])
                    .select(0, physical_owners.clone()).reshape([rows, width, classes])
            };
            let temperature = f64::from(self.temperature);
            if field == RELATION {
                return (field, selected(&saved.relation) / temperature, None, None);
            }

            let endpoint = field - 1;
            let compact_indices = self.endpoint_layout.as_ref().filter(|layout| !layout.shares_physical_axis()).map(|layout| {
                let mut by_document = vec![None; self.documents.len()];
                let owners = if single_document.is_some() { single_document.as_slice() } else { &source_documents };
                let (mut tokens, mut padding) = (Vec::new(), Vec::new());
                for &document in owners {
                    let (indices, invalid) = by_document[document].get_or_insert_with(|| {
                        let mut indices = vec![(layout.physical - 1) as i32; layout.width];
                        let mut invalid = vec![true; layout.width];
                        for token in 0..layout.physical {
                            if let Some(point) = layout.point(document, PointerEndpoint { token, byte_offset: 0 }) {
                                indices[point.token] = token as i32;
                                invalid[point.token] = false;
                            }
                        }
                        (indices, invalid)
                    });
                    tokens.extend_from_slice(indices);
                    padding.extend_from_slice(invalid);
                }
                let index_rows = if single_document.is_some() { 1 } else { rows };
                let shape = [index_rows, 1, layout.width];
                (int(tokens, shape, &device), boolean(padding, shape, &device))
            });
            let compact = |values: Tensor<3>, fill: f32| {
                let Some((tokens, padding)) = &compact_indices else { return values; };
                let shape = [rows, width, tokens.dims()[2]];
                values.gather(2, tokens.clone().expand(shape)).mask_fill(padding.clone().expand(shape), fill)
            };
            let sum = self.byte_sums.as_ref().map(|_| compact(
                selected(&saved.byte_sums.as_ref().expect("tempered held law requires byte sums")[endpoint]), 0.0));
            let mut potential = compact(selected(&saved.endpoints[endpoint]), f32::NEG_INFINITY) / temperature;
            if let Some(sum) = &sum { potential = potential + sum.clone(); }
            let query = self.query_source.as_ref().and_then(|source| source.laws.as_ref())
                .map(|_| selected(&saved.byte_queries[endpoint]));
            if query.is_none() {
                assert_eq!(self.byte_dims(endpoint)[3], 1, "held byte queries need source metadata");
            }
            (field, potential, sum, query)
        });

        fn pick_source<K: burn::tensor::kind::Basic>(tensor: &Tensor<3, K>, single_document: Option<usize>,
            documents_at: &Tensor<1, Int>, rows: usize) -> Tensor<3, K> {
            if let Some(document) = single_document {
                let [_, tokens, bytes] = tensor.dims();
                tensor.clone().narrow(0, document, 1).expand([rows, tokens, bytes])
            } else {
                tensor.clone().select(0, documents_at.clone())
            }
        }
        let query_source = self.query_source.as_ref().map(|source| {
            let values = |tensor: &Tensor<3>| pick_source(tensor, single_document, &documents_at, rows);
            let masks = |tensor: &Tensor<3, Bool>| pick_source(tensor, single_document, &documents_at, rows);
            let aliases = |tensor: &Tensor<3, Int>| pick_source(tensor, single_document, &documents_at, rows);
            let laws = source.laws.as_ref().map(|laws| std::array::from_fn(|endpoint| {
                let law = &laws[endpoint];
                if let Some((field, _, _, Some(query))) = &replacement && *field == endpoint + 1 {
                    return FactoredByteLaw {
                        query: query.clone(), source: values(&law.source), outside: masks(&law.outside), tilt: None,
                    };
                }
                law.select(pick3, values, masks, aliases)
            }));
            QuerySource { source: values(&source.source), outside: masks(&source.outside), tokens: source.tokens.clone(), laws }
        });
        Self {
            documents: lists.iter().enumerate().map(|(row, &(document, list))| ChainDocument {
                row, source_document: self.documents[document].source_document, slots: (0..list.len()).collect(),
            }).collect(),
            counts: lists.iter().map(|(_, list)| list.len()).collect(),
            potentials: std::array::from_fn(|field| match &replacement {
                Some((selected, potential, ..)) if *selected == field => potential.clone(),
                _ => pick3(&self.potentials[field]),
            }),
            tables: self.tables.each_ref().map(|table| {
                if table.dims()[0] == 1 { table.clone() }
                else if let Some(document) = single_document { table.clone().narrow(0, document, 1) }
                else { table.clone().select(0, documents_at.clone()) }
            }),
            gates,
            initial_gates: if let Some(document) = single_document {
                self.initial_gates.clone().narrow(0, document, 1).expand([rows, self.initial_gates.dims()[1]])
            } else {
                self.initial_gates.clone().select(0, documents_at)
            },
            virtual_evidence: self.virtual_evidence.as_ref().map(|virtuals| VirtualEvidence {
                values: virtuals.values.each_ref().map(pick3),
                byte_factors: virtuals.byte_factors.as_ref().map(|factors|
                    factors.select(source_documents.iter().copied(), pick3, pick4)),
            }),
            log_initial: self.log_initial.clone(),
            log_transition: self.log_transition.clone(),
            role_log_transitions: self.role_log_transitions.clone(),
            groups: self.groups,
            no_relation: self.no_relation,
            rows,
            queries: width,
            temperature: self.temperature,
            byte_sums: self.byte_sums.as_ref().map(|sums| std::array::from_fn(|endpoint| match &replacement {
                Some((field, _, Some(sum), _)) if *field == endpoint + 1 => sum.clone(),
                _ => pick3(&sums[endpoint]),
            })),
            #[cfg(test)]
            byte_log_probabilities: self.byte_log_probabilities.each_ref().map(|law|
                if law.dims()[0] == 0 { law.clone() } else { pick4(law) }),
            query_source,
            endpoint_layout: None,
            endpoint_order: self.endpoint_order.as_ref().map(|order| order.subset(&source_documents)),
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
        if width == slots && listed.iter().copied().eq(0..self.documents.len()) {
            return self.clone();
        }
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
            #[cfg(test)] byte_log_probabilities: self.byte_log_probabilities.each_ref().map(|value|
                if value.dims()[0]==0 {value.clone()} else {endpoint4(value)}),
            query_source: self.query_source.as_ref().map(|source| {
                let device=source.source.device();
                let index = int(listed.iter().map(|&d| d as i32).collect(), [listed.len()], &device);
                let (mut value,mut outside)=(source.source.clone().select(0,index.clone()),source.outside.clone().select(0,index.clone()));
                if let Some(tokens)=take_tokens(&device) {value=value.select(1,tokens.clone());outside=outside.select(1,tokens);}
                let laws=source.laws.as_ref().map(|laws|laws.each_ref().map(|law| {
                    let mut law=law.select(pick3,|value|{
                        let value=value.clone().select(0,index.clone());
                        if let Some(tokens)=&tokens {value.select(1,tokens.clone())} else {value}
                    },|value| {
                        let value=value.clone().select(0,index.clone());
                        if let Some(tokens)=&tokens {value.select(1,tokens.clone())} else {value}
                    },|value| {
                        let value=value.clone().select(0,index.clone());
                        if let Some(tokens)=&tokens {value.select(1,tokens.clone())} else {value}
                    });
                    if let (Some(tilt),Some(tokens))=(&mut law.tilt,&tokens) {
                        tilt.log_partition=tilt.log_partition.clone().select(2,tokens.clone());
                    }
                    law
                }));
                QuerySource {source:value,outside,tokens:source.tokens.clone(),laws}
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

