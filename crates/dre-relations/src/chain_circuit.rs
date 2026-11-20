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
/// token coordinates; the byte factor is folded into ψ by the head before the call.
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
/// coordinates; slots from `count` on are EMPTY.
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
    /// `[D,Q+1]` P(count = c); entries past a document's slot count are zero.
    pub stop: Tensor<2>,
    /// `[D]` log Z of the condition.
    pub log_evidence: Tensor<1>,
}

/// Held log ψ rows of revealed predicted fields (plan §A4.5), same shapes as the
/// head's potentials, with per-document flags of the fields that have one.
#[derive(Debug, Clone)]
pub struct HeldRows {
    pub relation: Tensor<3>,
    pub endpoints: [Tensor<3>; 4],
    pub held: Vec<Vec<[bool; CHAIN_FIELDS]>>,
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

/// One circuit call: the leaf tables and gates of this network pass at temperature γ.
#[derive(Debug, Clone)]
pub struct ChainCall {
    pub(crate) documents: Vec<ChainDocument>,
}

impl ChainCircuit {
    pub fn states(&self) -> usize { self.transition.dims()[0] }

    pub fn call(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32) -> ChainCall {
        let _ = (encoder, heads, temperature);
        todo!("chain call")
    }
}

impl ChainCall {
    pub fn documents(&self) -> &[ChainDocument] { &self.documents }

    /// ℓ(e) = log P(e) per document, attached to ψ, π projections, gates and soft evidence.
    pub fn log_evidence(&self, evidence: &[ChainEvidence]) -> Tensor<1> {
        let _ = evidence;
        todo!("log evidence")
    }

    /// −log P(target | condition) = ℓ(condition) − ℓ(target ∧ condition) per document;
    /// ψ of fields revealed in the condition carry no gradient.
    pub fn event_nll(&self, target: &[ChainEvidence], condition: &[ChainEvidence]) -> Tensor<1> {
        let _ = (target, condition);
        todo!("event nll")
    }

    pub fn flows(&self, target: &[ChainEvidence], condition: &[ChainEvidence], weights: &[f64]) -> ChainFlows {
        let _ = (target, condition, weights);
        todo!("flows")
    }

    pub fn marginals(&self, condition: &[ChainEvidence]) -> FieldMarginals {
        let _ = condition;
        todo!("marginals")
    }

    pub fn sample(&self, condition: &[ChainEvidence], uniforms: &ChainUniforms) -> ChainSample {
        let _ = (condition, uniforms);
        todo!("sample")
    }

    pub fn scores(&self, condition: &[ChainEvidence], proposal: &ChainSample, held: &HeldRows) -> CallScores {
        let _ = (condition, proposal, held);
        todo!("scores")
    }

    /// δ_i of Eq. (12) for every candidate field of each document, with the
    /// candidates set to the proposal's values; two forward–backward passes.
    pub fn dependence(&self, condition: &[ChainEvidence], proposal: &ChainSample, candidates: &[Vec<FieldRef>]) -> Vec<Vec<f64>> {
        let _ = (condition, proposal, candidates);
        todo!("dependence")
    }

    pub fn labelled_subsequence(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], uniforms: &ChainUniforms)
        -> SubsequenceDraw {
        let _ = (facts, absent, uniforms);
        todo!("labelled subsequence")
    }
}
