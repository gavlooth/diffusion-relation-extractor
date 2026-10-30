//! Source-anchored annotation denoiser in provided-entity mode (spec §6.3–§6.5, §9).
//!
//! One refinement step for the slots of a batch:
//!
//! ```text
//! u_f  = (1 − rho_f) E_MASK,f + rho_f Σ_v Z_f,v E_f,v           masked fields (relation, evidence start/end)
//! u_f  = E_f,observed                                            observed subject / object (the entity vector)
//! q    = RMSNorm(p + Σ_f W_f u_f + E_step(s))
//! a    = S1(q; K_early, V_early)                                 SparseGlobalAttention1, per slot chunk
//! â    = GraphMixer(a; entity-sharing neighbor lists)            all slots at once
//! b    = S2(â; K_final, V_final)                                 SparseGlobalAttention2, per slot chunk
//! ℓ_rel   = W_rel RMSNorm(b) + c                                 [B, M, R]
//! ℓ_start = (W_s RMSNorm(b)) · (U_s H_final)ᵀ / √h              [B, M, T], masked to the slot's document
//! ℓ_end   = (W_e RMSNorm(b)) · (U_e H_final)ᵀ / √h
//! ```
//!
//! `S1` and `S2` ([`crate::sparse_global_attention`], spec §4.1) run at every refinement step, each with its own
//! `W_Q, W_K, W_V, W_O`; there is no SwiGLU after either. A batch with no candidate slot (`M = 0`) runs neither
//! layer and gets empty outputs.
//!
//! Evidence values are source positions, so their field embedding `E_evidence,t = U_v H_final[t]` is a projection
//! of the token's own feature, never a vocabulary entry. No output has a vocabulary axis.
//! The two banks and the three token projections are computed once per batch in [`DocumentCache`].

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use dre_core::{BatchLayout, Precision, project};

use crate::entities::PairFeatures;
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::plan::{SlotPlan, SlotTensors};
use crate::sparse_global_attention::{
    SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig, SparseGlobalAttentionInfo,
};
use crate::state::{DenoiseSchedule, EVIDENCE, RELATION, SoftState, StepOutput};
use crate::read::mixed_matmul;
use crate::pointer::{SourcePointerContext, PointerFeatures, PointerHead, PointerLogits, PointerState, PointerStepOutput, position_features};
use crate::commitment::CommitState;
use crate::joint_circuit::{JointCircuit, JointCircuitConfig};
use crate::state_circuit::{StateCircuit, StateCircuitConfig, StateReadout};

/// Query density is recorded in each checkpoint. Production fills its ratio from training-only counts.
#[derive(Config, Debug)]
pub struct SourceQueryConfig {
    #[config(default = 64)]
    pub minimum: usize,
    #[config(default = 10)]
    pub density_numerator: usize,
    #[config(default = 29)]
    pub density_denominator: usize,
}
impl SourceQueryConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.minimum == 0 || self.density_numerator == 0 || self.density_denominator == 0 {
            return Err("source query minimum and density ratio must be positive".into());
        }
        Ok(())
    }
    pub fn count(&self, tokens: usize) -> usize {
        assert!(self.minimum > 0 && self.density_numerator > 0 && self.density_denominator > 0);
        let numerator = tokens as u128 * self.density_numerator as u128;
        let denominator = self.density_denominator as u128;
        usize::try_from(numerator.div_ceil(denominator)).expect("source query count fits usize").max(self.minimum)
    }
}

#[derive(Config, Debug)]
pub struct AnnotationDenoiserConfig {
    #[config(default = 512)]
    pub hidden: usize,
    /// `h_global`: heads of `S1`, `S2` and the graph mixer.
    #[config(default = 8)]
    pub heads: usize,
    /// `d_global_head`: head width of `S1`, `S2` and the graph mixer.
    #[config(default = 64)]
    pub head_dim: usize,
    /// `d_graph`.
    #[config(default = 512)]
    pub graph_hidden: usize,
    /// `R`, including `NO_RELATION`.
    #[config(default = 64)]
    pub labels: usize,
    /// `K_diff`.
    #[config(default = 8)]
    pub refinement_steps: usize,
    /// Size of the step embedding table; no episode may run more steps.
    #[config(default = 8)]
    pub max_refinement_steps: usize,
    /// `η`.
    #[config(default = 0.5)]
    pub eta: f64,
    /// `τ`.
    #[config(default = 1.0)]
    pub temperature: f64,
    /// Slots per chunk for the reads and heads.
    #[config(default = 64)]
    pub slot_chunk: usize,
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
    #[config(default = "SourceQueryConfig::new()")]
    pub source_queries: SourceQueryConfig,
    #[config(default = 64)]
    pub circuit_states: usize,
    /// States of the optional encoder-only state circuit (PLAN §0.7); `None` keeps hard MASK inputs.
    #[config(default = "None")]
    pub state_circuit_states: Option<usize>,
    /// Joint tuples the state circuit samples per call for the denoiser to attend to;
    /// `None` uses the state circuit's default (3).
    #[config(default = "None")]
    pub state_circuit_tuples: Option<usize>,
    /// Soft-masking feedback (Hersche et al., ICLR 2026) without a state circuit: each
    /// unresolved field reads MASK plus the gated expected embedding of the previous call's
    /// top-k Codpula marginal values; `None` is off.
    #[config(default = "None")]
    pub soft_top_k_feedback: Option<usize>,
    /// Hidden width of the MLP that sets learned soft evidence from Codpula's own previous
    /// draw (`codpula_self_evidence.rs`); `None` is off.
    #[config(default = "None")]
    pub codpula_self_evidence_width: Option<usize>,
}

impl AnnotationDenoiserConfig {
    /// Widths of the two sparse global-attention layers. Their BF16 query-weight gradient failed the f64 gate,
    /// so production source reads retain FP32 projections even when other denoiser projections are mixed.
    pub fn sparse_global_attention(&self) -> SparseGlobalAttentionConfig {
        SparseGlobalAttentionConfig::new()
            .with_hidden(self.hidden).with_heads(self.heads).with_head_dim(self.head_dim).with_precision(Precision::Fp32)
    }

    pub fn schedule(&self) -> DenoiseSchedule {
        DenoiseSchedule {
            steps: self.refinement_steps,
            eta: self.eta,
            temperature: self.temperature,
            slot_chunk: self.slot_chunk,
        }
    }

    pub fn init(&self, device: &Device) -> AnnotationDenoiser {
        assert!(
            (1..=self.max_refinement_steps).contains(&self.refinement_steps),
            "refinement_steps must be in 1..={}",
            self.max_refinement_steps
        );
        let h = self.hidden;
        let square = || LinearConfig::new(h, h).init(device);
        let field = || LinearConfig::new(h, h).with_bias(false).init(device);
        let embedding = Initializer::Normal { mean: 0.0, std: 0.02 };
        let sparse = self.sparse_global_attention();
        AnnotationDenoiser {
            evidence_source: square(),
            evidence_start_key: square(),
            evidence_end_key: square(),
            relation_labels: embedding.init([self.labels, h], device),
            relation_mask: embedding.init([h], device),
            evidence_start_mask: embedding.init([h], device),
            evidence_end_mask: embedding.init([h], device),
            relation_field: field(),
            subject_field: field(),
            object_field: field(),
            evidence_start_field: field(),
            evidence_end_field: field(),
            step_embedding: EmbeddingConfig::new(self.max_refinement_steps, h).init(device),
            query_norm: RmsNormConfig::new(h).init(device),
            sparse_global_attention_1: SparseGlobalAttention1::new(&sparse, device),
            graph: GraphMixerConfig::new()
                .with_hidden(h)
                .with_heads(self.heads)
                .with_head_dim(self.head_dim)
                .with_graph_hidden(self.graph_hidden)
                .with_precision(self.precision)
                .init(device),
            sparse_global_attention_2: SparseGlobalAttention2::new(&sparse, device),
            head_norm: RmsNormConfig::new(h).init(device),
            relation_head: LinearConfig::new(h, self.labels).init(device),
            evidence_start_query: square(),
            evidence_end_query: square(),
            pointer_head: PointerHead::new(h, device),
            joint_circuit: JointCircuitConfig::new(h, self.labels)
                .with_states(self.circuit_states).init(device),
            refinement_actions: crate::refinement_action::RefinementActions::new(h,device),
            state_circuit: self.state_circuit_states.map(|states| {
                let config = StateCircuitConfig::new(h, self.labels).with_states(states);
                let tuples = self.state_circuit_tuples.unwrap_or(config.tuples);
                config.with_tuples(tuples).init(device)
            }),
            soft_top_k_gate: self.soft_top_k_feedback.map(|top_k| {
                assert!(top_k > 0 && self.state_circuit_states.is_none(), "soft top-k feedback replaces the state circuit");
                Param::from_tensor(Tensor::zeros([crate::joint_circuit::CIRCUIT_FIELDS], device))
            }),
            soft_top_k: self.soft_top_k_feedback.unwrap_or(0),
            codpula_self_evidence: self.codpula_self_evidence_width
                .map(|width| crate::codpula_self_evidence::CodpulaSelfEvidence::new(width, device)),
            source_query: embedding.init([h], device),
            source_query_position: LinearConfig::new(h, h).with_bias(false).init(device),
            hidden: h,
            labels: self.labels,
            max_refinement_steps: self.max_refinement_steps,
            mixed: self.precision == Precision::Bf16Mixed,
        }
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    #[test]
    fn mixed_denoiser_keeps_sparse_global_attention_fp32() {
        let config = AnnotationDenoiserConfig::new().with_precision(Precision::Bf16Mixed);
        assert_eq!(config.sparse_global_attention().precision, Precision::Fp32);
    }
}

#[derive(Module, Debug)]
pub struct AnnotationDenoiser {
    /// `U_v`: evidence field embedding of a source position.
    pub evidence_source: Linear,
    /// `U_s`, `U_e`: token keys of the evidence boundary heads.
    pub evidence_start_key: Linear,
    pub evidence_end_key: Linear,
    /// `E_rel: [R, h]`.
    pub relation_labels: Param<Tensor<2>>,
    /// `E_MASK,f` of the masked fields.
    pub relation_mask: Param<Tensor<1>>,
    pub evidence_start_mask: Param<Tensor<1>>,
    pub evidence_end_mask: Param<Tensor<1>>,
    /// `W_f` per field.
    pub relation_field: Linear,
    pub subject_field: Linear,
    pub object_field: Linear,
    pub evidence_start_field: Linear,
    pub evidence_end_field: Linear,
    /// `E_step: [max_refinement_steps, h]`.
    pub step_embedding: Embedding,
    pub query_norm: RmsNorm,
    /// `S1`: reads the stage-5 bank after the query assembly.
    pub sparse_global_attention_1: SparseGlobalAttention1,
    pub graph: GraphMixer,
    /// `S2`: reads the stage-15 bank after the graph update.
    pub sparse_global_attention_2: SparseGlobalAttention2,
    pub head_norm: RmsNorm,
    pub relation_head: Linear,
    pub evidence_start_query: Linear,
    pub evidence_end_query: Linear,
    pub pointer_head: PointerHead,
    pub joint_circuit: JointCircuit,
    pub refinement_actions: crate::refinement_action::RefinementActions,
    pub state_circuit: Option<StateCircuit>,
    /// Per-field gate of soft top-k feedback, zero at initialization.
    pub soft_top_k_gate: Option<Param<Tensor<1>>>,
    pub(crate) soft_top_k: usize,
    pub codpula_self_evidence: Option<crate::codpula_self_evidence::CodpulaSelfEvidence>,
    pub source_query: Param<Tensor<1>>,
    pub source_query_position: Linear,
    hidden: usize,
    labels: usize,
    max_refinement_steps: usize,
    mixed: bool,
}

/// Everything derived from the document once per batch and reused at every refinement step.
#[derive(Debug, Clone)]
pub struct DocumentCache {
    /// `S1`'s projection of `H_early` and `S2`'s projection of `H_final`, `[B, heads, T, head_dim]` each.
    pub early_bank: SourceBank,
    pub final_bank: SourceBank,
    /// `U_v H_final`, `[B, T, h]`.
    pub evidence_values: Tensor<3>,
    /// `U_s H_final`, `U_e H_final`, `[B, T, h]`.
    pub evidence_start_keys: Tensor<3>,
    pub evidence_end_keys: Tensor<3>,
}

impl DocumentCache {
    /// Reuse attached source projections for one physical row without recomputing the encoder or banks.
    pub fn row_view(&self,row:usize)->Self {
        self.rows_view(&[row])
    }

    /// Select physical source rows once for a pair execution group, preserving attached projections.
    pub fn rows_view(&self,rows:&[usize])->Self {
        let batch=self.evidence_values.dims()[0];
        assert!(!rows.is_empty()&&rows.iter().all(|&row|row<batch));
        if rows.len()==batch&&rows.iter().copied().eq(0..batch) {return self.clone();}
        if rows.windows(2).all(|pair|pair[1]==pair[0]+1) {
            let range=rows[0]..rows[0]+rows.len();
            let bank=|source:&SourceBank|SourceBank {
                key:source.key.clone().slice([range.clone()]),value:source.value.clone().slice([range.clone()]),
            };
            return Self {early_bank:bank(&self.early_bank),final_bank:bank(&self.final_bank),
                evidence_values:self.evidence_values.clone().slice([range.clone()]),
                evidence_start_keys:self.evidence_start_keys.clone().slice([range.clone()]),
                evidence_end_keys:self.evidence_end_keys.clone().slice([range])};
        }
        let indices=Tensor::<1,Int>::from_data(TensorData::new(rows.iter().map(|&row|row as i32).collect::<Vec<_>>(),
            [rows.len()]),&self.evidence_values.device());
        let bank=|source:&SourceBank|SourceBank {
            key:source.key.clone().select(0,indices.clone()),value:source.value.clone().select(0,indices.clone()),
        };
        Self {early_bank:bank(&self.early_bank),final_bank:bank(&self.final_bank),
            evidence_values:self.evidence_values.clone().select(0,indices.clone()),
            evidence_start_keys:self.evidence_start_keys.clone().select(0,indices.clone()),
            evidence_end_keys:self.evidence_end_keys.clone().select(0,indices)}
    }

    pub fn without_autodiff(&self) -> Self {
        Self {
            early_bank: self.early_bank.without_autodiff(),
            final_bank: self.final_bank.without_autodiff(),
            evidence_values: self.evidence_values.clone().inner(),
            evidence_start_keys: self.evidence_start_keys.clone().inner(),
            evidence_end_keys: self.evidence_end_keys.clone().inner(),
        }
    }
}

/// Result of a full inference episode.
#[derive(Debug, Clone)]
pub struct DenoiseOutput {
    /// State after the last update; circuit fields have binary commitment visibility.
    pub state: SoftState,
    /// Logits of the last step.
    pub last: StepOutput,
    /// Number of refinement steps run (0 when the batch has no slot).
    pub steps: usize,
}

/// Attached per-layout transforms; discarded before any optimizer update.
pub(crate) struct RefinementCache {
    chunks:Vec<std::ops::Range<usize>>,
    outside:Vec<Tensor<3,Bool>>,
    invalid:Tensor<3,Bool>,
    chunk_invalid:Vec<Tensor<3,Bool>>,
    pair_fields:Option<std::sync::OnceLock<[Tensor<3>;2]>>,
}
pub(crate) struct PointerStepFeatures {
    pub annotations:StepOutput,
    pub pointers:PointerFeatures,
    pub hidden:Tensor<3>,
}

impl AnnotationDenoiser {
    /// Extend only the learned horizon, preserving the original embedding ID and rows.
    pub fn grow_a4_rounds(mut self)->Self {
        assert_eq!(self.max_refinement_steps,8,"round growth requires an A4 denoiser");
        let value=self.step_embedding.weight.val();
        let last=value.clone().slice([7..8]);
        self.step_embedding.weight=Param::initialized(self.step_embedding.weight.id,
            Tensor::cat(vec![value,last.clone(),last],0).detach()).set_require_grad(true);
        self.max_refinement_steps=10;
        self
    }

    pub fn labels(&self) -> usize {
        self.labels
    }

    /// Values kept per field by soft top-k feedback; 0 when it is off.
    pub fn soft_top_k(&self) -> usize { self.soft_top_k }

    pub fn max_refinement_steps(&self) -> usize {
        self.max_refinement_steps
    }

    /// Learned relation queries depend only on document-local query IDs, never on an entity shortlist.
    pub fn source_pairs(&self, plan: &SlotPlan) -> PairFeatures {
        assert!(plan.is_source_query_plan(), "source query features require a source query plan");
        let (b, m, h) = (plan.batch(), plan.slots_per_row(), self.hidden);
        let device = self.source_query.val().device();
        let mut positions = vec![0.0; b * m * h];
        let mut valid = vec![0.0; b * m];
        debug_assert_eq!(plan.rows().len(),b);
        for (row, slots) in plan.rows().iter().enumerate() {
            debug_assert!(row<b&&slots.len()<=m);
            debug_assert!(slots.iter().all(|slot|slot.document<plan.documents_in_row(row)));
            let mut previous_document = None;
            let mut position = 0;
            for (slot, entry) in slots.iter().enumerate() {
                if previous_document != Some(entry.document) { position = 0; previous_document = Some(entry.document); }
                for (channel, value) in position_features(position, h).enumerate() {
                    positions[(row * m + slot) * h + channel] = value;
                }
                valid[row * m + slot] = 1.0;
                position += 1;
            }
        }
        let positions = crate::plan::float(positions, [b, m, h], &device);
        let valid = crate::plan::float(valid, [b, m, 1], &device);
        let pairs = (self.source_query_position.forward(positions) + self.source_query.val().reshape([1, 1, h]))
            .mask_fill(valid.lower_elem(0.5), 0.0);
        PairFeatures {entities: Tensor::empty([0, h], &device), pairs}
    }

    /// Names, actual configured bank stages and widths of `S1`/`S2`, in execution order.
    pub fn sparse_global_attention_layers(&self, early_bank_stage: usize, final_bank_stage: usize) -> [SparseGlobalAttentionInfo; 2] {
        [self.sparse_global_attention_1.info(early_bank_stage), self.sparse_global_attention_2.info(final_bank_stage)]
    }

    /// Projects both source banks and the evidence token features once. `h_early, h_final: [B, T, h]` are the
    /// stage-5 and last-block readouts; padding is removed before projection and zeroed afterwards.
    pub fn prepare(&self, h_early: Tensor<3>, h_final: Tensor<3>, layout: &BatchLayout) -> DocumentCache {
        let [batch,tokens,_]=h_early.dims();
        let invalid = layout.valid.clone().lower_elem(0.5);
        let invalid_bank=invalid.clone().reshape([batch,1,tokens,1]);
        let clean_bank=|bank:SourceBank|SourceBank {
            key:bank.key.mask_fill(invalid_bank.clone(),0.0),
            value:bank.value.mask_fill(invalid_bank.clone(),0.0),
        };
        let h_early = h_early.mask_fill(invalid.clone(), 0.0);
        let h_final = h_final.mask_fill(invalid.clone(), 0.0);
        DocumentCache {
            early_bank: clean_bank(self.sparse_global_attention_1.project_bank(h_early)),
            final_bank: clean_bank(self.sparse_global_attention_2.project_bank(h_final.clone())),
            evidence_values: project(&self.evidence_source, h_final.clone(), self.mixed).mask_fill(invalid.clone(),0.0),
            evidence_start_keys: project(&self.evidence_start_key, h_final.clone(), self.mixed).mask_fill(invalid.clone(),0.0),
            evidence_end_keys: project(&self.evidence_end_key, h_final, self.mixed).mask_fill(invalid,0.0),
        }
    }

    /// `q_s` for every slot, `[B, M, h]` (§6.3).
    pub fn queries(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors, state: &SoftState) -> Tensor<3> {
        self.queries_impl(pairs, cache, slots, state, None, None, None, None)
    }

    /// Pointer-mode query assembly without model commitments.
    pub fn queries_pointer(
        &self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, pointers: &PointerState, bank: &SourcePointerContext,
    ) -> Tensor<3> {
        self.queries_impl(pairs, cache, slots, state, Some((pointers, bank)), None, None, None)
    }

    pub fn queries_pointer_committed(&self,pairs:&PairFeatures,cache:&DocumentCache,slots:&SlotTensors,
        state:&SoftState,pointers:&PointerState,bank:&SourcePointerContext,commit:&CommitState)->Tensor<3> {
        self.queries_impl(pairs,cache,slots,state,Some((pointers,bank)),Some(commit),None,None)
    }

    fn queries_impl(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors, state: &SoftState,
        pointers: Option<(&PointerState, &SourcePointerContext)>,commit:Option<&CommitState>,prepared:Option<&RefinementCache>,
        soft_state:Option<&StateReadout>) -> Tensor<3> {
        let (b, m, h) = (slots.batch, slots.slots_per_row, self.hidden);
        let labels = self.labels;
        debug_assert_eq!(pairs.pairs.dims(),[b,m,h]);
        debug_assert_eq!(state.relation.dims(),[b,m,labels]);
        debug_assert_eq!(state.evidence_start.dims(),[b,m,slots.tokens]);
        debug_assert_eq!(state.evidence_end.dims(),[b,m,slots.tokens]);
        debug_assert_eq!(state.visibility.dims(),[b,m,crate::state::FIELDS]);
        debug_assert_eq!(state.step.dims(),[b,m]);
        debug_assert_eq!(slots.slot_valid.dims(),[b,m]);
        debug_assert_eq!(cache.evidence_values.dims(),[b,slots.tokens,h]);
        let invalid = prepared.map(|prepared|prepared.invalid.clone())
            .unwrap_or_else(||slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2));
        let visible = |field: usize| state.visibility.clone().slice([0..b, 0..m, field..field + 1])
            .mask_fill(invalid.clone(), 0.0);
        let soft = |mask: &Param<Tensor<1>>, rho: Tensor<3>, expected: Tensor<3>| {
            let hidden = mask.val().reshape([1, 1, h]).expand([b, m, h])
                .mask_fill(rho.clone().equal_elem(1.0).expand([b, m, h]), 0.0)
                * rho.clone().neg().add_scalar(1.0);
            hidden + expected.mask_fill(rho.clone().equal_elem(0.0).expand([b, m, h]), 0.0) * rho
        };

        // Remove hidden/padded values before matmul: masking the product afterwards cannot undo
        // zero-times-NaN in either the forward reduction or its shared-parameter gradient.
        let relation_rho = visible(RELATION);
        let relation_expected = mixed_matmul(
            state.relation.clone().mask_fill(relation_rho.clone().equal_elem(0.0), 0.0)
                .reshape([b * m, labels]), self.relation_labels.val(), self.mixed,
        ).reshape([b, m, h]);
        let relation_hidden = relation_rho.clone().equal_elem(0.0);
        let relation = soft(&self.relation_mask, relation_rho, relation_expected);
        // An unresolved relation adds its state-circuit expectation to MASK; resolved ones stay exact.
        let relation = match soft_state {
            Some(soft_state) => {
                let expected = mixed_matmul(soft_state.relation.clone().exp()
                    .mask_fill(relation_hidden.bool_not().expand([b, m, labels]), 0.0).reshape([b * m, labels]),
                    self.relation_labels.val(), self.mixed).reshape([b, m, h]);
                relation + soft_state.field_gate(0, &expected) * expected
            }
            None => relation,
        };
        let evidence_rho = visible(EVIDENCE);
        let hidden_evidence = evidence_rho.clone().equal_elem(0.0);
        let start = soft(
            &self.evidence_start_mask,
            evidence_rho.clone(),
            mixed_matmul(state.evidence_start.clone().mask_fill(hidden_evidence.clone(), 0.0), cache.evidence_values.clone(), self.mixed),
        );
        let end = soft(&self.evidence_end_mask, evidence_rho, mixed_matmul(
            state.evidence_end.clone().mask_fill(hidden_evidence, 0.0), cache.evidence_values.clone(), self.mixed,
        ));
        let cached=prepared.and_then(|cache|cache.pair_fields.as_ref());
        let endpoints=if cached.is_some_and(|fields|fields.get().is_some()) {None}else{
            let (subject, object) = match pointers {
                Some((state, bank)) if slots.source_queries => match commit {
                    Some(commit)=>self.pointer_head.fields_committed_soft(state,bank,commit,soft_state),
                    None=>self.pointer_head.fields(state,bank),
                },
                _ => {
                    let (subject, object) = slots.gather_pair_entities(pairs.entities.clone());
                    (subject.reshape([b, m, h]), object.reshape([b, m, h]))
                }
            };
            Some([subject.mask_fill(invalid.clone(),0.0),object.mask_fill(invalid.clone(),0.0)])
        };
        let step = self.step_embedding.forward(state.step.clone().mask_fill(
            slots.slot_valid.clone().lower_elem(0.5), 0));

        let query=pairs.pairs.clone().mask_fill(invalid.clone(),0.0)+project(&self.relation_field,relation,self.mixed);
        // Initialize at the original projection site so lazy parameter initialization and RNG
        // order are unchanged. Later rounds share the attached projection, not detached values.
        let project_fields=|| {
            let [subject,object]=endpoints.expect("uncached pair fields");
            [project(&self.subject_field,subject,self.mixed),project(&self.object_field,object,self.mixed)]
        };
        let [subject,object]=if let Some(cached)=cached {cached.get_or_init(project_fields).clone()}else{project_fields()};
        let input = query + subject + object
            + project(&self.evidence_start_field, start, self.mixed)
            + project(&self.evidence_end_field, end, self.mixed)
            + step;
        // Each query attends to its state circuit's joint tuple samples in this same call.
        let input = match (soft_state, pointers, self.state_circuit.as_ref()) {
            (Some(StateReadout { tuples: Some(sampled), .. }), Some((_, bank)), Some(state_circuit)) => {
                let tuples = self.tuple_embeddings(sampled, bank);
                input.clone() + state_circuit.tuple_attention.forward(input, tuples, sampled.valid.clone())
            }
            _ => input,
        };
        self.query_norm.forward(input).mask_fill(invalid, 0.0)
    }

    /// `[B,Q,M,H]` embeddings of sampled tuples through the same relation, subject and object
    /// projections as the query fields, so each tuple keeps which values belong together and
    /// which role each endpoint has.
    fn tuple_embeddings(&self, tuples: &crate::state_circuit::StateTuples, bank: &SourcePointerContext) -> Tensor<4> {
        let [b, m, samples, _] = tuples.values.dims();
        let h = self.hidden;
        let field = |index: usize| tuples.values.clone().slice([0..b, 0..m, 0..samples, index..index + 1]).reshape([b, m * samples]);
        let relation = self.relation_labels.val().select(0, field(0).reshape([b * m * samples])).reshape([b, m * samples, h]);
        let subject = (bank.values_at(field(1)) + bank.values_at(field(2))) * 0.5;
        let object = (bank.values_at(field(3)) + bank.values_at(field(4))) * 0.5;
        (project(&self.relation_field, relation, self.mixed) + project(&self.subject_field, subject, self.mixed)
            + project(&self.object_field, object, self.mixed)).reshape([b, m, samples, h])
    }

    /// One refinement step (§6.4): `S1` per chunk, one graph update over all slots, `S2` and the heads per chunk.
    /// With no slot (`M = 0`) neither layer runs and the outputs are empty, `[B, 0, R]` and `[B, 0, T]`.
    pub fn step(
        &self,
        pairs: &PairFeatures,
        cache: &DocumentCache,
        slots: &SlotTensors,
        state: &SoftState,
        slot_chunk: usize,
    ) -> StepOutput {
        self.step_impl(pairs, cache, slots, state, slot_chunk, None, None, None, None).0
    }

    pub fn step_pointer(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, pointers: &PointerState, bank: &SourcePointerContext, slot_chunk: usize) -> PointerStepOutput {
        let (annotations, pointers, hidden) = self.step_impl(pairs, cache, slots, state, slot_chunk, Some((pointers, bank)), None, None, None);
        PointerStepOutput { annotations, pointers:pointers.expect("pointer heads requested").with_bytes(&self.pointer_head,bank,0..slots.slots_per_row),
            hidden: hidden.expect("pointer hidden requested") }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_pointer_committed(&self,pairs:&PairFeatures,cache:&DocumentCache,slots:&SlotTensors,state:&SoftState,
        pointers:&PointerState,bank:&SourcePointerContext,commit:&CommitState,slot_chunk:usize)->PointerStepOutput {
        let (annotations,pointers,hidden)=self.step_impl(pairs,cache,slots,state,slot_chunk,Some((pointers,bank)),Some(commit),None,None);
        PointerStepOutput {annotations,pointers:pointers.expect("pointer heads requested").with_bytes(&self.pointer_head,bank,0..slots.slots_per_row),
            hidden:hidden.expect("pointer hidden requested")}
    }

    pub(crate) fn prepare_refinement(&self,_pairs:&PairFeatures,slots:&SlotTensors,pointers:&PointerState,slot_chunk:usize)->RefinementCache {
        let m=slots.slots_per_row;
        let chunks:Vec<_>=(0..m).step_by(slot_chunk).map(|start|start..(start+slot_chunk).min(m)).collect();
        let outside=chunks.iter().map(|range|slots.outside_document(range.clone())).collect();
        let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let chunk_invalid=chunks.iter().map(|range|invalid.clone().slice([0..slots.batch,range.clone()])).collect();
        let pair_fields=(!slots.source_queries||pointers.all_endpoints_observed()).then(std::sync::OnceLock::new);
        RefinementCache {chunks,outside,invalid,chunk_invalid,pair_fields}
    }

    pub(crate) fn step_pointer_features(&self,pairs:&PairFeatures,cache:&DocumentCache,slots:&SlotTensors,state:&SoftState,
        pointers:&PointerState,bank:&SourcePointerContext,commit:&CommitState,slot_chunk:usize,prepared:&RefinementCache,
        soft_state:Option<&StateReadout>)->PointerStepFeatures {
        let (annotations,pointers,hidden)=self.step_impl(pairs,cache,slots,state,slot_chunk,Some((pointers,bank)),Some(commit),Some(prepared),soft_state);
        PointerStepFeatures {annotations,pointers:pointers.expect("pointer heads requested"),hidden:hidden.expect("pointer hidden requested")}
    }

    fn step_impl(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, slot_chunk: usize, pointers: Option<(&PointerState, &SourcePointerContext)>,commit:Option<&CommitState>,prepared:Option<&RefinementCache>,
        soft_state:Option<&StateReadout>)
        -> (StepOutput, Option<PointerFeatures>, Option<Tensor<3>>) {
        assert!(slot_chunk > 0, "slot_chunk must be positive");
        let _profile = dre_core::profile::component("denoiser_forward", || cache.evidence_values.device());
        let (b, m, t) = (slots.batch, slots.slots_per_row, slots.tokens);
        debug_assert_eq!(slots.slot_first.dims(),[b,m]);
        debug_assert_eq!(slots.slot_last.dims(),[b,m]);
        debug_assert_eq!(slots.pair_entities.dims(),[b*m,2]);
        debug_assert_eq!(cache.early_bank.key.dims()[0],b);
        debug_assert_eq!(cache.early_bank.key.dims()[2],t);
        debug_assert_eq!(cache.final_bank.key.dims()[0],b);
        debug_assert_eq!(cache.final_bank.key.dims()[2],t);
        if m == 0 {
            let output = self.empty_output(b, t, &cache.evidence_values.device());
            let pointer = pointers.map(|(_, context)| {
                let empty=PointerLogits::empty(b,0,context);
                PointerFeatures {token:empty.token,byte_queries:empty.byte_queries}
            });
            let hidden = pointers.map(|_| Tensor::empty([b, 0, self.hidden], &cache.evidence_values.device()));
            return (output, pointer, hidden);
        }
        let step_profile = dre_core::profile::exp004("denoiser_step", &pairs.pairs)
            .map(|profile| profile.dimensions(t, m, slots.graph_edges.dims()[0]));
        let local;
        let prepared=if let Some(prepared)=prepared {prepared}else{
            let chunks:Vec<_>=(0..m).step_by(slot_chunk).map(|start|start..(start+slot_chunk).min(m)).collect();
            let outside=chunks.iter().map(|range|slots.outside_document(range.clone())).collect();
            let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
            let chunk_invalid=chunks.iter().map(|range|invalid.clone().slice([0..b,range.clone()])).collect();
            local=RefinementCache {chunks,outside,invalid,chunk_invalid,pair_fields:None};&local
        };
        let chunks=&prepared.chunks;let outside=&prepared.outside;

        let query_profile = dre_core::profile::component("denoiser_queries", || cache.evidence_values.device());
        let query_profile_exp004 = dre_core::profile::exp004("denoiser_query_fields", &pairs.pairs)
            .map(|profile| profile.dimensions(t, m, slots.graph_edges.dims()[0]));
        let q = self.queries_impl(pairs, cache, slots, state, pointers, commit,Some(prepared),soft_state);
        if let Some(profile) = query_profile_exp004 { profile.finish(&q); }
        drop(query_profile);
        let attention_profile = dre_core::profile::component("sparse_attention_early", || cache.evidence_values.device());
        let a = Tensor::cat(
            chunks
                .iter()
                .zip(outside)
                .map(|(range, outside)| {
                    self.sparse_global_attention_1.forward(
                        q.clone().slice([0..b, range.clone()]),
                        &cache.early_bank,
                        outside.clone(),
                    )
                })
                .collect(),
            1,
        );
        drop(attention_profile);
        let invalid = prepared.invalid.clone();
        let a = self.graph.forward(a.mask_fill(invalid.clone(),0.0), slots).mask_fill(invalid,0.0);

        let scale = 1.0 / (self.hidden as f64).sqrt();
        let mut relation = Vec::with_capacity(chunks.len());
        let mut evidence_start = Vec::with_capacity(chunks.len());
        let mut evidence_end = Vec::with_capacity(chunks.len());
        let mut pointer_chunks = Vec::new();
        let mut hidden_chunks = Vec::new();
        for ((range, outside),invalid) in chunks.iter().zip(outside).zip(&prepared.chunk_invalid) {
            let attention_profile = dre_core::profile::component("sparse_attention_final", || cache.evidence_values.device());
            let b_chunk = self.sparse_global_attention_2.forward(
                a.clone().slice([0..b, range.clone()]),
                &cache.final_bank,
                outside.clone(),
            );
            drop(attention_profile);
            let _head_profile = dre_core::profile::component("pointer_relation_evidence_heads", || cache.evidence_values.device());
            let normed = self.head_norm.forward(b_chunk.mask_fill(invalid.clone(), 0.0))
                .mask_fill(invalid.clone(), 0.0);
            if let Some((_, bank)) = pointers {
                pointer_chunks.push(self.pointer_head.features(normed.clone(), bank, range.clone()));
                hidden_chunks.push(normed.clone());
            }
            relation.push(project(&self.relation_head, normed.clone(), self.mixed).mask_fill(invalid.clone(), 0.0));
            let boundary = |query: &Linear, keys: &Tensor<3>| {
                mixed_matmul(
                    project(query, normed.clone(), self.mixed), keys.clone().swap_dims(1, 2), self.mixed,
                )
                    .mul_scalar(scale)
                    .mask_fill(outside.clone(), f32::NEG_INFINITY)
                    .mask_fill(invalid.clone(), 0.0)
            };
            evidence_start.push(boundary(&self.evidence_start_query, &cache.evidence_start_keys));
            evidence_end.push(boundary(&self.evidence_end_query, &cache.evidence_end_keys));
        }
        let pointers = pointers.map(|_| PointerFeatures::cat(pointer_chunks));
        let hidden = pointers.as_ref().map(|_| Tensor::cat(hidden_chunks, 1));
        let annotations = StepOutput {
            relation: Tensor::cat(relation, 1),
            evidence_start: Tensor::cat(evidence_start, 1),
            evidence_end: Tensor::cat(evidence_end, 1),
        };
        if let Some(profile) = step_profile {
            let annotation_outputs = [&annotations.relation, &annotations.evidence_start, &annotations.evidence_end];
            let pointer_outputs = pointers.as_ref().into_iter()
                .flat_map(|pointers| pointers.token.iter().chain(pointers.byte_queries.iter()));
            profile.finish_many(annotation_outputs.into_iter().chain(pointer_outputs));
        }
        (annotations, pointers, hidden)
    }

    /// Logits of a batch without slots: `[B, 0, R]`, `[B, 0, T]`, `[B, 0, T]`.
    fn empty_output(&self, batch: usize, tokens: usize, device: &Device) -> StepOutput {
        StepOutput {
            relation: Tensor::empty([batch, 0, self.labels], device),
            evidence_start: Tensor::empty([batch, 0, tokens], device),
            evidence_end: Tensor::empty([batch, 0, tokens], device),
        }
    }

    /// Inference episode: `schedule.steps` refinement steps from the prior state (§6.5, §9). Takes no gold input.
    /// A batch without slots (`M = 0`) runs no step and returns its empty initial state and empty logits.
    pub fn run(
        &self,
        plan: &SlotPlan,
        pairs: &PairFeatures,
        cache: &DocumentCache,
        slots: &SlotTensors,
        schedule: &DenoiseSchedule,
        relation_prior: Option<&[f32]>,
    ) -> DenoiseOutput {
        self.check_schedule(schedule);
        let device = pairs.pairs.device();
        let mut state = SoftState::initial(plan, slots, self.labels, relation_prior, &device);
        if slots.slots_per_row == 0 {
            let last = self.empty_output(slots.batch, slots.tokens, &device);
            return DenoiseOutput { state, last, steps: 0 };
        }
        let mut last = None;
        for _ in 0..schedule.steps {
            let output = self.step(pairs, cache, slots, &state, schedule.slot_chunk);
            state = state.update(&output, schedule);
            last = Some(output);
        }
        DenoiseOutput { state, last: last.expect("at least one step"), steps: schedule.steps }
    }

    /// Panics unless `1 <= steps <= max_refinement_steps`.
    pub fn check_schedule(&self, schedule: &DenoiseSchedule) {
        assert!(
            (1..=self.max_refinement_steps).contains(&schedule.steps),
            "a denoising episode runs 1..={} steps, {} requested",
            self.max_refinement_steps,
            schedule.steps
        );
        assert!(schedule.eta > 0.0 && schedule.eta <= 1.0, "eta must be in (0, 1]");
        assert!(schedule.temperature > 0.0, "temperature must be positive");
    }
}
