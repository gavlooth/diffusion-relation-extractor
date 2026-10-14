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
use crate::pointer::{PointerBank, PointerHead, PointerLogits, PointerState, PointerStepOutput};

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
    #[config(default = 4)]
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
            hidden: h,
            labels: self.labels,
            max_refinement_steps: self.max_refinement_steps,
            mixed: self.precision == Precision::Bf16Mixed,
        }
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
    /// State after the last update; adaptive episodes may retain partial or re-masked visibility.
    pub state: SoftState,
    /// Logits of the last step.
    pub last: StepOutput,
    /// Number of refinement steps run (0 when the batch has no slot).
    pub steps: usize,
}

impl AnnotationDenoiser {
    pub fn labels(&self) -> usize {
        self.labels
    }

    pub fn max_refinement_steps(&self) -> usize {
        self.max_refinement_steps
    }

    /// Names, bank stages and widths of `S1` and `S2`, in execution order (spec §15.2).
    pub fn sparse_global_attention_layers(&self) -> [SparseGlobalAttentionInfo; 2] {
        [self.sparse_global_attention_1.info(), self.sparse_global_attention_2.info()]
    }

    /// Projects both source banks and the evidence token features once. `h_early, h_final: [B, T, h]` are the
    /// stage-5 and stage-15 readouts; padded positions are zeroed before projecting.
    pub fn prepare(&self, h_early: Tensor<3>, h_final: Tensor<3>, layout: &BatchLayout) -> DocumentCache {
        let h_early = h_early * layout.valid.clone();
        let h_final = h_final * layout.valid.clone();
        DocumentCache {
            early_bank: self.sparse_global_attention_1.project_bank(h_early),
            final_bank: self.sparse_global_attention_2.project_bank(h_final.clone()),
            evidence_values: project(&self.evidence_source, h_final.clone(), self.mixed),
            evidence_start_keys: project(&self.evidence_start_key, h_final.clone(), self.mixed),
            evidence_end_keys: project(&self.evidence_end_key, h_final, self.mixed),
        }
    }

    /// `q_s` for every slot, `[B, M, h]` (§6.3).
    pub fn queries(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors, state: &SoftState) -> Tensor<3> {
        self.queries_impl(pairs, cache, slots, state, None)
    }

    /// Pointer-mode query assembly for compact active-slot inference.
    pub fn queries_pointer(
        &self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, pointers: &PointerState, bank: &PointerBank,
    ) -> Tensor<3> {
        self.queries_impl(pairs, cache, slots, state, Some((pointers, bank)))
    }

    fn queries_impl(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors, state: &SoftState,
        pointers: Option<(&PointerState, &PointerBank)>) -> Tensor<3> {
        let (b, m, h) = (slots.batch, slots.slots_per_row, self.hidden);
        let labels = self.labels;
        let visible = |field: usize| state.visibility.clone().slice([0..b, 0..m, field..field + 1]);
        let soft = |mask: &Param<Tensor<1>>, rho: Tensor<3>, expected: Tensor<3>| {
            let hidden = rho.clone().neg().add_scalar(1.0) * mask.val().reshape([1, 1, h]);
            hidden + rho * expected
        };

        let relation_expected = mixed_matmul(
            state.relation.clone().reshape([b * m, labels]), self.relation_labels.val(), self.mixed,
        ).reshape([b, m, h]);
        let relation = soft(&self.relation_mask, visible(RELATION), relation_expected);
        let evidence_rho = visible(EVIDENCE);
        let start = soft(
            &self.evidence_start_mask,
            evidence_rho.clone(),
            mixed_matmul(state.evidence_start.clone(), cache.evidence_values.clone(), self.mixed),
        );
        let end = soft(&self.evidence_end_mask, evidence_rho, mixed_matmul(
            state.evidence_end.clone(), cache.evidence_values.clone(), self.mixed,
        ));
        let (subject, object) = match pointers {
            Some((state, bank)) => self.pointer_head.fields(state, bank),
            None => (
                pairs.entities.clone().select(0, slots.subject.clone()).reshape([b, m, h]),
                pairs.entities.clone().select(0, slots.object.clone()).reshape([b, m, h]),
            ),
        };
        let step = self.step_embedding.forward(state.step.clone());

        self.query_norm.forward(
            pairs.pairs.clone()
                + project(&self.relation_field, relation, self.mixed)
                + project(&self.subject_field, subject, self.mixed)
                + project(&self.object_field, object, self.mixed)
                + project(&self.evidence_start_field, start, self.mixed)
                + project(&self.evidence_end_field, end, self.mixed)
                + step,
        )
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
        self.step_impl(pairs, cache, slots, state, slot_chunk, None).0
    }

    pub fn step_pointer(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, pointers: &PointerState, bank: &PointerBank, slot_chunk: usize) -> PointerStepOutput {
        let (annotations, pointers) = self.step_impl(pairs, cache, slots, state, slot_chunk, Some((pointers, bank)));
        PointerStepOutput { annotations, pointers: pointers.expect("pointer heads requested") }
    }

    fn step_impl(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, slot_chunk: usize, pointers: Option<(&PointerState, &PointerBank)>)
        -> (StepOutput, Option<PointerLogits>) {
        assert!(slot_chunk > 0, "slot_chunk must be positive");
        let (b, m, t) = (slots.batch, slots.slots_per_row, slots.tokens);
        if m == 0 {
            let output = self.empty_output(b, t, &cache.evidence_values.device());
            let pointer = pointers.map(|(_, bank)| PointerLogits {
                subject: Tensor::empty([b, 0, bank.none + 1], &cache.evidence_values.device()),
                object: Tensor::empty([b, 0, bank.none + 1], &cache.evidence_values.device()),
            });
            return (output, pointer);
        }
        let chunks: Vec<std::ops::Range<usize>> =
            (0..m).step_by(slot_chunk).map(|start| start..(start + slot_chunk).min(m)).collect();
        let outside: Vec<Tensor<3, Bool>> = chunks.iter().map(|range| slots.outside_document(range.clone())).collect();

        let q = self.queries_impl(pairs, cache, slots, state, pointers);
        let a = Tensor::cat(
            chunks
                .iter()
                .zip(&outside)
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
        let a = self.graph.forward(a, slots);

        let scale = 1.0 / (self.hidden as f64).sqrt();
        let mut relation = Vec::with_capacity(chunks.len());
        let mut evidence_start = Vec::with_capacity(chunks.len());
        let mut evidence_end = Vec::with_capacity(chunks.len());
        let mut pointer_subject = Vec::new();
        let mut pointer_object = Vec::new();
        for (range, outside) in chunks.iter().zip(outside) {
            let c = range.len();
            let b_chunk = self.sparse_global_attention_2.forward(
                a.clone().slice([0..b, range.clone()]),
                &cache.final_bank,
                outside.clone(),
            );
            let valid = slots.slot_valid.clone().slice([0..b, range.clone()]).unsqueeze_dim::<3>(2);
            let normed = self.head_norm.forward(b_chunk);
            if let Some((_, bank)) = pointers {
                let logits = self.pointer_head.logits(normed.clone(), bank, range.clone());
                pointer_subject.push(logits.subject);
                pointer_object.push(logits.object);
            }
            relation.push(project(&self.relation_head, normed.clone(), self.mixed) * valid.clone());
            let boundary = |query: &Linear, keys: &Tensor<3>| {
                mixed_matmul(
                    project(query, normed.clone(), self.mixed), keys.clone().swap_dims(1, 2), self.mixed,
                )
                    .mul_scalar(scale)
                    .mul(valid.clone().expand([b, c, t]))
                    .mask_fill(outside.clone(), f32::NEG_INFINITY)
            };
            evidence_start.push(boundary(&self.evidence_start_query, &cache.evidence_start_keys));
            evidence_end.push(boundary(&self.evidence_end_query, &cache.evidence_end_keys));
        }
        let pointers = pointers.map(|_| PointerLogits {
            subject: Tensor::cat(pointer_subject, 1),
            object: Tensor::cat(pointer_object, 1),
        });
        (StepOutput {
            relation: Tensor::cat(relation, 1),
            evidence_start: Tensor::cat(evidence_start, 1),
            evidence_end: Tensor::cat(evidence_end, 1),
        }, pointers)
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
