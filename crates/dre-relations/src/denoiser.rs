//! Source-anchored annotation denoiser in provided-entity mode (spec §6.3–§6.5, §9).
//!
//! One refinement step for the slots of a batch:
//!
//! ```text
//! u_f  = (1 − rho_f) E_MASK,f + rho_f Σ_v Z_f,v E_f,v           masked fields (relation, evidence start/end)
//! u_f  = E_f,observed                                            observed subject / object (the entity vector)
//! q    = RMSNorm(p + Σ_f W_f u_f + E_step(s))
//! a    = q + CrossAttn_1(q; K_early, V_early)                   per slot chunk
//! â    = GraphMixer(a; entity-sharing neighbor lists)            all slots at once
//! b    = â + CrossAttn_2(â; K_final, V_final)                   per slot chunk
//! ℓ_rel   = W_rel RMSNorm(b) + c                                 [B, M, R]
//! ℓ_start = (W_s RMSNorm(b)) · (U_s H_final)ᵀ / √h              [B, M, T], masked to the slot's document
//! ℓ_end   = (W_e RMSNorm(b)) · (U_e H_final)ᵀ / √h
//! ```
//!
//! Evidence values are source positions, so their field embedding `E_evidence,t = U_v H_final[t]` is a projection
//! of the token's own feature, never a vocabulary entry. No output has a vocabulary axis.
//! The banks and the three token projections are computed once per batch in [`DocumentCache`].

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use dre_core::BatchLayout;

use crate::entities::PairFeatures;
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::plan::{SlotPlan, SlotTensors};
use crate::read::{GlobalRead, GlobalReadConfig, ProjectedBanks, SourceBanks, SourceBanksConfig};
use crate::state::{DenoiseSchedule, EVIDENCE, RELATION, SoftState, StepOutput};

#[derive(Config, Debug)]
pub struct AnnotationDenoiserConfig {
    #[config(default = 512)]
    pub hidden: usize,
    /// `h_global`.
    #[config(default = 8)]
    pub heads: usize,
    /// `d_global_head`.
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
}

impl AnnotationDenoiserConfig {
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
        let read = GlobalReadConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim);
        AnnotationDenoiser {
            banks: SourceBanksConfig::new()
                .with_hidden(h)
                .with_heads(self.heads)
                .with_head_dim(self.head_dim)
                .init(device),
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
            read_early: read.init(device),
            graph: GraphMixerConfig::new()
                .with_hidden(h)
                .with_heads(self.heads)
                .with_head_dim(self.head_dim)
                .with_graph_hidden(self.graph_hidden)
                .init(device),
            read_final: read.init(device),
            head_norm: RmsNormConfig::new(h).init(device),
            relation_head: LinearConfig::new(h, self.labels).init(device),
            evidence_start_query: square(),
            evidence_end_query: square(),
            hidden: h,
            labels: self.labels,
            max_refinement_steps: self.max_refinement_steps,
        }
    }
}

#[derive(Module, Debug)]
pub struct AnnotationDenoiser {
    pub banks: SourceBanks,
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
    /// Read A (early bank) and read C (final bank): separate parameters.
    pub read_early: GlobalRead,
    pub graph: GraphMixer,
    pub read_final: GlobalRead,
    pub head_norm: RmsNorm,
    pub relation_head: Linear,
    pub evidence_start_query: Linear,
    pub evidence_end_query: Linear,
    hidden: usize,
    labels: usize,
    max_refinement_steps: usize,
}

/// Everything derived from the document once per batch and reused at every refinement step.
#[derive(Debug, Clone)]
pub struct DocumentCache {
    pub banks: ProjectedBanks,
    /// `U_v H_final`, `[B, T, h]`.
    pub evidence_values: Tensor<3>,
    /// `U_s H_final`, `U_e H_final`, `[B, T, h]`.
    pub evidence_start_keys: Tensor<3>,
    pub evidence_end_keys: Tensor<3>,
}

impl DocumentCache {
    pub fn without_autodiff(&self) -> Self {
        Self {
            banks: self.banks.without_autodiff(),
            evidence_values: self.evidence_values.clone().inner(),
            evidence_start_keys: self.evidence_start_keys.clone().inner(),
            evidence_end_keys: self.evidence_end_keys.clone().inner(),
        }
    }
}

/// Result of a full inference episode.
#[derive(Debug, Clone)]
pub struct DenoiseOutput {
    /// State after the last update (`rho = 1` for every field).
    pub state: SoftState,
    /// Logits of the last step.
    pub last: StepOutput,
    /// Number of refinement steps run.
    pub steps: usize,
}

impl AnnotationDenoiser {
    pub fn labels(&self) -> usize {
        self.labels
    }

    pub fn max_refinement_steps(&self) -> usize {
        self.max_refinement_steps
    }

    /// Projects the banks and evidence token features once. `h_early, h_final: [B, T, h]`.
    pub fn prepare(&self, h_early: Tensor<3>, h_final: Tensor<3>, layout: &BatchLayout) -> DocumentCache {
        let h_final = h_final * layout.valid.clone();
        DocumentCache {
            banks: self.banks.forward(h_early, h_final.clone(), layout.valid.clone()),
            evidence_values: self.evidence_source.forward(h_final.clone()),
            evidence_start_keys: self.evidence_start_key.forward(h_final.clone()),
            evidence_end_keys: self.evidence_end_key.forward(h_final),
        }
    }

    /// `q_s` for every slot, `[B, M, h]` (§6.3).
    pub fn queries(&self, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors, state: &SoftState) -> Tensor<3> {
        let (b, m, h) = (slots.batch, slots.slots_per_row, self.hidden);
        let labels = self.labels;
        let visible = |field: usize| state.visibility.clone().slice([0..b, 0..m, field..field + 1]);
        let soft = |mask: &Param<Tensor<1>>, rho: Tensor<3>, expected: Tensor<3>| {
            let hidden = rho.clone().neg().add_scalar(1.0) * mask.val().reshape([1, 1, h]);
            hidden + rho * expected
        };

        let relation_expected = state.relation.clone().reshape([b * m, labels]).matmul(self.relation_labels.val()).reshape([b, m, h]);
        let relation = soft(&self.relation_mask, visible(RELATION), relation_expected);
        let evidence_rho = visible(EVIDENCE);
        let start = soft(
            &self.evidence_start_mask,
            evidence_rho.clone(),
            state.evidence_start.clone().matmul(cache.evidence_values.clone()),
        );
        let end = soft(&self.evidence_end_mask, evidence_rho, state.evidence_end.clone().matmul(cache.evidence_values.clone()));
        let subject = pairs.entities.clone().select(0, slots.subject.clone()).reshape([b, m, h]);
        let object = pairs.entities.clone().select(0, slots.object.clone()).reshape([b, m, h]);
        let step = self.step_embedding.forward(state.step.clone());

        self.query_norm.forward(
            pairs.pairs.clone()
                + self.relation_field.forward(relation)
                + self.subject_field.forward(subject)
                + self.object_field.forward(object)
                + self.evidence_start_field.forward(start)
                + self.evidence_end_field.forward(end)
                + step,
        )
    }

    /// One refinement step (§6.4): read 1 per chunk, one graph update over all slots, read 2 and heads per chunk.
    pub fn step(
        &self,
        pairs: &PairFeatures,
        cache: &DocumentCache,
        slots: &SlotTensors,
        state: &SoftState,
        slot_chunk: usize,
    ) -> StepOutput {
        assert!(slot_chunk > 0, "slot_chunk must be positive");
        let (b, m, t) = (slots.batch, slots.slots_per_row, slots.tokens);
        let chunks: Vec<std::ops::Range<usize>> =
            (0..m).step_by(slot_chunk).map(|start| start..(start + slot_chunk).min(m)).collect();
        let outside: Vec<Tensor<3, Bool>> = chunks.iter().map(|range| slots.outside_document(range.clone())).collect();

        let q = self.queries(pairs, cache, slots, state);
        let a = Tensor::cat(
            chunks
                .iter()
                .zip(&outside)
                .map(|(range, outside)| {
                    self.read_early.forward(
                        q.clone().slice([0..b, range.clone()]),
                        cache.banks.early_key.clone(),
                        cache.banks.early_value.clone(),
                        outside.clone(),
                    )
                })
                .collect(),
            1,
        );
        let a = self.graph.forward(a, slots.neighbors.clone(), slots.neighbor_missing.clone());

        let scale = 1.0 / (self.hidden as f64).sqrt();
        let mut relation = Vec::with_capacity(chunks.len());
        let mut evidence_start = Vec::with_capacity(chunks.len());
        let mut evidence_end = Vec::with_capacity(chunks.len());
        for (range, outside) in chunks.iter().zip(outside) {
            let c = range.len();
            let b_chunk = self.read_final.forward(
                a.clone().slice([0..b, range.clone()]),
                cache.banks.final_key.clone(),
                cache.banks.final_value.clone(),
                outside.clone(),
            );
            let valid = slots.slot_valid.clone().slice([0..b, range.clone()]).unsqueeze_dim::<3>(2);
            let normed = self.head_norm.forward(b_chunk);
            relation.push(self.relation_head.forward(normed.clone()) * valid.clone());
            let boundary = |query: &Linear, keys: &Tensor<3>| {
                query
                    .forward(normed.clone())
                    .matmul(keys.clone().swap_dims(1, 2))
                    .mul_scalar(scale)
                    .mul(valid.clone().expand([b, c, t]))
                    .mask_fill(outside.clone(), f32::NEG_INFINITY)
            };
            evidence_start.push(boundary(&self.evidence_start_query, &cache.evidence_start_keys));
            evidence_end.push(boundary(&self.evidence_end_query, &cache.evidence_end_keys));
        }
        StepOutput {
            relation: Tensor::cat(relation, 1),
            evidence_start: Tensor::cat(evidence_start, 1),
            evidence_end: Tensor::cat(evidence_end, 1),
        }
    }

    /// Inference episode: `schedule.steps` refinement steps from the prior state (§6.5, §9). Takes no gold input.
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
