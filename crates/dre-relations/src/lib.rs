//! Source-anchored relation slots, the two sparse global-attention layers and soft annotation diffusion
//! (spec §4–§6, §8.1, §9), provided-entity mode.
//!
//! Data flow for one batch (encoder outputs come in as plain tensors):
//!
//! 1. [`SlotPlan::new`] (host): provided entities and their mention spans per document → directed candidate slots
//!    `[B, M]`, entity-sharing neighbor lists; [`SlotPlan::tensors`] uploads the index tensors.
//! 2. [`PairEncoder::forward`]: `H_final` → entity vectors `e_i` and pair features `p_ij` (§5).
//! 3. Phase 1: [`BaselineRelationHead::forward`] → relation logits `[B, M, R]`, loss [`relation_loss`].
//! 4. Phase 2+: [`AnnotationDenoiser::prepare`] projects the banks of [`SparseGlobalAttention1`] (stage 5) and
//!    [`SparseGlobalAttention2`] (stage 15) once; training calls [`AnnotationDenoiser::training_loss`]; inference
//!    calls [`AnnotationDenoiser::run`] and [`decode`].
//!
//! No module has a vocabulary-sized axis: outputs are `[B, M, R]` relation logits and `[B, M, T]` evidence
//! boundary logits over source positions. Token ids are never an input of this crate.

pub mod baseline;
pub mod decode;
pub mod denoiser;
pub mod entities;
pub mod graph;
pub mod plan;
pub mod read;
pub mod sparse_global_attention;
pub mod state;
pub mod training;

pub use baseline::{BaselineHeadConfig, BaselineRelationHead};
pub use decode::{SlotPrediction, decode};
pub use denoiser::{AnnotationDenoiser, AnnotationDenoiserConfig, DenoiseOutput, DocumentCache};
pub use entities::{PairEncoder, PairEncoderConfig, PairFeatures};
pub use graph::{GraphMixer, GraphMixerConfig};
pub use plan::{Candidates, DocumentEntities, Entity, PlanError, Slot, SlotPlan, SlotTensors, TokenSpan};
pub use sparse_global_attention::{
    SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig, SparseGlobalAttentionInfo,
};
pub use state::{DenoiseSchedule, SoftState, StepOutput};
pub use training::{
    CorruptionConfig, DenoiserLoss, DenoiserTrainingConfig, GoldRelation, RelationTargets, SelfConditioningConfig,
    SelfConditioningSchedule, TargetTensors, TrainingInputs, corrupt, evidence_loss, relation_loss,
};
