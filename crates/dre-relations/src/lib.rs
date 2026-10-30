//! Source-anchored relation slots, the two sparse global-attention layers and soft annotation diffusion
//! (spec §4–§6, §8.1, §9), with EXP-004 full-source token/byte endpoint queries.
//!
//! Data flow for one batch (encoder outputs come in as plain tensors):
//!
//! 1. [`SlotPlan::new`] (host): provided entities and their mention spans per document → directed candidate slots
//!    `[B, M]`, entity-sharing neighbor lists; [`SlotPlan::tensors`] uploads the index tensors.
//! 2. [`PairEncoder::forward`]: `H_final` → entity vectors `e_i` and pair features `p_ij` (§5).
//! 3. Phase 1: [`BaselineRelationHead::forward`] → relation logits `[B, M, R]`, loss [`relation_loss`].
//! 4. Phase 2+: [`AnnotationDenoiser::prepare`] projects the banks of [`SparseGlobalAttention1`] (stage 5) and
//!    [`SparseGlobalAttention2`] (last block: 15 for A4, 20 for A5) once; training runs the joint refinement chain
//!    `AnnotationDenoiser::joint_query_forward` from the inference prior; inference
//!    calls [`AnnotationDenoiser::run`] and [`decode`].
//! Source-query extraction uses [`SlotPlan::queries`] and [`AnnotationDenoiser::source_pairs`], then the same
//! source reads and refinement rounds with [`SourcePointerContext`] and [`PointerHead`]. Their unknown
//! endpoints have self-only graph neighborhoods; known pair slots retain exact entity-sharing edges.
//!
//! No module has a vocabulary-sized axis: heads predict relations, evidence source positions, four
//! token-plus-NONE endpoints, and local UTF-8 byte positions. Source token IDs never change.

pub mod baseline;
pub mod boundary_pair;
mod circuit_leaf;
mod circuit_log;
mod circuit_message;
pub mod decode;
pub mod denoiser;
pub mod diffusion_scheduler;
pub mod duplicate_fact;
pub mod entities;
pub mod energy_guidance;
pub mod factor_constraints;
pub mod fact_output;
pub mod graph;
mod graph_attention;
pub mod joint_circuit;
pub mod learned_output;
pub mod mention_head;
pub mod plan;
pub mod pointer;
pub mod read;
pub mod refinement_action;
pub mod commitment;
pub mod codpula_self_evidence;
pub mod same_entity;
pub mod sparse_global_attention;
pub mod state;
pub mod state_circuit;
pub mod training;

#[cfg(test)]
mod graph_attention_tests;

pub use baseline::{BaselineHeadConfig, BaselineRelationHead};
pub use boundary_pair::BoundaryPairScorer;
pub use decode::{SlotPrediction, decode};
pub use duplicate_fact::{DuplicateFactDetector,DuplicateFactDetectorConfig,FactLocation,GoldTriple,
    DUPLICATE_GEOMETRY_FEATURES,duplicate_fact_feature_width,duplicate_geometry,duplicate_targets,within_document_fact_pairs};
pub use denoiser::{AnnotationDenoiser, AnnotationDenoiserConfig, DenoiseOutput, DocumentCache, SourceQueryConfig};
pub use diffusion_scheduler::{RefinementRound,ScheduledOutput,ScheduledPointerOutput};
pub use entities::{PairEncoder, PairEncoderConfig, PairFeatures};
pub use fact_output::{FactOutputDecider,FactOutputDeciderConfig,FactOutputFeatures,FACT_ENTROPY_FEATURES,
    FACT_ENERGY_TERMS,FACT_GEOMETRY_FEATURES,FACT_SCALAR_FEATURES,fact_output_feature_width};
pub use graph::{GraphMixer, GraphMixerConfig};
pub use joint_circuit::{JointCircuit, JointCircuitConfig, EndpointTables, CircuitCall, CircuitEvidence,
    JointGoldEvents, CircuitSample, CIRCUIT_FIELDS};
pub use learned_output::{BinaryLoss,KnownBinaryTargets,LearnedOutputMlp,PreparedBinaryTargets,LEARNED_OUTPUT_CHUNK,
    LEARNED_OUTPUT_WIDTH,binary_bce,binary_bce_soft_f1,binary_output_logits,connected_components,output_row_bucket,output_row_logits,probability_entropy,symmetric_features};
pub use plan::{Candidates, DocumentEntities, Entity, PlanError, Slot, SlotPlan, SlotTensors, TokenSpan,
    query_axis_bucket, pair_axis_bucket, PAIR_SLOT_GRANULE};
pub use pointer::{PointerDenoiseOutput, PointerEndpoint, PointerFieldLoss, PointerHead, PointerLogits, PointerState, PointerStepOutput, PointerTargets, SourcePointerContext, SourcePointerDocument, SourceToken, POINTER_FIELDS, SUBJECT_START, SUBJECT_END, OBJECT_START, OBJECT_END, source_byte_bucket};
pub use commitment::{CommitState,ENDPOINT_STATISTICS,COMMIT_STATISTICS};
pub use same_entity::{SameEntityLinker,SameEntityLinkerConfig,LinkMention,LinkBatch,LinkError,LinkTarget,LinkLoss,
    LinkedEntity,LinkedEntities,LINK_HOST_FEATURES,LINK_PROBABILITY,link_targets,link_groups};
pub use sparse_global_attention::{
    SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig, SparseGlobalAttentionInfo,
};
pub use state::{DenoiseSchedule, SoftState, StepOutput};
pub use state_circuit::{StateCircuit, StateCircuitConfig, StateReadout};
pub use training::{
    DenoiserTrainingConfig, GoldRelation, RelationTargets, TargetTensors, evidence_loss, relation_loss,
};
