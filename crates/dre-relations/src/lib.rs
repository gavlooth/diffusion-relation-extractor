//! Whole-source triplet diffusion and its chain circuit.
pub mod chain_circuit;
pub mod count_features;
pub mod slot_born;
pub mod relation_domains;
pub mod failure;
mod chain_gated;
mod chain_kernels;
mod chain_log_product;
mod chain_likelihood;
#[cfg(test)]
mod chain_likelihood_tests;
mod chain_queries;
pub use chain_queries::coupled_revision;
mod chain_partial;
#[cfg(test)]
mod chain_partial_tests;
#[cfg(test)]
mod chain_oracle;
#[cfg(test)]
mod chain_circuit_tests;
#[cfg(test)]
mod chain_presence_tests;
mod cube_address;
mod document_product;
#[cfg(test)]
mod document_product_tests;
pub mod factor_constraints;
pub mod field_state;
pub mod graph;
#[cfg(test)]
mod gelu_gradient_tests;
mod graph_attention;
#[cfg(test)]
mod h162_test0;
pub mod learned_output;
pub mod plan;
pub mod pointer;
pub mod read;
pub mod same_entity;
pub mod sparse_global_attention;
pub(crate) mod span_band;
pub mod span_prior;
pub mod triplet;
pub mod triplet_head;

pub use graph::{GraphMixer,GraphMixerConfig};
pub use learned_output::{KnownBinaryTargets,LearnedOutputMlp,PreparedBinaryTargets,LEARNED_OUTPUT_CHUNK,LEARNED_OUTPUT_WIDTH,binary_bce,binary_output_logits,connected_components,output_row_bucket,output_row_logits,symmetric_features};
pub use plan::{Entity,GoldRelation,PlanError,Slot,SlotPlan,SlotTensors,TokenSpan,query_axis_bucket};
pub use pointer::{PointerEndpoint,PointerHead,SourcePointerContext,SourcePointerDocument,SourceToken,POINTER_FIELDS,SUBJECT_START,SUBJECT_END,OBJECT_START,OBJECT_END,source_byte_bucket};
pub use same_entity::{SameEntityLinker,SameEntityLinkerConfig,LinkMention,LinkBatch,LinkError,LinkTarget,LinkLoss,LinkedEntity,LinkedEntities,LINK_HOST_FEATURES,link_targets,link_groups};
pub use sparse_global_attention::{SourceBank,SparseGlobalAttention1,SparseGlobalAttention2,SparseGlobalAttentionConfig,SparseGlobalAttentionInfo};
pub use triplet_head::{TripletDenoiser,TripletDenoiserConfig,TripletSourceCache,TripletStep};
