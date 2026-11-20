//! Whole-source triplet diffusion and its single exact weighted joint circuit.
pub mod chain_circuit;
pub mod relation_domains;
mod chain_kernels;
mod chain_queries;
mod chain_partial;
#[cfg(test)]
mod chain_partial_tests;
#[cfg(test)]
mod chain_oracle;
#[cfg(test)]
mod chain_circuit_tests;
mod byte_contraction;
mod document_product;
#[cfg(test)]
mod document_product_tests;
mod circuit_byte_condition;
mod circuit_byte_aliases;
mod circuit_event_leaf;
mod circuit_leaf_domain;
mod circuit_domain;
mod circuit_log;
mod circuit_log_fused;
mod circuit_event_reduce;
mod circuit_indexed_message;
mod circuit_message;
mod circuit_logflow;
mod circuit_sample;
pub mod duplicate_fact;
pub mod factor_constraints;
pub mod field_state;
#[cfg(test)]
mod masked_bound_tests;
pub mod count_field;
pub mod count_node;
pub mod fact_inclusion;
pub mod graph;
mod graph_attention;
mod gpu_metadata;
pub mod gpu_sampling;
pub mod joint_circuit;
pub mod learned_output;
pub mod plan;
pub mod pointer;
pub mod read;
pub mod same_entity;
pub mod sparse_global_attention;
pub mod span_prior;
pub mod triplet;
pub mod triplet_head;
pub mod triplet_influence;

pub use duplicate_fact::{DuplicateFactDetector,DuplicateFactDetectorConfig,FactLocation,GoldTriple,DUPLICATE_GEOMETRY_FEATURES,duplicate_geometry,duplicate_targets,within_document_fact_pairs};
pub use graph::{GraphMixer,GraphMixerConfig};
pub use joint_circuit::{JointCircuit,JointCircuitConfig,EndpointTables,CircuitCall,CircuitEvidence,JointGoldEvents,CircuitSample,CircuitSamples,CIRCUIT_FIELDS};
pub use learned_output::{KnownBinaryTargets,LearnedOutputMlp,PreparedBinaryTargets,LEARNED_OUTPUT_CHUNK,LEARNED_OUTPUT_WIDTH,binary_bce,binary_output_logits,connected_components,output_row_bucket,output_row_logits,probability_entropy,symmetric_features};
pub use plan::{Entity,GoldRelation,PlanError,Slot,SlotPlan,SlotTensors,TokenSpan,query_axis_bucket};
pub use pointer::{PointerEndpoint,PointerHead,SourcePointerContext,SourcePointerDocument,SourceToken,POINTER_FIELDS,SUBJECT_START,SUBJECT_END,OBJECT_START,OBJECT_END,source_byte_bucket};
pub use same_entity::{SameEntityLinker,SameEntityLinkerConfig,LinkMention,LinkBatch,LinkError,LinkTarget,LinkLoss,LinkedEntity,LinkedEntities,LINK_HOST_FEATURES,LINK_PROBABILITY,link_targets,link_groups};
pub use sparse_global_attention::{SourceBank,SparseGlobalAttention1,SparseGlobalAttention2,SparseGlobalAttentionConfig,SparseGlobalAttentionInfo};
pub use triplet_head::{TripletDenoiser,TripletDenoiserConfig,TripletSourceCache,TripletStep,StepFeedback};
