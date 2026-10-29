//! Whole-source triplet diffusion and its single exact weighted joint circuit.
mod circuit_leaf;
mod circuit_log;
mod circuit_log_fused;
mod circuit_message;
pub mod duplicate_fact;
pub mod factor_constraints;
pub mod graph;
mod graph_attention;
pub mod joint_circuit;
pub mod learned_output;
pub mod plan;
pub mod pointer;
pub mod read;
pub mod same_entity;
pub mod sparse_global_attention;
pub mod triplet;
pub mod triplet_head;
pub mod triplet_influence;

pub use duplicate_fact::{DuplicateFactDetector,DuplicateFactDetectorConfig,FactLocation,GoldTriple,DUPLICATE_GEOMETRY_FEATURES,duplicate_fact_feature_width,duplicate_geometry,duplicate_targets,within_document_fact_pairs};
pub use graph::{GraphMixer,GraphMixerConfig};
pub use joint_circuit::{JointCircuit,JointCircuitConfig,EndpointTables,CircuitCall,CircuitEvidence,JointGoldEvents,CircuitSample,CircuitSamples,CIRCUIT_FIELDS};
pub use learned_output::{BinaryLoss,KnownBinaryTargets,LearnedOutputMlp,PreparedBinaryTargets,LEARNED_OUTPUT_CHUNK,LEARNED_OUTPUT_WIDTH,binary_bce,binary_bce_soft_f1,binary_output_logits,connected_components,output_row_bucket,output_row_logits,probability_entropy,symmetric_features};
pub use plan::{DocumentEntities,Entity,GoldRelation,PlanError,Slot,SlotPlan,SlotTensors,TokenSpan,query_axis_bucket};
pub use pointer::{PointerEndpoint,PointerHead,SourcePointerContext,SourcePointerDocument,SourceToken,POINTER_FIELDS,SUBJECT_START,SUBJECT_END,OBJECT_START,OBJECT_END,source_byte_bucket};
pub use same_entity::{SameEntityLinker,SameEntityLinkerConfig,LinkMention,LinkBatch,LinkError,LinkTarget,LinkLoss,LinkedEntity,LinkedEntities,LINK_HOST_FEATURES,LINK_PROBABILITY,link_targets,link_groups};
pub use sparse_global_attention::{SourceBank,SparseGlobalAttention1,SparseGlobalAttention2,SparseGlobalAttentionConfig,SparseGlobalAttentionInfo};
pub use triplet_head::{TripletDenoiser,TripletDenoiserConfig,TripletSourceCache,TripletEpisode,TripletRound,RoundFeedback};
