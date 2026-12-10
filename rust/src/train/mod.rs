//! Production triplet training, deterministic input, packing and native checkpoint bundles.

pub mod checkpoint_bundle;
pub mod production_checkpoint;
pub mod production_data;
pub mod production_hardest;
pub mod production_circuit_optimizer;
pub mod production_gradient;
pub mod dataset_label_conversion;
pub mod checkpoint_conversion;
pub mod fit_documents;
pub mod keep_fit;
mod keep_attribution;
pub mod production_loop;
pub mod production_memory;
pub mod production_packing;
pub mod production_recovery;
