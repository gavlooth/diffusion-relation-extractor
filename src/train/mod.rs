//! Training: production streaming data, synthetic regression data, sampling/batches, resumable loops and bundles.

pub mod batch;
pub mod checkpoint_bundle;
pub mod multilingual_sampling;
pub mod synthetic;
pub mod training_loop;
pub mod production_checkpoint;
pub mod production_data;
pub mod production_import;
pub mod triplet_import;
pub mod production_loop;
pub mod production_memory;
pub mod production_packing;
pub mod production_recovery;
