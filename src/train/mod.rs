//! Production triplet training, deterministic input, packing and native checkpoint bundles.

pub mod checkpoint_bundle;
pub mod production_checkpoint;
pub mod production_data;
pub mod production_gradient;
pub mod triplet_import;
pub mod triplet_conversion;
pub mod radius24_conversion;
pub mod scorer_conversion;
pub mod gpu_pool_conversion;
pub mod production_loop;
pub mod production_memory;
pub mod production_packing;
pub mod production_recovery;
