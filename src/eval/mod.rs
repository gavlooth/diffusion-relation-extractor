//! Evaluation metrics.

pub mod metrics_language_slices;
pub mod modes;
mod diffusion;
mod slot_diagnostics;
mod loss_stages;
pub mod boundaries;
pub mod comparison;
pub mod production_validation;
pub mod count_score;
pub mod final_test;
#[cfg(all(test,feature="cuda"))]
mod integration_suite;
