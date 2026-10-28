//! Evaluation metrics.

pub mod calibration;
pub mod modes;
mod slot_diagnostics;
mod mention_bank;
pub mod boundaries;
pub mod comparison;
pub mod production_validation;
pub mod final_test;
#[cfg(test)]
pub(crate) mod gold_pair_trace;
