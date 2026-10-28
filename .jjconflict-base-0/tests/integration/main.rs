//! One integration executable; former target names remain module-qualified filters.

#[path = "../common/mod.rs"]
mod common;
#[path = "../common/output.rs"]
mod output;
#[path = "../common/resume.rs"]
mod resume;
#[path = "../../src/test_support.rs"]
mod test_support;
mod document_fixtures;
mod native_bundle;

#[path = "../calibration_inference.rs"]
mod calibration_inference;
#[path = "../checkpoint_round_trip.rs"]
mod checkpoint_round_trip;
#[path = "../cli_end_to_end.rs"]
mod cli_end_to_end;
#[path = "../energy_batching.rs"]
mod energy_batching;
#[path = "../guidance.rs"]
mod guidance;
#[path = "../optimizer_config.rs"]
mod optimizer_config;
#[path = "../pointer_modes.rs"]
mod pointer_modes;
#[path = "../production_checkpoint.rs"]
mod production_checkpoint;
#[path = "../production_data.rs"]
mod production_data;
#[path = "../production_packing.rs"]
mod production_packing;
#[path = "../relation_conversion.rs"]
mod relation_conversion;
#[path = "../sampling_bucketing.rs"]
mod sampling_bucketing;
#[path = "../source_immutability.rs"]
mod source_immutability;
#[path = "../train_smoke.rs"]
mod train_smoke;
