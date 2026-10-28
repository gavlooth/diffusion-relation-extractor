//! Document encoder: A4/A5 oHC backbones, persistent relays and source-only early/final banks.
//!
//! ```text
//! input_ids [B,T] (read only)
//!   -> FactorizedEmbedding  [V,256] lookup, 256->512 projection
//!   -> StreamInit           [B,T,4,512]
//!   -> Backbone15           A4: 15 blocks; explicit A5 import: 20 spread blocks
//!        -> RelayStreamInit [documents,16,4,512] (one relay bank per document)
//!        H blocks read/write both stream banks through oHC;
//!        other blocks leave relay state unchanged
//!        after block 5: H_early [B,T,512]
//!        after the last block: H_final [B,T,512], relays_final [documents,16,4,512]
//! ```
//!
//! Operators: `L` local attention, `H` local + global relay sparse attention, `W` dynamic wavelet,
//! `N` Lngram, `K` bidirectional KronLSTM + HOLA and `F` standalone SwiGLU. Attention
//! and relay keys remain isolated by document, including documents packed into the same row.

mod backbone;
mod embedding;
mod encoder;
mod parameters;
mod growth;
mod schedule;
mod swiglu;

pub use backbone::{
    Backbone15, Backbone15Config, BackboneOutput, BackboneStage, EARLY_BANK_STAGE, FINAL_BANK_STAGE,
    BlockOperatorConfig, StageOperator,
};
pub use embedding::{FactorizedEmbedding, FactorizedEmbeddingConfig};
pub use encoder::{Encoder, EncoderConfig, EncoderConfigError, EncoderOutput};
pub use growth::{EncoderGrowth, NewEncoderParameter, ParameterRemap, a4_to_a5_parameter_path};
pub use parameters::{ParameterCounts, ParameterShape, StageParameterCount, module_count, parameter_shapes};
pub use schedule::{A4_TO_A5_BLOCKS, A5_BLOCK_COUNT, A5_NEW_BLOCKS, OperatorKind, STAGE_COUNT, Schedule, ScheduleError, a5_schedule, spec_schedule};
pub use swiglu::{SwiGluStage, SwiGluStageConfig};

#[cfg(test)]
mod tests;
