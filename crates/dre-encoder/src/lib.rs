//! Document encoder: 15-stage oHC backbone, persistent document relay sidecar and source-only early/final banks.
//!
//! ```text
//! input_ids [B,T] (read only)
//!   -> FactorizedEmbedding  [V,256] lookup, 256->512 projection
//!   -> StreamInit           [B,T,4,512]
//!   -> Backbone15           [L,W,N,D,F,H,W,N,D,F,H,W,N,D,F]
//!        -> RelayStreamInit [documents,16,4,512] (one relay bank per document)
//!        H stages 6 and 11 read/write both stream banks through oHC;
//!        other stages leave relay state unchanged
//!        after stage 5:  H_early [B,T,512]
//!        after stage 15: H_final [B,T,512], relays_final [documents,16,4,512]
//! ```
//!
//! Operators: `L` local attention, `H` local + global relay sparse attention, `W` dynamic wavelet,
//! `N` Lngram, `D` bidirectional GDN-2 and `F` SwiGLU. The three `F` stages are the only FFNs. Attention
//! and relay keys remain isolated by document, including documents packed into the same row.

mod backbone;
mod embedding;
mod encoder;
mod parameters;
mod schedule;
mod swiglu;

pub use backbone::{
    Backbone15, Backbone15Config, BackboneOutput, BackboneStage, EARLY_BANK_STAGE, FINAL_BANK_STAGE,
    StageOperator,
};
pub use embedding::{FactorizedEmbedding, FactorizedEmbeddingConfig};
pub use encoder::{Encoder, EncoderConfig, EncoderConfigError, EncoderOutput};
pub use parameters::{ParameterCounts, ParameterShape, StageParameterCount, module_count, parameter_shapes};
pub use schedule::{OperatorKind, STAGE_COUNT, Schedule, ScheduleError, spec_schedule};
pub use swiglu::{SwiGluStage, SwiGluStageConfig};

#[cfg(test)]
mod tests;
