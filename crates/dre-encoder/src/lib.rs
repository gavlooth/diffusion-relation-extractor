//! Document encoder: factorized embedding, four-stream oHC backbone of 15 stages, early and final banks.
//!
//! ```text
//! input_ids [B,T] (read only)
//!   -> FactorizedEmbedding  [V,256] lookup, 256->512 projection        (spec §1.2)
//!   -> StreamInit           [B,T,4,512]                                (spec §1.2, dre-ohc)
//!   -> Backbone15           [L,W,N,D,F]x3, each stage oHC read -> operator -> oHC write   (spec §2, §2.1)
//!        after stage 5:  OhcReadout -> H_early [B,T,512]               (spec §4)
//!        after stage 15: OhcReadout -> H_final [B,T,512]
//! ```
//!
//! Operators: `L` local attention (spec §3.1, `dre-attention`), `W` dynamic undecimated wavelet (§3.2,
//! `dre-wavelet`), `N` Lngram (§3.3, `dre-lngram`), `D` bidirectional GDN-2 (§3.4, `dre-gdn2`), `F` SwiGLU
//! (§3.5, [`SwiGluStage`]). The only feed-forward networks are the three `F` stages; no hidden FFN follows any
//! other stage. Every operator keeps documents of a packed row separate and returns exactly 0 at padding.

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
