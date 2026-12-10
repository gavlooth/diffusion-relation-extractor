//! Full document encoder: embedding → stream init → [`Backbone15`] → `H_early`, `H_final` (spec §1.2, §2, §4).

use std::fmt;

use burn::prelude::*;
use dre_core::BatchLayout;
use dre_ohc::{StreamInit, StreamInitConfig};

use crate::backbone::{Backbone15, Backbone15Config, check_widths};
use crate::embedding::{FactorizedEmbedding, FactorizedEmbeddingConfig};
use crate::schedule::{OperatorKind, Schedule, ScheduleError};

/// Current-width encoder construction. The extractor uses explicit A5; the A4 builder supports `grow_a4`.
#[derive(Config, Debug)]
pub struct EncoderConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    /// Longest document the encoder accepts (spec §13 `text.max_tokens`; longer inputs are split into windows
    /// before the encoder, PLAN D5).
    #[config(default = 4096)]
    pub max_tokens: usize,
    #[config(default = "FactorizedEmbeddingConfig::new()")]
    pub embedding: FactorizedEmbeddingConfig,
    #[config(default = "StreamInitConfig::new()")]
    pub stream_init: StreamInitConfig,
    #[config(default = "Backbone15Config::new()")]
    pub backbone: Backbone15Config,
}

/// Reason an [`EncoderConfig`] is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncoderConfigError {
    Schedule(ScheduleError),
    /// A component's width differs from `backbone.d_model`.
    Width { component: &'static str, width: usize, d_model: usize },
    /// Relay attention has a different number of slots than the corrected architecture.
    RelaySlots(usize),
    /// A5 records cannot use the legacy shared A4 operator settings.
    MissingBlockConfigs,
    BlockConfigCount { actual: usize, expected: usize },
    BlockKind { block: usize, actual: OperatorKind, expected: OperatorKind },
    BlockDimension { block: usize, field: &'static str, actual: usize, expected: usize },
    /// Explicit growth accepts only a matching 15-block A4 source.
    GrowthSource,
    GrowthParameter { path: String },
}

impl fmt::Display for EncoderConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncoderConfigError::Schedule(error) => error.fmt(f),
            EncoderConfigError::Width { component, width, d_model } => {
                write!(f, "{component} has width {width}, but backbone.d_model is {d_model}")
            }
            EncoderConfigError::RelaySlots(slots) => write!(f, "relay initialization has {slots} slots; exactly 16 are required"),
            Self::MissingBlockConfigs => write!(f, "A5 requires explicit per-block operator configs"),
            Self::BlockConfigCount { actual, expected } => write!(f, "{actual} operator configs; expected {expected}"),
            Self::BlockKind { block, actual, expected } => write!(f, "block {} is {actual:?}; expected {expected:?}", block + 1),
            Self::BlockDimension { block, field, actual, expected } => write!(f, "block {} {field} is {actual}; expected {expected}", block + 1),
            Self::GrowthSource => write!(f, "encoder growth requires a matching 15-block A4 source"),
            Self::GrowthParameter { path } => write!(f, "A4 encoder parameter does not match its config: {path}"),
        }
    }
}

impl std::error::Error for EncoderConfigError {}

impl EncoderConfig {
    /// Checks the schedule and that every component has width `backbone.d_model`.
    pub fn validate(&self) -> Result<Schedule, EncoderConfigError> {
        let schedule = self.backbone.validate()?;
        check_widths(
            &[("embedding", self.embedding.d_model), ("stream_init", self.stream_init.d_model)],
            self.backbone.d_model,
        )?;
        Ok(schedule)
    }

    pub fn init(&self, device: &Device) -> Result<Encoder, EncoderConfigError> {
        self.validate()?;
        Ok(Encoder {
            embedding: self.embedding.clone().with_precision(self.precision).init(device),
            stream_init: self.stream_init.clone().with_precision(self.precision).init(device),
            backbone: self.backbone.clone().with_precision(self.precision).init(device)?,
            max_tokens: self.max_tokens,
        })
    }

    /// Creates the explicit A5 configuration; ordinary A4 config loading never calls this.
    pub fn grow_a4(&self) -> Result<Self, EncoderConfigError> {
        self.validate()?;
        Ok(self.clone().with_backbone(self.backbone.grow_a4()?))
    }
}

/// Source banks plus the persistent global relay stream sidecar.
/// `Encoder::forward` emits raw 640-wide banks; the extractor maps both banks to its 512-wide head interface.
#[derive(Debug, Clone)]
pub struct EncoderOutput {
    /// oHC readout after stage5 (raw encoder width, or mapped head width at the extractor boundary).
    pub h_early: Tensor<3>,
    /// oHC readout after the final block, with the same bank-width convention as `h_early`.
    pub h_final: Tensor<3>,
    /// Relay sidecar after the final block `[documents,16,4,d]`.
    pub relays_final: Tensor<4>,
}

#[derive(Module, Debug)]
pub struct Encoder {
    pub embedding: FactorizedEmbedding,
    pub stream_init: StreamInit,
    pub backbone: Backbone15,
    pub max_tokens: usize,
}

impl Encoder {
    /// Encodes a batch whose documents are described by `layout`.
    ///
    /// `input_ids` (`[B, T]`) is borrowed and never modified (spec §0.1, §6.6): the encoder only reads it through
    /// the embedding lookup. Ids at padded positions are ignored. Inactive features/streams are selected
    /// away before trainable operations, so padding cannot contaminate real-position gradients even when
    /// its lookup values are non-finite. Every document must have at most `max_tokens` positions.
    pub fn forward(&self, input_ids: &Tensor<2, Int>, layout: &BatchLayout) -> EncoderOutput {
        self.forward_observed(input_ids, layout, |_, _| {})
    }

    /// [`forward`](Self::forward) that also passes the streams `[B, T, 4, d]` to `observe`: index 0 is the stream
    /// initialization, index `l` the result of backbone stage `l`.
    pub fn forward_observed(
        &self,
        input_ids: &Tensor<2, Int>,
        layout: &BatchLayout,
        mut observe: impl FnMut(usize, &Tensor<4>),
    ) -> EncoderOutput {
        let longest = layout.host.documents_per_row().iter().flatten().copied().max().unwrap_or(0);
        assert!(
            longest <= self.max_tokens,
            "a document has {longest} tokens; the encoder accepts at most {}",
            self.max_tokens
        );
        let streams = self.stream_init.forward(self.embedding.forward(input_ids, layout), layout);
        observe(0, &streams);
        let banks = self.backbone.forward_observed(streams, layout, observe);
        EncoderOutput { h_early: banks.h_early, h_final: banks.h_final, relays_final: banks.relays_final }
    }
}
