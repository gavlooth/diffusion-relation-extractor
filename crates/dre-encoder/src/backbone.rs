//! 15-stage four-stream backbone (spec §2, §2.1, §4).
//!
//! Every stage is one oHC read, one operator and one oHC write (`dre_ohc::OhcStage`):
//!
//! ```text
//! u    = Σ_s a_s RMSNorm(X_s)        [B,T,512]
//! f    = F_l(u)                      [B,T,512]   F_l = the stage operator, documents kept separate
//! X'   = Q X + γ b fᵀ                [B,T,4,512]
//! ```
//!
//! The early bank is read out after stage 5, the final bank after stage 15, each by its own `OhcReadout`.

use burn::prelude::*;
use dre_attention::{LocalAttention, LocalAttentionConfig};
use dre_core::BatchLayout;
use dre_gdn2::{Gdn2Bidirectional, Gdn2BidirectionalConfig};
use dre_lngram::{Lngram, LngramConfig};
use dre_ohc::{OhcReadout, OhcReadoutConfig, OhcStage, OhcStageConfig};
use dre_wavelet::{WaveletDyn, WaveletDynConfig};

use crate::encoder::EncoderConfigError;
use crate::schedule::{OperatorKind, STAGE_COUNT, Schedule, spec_schedule};
use crate::swiglu::{SwiGluStage, SwiGluStageConfig};

/// Stage after which `H_early` is read out (spec §4, §13 `cache_early_bank_at_stage`).
pub const EARLY_BANK_STAGE: usize = 5;
/// Stage after which `H_final` is read out (spec §4, §13 `cache_final_bank_at_stage`).
pub const FINAL_BANK_STAGE: usize = STAGE_COUNT;

#[derive(Config, Debug)]
pub struct Backbone15Config {
    /// Width `d` of every stream, operator and bank.
    #[config(default = 512)]
    pub d_model: usize,
    /// Operator of each stage; must pass [`Schedule::new`].
    #[config(default = "spec_schedule()")]
    pub schedule: Vec<OperatorKind>,
    /// oHC read/write wrapper, one independent instance per stage.
    #[config(default = "OhcStageConfig::new()")]
    pub ohc: OhcStageConfig,
    /// Bank readout, one independent instance per bank.
    #[config(default = "OhcReadoutConfig::new()")]
    pub readout: OhcReadoutConfig,
    #[config(default = "LocalAttentionConfig::new()")]
    pub local_attention: LocalAttentionConfig,
    #[config(default = "WaveletDynConfig::new()")]
    pub wavelet: WaveletDynConfig,
    #[config(default = "LngramConfig::new()")]
    pub lngram: LngramConfig,
    #[config(default = "Gdn2BidirectionalConfig::new()")]
    pub gdn2: Gdn2BidirectionalConfig,
    #[config(default = "SwiGluStageConfig::new()")]
    pub swiglu: SwiGluStageConfig,
}

impl Backbone15Config {
    /// Checks the schedule and that every component has width `d_model`.
    pub fn validate(&self) -> Result<Schedule, EncoderConfigError> {
        let schedule = Schedule::new(&self.schedule).map_err(EncoderConfigError::Schedule)?;
        let widths = [
            ("backbone.ohc", self.ohc.d_model),
            ("backbone.readout", self.readout.d_model),
            ("backbone.local_attention", self.local_attention.d),
            (
                "backbone.local_attention heads × head_dim",
                self.local_attention.heads * self.local_attention.head_dim,
            ),
            ("backbone.wavelet", self.wavelet.d_model),
            ("backbone.lngram", self.lngram.d_model),
            ("backbone.gdn2", self.gdn2.d_model),
            ("backbone.swiglu", self.swiglu.d_model),
        ];
        check_widths(&widths, self.d_model)?;
        Ok(schedule)
    }

    pub fn init(&self, device: &Device) -> Result<Backbone15, EncoderConfigError> {
        let schedule = self.validate()?;
        let stages = schedule
            .kinds()
            .iter()
            .map(|&kind| BackboneStage {
                ohc: self.ohc.init(device),
                operator: match kind {
                    OperatorKind::LocalAttention => StageOperator::LocalAttention(self.local_attention.init(device)),
                    OperatorKind::Wavelet => StageOperator::Wavelet(self.wavelet.init(device)),
                    OperatorKind::Lngram => StageOperator::Lngram(self.lngram.init(device)),
                    OperatorKind::Gdn2 => StageOperator::Gdn2(self.gdn2.init(device)),
                    OperatorKind::SwiGlu => StageOperator::SwiGlu(self.swiglu.init(device)),
                },
            })
            .collect();
        Ok(Backbone15 {
            stages,
            early_readout: self.readout.init(device),
            final_readout: self.readout.init(device),
        })
    }
}

pub(crate) fn check_widths(widths: &[(&'static str, usize)], d_model: usize) -> Result<(), EncoderConfigError> {
    match widths.iter().find(|(_, width)| *width != d_model) {
        Some(&(component, width)) => Err(EncoderConfigError::Width { component, width, d_model }),
        None => Ok(()),
    }
}

/// The operator `F_l` of one stage.
#[derive(Module, Debug)]
pub enum StageOperator {
    LocalAttention(LocalAttention),
    Wavelet(WaveletDyn),
    Lngram(Lngram),
    Gdn2(Gdn2Bidirectional),
    SwiGlu(SwiGluStage),
}

impl StageOperator {
    pub fn kind(&self) -> OperatorKind {
        match self {
            StageOperator::LocalAttention(_) => OperatorKind::LocalAttention,
            StageOperator::Wavelet(_) => OperatorKind::Wavelet,
            StageOperator::Lngram(_) => OperatorKind::Lngram,
            StageOperator::Gdn2(_) => OperatorKind::Gdn2,
            StageOperator::SwiGlu(_) => OperatorKind::SwiGlu,
        }
    }

    /// `[B, T, d] → [B, T, d]`; documents stay separate and padded outputs are exactly 0.
    pub fn forward(&self, u: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        match self {
            StageOperator::LocalAttention(operator) => operator.forward(u, layout),
            StageOperator::Wavelet(operator) => operator.forward(u, layout),
            StageOperator::Lngram(operator) => operator.forward(u, layout),
            StageOperator::Gdn2(operator) => operator.forward(u, layout),
            StageOperator::SwiGlu(operator) => operator.forward(u, layout),
        }
    }
}

/// One stage: oHC read → operator → oHC write.
#[derive(Module, Debug)]
pub struct BackboneStage {
    pub ohc: OhcStage,
    pub operator: StageOperator,
}

impl BackboneStage {
    /// `[B, T, 4, d] → [B, T, 4, d]`.
    pub fn forward(&self, streams: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
        self.ohc.forward(streams, |u| self.operator.forward(u, layout))
    }
}

/// The two banks, each `[B, T, d]`, exactly 0 at padded positions.
#[derive(Debug, Clone)]
pub struct BackboneOutput {
    /// Readout after stage 5.
    pub h_early: Tensor<3>,
    /// Readout after stage 15.
    pub h_final: Tensor<3>,
}

#[derive(Module, Debug)]
pub struct Backbone15 {
    /// Stage `l` (1-based, as in spec §2) is `stages[l - 1]`.
    pub stages: Vec<BackboneStage>,
    pub early_readout: OhcReadout,
    pub final_readout: OhcReadout,
}

impl Backbone15 {
    /// Operator kind of every stage, in order.
    pub fn schedule(&self) -> Vec<OperatorKind> {
        self.stages.iter().map(|stage| stage.operator.kind()).collect()
    }

    pub fn forward(&self, streams: Tensor<4>, layout: &BatchLayout) -> BackboneOutput {
        self.forward_observed(streams, layout, |_, _| {})
    }

    /// [`forward`](Self::forward) that also passes the streams after each stage `l = 1..=15` to `observe`.
    pub fn forward_observed(
        &self,
        mut streams: Tensor<4>,
        layout: &BatchLayout,
        mut observe: impl FnMut(usize, &Tensor<4>),
    ) -> BackboneOutput {
        let mut h_early = None;
        for (index, stage) in self.stages.iter().enumerate() {
            streams = stage.forward(streams, layout);
            let number = index + 1;
            observe(number, &streams);
            if number == EARLY_BANK_STAGE {
                h_early = Some(self.early_readout.readout(streams.clone()));
            }
        }
        assert_eq!(self.stages.len(), FINAL_BANK_STAGE, "the backbone has {FINAL_BANK_STAGE} stages");
        BackboneOutput {
            h_early: h_early.expect("the early bank stage is inside the backbone"),
            h_final: self.final_readout.readout(streams),
        }
    }
}
