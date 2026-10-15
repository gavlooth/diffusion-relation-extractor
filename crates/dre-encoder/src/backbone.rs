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
//!
//! Padding is selected away before every oHC read/readout and before writing operator branches.
//! This is a forward and adjoint contract: arithmetic `NaN * 0` masking after a projection is too late.

use burn::prelude::*;
use dre_attention::{LocalAttention, LocalAttentionConfig, LocalGlobalRelayAttention, LocalGlobalRelayAttentionConfig};
use dre_core::BatchLayout;
use dre_gdn2::{Gdn2Bidirectional, Gdn2BidirectionalConfig};
use dre_lngram::{Lngram, LngramConfig};
use dre_ohc::{OhcReadout, OhcReadoutConfig, OhcStage, OhcStageConfig, RelayStreamInit, RelayStreamInitConfig};
use dre_wavelet::{WaveletDyn, WaveletDynConfig};

use crate::encoder::EncoderConfigError;
use crate::schedule::{OperatorKind, STAGE_COUNT, Schedule, spec_schedule};
use crate::swiglu::{SwiGluStage, SwiGluStageConfig};

/// Stage after which `H_early` is read out (spec §4, §13 `cache_early_bank_at_stage`).
pub const EARLY_BANK_STAGE: usize = 5;
/// Stage after which `H_final` is read out (spec §4, §13 `cache_final_bank_at_stage`).
pub const FINAL_BANK_STAGE: usize = STAGE_COUNT;

/// Source padding is excluded before oHC normalization and trainable mixing.
fn mask_source_streams(streams: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
    let shape = streams.dims();
    streams.mask_fill(layout.valid.clone().equal_elem(0.0).unsqueeze_dim::<4>(3).expand(shape), 0.0)
}

fn mask_source_work(work: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
    let shape = work.dims();
    work.mask_fill(layout.valid.clone().equal_elem(0.0).expand(shape), 0.0)
}

/// Inactive relay documents have no trainable contribution, including learned initialization offsets.
pub(crate) fn mask_relay_streams(streams: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
    assert_eq!(streams.dims()[0], layout.host.document_capacity());
    if layout.host.document_count() == layout.host.document_capacity() { return streams; }
    let shape = streams.dims();
    streams.mask_fill(layout.document_valid.clone().equal_elem(0.0).unsqueeze_dim::<4>(3).expand(shape), 0.0)
}

#[derive(Config, Debug)]
pub struct Backbone15Config {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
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
    /// Hybrid local/global-relay operator used at stages 6 and 11.
    #[config(default = "LocalGlobalRelayAttentionConfig::new()")]
    pub relay_attention: LocalGlobalRelayAttentionConfig,
    /// Learned per-document relay sidecar initialization.
    #[config(default = "RelayStreamInitConfig::new()")]
    pub relay_init: RelayStreamInitConfig,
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
        if self.relay_init.relay_slots != 16 {
            return Err(EncoderConfigError::RelaySlots(self.relay_init.relay_slots));
        }
        if self.relay_attention.radius != 128 {
            return Err(EncoderConfigError::RelayRadius(self.relay_attention.radius));
        }
        let widths = [
            ("backbone.ohc", self.ohc.d_model),
            ("backbone.readout", self.readout.d_model),
            ("backbone.local_attention", self.local_attention.d),
            ("backbone.local_attention heads × head_dim", self.local_attention.heads * self.local_attention.head_dim),
            ("backbone.relay_attention", self.relay_attention.d),
            ("backbone.relay_attention heads × head_dim", self.relay_attention.heads * self.relay_attention.head_dim),
            ("backbone.wavelet", self.wavelet.d_model),
            ("backbone.lngram", self.lngram.d_model),
            ("backbone.gdn2", self.gdn2.d_model),
            ("backbone.swiglu", self.swiglu.d_model),
        ];
        check_widths(&widths, self.d_model)?;
        check_widths(&[("backbone.relay_init", self.relay_init.d_model)], self.d_model)?;
        Ok(schedule)
    }

    pub fn init(&self, device: &Device) -> Result<Backbone15, EncoderConfigError> {
        let schedule = self.validate()?;
        let stages = schedule
            .kinds()
            .iter()
            .map(|&kind| BackboneStage {
                // These standalone mixed candidates failed their original f64 gates.
                // Keep their FP32 paths without downgrading the passing operators.
                ohc: self.ohc.clone().with_precision(dre_core::Precision::Fp32).init(device),
                operator: match kind {
                    OperatorKind::LocalAttention => StageOperator::LocalAttention(self.local_attention.clone().with_precision(self.precision).init(device)),
                    OperatorKind::LocalGlobalRelaySparse => StageOperator::LocalGlobalRelaySparse(self.relay_attention.clone().with_precision(self.precision).init(device)),
                    OperatorKind::Wavelet => StageOperator::Wavelet(self.wavelet.clone().with_precision(dre_core::Precision::Fp32).init(device)),
                    OperatorKind::Lngram => StageOperator::Lngram(self.lngram.clone().with_precision(self.precision).init(device)),
                    OperatorKind::Gdn2 => StageOperator::Gdn2(self.gdn2.clone().with_precision(dre_core::Precision::Fp32).init(device)),
                    OperatorKind::SwiGlu => StageOperator::SwiGlu(self.swiglu.clone().with_precision(self.precision).init(device)),
                },
            })
            .collect();
        Ok(Backbone15 {
            stages,
            relay_init: self.relay_init.clone().with_precision(self.precision).init(device),
            early_readout: self.readout.clone().with_precision(dre_core::Precision::Fp32).init(device),
            final_readout: self.readout.clone().with_precision(dre_core::Precision::Fp32).init(device),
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
    LocalGlobalRelaySparse(LocalGlobalRelayAttention),
    Wavelet(WaveletDyn),
    Lngram(Lngram),
    Gdn2(Gdn2Bidirectional),
    SwiGlu(SwiGluStage),
}

impl StageOperator {
    pub fn kind(&self) -> OperatorKind {
        match self {
            StageOperator::LocalAttention(_) => OperatorKind::LocalAttention,
            StageOperator::LocalGlobalRelaySparse(_) => OperatorKind::LocalGlobalRelaySparse,
            StageOperator::Wavelet(_) => OperatorKind::Wavelet,
            StageOperator::Lngram(_) => OperatorKind::Lngram,
            StageOperator::Gdn2(_) => OperatorKind::Gdn2,
            StageOperator::SwiGlu(_) => OperatorKind::SwiGlu,
        }
    }

    pub(crate) fn forward(&self, u: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        match self {
            StageOperator::LocalAttention(operator) => operator.forward(u, layout),
            StageOperator::LocalGlobalRelaySparse(_) => panic!("hybrid attention requires the relay sidecar"),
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
    fn forward(&self, streams: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
        let streams = mask_source_streams(streams, layout);
        let output = self.ohc.forward(streams, |u| mask_source_work(self.operator.forward(u, layout), layout));
        mask_source_streams(output, layout)
    }

    /// `[B,T,4,d]` plus `[documents,16,4,d]`; non-hybrid stages pass relays through by identity.
    pub fn forward_with_relays(
        &self,
        streams: Tensor<4>,
        relays: Tensor<4>,
        layout: &BatchLayout,
    ) -> (Tensor<4>, Tensor<4>) {
        let relays = mask_relay_streams(relays, layout);
        match &self.operator {
            StageOperator::LocalGlobalRelaySparse(operator) => {
                let source_read = self.ohc.read(mask_source_streams(streams, layout));
                let relay_read = self.ohc.read(relays);
                let (source_result, relay_result) =
                    operator.forward(source_read.work.clone(), relay_read.work.clone(), layout);
                let source_result = mask_source_work(source_result, layout);
                let relay_shape = relay_result.dims();
                let relay_result = relay_result.mask_fill(
                    layout.document_valid.clone().equal_elem(0.0).expand(relay_shape), 0.0,
                );
                (
                    mask_source_streams(self.ohc.write(source_read, source_result), layout),
                    mask_relay_streams(self.ohc.write(relay_read, relay_result), layout),
                )
            }
            _ => (self.forward(streams, layout), relays),
        }
    }
}

/// The two banks, each `[B, T, d]`, exactly 0 at padded positions.
#[derive(Debug, Clone)]
pub struct BackboneOutput {
    /// Readout after stage 5.
    pub h_early: Tensor<3>,
    /// Readout after stage 15.
    pub h_final: Tensor<3>,
    /// Persistent relay streams after stage 15 `[documents,16,4,d]`.
    pub relays_final: Tensor<4>,
}

#[derive(Module, Debug)]
pub struct Backbone15 {
    /// Stage `l` (1-based, as in spec §2) is `stages[l - 1]`.
    pub stages: Vec<BackboneStage>,
    pub early_readout: OhcReadout,
    pub final_readout: OhcReadout,
    /// Learned relay initialization, broadcast independently to each document.
    pub relay_init: RelayStreamInit,
}

impl Backbone15 {
    /// Operator kind of every stage, in order.
    pub fn schedule(&self) -> Vec<OperatorKind> {
        self.stages.iter().map(|stage| stage.operator.kind()).collect()
    }

    pub fn forward(&self, streams: Tensor<4>, layout: &BatchLayout) -> BackboneOutput {
        self.forward_observed(streams, layout, |_, _| {})
    }

    /// Runs the backbone with the trainable relay sidecar initialized once per document.
    pub fn forward_observed(
        &self,
        streams: Tensor<4>,
        layout: &BatchLayout,
        observe: impl FnMut(usize, &Tensor<4>),
    ) -> BackboneOutput {
        let documents = layout.host.document_capacity();
        let relays = self.relay_init.forward(documents);
        self.forward_observed_with_relays(streams, relays, layout, observe)
    }

    /// Runs the backbone with an existing relay state that persists across calls.
    pub fn forward_observed_with_relays(
        &self,
        mut streams: Tensor<4>,
        mut relays: Tensor<4>,
        layout: &BatchLayout,
        mut observe: impl FnMut(usize, &Tensor<4>),
    ) -> BackboneOutput {
        relays = mask_relay_streams(relays, layout);
        let mut h_early = None;
        for (index, stage) in self.stages.iter().enumerate() {
            (streams, relays) = stage.forward_with_relays(streams, relays, layout);
            let number = index + 1;
            observe(number, &streams);
            if number == EARLY_BANK_STAGE {
                h_early = Some(mask_source_work(
                    self.early_readout.readout(mask_source_streams(streams.clone(), layout)), layout,
                ));
            }
        }
        assert_eq!(self.stages.len(), FINAL_BANK_STAGE, "the backbone has {FINAL_BANK_STAGE} stages");
        BackboneOutput {
            h_early: h_early.expect("the early bank stage is inside the backbone"),
            h_final: mask_source_work(
                self.final_readout.readout(mask_source_streams(streams, layout)), layout,
            ),
            relays_final: relays,
        }
    }
}
