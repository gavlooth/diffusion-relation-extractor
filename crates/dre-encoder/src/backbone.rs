//! Four-stream backbone with strict A4 (15-block) and A5 (20-block) configurations.
//!
//! Every stage is one oHC read, one operator and one oHC write (`dre_ohc::OhcStage`):
//!
//! ```text
//! u    = Σ_s a_s RMSNorm(X_s)        [B,T,640]
//! f    = F_l(u)                      [B,T,640]   F_l = the stage operator, documents kept separate
//! X'   = Q X + γ b fᵀ                [B,T,4,640]
//! ```
//!
//! The early bank is read out after block 5, and the final bank after the last block.
//! The last A5 hybrid adds its relay update to the incoming sidecar, which the head reads directly.
//!
//! Padding is selected away before every oHC read/readout and before writing operator branches.
//! This is a forward and adjoint contract: arithmetic `NaN * 0` masking after a projection is too late.

use burn::module::{ModuleMapper, Param};
use burn::prelude::*;
use dre_attention::{LocalAttention, LocalAttentionConfig, LocalGlobalRelayAttention, LocalGlobalRelayAttentionConfig};
use dre_core::BatchLayout;
use dre_kron_hola::{BidirKronHola, BidirKronHolaConfig};
use dre_lngram::{Lngram, LngramConfig};
use dre_ohc::{OhcReadout, OhcReadoutConfig, OhcStage, OhcStageConfig, RelayStreamInit, RelayStreamInitConfig};
use dre_wavelet::{WaveletDyn, WaveletDynConfig};

use crate::encoder::EncoderConfigError;
use crate::schedule::{A5_BLOCK_COUNT, A5_FINAL_RELAY_BLOCK, A4_TO_A5_BLOCKS, OperatorKind, STAGE_COUNT, Schedule, a5_schedule, spec_schedule};
use crate::swiglu::{SwiGluStage, SwiGluStageConfig};

/// Stage after which `H_early` is read out (spec §4, §13 `cache_early_bank_at_stage`).
pub const EARLY_BANK_STAGE: usize = 5;
/// A4 final-bank block. A5 uses its last block (20) with the same readout parameters.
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

/// Serialized dimensions and settings for one operator, in schedule order.
#[derive(Config, Debug)]
pub enum BlockOperatorConfig {
    LocalAttention(LocalAttentionConfig),
    LocalGlobalRelaySparse(LocalGlobalRelayAttentionConfig),
    Wavelet(WaveletDynConfig),
    Lngram(LngramConfig),
    KronHolaBidir(BidirKronHolaConfig),
    SwiGlu(SwiGluStageConfig),
}

impl BlockOperatorConfig {
    pub fn kind(&self) -> OperatorKind {
        match self {
            Self::LocalAttention(_) => OperatorKind::LocalAttention,
            Self::LocalGlobalRelaySparse(_) => OperatorKind::LocalGlobalRelaySparse,
            Self::Wavelet(_) => OperatorKind::Wavelet,
            Self::Lngram(_) => OperatorKind::Lngram,
            Self::KronHolaBidir(_) => OperatorKind::KronHola,
            Self::SwiGlu(_) => OperatorKind::SwiGlu,
        }
    }

    fn validate(&self, block: usize, a5: bool) -> Result<(), EncoderConfigError> {
        let dimension = |field, actual, expected| {
            if actual == expected { Ok(()) }
            else { Err(EncoderConfigError::BlockDimension { block, field, actual, expected }) }
        };
        match self {
            Self::LocalAttention(config) => {
                dimension("d_model", config.d, 640)?;
                dimension("heads", config.heads, 10)?;
                dimension("head_dim", config.head_dim, 64)
            }
            Self::LocalGlobalRelaySparse(config) => {
                dimension("d_model", config.d, 640)?;
                dimension("heads", config.heads, 10)?;
                dimension("head_dim", config.head_dim, 64)
            }
            Self::Wavelet(config) => {
                dimension("d_model", config.d_model, 640)?;
                dimension("groups", config.groups, 10)?;
                dimension("levels", config.levels, 4)
            }
            Self::Lngram(config) => dimension("d_model", config.d_model, 640),
            Self::KronHolaBidir(config) => {
                dimension("d_model", config.d_model, 640)?;
                dimension("heads", config.heads, 4)?;
                dimension("key_dim", config.key_dim, 32)?;
                dimension("value_dim", config.value_dim, 64)
            }
            Self::SwiGlu(config) => {
                dimension("d_model", config.d_model, 640)?;
                dimension("d_ff", config.d_ff, if a5 && block == 19 { 3072 } else { 1536 })
            }
        }
    }

    pub(crate) fn init(&self, precision: dre_core::Precision, encoder_depth: usize, device: &Device) -> StageOperator {
        match self {
            Self::LocalAttention(config) => StageOperator::LocalAttention(config.clone().with_precision(precision).init(device)),
            Self::LocalGlobalRelaySparse(config) => StageOperator::LocalGlobalRelaySparse(config.clone().with_precision(precision).init(device)),
            Self::Wavelet(config) => StageOperator::Wavelet(config.clone().with_precision(precision).init(device)),
            Self::Lngram(config) => StageOperator::Lngram(config.clone().with_precision(precision).init(device)),
            Self::KronHolaBidir(config) => StageOperator::KronHolaBidir(config.clone()
                .with_encoder_depth(encoder_depth).with_precision(precision).init(device)),
            Self::SwiGlu(config) => StageOperator::SwiGlu(config.clone().with_precision(precision).init(device)),
        }
    }
}

/// Start the final A5 relay update at zero while keeping both projections trainable.
fn zero_relay_output(operator: LocalGlobalRelayAttention) -> LocalGlobalRelayAttention {
    #[derive(Default)]
    struct ZeroRelayOutput {
        in_output: bool,
        zeroed: usize,
    }

    impl ModuleMapper for ZeroRelayOutput {
        fn enter_module(&mut self, name: &str, _: &str) {
            if name == "relay_output" {
                self.in_output = true;
            }
        }

        fn exit_module(&mut self, name: &str, _: &str) {
            if name == "relay_output" {
                self.in_output = false;
            }
        }

        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if self.in_output {
                self.zeroed += 1;
                param.map(|value| value.zeros_like()).set_require_grad(true)
            } else {
                param
            }
        }
    }

    let mut mapper = ZeroRelayOutput::default();
    let operator = operator.map(&mut mapper);
    assert_eq!(mapper.zeroed, 2, "last A5 relay projection has a weight and bias");
    operator
}

#[derive(Config, Debug)]
pub struct Backbone15Config {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    /// Width `d` of every stream, operator and bank.
    #[config(default = 640)]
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
    #[config(default = "BidirKronHolaConfig::new()")]
    pub kron_hola: BidirKronHolaConfig,
    #[config(default = "SwiGluStageConfig::new()")]
    pub swiglu: SwiGluStageConfig,
    /// Missing only in legacy A4 configs. A5 must describe all 20 operators explicitly.
    #[config(default = "None")]
    pub block_configs: Option<Vec<BlockOperatorConfig>>,
}

impl Backbone15Config {
    /// Checks the schedule and that every component has width `d_model`.
    pub fn validate(&self) -> Result<Schedule, EncoderConfigError> {
        let schedule = Schedule::new(&self.schedule).map_err(EncoderConfigError::Schedule)?;
        check_widths(&[("backbone", self.d_model)], 640)?;
        if self.relay_init.relay_slots != 16 {
            return Err(EncoderConfigError::RelaySlots(self.relay_init.relay_slots));
        }
        let blocks = self.operator_configs()?;
        let a5 = self.schedule.len() == A5_BLOCK_COUNT;
        if a5 && self.block_configs.is_none() {
            return Err(EncoderConfigError::MissingBlockConfigs);
        }
        if blocks.len() != self.schedule.len() {
            return Err(EncoderConfigError::BlockConfigCount { actual: blocks.len(), expected: self.schedule.len() });
        }
        for (index, (block, kind)) in blocks.iter().zip(&self.schedule).enumerate() {
            if block.kind() != *kind {
                return Err(EncoderConfigError::BlockKind { block: index, actual: block.kind(), expected: *kind });
            }
            block.validate(index, a5)?;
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
            ("backbone.kron_hola", self.kron_hola.d_model),
            ("backbone.swiglu", self.swiglu.d_model),
        ];
        check_widths(&widths, self.d_model)?;
        check_widths(&[("backbone.local_attention heads", self.local_attention.heads),
            ("backbone.relay_attention heads", self.relay_attention.heads),
            ("backbone.wavelet groups", self.wavelet.groups)], 10)?;
        check_widths(&[("backbone.relay_init", self.relay_init.d_model)], self.d_model)?;
        Ok(schedule)
    }

    pub fn init(&self, device: &Device) -> Result<Backbone15, EncoderConfigError> {
        self.validate()?;
        let blocks = self.operator_configs()?;
        let a5 = self.schedule.len() == A5_BLOCK_COUNT;
        let source_only_relay = (!a5).then(|| blocks.iter().rposition(|config|
            matches!(config, BlockOperatorConfig::LocalGlobalRelaySparse(_)))).flatten();
        let stages = blocks.into_iter().enumerate().map(|(index, config)| {
            // Preserve wrapper-before-operator initialization order.
            let ohc = self.ohc.clone().with_precision(dre_core::Precision::Fp32).init(device);
            let operator = match &config {
                BlockOperatorConfig::LocalGlobalRelaySparse(relay) if Some(index) == source_only_relay =>
                    StageOperator::LocalGlobalRelaySparse(relay.clone().with_precision(self.precision).init_source_only(device)),
                BlockOperatorConfig::LocalGlobalRelaySparse(relay) if a5 && index == A5_FINAL_RELAY_BLOCK =>
                    StageOperator::LocalGlobalRelaySparse(zero_relay_output(relay.clone().with_precision(self.precision).init(device))),
                _ => config.init(self.precision, self.schedule.len(), device),
            };
            BackboneStage {
                ohc,
                operator,
                add_to_incoming_relays: a5 && index == A5_FINAL_RELAY_BLOCK,
            }
        }).collect();
        Ok(Backbone15 {
            stages,
            relay_init: self.relay_init.clone().with_precision(self.precision).init(device),
            early_readout: self.readout.clone().with_precision(dre_core::Precision::Fp32).init(device),
            final_readout: self.readout.clone().with_precision(dre_core::Precision::Fp32).init(device),
        })
    }

    /// Expands legacy shared A4 settings without changing any operator dimensions.
    pub fn operator_configs(&self) -> Result<Vec<BlockOperatorConfig>, EncoderConfigError> {
        if let Some(blocks) = &self.block_configs { return Ok(blocks.clone()); }
        if self.schedule != spec_schedule() { return Err(EncoderConfigError::MissingBlockConfigs); }
        Ok(self.schedule.iter().map(|kind| match kind {
            OperatorKind::LocalAttention => BlockOperatorConfig::LocalAttention(self.local_attention.clone()),
            OperatorKind::LocalGlobalRelaySparse => BlockOperatorConfig::LocalGlobalRelaySparse(self.relay_attention.clone()),
            OperatorKind::Wavelet => BlockOperatorConfig::Wavelet(self.wavelet.clone()),
            OperatorKind::Lngram => BlockOperatorConfig::Lngram(self.lngram.clone()),
            OperatorKind::KronHola => BlockOperatorConfig::KronHolaBidir(self.kron_hola.clone()
                .with_encoder_depth(self.schedule.len())),
            OperatorKind::SwiGlu => BlockOperatorConfig::SwiGlu(self.swiglu.clone()),
        }).collect())
    }

    /// Explicit A4-to-A5 config migration. Original descriptors move with their blocks.
    pub fn grow_a4(&self) -> Result<Self, EncoderConfigError> {
        self.validate()?;
        if self.schedule != spec_schedule() { return Err(EncoderConfigError::GrowthSource); }
        let original = self.operator_configs()?;
        let mut blocks = Vec::with_capacity(A5_BLOCK_COUNT);
        for (index, kind) in a5_schedule().into_iter().enumerate() {
            if let Some(old) = A4_TO_A5_BLOCKS.iter().position(|&new| new == index) {
                blocks.push(original[old].clone());
            } else if kind == OperatorKind::SwiGlu {
                blocks.push(BlockOperatorConfig::SwiGlu(self.swiglu.clone().with_d_ff(3072)));
            } else {
                let donor = A4_TO_A5_BLOCKS.iter().enumerate()
                    .filter(|(old, _)| original[*old].kind() == kind)
                    .min_by_key(|(_, new)| new.abs_diff(index))
                    .expect("A4 contains each inserted operator").0;
                blocks.push(original[donor].clone());
            }
        }
        for block in &mut blocks {
            if let BlockOperatorConfig::KronHolaBidir(config) = block {
                config.encoder_depth = A5_BLOCK_COUNT;
            }
        }
        let grown = self.clone().with_schedule(a5_schedule())
            .with_kron_hola(self.kron_hola.clone().with_encoder_depth(A5_BLOCK_COUNT))
            .with_block_configs(Some(blocks));
        grown.validate()?;
        Ok(grown)
    }

    /// The current A5 encoder configuration: width640, F=1536 and final F=3072.
    pub fn a5() -> Self {
        Self::new().grow_a4().expect("default A4 grows to A5")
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
    KronHolaBidir(BidirKronHola),
    SwiGlu(SwiGluStage),
}

impl StageOperator {
    pub fn kind(&self) -> OperatorKind {
        match self {
            StageOperator::LocalAttention(_) => OperatorKind::LocalAttention,
            StageOperator::LocalGlobalRelaySparse(_) => OperatorKind::LocalGlobalRelaySparse,
            StageOperator::Wavelet(_) => OperatorKind::Wavelet,
            StageOperator::Lngram(_) => OperatorKind::Lngram,
            StageOperator::KronHolaBidir(_) => OperatorKind::KronHola,
            StageOperator::SwiGlu(_) => OperatorKind::SwiGlu,
        }
    }

    pub(crate) fn forward(&self, u: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        match self {
            StageOperator::LocalAttention(operator) => operator.forward(u, layout),
            StageOperator::LocalGlobalRelaySparse(_) => panic!("hybrid attention requires the relay sidecar"),
            StageOperator::Wavelet(operator) => operator.forward(u, layout),
            StageOperator::Lngram(operator) => operator.forward(u, layout),
            StageOperator::KronHolaBidir(operator) => operator.forward(u, layout),
            StageOperator::SwiGlu(operator) => operator.forward(u, layout),
        }
    }
}

/// One stage: oHC read → operator → oHC write.
#[derive(Module, Debug)]
pub struct BackboneStage {
    pub ohc: OhcStage,
    pub operator: StageOperator,
    pub(crate) add_to_incoming_relays: bool,
}

impl BackboneStage {
    fn forward_masked(&self, streams: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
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
        self.forward_with_relays_masked(mask_source_streams(streams, layout), mask_relay_streams(relays, layout), layout)
    }

    fn forward_with_relays_masked(
        &self,
        streams: Tensor<4>,
        relays: Tensor<4>,
        layout: &BatchLayout,
    ) -> (Tensor<4>, Tensor<4>) {
        match &self.operator {
            StageOperator::LocalGlobalRelaySparse(operator) => {
                let source_read = self.ohc.read(streams);
                let relay_read = self.ohc.read(relays.clone());
                let (source_result, relay_result) =
                    operator.forward(source_read.work.clone(), relay_read.work.clone(), layout);
                let source_result = mask_source_work(source_result, layout);
                let relays = match relay_result {
                    Some(relay_result) => {
                        let relay_shape = relay_result.dims();
                        let relay_result = relay_result.mask_fill(
                            layout.document_valid.clone().equal_elem(0.0).expand(relay_shape), 0.0,
                        );
                        let updated = if self.add_to_incoming_relays {
                            // The old final hybrid returned the incoming sidecar. Retain it and
                            // add only the learned write so a zero output is a neutral lift.
                            let write = relay_read.write_weights.unsqueeze_dim::<4>(3)
                                * self.ohc.write_scale.val().unsqueeze::<4>();
                            relays.cast(burn::tensor::DType::F32) + write * relay_result.unsqueeze_dim::<4>(2)
                        } else {
                            self.ohc.write(relay_read, relay_result)
                        };
                        mask_relay_streams(updated, layout)
                    }
                    // The last A4 hybrid keeps its incoming sidecar.
                    None => relays,
                };
                (mask_source_streams(self.ohc.write(source_read, source_result), layout), relays)
            }
            _ => (self.forward_masked(streams, layout), relays),
        }
    }
}

/// The two banks, each `[B, T, d]`, exactly 0 at padded positions.
#[derive(Debug, Clone)]
pub struct BackboneOutput {
    /// Readout after stage 5.
    pub h_early: Tensor<3>,
    /// Readout after the last block (15 for A4, 20 for A5).
    pub h_final: Tensor<3>,
    /// Last task-consumed relay state `[documents,16,4,d]`.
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
        streams = mask_source_streams(streams, layout);
        relays = mask_relay_streams(relays, layout);
        let mut h_early = None;
        for (index, stage) in self.stages.iter().enumerate() {
            (streams, relays) = stage.forward_with_relays_masked(streams, relays, layout);
            let number = index + 1;
            observe(number, &streams);
            if number == EARLY_BANK_STAGE {
                h_early = Some(mask_source_work(
                    self.early_readout.readout(streams.clone()), layout,
                ));
            }
        }
        assert!(matches!(self.stages.len(), STAGE_COUNT | A5_BLOCK_COUNT), "the backbone has 15 or 20 blocks");
        BackboneOutput {
            h_early: h_early.expect("the early bank stage is inside the backbone"),
            h_final: mask_source_work(
                self.final_readout.readout(streams), layout,
            ),
            relays_final: relays,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::ModuleVisitor;
    use burn::tensor::Gradients;
    use dre_core::DocumentLayout;

    fn host<const D: usize>(value: Tensor<D>) -> Vec<f32> {
        value.into_data().try_into_vec().unwrap()
    }

    #[test]
    fn h159_final_block_relay_starts_neutral_and_keeps_output_gradients_cpu() {
        let device = Device::ndarray().autodiff();
        device.seed(159);
        let layout = BatchLayout::new(
            DocumentLayout::packed(vec![vec![2, 1]], 4).with_document_padding(3),
            &device,
        );
        let config = LocalGlobalRelayAttentionConfig::new()
            .with_d(4)
            .with_heads(1)
            .with_head_dim(4);
        let operator = zero_relay_output(config.init(&device));
        let base = BackboneStage {
            ohc: OhcStageConfig::new().with_d_model(4).init(&device),
            operator: StageOperator::LocalGlobalRelaySparse(operator.clone().into_source_only()),
            add_to_incoming_relays: false,
        };
        let upgraded = BackboneStage {
            ohc: base.ohc.clone(),
            operator: StageOperator::LocalGlobalRelaySparse(operator),
            add_to_incoming_relays: true,
        };
        let input = |shape: [usize; 4]| {
            Tensor::from_data(
                TensorData::new(
                    (0..shape.iter().product())
                        .map(|index| (index as f32 * 0.13).cos())
                        .collect::<Vec<_>>(),
                    shape,
                ),
                &device,
            )
        };
        let source = input([1, 4, 4, 4]);
        let relays = input([3, 16, 4, 4]);
        let (old_source, old_relays) = base.forward_with_relays(source.clone(), relays.clone(), &layout);
        let (source, relays) = upgraded.forward_with_relays(source, relays, &layout);
        assert_eq!(host(source), host(old_source));
        assert_eq!(host(relays.clone()), host(old_relays));

        struct RelayOutputGradients<'a> {
            gradients: &'a Gradients,
            in_output: bool,
            seen: usize,
        }

        impl ModuleVisitor for RelayOutputGradients<'_> {
            fn enter_module(&mut self, name: &str, _: &str) {
                if name == "relay_output" {
                    self.in_output = true;
                }
            }

            fn exit_module(&mut self, name: &str, _: &str) {
                if name == "relay_output" {
                    self.in_output = false;
                }
            }

            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if self.in_output {
                    assert!(host(param.val()).iter().all(|&value| value == 0.0));
                    let gradient = host(param.grad(self.gradients).expect("relay output gradient"));
                    assert!(gradient.iter().all(|value| value.is_finite()));
                    assert!(gradient.iter().any(|&value| value != 0.0));
                    self.seen += 1;
                }
            }
        }

        let gradients = relays.sum().backward();
        let mut visitor = RelayOutputGradients { gradients: &gradients, in_output: false, seen: 0 };
        upgraded.operator.visit(&mut visitor);
        assert_eq!(visitor.seen, 2);
    }

    #[test]
    fn h159_final_block_relay_learned_write_reads_its_own_document_cpu() {
        let device = Device::ndarray();
        device.seed(160);
        let layout = BatchLayout::new(
            DocumentLayout::packed(vec![vec![2, 1]], 4).with_document_padding(3),
            &device,
        );
        let block = BackboneStage {
            ohc: OhcStageConfig::new().with_d_model(4).init(&device),
            operator: StageOperator::LocalGlobalRelaySparse(
                LocalGlobalRelayAttentionConfig::new().with_d(4).with_heads(1).with_head_dim(4).init(&device),
            ),
            add_to_incoming_relays: true,
        };
        let source = Tensor::ones([1, 4, 4, 4], &device);
        let changed = source.clone().slice_assign([0..1, 1..2], Tensor::full([1, 1, 4, 4], -2.0, &device));
        let relays = Tensor::ones([3, 16, 4, 4], &device);
        let before = host(block.forward_with_relays(source, relays.clone(), &layout).1);
        let after = host(block.forward_with_relays(changed, relays, &layout).1);
        let per_document = 16 * 4 * 4;
        assert_ne!(before[..per_document], after[..per_document]);
        assert_eq!(before[per_document..], after[per_document..]);
        assert!(after[2 * per_document..].iter().all(|&value| value == 0.0));
    }

    #[test]
    fn h159_final_block_relay_schedule_keeps_the_following_source_block_cpu() {
        let kinds = a5_schedule();
        assert_eq!(kinds.len(), A5_BLOCK_COUNT);
        assert_eq!(A5_FINAL_RELAY_BLOCK, 18);
        assert_eq!(kinds[A5_FINAL_RELAY_BLOCK], OperatorKind::LocalGlobalRelaySparse);
        assert_eq!(kinds[A5_FINAL_RELAY_BLOCK + 1], OperatorKind::SwiGlu);
    }
}
