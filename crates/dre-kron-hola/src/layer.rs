//! Independent forward/reverse KronLSTM + HOLA over known source documents.
//!
//! Reversal occurs before convolution, recurrence and cache selection, separately for
//! each packed document. These directional reads are causal in their own ordering;
//! the text encoder as a whole is bidirectional, not a causal language model.

use std::ops::Range;

use burn::module::{Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::{DType, Distribution, activation::{sigmoid, silu, softplus}, module::linear};
use dre_core::BatchLayout;

use crate::convolution::causal_depthwise;
use crate::hola::HolaPlan;
use crate::normalization::l2_floor;

#[derive(Config, Debug)]
pub struct BidirKronHolaConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    #[config(default = 640)]
    pub d_model: usize,
    /// Heads in EACH direction, not the sum of both directions.
    #[config(default = 4)]
    pub heads: usize,
    #[config(default = 32)]
    pub key_dim: usize,
    #[config(default = 64)]
    pub value_dim: usize,
    #[config(default = 4)]
    pub conv_width: usize,
    /// Numerical replay tile; it does not determine HOLA visibility.
    #[config(default = 16)]
    pub numerical_tile: usize,
    /// Simplification E07 (design choice): HOLA always retains at most 64 selected source positions per head
    /// and direction, even when more memory is available; this is a model-support cap, not resource eviction.
    #[config(default = 64)]
    pub cache_capacity: usize,
    /// Simplification E08 (design choice): 256-token logical spans bound exact within-chunk attention;
    /// the separate top-surprise cache carries selected earlier positions.
    /// Logical chunks begin at each document's own directional position zero.
    #[config(default = 256)]
    pub local_span: usize,
    #[config(default = 1e-5)]
    pub norm_epsilon: f64,
}

impl BidirKronHolaConfig {
    pub fn init(&self, device: &Device) -> BidirKronHola {
        assert!(self.d_model > 0 && self.heads > 0);
        assert_eq!(self.key_dim, 32, "Kron scan requires key32");
        assert_eq!(self.value_dim, 64, "Kron scan requires value64");
        assert!(self.conv_width > 0 && (1..=16).contains(&self.numerical_tile));
        assert!((1..=64).contains(&self.cache_capacity) && self.local_span > 0);
        assert!(self.norm_epsilon > 0.0);
        let direction = || Direction::init(self, device);
        BidirKronHola {
            forward: direction(),
            reverse: direction(),
            output: LinearConfig::new(2 * self.heads * self.value_dim, self.d_model)
                .with_bias(false)
                .with_initializer(Initializer::Normal {
                    mean: 0.0, std: 0.02,
                }).init(device),
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            numerical_tile: self.numerical_tile,
            cache_capacity: self.cache_capacity,
            local_span: self.local_span,
        }
    }
}

#[derive(Module, Debug)]
pub struct BidirKronHola {
    pub(crate) forward: Direction,
    pub(crate) reverse: Direction,
    pub(crate) output: Linear,
    #[module(skip)]
    mixed: bool,
    #[module(skip)]
    numerical_tile: usize,
    #[module(skip)]
    cache_capacity: usize,
    #[module(skip)]
    local_span: usize,
}

#[derive(Module, Debug)]
pub(crate) struct Direction {
    pub(crate) q: Linear,
    pub(crate) k: Linear,
    pub(crate) v: Linear,
    pub(crate) decay: Linear,
    pub(crate) erase: Linear,
    pub(crate) write: Linear,
    pub(crate) output_gate: Linear,
    pub(crate) q_conv: Param<Tensor<2>>,
    pub(crate) k_conv: Param<Tensor<2>>,
    pub(crate) v_conv: Param<Tensor<2>>,
    pub(crate) decay_scale: Param<Tensor<1>>,
    pub(crate) decay_bias: Param<Tensor<1>>,
    pub(crate) norm: RmsNorm,
    pub(crate) cache: ExactMemory,
    #[module(skip)]
    mixed: bool,
    #[module(skip)]
    heads: usize,
    #[module(skip)]
    key_dim: usize,
    #[module(skip)]
    value_dim: usize,
}

#[derive(Module, Debug)]
pub(crate) struct ExactMemory {
    pub(crate) q_norm: RmsNorm,
    pub(crate) k_norm: RmsNorm,
    pub(crate) gate: Param<Tensor<1>>,
    pub(crate) sink: Param<Tensor<1>>,
}

impl Direction {
    fn init(config: &BidirKronHolaConfig, device: &Device) -> Self {
        let keys = config.heads * config.key_dim;
        let values = config.heads * config.value_dim;
        let normal = Initializer::Normal { mean: 0.0, std: 0.02 };
        let linear = |width| LinearConfig::new(config.d_model, width)
            .with_bias(false).with_initializer(normal.clone()).init(device);
        let affine_gate = || {
            let mut gate = linear(config.heads);
            gate.bias = Some(Initializer::Zeros.init([config.heads], device));
            gate
        };
        let dt = (Tensor::<1>::random([keys], Distribution::Uniform(0.0, 1.0), device)
            * (0.1f64.ln() - 0.001f64.ln()) + 0.001f64.ln()).exp().clamp_min(1e-4);
        let decay_bias = dt.clone() + (dt.neg().exp().neg() + 1.0).log();
        Self {
            q: linear(keys), k: linear(keys), v: linear(values), decay: linear(keys),
            erase: affine_gate(), write: affine_gate(),
            output_gate: Linear {
                weight: Initializer::Zeros.init([config.d_model, values], device),
                bias: Some(Initializer::Constant { value: 3.0 }.init([values], device)),
            },
            q_conv: normal.init([config.conv_width, keys], device),
            k_conv: normal.init([config.conv_width, keys], device),
            v_conv: normal.init([config.conv_width, values], device),
            decay_scale: Param::from_tensor(Tensor::<1>::random(
                [config.heads], Distribution::Uniform(1.0, 16.0), device,
            ).log()),
            decay_bias: Param::from_tensor(decay_bias),
            norm: RmsNormConfig::new(config.value_dim).with_epsilon(config.norm_epsilon).init(device),
            cache: ExactMemory {
                q_norm: RmsNormConfig::new(config.key_dim).with_epsilon(config.norm_epsilon).init(device),
                k_norm: RmsNormConfig::new(config.key_dim).with_epsilon(config.norm_epsilon).init(device),
                gate: Initializer::Constant { value: -4.0 }.init([config.heads], device),
                sink: Initializer::Zeros.init([config.heads], device),
            },
            mixed: config.precision == dre_core::Precision::Bf16Mixed,
            heads: config.heads, key_dim: config.key_dim, value_dim: config.value_dim,
        }
    }

    // Form one GEMM while keeping each trained parameter and its optimizer slot.
    fn project_inputs(&self, input: Tensor<3>) -> Tensor<3> {
        let weights = [&self.q, &self.k, &self.v, &self.decay, &self.erase, &self.write, &self.output_gate]
            .into_iter().map(|projection| projection.weight.val()).collect();
        let weights = Tensor::cat(weights, 1);
        if self.mixed {
            linear(input.cast(DType::BF16), weights.cast(DType::BF16), None).cast(DType::F32)
        } else {
            linear(input, weights, None)
        }
    }

    fn forward(&self, input: Tensor<3>, layout: &BatchLayout, plan: &HolaPlan, tile: usize) -> Tensor<3> {
        let [batch, tokens, _] = input.dims();
        let key_width = self.heads * self.key_dim;
        let value_width = self.heads * self.value_dim;
        let feature_width = 2 * key_width + value_width;
        let projected = self.project_inputs(input);
        let taps = Tensor::cat(vec![self.q_conv.val(), self.k_conv.val(), self.v_conv.val()], 1);
        let features = silu(causal_depthwise(projected.clone().narrow(2, 0, feature_width), taps, layout));
        let raw_q = features.clone().narrow(2, 0, key_width).reshape([batch, tokens, self.heads, self.key_dim]);
        let raw_k = features.clone().narrow(2, key_width, key_width).reshape([batch, tokens, self.heads, self.key_dim]);
        let raw_v = features.narrow(2, 2 * key_width, value_width).reshape([batch, tokens, self.heads, self.value_dim]);
        let alpha = (softplus(projected.clone().narrow(2, feature_width, key_width)
            .reshape([batch, tokens, self.heads, self.key_dim])
            + self.decay_bias.val().reshape([1, 1, self.heads, self.key_dim]), 1.0)
            * self.decay_scale.val().exp().reshape([1, 1, self.heads, 1])).neg().exp();
        let gate_start = feature_width + key_width;
        let gate = |layer: &Linear, offset, width| {
            let value = projected.clone().narrow(2, offset, width);
            let bias = layer.bias.as_ref().expect("direction gate bias").val().reshape([1, 1, width]);
            sigmoid(value + bias)
        };
        let erase = gate(&self.erase, gate_start, self.heads).reshape([batch, tokens, self.heads, 1]);
        let write = gate(&self.write, gate_start + self.heads, self.heads).reshape([batch, tokens, self.heads, 1]);
        // Scan owns the sole recurrent query scale. Cache Q/K use ORIGINAL,
        // pre-floor convolved+SiLU features and separate learned RMS parameters.
        let recurrent = crate::kron::scan_documents(
            l2_floor(raw_q.clone()), l2_floor(raw_k.clone()), l2_floor(raw_v.clone()),
            alpha, erase, write, layout, tile,
        );
        let exact = crate::hola_ops::read(
            self.cache.q_norm.forward(raw_q), self.cache.k_norm.forward(raw_k), raw_v,
            recurrent.surprise, plan, self.cache.sink.val(),
        );
        let mixed = recurrent.hidden + exact * sigmoid(self.cache.gate.val()).reshape([1, 1, self.heads, 1]);
        // Pinned Kron order: sigmoid affine gate, THEN learned RMS per value head.
        let gated = mixed * gate(&self.output_gate, gate_start + 2 * self.heads, value_width)
            .reshape([batch, tokens, self.heads, self.value_dim]);
        self.norm.forward(gated).reshape([batch, tokens, self.heads * self.value_dim])
    }
}

impl BidirKronHola {
    pub fn forward(&self, input: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        let [batch, tokens, _] = input.dims();
        assert_eq!([batch, tokens], [layout.host.batch(), layout.host.tokens()]);
        let invalid = layout.invalid.clone();
        let input = input.mask_fill(invalid.clone(), 0.0);
        let ranges = document_ranges(layout);
        // This plan contains topology only. Each read independently selects memory
        // from its own directional surprise/features, with no shared cache state.
        let plan = HolaPlan::new(&ranges, tokens, self.local_span, self.cache_capacity, &input.device());
        let reverse_index = reversal_indices(layout);
        let reversed = reverse_documents(input.clone(), reverse_index.clone());
        let forward = self.forward.forward(input, layout, &plan, self.numerical_tile);
        let reverse = self.reverse.forward(reversed, layout, &plan, self.numerical_tile);
        let reverse = reverse_documents(reverse, reverse_index);
        // A single projection of the concatenated 256+256 directions is exactly
        // two directional projections summed, without two redundant 512 tensors.
        dre_core::project(&self.output, Tensor::cat(vec![forward, reverse], 2), self.mixed)
            .mask_fill(invalid, 0.0)
    }
}

pub(crate) fn document_ranges(layout: &BatchLayout) -> Vec<Vec<Range<usize>>> {
    layout.host.documents_per_row().iter().map(|documents| {
        let mut start = 0;
        documents.iter().map(|&length| { let range = start..start + length; start += length; range }).collect()
    }).collect()
}

fn reversal_indices(layout: &BatchLayout) -> Tensor<3, Int> {
    let tables = layout.tables(dre_core::LayoutTableKey::KronReversal, |host, device| {
        let tokens = host.tokens();
        let mut indices = Vec::with_capacity(host.batch() * tokens);
        for documents in host.documents_per_row() {
            let mut start = 0;
            for &length in documents {
                indices.extend((start..start + length).rev().map(|position| position as i32));
                start += length;
            }
            indices.extend((start..tokens).map(|position| position as i32));
        }
        dre_core::LayoutTables {
            indices: vec![Tensor::from_data(TensorData::new(indices, [host.batch() * tokens]), device)],
            constants: vec![],
        }
    });
    let index = tables.indices[0].clone();
    let index = if layout.valid.device().is_autodiff() { index.autodiff() } else { index };
    index.reshape([layout.host.batch(), layout.host.tokens(), 1])
}

fn reverse_documents(input: Tensor<3>, index: Tensor<3, Int>) -> Tensor<3> {
    let shape = input.dims();
    input.gather(1, index.expand(shape))
}

#[cfg(test)]
mod projection_tests {
    use super::*;

    #[test]
    fn wave5c_kron_joint_projection_matches_individual_mixed_projections_cube_cpu() {
        let cpu = cubecl::Device::cpu().expect("enable the CubeCL CPU runtime for this kernel test");
        let device = Device::new(cpu).autodiff();
        device.seed(317);
        let direction = Direction::init(&BidirKronHolaConfig::new().with_d_model(16).with_heads(1)
            .with_precision(dre_core::Precision::Bf16Mixed), &device);
        let input = Tensor::from_data(
            TensorData::new((0..32).map(|i| (i as f32 - 16.0) / 32.0).collect::<Vec<_>>(), [1, 2, 16]),
            &device,
        ).require_grad();
        let projections = [&direction.q, &direction.k, &direction.v, &direction.decay,
            &direction.erase, &direction.write, &direction.output_gate];
        let independent = projections.iter().map(|projection| {
            linear(input.clone().cast(DType::BF16), projection.weight.val().cast(DType::BF16), None)
                .cast(DType::F32)
        }).collect::<Vec<_>>();
        let single = direction.project_inputs(input.clone());
        let separate = Tensor::cat(independent, 2);
        let max_error = |a: Tensor<3>, b: Tensor<3>| (a - b).abs().max().into_scalar::<f32>();
        assert!(max_error(single.clone(), separate.clone()) <= 1e-4);
        let single_grads = single.sum().backward();
        let separate_grads = separate.sum().backward();
        assert!(max_error(input.grad(&single_grads).unwrap(), input.grad(&separate_grads).unwrap()) <= 0.02);
        for projection in projections {
            let grad = |grads: &burn::tensor::Gradients| projection.weight.val().grad(grads).expect("projection weight gradient");
            let error = (grad(&single_grads) - grad(&separate_grads)).abs().max().into_scalar::<f32>();
            assert!(error <= 1e-4);
        }
    }
}
