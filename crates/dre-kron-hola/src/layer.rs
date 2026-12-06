//! Independent forward/reverse KronLSTM + HOLA over known source documents.
//!
//! Reversal occurs before convolution, recurrence and cache selection, separately for
//! each packed document. These directional reads are causal in their own ordering;
//! the text encoder as a whole is bidirectional, not a causal language model.

use std::ops::Range;

use burn::module::{Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::{Distribution, activation::{sigmoid, silu, softplus}};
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
    /// Actual backbone depth, used for the residual output initializer.
    #[config(default = 20)]
    pub encoder_depth: usize,
    #[config(default = 1e-5)]
    pub norm_epsilon: f64,
}

impl BidirKronHolaConfig {
    pub fn init(&self, device: &Device) -> BidirKronHola {
        assert!(self.d_model > 0 && self.heads > 0 && self.encoder_depth > 0);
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
                    mean: 0.0, std: 0.02 / (2.0 * self.encoder_depth as f64).sqrt(),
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
                [config.heads], Distribution::Uniform(0.0, 16.0), device,
            ).clamp_min(1e-7).log()),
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

    fn forward(&self, input: Tensor<3>, layout: &BatchLayout, reset: Tensor<2>, plan: &HolaPlan, tile: usize) -> Tensor<3> {
        let [batch, tokens, _] = input.dims();
        let project = |layer: &Linear| dre_core::project(layer, input.clone(), self.mixed);
        let raw_q = silu(causal_depthwise(project(&self.q), self.q_conv.val(), layout))
            .reshape([batch, tokens, self.heads, self.key_dim]);
        let raw_k = silu(causal_depthwise(project(&self.k), self.k_conv.val(), layout))
            .reshape([batch, tokens, self.heads, self.key_dim]);
        let raw_v = silu(causal_depthwise(project(&self.v), self.v_conv.val(), layout))
            .reshape([batch, tokens, self.heads, self.value_dim]);
        let alpha = (softplus(project(&self.decay).reshape([batch, tokens, self.heads, self.key_dim])
            + self.decay_bias.val().reshape([1, 1, self.heads, self.key_dim]), 1.0)
            * self.decay_scale.val().exp().reshape([1, 1, self.heads, 1])).neg().exp();
        let erase = sigmoid(project(&self.erase)).reshape([batch, tokens, self.heads, 1]);
        let write = sigmoid(project(&self.write)).reshape([batch, tokens, self.heads, 1]);
        // Scan owns the sole recurrent query scale. Cache Q/K use ORIGINAL,
        // pre-floor convolved+SiLU features and separate learned RMS parameters.
        let recurrent = crate::kron_ops::scan(
            l2_floor(raw_q.clone()), l2_floor(raw_k.clone()), l2_floor(raw_v.clone()),
            alpha, erase, write, layout.valid.clone().squeeze_dim::<2>(2), reset, tile,
        );
        let exact = crate::hola_ops::read(
            self.cache.q_norm.forward(raw_q), self.cache.k_norm.forward(raw_k), raw_v,
            recurrent.surprise, plan, self.cache.sink.val(),
        );
        let mixed = recurrent.hidden + exact * sigmoid(self.cache.gate.val()).reshape([1, 1, self.heads, 1]);
        // Pinned Kron order: sigmoid affine gate, THEN learned RMS per value head.
        let gated = mixed * sigmoid(project(&self.output_gate)).reshape([batch, tokens, self.heads, self.value_dim]);
        self.norm.forward(gated).reshape([batch, tokens, self.heads * self.value_dim])
            .mask_fill(layout.valid.clone().lower_elem(0.5), 0.0)
    }
}

impl BidirKronHola {
    pub fn forward(&self, input: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        let [batch, tokens, _] = input.dims();
        assert_eq!([batch, tokens], [layout.host.batch(), layout.host.tokens()]);
        let invalid = layout.valid.clone().lower_elem(0.5);
        let input = input.mask_fill(invalid.clone(), 0.0);
        let ranges = document_ranges(layout);
        // This plan contains topology only. Each read independently selects memory
        // from its own directional surprise/features, with no shared cache state.
        let plan = HolaPlan::new(&ranges, tokens, self.local_span, self.cache_capacity, &input.device());
        let reset = layout.position_ids.clone().equal_elem(0)
            .bool_and(layout.valid.clone().squeeze_dim::<2>(2).greater_elem(0.5)).float();
        let reverse_index = reversal_indices(layout);
        let reversed = reverse_documents(input.clone(), reverse_index.clone());
        let forward = self.forward.forward(input, layout, reset.clone(), &plan, self.numerical_tile);
        let reverse = self.reverse.forward(reversed, layout, reset, &plan, self.numerical_tile);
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
