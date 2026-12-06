//! The two mandatory sparse global-attention layers of the relation denoiser (spec §4.1, §6.4 A and C):
//! [`SparseGlobalAttention1`] (`S1`) reads the early bank `H_early`, [`SparseGlobalAttention2`] (`S2`) reads the
//! last-block bank `H_final` (15 blocks for A4, 20 for grown A5). Each layer owns its `W_Q, W_K, W_V, W_O`:
//!
//! ```text
//! K, V = head_norm(split_heads(H_c W_{K,V}))                       [B, heads, T, head_dim], once per batch
//! Q    = head_norm(split_heads(RMSNorm(R) W_Q))                     [B, heads, C, head_dim]
//! R'   = R + merge_heads(softmax(Q Kᵀ / √head_dim + mask) V) W_O   [B, C, h]
//! ```
//!
//! The queries are the `C` relation slots of one chunk (`C = M` unchunked). The keys are **every** position of the
//! row; positions outside the slot's own document (padding, other packed documents) get `-inf` before the
//! softmax. There is no key pruning. FP32 matmuls and masked softmax materialize per-chunk scores
//! `[B, heads, C, T]` (never a `[T, T]` matrix), and source tokens never attend to the slots. A bank holds source
//! positions only: the encoder's relays are not part of `H_early`/`H_final`.
//!
//! The two layers are separate types with the same code; neither shares parameters with the other.
//!
//! Sources: [22] Longformer global tokens, <https://arxiv.org/abs/2004.05150>; [23] ETC global-local
//! attention, <https://aclanthology.org/2020.emnlp-main.19/>; [24] Hugging Face Longformer (separate global
//! Q/K/V and masking, comparison only), <https://github.com/huggingface/transformers/blob/main/src/transformers/models/longformer/modeling_longformer.py>.
//! Unlike Longformer's symmetric global attention, this read is one-way: slots attend to source positions only.

use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::DType;
use dre_core::{Precision, project};

use crate::read::{exact_read, merge_heads, read_weights, split_heads};

/// Widths of one sparse global-attention layer (spec §13 `denoiser.sparse_global_attention`: 8 heads of 64).
#[derive(Config, Debug)]
pub struct SparseGlobalAttentionConfig {
    #[config(default = 512)]
    pub hidden: usize,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
}

/// Name, bank stage and widths of one layer instance (spec §15.2 assertions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseGlobalAttentionInfo {
    pub name: &'static str,
    pub source_bank_stage: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// One layer's projected source bank, `K, V: [B, heads, T, head_dim]`; computed once per batch and reused at
/// every refinement step.
#[derive(Debug, Clone)]
pub struct SourceBank {
    pub key: Tensor<4>,
    pub value: Tensor<4>,
}

impl SourceBank {
    pub fn without_autodiff(&self) -> Self {
        Self { key: self.key.clone().inner(), value: self.value.clone().inner() }
    }
}

fn normalize_heads(x: Tensor<4>, norm: &RmsNorm, amount: Tensor<1>) -> Tensor<4> {
    let x = x.cast(DType::F32);
    let weight = amount.reshape([1, 1, 1, 1]);
    // The learned contribution can grow from zero when loading pre-normalization weights.
    // Interpolate the gain so zero applies an exactly unit multiplier.
    let rms = (x.clone().square().mean_dim(3) + norm.epsilon).sqrt();
    let gain = norm.gamma.val().reshape([1, 1, 1, x.dims()[3]]) / rms;
    x * ((weight.clone().neg() + 1.0) + gain * weight)
}

macro_rules! sparse_global_attention {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Module, Debug)]
        pub struct $name {
            /// RMSNorm of the slot states before `W_Q`.
            pub norm: RmsNorm,
            /// `W_Q, W_K, W_V: [h, heads·head_dim]`.
            pub query: Linear,
            pub key: Linear,
            pub value: Linear,
            pub query_norm: RmsNorm,
            pub key_norm: RmsNorm,
            pub value_norm: RmsNorm,
            /// One learned normalization contribution each for query, key, and value.
            pub norm_gate: Param<Tensor<1>>,
            /// `W_O: [heads·head_dim, h]`.
            pub output: Linear,
            heads: usize,
            head_dim: usize,
            mixed: bool,
        }

        impl $name {
            /// Layer name of spec §4.1 and §15.2.
            pub const NAME: &'static str = stringify!($name);

            pub fn new(config: &SparseGlobalAttentionConfig, device: &Device) -> Self {
                let width = config.heads * config.head_dim;
                Self {
                    norm: RmsNormConfig::new(config.hidden).init(device),
                    query: LinearConfig::new(config.hidden, width).init(device),
                    key: LinearConfig::new(config.hidden, width).init(device),
                    value: LinearConfig::new(config.hidden, width).init(device),
                    query_norm: RmsNormConfig::new(config.head_dim).init(device),
                    key_norm: RmsNormConfig::new(config.head_dim).init(device),
                    value_norm: RmsNormConfig::new(config.head_dim).init(device),
                    norm_gate: Initializer::Ones.init([3], device),
                    output: LinearConfig::new(width, config.hidden).init(device),
                    heads: config.heads,
                    head_dim: config.head_dim,
                    mixed: config.precision == Precision::Bf16Mixed,
                }
            }


            pub fn heads(&self) -> usize {
                self.heads
            }

            pub fn head_dim(&self) -> usize {
                self.head_dim
            }

            /// Report the stage supplied by the configured encoder, not a fixed historical bank location.
            pub fn info(&self, source_bank_stage: usize) -> SparseGlobalAttentionInfo {
                SparseGlobalAttentionInfo {
                    name: Self::NAME,
                    source_bank_stage,
                    heads: self.heads,
                    head_dim: self.head_dim,
                }
            }

            /// `K, V` of the source bank `h: [B, T, h]`. Padded positions are masked in every read; callers zero
            /// them first so they carry no stale values.
            pub fn project_bank(&self, h: Tensor<3>) -> SourceBank {
                let profile = dre_core::profile::exp004(concat!(stringify!($name), "_project_bank"), &h)
                    .map(|profile| profile.dimensions(h.dims()[1], 0, 0));
                let gates = self.norm_gate.val();
                let bank = SourceBank {
                    key: normalize_heads(split_heads(project(&self.key, h.clone(), self.mixed), self.heads),
                        &self.key_norm, gates.clone().narrow(0, 1, 1)),
                    value: normalize_heads(split_heads(project(&self.value, h, self.mixed), self.heads),
                        &self.value_norm, gates.narrow(0, 2, 1)),
                };
                if let Some(profile) = profile { profile.finish_many([&bank.key, &bank.value]); }
                bank
            }

            /// Normalized query heads, `[B, heads, C, head_dim]`.
            pub fn query_heads(&self, x: Tensor<3>) -> Tensor<4> {
                normalize_heads(split_heads(project(&self.query, self.norm.forward(x), self.mixed), self.heads),
                    &self.query_norm, self.norm_gate.val().narrow(0, 0, 1))
            }

            /// `x + W_O · read`, `x: [B, C, h]`; `outside: [B, C, T]` is `true` at keys outside each slot's
            /// document. Every row of `outside` must keep at least one key.
            pub fn forward(&self, x: Tensor<3>, bank: &SourceBank, outside: Tensor<3, Bool>) -> Tensor<3> {
                let profile = dre_core::profile::exp004(Self::NAME, &x)
                    .map(|profile| profile.dimensions(bank.key.dims()[2], x.dims()[1], 0));
                let query_profile = dre_core::profile::exp004(concat!(stringify!($name), "_query"), &x)
                    .map(|profile| profile.dimensions(bank.key.dims()[2], x.dims()[1], 0));
                let q = self.query_heads(x.clone());
                if let Some(profile) = query_profile { profile.finish(&q); }
                let read_profile = dre_core::profile::exp004(concat!(stringify!($name), "_read"), &q)
                    .map(|profile| profile.dimensions(bank.key.dims()[2], x.dims()[1], 0));
                let read = merge_heads(exact_read(q, bank.key.clone(), bank.value.clone(), outside));
                if let Some(profile) = read_profile { profile.finish(&read); }
                let output_profile = dre_core::profile::exp004(concat!(stringify!($name), "_output"), &read)
                    .map(|profile| profile.dimensions(bank.key.dims()[2], x.dims()[1], 0));
                let output = x + project(&self.output, read, self.mixed);
                if let Some(profile) = output_profile { profile.finish(&output); }
                if let Some(profile) = profile { profile.finish(&output); }
                output
            }

            /// The FP32 attention weights of [`Self::forward`], `[B, heads, C, T]` (masked keys get exactly 0).
            pub fn weights(&self, x: Tensor<3>, bank: &SourceBank, outside: Tensor<3, Bool>) -> Tensor<4> {
                read_weights(self.query_heads(x), bank.key.clone(), outside)
            }
        }
    };
}

sparse_global_attention!(
    /// `S1`: relation slots read `H_early` (less transformed lexical/evidence features).
    SparseGlobalAttention1
);

sparse_global_attention!(
    /// `S2`: graph-updated relation slots read the last-block bank `H_final` (deeper contextual evidence).
    SparseGlobalAttention2
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave5b_sparse_qk_and_value_norms_start_with_unit_scale_and_warm_start_neutral_cpu() {
        let device = Device::cpu();
        let mut layer = SparseGlobalAttention1::new(
            &SparseGlobalAttentionConfig::new().with_hidden(4).with_heads(2).with_head_dim(2),
            &device,
        );
        let identity = || Linear {
            weight: Param::from_tensor(Tensor::<2>::eye(4, &device)),
            bias: Some(Param::from_tensor(Tensor::zeros([4], &device))),
        };
        layer.query = identity();
        layer.key = identity();
        layer.value = identity();
        let values = |n: usize| (Tensor::<1, Int>::arange(1..(n * 4 + 1) as i64, &device).float() / 4.0)
            .reshape([1, n, 4]);
        let source = values(3);
        let slots = values(2);
        let bank = layer.project_bank(source.clone());
        for (tensor, norm) in [(layer.query_heads(slots.clone()), &layer.query_norm),
            (bank.key, &layer.key_norm), (bank.value, &layer.value_norm)] {
            assert_eq!(tensor.dtype(), DType::F32);
            assert_eq!(norm.gamma.val().to_data().try_to_vec_as::<f32>().unwrap(), [1.0, 1.0]);
            let mean_square = tensor.square().mean_dim(3).to_data().try_to_vec_as::<f32>().unwrap();
            assert!(mean_square.into_iter().all(|value| (value - 1.0).abs() < 1e-4));
        }
        layer.norm_gate = Param::from_tensor(Tensor::zeros([3], &device));
        let bank = layer.project_bank(source.clone());
        let raw_source = split_heads(source, 2);
        assert_eq!(bank.key.to_data(), raw_source.to_data());
        assert_eq!(bank.value.to_data(), raw_source.to_data());
        assert_eq!(layer.query_heads(slots.clone()).to_data(),
            split_heads(layer.query.forward(layer.norm.forward(slots)), 2).to_data());

        let autodiff = Device::cpu().autodiff();
        let input = Tensor::<4>::full([1, 1, 2, 2], 2.0, &autodiff).require_grad();
        let amount = Tensor::<1>::zeros([1], &autodiff).require_grad();
        let result = normalize_heads(input.clone(), &RmsNormConfig::new(2).init(&autodiff), amount.clone());
        assert_eq!(result.to_data(), input.to_data());
        let gradients = result.sum().backward();
        assert_eq!(input.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(), [1.0; 4]);
        assert!(amount.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()[0] < -1.0);
    }
}
