//! The two mandatory sparse global-attention layers of the relation denoiser (spec §4.1, §6.4 A and C):
//! [`SparseGlobalAttention1`] (`S1`) reads the stage-5 bank `H_early`, [`SparseGlobalAttention2`] (`S2`) reads the
//! stage-15 bank `H_final`. Each layer owns its `W_Q, W_K, W_V, W_O`:
//!
//! ```text
//! K, V = split_heads(H_c W_{K,V})                                  [B, heads, T, head_dim], once per batch
//! Q    = split_heads(RMSNorm(R) W_Q)                               [B, heads, C, head_dim]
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
//! Authorities: [22] Longformer global tokens, <https://arxiv.org/abs/2004.05150>; [23] ETC global-local
//! attention, <https://aclanthology.org/2020.emnlp-main.19/>; [24] Hugging Face Longformer (separate global
//! Q/K/V and masking, comparison only), <https://github.com/huggingface/transformers/blob/main/src/transformers/models/longformer/modeling_longformer.py>.
//! Unlike Longformer's symmetric global attention, this read is one-way: slots attend to source positions only.

use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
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

macro_rules! sparse_global_attention {
    ($(#[$meta:meta])* $name:ident, source_bank_stage = $stage:expr) => {
        $(#[$meta])*
        #[derive(Module, Debug)]
        pub struct $name {
            /// RMSNorm of the slot states before `W_Q`.
            pub norm: RmsNorm,
            /// `W_Q, W_K, W_V: [h, heads·head_dim]`.
            pub query: Linear,
            pub key: Linear,
            pub value: Linear,
            /// `W_O: [heads·head_dim, h]`.
            pub output: Linear,
            heads: usize,
            head_dim: usize,
            mixed: bool,
        }

        impl $name {
            /// Layer name of spec §4.1 and §15.2.
            pub const NAME: &'static str = stringify!($name);
            /// Encoder stage whose readout is this layer's source bank (spec §4, §13).
            pub const SOURCE_BANK_STAGE: usize = $stage;

            pub fn new(config: &SparseGlobalAttentionConfig, device: &Device) -> Self {
                let width = config.heads * config.head_dim;
                Self {
                    norm: RmsNormConfig::new(config.hidden).init(device),
                    query: LinearConfig::new(config.hidden, width).init(device),
                    key: LinearConfig::new(config.hidden, width).init(device),
                    value: LinearConfig::new(config.hidden, width).init(device),
                    output: LinearConfig::new(width, config.hidden).init(device),
                    heads: config.heads,
                    head_dim: config.head_dim,
                    mixed: config.precision == Precision::Bf16Mixed,
                }
            }

            pub fn source_bank_stage(&self) -> usize {
                Self::SOURCE_BANK_STAGE
            }

            pub fn heads(&self) -> usize {
                self.heads
            }

            pub fn head_dim(&self) -> usize {
                self.head_dim
            }

            pub fn info(&self) -> SparseGlobalAttentionInfo {
                SparseGlobalAttentionInfo {
                    name: Self::NAME,
                    source_bank_stage: Self::SOURCE_BANK_STAGE,
                    heads: self.heads,
                    head_dim: self.head_dim,
                }
            }

            /// `K, V` of the source bank `h: [B, T, h]`. Padded positions are masked in every read; callers zero
            /// them first so they carry no stale values.
            pub fn project_bank(&self, h: Tensor<3>) -> SourceBank {
                let profile = dre_core::profile::exp004(concat!(stringify!($name), "_project_bank"), &h)
                    .map(|profile| profile.dimensions(h.dims()[1], 0, 0));
                let bank = SourceBank {
                    key: split_heads(project(&self.key, h.clone(), self.mixed), self.heads),
                    value: split_heads(project(&self.value, h, self.mixed), self.heads),
                };
                if let Some(profile) = profile { profile.finish_many([&bank.key, &bank.value]); }
                bank
            }

            /// `Q = split_heads(RMSNorm(x) W_Q)`, `[B, heads, C, head_dim]`.
            pub fn query_heads(&self, x: Tensor<3>) -> Tensor<4> {
                split_heads(project(&self.query, self.norm.forward(x), self.mixed), self.heads)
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
    /// `S1`: relation slots read the stage-5 bank `H_early` (less transformed lexical/evidence features).
    SparseGlobalAttention1,
    source_bank_stage = 5
);

sparse_global_attention!(
    /// `S2`: graph-updated relation slots read the stage-15 bank `H_final` (deeper contextual evidence).
    SparseGlobalAttention2,
    source_bank_stage = 15
);
