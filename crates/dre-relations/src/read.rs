//! Source feature banks (spec §4) and the exact relation-to-source cross-attention reads (spec §6.4 A and C).
//!
//! Each bank is projected once per batch from `H_early` (stage 5) or `H_final` (stage 15) into
//! `K, V: [B, heads, T, head_dim]` and reused at every refinement step. A read is
//!
//! ```text
//! x' = x + W_O · softmax(Q Kᵀ / √head_dim + mask) V,     Q = W_Q · RMSNorm(x),   x: [B, C, h]
//! ```
//!
//! over **all** valid positions of the slot's own document: positions of other documents packed into the same
//! row and padding positions are masked to `-inf` before the softmax. Query length is the slot chunk size `C`.

use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;

/// `[B, T, heads·head_dim] -> [B, heads, T, head_dim]`.
pub fn split_heads(x: Tensor<3>, heads: usize) -> Tensor<4> {
    let [b, t, width] = x.dims();
    x.reshape([b, t, heads, width / heads]).swap_dims(1, 2)
}

/// `[B, heads, T, head_dim] -> [B, T, heads·head_dim]`.
pub fn merge_heads(x: Tensor<4>) -> Tensor<3> {
    let [b, heads, t, head_dim] = x.dims();
    x.swap_dims(1, 2).reshape([b, t, heads * head_dim])
}

/// Exact masked attention of `q: [B, H, C, Dh]` over `k, v: [B, H, T, Dh]`; `outside: [B, C, T]` is `true`
/// for keys a query must not see. Every query row must keep at least one key.
pub fn exact_read(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, outside: Tensor<3, Bool>) -> Tensor<4> {
    let [b, heads, c, _] = q.dims();
    let t = k.dims()[2];
    let mask = outside.unsqueeze_dim::<4>(1).expand([b, heads, c, t]);
    attention(q, k, v, Some(mask), None, AttentionModuleOptions::default())
}

/// The attention weights of [`exact_read`], `[B, H, C, T]` (masked keys get exactly 0). Used to inspect what a
/// read retrieves; the forward pass itself uses the fused attention.
pub fn read_weights(q: Tensor<4>, k: Tensor<4>, outside: Tensor<3, Bool>) -> Tensor<4> {
    let [b, heads, c, head_dim] = q.dims();
    let t = k.dims()[2];
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(1.0 / (head_dim as f64).sqrt());
    let mask = outside.unsqueeze_dim::<4>(1).expand([b, heads, c, t]);
    softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 3)
}

#[derive(Config, Debug)]
pub struct SourceBanksConfig {
    #[config(default = 512)]
    pub hidden: usize,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
}

impl SourceBanksConfig {
    pub fn init(&self, device: &Device) -> SourceBanks {
        let width = self.heads * self.head_dim;
        let projection = || LinearConfig::new(self.hidden, width).init(device);
        SourceBanks {
            early_key: projection(),
            early_value: projection(),
            final_key: projection(),
            final_value: projection(),
            heads: self.heads,
        }
    }
}

/// The two distinct learned bank projections (early and final).
#[derive(Module, Debug)]
pub struct SourceBanks {
    pub early_key: Linear,
    pub early_value: Linear,
    pub final_key: Linear,
    pub final_value: Linear,
    heads: usize,
}

/// Projected banks, `[B, heads, T, head_dim]` each; computed once per batch.
#[derive(Debug, Clone)]
pub struct ProjectedBanks {
    pub early_key: Tensor<4>,
    pub early_value: Tensor<4>,
    pub final_key: Tensor<4>,
    pub final_value: Tensor<4>,
}

impl ProjectedBanks {
    pub fn without_autodiff(&self) -> Self {
        Self {
            early_key: self.early_key.clone().inner(),
            early_value: self.early_value.clone().inner(),
            final_key: self.final_key.clone().inner(),
            final_value: self.final_value.clone().inner(),
        }
    }
}

impl SourceBanks {
    /// Projects both banks. Padded positions are zeroed first (they are also masked in every read).
    pub fn forward(&self, h_early: Tensor<3>, h_final: Tensor<3>, valid: Tensor<3>) -> ProjectedBanks {
        let h_early = h_early * valid.clone();
        let h_final = h_final * valid;
        ProjectedBanks {
            early_key: split_heads(self.early_key.forward(h_early.clone()), self.heads),
            early_value: split_heads(self.early_value.forward(h_early), self.heads),
            final_key: split_heads(self.final_key.forward(h_final.clone()), self.heads),
            final_value: split_heads(self.final_value.forward(h_final), self.heads),
        }
    }
}

#[derive(Config, Debug)]
pub struct GlobalReadConfig {
    #[config(default = 512)]
    pub hidden: usize,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
}

impl GlobalReadConfig {
    pub fn init(&self, device: &Device) -> GlobalRead {
        let width = self.heads * self.head_dim;
        GlobalRead {
            norm: RmsNormConfig::new(self.hidden).init(device),
            query: LinearConfig::new(self.hidden, width).init(device),
            output: LinearConfig::new(width, self.hidden).init(device),
            heads: self.heads,
        }
    }
}

/// One pre-norm residual cross-attention read from slot queries into a projected bank.
#[derive(Module, Debug)]
pub struct GlobalRead {
    pub norm: RmsNorm,
    pub query: Linear,
    pub output: Linear,
    heads: usize,
}

impl GlobalRead {
    /// `Q = W_Q · RMSNorm(x)` split into heads: `[B, heads, C, head_dim]`.
    pub fn query_heads(&self, x: Tensor<3>) -> Tensor<4> {
        split_heads(self.query.forward(self.norm.forward(x)), self.heads)
    }

    /// `x + W_O · read`, `x: [B, C, h]`, `outside: [B, C, T]`.
    pub fn forward(&self, x: Tensor<3>, key: Tensor<4>, value: Tensor<4>, outside: Tensor<3, Bool>) -> Tensor<3> {
        let q = self.query_heads(x.clone());
        let read = merge_heads(exact_read(q, key, value, outside));
        x + self.output.forward(read)
    }
}
