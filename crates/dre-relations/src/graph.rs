//! Relation-graph interaction among slots (spec §6.4 B): one graph-neighbor attention followed by one nonlinear
//! relation update, both pre-norm residual.
//!
//! ```text
//! a' = a + W_o · Σ_{j ∈ N(i)} softmax_j(q_i·k_j / √head_dim) v_j,     q, k, v = W_{q,k,v} RMSNorm(a)
//! â  = a' + W_2 · SiLU(W_1 · RMSNorm(a'))                             W_1: [h, d_graph], W_2: [d_graph, h]
//! ```
//!
//! `N(i)` is the explicit neighbor list of the slot plan: every slot of the same document that shares the subject
//! or the object entity with slot `i`, `i` included. It is gathered, so the cost is `O(M · degree · h)`; there is no
//! neighbor cap. The graph runs over all slots of the batch at once, so slot chunking never cuts an edge.

use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;

use crate::read::{merge_heads, split_heads};

#[derive(Config, Debug)]
pub struct GraphMixerConfig {
    #[config(default = 512)]
    pub hidden: usize,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
    /// `d_graph`: width of the nonlinear relation update.
    #[config(default = 512)]
    pub graph_hidden: usize,
}

impl GraphMixerConfig {
    pub fn init(&self, device: &Device) -> GraphMixer {
        let width = self.heads * self.head_dim;
        GraphMixer {
            norm: RmsNormConfig::new(self.hidden).init(device),
            query: LinearConfig::new(self.hidden, width).init(device),
            key: LinearConfig::new(self.hidden, width).init(device),
            value: LinearConfig::new(self.hidden, width).init(device),
            output: LinearConfig::new(width, self.hidden).init(device),
            update_norm: RmsNormConfig::new(self.hidden).init(device),
            update_in: LinearConfig::new(self.hidden, self.graph_hidden).init(device),
            update_out: LinearConfig::new(self.graph_hidden, self.hidden).init(device),
            heads: self.heads,
            head_dim: self.head_dim,
        }
    }
}

#[derive(Module, Debug)]
pub struct GraphMixer {
    pub norm: RmsNorm,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    pub update_norm: RmsNorm,
    pub update_in: Linear,
    pub update_out: Linear,
    heads: usize,
    head_dim: usize,
}

impl GraphMixer {
    /// `x: [B, M, h]`; `neighbors: [B·M, D]` flat slot indices, `neighbor_missing: [B·M, D]` (`true` = absent).
    pub fn forward(&self, x: Tensor<3>, neighbors: Tensor<2, Int>, neighbor_missing: Tensor<2, Bool>) -> Tensor<3> {
        let [b, m, h] = x.dims();
        let [n, degree] = neighbors.dims();
        let (heads, head_dim) = (self.heads, self.head_dim);
        let normed = self.norm.forward(x.clone()).reshape([n, h]);
        let q = self.query.forward(normed.clone()).reshape([n, 1, heads, head_dim]);
        let flat_neighbors = neighbors.reshape([n * degree]);
        let k = self.key.forward(normed.clone()).select(0, flat_neighbors.clone()).reshape([n, degree, heads, head_dim]);
        let v = self.value.forward(normed).select(0, flat_neighbors).reshape([n, degree, heads, head_dim]);

        let scores = (q * k).sum_dim(3).reshape([n, degree, heads]).mul_scalar(1.0 / (head_dim as f64).sqrt());
        let mask = neighbor_missing.unsqueeze_dim::<3>(2).expand([n, degree, heads]);
        let weights = softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 1).unsqueeze_dim::<4>(3);
        let message = (weights * v).sum_dim(1).reshape([b, m, heads * head_dim]);
        self.update(x + self.output.forward(message))
    }

    /// Dense masked version (`[B, M, M]` neighbor matrix, `true` = neighbor). A small-`M` test oracle only.
    pub fn forward_dense(&self, x: Tensor<3>, adjacency: Tensor<3, Bool>) -> Tensor<3> {
        let [b, m, _] = x.dims();
        let normed = self.norm.forward(x.clone());
        let q = split_heads(self.query.forward(normed.clone()), self.heads);
        let k = split_heads(self.key.forward(normed.clone()), self.heads);
        let v = split_heads(self.value.forward(normed), self.heads);
        let mask = adjacency.bool_not().unsqueeze_dim::<4>(1).expand([b, self.heads, m, m]);
        let message = merge_heads(attention(q, k, v, Some(mask), None, AttentionModuleOptions::default()));
        self.update(x + self.output.forward(message))
    }

    fn update(&self, x: Tensor<3>) -> Tensor<3> {
        let hidden = silu(self.update_in.forward(self.update_norm.forward(x.clone())));
        x + self.update_out.forward(hidden)
    }
}
