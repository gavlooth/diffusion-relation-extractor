//! Relation-graph interaction among slots (spec §6.4 B): one graph-neighbor attention followed by one nonlinear
//! relation update, both pre-norm residual.
//!
//! ```text
//! a' = a + W_o · Σ_{j ∈ N(i)} softmax_j(q_i·k_j / √head_dim) v_j,     q, k, v = W_{q,k,v} RMSNorm(a)
//! â  = a' + W_2 · SiLU(W_1 · RMSNorm(a'))                             W_1: [h, d_graph], W_2: [d_graph, h]
//! ```
//!
//! `N(i)` contains every real slot of the same document exactly once, including self.
//! Physical padding has a private self edge; endpoint values do not determine connectivity.
//! Fused CSR attention costs `O(edges · h)` without expanding keys/values to `[slots,degree,h]`.
//! Backward retains projected Q/K/V, output and separate FP32 maximum/shifted-total statistics
//! (`O(slots · heads)`), reconstructing `exp(score - maximum) / total` without score clipping.
//! There is no neighbor cap or dropped same-document slot edge.

use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use dre_core::{Precision, project};

use crate::read::{exact_read, merge_heads, split_heads};
use crate::graph_attention::entity_graph_attention;
use crate::plan::SlotTensors;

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
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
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
            mixed: self.precision == Precision::Bf16Mixed,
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
    mixed: bool,
}

impl GraphMixer {
    /// `x: [B, M, h]`; the field reference supplies complete-document/private-padding CSR edges.
    pub fn forward(&self, x: Tensor<3>, slots: &SlotTensors) -> Tensor<3> {
        self.forward_impl(x, slots, None)
    }

    /// Blend complete-document attention with its exact self-only message, sharing Q/K/V.
    /// Simplification R23 (design choice): one document-independent scalar shares cross-slot interaction
    /// strength across slots/heads instead of learning a separate gate per query/head.
    pub fn forward_with_interaction(&self, x: Tensor<3>, slots: &SlotTensors, interaction: Tensor<1>) -> Tensor<3> {
        self.forward_impl(x, slots, Some(interaction))
    }

    fn forward_impl(&self, x: Tensor<3>, slots: &SlotTensors, interaction: Option<Tensor<1>>) -> Tensor<3> {
        let _profile = dre_core::profile::component("graph_attention_update", || x.device());
        let [b, m, h] = x.dims();
        let n = b * m;
        let profile = dre_core::profile::exp004("graph_attention_update", &x)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let projection_profile = dre_core::profile::exp004("graph_qkv_projection", &x)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let normed = self.norm.forward(x.clone()).reshape([n, h]);
        let q = project(&self.query, normed.clone(), self.mixed).reshape([n, self.heads, self.head_dim]);
        let k = project(&self.key, normed.clone(), self.mixed).reshape([n, self.heads, self.head_dim]);
        let v = project(&self.value, normed, self.mixed).reshape([n, self.heads, self.head_dim]);
        if let Some(profile) = projection_profile { profile.finish_many([&q, &k, &v]); }
        let attention_profile = dre_core::profile::exp004("graph_csr_attention", &q)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let self_message = interaction.as_ref().map(|_| v.clone().reshape([b, m, self.heads * self.head_dim]));
        let message = entity_graph_attention(q, k, v, slots).reshape([b, m, self.heads * self.head_dim]);
        let message = match (self_message, interaction) {
            (Some(own), Some(gamma)) => own.clone() + (message - own) * gamma.reshape([1, 1, 1]),
            _ => message,
        };
        if let Some(profile) = attention_profile { profile.finish(&message); }
        let update_profile = dre_core::profile::exp004("graph_output_update", &message)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let output = self.update(x + project(&self.output, message, self.mixed));
        if let Some(profile) = update_profile { profile.finish(&output); }
        if let Some(profile) = profile { profile.finish(&output); }
        output
    }

    /// Dense masked version (`[B, M, M]` neighbor matrix, `true` = neighbor). A small-`M` test oracle only.
    pub fn forward_dense(&self, x: Tensor<3>, adjacency: Tensor<3, Bool>) -> Tensor<3> {
        let normed = self.norm.forward(x.clone());
        let q = split_heads(project(&self.query, normed.clone(), self.mixed), self.heads);
        let k = split_heads(project(&self.key, normed.clone(), self.mixed), self.heads);
        let v = split_heads(project(&self.value, normed, self.mixed), self.heads);
        let message = merge_heads(exact_read(q, k, v, adjacency.bool_not()));
        self.update(x + project(&self.output, message, self.mixed))
    }

    fn update(&self, x: Tensor<3>) -> Tensor<3> {
        let hidden = silu(project(&self.update_in, self.update_norm.forward(x.clone()), self.mixed));
        x + project(&self.update_out, hidden, self.mixed)
    }
}
