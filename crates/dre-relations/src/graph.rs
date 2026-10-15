//! Relation-graph interaction among slots (spec §6.4 B): one graph-neighbor attention followed by one nonlinear
//! relation update, both pre-norm residual.
//!
//! ```text
//! a' = a + W_o · Σ_{j ∈ N(i)} softmax_j(q_i·k_j / √head_dim) v_j,     q, k, v = W_{q,k,v} RMSNorm(a)
//! â  = a' + W_2 · SiLU(W_1 · RMSNorm(a'))                             W_1: [h, d_graph], W_2: [d_graph, h]
//! ```
//!
//! `N(i)` is the exact symmetric entity-sharing graph of the slot plan, with self edges. Fused CSR attention
//! costs `O(edges · h)` without expanding keys/values to `[slots,degree,h]`. Backward recomputes probabilities
//! from FP32 LSE and retains only projected Q/K/V, output and LSE. There is no neighbor cap or dropped edge.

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
    /// `x: [B, M, h]`; the slot plan provides the exact symmetric entity-sharing CSR graph.
    pub fn forward(&self, x: Tensor<3>, slots: &SlotTensors) -> Tensor<3> {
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
        let message = entity_graph_attention(q, k, v, slots).reshape([b, m, self.heads * self.head_dim]);
        if let Some(profile) = attention_profile { profile.finish(&message); }
        let update_profile = dre_core::profile::exp004("graph_output_update", &message)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let output = self.update(x + project(&self.output, message, self.mixed));
        if let Some(profile) = update_profile { profile.finish(&output); }
        if let Some(profile) = profile { profile.finish(&output); }
        output
    }

    /// Active-query inference with cached keys/values for every original slot. CSR edges retain their
    /// original flat slot indices, including stopped neighbors; only active projections are refreshed.
    /// This is inference-only because asymmetric CSR requires a different backward transpose.
    pub fn forward_active(
        &self,
        x: Tensor<3>,
        original_indices: Tensor<1, Int>,
        offsets: Tensor<1, Int>,
        edges: Tensor<1, Int>,
        cached_keys: &mut Tensor<3>,
        cached_values: &mut Tensor<3>,
    ) -> Tensor<3> {
        use crate::graph_attention::EntityGraphOps;
        assert!(!x.device().is_autodiff(), "active graph is inference-only");
        let [b, m, h] = x.dims();
        let profile = dre_core::profile::exp004("graph_active_attention_update", &x)
            .map(|profile| profile.dimensions(0, m, edges.dims()[0]));
        let normed = self.norm.forward(x.clone()).reshape([b * m, h]);
        let q = project(&self.query, normed.clone(), self.mixed).reshape([b * m, self.heads, self.head_dim]);
        let k = project(&self.key, normed.clone(), self.mixed).reshape([b * m, self.heads, self.head_dim]);
        let v = project(&self.value, normed, self.mixed).reshape([b * m, self.heads, self.head_dim]);
        *cached_keys = cached_keys.clone().select_assign(0, original_indices.clone(), k, burn::tensor::IndexingUpdateOp::Assign);
        *cached_values = cached_values.clone().select_assign(0, original_indices, v, burn::tensor::IndexingUpdateOp::Assign);
        // Only core unit tests use a dense oracle; production stays on the fused CSR implementation.
        #[cfg(test)]
        if x.device() == Device::ndarray() {
            let key_count = cached_keys.dims()[0];
            let offsets = offsets.to_data().try_to_vec_as::<i32>().expect("test CSR offsets");
            let edges = edges.to_data().try_to_vec_as::<i32>().expect("test CSR edges");
            let mut outside = vec![true; b * m * key_count];
            for query in 0..b * m {
                for &key in &edges[offsets[query] as usize..offsets[query + 1] as usize] {
                    outside[query * key_count + key as usize] = false;
                }
            }
            let outside = Tensor::<3, Bool>::from_data(TensorData::new(outside, [1, b * m, key_count]), &x.device());
            let split = |tensor: Tensor<3>| tensor.swap_dims(0, 1).unsqueeze_dim(0);
            let message = exact_read(split(q), split(cached_keys.clone()), split(cached_values.clone()), outside)
                .swap_dims(1, 2).reshape([b, m, self.heads * self.head_dim]);
            let output = self.update(x + project(&self.output, message, self.mixed));
            if let Some(profile) = profile {profile.finish(&output);}
            return output;
        }
        let (message, _) = <burn::backend::Dispatch as EntityGraphOps>::entity_graph_forward(
            q.into_dispatch(), cached_keys.clone().into_dispatch(), cached_values.clone().into_dispatch(),
            offsets.into_dispatch(), edges.into_dispatch(),
        );
        let message = Tensor::<3>::from_dispatch(message).reshape([b, m, self.heads * self.head_dim]);
        let output = self.update(x + project(&self.output, message, self.mixed));
        if let Some(profile) = profile { profile.finish(&output); }
        output
    }

    /// Shape of a full graph cache for a learned-settlement episode.
    pub fn active_cache(&self, slots: usize, device: &Device) -> (Tensor<3>, Tensor<3>) {
        let shape = [slots, self.heads, self.head_dim];
        (Tensor::zeros(shape, device), Tensor::zeros(shape, device))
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
