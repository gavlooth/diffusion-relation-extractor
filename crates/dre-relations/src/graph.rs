//! Relation-graph interaction among slots (spec §6.4 B): one graph-neighbor attention followed by one nonlinear
//! relation update, both pre-norm residual.
//!
//! ```text
//! a' = a + W_o · Σ_{j ∈ N(i)} softmax_j(q_i·k_j / √head_dim) v_j,     q, k, v = W_{q,k,v} RMSNorm(a)
//! â  = a' + W_2 · (SiLU(W_i · RMSNorm(a')) ⊙ W_g · RMSNorm(a'))     W_i, W_g: [h, 2·d_graph], W_2: [2·d_graph, h]
//! ```
//!
//! `N(i)` contains every other real slot of the same document exactly once.
//! Singleton and padding slots use their own value directly. Endpoint values do not determine connectivity.
//! Fused CSR attention costs `O(edges · h)` without expanding keys/values to `[slots,degree,h]`.
//! Backward retains projected Q/K/V, output and separate FP32 maximum/shifted-total statistics
//! (`O(slots · heads)`), reconstructing `exp(score - maximum) / total` without score clipping.
//! There is no neighbor cap.

use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu};
use dre_core::{Precision, project};

use crate::read::split_heads;
use crate::graph_attention::{dense_graph_attention, entity_graph_attention};
use crate::plan::SlotTensors;

#[derive(Config, Debug)]
pub struct GraphMixerConfig {
    #[config(default = 512)]
    pub hidden: usize,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
    /// `d_graph`: reference width, doubled for the SwiGLU relation update.
    #[config(default = 512)]
    pub graph_hidden: usize,
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
}

impl GraphMixerConfig {
    pub fn init(&self, device: &Device) -> GraphMixer {
        let width = self.heads * self.head_dim;
        let update_width = 2 * self.graph_hidden;
        GraphMixer {
            norm: RmsNormConfig::new(self.hidden).init(device),
            query: LinearConfig::new(self.hidden, width).init(device),
            key: LinearConfig::new(self.hidden, width).init(device),
            value: LinearConfig::new(self.hidden, width).init(device),
            gate: LinearConfig::new(self.hidden, self.heads).with_initializer(Initializer::Zeros).init(device),
            output: LinearConfig::new(width, self.hidden).init(device),
            update_norm: RmsNormConfig::new(self.hidden).init(device),
            update_in: LinearConfig::new(self.hidden, update_width).init(device),
            update_gate: LinearConfig::new(self.hidden, update_width).init(device),
            update_out: LinearConfig::new(update_width, self.hidden).init(device),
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
    /// Per-slot, per-head cross-slot interaction gate (removes R23 single scalar):
    /// initialized to 0 so sigmoid(0) = 0.5 at step 0, allowing each head to specialize
    /// in cross-slot deduplication/partitioning or self-refinement.
    pub gate: Linear,
    pub output: Linear,
    pub update_norm: RmsNorm,
    pub update_in: Linear,
    pub update_gate: Linear,
    pub update_out: Linear,
    heads: usize,
    head_dim: usize,
    mixed: bool,
}

impl GraphMixer {
    /// `x: [B, M, h]`; the field reference supplies other-slot rows and private self edges.
    pub fn forward(&self, x: Tensor<3>, slots: &SlotTensors) -> Tensor<3> {
        let _profile = dre_core::profile::component("graph_attention_update", || x.device());
        let [b, m, h] = x.dims();
        let n = b * m;
        if n == 0 { return x; }
        let profile = dre_core::profile::exp004("graph_attention_update", &x)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let projection_profile = dre_core::profile::exp004("graph_qkv_projection", &x)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let normed = self.norm.forward(x.clone()).reshape([n, h]);
        let q = project(&self.query, normed.clone(), self.mixed).reshape([n, self.heads, self.head_dim]);
        let k = project(&self.key, normed.clone(), self.mixed).reshape([n, self.heads, self.head_dim]);
        let v = project(&self.value, normed.clone(), self.mixed).reshape([n, self.heads, self.head_dim]);
        let gate = project(&self.gate, normed, self.mixed).reshape([n, self.heads, 1]);
        if let Some(profile) = projection_profile { profile.finish_many([&q, &k, &v]); }
        let attention_profile = dre_core::profile::exp004("graph_csr_attention", &q)
            .map(|profile| profile.dimensions(slots.tokens, m, slots.graph_edges.dims()[0]));
        let (attended, own_only) = entity_graph_attention(q, k, v.clone(), slots);
        let message = mix_with_own(v, attended, gate, own_only).reshape([b, m, self.heads * self.head_dim]);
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
        let [b, m, _] = x.dims();
        if b * m == 0 { return x; }
        let normed = self.norm.forward(x.clone());
        let q = split_heads(project(&self.query, normed.clone(), self.mixed), self.heads);
        let k = split_heads(project(&self.key, normed.clone(), self.mixed), self.heads);
        let v = split_heads(project(&self.value, normed.clone(), self.mixed), self.heads);
        let gate = project(&self.gate, normed, self.mixed).reshape([b * m, self.heads, 1]);
        let diagonal = Tensor::<2>::eye(m, &x.device()).equal_elem(1.0).reshape([1, m, m]).expand([b, m, m]);
        let neighbors = adjacency.bool_and(diagonal.clone().bool_not());
        let no_neighbors = neighbors.clone().any_dim(2).bool_not();
        let outside = neighbors.bool_or(diagonal.bool_and(no_neighbors.clone().expand([b, m, m]))).bool_not();
        let own_only = no_neighbors.reshape([b, m]);
        let attended = dense_graph_attention(q, k, v.clone(), outside, own_only.clone());
        let flatten = |values: Tensor<4>| values.swap_dims(1, 2).reshape([b * m, self.heads, self.head_dim]);
        let message = mix_with_own(flatten(v), flatten(attended), gate, own_only)
            .reshape([b, m, self.heads * self.head_dim]);
        self.update(x + project(&self.output, message, self.mixed))
    }

    fn update(&self, x: Tensor<3>) -> Tensor<3> {
        let normalized = self.update_norm.forward(x.clone());
        let hidden = silu(project(&self.update_in, normalized.clone(), self.mixed))
            * project(&self.update_gate, normalized, self.mixed);
        x + project(&self.update_out, hidden, self.mixed)
    }
}

fn mix_with_own(own: Tensor<3>, attended: Tensor<3>, gate: Tensor<3>, own_only: Tensor<2, Bool>) -> Tensor<3> {
    let [slots, heads, width] = own.dims();
    let own_only = own_only.reshape([slots, 1, 1]);
    let gate = sigmoid(gate.mask_fill(own_only.clone().expand([slots, heads, 1]), 0.0));
    let skip = own_only.expand([slots, heads, width]);
    let mixed_own = own.clone().mask_fill(skip.clone(), 0.0);
    let mixed = mixed_own.clone() + (attended.mask_fill(skip.clone(), 0.0) - mixed_own) * gate;
    mixed.mask_where(skip, own)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave5b_graph_swiglu_doubles_width_and_preserves_a_warm_start_cpu() {
        let device = Device::cpu();
        let mut graph = GraphMixerConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
            .with_graph_hidden(4).init(&device);
        assert_eq!(graph.update_in.weight.val().dims(), [4, 8]);
        assert_eq!(graph.update_gate.weight.val().dims(), [4, 8]);
        assert_eq!(graph.update_out.weight.val().dims(), [8, 4]);
        let linear = |weight: Tensor<2>, bias: Tensor<1>| Linear {
            weight: burn::module::Param::from_tensor(weight),
            bias: Some(burn::module::Param::from_tensor(bias)),
        };
        let weight = Tensor::<1, Int>::arange(0..16, &device).float().reshape([4, 4]) / 16.0;
        let bias = Tensor::<1, Int>::arange(0..4, &device).float() / 4.0;
        let input = Tensor::<1, Int>::arange(0..8, &device).float().reshape([1, 2, 4]) / 8.0;
        let old_in = linear(weight.clone(), bias.clone());
        let old_out = linear(weight.clone(), bias.clone());
        let expected = input.clone()
            + old_out.forward(silu(old_in.forward(graph.update_norm.forward(input.clone()))));

        graph.update_in = linear(Tensor::cat(vec![weight.clone(), Tensor::ones([4, 4], &device)], 1),
            Tensor::cat(vec![bias.clone(), Tensor::zeros([4], &device)], 0));
        graph.update_gate = linear(Tensor::zeros([4, 8], &device), Tensor::ones([8], &device));
        graph.update_out = linear(Tensor::cat(vec![weight, Tensor::zeros([4, 4], &device)], 0), bias);
        let read = |tensor: Tensor<3>| tensor.to_data().try_to_vec_as::<f32>().unwrap();
        let actual = read(graph.update(input.clone()));
        for (a, e) in actual.iter().zip(read(expected)) {
            assert!((*a - e).abs() < 1e-6, "{a} != {e}");
        }
        graph.update_gate.bias = Some(burn::module::Param::from_tensor(Tensor::zeros([8], &device)));
        assert_ne!(actual, read(graph.update(input)));
    }

    #[test]
    fn h151_off_diagonal_own_mix_has_exact_value_and_gradient_cpu() {
        let device = Device::ndarray().autodiff();
        let tensor = |values: Vec<f32>| Tensor::<3>::from_data(TensorData::new(values, [2, 1, 1]), &device).require_grad();
        let own = tensor(vec![-0.0, 2.0]);
        let attended = tensor(vec![f32::NAN, 6.0]);
        let gate = tensor(vec![f32::NAN, 0.0]);
        let own_only = crate::plan::boolean(vec![true, false], [1, 2], &device);
        let mixed = mix_with_own(own.clone(), attended.clone(), gate.clone(), own_only);
        let values = mixed.to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(values[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(values[1], 4.0);
        let gradients = mixed.sum().backward();
        for (tensor, expected) in [(own, [1.0, 0.5]), (attended, [0.0, 0.5]), (gate, [0.0, 1.0])] {
            assert_eq!(tensor.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(), expected);
        }
    }
}
