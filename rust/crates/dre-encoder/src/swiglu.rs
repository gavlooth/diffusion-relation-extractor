//! Standalone SwiGLU operator `F`: current blocks use1536, with3072 in the final A5 block.
//!
//! ```text
//! F(x) = W_o (SiLU(x W_g) ⊙ (x W_v)),   W_g, W_v: [d, d_ff],  W_o: [d_ff, d]
//! ```
//!
//! No biases, so a stage has exactly `3 · d · d_ff` weights (2,949,120 at `d = 640`, `d_ff = 1536`). `W_g` is
//! `nn::SwiGlu::linear_inner` (the SiLU branch), `W_v` is `nn::SwiGlu::linear_outer`. Initialization is the
//! Burn default of both modules: `U(−1/√fan_in, 1/√fan_in)`.

use burn::nn::{Linear, LinearConfig, SwiGlu, SwiGluConfig};
use burn::prelude::*;
use dre_core::BatchLayout;

#[derive(Config, Debug)]
pub struct SwiGluStageConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    /// Input and output width `d`.
    #[config(default = 640)]
    pub d_model: usize,
    /// Intermediate width `d_ff`.
    #[config(default = 1536)]
    pub d_ff: usize,
}

impl SwiGluStageConfig {
    pub fn init(&self, device: &Device) -> SwiGluStage {
        SwiGluStage {
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            gate_value: SwiGluConfig::new(self.d_model, self.d_ff).with_bias(false).init(device),
            output: LinearConfig::new(self.d_ff, self.d_model).with_bias(false).init(device),
        }
    }
}

/// `[B, T, d] → [B, T, d]`, applied per position.
#[derive(Module, Debug)]
pub struct SwiGluStage {
    mixed: bool,
    /// `W_g` (`linear_inner`) and `W_v` (`linear_outer`), both `[d, d_ff]`.
    pub gate_value: SwiGlu,
    /// `W_o: [d_ff, d]`.
    pub output: Linear,
}

impl SwiGluStage {
    /// Padded positions of the output are exactly 0.
    pub fn forward(&self, u: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        // Invalid positions must not enter projections or SiLU, even when their input is NaN.
        let invalid = layout.invalid.clone();
        let shape = u.dims();
        let u = u.mask_fill(invalid.clone().expand(shape), 0.0);
        let gate = dre_core::project(&self.gate_value.linear_inner, u.clone(), self.mixed);
        let value = dre_core::project(&self.gate_value.linear_outer, u, self.mixed);
        let product = burn::tensor::activation::silu(gate) * value;
        let output = dre_core::project(&self.output, product, self.mixed);
        let shape = output.dims();
        output.mask_fill(invalid.expand(shape), 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Param;
    use dre_core::DocumentLayout;

    #[test]
    fn wave5c_swiglu_cached_mask_isolates_padding_cpu() {
        let device = Device::ndarray().autodiff();
        let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![1, 1]], 3), &device);
        let mut block = SwiGluStageConfig::new().with_d_model(1).with_d_ff(1).init(&device);
        block.gate_value.linear_inner.weight = Param::from_tensor(Tensor::ones([1, 1], &device));
        block.gate_value.linear_outer.weight = Param::from_tensor(Tensor::ones([1, 1], &device));
        block.output.weight = Param::from_tensor(Tensor::ones([1, 1], &device));
        let input = Tensor::<3>::from_data([[[1.0f32], [2.0], [f32::NAN]]], &device).require_grad();
        let value = block.forward(input.clone(), &layout);
        let values = value.to_data().try_to_vec_as::<f32>().unwrap();
        assert!(values[0] > 0.0 && values[1] > values[0]);
        assert_eq!(values[2], 0.0);
        let gradients = value.sum().backward();
        let dx = input.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        assert!(dx[0] > 0.0 && dx[1] > 0.0);
        assert_eq!(dx[2], 0.0);
    }
}
