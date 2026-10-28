//! Standalone SwiGLU operator `F`: original A4 blocks use 1024, the new A5 block uses 2048.
//!
//! ```text
//! F(x) = W_o (SiLU(x W_g) ⊙ (x W_v)),   W_g, W_v: [d, d_ff],  W_o: [d_ff, d]
//! ```
//!
//! No biases, so a stage has exactly `3 · d · d_ff` weights (1,572,864 at `d = 512`, `d_ff = 1024`). `W_g` is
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
    #[config(default = 512)]
    pub d_model: usize,
    /// Intermediate width `d_ff`.
    #[config(default = 1024)]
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
        let invalid = layout.valid.clone().equal_elem(0.0);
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
