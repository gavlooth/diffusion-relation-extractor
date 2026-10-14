use burn::nn::{Linear, LinearConfig, RotaryEncoding, RotaryEncodingConfig};
use burn::prelude::*;
use dre_core::BatchLayout;

/// Dimensions for the document-local attention mixer.
#[derive(Config, Debug)]
pub struct LocalAttentionConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    /// Number of attention heads.
    #[config(default = 8)]
    pub heads: usize,
    /// Width of each attention head.
    #[config(default = 64)]
    pub head_dim: usize,
    /// Maximum token distance in either direction.
    #[config(default = 128)]
    pub radius: usize,
    /// Model width.
    #[config(default = 512)]
    pub d: usize,
}

impl LocalAttentionConfig {
    /// Initializes the projection and rotary parameters.
    pub fn init(&self, device: &Device) -> LocalAttention {
        assert_eq!(self.d, self.heads * self.head_dim, "model width must equal heads times head width");
        LocalAttention {
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            query: LinearConfig::new(self.d, self.d).init(device),
            key: LinearConfig::new(self.d, self.d).init(device),
            value: LinearConfig::new(self.d, self.d).init(device),
            output: LinearConfig::new(self.d, self.d).init(device),
            rotary: RotaryEncodingConfig::new(4096, self.head_dim).init(device),
            heads: self.heads,
            head_dim: self.head_dim,
            radius: self.radius,
            d: self.d,
        }
    }
}

/// Multi-head bidirectional local attention.
#[derive(Module, Debug)]
pub struct LocalAttention {
    mixed: bool,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    rotary: RotaryEncoding,
    heads: usize,
    head_dim: usize,
    radius: usize,
    d: usize,
}

impl LocalAttention {
    /// Projects, rotates, attends within each document, then projects to model width.
    pub fn forward(&self, u: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        let [batch, tokens, width] = u.dims();
        assert_eq!([batch, tokens, width], [layout.host.batch(), layout.host.tokens(), self.d]);
        assert_eq!(self.heads * self.head_dim, self.d);
        let shape = [batch, tokens, self.heads, self.head_dim];
        let q = dre_core::project(&self.query, u.clone(), self.mixed).reshape(shape).swap_dims(1, 2);
        let k = dre_core::project(&self.key, u.clone(), self.mixed).reshape(shape).swap_dims(1, 2);
        let v = dre_core::project(&self.value, u, self.mixed).reshape(shape).swap_dims(1, 2);
        let q = self.rotate_documents(q, layout);
        let k = self.rotate_documents(k, layout);
        // BF16 local-kernel storage failed the original f64 cancellation fixture.
        // Keep just this kernel boundary FP32; the dense projections remain mixed.
        // See docs/references/precision.md for the measured gate.
        let attended = crate::kernel::windowed_attention(q, k, v, layout, self.radius);
        let merged = attended.swap_dims(1, 2).reshape([batch, tokens, self.d]);
        dre_core::project(&self.output, merged, self.mixed) * layout.valid.clone()
    }

    fn rotate_documents(&self, x: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
        let mut result = Tensor::zeros(x.shape(), &x.device());
        for (b, documents) in layout.host.documents_per_row().iter().enumerate() {
            let mut start = 0usize;
            for &length in documents {
                let end = start + length;
                let piece = x.clone().slice([b..b + 1, 0..self.heads, start..end, 0..self.head_dim]);
                let rotated = self.rotary.forward(piece);
                result = result.slice_assign([b..b + 1, 0..self.heads, start..end, 0..self.head_dim], rotated);
                start = end;
            }
        }
        result
    }
}
