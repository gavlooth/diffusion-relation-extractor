//! Local source attention with document-local global relay positions.

use burn::nn::{Linear, LinearConfig, RotaryEncoding, RotaryEncodingConfig};
use burn::prelude::*;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use dre_core::BatchLayout;

#[derive(Config, Debug)]
pub struct LocalGlobalRelayAttentionConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
    #[config(default = 128)]
    pub radius: usize,
    #[config(default = 512)]
    pub d: usize,
}

impl LocalGlobalRelayAttentionConfig {
    pub fn init(&self, device: &Device) -> LocalGlobalRelayAttention {
        assert_eq!(self.d, self.heads * self.head_dim);
        LocalGlobalRelayAttention {
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            source_query: LinearConfig::new(self.d, self.d).init(device),
            source_key: LinearConfig::new(self.d, self.d).init(device),
            source_value: LinearConfig::new(self.d, self.d).init(device),
            source_output: LinearConfig::new(self.d, self.d).init(device),
            relay_query: LinearConfig::new(self.d, self.d).init(device),
            relay_key: LinearConfig::new(self.d, self.d).init(device),
            relay_value: LinearConfig::new(self.d, self.d).init(device),
            relay_output: LinearConfig::new(self.d, self.d).init(device),
            rotary: RotaryEncodingConfig::new(4096, self.head_dim).init(device),
            heads: self.heads,
            head_dim: self.head_dim,
            radius: self.radius,
            d: self.d,
        }
    }
}

/// Hybrid local/global attention. Source outputs use the CubeCL online-softmax window kernel; its score storage
/// is linear in source length and never forms a source `T×T` matrix. Relay queries use per-document Burn attention.
#[derive(Module, Debug)]
pub struct LocalGlobalRelayAttention {
    mixed: bool,
    source_query: Linear,
    source_key: Linear,
    source_value: Linear,
    source_output: Linear,
    relay_query: Linear,
    relay_key: Linear,
    relay_value: Linear,
    relay_output: Linear,
    rotary: RotaryEncoding,
    heads: usize,
    head_dim: usize,
    radius: usize,
    d: usize,
}

impl LocalGlobalRelayAttention {
    /// Inputs are source readouts `[B,T,d]` and document-indexed relay readouts `[D,16,d]`.
    /// Outputs have the same respective shapes. The host document ordering indexes relay rows.
    pub fn forward(&self, source: Tensor<3>, relays: Tensor<3>, layout: &BatchLayout) -> (Tensor<3>, Tensor<3>) {
        let [batch, tokens, width] = source.dims();
        let [documents, relay_count, relay_width] = relays.dims();
        assert_eq!([batch, tokens, width], [layout.host.batch(), layout.host.tokens(), self.d]);
        assert_eq!(relay_width, self.d);
        assert_eq!(relay_count, 16);
        assert_eq!(documents, layout.host.documents_per_row().iter().map(Vec::len).sum::<usize>());
        assert_eq!(self.heads * self.head_dim, self.d);

        let shape = [batch, tokens, self.heads, self.head_dim];
        let source_q = dre_core::project(&self.source_query, source.clone(), self.mixed).reshape(shape).swap_dims(1, 2);
        let source_k = dre_core::project(&self.source_key, source.clone(), self.mixed).reshape(shape).swap_dims(1, 2);
        let source_v = dre_core::project(&self.source_value, source, self.mixed).reshape(shape).swap_dims(1, 2);
        let relay_shape = [documents, relay_count, self.heads, self.head_dim];
        let source_q = self.rotate_documents(source_q, layout);
        let source_k = self.rotate_documents(source_k, layout);
        let relay_q = dre_core::project(&self.relay_query, relays.clone(), self.mixed).reshape(relay_shape).swap_dims(1, 2);
        let relay_k = dre_core::project(&self.relay_key, relays.clone(), self.mixed).reshape(relay_shape).swap_dims(1, 2);
        let relay_v = dre_core::project(&self.relay_value, relays, self.mixed).reshape(relay_shape).swap_dims(1, 2);

        assert_eq!(self.radius, 128);
        let dtype = if self.mixed { burn::tensor::DType::BF16 } else { burn::tensor::DType::F32 };
        let (source_outputs, _) = crate::relay_attention_kernel::run_relay_windowed_attention(
            source_q.clone().cast(dtype), source_k.clone().cast(dtype), source_v.clone().cast(dtype),
            relay_k.clone().cast(dtype), relay_v.clone().cast(dtype), layout,
        );
        let mut relay_outputs = Vec::with_capacity(documents);
        let mut document_index = 0;
        for (row, row_documents) in layout.host.documents_per_row().iter().enumerate() {
            let mut start = 0usize;
            for &length in row_documents {
                let end = start + length;
                let keys = source_k.clone().slice([row..row + 1, 0..self.heads, start..end, 0..self.head_dim]);
                let values = source_v.clone().slice([row..row + 1, 0..self.heads, start..end, 0..self.head_dim]);
                let global_k = relay_k.clone().slice([document_index..document_index + 1, 0..self.heads, 0..relay_count, 0..self.head_dim]);
                let global_v = relay_v.clone().slice([document_index..document_index + 1, 0..self.heads, 0..relay_count, 0..self.head_dim]);
                let query = relay_q.clone().slice([document_index..document_index + 1, 0..self.heads, 0..relay_count, 0..self.head_dim]);
                let all_k = Tensor::cat(vec![keys, global_k], 2);
                let all_v = Tensor::cat(vec![values, global_v], 2);
                relay_outputs.push(attention(query, all_k, all_v, None, None, AttentionModuleOptions::default()));
                document_index += 1;
                start = end;
            }
        }
        let source_merged = source_outputs.cast(burn::tensor::DType::F32).swap_dims(1, 2).reshape([batch, tokens, self.d]);
        let source_output = dre_core::project(&self.source_output, source_merged, self.mixed) * layout.valid.clone();
        let relay_merged = Tensor::cat(relay_outputs, 0).swap_dims(1, 2).reshape([documents, relay_count, self.d]);
        (source_output, dre_core::project(&self.relay_output, relay_merged, self.mixed))
    }

    fn rotate_documents(&self, x: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
        let mut result = Tensor::zeros(x.shape(), &x.device());
        for (row, row_documents) in layout.host.documents_per_row().iter().enumerate() {
            let mut start = 0usize;
            for &length in row_documents {
                let end = start + length;
                let piece = x.clone().slice([row..row + 1, 0..self.heads, start..end, 0..self.head_dim]);
                let rotated = self.rotary.forward(piece);
                result = result.slice_assign([row..row + 1, 0..self.heads, start..end, 0..self.head_dim], rotated);
                start = end;
            }
        }
        result
    }
}
