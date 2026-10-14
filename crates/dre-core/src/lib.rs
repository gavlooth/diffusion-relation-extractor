//! Shared types every encoder operator uses: the GPU device and the layout of documents inside a padded batch.
//!
//! A batch is `[B, T]` token positions. Each row holds one or more documents packed back to back, followed by
//! padding. Every operator must keep documents separate: no information may cross from one document to another,
//! and padded positions must not influence any valid position.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
#[cfg(not(feature = "cuda"))]
use burn::tensor::DeviceKind;

/// Selects storage and projection arithmetic; sensitive reductions remain FP32.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    #[default]
    Fp32,
    Bf16Mixed,
}

impl Precision {
    pub fn dtype(self) -> DType {
        match self {
            Self::Fp32 => DType::F32,
            Self::Bf16Mixed => DType::BF16,
        }
    }
}

/// Explicit mixed projection with FP32 master parameters and bias/reduction boundary.
/// The casts remain in the autodiff graph, so gradients return to the FP32 parameters.
pub fn project<const D: usize>(layer: &burn::nn::Linear, input: Tensor<D>, mixed: bool) -> Tensor<D> {
    if !mixed {
        return layer.forward(input);
    }
    let output = burn::tensor::module::linear(
        input.cast(DType::BF16),
        layer.weight.val().cast(DType::BF16),
        None,
    ).cast(DType::F32);
    match &layer.bias {
        Some(bias) => output + bias.val().unsqueeze(),
        None => output,
    }
}

/// CUDA device 0 with `cuda`; otherwise the default Vulkan integrated adapter.
pub fn gpu_device() -> Device {
    static CUBECL_ENVIRONMENT: std::sync::Once = std::sync::Once::new();
    CUBECL_ENVIRONMENT.call_once(|| {
        use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};

        // Kernel selection changed: never reuse Vulkan subgroup choices or CUDA
        // matmul tuning that silently lowered FP32 operands to TF32.
        let suffix = if cfg!(feature = "cuda") { "-dre-cuda-ieee-f32-v1" } else { "-dre-plane-width-1" };
        let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
        #[cfg(feature = "cuda")]
        {
            // One backing allocator only: CUDA's async pool can reserve memory
            // outside the byte count enforced by our CubeCL allocation budget.
            config.memory.cuda.allocator = burn::cubecl::config::memory::CudaAllocator::Sync;
        }
        config.environment.name.push_str(suffix);
        if !CubeClRuntimeConfig::try_set(config) {
            #[cfg(feature = "cuda")]
            assert!(
                matches!(CubeClRuntimeConfig::get().memory.cuda.allocator, burn::cubecl::config::memory::CudaAllocator::Sync),
                "CUDA allocation safety requires the synchronous backing allocator before runtime initialization"
            );
            let mut name = CubeClRuntimeConfig::get().environment.name.clone();
            name.push_str(suffix);
            burn::cubecl::environment::activate(name);
        }
    });
    #[cfg(feature = "cuda")]
    { Device::cuda(0) }
    #[cfg(not(feature = "cuda"))]
    { Device::vulkan(DeviceKind::IntegratedGpu(0)) }
}

/// Document layout of a `[B, T]` batch, kept both on the host (for kernels and planners) and on the device.
///
/// For a valid position `t` in row `b`, `doc_start[b][t]` and `doc_end[b][t]` are the first and last positions of
/// the document containing `t` (inclusive). Padded positions have `doc_start = t` and `doc_end = t - 1`, so
/// `doc_end < doc_start` marks padding.
#[derive(Debug, Clone)]
pub struct DocumentLayout {
    batch: usize,
    tokens: usize,
    /// Lengths of the documents packed into each row, in order.
    documents_per_row: Vec<Vec<usize>>,
}

impl DocumentLayout {
    /// One document per row with the given lengths; `tokens` is the padded row length.
    pub fn one_document_per_row(lengths: &[usize], tokens: usize) -> Self {
        Self::packed(lengths.iter().map(|&length| vec![length]).collect(), tokens)
    }

    /// Several documents per row, packed from position 0; the rest of each row is padding.
    pub fn packed(documents_per_row: Vec<Vec<usize>>, tokens: usize) -> Self {
        for (row, documents) in documents_per_row.iter().enumerate() {
            let used: usize = documents.iter().sum();
            assert!(used <= tokens, "row {row} holds {used} tokens but rows have {tokens} positions");
            assert!(documents.iter().all(|&length| length > 0), "row {row} has an empty document");
        }
        Self { batch: documents_per_row.len(), tokens, documents_per_row }
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn documents_per_row(&self) -> &[Vec<usize>] {
        &self.documents_per_row
    }

    /// Host copy of `(doc_start, doc_end)` per position, row-major `[B * T]`, as `i32`.
    pub fn limits_host(&self) -> (Vec<i32>, Vec<i32>) {
        let mut starts = Vec::with_capacity(self.batch * self.tokens);
        let mut ends = Vec::with_capacity(self.batch * self.tokens);
        for documents in &self.documents_per_row {
            let mut position = 0usize;
            for &length in documents {
                for _ in 0..length {
                    starts.push(position as i32);
                    ends.push((position + length - 1) as i32);
                }
                position += length;
            }
            for t in position..self.tokens {
                starts.push(t as i32);
                ends.push(t as i32 - 1);
            }
        }
        (starts, ends)
    }

    /// Device copy of `(doc_start, doc_end)` as `Int` tensors `[B, T]`.
    pub fn limits(&self, device: &Device) -> (Tensor<2, Int>, Tensor<2, Int>) {
        let (starts, ends) = self.limits_host();
        let shape = [self.batch, self.tokens];
        (
            Tensor::from_data(TensorData::new(starts, shape), device),
            Tensor::from_data(TensorData::new(ends, shape), device),
        )
    }

    /// `true` at valid (non-padding) positions, `[B, T]`.
    pub fn valid_mask(&self, device: &Device) -> Tensor<2, Bool> {
        let (starts, ends) = self.limits_host();
        let valid: Vec<bool> = starts.iter().zip(&ends).map(|(start, end)| end >= start).collect();
        Tensor::from_data(TensorData::new(valid, [self.batch, self.tokens]), device)
    }

    /// Valid positions as `1.0`, padding as `0.0`, shaped `[B, T, 1]` for multiplying features.
    pub fn valid_weights(&self, device: &Device) -> Tensor<3> {
        self.valid_mask(device).float().unsqueeze_dim(2)
    }
}

/// A [`DocumentLayout`] together with its device tensors, built once per batch and shared by every operator.
#[derive(Debug, Clone)]
pub struct BatchLayout {
    pub host: DocumentLayout,
    /// First position of each position's document, `[B, T]`.
    pub doc_start: Tensor<2, Int>,
    /// Last position of each position's document, `[B, T]`; smaller than `doc_start` at padding.
    pub doc_end: Tensor<2, Int>,
    /// `1.0` at valid positions, `0.0` at padding, `[B, T, 1]`.
    pub valid: Tensor<3>,
}

impl BatchLayout {
    pub fn new(host: DocumentLayout, device: &Device) -> Self {
        let (doc_start, doc_end) = host.limits(device);
        let valid = host.valid_weights(device);
        Self { host, doc_start, doc_end, valid }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_limits_mark_documents_and_padding() {
        let layout = DocumentLayout::packed(vec![vec![2, 3], vec![1]], 6);
        let (starts, ends) = layout.limits_host();
        assert_eq!(starts, vec![0, 0, 2, 2, 2, 5, 0, 1, 2, 3, 4, 5]);
        assert_eq!(ends, vec![1, 1, 4, 4, 4, 4, 0, 0, 1, 2, 3, 4]);
    }
}
