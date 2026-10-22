//! Encoder acceptance tests (PLAN §7: `embedding_contract`, `swiglu`, `schedule_builder`, `backbone_contract`,
//! `config_contract`, `module_shapes`, `stream_diversity`, `ohc_gradient_norms`, `packing_equivalence`, plus
//! forward and backward through the whole encoder). Tests of the whole encoder need the attention and GDN-2 kernels
//! and run on the Spark GPU (ignored unless `DRE_TEST_GPU=1`); the other tests run on ndarray CPU, and the BF16 oracle
//! tests have `_cuda` twins.

mod backbone_contract;
mod config_contract;
mod dirty_padding;
mod embedding_contract;
mod encoder_gradients;
mod module_shapes;
mod ohc_gradient_norms;
mod packing_equivalence;
mod precision;
mod schedule_builder;
mod stream_diversity;
mod swiglu;

use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::*;
use burn::tensor::{Gradients, TensorData};
use dre_core::{BatchLayout, DocumentLayout};

/// SplitMix64 with Box–Muller normals; values are rounded to `f32` so host and GPU see the same numbers.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn normals(&mut self, count: usize, std: f64) -> Vec<f64> {
        (0..count)
            .map(|_| {
                let (u1, u2) = (self.uniform(), self.uniform());
                (std * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32 as f64
            })
            .collect()
    }
}

pub(crate) fn tensor<const D: usize>(values: &[f64], shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values.iter().map(|&v| v as f32).collect::<Vec<_>>(), shape), device)
}

pub(crate) fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.into_data().iter::<f64>().collect()
}

pub(crate) fn host_ids(tensor: &Tensor<2, Int>) -> Vec<i64> {
    tensor.to_data().iter::<i64>().collect()
}

pub(crate) fn layout(documents_per_row: Vec<Vec<usize>>, tokens: usize, device: &Device) -> BatchLayout {
    BatchLayout::new(DocumentLayout::packed(documents_per_row, tokens), device)
}

/// Random ids in `[0, vocab)` at every position, padding included (the encoder must ignore padded ids).
pub(crate) fn random_ids(rng: &mut Rng, batch: usize, tokens: usize, vocab: usize, device: &Device) -> Tensor<2, Int> {
    let ids: Vec<i32> = (0..batch * tokens).map(|_| rng.below(vocab) as i32).collect();
    Tensor::from_data(TensorData::new(ids, [batch, tokens]), device)
}

pub(crate) fn ids_tensor(ids: &[i64], shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(ids.iter().map(|&id| id as i32).collect::<Vec<_>>(), shape), device)
}

pub(crate) fn rms(values: &[f64]) -> f64 {
    (values.iter().map(|v| v * v).sum::<f64>() / values.len().max(1) as f64).sqrt()
}

/// PLAN §8.1 elementwise rule `|x − ref| ≤ atol + rtol·|ref|`, `rtol = 1e-4`, `atol = 1e-5·max(rms(ref), scale)`;
/// prints max absolute error, max relative error and p50/p99 of the error ratio.
pub(crate) fn assert_close(name: &str, got: &[f64], reference: &[f64], scale: f64) {
    assert_eq!(got.len(), reference.len(), "{name}: length differs");
    let bf16 = std::env::var_os("DRE_BF16_GATE").is_some();
    let rtol = if bf16 { 1e-2 } else { 1e-4 };
    let atol = if bf16 { 1e-2 } else { 1e-5 } * rms(reference).max(scale);
    let mut max_abs = 0.0f64;
    let mut max_rel: Option<f64> = None;
    let mut ratios = Vec::with_capacity(got.len());
    for (&x, &r) in got.iter().zip(reference) {
        assert!(x.is_finite(), "{name}: non-finite value {x}");
        let error = (x - r).abs();
        max_abs = max_abs.max(error);
        if r.abs() > atol {
            max_rel = Some(max_rel.unwrap_or(0.0).max(error / r.abs()));
        }
        ratios.push(error / (atol + rtol * r.abs()));
    }
    ratios.sort_by(f64::total_cmp);
    let quantile = |p: f64| ratios[((ratios.len() - 1) as f64 * p).round() as usize];
    let relative = max_rel.map_or("none: all |ref| <= atol".to_string(), |v| format!("{v:.3e}"));
    println!(
        "{name}: max abs {max_abs:.3e}, max rel {relative}, ratio p50 {:.3e} p99 {:.3e} (atol {atol:.3e})",
        quantile(0.5),
        quantile(0.99)
    );
    assert!(*ratios.last().unwrap() <= 1.0, "{name}: worst error ratio {}", ratios.last().unwrap());
}

/// Gradient of one parameter: `None` when the parameter received no gradient.
pub(crate) struct ParameterGradient {
    pub path: String,
    /// `(‖g‖₂, all elements zero)`.
    pub norm: Option<(f64, bool)>,
}

struct GradientCollector<'a> {
    grads: &'a Gradients,
    path: Vec<String>,
    out: Vec<ParameterGradient>,
}

impl ModuleVisitor for GradientCollector<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        // ‖g‖² is reduced on the GPU; it is finite exactly when every element is (barring f32 overflow, which
        // would also be a failure).
        let norm = param.val().grad(self.grads).map(|gradient| {
            let squares = host(gradient.clone().square().sum())[0];
            let largest = host(gradient.abs().max())[0];
            (squares.sqrt(), largest == 0.0)
        });
        self.out.push(ParameterGradient { path: self.path.join("."), norm });
    }
}

/// Gradient norm of every float parameter of `module`.
pub(crate) fn parameter_gradients<M: Module>(module: &M, grads: &Gradients) -> Vec<ParameterGradient> {
    let mut collector = GradientCollector { grads, path: Vec::new(), out: Vec::new() };
    module.visit(&mut collector);
    collector.out
}

/// `sqrt(Σ ‖g‖²)` over every parameter of `module` that received a gradient.
pub(crate) fn total_gradient_norm<M: Module>(module: &M, grads: &Gradients) -> f64 {
    parameter_gradients(module, grads)
        .iter()
        .filter_map(|gradient| gradient.norm.map(|(norm, _)| norm * norm))
        .sum::<f64>()
        .sqrt()
}
