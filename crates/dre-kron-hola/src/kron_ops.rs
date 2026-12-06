//! Ordinary directional KronLSTM document scans, arXiv:2610.26834 Eq. (10).
//!
//! The fused 64-lane recurrence and bounded replay VJP are adapted from
//! delta-block-lm 6231ba0ae9be3320fbe84b7888eed3b6fed6bc44. That provenance is
//! not a numerical certification. The separate f64 equations and regressions
//! exercise this port's packed-document and padding contract.
use burn::backend::{
    AutodiffBackend, Backend, Dispatch, backend_extension,
    autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    fusion::custom::TensorSpec,
    tensor::FloatTensor,
};
use burn::prelude::Tensor;
use burn::tensor::DType;
use burn_cubecl::CubeBackend;

fn forward_meta(q: &TensorSpec, _k: &TensorSpec, _v: &TensorSpec, _alpha: &TensorSpec,
    _erase: &TensorSpec, _write: &TensorSpec, _valid: &TensorSpec,
    _reset: &TensorSpec, _tile: &usize,
) -> TensorSpec {
    let [batch, time, heads, _] = q.shape.dims::<4>();
    TensorSpec::new([batch * time * heads * 65].into(), q.dtype)
}

fn scan_meta(
    q: &TensorSpec, _k: &TensorSpec, _v: &TensorSpec, _alpha: &TensorSpec,
    _erase: &TensorSpec, _write: &TensorSpec, _valid: &TensorSpec,
    _reset: &TensorSpec, tile: &usize,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    let [batch, time, heads, _] = q.shape.dims::<4>();
    (
        TensorSpec::new([batch * time * heads * 65].into(), q.dtype),
        TensorSpec::new([batch * heads * time.div_ceil(*tile) * 32 * 64].into(), q.dtype),
        TensorSpec::new([batch * time * heads * 4].into(), q.dtype),
    )
}

fn backward_meta(
    q: &TensorSpec, k: &TensorSpec, v: &TensorSpec, alpha: &TensorSpec,
    erase: &TensorSpec, _upstream: &TensorSpec, _checkpoint: &TensorSpec,
    _auxiliary: &TensorSpec, _valid: &TensorSpec, _reset: &TensorSpec, _tile: &usize,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone(), alpha.clone(), erase.clone(), erase.clone())
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
pub trait KronOps: Backend {
    /// Return the packed hidden values and surprise scores.
    #[fusion(meta = forward_meta)]
    fn kron_forward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, write: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> FloatTensor<Self> {
        Self::kron_scan(q, k, v, alpha, erase, write, valid, reset, tile).0
    }

    #[fusion(meta = scan_meta)]
    fn kron_scan(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, write: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = backward_meta)]
    fn kron_backward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, upstream: FloatTensor<Self>,
        checkpoint: FloatTensor<Self>, auxiliary: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> (
        FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>,
        FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>,
    );
}

impl KronOps for CubeBackend {
    fn kron_forward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, write: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> FloatTensor<Self> {
        crate::kron::run_scan(q, k, v, alpha, erase, write, valid, reset, tile, false).0
    }

    fn kron_scan(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, write: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (packed, saved) = crate::kron::run_scan(q, k, v, alpha, erase, write, valid, reset, tile, true);
        let (checkpoint, auxiliary) = saved.expect("Kron scan requested backward data");
        (packed, checkpoint, auxiliary)
    }

    fn kron_backward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, upstream: FloatTensor<Self>,
        checkpoint: FloatTensor<Self>, auxiliary: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> (
        FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>,
        FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>,
    ) {
        crate::kron::run_backward(q, k, v, alpha, erase, upstream, checkpoint, auxiliary, valid, reset, tile)
    }
}

impl<B: Backend + KronOps, C: CheckpointStrategy> KronOps for Autodiff<B, C> {
    fn kron_forward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, write: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> FloatTensor<Self> {
        if [&q, &k, &v, &alpha, &erase, &write].into_iter().any(|parent| parent.is_tracked()) {
            return Self::kron_scan(q, k, v, alpha, erase, write, valid, reset, tile).0;
        }
        Self::from_inner(B::kron_forward(
            q.into_primitive(), k.into_primitive(), v.into_primitive(), alpha.into_primitive(),
            erase.into_primitive(), write.into_primitive(), valid.into_primitive(), reset.into_primitive(), tile,
        ))
    }

    fn kron_scan(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, write: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct ScanBackward;
        impl<B: Backend + KronOps> Backward<B, 6> for ScanBackward {
            type State = (
                FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>,
                FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>,
                FloatTensor<B>, usize,
            );
            fn backward(
                self, ops: Ops<Self::State, 6>, grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let upstream = grads.consume::<B>(&ops.node);
                let (q, k, v, alpha, erase, checkpoint, auxiliary, valid, reset, tile) = ops.state;
                let (dq, dk, dv, da, de, dw) = B::kron_backward(
                    q, k, v, alpha, erase, upstream, checkpoint, auxiliary, valid, reset, tile,
                );
                for (node, gradient) in ops.parents.into_iter().zip([dq, dk, dv, da, de, dw]) {
                    if let Some(node) = node {
                        grads.register::<B>(node.id, gradient);
                    }
                }
            }
        }
        let guards = [q.node(), k.node(), v.node(), alpha.node(), erase.node(), write.node()];
        let (q, k, v, alpha, erase, write) = (
            q.into_primitive(), k.into_primitive(), v.into_primitive(),
            alpha.into_primitive(), erase.into_primitive(), write.into_primitive(),
        );
        let (valid, reset) = (valid.into_primitive(), reset.into_primitive());
        let (packed, checkpoint, auxiliary) = B::kron_scan(
            q.clone(), k.clone(), v.clone(), alpha.clone(), erase.clone(), write,
            valid.clone(), reset.clone(), tile,
        );
        let checkpoint_ad = <Autodiff<B, C> as AutodiffBackend>::from_inner(checkpoint.clone());
        let auxiliary_ad = <Autodiff<B, C> as AutodiffBackend>::from_inner(auxiliary.clone());
        let packed = match ScanBackward.prepare::<C>(guards).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(
                (q, k, v, alpha, erase, checkpoint, auxiliary, valid, reset, tile), packed,
            ),
            OpsKind::UnTracked(prep) => prep.finish(packed),
        };
        (packed, checkpoint_ad, auxiliary_ad)
    }

    fn kron_backward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        alpha: FloatTensor<Self>, erase: FloatTensor<Self>, upstream: FloatTensor<Self>,
        checkpoint: FloatTensor<Self>, auxiliary: FloatTensor<Self>,
        valid: FloatTensor<Self>, reset: FloatTensor<Self>, tile: usize,
    ) -> (
        FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>,
        FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>,
    ) {
        let (dq, dk, dv, da, de, dw) = B::kron_backward(
            q.into_primitive(), k.into_primitive(), v.into_primitive(), alpha.into_primitive(),
            erase.into_primitive(), upstream.into_primitive(), checkpoint.into_primitive(),
            auxiliary.into_primitive(), valid.into_primitive(), reset.into_primitive(), tile,
        );
        (
            Self::from_inner(dq), Self::from_inner(dk), Self::from_inner(dv),
            Self::from_inner(da), Self::from_inner(de), Self::from_inner(dw),
        )
    }
}

/// Hidden reads and active rank-one-edit norms share one six-input VJP.
#[derive(Clone, Debug)]
pub struct ScanOutput {
    pub hidden: Tensor<4>,
    /// `abs(write - erase * k^T (alpha * Sprev) v) * norm(k) * norm(v)`.
    pub surprise: Tensor<4>,
}

/// Scan one ordinary directional token sequence per batch/head from zero state.
///
/// Q/K/alpha are `[B,T,H,32]`, V is `[B,T,H,64]`, erase/write `[B,T,H,1]`,
/// and nondifferentiable binary float masks `[B,T]`. A valid reset clears the
/// state before decay/update; invalid tokens freeze it and emit exact zeros.
/// Reverse document order/alignment belongs to the caller, not this kernel.
///
/// The caller applies paper floor-based Q/K/V normalization. This read applies
/// the single `1/sqrt(32)` query scale. `numerical_tile` in `1..=16` controls
/// bounded checkpoint replay only; it does not define HOLA local visibility.
/// No final-state tensor is materialized. GPU and CPU support first-order VJPs
/// for all six inputs, including surprise-only losses. At zero correction/norm
/// the absolute-value/norm subgradient is zero. Higher derivatives are unsupported.
pub fn scan(
    q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, alpha: Tensor<4>,
    erase: Tensor<4>, write: Tensor<4>, valid: Tensor<2>, reset: Tensor<2>,
    numerical_tile: usize,
) -> ScanOutput {
    let [batch, time, heads, keys] = q.dims();
    assert!(batch > 0 && time > 0 && heads > 0, "Kron scan requires nonempty axes");
    assert_eq!(keys, 32, "Kron key width must be 32");
    assert_eq!(k.dims(), [batch, time, heads, 32]);
    assert_eq!(v.dims(), [batch, time, heads, 64]);
    assert_eq!(alpha.dims(), [batch, time, heads, 32]);
    assert_eq!(erase.dims(), [batch, time, heads, 1]);
    assert_eq!(write.dims(), [batch, time, heads, 1]);
    assert_eq!(valid.dims(), [batch, time]);
    assert_eq!(reset.dims(), [batch, time]);
    assert!((1..=16).contains(&numerical_tile), "Kron numerical tile must be 1..=16");
    for tensor in [&q, &k, &v, &alpha, &erase, &write] {
        assert_eq!(tensor.dtype(), DType::F32, "Kron scan requires f32");
        assert_eq!(tensor.device(), q.device(), "Kron inputs must share a device");
    }
    for mask in [&valid, &reset] {
        assert_eq!(mask.dtype(), DType::F32, "Kron masks require f32");
        assert_eq!(mask.device(), q.device(), "Kron inputs must share a device");
    }
    let output_len = batch * time * heads * 64;
    let score_len = batch * time * heads;
    // Slicing a shared packed node makes Burn sum both output adjoints before
    // invoking one recurrence VJP, including when only surprise is consumed.
    let packed = <Dispatch as KronOps>::kron_forward(
        q.into_dispatch(), k.into_dispatch(), v.into_dispatch(), alpha.into_dispatch(),
        erase.into_dispatch(), write.into_dispatch(), valid.into_dispatch(),
        reset.into_dispatch(), numerical_tile,
    );
    let packed = Tensor::<1>::from_dispatch(packed);
    ScanOutput {
        hidden: packed.clone().slice([0..output_len]).reshape([batch, time, heads, 64]),
        surprise: packed.slice([output_len..output_len + score_len]).reshape([batch, time, heads, 1]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::{Device, TensorData};

    fn scan_forward_bits(device: &Device, autodiff: bool, track_query: bool) -> (Vec<u32>, Vec<u32>) {
        let device = if autodiff { device.clone().autodiff() } else { device.clone() };
        let samples = |width: usize, offset: usize| {
            let values = (0..21 * width)
                .map(|index| 0.015625 * (((index * 7 + offset) % 29) as f32 - 14.0))
                .collect::<Vec<_>>();
            Tensor::<4>::from_data(TensorData::new(values, [1, 7, 3, width]), &device)
        };
        let q = samples(32, 1).set_require_grad(track_query);
        let result = scan(
            q.clone(), samples(32, 4), samples(64, 5),
            Tensor::full([1, 7, 3, 32], 0.75, &device),
            Tensor::full([1, 7, 3, 1], 0.25, &device), samples(1, 8),
            Tensor::from_data(TensorData::new(vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], [1, 7]), &device),
            Tensor::from_data(TensorData::new(vec![1.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [1, 7]), &device),
            3,
        );
        if track_query {
            let gradients = result.hidden.clone().sum().backward();
            let query_gradient = q.grad(&gradients).expect("tracked Kron query gradient");
            let gradient = query_gradient.into_data().try_to_vec::<f32>().unwrap();
            assert!(gradient.iter().all(|value| value.is_finite()));
            assert!(gradient.iter().any(|value| *value != 0.0));
        }
        let bits = |tensor: Tensor<4>| tensor.into_data().try_to_vec::<f32>().unwrap().into_iter()
            .map(f32::to_bits).collect();
        (bits(result.hidden), bits(result.surprise))
    }

    fn compare_scan(device: &Device) {
        let tracked = scan_forward_bits(device, true, true);
        assert_eq!(scan_forward_bits(device, true, false), tracked);
        assert_eq!(scan_forward_bits(device, false, false), tracked);
    }

    #[test]
    fn kron_forward_matches_tracked_bits_cpu() {
        compare_scan(&Device::ndarray());
    }

    #[test]
    #[ignore = "requires DRE_TEST_GPU=1 on a configured GPU"]
    fn kron_forward_matches_tracked_bits_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        compare_scan(&dre_core::gpu_device());
    }
}
