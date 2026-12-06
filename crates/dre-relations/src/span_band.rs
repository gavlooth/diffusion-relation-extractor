//! H148: Exact O(B·Q·T)-memory log-space banded span-pair marginalization (forward + backward),
//! replacing the 54-step shifted-concat linear loop in `TripletDenoiser::heads` without allocating
//! any `[B, Q, T, W]` 4D temporary.
//!
//! For each `(b, q, e)` with `start_dist: [B, Q, T]`, `band: [B, T, W]`, `oob: [1]`:
//! ```text
//! p_oob(e) = max(1 - sum_{w=0..min(W, e+1)} start_dist[b, q, e - w], 0)
//! L(e) = log( sum_{w=0..min(W, e+1)} start_dist[b, q, e - w] * exp(band[b, e - w, w])
//!           + p_oob(e) * exp(oob[0]) )
//! ```
//! Properties:
//! - Exact neutrality: when `band == 0` and `oob == 0`, `L(e) == 0` identically.
//! - Exact revealed start: when `start_dist` is one-hot at `s_0`, `L(e) == band[b, s_0, e - s_0]`
//!   for `0 <= e - s_0 < W` and `L(e) == oob[0]` for `e < s_0` or `e - s_0 >= W`.
//! - Zero atomics in backward across `(start_dist, band, oob)`.

use burn::backend::{
    Backend, TensorMetadata,
    autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    backend_extension,
    fusion::custom::TensorSpec,
    ops::FloatTensorOps,
    tensor::FloatTensor,
    wgpu::{CubeBackend, CubeTensor},
};
use burn::cubecl::frontend::Tensor as View;
use burn::cubecl::prelude::*;
use burn::prelude::{Shape, Tensor};
use burn::tensor::DType;

use crate::cube_address::circuit_address_type;

fn forward_meta(start_dist: &TensorSpec, _band: &TensorSpec, _oob: &TensorSpec) -> TensorSpec {
    start_dist.clone()
}
fn bwd_start_meta(
    start_dist: &TensorSpec,
    _band: &TensorSpec,
    _oob: &TensorSpec,
    _out: &TensorSpec,
    _grad_out: &TensorSpec,
) -> TensorSpec {
    start_dist.clone()
}
fn bwd_band_meta(
    _start_dist: &TensorSpec,
    band: &TensorSpec,
    _out: &TensorSpec,
    _grad_out: &TensorSpec,
) -> TensorSpec {
    band.clone()
}
fn bwd_oob_meta(
    _start_dist: &TensorSpec,
    _band: &TensorSpec,
    oob: &TensorSpec,
    _out: &TensorSpec,
    _grad_out: &TensorSpec,
) -> TensorSpec {
    oob.clone()
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
trait SpanBandOps: Backend {
    #[fusion(meta = forward_meta)]
    fn span_band_forward(
        start_dist: FloatTensor<Self>,
        band: FloatTensor<Self>,
        oob: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = bwd_start_meta)]
    fn span_band_backward_start(
        start_dist: FloatTensor<Self>,
        band: FloatTensor<Self>,
        oob: FloatTensor<Self>,
        out: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = bwd_band_meta)]
    fn span_band_backward_band(
        start_dist: FloatTensor<Self>,
        band: FloatTensor<Self>,
        out: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = bwd_oob_meta)]
    fn span_band_backward_oob(
        start_dist: FloatTensor<Self>,
        band: FloatTensor<Self>,
        oob: FloatTensor<Self>,
        out: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

/// Exact log-space banded span-pair bias `[B, Q, T]` from `start_dist [B, Q, T]`,
/// `band [B, T, W]`, and learned out-of-band scalar `oob [1]`.
pub(crate) fn banded_span_bias(
    start_dist: Tensor<3>,
    band: Tensor<3>,
    oob: Tensor<1>,
) -> Tensor<3> {
    let [b, q, t] = start_dist.dims();
    let [bb, tb, w] = band.dims();
    assert_eq!((b, t), (bb, tb), "start_dist [B,Q,T] and band [B,T,W] must agree on B and T");
    assert_eq!(oob.dims(), [1], "oob must be [1]");
    if b == 0 || q == 0 || t == 0 || w == 0 {
        return Tensor::zeros([b, q, t], &start_dist.device());
    }
    Tensor::from_dispatch(<burn::backend::Dispatch as SpanBandOps>::span_band_forward(
        start_dist.into_dispatch(),
        band.into_dispatch(),
        oob.into_dispatch(),
    ))
}

#[cube(launch, address_type = "dynamic")]
fn forward_kernel(
    start_dist: &View<f32>,
    band: &View<f32>,
    oob: &View<f32>,
    out: &mut View<f32>,
) {
    let idx = ABSOLUTE_POS as usize;
    let b_dim = out.shape(0);
    let q_dim = out.shape(1);
    let t_dim = out.shape(2);
    if idx >= b_dim * q_dim * t_dim {
        terminate!();
    }
    let e = idx % t_dim;
    let bq = idx / t_dim;
    let q = bq % q_dim;
    let b = bq / q_dim;
    let w_dim = band.shape(2);
    let w_max = if e + 1usize < w_dim { e + 1usize } else { w_dim };

    let s_b = b * start_dist.stride(0) + q * start_dist.stride(1);
    let s_t = start_dist.stride(2);
    let bn_b = b * band.stride(0);
    let bn_t = band.stride(1);
    let bn_w = band.stride(2);
    let oob_val = oob[0usize];
    let dst = b * out.stride(0) + q * out.stride(1) + e * out.stride(2);

    let mut sum_p = 0.0f32;
    for w in 0..w_max {
        let s = e - w;
        sum_p += start_dist[s_b + s * s_t];
    }
    let p_oob = if sum_p < 1.0f32 { 1.0f32 - sum_p } else { 0.0f32 };

    let mut max_t = f32::cast_from(f32::NEG_INFINITY);
    let mut has_any = 0u32;
    if p_oob > 0.0f32 {
        max_t = p_oob.ln() + oob_val;
        has_any = 1u32;
    }
    for w2 in 0..w_max {
        let s = e - w2;
        let p = start_dist[s_b + s * s_t];
        if p > 0.0f32 {
            let t = p.ln() + band[bn_b + s * bn_t + w2 * bn_w];
            if has_any == 0u32 || t > max_t {
                max_t = t;
                has_any = 1u32;
            }
        }
    }

    let mut result = 0.0f32;
    if has_any != 0u32 {
        let mut acc = 0.0f32;
        if p_oob > 0.0f32 {
            acc += (p_oob.ln() + oob_val - max_t).exp();
        }
        for w3 in 0..w_max {
            let s = e - w3;
            let p = start_dist[s_b + s * s_t];
            if p > 0.0f32 {
                let t = p.ln() + band[bn_b + s * bn_t + w3 * bn_w];
                acc += (t - max_t).exp();
            }
        }
        result = max_t + acc.ln();
    }
    out[dst] = result;
}

#[cube(launch, address_type = "dynamic")]
fn backward_start_kernel(
    start_dist: &View<f32>,
    band: &View<f32>,
    oob: &View<f32>,
    out: &View<f32>,
    grad_out: &View<f32>,
    grad_start: &mut View<f32>,
) {
    let idx = ABSOLUTE_POS as usize;
    let b_dim = start_dist.shape(0);
    let q_dim = start_dist.shape(1);
    let t_dim = start_dist.shape(2);
    if idx >= b_dim * q_dim * t_dim {
        terminate!();
    }
    let s = idx % t_dim;
    let bq = idx / t_dim;
    let q = bq % q_dim;
    let b = bq / q_dim;
    let w_dim = band.shape(2);
    let oob_val = oob[0usize];

    let s_b = b * start_dist.stride(0) + q * start_dist.stride(1);
    let s_t = start_dist.stride(2);
    let o_b = b * out.stride(0) + q * out.stride(1);
    let o_t = out.stride(2);
    let g_b = b * grad_out.stride(0) + q * grad_out.stride(1);
    let g_t = grad_out.stride(2);
    let bn_b = b * band.stride(0);
    let bn_t = band.stride(1);
    let bn_w = band.stride(2);
    let dst = b * grad_start.stride(0) + q * grad_start.stride(1) + s * grad_start.stride(2);

    let w_lim = if t_dim - s < w_dim { t_dim - s } else { w_dim };
    let mut gs = 0.0f32;
    for w in 0..w_lim {
        let e = s + w;
        let g_val = grad_out[g_b + e * g_t];
        if g_val != 0.0f32 {
            let l_val = out[o_b + e * o_t];
            let b_val = band[bn_b + s * bn_t + w * bn_w];
            let ew_max = if e + 1usize < w_dim { e + 1usize } else { w_dim };
            let mut sp = 0.0f32;
            for k in 0..ew_max {
                sp += start_dist[s_b + (e - k) * s_t];
            }
            let diff_b = b_val - l_val;
            let clamped_b = if diff_b > 80.0f32 { 80.0f32 } else { diff_b };
            let mut term = clamped_b.exp();
            if sp < 1.0f32 {
                let diff_o = oob_val - l_val;
                let clamped_o = if diff_o > 80.0f32 { 80.0f32 } else { diff_o };
                term -= clamped_o.exp();
            }
            gs += g_val * term;
        }
    }
    grad_start[dst] = gs;
}

#[cube(launch, address_type = "dynamic")]
fn backward_oob_elem_kernel(
    start_dist: &View<f32>,
    band: &View<f32>,
    oob: &View<f32>,
    out: &View<f32>,
    grad_out: &View<f32>,
    grad_oob_elem: &mut View<f32>,
) {
    let idx = ABSOLUTE_POS as usize;
    let b_dim = start_dist.shape(0);
    let q_dim = start_dist.shape(1);
    let t_dim = start_dist.shape(2);
    if idx >= b_dim * q_dim * t_dim {
        terminate!();
    }
    let e = idx % t_dim;
    let bq = idx / t_dim;
    let q = bq % q_dim;
    let b = bq / q_dim;
    let w_dim = band.shape(2);
    let oob_val = oob[0usize];
    let s_b = b * start_dist.stride(0) + q * start_dist.stride(1);
    let s_t = start_dist.stride(2);
    let dst = b * grad_oob_elem.stride(0) + q * grad_oob_elem.stride(1) + e * grad_oob_elem.stride(2);

    let w_max = if e + 1usize < w_dim { e + 1usize } else { w_dim };
    let mut sum_p = 0.0f32;
    for w in 0..w_max {
        sum_p += start_dist[s_b + (e - w) * s_t];
    }
    let p_oob = if sum_p < 1.0f32 { 1.0f32 - sum_p } else { 0.0f32 };
    let mut val = 0.0f32;
    if p_oob > 0.0f32 {
        let g_e = grad_out[b * grad_out.stride(0) + q * grad_out.stride(1) + e * grad_out.stride(2)];
        if g_e != 0.0f32 {
            let l_e = out[b * out.stride(0) + q * out.stride(1) + e * out.stride(2)];
            val = g_e * (p_oob.ln() + oob_val - l_e).exp();
        }
    }
    grad_oob_elem[dst] = val;
}

#[cube(launch, address_type = "dynamic")]
fn backward_band_kernel(
    start_dist: &View<f32>,
    band: &View<f32>,
    out: &View<f32>,
    grad_out: &View<f32>,
    grad_band: &mut View<f32>,
) {
    let idx = ABSOLUTE_POS as usize;
    let b_dim = band.shape(0);
    let t_dim = band.shape(1);
    let w_dim = band.shape(2);
    if idx >= b_dim * t_dim * w_dim {
        terminate!();
    }
    let w = idx % w_dim;
    let bt = idx / w_dim;
    let s = bt % t_dim;
    let b = bt / t_dim;
    let e = s + w;
    let dst = b * grad_band.stride(0) + s * grad_band.stride(1) + w * grad_band.stride(2);

    let mut gb = 0.0f32;
    if e < t_dim {
        let q_dim = start_dist.shape(1);
        let b_val = band[b * band.stride(0) + s * band.stride(1) + w * band.stride(2)];
        let s_b = b * start_dist.stride(0) + s * start_dist.stride(2);
        let s_q = start_dist.stride(1);
        let o_b = b * out.stride(0) + e * out.stride(2);
        let o_q = out.stride(1);
        let g_b = b * grad_out.stride(0) + e * grad_out.stride(2);
        let g_q = grad_out.stride(1);
        for q in 0..q_dim {
            let p = start_dist[s_b + q * s_q];
            if p > 0.0f32 {
                let g_val = grad_out[g_b + q * g_q];
                if g_val != 0.0f32 {
                    let l_val = out[o_b + q * o_q];
                    gb += g_val * (p.ln() + b_val - l_val).exp();
                }
            }
        }
    }
    grad_band[dst] = gb;
}

fn grid(like: &CubeTensor, count: usize) -> CubeCount {
    let (max_x, max_y, _) = like.client.properties().hardware.max_cube_count;
    let blocks = count.div_ceil(256);
    let x = blocks.min(max_x.min(u16::MAX as u32) as usize).max(1);
    let y = blocks.div_ceil(x).max(1);
    assert!(y <= max_y as usize);
    CubeCount::Static(x as u32, y as u32, 1)
}

impl SpanBandOps for CubeBackend {
    fn span_band_forward(
        start_dist: CubeTensor,
        band: CubeTensor,
        oob: CubeTensor,
    ) -> CubeTensor {
        let out = Self::float_empty(start_dist.shape(), &start_dist.device, DType::F32.into());
        let total = out.shape().num_elements();
        if total > 0 {
            let address = circuit_address_type([&start_dist, &band, &oob, &out]);
            forward_kernel::launch(
                &out.client,
                grid(&out, total),
                CubeDim::new_1d(256),
                address,
                start_dist.into_tensor_arg(),
                band.into_tensor_arg(),
                oob.into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
        }
        out
    }

    fn span_band_backward_start(
        start_dist: CubeTensor,
        band: CubeTensor,
        oob: CubeTensor,
        out: CubeTensor,
        grad_out: CubeTensor,
    ) -> CubeTensor {
        let grad_start = Self::float_empty(start_dist.shape(), &start_dist.device, DType::F32.into());
        let total = grad_start.shape().num_elements();
        if total > 0 {
            let address = circuit_address_type([&start_dist, &band, &oob, &out, &grad_out, &grad_start]);
            backward_start_kernel::launch(
                &grad_start.client,
                grid(&grad_start, total),
                CubeDim::new_1d(256),
                address,
                start_dist.into_tensor_arg(),
                band.into_tensor_arg(),
                oob.into_tensor_arg(),
                out.into_tensor_arg(),
                grad_out.into_tensor_arg(),
                grad_start.clone().into_tensor_arg(),
            );
        }
        grad_start
    }

    fn span_band_backward_band(
        start_dist: CubeTensor,
        band: CubeTensor,
        out: CubeTensor,
        grad_out: CubeTensor,
    ) -> CubeTensor {
        let grad_band = Self::float_empty(band.shape(), &band.device, DType::F32.into());
        let total = grad_band.shape().num_elements();
        if total > 0 {
            let address = circuit_address_type([&start_dist, &band, &out, &grad_out, &grad_band]);
            backward_band_kernel::launch(
                &grad_band.client,
                grid(&grad_band, total),
                CubeDim::new_1d(256),
                address,
                start_dist.into_tensor_arg(),
                band.into_tensor_arg(),
                out.into_tensor_arg(),
                grad_out.into_tensor_arg(),
                grad_band.clone().into_tensor_arg(),
            );
        }
        grad_band
    }

    fn span_band_backward_oob(
        start_dist: CubeTensor,
        band: CubeTensor,
        oob: CubeTensor,
        out: CubeTensor,
        grad_out: CubeTensor,
    ) -> CubeTensor {
        let grad_oob_elem = Self::float_empty(start_dist.shape(), &start_dist.device, DType::F32.into());
        let total = grad_oob_elem.shape().num_elements();
        if total > 0 {
            let address = circuit_address_type([&start_dist, &band, &oob, &out, &grad_out, &grad_oob_elem]);
            backward_oob_elem_kernel::launch(
                &grad_oob_elem.client,
                grid(&grad_oob_elem, total),
                CubeDim::new_1d(256),
                address,
                start_dist.into_tensor_arg(),
                band.into_tensor_arg(),
                oob.into_tensor_arg(),
                out.into_tensor_arg(),
                grad_out.into_tensor_arg(),
                grad_oob_elem.clone().into_tensor_arg(),
            );
        }
        Self::float_reshape(Self::float_sum(grad_oob_elem), Shape::new([1]))
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
mod ndarray_impl {
    use super::*;
    use burn::backend::{NdArray, ndarray::NdArrayTensor};
    use burn::tensor::TensorData;

    fn to_f32(t: &NdArrayTensor) -> Vec<f32> {
        let NdArrayTensor::F32(arr) = t else {
            panic!("expected F32 NdArrayTensor");
        };
        arr.view().iter().copied().collect()
    }

    fn from_f32(values: Vec<f32>, shape: impl Into<Shape>) -> NdArrayTensor {
        NdArray::float_from_data(TensorData::new(values, shape), &Default::default())
    }

    impl SpanBandOps for NdArray {
        fn span_band_forward(
            start_dist: NdArrayTensor,
            band: NdArrayTensor,
            oob: NdArrayTensor,
        ) -> NdArrayTensor {
            let [b_dim, q_dim, t_dim] = start_dist.shape().dims();
            let [_, _, w_dim] = band.shape().dims();
            let sd = to_f32(&start_dist);
            let bn = to_f32(&band);
            let oob_val = to_f32(&oob)[0];
            let mut out = vec![0.0f32; b_dim * q_dim * t_dim];
            for b in 0..b_dim {
                for q in 0..q_dim {
                    let s_base = (b * q_dim + q) * t_dim;
                    for e in 0..t_dim {
                        let w_max = w_dim.min(e + 1);
                        let mut sum_p = 0.0f32;
                        for w in 0..w_max {
                            sum_p += sd[s_base + (e - w)];
                        }
                        let p_oob = (1.0 - sum_p).max(0.0);
                        let mut max_t = f32::NEG_INFINITY;
                        if p_oob > 0.0 {
                            max_t = p_oob.ln() + oob_val;
                        }
                        for w in 0..w_max {
                            let s = e - w;
                            let p = sd[s_base + s];
                            if p > 0.0 {
                                let t = p.ln() + bn[(b * t_dim + s) * w_dim + w];
                                if t > max_t {
                                    max_t = t;
                                }
                            }
                        }
                        if max_t.is_finite() {
                            let mut acc = if p_oob > 0.0 {
                                (p_oob.ln() + oob_val - max_t).exp()
                            } else {
                                0.0
                            };
                            for w in 0..w_max {
                                let s = e - w;
                                let p = sd[s_base + s];
                                if p > 0.0 {
                                    let t = p.ln() + bn[(b * t_dim + s) * w_dim + w];
                                    acc += (t - max_t).exp();
                                }
                            }
                            out[s_base + e] = max_t + acc.ln();
                        }
                    }
                }
            }
            from_f32(out, [b_dim, q_dim, t_dim])
        }

        fn span_band_backward_start(
            start_dist: NdArrayTensor,
            band: NdArrayTensor,
            oob: NdArrayTensor,
            out: NdArrayTensor,
            grad_out: NdArrayTensor,
        ) -> NdArrayTensor {
            let [b_dim, q_dim, t_dim] = start_dist.shape().dims();
            let [_, _, w_dim] = band.shape().dims();
            let sd = to_f32(&start_dist);
            let bn = to_f32(&band);
            let oob_val = to_f32(&oob)[0];
            let l_out = to_f32(&out);
            let g_out = to_f32(&grad_out);
            let mut g_start = vec![0.0f32; b_dim * q_dim * t_dim];
            for b in 0..b_dim {
                for q in 0..q_dim {
                    let s_base = (b * q_dim + q) * t_dim;
                    for e in 0..t_dim {
                        let w_max = w_dim.min(e + 1);
                        let mut sum_p = 0.0f32;
                        for w in 0..w_max {
                            sum_p += sd[s_base + (e - w)];
                        }
                        let oob_active = sum_p < 1.0;
                        let g = g_out[s_base + e];
                        if g == 0.0 {
                            continue;
                        }
                        let l = l_out[s_base + e];
                        let oob_exp = (oob_val - l).min(80.0).exp();
                        for w in 0..w_max {
                            let s = e - w;
                            let b_idx = (b * t_dim + s) * w_dim + w;
                            let b_exp = (bn[b_idx] - l).min(80.0).exp();
                            g_start[s_base + s] += g * (b_exp - if oob_active { oob_exp } else { 0.0 });
                        }
                    }
                }
            }
            from_f32(g_start, [b_dim, q_dim, t_dim])
        }

        fn span_band_backward_band(
            start_dist: NdArrayTensor,
            band: NdArrayTensor,
            out: NdArrayTensor,
            grad_out: NdArrayTensor,
        ) -> NdArrayTensor {
            let [b_dim, q_dim, t_dim] = start_dist.shape().dims();
            let [_, _, w_dim] = band.shape().dims();
            let sd = to_f32(&start_dist);
            let bn = to_f32(&band);
            let l_out = to_f32(&out);
            let g_out = to_f32(&grad_out);
            let mut g_band = vec![0.0f32; b_dim * t_dim * w_dim];
            for b in 0..b_dim {
                for q in 0..q_dim {
                    let s_base = (b * q_dim + q) * t_dim;
                    for e in 0..t_dim {
                        let w_max = w_dim.min(e + 1);
                        let g = g_out[s_base + e];
                        if g == 0.0 {
                            continue;
                        }
                        let l = l_out[s_base + e];
                        for w in 0..w_max {
                            let s = e - w;
                            let p = sd[s_base + s];
                            if p > 0.0 {
                                let b_idx = (b * t_dim + s) * w_dim + w;
                                g_band[b_idx] += g * (p.ln() + bn[b_idx] - l).exp();
                            }
                        }
                    }
                }
            }
            from_f32(g_band, [b_dim, t_dim, w_dim])
        }

        fn span_band_backward_oob(
            start_dist: NdArrayTensor,
            band: NdArrayTensor,
            oob: NdArrayTensor,
            out: NdArrayTensor,
            grad_out: NdArrayTensor,
        ) -> NdArrayTensor {
            let [b_dim, q_dim, t_dim] = start_dist.shape().dims();
            let [_, _, w_dim] = band.shape().dims();
            let sd = to_f32(&start_dist);
            let oob_val = to_f32(&oob)[0];
            let l_out = to_f32(&out);
            let g_out = to_f32(&grad_out);
            let mut g_oob = 0.0f32;
            for b in 0..b_dim {
                for q in 0..q_dim {
                    let s_base = (b * q_dim + q) * t_dim;
                    for e in 0..t_dim {
                        let w_max = w_dim.min(e + 1);
                        let mut sum_p = 0.0f32;
                        for w in 0..w_max {
                            sum_p += sd[s_base + (e - w)];
                        }
                        let p_oob = (1.0 - sum_p).max(0.0);
                        let g = g_out[s_base + e];
                        if p_oob > 0.0 && g != 0.0 {
                            g_oob += g * (p_oob.ln() + oob_val - l_out[s_base + e]).exp();
                        }
                    }
                }
            }
            from_f32(vec![g_oob], [1])
        }
    }
}

#[derive(Debug)]
struct SpanBandBackward;

impl<B: Backend + SpanBandOps> Backward<B, 3> for SpanBandBackward {
    type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (start_dist, band, oob, out) = ops.state;
        let grad_out = grads.consume::<B>(&ops.node);
        if let Some(node) = &ops.parents[0] {
            grads.register::<B>(
                node.id,
                B::span_band_backward_start(
                    start_dist.clone(),
                    band.clone(),
                    oob.clone(),
                    out.clone(),
                    grad_out.clone(),
                ),
            );
        }
        if let Some(node) = &ops.parents[1] {
            grads.register::<B>(
                node.id,
                B::span_band_backward_band(
                    start_dist.clone(),
                    band.clone(),
                    out.clone(),
                    grad_out.clone(),
                ),
            );
        }
        if let Some(node) = &ops.parents[2] {
            grads.register::<B>(
                node.id,
                B::span_band_backward_oob(start_dist, band, oob, out, grad_out),
            );
        }
    }
}

impl<B: Backend + SpanBandOps, C: CheckpointStrategy> SpanBandOps for Autodiff<B, C> {
    fn span_band_forward(
        start_dist: FloatTensor<Self>,
        band: FloatTensor<Self>,
        oob: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let parents = [start_dist.node(), band.node(), oob.node()];
        let (s_p, b_p, o_p) = (
            start_dist.into_primitive(),
            band.into_primitive(),
            oob.into_primitive(),
        );
        let out = B::span_band_forward(s_p.clone(), b_p.clone(), o_p.clone());
        match SpanBandBackward.prepare::<C>(parents).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((s_p, b_p, o_p, out.clone()), out),
            OpsKind::UnTracked(prep) => prep.finish(out),
        }
    }

    fn span_band_backward_start(
        _start_dist: FloatTensor<Self>,
        _band: FloatTensor<Self>,
        _oob: FloatTensor<Self>,
        _out: FloatTensor<Self>,
        _grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        unreachable!("second-order derivative of span_band_forward is not used")
    }

    fn span_band_backward_band(
        _start_dist: FloatTensor<Self>,
        _band: FloatTensor<Self>,
        _out: FloatTensor<Self>,
        _grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        unreachable!("second-order derivative of span_band_forward is not used")
    }

    fn span_band_backward_oob(
        _start_dist: FloatTensor<Self>,
        _band: FloatTensor<Self>,
        _oob: FloatTensor<Self>,
        _out: FloatTensor<Self>,
        _grad_out: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        unreachable!("second-order derivative of span_band_forward is not used")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use burn::tensor::TensorData;

    fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().try_into_vec::<f32>().unwrap()
    }

    #[test]
    fn h148_span_band_exact_forward_backward_and_neutrality_ndarray() {
        let device = Device::ndarray().autodiff();
        let (b, q, t, w) = (2usize, 3usize, 6usize, 3usize);

        // 1. Exact neutrality when band == 0 and oob == 0 (for any valid start_dist, incl. NONE mass).
        let raw_p = Tensor::<3>::random([b, q, t + 1], burn::tensor::Distribution::Uniform(0.1, 1.0), &device);
        let p_full = raw_p.clone() / raw_p.sum_dim(2);
        let p = p_full.slice([0..b, 0..q, 0..t]).detach().require_grad();
        let zero_band = Tensor::<3>::zeros([b, t, w], &device);
        let zero_oob = Tensor::<1>::zeros([1], &device);
        let neutral = banded_span_bias(p.clone(), zero_band, zero_oob);
        let max_neutral = neutral.abs().max().into_scalar::<f32>();
        assert!(max_neutral < 1e-6, "expected exact neutrality at band=0, oob=0, got {max_neutral}");

        // 2. Exact revealed one-hot start s0 = 1: in-band [1, 2, 3] read band[1, 0..3], out-of-band [0, 4, 5] read oob.
        let mut one_hot = vec![0.0f32; t];
        one_hot[1] = 1.0;
        let p1 = Tensor::<3>::from_data(TensorData::new(one_hot, [1, 1, t]), &device);
        let band1_data: Vec<f32> = (0..t * w).map(|i| (i as f32) * 0.17 - 1.2).collect();
        let band1 = Tensor::<3>::from_data(TensorData::new(band1_data.clone(), [1, t, w]), &device);
        let oob1 = Tensor::<1>::from_floats([-2.5f32], &device);
        let out1 = host(banded_span_bias(p1, band1, oob1));
        assert!((out1[0] - (-2.5)).abs() < 1e-6);
        for d in 0..w {
            assert!((out1[1 + d] - band1_data[1 * w + d]).abs() < 1e-6);
        }
        assert!((out1[4] - (-2.5)).abs() < 1e-6);
        assert!((out1[5] - (-2.5)).abs() < 1e-6);

        // 3. Exact finite-difference gradient check wrt start_dist, band, and oob.
        let band = Tensor::<3>::random([b, t, w], burn::tensor::Distribution::Normal(-0.3, 0.8), &device)
            .detach()
            .require_grad();
        let oob = Tensor::<1>::from_floats([-1.1f32], &device).detach().require_grad();
        let weight = Tensor::<3>::random([b, q, t], burn::tensor::Distribution::Normal(0.0, 1.0), &device).detach();
        let out = banded_span_bias(p.clone(), band.clone(), oob.clone());
        let loss = (out * weight.clone()).sum();
        let grads = loss.backward();
        let gp = host(p.grad(&grads).unwrap());
        let gb = host(band.grad(&grads).unwrap());
        let go = host(oob.grad(&grads).unwrap())[0];

        let p_vec = host(p.clone().inner());
        let b_vec = host(band.clone().inner());
        let o_val = host(oob.clone().inner())[0];
        let w_vec = host(weight.inner());
        let eval_loss = |pv: &[f32], bv: &[f32], ov: f32| -> f64 {
            let pt = Tensor::<3>::from_data(TensorData::new(pv.to_vec(), [b, q, t]), &Device::ndarray());
            let bt = Tensor::<3>::from_data(TensorData::new(bv.to_vec(), [b, t, w]), &Device::ndarray());
            let ot = Tensor::<1>::from_floats([ov], &Device::ndarray());
            let ov_out = host(banded_span_bias(pt, bt, ot));
            ov_out.iter().zip(&w_vec).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
        };
        let eps = 1e-3f32;
        let fd_o = ((eval_loss(&p_vec, &b_vec, o_val + eps) - eval_loss(&p_vec, &b_vec, o_val - eps)) / (2.0 * f64::from(eps))) as f32;
        assert!((go - fd_o).abs() < 1e-3, "oob grad mismatch: analytic {go} vs fd {fd_o}");
        for i in 0..p_vec.len() {
            let mut plus = p_vec.clone();
            let mut minus = p_vec.clone();
            plus[i] += eps;
            minus[i] -= eps;
            let fd = ((eval_loss(&plus, &b_vec, o_val) - eval_loss(&minus, &b_vec, o_val)) / (2.0 * f64::from(eps))) as f32;
            assert!((gp[i] - fd).abs() < 2e-3, "start_dist grad[{i}] mismatch: analytic {} vs fd {fd}", gp[i]);
        }
        for i in 0..b_vec.len() {
            let mut plus = b_vec.clone();
            let mut minus = b_vec.clone();
            plus[i] += eps;
            minus[i] -= eps;
            let fd = ((eval_loss(&p_vec, &plus, o_val) - eval_loss(&p_vec, &minus, o_val)) / (2.0 * f64::from(eps))) as f32;
            assert!((gb[i] - fd).abs() < 2e-3, "band grad[{i}] mismatch: analytic {} vs fd {fd}", gb[i]);
        }

        // 4. Extreme dynamic-range & zero-gradient regression checks (pre-launch critic audit):
        // (a) p = 1e-35, band = 100, oob = 0 -> exact log-sum-exp = ln(1e-35 * e^100 + 1) = 19.40952
        let p_tiny = Tensor::<3>::from_data(TensorData::new(vec![1e-35f32], [1, 1, 1]), &device).require_grad();
        let b_big = Tensor::<3>::from_data(TensorData::new(vec![100.0f32], [1, 1, 1]), &device).require_grad();
        let o_zero = Tensor::<1>::from_floats([0.0f32], &device).require_grad();
        let out_tiny = banded_span_bias(p_tiny.clone(), b_big.clone(), o_zero.clone());
        let val_tiny = host(out_tiny.clone().inner())[0];
        let expected_tiny = ((1e-35f64).ln() + 100.0f64).exp().ln_1p() as f32;
        assert!((val_tiny - expected_tiny).abs() < 1e-4, "log-sum-exp mismatch: {val_tiny} vs {expected_tiny}");
        let grads_tiny = out_tiny.sum().backward();
        assert!(host(b_big.grad(&grads_tiny).unwrap())[0].is_finite());
        assert!(host(o_zero.grad(&grads_tiny).unwrap())[0].is_finite());
        assert!(host(p_tiny.grad(&grads_tiny).unwrap())[0].is_finite());

        // (b) p = 0, band = 100, oob = 0, upstream grad = 0 -> exact 0 output & 0 finite grads (no 0*inf NaN)
        let p_zero = Tensor::<3>::from_data(TensorData::new(vec![0.0f32], [1, 1, 1]), &device).require_grad();
        let b_big2 = Tensor::<3>::from_data(TensorData::new(vec![100.0f32], [1, 1, 1]), &device).require_grad();
        let o_zero2 = Tensor::<1>::from_floats([0.0f32], &device).require_grad();
        let out_zero = banded_span_bias(p_zero.clone(), b_big2.clone(), o_zero2.clone());
        assert_eq!(host(out_zero.clone().inner())[0], 0.0);
        let grads_zero = (out_zero * Tensor::<3>::zeros([1, 1, 1], &device)).sum().backward();
        assert_eq!(host(p_zero.grad(&grads_zero).unwrap())[0], 0.0);
        assert_eq!(host(b_big2.grad(&grads_zero).unwrap())[0], 0.0);
        assert_eq!(host(o_zero2.grad(&grads_zero).unwrap())[0], 0.0);
    }

    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn h148_span_band_cuda_matches_ndarray_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let cpu = Device::ndarray().autodiff();
        let gpu = dre_core::gpu_device().autodiff();
        let (b, q, t, w) = (2usize, 16usize, 48usize, 28usize);

        let raw_p = Tensor::<3>::random([b, q, t + 1], burn::tensor::Distribution::Uniform(0.05, 1.0), &cpu);
        let p_vec = host((raw_p.clone() / raw_p.sum_dim(2)).slice([0..b, 0..q, 0..t]).inner());
        let band_vec = host(Tensor::<3>::random([b, t, w], burn::tensor::Distribution::Normal(-0.4, 0.9), &cpu).inner());
        let oob_vec = vec![-1.35f32];
        let weight_vec = host(Tensor::<3>::random([b, q, t], burn::tensor::Distribution::Normal(0.0, 1.0), &cpu).inner());

        let run = |dev: &Device| {
            let p = Tensor::<3>::from_data(TensorData::new(p_vec.clone(), [b, q, t]), dev).require_grad();
            let band = Tensor::<3>::from_data(TensorData::new(band_vec.clone(), [b, t, w]), dev).require_grad();
            let oob = Tensor::<1>::from_data(TensorData::new(oob_vec.clone(), [1]), dev).require_grad();
            let weight = Tensor::<3>::from_data(TensorData::new(weight_vec.clone(), [b, q, t]), dev);
            let out = banded_span_bias(p.clone(), band.clone(), oob.clone());
            let out_v = host(out.clone().inner());
            let grads = (out * weight).sum().backward();
            (
                out_v,
                host(p.grad(&grads).unwrap()),
                host(band.grad(&grads).unwrap()),
                host(oob.grad(&grads).unwrap()),
            )
        };
        let (co, cp, cb, cu) = run(&cpu);
        let (go, gp, gb, gu) = run(&gpu);
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        assert!(max_diff(&co, &go) < 1e-4, "forward max diff {}", max_diff(&co, &go));
        assert!(max_diff(&cp, &gp) < 1e-4, "grad_start max diff {}", max_diff(&cp, &gp));
        assert!(max_diff(&cb, &gb) < 1e-4, "grad_band max diff {}", max_diff(&cb, &gb));
        assert!(max_diff(&cu, &gu) < 1e-4, "grad_oob max diff {}", max_diff(&cu, &gu));
    }
}
