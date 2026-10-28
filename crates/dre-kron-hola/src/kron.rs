//! FP32 KronLSTM recurrence, one 256-lane workgroup per batch/head.
//! Four lanes partition each value column into eight-key shards. Backward
//! replays bounded checkpoint tiles; it never divides a state by alpha.
//! `erase` and `write` are sigmoid-activated affine gates, including their
//! learned per-head biases. The shared mixer projections apply those biases;
//! this recurrence consumes the gates directly and returns their VJPs.
//! Input views retain their strides; newly allocated gradient outputs use dense
//! `[B,T,H,C]` indexing without borrowing mutable tensors through `ix`.
use burn::backend::{TensorMetadata, ops::FloatTensorOps};
use burn::{prelude::Shape, tensor::DType};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::frontend::Tensor as View;
use cubecl::prelude::*;

const K: usize = 32;
const V: usize = 64;
const PARTITIONS: usize = 4;

#[cube]
pub(super) fn ix(x: &View<f32>, b: usize, t: usize, h: usize, i: usize) -> usize {
    b * x.stride(0) + t * x.stride(1) + h * x.stride(2) + i * x.stride(3)
}

#[cube(launch)]
fn forward_kernel(
    q: &View<f32>,
    k: &View<f32>,
    v: &View<f32>,
    alpha: &View<f32>,
    erase: &View<f32>,
    write: &View<f32>,
    valid: &View<f32>,
    reset: &View<f32>,
    packed: &mut View<f32>,
    checkpoint: &mut View<f32>,
    auxiliary: &mut View<f32>,
    #[comptime] chunk: usize,
) {
    let lane = UNIT_POS as usize;
    let j = lane % V;
    let shard = lane / V;
    let head = CUBE_POS as usize;
    let h = head % q.shape(2);
    let b = head / q.shape(2);
    if b >= q.shape(0) {
        terminate!();
    }
    let time = q.shape(1);
    let heads = q.shape(2);
    let chunks = (time + chunk - 1) / chunk;
    let output_len = q.shape(0) * time * heads * V;
    let packed_stride = packed.stride(0);
    let checkpoint_stride = checkpoint.stride(0);
    let auxiliary_stride = auxiliary.stride(0);
    let mut state = Array::<f32>::new(K / PARTITIONS);
    let mut reduction = Shared::<[f32]>::new_slice(V * PARTITIONS * 3);
    let mut a = 0usize;
    while a < K / PARTITIONS {
        state[a] = 0.0f32;
        a += 1;
    }
    let mut t = 0usize;
    while t < time {
        if t % chunk == 0 {
            a = 0;
            while a < K / PARTITIONS {
                let i = shard * (K / PARTITIONS) + a;
                checkpoint[(((head * chunks + t / chunk) * K + i) * V + j) * checkpoint_stride] = state[a];
                a += 1;
            }
        }
        let active = valid[b * valid.stride(0) + t * valid.stride(1)] != 0.0f32;
        let restarting = reset[b * reset.stride(0) + t * reset.stride(1)] != 0.0f32;
        let mut value = 0.0f32;
        let mut bilinear = 0.0f32;
        let mut key_square = 0.0f32;
        if active {
            value = v[ix(v, b, t, h, j)];
            a = 0;
            while a < K / PARTITIONS {
                let i = shard * (K / PARTITIONS) + a;
                let key = k[ix(k, b, t, h, i)];
                state[a] = if restarting {
                    0.0f32
                } else {
                    state[a] * alpha[ix(alpha, b, t, h, i)]
                };
                bilinear += key * state[a] * value;
                key_square += key * key;
                a += 1;
            }
        }
        reduction[lane] = bilinear;
        reduction[V * PARTITIONS + lane] = if shard == 0 { value * value } else { 0.0f32 };
        reduction[2 * V * PARTITIONS + lane] = if j == 0 { key_square } else { 0.0f32 };
        sync_cube();
        let mut stride = 32usize;
        stride *= PARTITIONS;
        while stride > 0 {
            if lane < stride {
                reduction[lane] += reduction[lane + stride];
                reduction[V * PARTITIONS + lane] += reduction[V * PARTITIONS + lane + stride];
                reduction[2 * V * PARTITIONS + lane] +=
                    reduction[2 * V * PARTITIONS + lane + stride];
            }
            sync_cube();
            stride /= 2;
        }
        let p = reduction[0];
        let key_norm = f32::sqrt(reduction[2 * V * PARTITIONS]);
        let value_norm = f32::sqrt(reduction[V * PARTITIONS]);
        let mut correction = 0.0f32;
        if active {
            correction = write[ix(write, b, t, h, 0)] - erase[ix(erase, b, t, h, 0)] * p;
        }
        sync_cube();
        let mut output = 0.0f32;
        if active {
            a = 0;
            while a < K / PARTITIONS {
                let i = shard * (K / PARTITIONS) + a;
                state[a] += correction * k[ix(k, b, t, h, i)] * value;
                output += q[ix(q, b, t, h, i)] * state[a];
                a += 1;
            }
        }
        reduction[lane] = output;
        sync_cube();
        stride = PARTITIONS / 2;
        while stride > 0 {
            if shard < stride {
                reduction[lane] += reduction[lane + stride * V];
            }
            sync_cube();
            stride /= 2;
        }
        let token = (b * time + t) * heads + h;
        if shard == 0 {
            packed[(token * V + j) * packed_stride] = reduction[j] / f32::sqrt(K as f32);
        }
        if lane == 0 {
            auxiliary[(token * 4) * auxiliary_stride] = correction;
            auxiliary[(token * 4 + 1) * auxiliary_stride] = p;
            auxiliary[(token * 4 + 2) * auxiliary_stride] = key_norm;
            auxiliary[(token * 4 + 3) * auxiliary_stride] = value_norm;
            packed[(output_len + token) * packed_stride] = f32::abs(correction) * key_norm * value_norm;
        }
        sync_cube();
        t += 1;
    }
}

#[cube(launch)]
fn backward_kernel(
    q: &View<f32>,
    k: &View<f32>,
    v: &View<f32>,
    alpha: &View<f32>,
    erase: &View<f32>,
    valid: &View<f32>,
    reset: &View<f32>,
    checkpoint: &View<f32>,
    auxiliary: &View<f32>,
    upstream: &View<f32>,
    replay: &mut View<f32>,
    dq: &mut View<f32>,
    dk: &mut View<f32>,
    dv: &mut View<f32>,
    da: &mut View<f32>,
    de: &mut View<f32>,
    dw: &mut View<f32>,
    #[comptime] chunk: usize,
) {
    let lane = UNIT_POS as usize;
    let j = lane % V;
    let shard = lane / V;
    let head = CUBE_POS as usize;
    let h = head % q.shape(2);
    let b = head / q.shape(2);
    if b >= q.shape(0) {
        terminate!();
    }
    let time = q.shape(1);
    let heads = q.shape(2);
    let chunks = (time + chunk - 1) / chunk;
    let output_len = q.shape(0) * time * heads * V;
    let replay_stride = replay.stride(0);
    let mut state = Array::<f32>::new(K / PARTITIONS);
    let mut adjoint = Array::<f32>::new(K / PARTITIONS);
    let mut scalar = Shared::<[f32]>::new_slice(V * PARTITIONS);
    let mut channels = Shared::<[f32]>::new_slice(3 * K * V);
    let mut a = 0usize;
    while a < K / PARTITIONS {
        adjoint[a] = 0.0f32;
        a += 1;
    }
    let mut c = chunks;
    while c > 0 {
        c -= 1;
        a = 0;
        while a < K / PARTITIONS {
            let i = shard * (K / PARTITIONS) + a;
            state[a] = checkpoint[(((head * chunks + c) * K + i) * V + j) * checkpoint.stride(0)];
            a += 1;
        }
        let mut r = 0usize;
        while r < chunk && c * chunk + r < time {
            let t = c * chunk + r;
            let token = (b * time + t) * heads + h;
            let active = valid[b * valid.stride(0) + t * valid.stride(1)] != 0.0f32;
            let restarting = reset[b * reset.stride(0) + t * reset.stride(1)] != 0.0f32;
            let correction = auxiliary[(token * 4) * auxiliary.stride(0)];
            a = 0;
            while a < K / PARTITIONS {
                let i = shard * (K / PARTITIONS) + a;
                replay[(((head * chunk + r) * K + i) * V + j) * replay_stride] = state[a];
                if active {
                    let bar = if restarting {
                        0.0f32
                    } else {
                        alpha[ix(alpha, b, t, h, i)] * state[a]
                    };
                    state[a] = bar + correction * k[ix(k, b, t, h, i)] * v[ix(v, b, t, h, j)];
                }
                a += 1;
            }
            r += 1;
        }
        while r > 0 {
            r -= 1;
            let t = c * chunk + r;
            let token = (b * time + t) * heads + h;
            let active = valid[b * valid.stride(0) + t * valid.stride(1)] != 0.0f32;
            let restarting = reset[b * reset.stride(0) + t * reset.stride(1)] != 0.0f32;
            let correction = auxiliary[(token * 4) * auxiliary.stride(0)];
            let p = auxiliary[(token * 4 + 1) * auxiliary.stride(0)];
            let key_norm = auxiliary[(token * 4 + 2) * auxiliary.stride(0)];
            let value_norm = auxiliary[(token * 4 + 3) * auxiliary.stride(0)];
            let mut value = 0.0f32;
            let mut dy = 0.0f32;
            let mut beta = 0.0f32;
            let mut score_grad = 0.0f32;
            let mut dr = 0.0f32;
            if active {
                value = v[ix(v, b, t, h, j)];
                beta = erase[ix(erase, b, t, h, 0)];
                dy = upstream[(token * V + j) * upstream.stride(0)] / f32::sqrt(K as f32);
                score_grad = upstream[(output_len + token) * upstream.stride(0)];
                a = 0;
                while a < K / PARTITIONS {
                    let i = shard * (K / PARTITIONS) + a;
                    adjoint[a] += q[ix(q, b, t, h, i)] * dy;
                    dr += adjoint[a] * k[ix(k, b, t, h, i)] * value;
                    a += 1;
                }
            }
            scalar[lane] = dr;
            sync_cube();
            let mut stride = 32usize;
            stride *= PARTITIONS;
            while stride > 0 {
                if lane < stride {
                    scalar[lane] += scalar[lane + stride];
                }
                sync_cube();
                stride /= 2;
            }
            let mut sign = 0.0f32;
            if correction > 0.0f32 {
                sign = 1.0f32;
            } else if correction < 0.0f32 {
                sign = -1.0f32;
            }
            dr = scalar[0] + score_grad * sign * key_norm * value_norm;
            let mut key_score_scale = 0.0f32;
            let mut value_score_scale = 0.0f32;
            if key_norm > 0.0f32 {
                key_score_scale = score_grad * f32::abs(correction) * value_norm / key_norm;
            }
            if value_norm > 0.0f32 {
                value_score_scale = score_grad * f32::abs(correction) * key_norm / value_norm;
            }
            let mut value_grad = 0.0f32;
            a = 0;
            while a < K / PARTITIONS {
                let i = shard * (K / PARTITIONS) + a;
                let mut query_grad = 0.0f32;
                let mut key_grad = 0.0f32;
                let mut decay_grad = 0.0f32;
                if active {
                    let key = k[ix(k, b, t, h, i)];
                    let decay = alpha[ix(alpha, b, t, h, i)];
                    let previous = replay[(((head * chunk + r) * K + i) * V + j) * replay_stride];
                    let bar = if restarting { 0.0f32 } else { decay * previous };
                    query_grad = (bar + correction * key * value) * dy;
                    key_grad = correction * adjoint[a] * value - beta * dr * bar * value;
                    value_grad += correction * adjoint[a] * key - beta * dr * bar * key;
                    let dbar = adjoint[a] - beta * dr * key * value;
                    if restarting {
                        adjoint[a] = 0.0f32;
                    } else {
                        decay_grad = dbar * previous;
                        adjoint[a] = decay * dbar;
                    }
                }
                channels[i * V + j] = query_grad;
                channels[(K + i) * V + j] = key_grad;
                channels[(2 * K + i) * V + j] = decay_grad;
                a += 1;
            }
            // Every lane has consumed dr before reusing scalar for the value VJP.
            sync_cube();
            scalar[lane] = value_grad;
            sync_cube();
            stride = V / 2;
            while stride > 0 {
                if j < stride {
                    a = 0;
                    while a < K / PARTITIONS {
                        let i = shard * (K / PARTITIONS) + a;
                        channels[i * V + j] += channels[i * V + j + stride];
                        channels[(K + i) * V + j] += channels[(K + i) * V + j + stride];
                        channels[(2 * K + i) * V + j] += channels[(2 * K + i) * V + j + stride];
                        a += 1;
                    }
                }
                if stride < PARTITIONS && shard < stride {
                    scalar[lane] += scalar[lane + stride * V];
                }
                sync_cube();
                stride /= 2;
            }
            if j < K / PARTITIONS {
                let i = shard * (K / PARTITIONS) + j;
                dq[token * K + i] = channels[i * V];
                let mut direct = 0.0f32;
                if active {
                    direct = key_score_scale * k[ix(k, b, t, h, i)];
                }
                dk[token * K + i] = channels[(K + i) * V] + direct;
                da[token * K + i] = channels[(2 * K + i) * V];
            }
            if shard == 0 {
                dv[token * V + j] = scalar[j] + value_score_scale * value;
            }
            if lane == 0 {
                de[token] = -dr * p;
                dw[token] = dr;
            }
            // Protect value-VJP readers before the next token overwrites scalar.
            sync_cube();
        }
    }
}
fn checked_elements(dims: &[usize]) -> usize {
    let elements = dims
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .expect("Kron tensor element count overflows usize");
    assert!(
        elements <= u32::MAX as usize,
        "fused Kron exceeds 32-bit addressing"
    );
    elements
}

fn assert_u32_tensor(tensor: &CubeTensor) {
    let dims = tensor.meta.shape().as_slice();
    checked_elements(dims);
    let mut span = 1usize;
    for (&dim, &stride) in dims.iter().zip(tensor.meta.strides().iter()) {
        assert!(
            stride <= u32::MAX as usize,
            "Kron stride exceeds 32-bit addressing"
        );
        span = dim
            .saturating_sub(1)
            .checked_mul(stride)
            .and_then(|offset| span.checked_add(offset))
            .expect("Kron tensor address span overflows usize");
    }
    assert!(
        span <= u32::MAX as usize,
        "Kron tensor span exceeds 32-bit addressing"
    );
    assert!(
        tensor.handle.size() / tensor.elem_size() as u64 <= u32::MAX as u64,
        "Kron backing buffer exceeds 32-bit addressing",
    );
}

fn empty(reference: &CubeTensor, dims: impl Into<Shape>) -> CubeTensor {
    let shape = dims.into();
    checked_elements(shape.as_slice());
    let tensor = CubeBackend::float_empty(shape, &reference.device, DType::F32.into());
    assert_u32_tensor(&tensor);
    tensor
}

fn count(reference: &CubeTensor, heads: usize) -> CubeCount {
    let (max_x, max_y, _) = reference.client.properties().hardware.max_cube_count;
    let x = heads.min(max_x.min(65535) as usize).max(1);
    let y = heads.div_ceil(x);
    assert!(
        y <= max_y as usize,
        "Kron scan exceeds device workgroup limits"
    );
    CubeCount::Static(x as u32, y as u32, 1)
}

pub(crate) fn run_scan(
    q: CubeTensor, k: CubeTensor, v: CubeTensor, alpha: CubeTensor,
    erase: CubeTensor, write: CubeTensor, valid: CubeTensor, reset: CubeTensor,
    tile: usize,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let [batch, time, heads, _] = q.shape().dims::<4>();
    for tensor in [&q, &k, &v, &alpha, &erase, &write, &valid, &reset] {
        assert_eq!(tensor.dtype, DType::F32, "Kron scan requires f32");
        assert_eq!(tensor.device, q.device, "Kron inputs must share a device");
        assert_u32_tensor(tensor);
    }
    checked_elements(&[batch, heads, tile, K, V]);
    let checkpoint_len = checked_elements(&[batch, heads, time.div_ceil(tile), K, V]);
    let auxiliary_len = checked_elements(&[batch, time, heads, 4]);
    let packed_len = checked_elements(&[batch, time, heads, V + 1]);
    let packed = empty(&q, [packed_len]);
    let checkpoint = empty(&q, [checkpoint_len]);
    let auxiliary = empty(&q, [auxiliary_len]);
    forward_kernel::launch(
        &q.client, count(&q, batch * heads), CubeDim::new_1d((V * PARTITIONS) as u32),
        q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
        alpha.into_tensor_arg(), erase.into_tensor_arg(), write.into_tensor_arg(),
        valid.into_tensor_arg(), reset.into_tensor_arg(), packed.clone().into_tensor_arg(),
        checkpoint.clone().into_tensor_arg(), auxiliary.clone().into_tensor_arg(), tile,
    );
    (packed, checkpoint, auxiliary)
}

pub(crate) fn run_backward(
    q: CubeTensor, k: CubeTensor, v: CubeTensor, alpha: CubeTensor,
    erase: CubeTensor, upstream: CubeTensor, checkpoint: CubeTensor,
    auxiliary: CubeTensor, valid: CubeTensor, reset: CubeTensor, tile: usize,
) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
    let [batch, _, heads, _] = q.shape().dims::<4>();
    for tensor in [&q, &k, &v, &alpha, &erase, &upstream, &checkpoint, &auxiliary, &valid, &reset] {
        assert_u32_tensor(tensor);
    }
    let replay_len = checked_elements(&[batch, heads, tile, K, V]);
    let replay = empty(&q, [replay_len]);
    let dq = empty(&q, q.shape());
    let dk = empty(&q, k.shape());
    let dv = empty(&q, v.shape());
    let da = empty(&q, alpha.shape());
    let de = empty(&q, erase.shape());
    let dw = empty(&q, erase.shape());
    backward_kernel::launch(
        &q.client, count(&q, batch * heads), CubeDim::new_1d((V * PARTITIONS) as u32),
        q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
        alpha.into_tensor_arg(), erase.into_tensor_arg(), valid.into_tensor_arg(),
        reset.into_tensor_arg(), checkpoint.into_tensor_arg(), auxiliary.into_tensor_arg(),
        upstream.into_tensor_arg(), replay.into_tensor_arg(), dq.clone().into_tensor_arg(),
        dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), da.clone().into_tensor_arg(),
        de.clone().into_tensor_arg(), dw.clone().into_tensor_arg(), tile,
    );
    (dq, dk, dv, da, de, dw)
}
