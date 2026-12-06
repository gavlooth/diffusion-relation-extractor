//! F32 KronLSTM recurrence, one 64-lane workgroup per scan row and head.
//! Each lane owns one value column. Backward replays one chunk from a
//! boundary checkpoint; it never reconstructs a state by dividing by alpha.
//! `erase` and `write` are sigmoid-activated affine gates, including their
//! learned per-head biases. The shared mixer projections apply those biases;
//! this recurrence consumes the gates directly and returns their VJPs.
//! Input views retain their strides; newly allocated gradient outputs use dense
//! `[B,T,H,C]` indexing without borrowing mutable tensors through `ix`. Their
//! widths (32, 64, 1) are powers of two, so a pitched CUDA allocation has no row
//! padding; `empty` asserts it.
use burn::backend::{TensorMetadata, ops::FloatTensorOps};
use burn::{prelude::{Shape, Tensor as BurnTensor}, tensor::DType};
use cubecl::features::Plane as PlaneFeature;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::frontend::Tensor as View;
use cubecl::prelude::*;

const K: usize = 32;
const V: usize = 64;

/// Give each real document its own scan row. Grouping by length keeps the
/// number of gathered token positions below twice the real token count.
pub(crate) fn scan_documents(
    q: BurnTensor<4>, k: BurnTensor<4>, v: BurnTensor<4>, alpha: BurnTensor<4>,
    erase: BurnTensor<4>, write: BurnTensor<4>, layout: &dre_core::BatchLayout,
    tile: usize,
) -> crate::kron_ops::ScanOutput {
    use crate::kron_ops::{ScanOutput, scan};
    use burn::tensor::TensorData;
    use std::collections::BTreeMap;

    let [batch, time, heads, _] = q.dims();
    let documents = layout.host.documents_per_row();
    if documents.iter().all(|row| row.len() == 1) || documents.iter().all(Vec::is_empty) {
        let valid = layout.valid.clone().reshape([batch, time]);
        let reset = valid.zeros_like();
        return scan(q, k, v, alpha, erase, write, valid, reset, tile);
    }

    let mut groups = BTreeMap::<usize, Vec<(usize, usize)>>::new();
    for (row, lengths) in documents.iter().enumerate() {
        let mut start = row * time;
        for &length in lengths {
            groups.entry(length.next_power_of_two()).or_default().push((start, length));
            start += length;
        }
    }
    let tables = layout.tables(dre_core::LayoutTableKey::KronDocuments, |_, device| {
        let mut indices = Vec::new();
        let mut constants = Vec::new();
        let mut restore = vec![0i32; batch * time];
        let mut offset = 0usize;
        for docs in groups.values() {
            let width = docs.iter().map(|&(_, length)| length).max().unwrap();
            let size = docs.len() * width;
            let mut source = vec![0i32; size];
            let mut valid = vec![0.0f32; size];
            for (doc, &(start, length)) in docs.iter().enumerate() {
                for t in 0..length {
                    let i = doc * width + t;
                    source[i] = i32::try_from(start + t).unwrap();
                    restore[start + t] = i32::try_from(offset + i).unwrap();
                    valid[i] = 1.0;
                }
            }
            indices.push(BurnTensor::from_data(TensorData::new(source, [size]), device));
            constants.push(BurnTensor::from_data(TensorData::new(valid, [size]), device));
            offset += size;
        }
        indices.push(BurnTensor::from_data(TensorData::new(restore, [batch * time]), device));
        dre_core::LayoutTables { indices, constants }
    });
    let strategy = q.gradient_checkpointing_strategy();
    let index = |i: usize| {
        let tensor = tables.indices[i].clone();
        if let Some(strategy) = strategy {
            tensor.autodiff().with_gradient_checkpointing_strategy(strategy)
        } else { tensor }
    };
    let mut hidden = Vec::new();
    let mut surprises = Vec::new();
    for (g, docs) in groups.values().enumerate() {
        let source = index(g);
        let size = source.dims()[0];
        let n = docs.len();
        let width = size / n;
        let pack = |x: &BurnTensor<4>| {
            let channels = x.dims()[3];
            x.clone().reshape([batch * time, heads, channels]).select(0, source.clone())
                .reshape([n, width, heads, channels])
        };
        let valid = tables.constants[g].clone().reshape([n, width]);
        let valid = if let Some(strategy) = strategy {
            valid.autodiff().with_gradient_checkpointing_strategy(strategy)
        } else { valid };
        // Every row starts with a zero state; no interior token resets it.
        let reset = valid.zeros_like();
        let result = scan(pack(&q), pack(&k), pack(&v), pack(&alpha), pack(&erase), pack(&write),
            valid, reset, tile.min(width));
        hidden.push(result.hidden.reshape([size, heads, V]));
        surprises.push(result.surprise.reshape([size, heads, 1]));
    }
    let restore = index(groups.len());
    let unpack = |parts, channels| BurnTensor::<3>::cat(parts, 0).select(0, restore.clone())
        .reshape([batch, time, heads, channels]).mask_fill(layout.invalid.clone().unsqueeze_dim::<4>(3), 0.0);
    ScanOutput { hidden: unpack(hidden, V), surprise: unpack(surprises, 1) }
}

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
    mut checkpoint: ComptimeOption<&mut View<f32>>,
    mut auxiliary: ComptimeOption<&mut View<f32>>,
    #[comptime] chunk: usize,
    #[comptime] plane_width: usize,
) {
    let j = UNIT_POS as usize;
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
    let mut state = Array::<f32>::new(K);
    let partials = comptime!(V / plane_width);
    let mut reduction = Shared::<[f32]>::new_slice(partials * 2);
    let mut keys = Shared::<[f32]>::new_slice(2 * K);
    let mut i = 0usize;
    while i < K {
        state[i] = 0.0f32;
        i += 1;
    }
    let mut t = 0usize;
    if j < K { keys[j] = k[ix(k, b, t, h, j)]; }
    sync_cube();
    while t < time {
        let key_base = (t % 2usize) * K;
        #[comptime]
        if let ComptimeOption::Some(checkpoint) = checkpoint.as_mut() {
            if t % chunk == 0 {
                let stride = checkpoint.stride(0);
                i = 0;
                while i < K {
                    let dst = (((head * chunks + t / chunk) * K + i) * V + j) * stride;
                    checkpoint[dst] = state[i];
                    i += 1;
                }
            }
        }
        let active = valid[b * valid.stride(0) + t * valid.stride(1)] != 0.0f32;
        let restarting = reset[b * reset.stride(0) + t * reset.stride(1)] != 0.0f32;
        let mut value = 0.0f32;
        let mut bilinear = 0.0f32;
        let mut key_square = 0.0f32;
        if active {
            value = v[ix(v, b, t, h, j)];
            i = 0;
            while i < K {
                let key = keys[key_base + i];
                state[i] = if restarting {
                    0.0f32
                } else {
                    state[i] * alpha[ix(alpha, b, t, h, i)]
                };
                bilinear += key * state[i] * value;
                key_square += key * key;
                i += 1;
            }
        }
        let mut value_square = value * value;
        if comptime!(plane_width > 1) {
            bilinear = plane_sum(bilinear);
            value_square = plane_sum(value_square);
        }
        if j % plane_width == 0usize {
            let partial = j / plane_width;
            reduction[partial] = bilinear;
            reduction[partials + partial] = value_square;
        }
        sync_cube();
        let mut stride = (partials / 2).runtime();
        while stride > 1usize {
            if j < stride {
                reduction[j] += reduction[j + stride];
                reduction[partials + j] += reduction[partials + j + stride];
            }
            sync_cube();
            stride /= 2;
        }
        let mut p = reduction[0usize];
        let mut norm_square = reduction[partials];
        if comptime!(partials > 1) {
            p += reduction[1usize];
            norm_square += reduction[partials + 1usize];
        }
        let key_norm = f32::sqrt(key_square);
        let value_norm = f32::sqrt(norm_square);
        let mut correction = 0.0f32;
        if active {
            correction = write[ix(write, b, t, h, 0)] - erase[ix(erase, b, t, h, 0)] * p;
        }
        // Load the next key during the barrier that finishes this token’s reduction.
        if j < K && t + 1usize < time {
            let dst = K - key_base + j;
            keys[dst] = k[ix(k, b, t + 1usize, h, j)];
        }
        sync_cube();
        let mut output = 0.0f32;
        if active {
            i = 0;
            while i < K {
                state[i] += correction * keys[key_base + i] * value;
                output += q[ix(q, b, t, h, i)] * state[i];
                i += 1;
            }
        }
        let token = (b * time + t) * heads + h;
        let dst = (token * V + j) * packed_stride;
        packed[dst] = output / f32::sqrt(K as f32);
        if j == 0 {
            #[comptime]
            if let ComptimeOption::Some(auxiliary) = auxiliary.as_mut() {
                let stride = auxiliary.stride(0);
                let dst = (token * 4) * stride;
                auxiliary[dst] = correction;
                let dst = (token * 4 + 1) * stride;
                auxiliary[dst] = p;
                let dst = (token * 4 + 2) * stride;
                auxiliary[dst] = key_norm;
                let dst = (token * 4 + 3) * stride;
                auxiliary[dst] = value_norm;
            }
            let dst = (output_len + token) * packed_stride;
            packed[dst] = f32::abs(correction) * key_norm * value_norm;
        }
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
    #[comptime] plane_width: usize,
) {
    let j = UNIT_POS as usize;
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
    let mut state = Array::<f32>::new(K);
    let mut adjoint = Array::<f32>::new(K);
    let partials = comptime!(V / plane_width);
    let mut scalar = Shared::<[f32]>::new_slice(partials);
    let mut channels = Shared::<[f32]>::new_slice(3 * K * partials);
    let mut keys = Shared::<[f32]>::new_slice(chunk * K);
    let mut i = 0usize;
    while i < K {
        adjoint[i] = 0.0f32;
        i += 1;
    }
    let mut c = chunks;
    while c > 0 {
        c -= 1;
        i = 0;
        while i < K {
            state[i] = checkpoint[(((head * chunks + c) * K + i) * V + j) * checkpoint.stride(0)];
            i += 1;
        }
        let mut offset = j;
        while offset < chunk * K {
            let t = c * chunk + offset / K;
            if t < time { keys[offset] = k[ix(k, b, t, h, offset % K)]; }
            offset += V;
        }
        sync_cube();
        let mut r = 0usize;
        while r < chunk && c * chunk + r < time {
            let t = c * chunk + r;
            let token = (b * time + t) * heads + h;
            let active = valid[b * valid.stride(0) + t * valid.stride(1)] != 0.0f32;
            let restarting = reset[b * reset.stride(0) + t * reset.stride(1)] != 0.0f32;
            let correction = auxiliary[(token * 4) * auxiliary.stride(0)];
            let mut value = 0.0f32;
            if active { value = v[ix(v, b, t, h, j)]; }
            i = 0;
            while i < K {
                // This value column is read and written by this invocation only.
                let dst = (((head * chunk + r) * K + i) * V + j) * replay_stride;
                replay[dst] = state[i];
                if active {
                    let bar = if restarting {
                        0.0f32
                    } else {
                        alpha[ix(alpha, b, t, h, i)] * state[i]
                    };
                    state[i] = bar + correction * keys[r * K + i] * value;
                }
                i += 1;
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
                i = 0;
                while i < K {
                    adjoint[i] += q[ix(q, b, t, h, i)] * dy;
                    dr += adjoint[i] * keys[r * K + i] * value;
                    i += 1;
                }
            }
            if comptime!(plane_width > 1) { dr = plane_sum(dr); }
            if j % plane_width == 0usize { scalar[j / plane_width] = dr; }
            sync_cube();
            let mut stride = (partials / 2).runtime();
            while stride > 1usize {
                if j < stride {
                    scalar[j] += scalar[j + stride];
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
            dr = scalar[0usize];
            if comptime!(partials > 1) { dr += scalar[1usize]; }
            dr += score_grad * sign * key_norm * value_norm;
            let mut key_score_scale = 0.0f32;
            let mut value_score_scale = 0.0f32;
            if key_norm > 0.0f32 {
                key_score_scale = score_grad * f32::abs(correction) * value_norm / key_norm;
            }
            if value_norm > 0.0f32 {
                value_score_scale = score_grad * f32::abs(correction) * key_norm / value_norm;
            }
            let mut value_grad = 0.0f32;
            i = 0;
            while i < K {
                let mut query_grad = 0.0f32;
                let mut key_grad = 0.0f32;
                let mut decay_grad = 0.0f32;
                if active {
                    let key = keys[r * K + i];
                    let decay = alpha[ix(alpha, b, t, h, i)];
                    let previous = replay[(((head * chunk + r) * K + i) * V + j) * replay_stride];
                    let bar = if restarting { 0.0f32 } else { decay * previous };
                    query_grad = (bar + correction * key * value) * dy;
                    key_grad = correction * adjoint[i] * value - beta * dr * bar * value;
                    value_grad += correction * adjoint[i] * key - beta * dr * bar * key;
                    let dbar = adjoint[i] - beta * dr * key * value;
                    if restarting {
                        adjoint[i] = 0.0f32;
                    } else {
                        decay_grad = dbar * previous;
                        adjoint[i] = decay * dbar;
                    }
                }
                if comptime!(plane_width > 1) {
                    query_grad = plane_sum(query_grad);
                    key_grad = plane_sum(key_grad);
                    decay_grad = plane_sum(decay_grad);
                }
                if j % plane_width == 0usize {
                    let partial = j / plane_width;
                    channels[i * partials + partial] = query_grad;
                    channels[(K + i) * partials + partial] = key_grad;
                    channels[(2 * K + i) * partials + partial] = decay_grad;
                }
                i += 1;
            }
            sync_cube();
            if j < K {
                let key_index = token * K + j;
                let mut query_total = channels[j * partials];
                let mut key_total = channels[(K + j) * partials];
                let mut decay_total = channels[(2 * K + j) * partials];
                if comptime!(partials > 1) {
                    let mut part = 1usize;
                    while part < partials {
                        query_total += channels[j * partials + part];
                        key_total += channels[(K + j) * partials + part];
                        decay_total += channels[(2 * K + j) * partials + part];
                        part += 1usize;
                    }
                }
                dq[key_index] = query_total;
                let mut direct = 0.0f32;
                if active {
                    direct = key_score_scale * keys[r * K + j];
                }
                dk[key_index] = key_total + direct;
                da[key_index] = decay_total;
            }
            let value_index = token * V + j;
            dv[value_index] = value_grad + value_score_scale * value;
            if j == 0 {
                de[token] = -dr * p;
                dw[token] = dr;
            }
            // All lanes must finish reading scalar/channel reductions before reuse.
            sync_cube();
        }
    }
}
// The portable reduction uses one shared slot per lane. A fixed-size hardware
// plane combines its lanes in registers and writes only its subtotal.
pub(super) fn reduction_plane_width(q: &CubeTensor) -> usize {
    let properties = q.client.properties();
    let width = properties.hardware.plane_size_min;
    if properties.features.plane.contains(PlaneFeature::Ops)
        && width == properties.hardware.plane_size_max && matches!(width, 32 | 64) {
        width as usize
    } else { 1 }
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
    assert!(tensor.is_contiguous(), "Kron indexes its outputs as dense buffers");
    tensor
}

pub(super) fn count(reference: &CubeTensor, groups: usize) -> CubeCount {
    let (max_x, max_y, _) = reference.client.properties().hardware.max_cube_count;
    let (x, y) = workgroup_rectangle(groups, max_x, max_y);
    CubeCount::Static(x, y, 1)
}

fn workgroup_rectangle(groups: usize, max_x: u32, max_y: u32) -> (u32, u32) {
    assert!(groups > 0 && max_x > 0 && max_y > 0);
    // Keep an exact 1D grid when it fits. Otherwise use the fewest rows and
    // shrink their width so the last row has as few idle groups as possible.
    let y = groups.div_ceil(max_x as usize);
    let x = groups.div_ceil(y);
    assert!(
        y <= max_y as usize && x.saturating_mul(y) <= u32::MAX as usize,
        "Kron/HOLA exceeds device workgroup limits"
    );
    (x as u32, y as u32)
}

pub(crate) fn run_scan(
    q: CubeTensor, k: CubeTensor, v: CubeTensor, alpha: CubeTensor,
    erase: CubeTensor, write: CubeTensor, valid: CubeTensor, reset: CubeTensor,
    tile: usize, save_for_backward: bool,
) -> (CubeTensor, Option<(CubeTensor, CubeTensor)>) {
    let [batch, time, heads, _] = q.shape().dims::<4>();
    for tensor in [&q, &k, &v, &alpha, &erase, &write, &valid, &reset] {
        assert_eq!(tensor.dtype, DType::F32, "Kron scan requires f32");
        assert_eq!(tensor.device, q.device, "Kron inputs must share a device");
        assert_u32_tensor(tensor);
    }
    let packed_len = checked_elements(&[batch, time, heads, V + 1]);
    let packed = empty(&q, [packed_len]);
    let saved = save_for_backward.then(|| {
        checked_elements(&[batch, heads, tile, K, V]);
        let checkpoint_len = checked_elements(&[batch, heads, time.div_ceil(tile), K, V]);
        let auxiliary_len = checked_elements(&[batch, time, heads, 4]);
        (empty(&q, [checkpoint_len]), empty(&q, [auxiliary_len]))
    });
    forward_kernel::launch(
        &q.client, count(&q, batch * heads), CubeDim::new_1d(V as u32),
        q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
        alpha.into_tensor_arg(), erase.into_tensor_arg(), write.into_tensor_arg(),
        valid.into_tensor_arg(), reset.into_tensor_arg(), packed.clone().into_tensor_arg(),
        saved.as_ref().map(|(checkpoint, _)| checkpoint.clone().into_tensor_arg()).into(),
        saved.as_ref().map(|(_, auxiliary)| auxiliary.clone().into_tensor_arg()).into(),
        tile, reduction_plane_width(&q),
    );
    (packed, saved)
}

#[cfg(test)]
mod tests {
    #[test]
    fn workgroup_grid_uses_device_width_and_minimal_padding() {
        use super::workgroup_rectangle;
        assert_eq!(workgroup_rectangle(65_536, 2_147_483_647, 65_535), (65_536, 1));
        assert_eq!(workgroup_rectangle(65_536, 65_535, 65_535), (32_768, 2));
        assert_eq!(workgroup_rectangle(65_537, 65_535, 65_535), (32_769, 2));
        assert_eq!(workgroup_rectangle(25, 4, 8), (4, 7));
    }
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
        &q.client, count(&q, batch * heads), CubeDim::new_1d(V as u32),
        q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
        alpha.into_tensor_arg(), erase.into_tensor_arg(), valid.into_tensor_arg(),
        reset.into_tensor_arg(), checkpoint.into_tensor_arg(), auxiliary.into_tensor_arg(),
        upstream.into_tensor_arg(), replay.into_tensor_arg(), dq.clone().into_tensor_arg(),
        dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), da.clone().into_tensor_arg(),
        de.clone().into_tensor_arg(), dw.clone().into_tensor_arg(), tile, reduction_plane_width(&q),
    );
    (dq, dk, dv, da, de, dw)
}
