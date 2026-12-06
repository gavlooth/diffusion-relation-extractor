use burn::backend::{Backend, AutodiffBackend, backend_extension, autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients, ops::{Backward, Ops, OpsKind}}, cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps, tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::backend::TensorMetadata;
use burn::cubecl::prelude::*;
use burn::prelude::Shape;
use burn::tensor::DType;
use cubecl::frontend::{Array, Shared, Tensor as CubeTensorView};
use crate::LOCAL_ATTENTION_RADIUS;

fn relay_forward_meta(q: &TensorSpec, _k: &TensorSpec, _v: &TensorSpec, _cross_q: &TensorSpec, _rk: &TensorSpec, _rv: &TensorSpec, _ids: &TensorSpec, _start: &TensorSpec, _end: &TensorSpec, _rows: &TensorSpec, _starts: &TensorSpec, _ends: &TensorSpec) -> (TensorSpec, TensorSpec) {
    (q.clone(), TensorSpec::new(Shape::new([q.shape[0], q.shape[1], q.shape[2], 2]), burn::tensor::DType::F32))
}
fn relay_backward_meta(q: &TensorSpec, k: &TensorSpec, v: &TensorSpec, cross_q: &TensorSpec, rk: &TensorSpec, rv: &TensorSpec, _ids: &TensorSpec, _start: &TensorSpec, _end: &TensorSpec, _rows: &TensorSpec, _starts: &TensorSpec, _ends: &TensorSpec, _o: &TensorSpec, _normalization: &TensorSpec, _grad: &TensorSpec) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone(), cross_q.clone(), rk.clone(), rv.clone())
}

#[backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait RelayAttentionKernelOps: Backend {
    #[fusion(meta = relay_forward_meta)]
    fn relay_attention_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, cross_q: FloatTensor<Self>, relay_k: FloatTensor<Self>, relay_v: FloatTensor<Self>, doc_id: IntTensor<Self>, doc_start: IntTensor<Self>, doc_end: IntTensor<Self>, doc_row: IntTensor<Self>, relay_start: IntTensor<Self>, relay_end: IntTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = relay_backward_meta)]
    fn relay_attention_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, cross_q: FloatTensor<Self>, relay_k: FloatTensor<Self>, relay_v: FloatTensor<Self>, doc_id: IntTensor<Self>, doc_start: IntTensor<Self>, doc_end: IntTensor<Self>, doc_row: IntTensor<Self>, relay_start: IntTensor<Self>, relay_end: IntTensor<Self>, o: FloatTensor<Self>, normalization: FloatTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}
#[derive(Clone, Debug)]
struct RelayBackwardState<B: Backend> {
    q: B::FloatTensorPrimitive,
    k: B::FloatTensorPrimitive,
    v: B::FloatTensorPrimitive,
    cross_q: B::FloatTensorPrimitive,
    relay_k: B::FloatTensorPrimitive,
    relay_v: B::FloatTensorPrimitive,
    doc_id: B::IntTensorPrimitive,
    doc_start: B::IntTensorPrimitive,
    doc_end: B::IntTensorPrimitive,
    doc_row: B::IntTensorPrimitive,
    relay_start: B::IntTensorPrimitive,
    relay_end: B::IntTensorPrimitive,
    output: B::FloatTensorPrimitive,
    normalization: B::FloatTensorPrimitive,
}

#[derive(CubeType, Clone, Copy)]
struct QueryLane {
    row: usize,
    head: usize,
    query: usize,
    first_query: usize,
    stop_query: usize,
    source_row: usize,
    first_key: usize,
    stop_key: usize,
    tile_first_key: usize,
    tile_stop_key: usize,
    active: bool,
}

#[cube]
fn min_index(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

#[cube]
fn owner_run<I: Int>(
    ids: &CubeTensorView<I>, ends: &CubeTensorView<I>, row: usize, first: usize, limit: usize,
) -> (usize, usize, bool) {
    let end = ends[row * ends.stride(0) + first * ends.stride(1)];
    let real = end >= I::cast_from(first as u32);
    // Packed rows have only trailing padding.
    let mut owner = 0usize;
    let mut stop = limit;
    if real {
        owner = u32::cast_from(ids[row * ids.stride(0) + first * ids.stride(1)]) as usize;
        stop = min_index(limit, u32::cast_from(end) as usize + 1usize);
    }
    (owner, stop, real)
}

#[cube]
fn before_window(token: usize) -> usize {
    if token > LOCAL_ATTENTION_RADIUS { token - LOCAL_ATTENTION_RADIUS } else { 0usize }
}

#[cube]
fn offset4<F: Float>(x: &CubeTensorView<F>, row: usize, head: usize, token: usize) -> usize {
    row * x.stride(0) + head * x.stride(1) + token * x.stride(2)
}

#[cube]
fn query_lane<I: Int>(
    rows: &CubeTensorView<I>, starts: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    q_count: usize, row: usize, head: usize, first_query: usize, #[comptime] read: bool,
) -> QueryLane {
    let query = first_query + UNIT_POS_X as usize;
    let stop_query = min_index(first_query + 32usize, q_count);
    let mut source_row = row;
    let mut first_key = 0usize;
    let mut stop_key = 0usize;
    let mut tile_first_key = before_window(first_query);
    let mut tile_stop_key = min_index(stop_query + LOCAL_ATTENTION_RADIUS, q_count);
    let mut active = false;
    if comptime!(read) {
        let start = starts[row * starts.stride(0)];
        let end = ends[row * ends.stride(0)];
        source_row = u32::cast_from(rows[row * rows.stride(0)]) as usize;
        tile_first_key = 0usize;
        tile_stop_key = 0usize;
        if start <= end {
            first_key = u32::cast_from(start) as usize;
            stop_key = u32::cast_from(end) as usize + 1usize;
            tile_first_key = first_key;
            tile_stop_key = stop_key;
            active = query < stop_query;
        }
    } else if query < stop_query {
        let start = starts[row * starts.stride(0) + query * starts.stride(1)];
        let end = ends[row * ends.stride(0) + query * ends.stride(1)];
        if start <= end {
            let from = u32::cast_from(start) as usize;
            first_key = before_window(query);
            if first_key < from { first_key = from; }
            stop_key = min_index(u32::cast_from(end) as usize + 1usize, query + LOCAL_ATTENTION_RADIUS + 1usize);
            active = true;
        }
    }
    QueryLane {
        row, head, query, first_query, stop_query, source_row,
        first_key, stop_key, tile_first_key, tile_stop_key, active,
    }
}

#[cube]
fn load_key_tile<F: Float>(
    k: &CubeTensorView<F>, v: &CubeTensorView<F>, row: usize, head: usize, first: usize, keys: usize,
    shared_k: &mut Shared<[f32]>, shared_v: &mut Shared<[f32]>,
) {
    let mut load = UNIT_POS_X as usize;
    while load < keys * 64usize {
        let token = first + load / 64usize;
        let dim = load % 64usize;
        shared_k[load] = f32::cast_from(k[offset4(k, row, head, token) + dim * k.stride(3)]);
        shared_v[load] = f32::cast_from(v[offset4(v, row, head, token) + dim * v.stride(3)]);
        load += CUBE_DIM_X as usize;
    }
    sync_cube();
}

#[cube]
fn scan_keys<F: Float>(
    k: &CubeTensorView<F>, v: &CubeTensorView<F>, row: usize, head: usize,
    first: usize, stop: usize, first_key: usize, stop_key: usize, active: bool,
    q: &Array<f32>, g: &Array<f32>, accum: &mut Array<f32>,
    shared_k: &mut Shared<[f32]>, shared_v: &mut Shared<[f32]>,
    mut maximum: f32, mut total: f32, correction: f32, #[comptime] backward: bool,
) -> (f32, f32) {
    let mut base = first;
    while base < stop {
        let keys = min_index(32usize, stop - base);
        load_key_tile(k, v, row, head, base, keys, shared_k, shared_v);
        if active {
            let mut slot = 0usize;
            while slot < keys {
                let key = base + slot;
                if key >= first_key && key < stop_key {
                    let index = slot * 64usize;
                    let mut dot = 0.0f32;
                    let mut gv = 0.0f32;
                    let mut dim = 0usize;
                    while dim < 64usize {
                        dot += q[dim] * shared_k[index + dim];
                        if comptime!(backward) { gv += g[dim] * shared_v[index + dim]; }
                        dim += 1usize;
                    }
                    let score = dot * 0.125f32;
                    dim = 0usize;
                    if comptime!(backward) {
                        let p = (score - maximum).exp() / total;
                        let ds = p * (gv - correction) * 0.125f32;
                        while dim < 64usize {
                            accum[dim] += ds * shared_k[index + dim];
                            dim += 1usize;
                        }
                    } else {
                        let next = if total == 0.0f32 || score > maximum { score } else { maximum };
                        let alpha = if total == 0.0f32 { 0.0f32 } else { (maximum - next).exp() };
                        let p = (score - next).exp();
                        total = total * alpha + p;
                        while dim < 64usize {
                            accum[dim] = accum[dim] * alpha + p * shared_v[index + dim];
                            dim += 1usize;
                        }
                        maximum = next;
                    }
                }
                slot += 1usize;
            }
        }
        sync_cube();
        base += keys;
    }
    (maximum, total)
}

#[cube]
fn scan_relay_keys<F: Float, I: Int>(
    rk: &CubeTensorView<F>, rv: &CubeTensorView<F>, ids: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    lane: &QueryLane, q: &Array<f32>, g: &Array<f32>, accum: &mut Array<f32>,
    shared_k: &mut Shared<[f32]>, shared_v: &mut Shared<[f32]>,
    mut maximum: f32, mut total: f32, correction: f32,
    #[comptime] read: bool, #[comptime] backward: bool,
) -> (f32, f32) {
    if comptime!(read) {
        // Every live query in this workgroup reads the same document.
        if lane.tile_first_key < lane.tile_stop_key {
            let (next_max, next_total) = scan_keys(rk, rv, lane.row, lane.head, 0usize, 16usize, 0usize, 16usize,
                lane.active, q, g, accum, shared_k, shared_v, maximum, total, correction, backward);
            maximum = next_max;
            total = next_total;
        }
    } else {
        // A query tile can straddle packed documents. Load each document's relay keys once.
        let mut first = lane.first_query;
        while first < lane.stop_query {
            let (document, stop, real) = owner_run(ids, ends, lane.row, first, lane.stop_query);
            if !real { break; }
            let active = lane.active && lane.query >= first && lane.query < stop;
            let (next_max, next_total) = scan_keys(rk, rv, document, lane.head, 0usize, 16usize, 0usize, 16usize,
                active, q, g, accum, shared_k, shared_v, maximum, total, correction, backward);
            maximum = next_max;
            total = next_total;
            first = stop;
        }
    }
    (maximum, total)
}

#[cube(launch)]
fn relay_forward_kernel<F: Float, O: Float, I: Int>(
    q: &CubeTensorView<F>, k: &CubeTensorView<F>, v: &CubeTensorView<F>,
    cross_q: &CubeTensorView<F>, rk: &CubeTensorView<F>, rv: &CubeTensorView<F>,
    ids: &CubeTensorView<I>, starts: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    output: &mut CubeTensorView<O>, normalization: &mut CubeTensorView<f32>,
    #[define(F, O, I)] _types: [ElemType; 3], #[comptime] read: bool,
) {
    let heads = q.shape(1);
    let queries = q.shape(2);
    let tiles = (queries + 31usize) / 32usize;
    let cube = CUBE_POS as usize;
    if cube >= q.shape(0) * heads * tiles { terminate!(); }
    let lane = query_lane(ids, starts, ends, queries, cube / (heads * tiles), cube / tiles % heads,
        (cube % tiles) * 32usize, read);
    let mut shared_k = Shared::<[f32]>::new_slice(32usize * 64usize);
    let mut shared_v = Shared::<[f32]>::new_slice(32usize * 64usize);
    let mut q_vec = Array::<f32>::new(64usize);
    let g_vec = Array::<f32>::new(64usize);
    let mut accum = Array::<f32>::new(64usize);
    let qo = offset4(q, lane.row, lane.head, lane.query);
    let mut dim = 0usize;
    while dim < 64usize {
        q_vec[dim] = if lane.active { f32::cast_from(q[qo + dim * q.stride(3)]) } else { 0.0f32 };
        accum[dim] = 0.0f32;
        dim += 1usize;
    }
    let (maximum, total) = scan_keys(k, v, lane.source_row, lane.head, lane.tile_first_key, lane.tile_stop_key,
        lane.first_key, lane.stop_key, lane.active, &q_vec, &g_vec, &mut accum, &mut shared_k, &mut shared_v,
        0.0f32, 0.0f32, 0.0f32, false);
    if comptime!(!read) {
        if lane.active {
            let co = offset4(cross_q, lane.row, lane.head, lane.query);
            dim = 0usize;
            while dim < 64usize {
                q_vec[dim] = f32::cast_from(cross_q[co + dim * cross_q.stride(3)]);
                dim += 1usize;
            }
        }
    }
    let (maximum, total) = scan_relay_keys(rk, rv, ids, ends, &lane, &q_vec, &g_vec, &mut accum,
        &mut shared_k, &mut shared_v, maximum, total, 0.0f32, read, false);

    if lane.query < lane.stop_query {
        let norm_stride = normalization.stride(3);
        let n = lane.row * normalization.stride(0)
            + lane.head * normalization.stride(1)
            + lane.query * normalization.stride(2);
        normalization[n] = if lane.active { maximum } else { 0.0f32 };
        normalization[n + norm_stride] = if lane.active { total } else { 1.0f32 };
        if lane.active {
            let out = ((lane.row * heads + lane.head) * queries + lane.query) * 64usize;
            dim = 0usize;
            while dim < 64usize {
                output[out + dim] = O::cast_from(accum[dim] / total);
                dim += 1usize;
            }
        }
    }
}

#[cube(launch)]
fn relay_query_backward_kernel<F: Float, G: Float, I: Int>(
    q: &CubeTensorView<F>, k: &CubeTensorView<F>, v: &CubeTensorView<F>,
    cross_q: &CubeTensorView<F>, rk: &CubeTensorView<F>, rv: &CubeTensorView<F>,
    ids: &CubeTensorView<I>, starts: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    delta: &CubeTensorView<f32>, normalization: &CubeTensorView<f32>, grad: &CubeTensorView<G>,
    dq: &mut CubeTensorView<F>, mut d_cross_q: ComptimeOption<&mut CubeTensorView<F>>,
    #[define(F, G, I)] _types: [ElemType; 3], #[comptime] read: bool,
) {
    let heads = q.shape(1);
    let queries = q.shape(2);
    let tiles = (queries + 31usize) / 32usize;
    let cube = CUBE_POS as usize;
    if cube >= q.shape(0) * heads * tiles { terminate!(); }
    let lane = query_lane(ids, starts, ends, queries, cube / (heads * tiles), cube / tiles % heads,
        (cube % tiles) * 32usize, read);
    let mut shared_k = Shared::<[f32]>::new_slice(32usize * 64usize);
    let mut shared_v = Shared::<[f32]>::new_slice(32usize * 64usize);
    let mut q_vec = Array::<f32>::new(64usize);
    let mut g_vec = Array::<f32>::new(64usize);
    let mut accum = Array::<f32>::new(64usize);
    let qo = offset4(q, lane.row, lane.head, lane.query);
    let go = offset4(grad, lane.row, lane.head, lane.query);
    let mut dim = 0usize;
    while dim < 64usize {
        q_vec[dim] = if lane.active { f32::cast_from(q[qo + dim * q.stride(3)]) } else { 0.0f32 };
        g_vec[dim] = if lane.active { f32::cast_from(grad[go + dim * grad.stride(3)]) } else { 0.0f32 };
        accum[dim] = 0.0f32;
        dim += 1usize;
    }
    let mut maximum = 0.0f32;
    let mut total = 1.0f32;
    let mut correction = 0.0f32;
    if lane.active {
        let n = offset4(normalization, lane.row, lane.head, lane.query);
        maximum = normalization[n];
        total = normalization[n + normalization.stride(3)];
        correction = delta[offset4(delta, lane.row, lane.head, lane.query)];
    }
    scan_keys(k, v, lane.source_row, lane.head, lane.tile_first_key, lane.tile_stop_key,
        lane.first_key, lane.stop_key, lane.active, &q_vec, &g_vec, &mut accum, &mut shared_k, &mut shared_v,
        maximum, total, correction, true);
    let out = ((lane.row * heads + lane.head) * queries + lane.query) * 64usize;
    if comptime!(!read) {
        if lane.active {
            let co = offset4(cross_q, lane.row, lane.head, lane.query);
            dim = 0usize;
            while dim < 64usize {
                dq[out + dim] = F::cast_from(accum[dim]);
                accum[dim] = 0.0f32;
                q_vec[dim] = f32::cast_from(cross_q[co + dim * cross_q.stride(3)]);
                dim += 1usize;
            }
        }
    }
    scan_relay_keys(rk, rv, ids, ends, &lane, &q_vec, &g_vec, &mut accum, &mut shared_k, &mut shared_v,
        maximum, total, correction, read, true);
    if lane.active {
        dim = 0usize;
        while dim < 64usize {
            if comptime!(read) {
                dq[out + dim] = F::cast_from(accum[dim]);
            } else {
                #[comptime]
                if let ComptimeOption::Some(d_cross_q) = d_cross_q.as_mut() {
                    d_cross_q[out + dim] = F::cast_from(accum[dim]);
                }
            }
            dim += 1usize;
        }
    }
}

#[cube(launch)]
fn relay_read_key_backward_kernel<F: Float, I: Int>(
    q: &CubeTensorView<F>, k: &CubeTensorView<F>, v: &CubeTensorView<F>,
    ids_or_starts: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    delta: &CubeTensorView<f32>, normalization: &CubeTensorView<f32>, grad: &CubeTensorView<f32>,
    dk: &mut CubeTensorView<F>, dv: &mut CubeTensorView<F>,
    #[define(F, I)] _types: [ElemType; 2], #[comptime] relay_keys: bool,
) {
    let heads = k.shape(1);
    let keys = k.shape(2);
    let tiles = (keys + 31usize) / 32usize;
    let cube = CUBE_POS as usize;
    if cube >= k.shape(0) * heads * tiles { terminate!(); }
    let row = cube / (heads * tiles);
    let head = cube / tiles % heads;
    let base = (cube % tiles) * 32usize;
    let lane = UNIT_POS_X as usize;
    let key = base + lane;
    let limit = min_index(base + 32usize, keys);
    let mut live = key < limit;
    if live {
        if comptime!(relay_keys) {
            live = ids_or_starts[row * ids_or_starts.stride(0)] <= ends[row * ends.stride(0)];
        } else {
            live = ends[row * ends.stride(0) + key * ends.stride(1)] >= I::cast_from(key as u32);
        }
    }

    let mut key_vector = Array::<f32>::new(64usize);
    let mut key_sum = Array::<f32>::new(64usize);
    let mut value_sum = Array::<f32>::new(64usize);
    // Keep 16 queries and a tile of values in 16 KiB, with one value per lane at each component.
    let mut shared_value = Shared::<[f32]>::new_slice(64usize * 32usize);
    let mut shared_q = Shared::<[f32]>::new_slice(16usize * 64usize);
    let mut shared_grad = Shared::<[f32]>::new_slice(16usize * 64usize);
    if live {
        let kb = offset4(k, row, head, key);
        let vb = offset4(v, row, head, key);
        let mut dim = 0usize;
        while dim < 64usize {
            key_vector[dim] = f32::cast_from(k[kb + dim * k.stride(3)]);
            shared_value[dim * 32usize + lane] = f32::cast_from(v[vb + dim * v.stride(3)]);
            key_sum[dim] = 0.0f32;
            value_sum[dim] = 0.0f32;
            dim += 1usize;
        }
    }
    let mut first = base;
    while first < limit {
        let (document, stop, real) = if comptime!(relay_keys) {
            (row, limit, ids_or_starts[row * ids_or_starts.stride(0)] <= ends[row * ends.stride(0)])
        } else {
            owner_run(ids_or_starts, ends, row, first, limit)
        };
        if !real { break; }

        let mut load = lane;
        while load < 16usize * 64usize {
            let query = load / 64usize;
            let dim = load % 64usize;
            shared_q[load] = f32::cast_from(q[offset4(q, document, head, query) + dim * q.stride(3)]);
            shared_grad[load] = grad[offset4(grad, document, head, query) + dim * grad.stride(3)];
            load += CUBE_DIM_X as usize;
        }
        sync_cube();
        if live && key >= first && key < stop {
            let mut query = 0usize;
            while query < 16usize {
                let at = query * 64usize;
                let mut dot = 0.0f32;
                let mut gv = 0.0f32;
                let mut dim = 0usize;
                while dim < 64usize {
                    dot += shared_q[at + dim] * key_vector[dim];
                    gv += shared_grad[at + dim] * shared_value[dim * 32usize + lane];
                    dim += 1usize;
                }
                let n = offset4(normalization, document, head, query);
                let p = (dot * 0.125f32 - normalization[n]).exp() / normalization[n + normalization.stride(3)];
                let ds = p * (gv - delta[offset4(delta, document, head, query)]) * 0.125f32;
                dim = 0usize;
                while dim < 64usize {
                    key_sum[dim] += ds * shared_q[at + dim];
                    value_sum[dim] += p * shared_grad[at + dim];
                    dim += 1usize;
                }
                query += 1usize;
            }
        }
        sync_cube();
        first = stop;
    }
    if live {
        let out = ((row * heads + head) * keys + key) * 64usize;
        let mut dim = 0usize;
        while dim < 64usize {
            dk[out + dim] = F::cast_from(key_sum[dim]);
            dv[out + dim] = F::cast_from(value_sum[dim]);
            dim += 1usize;
        }
    }
}

#[cube(launch)]
fn relay_key_backward_kernel<F: Float, I: Int>(q: &CubeTensorView<F>, delta: &CubeTensorView<f32>, grad: &CubeTensorView<F>, rk: &CubeTensorView<F>, rv: &CubeTensorView<F>, doc_row: &CubeTensorView<I>, relay_start: &CubeTensorView<I>, relay_end: &CubeTensorView<I>, normalization: &CubeTensorView<f32>, drk: &mut CubeTensorView<F>, drv: &mut CubeTensorView<F>, #[define(F, I)] _types: [ElemType; 2]) {
    let heads = q.shape(1); let tokens = q.shape(2); let group = CUBE_POS as usize;
    let groups = rk.shape(0) * heads * 16usize;
    if group >= groups { terminate!(); }
    let slot = group % 16usize; let head = (group / 16usize) % heads; let document = group / (16usize * heads);
    let row = u32::cast_from(doc_row[document * doc_row.stride(0)]) as usize;
    let start = u32::cast_from(relay_start[document * relay_start.stride(0)]) as usize;
    let end = u32::cast_from(relay_end[document * relay_end.stride(0)]) as usize;
    let lane = UNIT_POS_X as usize;
    let mut dk0 = f32::cast_from(0.0_f32); let mut dk1 = f32::cast_from(0.0_f32);
    let mut dv0 = f32::cast_from(0.0_f32); let mut dv1 = f32::cast_from(0.0_f32);
    let kb = document * rk.stride(0) + head * rk.stride(1) + slot * rk.stride(2);
    let vb = document * rv.stride(0) + head * rv.stride(1) + slot * rv.stride(2);
    // Hold this relay slot's 64-dim K and V in registers across the 32 lanes (2 dims/lane)
    // and reduce dot/gv cooperatively across lanes instead of 32x redundant global scans.
    let rk0 = f32::cast_from(rk[kb + lane * rk.stride(3)]);
    let rk1 = f32::cast_from(rk[kb + (lane + 32usize) * rk.stride(3)]);
    let rv0 = f32::cast_from(rv[vb + lane * rv.stride(3)]);
    let rv1 = f32::cast_from(rv[vb + (lane + 32usize) * rv.stride(3)]);
    let mut shared_dot = Shared::<[f32]>::new_slice(32usize);
    let mut shared_gv = Shared::<[f32]>::new_slice(32usize);
    let mut query = start;
    while query <= end {
        if query < tokens {
            let qbase = row * q.stride(0) + head * q.stride(1) + query * q.stride(2);
            let normalization_offset = row * normalization.stride(0) + head * normalization.stride(1) + query * normalization.stride(2);
            let grad_base = row * grad.stride(0) + head * grad.stride(1) + query * grad.stride(2);
            let q0 = f32::cast_from(q[qbase + lane * q.stride(3)]);
            let q1 = f32::cast_from(q[qbase + (lane + 32usize) * q.stride(3)]);
            let g0 = f32::cast_from(grad[grad_base + lane * grad.stride(3)]);
            let g1 = f32::cast_from(grad[grad_base + (lane + 32usize) * grad.stride(3)]);
            shared_dot[lane] = q0 * rk0 + q1 * rk1;
            shared_gv[lane] = g0 * rv0 + g1 * rv1;
            sync_cube();
            let mut stride: usize = 16usize.runtime();
            while stride > 0usize {
                if lane < stride {
                    shared_dot[lane] = shared_dot[lane] + shared_dot[lane + stride];
                    shared_gv[lane] = shared_gv[lane] + shared_gv[lane + stride];
                }
                sync_cube();
                stride /= 2usize;
            }
            let dot = shared_dot[0usize];
            let gv = shared_gv[0usize];
            let correction = delta[row * delta.stride(0) + head * delta.stride(1) + query * delta.stride(2)];
            let p = (dot * f32::cast_from(0.125_f32) - normalization[normalization_offset]).exp() / normalization[normalization_offset + normalization.stride(3)];
            let ds = p * (gv - correction) * f32::cast_from(0.125_f32);
            dk0 += ds * q0;
            dk1 += ds * q1;
            dv0 += p * g0;
            dv1 += p * g1;
            sync_cube();
        }
        query += 1usize;
    }
    let drk_stride = drk.stride(3);
    let drv_stride = drv.stride(3);
    let drk_base = document * drk.stride(0) + head * drk.stride(1) + slot * drk.stride(2);
    let drv_base = document * drv.stride(0) + head * drv.stride(1) + slot * drv.stride(2);
    drk[drk_base + lane * drk_stride] = F::cast_from(dk0); drk[drk_base + (lane + 32usize) * drk_stride] = F::cast_from(dk1);
    drv[drv_base + lane * drv_stride] = F::cast_from(dv0); drv[drv_base + (lane + 32usize) * drv_stride] = F::cast_from(dv1);
}
fn relay_forward_cube(q: CubeTensor, k: CubeTensor, v: CubeTensor, cross_q: CubeTensor, rk: CubeTensor, rv: CubeTensor, ids: CubeTensor, starts: CubeTensor, ends: CubeTensor, _rows: CubeTensor, _relay_starts: CubeTensor, _relay_ends: CubeTensor) -> (CubeTensor, CubeTensor) {
    let [batch, heads, tokens, width] = q.shape().dims::<4>();
    assert_eq!(width, 64);
    let groups = batch * heads * tokens.div_ceil(32);
    let client = q.client.clone(); let device = q.device.clone(); let dtype = q.dtype; let int_dtype = ids.dtype;
    let output = super::attention_kernel::dense_zeros(&q, q.shape());
    let normalization = CubeBackend::float_zeros(Shape::new([batch, heads, tokens, 2]), &device, burn::tensor::DType::F32.into());
    relay_forward_kernel::launch(
        &client, super::attention_kernel::attention_cube_count(&client, groups), CubeDim::new_1d(32),
        q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), cross_q.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
        ids.into_tensor_arg(), starts.into_tensor_arg(), ends.into_tensor_arg(),
        output.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(),
        [dtype_to_storage_type(dtype), dtype_to_storage_type(dtype), dtype_to_storage_type(int_dtype)], false,
    );
    (output, normalization)
}

fn relay_backward_cube(
    q: CubeTensor, k: CubeTensor, v: CubeTensor, cross_q: CubeTensor, rk: CubeTensor, rv: CubeTensor,
    ids: CubeTensor, starts: CubeTensor, ends: CubeTensor, rows: CubeTensor, relay_starts: CubeTensor, relay_ends: CubeTensor,
    o: CubeTensor, normalization: CubeTensor, grad: CubeTensor,
) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
    let [batch, heads, tokens, width] = q.shape().dims::<4>();
    let [documents, _, _, _] = rk.shape().dims::<4>();
    assert_eq!(width, 64);
    let client = q.client.clone(); let device = q.device.clone(); let dtype = q.dtype; let int_dtype = ids.dtype;
    let dq = super::attention_kernel::dense_zeros(&q, q.shape());
    let d_cross_q = super::attention_kernel::dense_zeros(&cross_q, cross_q.shape());
    let dk = super::attention_kernel::dense_zeros(&q, k.shape());
    let dv = super::attention_kernel::dense_zeros(&q, v.shape());
    let drk = CubeBackend::float_zeros(rk.shape(), &device, dtype.into());
    let drv = CubeBackend::float_zeros(rv.shape(), &device, dtype.into());
    let delta = super::attention_kernel::backward_correction_cube(&o, &grad);
    let groups = batch * heads * tokens.div_ceil(32);
    let count = super::attention_kernel::attention_cube_count(&client, groups); let dim = CubeDim::new_1d(32);
    let types = [dtype_to_storage_type(dtype), dtype_to_storage_type(int_dtype)];
    relay_query_backward_kernel::launch(
        &client, count.clone(), dim,
        q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(), cross_q.clone().into_tensor_arg(), rk.clone().into_tensor_arg(), rv.clone().into_tensor_arg(),
        ids.clone().into_tensor_arg(), starts.clone().into_tensor_arg(), ends.clone().into_tensor_arg(),
        delta.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(),
        dq.clone().into_tensor_arg(), Some(d_cross_q.clone().into_tensor_arg()).into(),
        [types[0], types[0], types[1]], false,
    );
    super::attention_kernel::key_backward_kernel::launch(
        &client, count, dim,
        q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), starts.into_tensor_arg(), ends.into_tensor_arg(),
        delta.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), types,
    );
    relay_key_backward_kernel::launch(
        &client, super::attention_kernel::attention_cube_count(&client, documents * heads * 16), dim,
        cross_q.into_tensor_arg(), delta.into_tensor_arg(), grad.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
        rows.into_tensor_arg(), relay_starts.into_tensor_arg(), relay_ends.into_tensor_arg(), normalization.into_tensor_arg(),
        drk.clone().into_tensor_arg(), drv.clone().into_tensor_arg(), types,
    );
    (dq, dk, dv, d_cross_q, drk, drv)
}

impl RelayAttentionKernelOps for CubeBackend {
    fn relay_attention_forward(q: CubeTensor, k: CubeTensor, v: CubeTensor, cross_q: CubeTensor, relay_k: CubeTensor, relay_v: CubeTensor, doc_id: CubeTensor, doc_start: CubeTensor, doc_end: CubeTensor, doc_row: CubeTensor, relay_start: CubeTensor, relay_end: CubeTensor) -> (CubeTensor, CubeTensor) {
        relay_forward_cube(q, k, v, cross_q, relay_k, relay_v, doc_id, doc_start, doc_end, doc_row, relay_start, relay_end)
    }
    fn relay_attention_backward(q: CubeTensor, k: CubeTensor, v: CubeTensor, cross_q: CubeTensor, relay_k: CubeTensor, relay_v: CubeTensor, doc_id: CubeTensor, doc_start: CubeTensor, doc_end: CubeTensor, doc_row: CubeTensor, relay_start: CubeTensor, relay_end: CubeTensor, o: CubeTensor, normalization: CubeTensor, grad: CubeTensor) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        relay_backward_cube(q, k, v, cross_q, relay_k, relay_v, doc_id, doc_start, doc_end, doc_row, relay_start, relay_end, o, normalization, grad)
    }
}

impl<B: Backend + RelayAttentionKernelOps, C: CheckpointStrategy> RelayAttentionKernelOps for Autodiff<B, C> {
    fn relay_attention_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, cross_q: FloatTensor<Self>, rk: FloatTensor<Self>, rv: FloatTensor<Self>, ids: IntTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>, rows: IntTensor<Self>, relay_starts: IntTensor<Self>, relay_ends: IntTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct RelayBackward;
        impl<B: Backend + RelayAttentionKernelOps> Backward<B, 6> for RelayBackward {
            type State = RelayBackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 6>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nq, nk, nv, n_cross_q, nrk, nrv] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let RelayBackwardState { q, k, v, cross_q, relay_k, relay_v, doc_id, doc_start, doc_end, doc_row, relay_start, relay_end, output, normalization } = ops.state;
                let (dq, dk, dv, d_cross_q, drk, drv) = B::relay_attention_backward(q, k, v, cross_q, relay_k, relay_v, doc_id, doc_start, doc_end, doc_row, relay_start, relay_end, output, normalization, grad);
                if let Some(n) = nq { grads.register::<B>(n.id, dq); }
                if let Some(n) = nk { grads.register::<B>(n.id, dk); }
                if let Some(n) = nv { grads.register::<B>(n.id, dv); }
                if let Some(n) = n_cross_q { grads.register::<B>(n.id, d_cross_q); }
                if let Some(n) = nrk { grads.register::<B>(n.id, drk); }
                if let Some(n) = nrv { grads.register::<B>(n.id, drv); }
            }
        }
        let nodes = [q.node(), k.node(), v.node(), cross_q.node(), rk.node(), rv.node()];
        let (q, k, v, cross_q, rk, rv) = (q.into_primitive(), k.into_primitive(), v.into_primitive(), cross_q.into_primitive(), rk.into_primitive(), rv.into_primitive());
        let (o, normalization) = B::relay_attention_forward(q.clone(), k.clone(), v.clone(), cross_q.clone(), rk.clone(), rv.clone(), ids.clone(), starts.clone(), ends.clone(), rows.clone(), relay_starts.clone(), relay_ends.clone());
        let state = RelayBackwardState { q, k, v, cross_q, relay_k: rk, relay_v: rv, doc_id: ids, doc_start: starts, doc_end: ends, doc_row: rows, relay_start: relay_starts, relay_end: relay_ends, output: o.clone(), normalization: normalization.clone() };
        match RelayBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => (prep.finish(state, o), <Autodiff<B, C> as AutodiffBackend>::from_inner(normalization)),
            OpsKind::UnTracked(prep) => (prep.finish(o), <Autodiff<B, C> as AutodiffBackend>::from_inner(normalization)),
        }
    }
    fn relay_attention_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, cross_q: FloatTensor<Self>, rk: FloatTensor<Self>, rv: FloatTensor<Self>, ids: IntTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>, rows: IntTensor<Self>, relay_starts: IntTensor<Self>, relay_ends: IntTensor<Self>, o: FloatTensor<Self>, normalization: FloatTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let q = <Self as AutodiffBackend>::inner(q); let k = <Self as AutodiffBackend>::inner(k); let v = <Self as AutodiffBackend>::inner(v);
        let cross_q = <Self as AutodiffBackend>::inner(cross_q);
        let rk = <Self as AutodiffBackend>::inner(rk); let rv = <Self as AutodiffBackend>::inner(rv);
        let o = <Self as AutodiffBackend>::inner(o); let normalization = <Self as AutodiffBackend>::inner(normalization); let grad = <Self as AutodiffBackend>::inner(grad);
        let (dq, dk, dv, d_cross_q, drk, drv) = B::relay_attention_backward(q, k, v, cross_q, rk, rv, ids, starts, ends, rows, relay_starts, relay_ends, o, normalization, grad);
        (<Self as AutodiffBackend>::from_inner(dq), <Self as AutodiffBackend>::from_inner(dk), <Self as AutodiffBackend>::from_inner(dv), <Self as AutodiffBackend>::from_inner(d_cross_q), <Self as AutodiffBackend>::from_inner(drk), <Self as AutodiffBackend>::from_inner(drv))
    }
}
/// Returns output and FP32 `[row maximum, sum(exp(score - maximum))]` per query.
pub(crate) fn run_relay_windowed_attention(
    q: burn::Tensor<4>,
    k: burn::Tensor<4>,
    v: burn::Tensor<4>,
    cross_q: burn::Tensor<4>,
    relay_k: burn::Tensor<4>,
    relay_v: burn::Tensor<4>,
    layout: &dre_core::BatchLayout,
) -> (burn::Tensor<4>, burn::Tensor<4>) {
    let [batch, heads, tokens, width] = q.dims();
    let documents = layout.host.document_capacity();
    assert_eq!([batch,tokens],[layout.host.batch(),layout.host.tokens()]);
    assert_eq!(width, 64);
    assert_eq!(cross_q.dims(), q.dims());
    assert_eq!(cross_q.dtype(), q.dtype());
    assert_eq!(relay_k.dims(), [documents, heads, 16, 64]);
    assert_eq!(relay_v.dims(), [documents, heads, 16, 64]);
    let (output, normalization) = <burn::backend::Dispatch as RelayAttentionKernelOps>::relay_attention_forward(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        cross_q.into_dispatch(),
        relay_k.into_dispatch(),
        relay_v.into_dispatch(),
        layout.document_id.clone().into_dispatch(),
        layout.doc_start.clone().into_dispatch(),
        layout.doc_end.clone().into_dispatch(),
        layout.document_rows.clone().into_dispatch(),
        layout.document_start.clone().into_dispatch(),
        layout.document_end.clone().into_dispatch(),
    );
    (burn::Tensor::from_dispatch(output), burn::Tensor::from_dispatch(normalization))
}

fn read_forward_meta(
    q: &TensorSpec, _k: &TensorSpec, _v: &TensorSpec, _rk: &TensorSpec, _rv: &TensorSpec,
    _ids: &TensorSpec, _ends: &TensorSpec, _rows: &TensorSpec,
    _starts: &TensorSpec, _stops: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    let normalization = Shape::new([q.shape[0], q.shape[1], q.shape[2], 2]);
    (TensorSpec::new(q.shape.clone(), DType::F32), TensorSpec::new(normalization, DType::F32))
}

fn read_backward_meta(
    q: &TensorSpec, k: &TensorSpec, v: &TensorSpec, rk: &TensorSpec, rv: &TensorSpec,
    _ids: &TensorSpec, _ends: &TensorSpec, _rows: &TensorSpec, _starts: &TensorSpec, _stops: &TensorSpec,
    _output: &TensorSpec, _normalization: &TensorSpec, _grad: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone(), rk.clone(), rv.clone())
}

#[backend_extension(Cube, Autodiff, Fusion)]
trait RelayReadOps: Backend {
    #[fusion(meta = read_forward_meta)]
    fn relay_read_forward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        rk: FloatTensor<Self>, rv: FloatTensor<Self>, ids: IntTensor<Self>, ends: IntTensor<Self>,
        rows: IntTensor<Self>, starts: IntTensor<Self>, stops: IntTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = read_backward_meta)]
    fn relay_read_backward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        rk: FloatTensor<Self>, rv: FloatTensor<Self>, ids: IntTensor<Self>, ends: IntTensor<Self>,
        rows: IntTensor<Self>, starts: IntTensor<Self>, stops: IntTensor<Self>,
        output: FloatTensor<Self>, normalization: FloatTensor<Self>, grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

impl RelayReadOps for CubeBackend {
    fn relay_read_forward(
        q: CubeTensor, k: CubeTensor, v: CubeTensor, rk: CubeTensor, rv: CubeTensor,
        _ids: CubeTensor, _ends: CubeTensor, rows: CubeTensor, starts: CubeTensor, stops: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let [documents, heads, queries, _] = q.shape().dims::<4>();
        let output = Self::float_zeros(q.shape(), &q.device, DType::F32.into());
        let normalization = Self::float_zeros(
            Shape::new([documents, heads, queries, 2]), &q.device, DType::F32.into(),
        );
        if documents > 0 {
            let client = q.client.clone();
            let types = [dtype_to_storage_type(q.dtype), dtype_to_storage_type(DType::F32), dtype_to_storage_type(rows.dtype)];
            relay_forward_kernel::launch(
                &client, super::attention_kernel::attention_cube_count(&client, documents * heads), CubeDim::new_1d(32),
                q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
                q.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
                rows.into_tensor_arg(), starts.into_tensor_arg(), stops.into_tensor_arg(),
                output.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), types, true,
            );
        }
        (output, normalization)
    }

    fn relay_read_backward(
        q: CubeTensor, k: CubeTensor, v: CubeTensor, rk: CubeTensor, rv: CubeTensor,
        ids: CubeTensor, ends: CubeTensor, rows: CubeTensor, starts: CubeTensor, stops: CubeTensor,
        output: CubeTensor, normalization: CubeTensor, grad: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let [documents, heads, _, _] = q.shape().dims::<4>();
        let [batch, _, tokens, _] = k.shape().dims::<4>();
        let zero = |tensor: &CubeTensor| super::attention_kernel::dense_zeros(tensor, tensor.shape());
        let (dq, dk, dv, drk, drv) = (zero(&q), zero(&k), zero(&v), zero(&rk), zero(&rv));
        if documents == 0 { return (dq, dk, dv, drk, drv); }

        let client = q.client.clone();
        let dim = CubeDim::new_1d(32);
        let groups = documents * heads;
        let count = |groups| super::attention_kernel::attention_cube_count(&client, groups);
        let types = [dtype_to_storage_type(q.dtype), dtype_to_storage_type(rows.dtype)];
        let delta = super::attention_kernel::backward_correction_cube(&output, &grad);
        relay_query_backward_kernel::launch(
            &client, count(groups), dim,
            q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(),
            q.clone().into_tensor_arg(), rk.clone().into_tensor_arg(), rv.clone().into_tensor_arg(),
            rows.into_tensor_arg(), starts.clone().into_tensor_arg(), stops.clone().into_tensor_arg(),
            delta.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(),
            dq.clone().into_tensor_arg(), None.into(),
            [types[0], dtype_to_storage_type(DType::F32), types[1]], true,
        );
        if batch * tokens > 0 {
            relay_read_key_backward_kernel::launch(
                &client, count(batch * heads * tokens.div_ceil(32)), dim,
                q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
                ids.into_tensor_arg(), ends.into_tensor_arg(), delta.clone().into_tensor_arg(),
                normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(),
                dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), types, false,
            );
        }
        relay_read_key_backward_kernel::launch(
            &client, count(groups), dim,
            q.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
            starts.into_tensor_arg(), stops.into_tensor_arg(), delta.into_tensor_arg(),
            normalization.into_tensor_arg(), grad.into_tensor_arg(),
            drk.clone().into_tensor_arg(), drv.clone().into_tensor_arg(), types, true,
        );
        (dq, dk, dv, drk, drv)
    }
}

#[derive(Clone, Debug)]
struct ReadBackwardState<B: Backend> {
    q: FloatTensor<B>,
    k: FloatTensor<B>,
    v: FloatTensor<B>,
    rk: FloatTensor<B>,
    rv: FloatTensor<B>,
    ids: IntTensor<B>,
    ends: IntTensor<B>,
    rows: IntTensor<B>,
    starts: IntTensor<B>,
    stops: IntTensor<B>,
    output: FloatTensor<B>,
    normalization: FloatTensor<B>,
}

impl<B: Backend + RelayReadOps, C: CheckpointStrategy> RelayReadOps for Autodiff<B, C> {
    fn relay_read_forward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        rk: FloatTensor<Self>, rv: FloatTensor<Self>, ids: IntTensor<Self>, ends: IntTensor<Self>,
        rows: IntTensor<Self>, starts: IntTensor<Self>, stops: IntTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct ReadBackward;

        impl<B: Backend + RelayReadOps> Backward<B, 5> for ReadBackward {
            type State = ReadBackwardState<B>;

            fn backward(self, ops: Ops<Self::State, 5>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let grad = grads.consume::<B>(&ops.node);
                let ReadBackwardState { q, k, v, rk, rv, ids, ends, rows, starts, stops, output, normalization } = ops.state;
                let (dq, dk, dv, drk, drv) = B::relay_read_backward(
                    q, k, v, rk, rv, ids, ends, rows, starts, stops, output, normalization, grad,
                );
                for (parent, gradient) in ops.parents.into_iter().zip([dq, dk, dv, drk, drv]) {
                    if let Some(node) = parent { grads.register::<B>(node.id, gradient); }
                }
            }
        }

        let nodes = [q.node(), k.node(), v.node(), rk.node(), rv.node()];
        let [q, k, v, rk, rv] = [q, k, v, rk, rv].map(|value| value.into_primitive());
        let (output, normalization) = B::relay_read_forward(
            q.clone(), k.clone(), v.clone(), rk.clone(), rv.clone(),
            ids.clone(), ends.clone(), rows.clone(), starts.clone(), stops.clone(),
        );
        let state = ReadBackwardState {
            q, k, v, rk, rv, ids, ends, rows, starts, stops,
            output: output.clone(), normalization: normalization.clone(),
        };
        let output = match ReadBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(state, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        };
        (output, <Self as AutodiffBackend>::from_inner(normalization))
    }

    fn relay_read_backward(
        q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        rk: FloatTensor<Self>, rv: FloatTensor<Self>, ids: IntTensor<Self>, ends: IntTensor<Self>,
        rows: IntTensor<Self>, starts: IntTensor<Self>, stops: IntTensor<Self>,
        output: FloatTensor<Self>, normalization: FloatTensor<Self>, grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let [q, k, v, rk, rv, output, normalization, grad] =
            [q, k, v, rk, rv, output, normalization, grad].map(<Self as AutodiffBackend>::inner);
        let (dq, dk, dv, drk, drv) = B::relay_read_backward(
            q, k, v, rk, rv, ids, ends, rows, starts, stops, output, normalization, grad,
        );
        let [dq, dk, dv, drk, drv] = [dq, dk, dv, drk, drv].map(<Self as AutodiffBackend>::from_inner);
        (dq, dk, dv, drk, drv)
    }
}

pub(crate) fn run_relay_read(
    query: burn::Tensor<4>, source_k: burn::Tensor<4>, source_v: burn::Tensor<4>,
    relay_k: burn::Tensor<4>, relay_v: burn::Tensor<4>, layout: &dre_core::BatchLayout,
) -> burn::Tensor<4> {
    let [documents, heads, relays, width] = query.dims();
    assert_eq!(documents, layout.host.document_capacity());
    assert_eq!([relays, width], [16, 64]);
    assert_eq!(source_k.dims(), [layout.host.batch(), heads, layout.host.tokens(), width]);
    assert_eq!(source_v.dims(), source_k.dims());
    assert_eq!(relay_k.dims(), query.dims());
    assert_eq!(relay_v.dims(), query.dims());
    assert!([&source_k, &source_v, &relay_k, &relay_v].iter().all(|value| value.dtype() == query.dtype()));
    let (output, _) = <burn::backend::Dispatch as RelayReadOps>::relay_read_forward(
        query.into_dispatch(), source_k.into_dispatch(), source_v.into_dispatch(),
        relay_k.into_dispatch(), relay_v.into_dispatch(),
        layout.document_id.clone().into_dispatch(), layout.doc_end.clone().into_dispatch(),
        layout.document_rows.clone().into_dispatch(), layout.document_start.clone().into_dispatch(),
        layout.document_end.clone().into_dispatch(),
    );
    burn::Tensor::from_dispatch(output)
}
