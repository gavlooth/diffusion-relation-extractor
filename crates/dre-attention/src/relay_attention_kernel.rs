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
    q_count: usize, row: usize, head: usize, first_query: usize, #[comptime] read: bool, #[comptime] rows_per_cube: usize, #[comptime] columns: usize,
) -> QueryLane {
    let query = first_query + UNIT_POS_X as usize / columns;
    let stop_query = min_index(first_query + rows_per_cube, q_count);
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

// Eight query rows by sixteen keys gives one pair per lane in four warps.
// At a fixed query row, sixteen lanes own four output components each.
pub(super) const QUERY_TILE_ROWS: usize = 8;
const KEY_TILE_ROWS: usize = 16;
// Leave one unused float after each 64-feature vector so neighboring rows
// use distinct shared-memory banks when lanes read the same feature.
const SHARED_VECTOR_STRIDE: usize = 65;

/// The CPU runtime schedules one OS worker per lane for workgroup barriers.
/// Use one lane per output row there, and let it visit every pair and component
/// in the same tiles. GPUs keep the four-warp tile and all sixteen relay keys
/// in a cube for the source-to-relay key adjoint.
pub(super) struct AttentionTile {
    pub(super) rows: usize,
    pub(super) columns: usize,
    relay_rows: usize,
}

impl AttentionTile {
    pub(super) fn for_device(device: &cubecl::Device) -> Self {
        if matches!(device, cubecl::Device::Cpu(_)) {
            Self { rows: 1, columns: 1, relay_rows: 1 }
        } else {
            Self { rows: QUERY_TILE_ROWS, columns: KEY_TILE_ROWS, relay_rows: 16 }
        }
    }

    pub(super) fn dim(&self) -> CubeDim {
        CubeDim::new_1d((self.rows * self.columns) as u32)
    }
}

#[cube]
fn sync_tile(#[comptime] columns: usize) {
    if comptime!(columns > 1usize) { sync_cube(); }
}

#[cube]
fn fill_query_tile<F: Float>(
    x: &CubeTensorView<F>, tile: &QueryLane, shared: &mut Shared<[f32]>, #[comptime] rows: usize,
) {
    let mut at = UNIT_POS_X as usize;
    while at < rows * 64usize {
        let row = at / 64usize;
        let query = tile.first_query + row;
        if query < tile.stop_query {
            let dim = at % 64usize;
            let from = offset4(x, tile.row, tile.head, query) + dim * x.stride(3);
            let dst = row * SHARED_VECTOR_STRIDE + dim;
            shared[dst] = f32::cast_from(x[from]);
        }
        at += CUBE_DIM_X as usize;
    }
}

#[cube]
fn load_key_tile<F: Float>(
    k: &CubeTensorView<F>, v: &CubeTensorView<F>, row: usize, head: usize, first: usize, keys: usize,
    shared_k: &mut Shared<[f32]>, shared_v: &mut Shared<[f32]>, #[comptime] columns: usize,
) {
    let mut load = UNIT_POS_X as usize;
    while load < keys * 64usize {
        let slot = load / 64usize;
        let token = first + slot;
        let dim = load % 64usize;
        let dst = slot * SHARED_VECTOR_STRIDE + dim;
        shared_k[dst] = f32::cast_from(k[offset4(k, row, head, token) + dim * k.stride(3)]);
        shared_v[dst] = f32::cast_from(v[offset4(v, row, head, token) + dim * v.stride(3)]);
        load += CUBE_DIM_X as usize;
    }
    sync_tile(columns);
}

#[cube]
fn scan_keys<F: Float>(
    k: &CubeTensorView<F>, v: &CubeTensorView<F>, row: usize, head: usize,
    first: usize, stop: usize, first_key: usize, stop_key: usize, active: bool,
    q: &Shared<[f32]>, g: &Shared<[f32]>, accum: &mut Array<f32>,
    shared_k: &mut Shared<[f32]>, shared_v: &mut Shared<[f32]>,
    first_weight: &mut Shared<[f32]>, second_weight: &mut Shared<[f32]>,
    mut maximum: f32, mut total: f32, correction: f32, #[comptime] backward: bool, #[comptime] columns: usize,
) -> (f32, f32) {
    let lane = UNIT_POS_X as usize;
    let column = lane % columns;
    let query_slot = lane / columns;
    let query_offset = query_slot * SHARED_VECTOR_STRIDE;
    let weights_offset = query_slot * KEY_TILE_ROWS;
    let mut base = first;
    while base < stop {
        let keys = min_index(KEY_TILE_ROWS, stop - base);
        load_key_tile(k, v, row, head, base, keys, shared_k, shared_v, columns);
        let mut pair_key = column;
        while pair_key < keys {
            if active && base + pair_key >= first_key && base + pair_key < stop_key {
                let key_offset = pair_key * SHARED_VECTOR_STRIDE;
                let mut dot = 0.0f32;
                let mut grad_value = 0.0f32;
                for dim in 0usize..64usize {
                    dot += q[query_offset + dim] * shared_k[key_offset + dim];
                    if comptime!(backward) { grad_value += g[query_offset + dim] * shared_v[key_offset + dim]; }
                }
                let at = weights_offset + pair_key;
                if comptime!(backward) {
                    let p = (dot * 0.125f32 - maximum).exp() / total;
                    first_weight[at] = p * (grad_value - correction) * 0.125f32;
                } else {
                    first_weight[at] = dot * 0.125f32;
                }
            }
            pair_key += columns;
        }
        sync_tile(columns);
        if comptime!(!backward) {
            // Advance online softmax in the original key order. Preserve a separate
            // maximum and sum even when scores are too large to add log(sum) safely.
            if active && column == 0usize {
                for slot in 0usize..keys {
                    let key = base + slot;
                    if key >= first_key && key < stop_key {
                        let at = weights_offset + slot;
                        let score = first_weight[at];
                        let next = if total == 0.0f32 || score > maximum { score } else { maximum };
                        let carry = if total == 0.0f32 { 0.0f32 } else { (maximum - next).exp() };
                        let p = (score - next).exp();
                        total = total * carry + p;
                        maximum = next;
                        first_weight[at] = p;
                        second_weight[at] = carry;
                    }
                }
            }
            sync_tile(columns);
        }
        if active {
            for slot in 0usize..keys {
                let key = base + slot;
                if key >= first_key && key < stop_key {
                    let at = weights_offset + slot;
                    let update = first_weight[at];
                    for part in 0usize..comptime!(64usize / columns) {
                        let d = column + part * columns;
                        if comptime!(backward) {
                            accum[part] += update * shared_k[slot * SHARED_VECTOR_STRIDE + d];
                        } else {
                            accum[part] = accum[part] * second_weight[at] + update * shared_v[slot * SHARED_VECTOR_STRIDE + d];
                        }
                    }
                }
            }
        }
        sync_tile(columns);
        base += keys;
    }
    (maximum, total)
}

#[cube]
fn scan_relay_keys<F: Float, I: Int>(
    rk: &CubeTensorView<F>, rv: &CubeTensorView<F>, ids: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    tile: &QueryLane, q: &Shared<[f32]>, g: &Shared<[f32]>, accum: &mut Array<f32>,
    shared_k: &mut Shared<[f32]>, shared_v: &mut Shared<[f32]>,
    first_weight: &mut Shared<[f32]>, second_weight: &mut Shared<[f32]>,
    mut maximum: f32, mut total: f32, correction: f32,
    #[comptime] read: bool, #[comptime] backward: bool, #[comptime] columns: usize,
) -> (f32, f32) {
    if comptime!(read) {
        // Every live query in this tile reads the same document.
        if tile.tile_first_key < tile.tile_stop_key {
            let (next_max, next_total) = scan_keys(rk, rv, tile.row, tile.head, 0usize, 16usize, 0usize, 16usize,
                tile.active, q, g, accum, shared_k, shared_v, first_weight, second_weight,
                maximum, total, correction, backward, columns);
            maximum = next_max;
            total = next_total;
        }
    } else {
        // A query tile can straddle packed documents. Load each document's relay keys once.
        let mut first = tile.first_query;
        while first < tile.stop_query {
            let (document, stop, real) = owner_run(ids, ends, tile.row, first, tile.stop_query);
            if !real { break; }
            let active = tile.active && tile.query >= first && tile.query < stop;
            let (next_max, next_total) = scan_keys(rk, rv, document, tile.head, 0usize, 16usize, 0usize, 16usize,
                active, q, g, accum, shared_k, shared_v, first_weight, second_weight,
                maximum, total, correction, backward, columns);
            maximum = next_max;
            total = next_total;
            first = stop;
        }
    }
    (maximum, total)
}
#[cube(launch)]
pub(super) fn relay_forward_kernel<F: Float, O: Float, I: Int>(
    q: &CubeTensorView<F>, k: &CubeTensorView<F>, v: &CubeTensorView<F>,
    cross_q: &CubeTensorView<F>, rk: &CubeTensorView<F>, rv: &CubeTensorView<F>,
    ids: &CubeTensorView<I>, starts: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    output: &mut CubeTensorView<O>, normalization: &mut CubeTensorView<f32>,
    #[define(F, O, I)] _types: [ElemType; 3], #[comptime] read: bool, #[comptime] relays: bool, #[comptime] rows: usize, #[comptime] columns: usize,
) {
    let heads = q.shape(1);
    let queries = q.shape(2);
    let tiles = (queries + rows - 1usize) / rows;
    let cube = CUBE_POS as usize;
    if cube >= q.shape(0) * heads * tiles { terminate!(); }
    let tile = query_lane(ids, starts, ends, queries, cube / (heads * tiles), cube / tiles % heads,
        (cube % tiles) * rows, read, rows, columns);
    let lane = UNIT_POS_X as usize;
    let column = lane % columns;
    let mut shared_k = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut shared_v = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut shared_q = Shared::<[f32]>::new_slice(comptime!(rows * SHARED_VECTOR_STRIDE));
    let mut first_weight = Shared::<[f32]>::new_slice(comptime!(rows * KEY_TILE_ROWS));
    let mut second_weight = Shared::<[f32]>::new_slice(comptime!(rows * KEY_TILE_ROWS));
    let mut accum = Array::<f32>::new(comptime!(64usize / columns));
    for part in 0usize..comptime!(64usize / columns) { accum[part] = 0.0f32; }
    fill_query_tile(q, &tile, &mut shared_q, rows);
    let (source_maximum, source_total) = scan_keys(
        k, v, tile.source_row, tile.head, tile.tile_first_key, tile.tile_stop_key, tile.first_key,
        tile.stop_key, tile.active, &shared_q, &shared_q, &mut accum, &mut shared_k, &mut shared_v,
        &mut first_weight, &mut second_weight, 0.0f32, 0.0f32, 0.0f32, false, columns,
    );
    let mut maximum = source_maximum;
    let mut total = source_total;
    if comptime!(relays) {
        if comptime!(!read) { fill_query_tile(cross_q, &tile, &mut shared_q, rows); }
        let (next_max, next_total) = scan_relay_keys(
            rk, rv, ids, ends, &tile, &shared_q, &shared_q, &mut accum, &mut shared_k, &mut shared_v,
            &mut first_weight, &mut second_weight, maximum, total, 0.0f32, read, false, columns,
        );
        maximum = next_max;
        total = next_total;
    }

    if tile.query < tile.stop_query {
        let n = tile.row * normalization.stride(0) + tile.head * normalization.stride(1)
            + tile.query * normalization.stride(2);
        // The online softmax state lives in column zero. Share the total before
        // the other columns write their owned output components.
        if column == 0usize {
            let count = n + normalization.stride(3);
            normalization[n] = if tile.active { maximum } else { 0.0f32 };
            normalization[count] = if tile.active { total } else { 1.0f32 };
            first_weight[(lane / columns) * KEY_TILE_ROWS] = total;
        }
    }
    sync_tile(columns);
    if tile.active {
        let base = tile.row * output.stride(0) + tile.head * output.stride(1) + tile.query * output.stride(2);
        let divisor = first_weight[(lane / columns) * KEY_TILE_ROWS];
        for part in 0usize..comptime!(64usize / columns) {
            let dst = base + (column + part * columns) * output.stride(3);
            output[dst] = O::cast_from(accum[part] / divisor);
        }
    }
}

#[cube(launch)]
pub(super) fn relay_query_backward_kernel<F: Float, G: Float, I: Int>(
    q: &CubeTensorView<F>, k: &CubeTensorView<F>, v: &CubeTensorView<F>,
    cross_q: &CubeTensorView<F>, rk: &CubeTensorView<F>, rv: &CubeTensorView<F>,
    ids: &CubeTensorView<I>, starts: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    delta: &CubeTensorView<f32>, normalization: &CubeTensorView<f32>, grad: &CubeTensorView<G>,
    dq: &mut CubeTensorView<F>, mut d_cross_q: ComptimeOption<&mut CubeTensorView<F>>,
    #[define(F, G, I)] _types: [ElemType; 3], #[comptime] read: bool, #[comptime] relays: bool, #[comptime] rows: usize, #[comptime] columns: usize,
) {
    let heads = q.shape(1);
    let queries = q.shape(2);
    let tiles = (queries + rows - 1usize) / rows;
    let cube = CUBE_POS as usize;
    if cube >= q.shape(0) * heads * tiles { terminate!(); }
    let tile = query_lane(ids, starts, ends, queries, cube / (heads * tiles), cube / tiles % heads,
        (cube % tiles) * rows, read, rows, columns);
    let column = UNIT_POS_X as usize % columns;
    let mut shared_k = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut shared_v = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut shared_q = Shared::<[f32]>::new_slice(comptime!(rows * SHARED_VECTOR_STRIDE));
    let mut shared_grad = Shared::<[f32]>::new_slice(comptime!(rows * SHARED_VECTOR_STRIDE));
    let mut first_weight = Shared::<[f32]>::new_slice(comptime!(rows * KEY_TILE_ROWS));
    let mut unused_weight = Shared::<[f32]>::new_slice(1usize);
    let mut accum = Array::<f32>::new(comptime!(64usize / columns));
    for part in 0usize..comptime!(64usize / columns) { accum[part] = 0.0f32; }
    fill_query_tile(q, &tile, &mut shared_q, rows);
    fill_query_tile(grad, &tile, &mut shared_grad, rows);
    let mut maximum = 0.0f32;
    let mut total = 1.0f32;
    let mut correction = 0.0f32;
    if tile.active {
        let n = offset4(normalization, tile.row, tile.head, tile.query);
        maximum = normalization[n];
        total = normalization[n + normalization.stride(3)];
        correction = delta[offset4(delta, tile.row, tile.head, tile.query)];
    }
    scan_keys(
        k, v, tile.source_row, tile.head, tile.tile_first_key, tile.tile_stop_key, tile.first_key,
        tile.stop_key, tile.active, &shared_q, &shared_grad, &mut accum, &mut shared_k, &mut shared_v,
        &mut first_weight, &mut unused_weight, maximum, total, correction, true, columns,
    );
    if comptime!(relays && !read) {
        if tile.active {
            let base = tile.row * dq.stride(0) + tile.head * dq.stride(1) + tile.query * dq.stride(2);
            for part in 0usize..comptime!(64usize / columns) {
                let dst = base + (column + part * columns) * dq.stride(3);
                dq[dst] = F::cast_from(accum[part]);
                accum[part] = 0.0f32;
            }
        }
        fill_query_tile(cross_q, &tile, &mut shared_q, rows);
    }
    if comptime!(relays) {
        scan_relay_keys(
            rk, rv, ids, ends, &tile, &shared_q, &shared_grad, &mut accum, &mut shared_k, &mut shared_v,
            &mut first_weight, &mut unused_weight, maximum, total, correction, read, true, columns,
        );
    }
    if tile.active {
        for part in 0usize..comptime!(64usize / columns) {
            let dim = column + part * columns;
            if comptime!(relays && !read) {
                #[comptime]
                if let ComptimeOption::Some(d_cross_q) = d_cross_q.as_mut() {
                    let dst = tile.row * d_cross_q.stride(0) + tile.head * d_cross_q.stride(1)
                        + tile.query * d_cross_q.stride(2) + dim * d_cross_q.stride(3);
                    d_cross_q[dst] = F::cast_from(accum[part]);
                }
            } else {
                let dst = tile.row * dq.stride(0) + tile.head * dq.stride(1)
                    + tile.query * dq.stride(2) + dim * dq.stride(3);
                dq[dst] = F::cast_from(accum[part]);
            }
        }
    }
}

#[cube]
fn accumulate_key_gradients<F: Float, G: Float>(
    q: &CubeTensorView<F>, grad: &CubeTensorView<G>, delta: &CubeTensorView<f32>,
    normalization: &CubeTensorView<f32>, row: usize, head: usize, first: usize, stop: usize,
    key_live: bool, first_query: usize, stop_query: usize, key: usize,
    keys: &Shared<[f32]>, values: &Shared<[f32]>,
    shared_q: &mut Shared<[f32]>, shared_grad: &mut Shared<[f32]>,
    weights: &mut Shared<[f32]>, score_grads: &mut Shared<[f32]>,
    key_sum: &mut Array<f32>, value_sum: &mut Array<f32>,
    #[comptime] local: bool, #[comptime] columns: usize,
) {
    let lane = UNIT_POS_X as usize;
    let key_slot = lane / columns;
    let column = lane % columns;
    let mut base = first;
    while base < stop {
        let count = min_index(KEY_TILE_ROWS, stop - base);
        let mut i = lane;
        while i < count * 64usize {
            let slot = i / 64usize;
            let query = base + slot;
            let dim = i % 64usize;
            let dst = slot * SHARED_VECTOR_STRIDE + dim;
            shared_q[dst] = f32::cast_from(q[offset4(q, row, head, query) + dim * q.stride(3)]);
            shared_grad[dst] = f32::cast_from(grad[offset4(grad, row, head, query) + dim * grad.stride(3)]);
            i += CUBE_DIM_X as usize;
        }
        sync_tile(columns);
        let mut pair_query = column;
        while pair_query < count {
            let query = base + pair_query;
            let mut valid = key_live;
            if comptime!(local) {
                valid = valid && query >= first_query && query < stop_query
                    && key + LOCAL_ATTENTION_RADIUS >= query && query + LOCAL_ATTENTION_RADIUS >= key;
            }
            if valid {
                let mut dot = 0.0f32;
                let mut product = 0.0f32;
                let query_offset = pair_query * SHARED_VECTOR_STRIDE;
                let key_offset = key_slot * SHARED_VECTOR_STRIDE;
                for dim in 0usize..64usize {
                    dot += shared_q[query_offset + dim] * keys[key_offset + dim];
                    product += shared_grad[query_offset + dim] * values[key_offset + dim];
                }
                let n = offset4(normalization, row, head, query);
                let weight = (dot * 0.125f32 - normalization[n]).exp() / normalization[n + normalization.stride(3)];
                let pair = key_slot * KEY_TILE_ROWS + pair_query;
                weights[pair] = weight;
                score_grads[pair] = weight * (product - delta[offset4(delta, row, head, query)]) * 0.125f32;
            }
            pair_query += columns;
        }
        sync_tile(columns);
        if key_live {
            for at in 0usize..count {
                let query = base + at;
                let mut valid = true;
                if comptime!(local) {
                    valid = query >= first_query && query < stop_query
                        && key + LOCAL_ATTENTION_RADIUS >= query && query + LOCAL_ATTENTION_RADIUS >= key;
                }
                if valid {
                    let pair = key_slot * KEY_TILE_ROWS + at;
                    for part in 0usize..comptime!(64usize / columns) {
                        let i = at * SHARED_VECTOR_STRIDE + column + part * columns;
                        key_sum[part] += score_grads[pair] * shared_q[i];
                        value_sum[part] += weights[pair] * shared_grad[i];
                    }
                }
            }
        }
        sync_tile(columns);
        base += count;
    }
}

#[cube(launch)]
pub(super) fn key_backward_kernel<F: Float, G: Float, I: Int>(
    q: &CubeTensorView<F>, k: &CubeTensorView<F>, v: &CubeTensorView<F>,
    starts_or_ids: &CubeTensorView<I>, ends: &CubeTensorView<I>,
    delta: &CubeTensorView<f32>, normalization: &CubeTensorView<f32>, grad: &CubeTensorView<G>,
    dk: &mut CubeTensorView<F>, dv: &mut CubeTensorView<F>,
    #[define(F, G, I)] _types: [ElemType; 3], #[comptime] local: bool, #[comptime] relay_keys: bool, #[comptime] rows: usize, #[comptime] columns: usize,
) {
    let heads = k.shape(1);
    let count = k.shape(2);
    let tiles = (count + rows - 1usize) / rows;
    let cube = CUBE_POS as usize;
    if cube >= k.shape(0) * heads * tiles { terminate!(); }
    let row = cube / (heads * tiles);
    let head = cube / tiles % heads;
    let base = (cube % tiles) * rows;
    let lane = UNIT_POS_X as usize;
    let column = lane % columns;
    let slot = lane / columns;
    let stop = min_index(base + rows, count);
    let key = base + slot;
    let mut keys = Shared::<[f32]>::new_slice(comptime!(rows * SHARED_VECTOR_STRIDE));
    let mut values = Shared::<[f32]>::new_slice(comptime!(rows * SHARED_VECTOR_STRIDE));
    let mut first_queries = Shared::<[u32]>::new_slice(rows);
    let mut stop_queries = Shared::<[u32]>::new_slice(rows);
    let mut shared_q = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut shared_grad = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut weights = Shared::<[f32]>::new_slice(comptime!(rows * KEY_TILE_ROWS));
    let mut score_grads = Shared::<[f32]>::new_slice(comptime!(rows * KEY_TILE_ROWS));
    let mut key_sum = Array::<f32>::new(comptime!(64usize / columns));
    let mut value_sum = Array::<f32>::new(comptime!(64usize / columns));

    load_key_tile(k, v, row, head, base, stop - base, &mut keys, &mut values, columns);
    for part in 0usize..comptime!(64usize / columns) {
        key_sum[part] = 0.0f32;
        value_sum[part] = 0.0f32;
    }
    if comptime!(local) {
        // Read interval metadata once per key, then share it with its pair lanes.
        if column == 0usize {
            let mut first = 0u32;
            let mut end = 0u32;
            if key < stop {
                let start = starts_or_ids[row * starts_or_ids.stride(0) + key * starts_or_ids.stride(1)];
                let last = ends[row * ends.stride(0) + key * ends.stride(1)];
                if last >= start {
                    first = u32::cast_from(start);
                    end = u32::cast_from(last) + 1u32;
                }
            }
            first_queries[slot] = first;
            stop_queries[slot] = end;
        }
        sync_tile(columns);
        let query_first = first_queries[slot] as usize;
        let query_stop = stop_queries[slot] as usize;
        accumulate_key_gradients(
            q, grad, delta, normalization, row, head, before_window(base),
            min_index(stop + LOCAL_ATTENTION_RADIUS, count), query_first < query_stop,
            query_first, query_stop, key, &keys, &values, &mut shared_q, &mut shared_grad,
            &mut weights, &mut score_grads, &mut key_sum, &mut value_sum, true, columns,
        );
    } else {
        let mut first = base;
        while first < stop {
            let (document, end, real) = if comptime!(relay_keys) {
                (row, stop, starts_or_ids[row * starts_or_ids.stride(0)] <= ends[row * ends.stride(0)])
            } else {
                owner_run(starts_or_ids, ends, row, first, stop)
            };
            if !real { break; }
            accumulate_key_gradients(
                q, grad, delta, normalization, document, head, 0usize, q.shape(2),
                key >= first && key < end, 0usize, 0usize, key, &keys, &values,
                &mut shared_q, &mut shared_grad, &mut weights, &mut score_grads,
                &mut key_sum, &mut value_sum, false, columns,
            );
            first = end;
        }
    }
    if key < stop {
        for part in 0usize..comptime!(64usize / columns) {
            let dim = column + part * columns;
            let key_out = row * dk.stride(0) + head * dk.stride(1) + key * dk.stride(2) + dim * dk.stride(3);
            let value_out = row * dv.stride(0) + head * dv.stride(1) + key * dv.stride(2) + dim * dv.stride(3);
            dk[key_out] = F::cast_from(key_sum[part]);
            dv[value_out] = F::cast_from(value_sum[part]);
        }
    }
}

#[cube(launch)]
fn relay_key_backward_kernel<F: Float, I: Int>(
    q: &CubeTensorView<F>, delta: &CubeTensorView<f32>, grad: &CubeTensorView<F>,
    rk: &CubeTensorView<F>, rv: &CubeTensorView<F>, doc_row: &CubeTensorView<I>,
    relay_start: &CubeTensorView<I>, relay_end: &CubeTensorView<I>, normalization: &CubeTensorView<f32>,
    drk: &mut CubeTensorView<F>, drv: &mut CubeTensorView<F>, #[define(F, I)] _types: [ElemType; 2],
    #[comptime] rows: usize, #[comptime] columns: usize,
) {
    let group = CUBE_POS as usize;
    let heads = q.shape(1);
    let tiles = comptime!(16usize / rows);
    if group >= rk.shape(0) * heads * tiles { terminate!(); }
    let relay_base = group % tiles * rows;
    let head = group / tiles % heads;
    let document = group / (heads * tiles);
    let start = relay_start[document * relay_start.stride(0)];
    let end = relay_end[document * relay_end.stride(0)];
    if end < start { terminate!(); }
    let row = u32::cast_from(doc_row[document * doc_row.stride(0)]) as usize;
    let lane = UNIT_POS_X as usize;
    let slot = relay_base + lane / columns;
    let column = lane % columns;
    let mut keys = Shared::<[f32]>::new_slice(comptime!(rows * SHARED_VECTOR_STRIDE));
    let mut values = Shared::<[f32]>::new_slice(comptime!(rows * SHARED_VECTOR_STRIDE));
    let mut queries = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut upstream = Shared::<[f32]>::new_slice(KEY_TILE_ROWS * SHARED_VECTOR_STRIDE);
    let mut weights = Shared::<[f32]>::new_slice(comptime!(rows * KEY_TILE_ROWS));
    let mut score_grads = Shared::<[f32]>::new_slice(comptime!(rows * KEY_TILE_ROWS));
    let mut key_sum = Array::<f32>::new(comptime!(64usize / columns));
    let mut value_sum = Array::<f32>::new(comptime!(64usize / columns));
    load_key_tile(rk, rv, document, head, relay_base, rows, &mut keys, &mut values, columns);
    for part in 0usize..comptime!(64usize / columns) {
        key_sum[part] = 0.0f32;
        value_sum[part] = 0.0f32;
    }
    // GPU cubes share each query and its adjoint across all relay keys.
    // A CPU cube evaluates one relay independently without a workgroup barrier.
    accumulate_key_gradients(
        q, grad, delta, normalization, row, head, u32::cast_from(start) as usize,
        u32::cast_from(end) as usize + 1usize, true, 0usize, 0usize, 0usize, &keys, &values,
        &mut queries, &mut upstream, &mut weights, &mut score_grads, &mut key_sum, &mut value_sum, false, columns,
    );
    for part in 0usize..comptime!(64usize / columns) {
        let dim = column + part * columns;
        let dst_k = document * drk.stride(0) + head * drk.stride(1) + slot * drk.stride(2) + dim * drk.stride(3);
        let dst_v = document * drv.stride(0) + head * drv.stride(1) + slot * drv.stride(2) + dim * drv.stride(3);
        drk[dst_k] = F::cast_from(key_sum[part]);
        drv[dst_v] = F::cast_from(value_sum[part]);
    }
}

fn relay_forward_cube(q: CubeTensor, k: CubeTensor, v: CubeTensor, cross_q: CubeTensor, rk: CubeTensor, rv: CubeTensor, ids: CubeTensor, starts: CubeTensor, ends: CubeTensor, _rows: CubeTensor, _relay_starts: CubeTensor, _relay_ends: CubeTensor) -> (CubeTensor, CubeTensor) {
    let [batch, heads, tokens, width] = q.shape().dims::<4>();
    assert_eq!(width, 64);
    let tile = AttentionTile::for_device(&q.device);
    let groups = batch * heads * tokens.div_ceil(tile.rows);
    let client = q.client.clone(); let device = q.device.clone(); let dtype = q.dtype; let int_dtype = ids.dtype;
    let output = super::attention_kernel::dense_zeros(&q, q.shape());
    let normalization = CubeBackend::float_zeros(Shape::new([batch, heads, tokens, 2]), &device, burn::tensor::DType::F32.into());
    relay_forward_kernel::launch(
        &client, super::attention_kernel::attention_cube_count(&client, groups), tile.dim(),
        q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), cross_q.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
        ids.into_tensor_arg(), starts.into_tensor_arg(), ends.into_tensor_arg(),
        output.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(),
        [dtype_to_storage_type(dtype), dtype_to_storage_type(dtype), dtype_to_storage_type(int_dtype)], false, true, tile.rows, tile.columns,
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
    let tile = AttentionTile::for_device(&q.device);
    let groups = batch * heads * tokens.div_ceil(tile.rows);
    let count = super::attention_kernel::attention_cube_count(&client, groups); let dim = tile.dim();
    let types = [dtype_to_storage_type(dtype), dtype_to_storage_type(int_dtype)];
    relay_query_backward_kernel::launch(
        &client, count.clone(), dim,
        q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(), cross_q.clone().into_tensor_arg(), rk.clone().into_tensor_arg(), rv.clone().into_tensor_arg(),
        ids.clone().into_tensor_arg(), starts.clone().into_tensor_arg(), ends.clone().into_tensor_arg(),
        delta.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(),
        dq.clone().into_tensor_arg(), Some(d_cross_q.clone().into_tensor_arg()).into(),
        [types[0], types[0], types[1]], false, true, tile.rows, tile.columns,
    );
    key_backward_kernel::launch(
        &client, count, dim,
        q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), starts.into_tensor_arg(), ends.into_tensor_arg(),
        delta.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), [types[0], types[0], types[1]], true, false, tile.rows, tile.columns,
    );
    relay_key_backward_kernel::launch(
        &client, super::attention_kernel::attention_cube_count(&client, documents * heads * (16 / tile.relay_rows)),
        CubeDim::new_1d((tile.relay_rows * tile.columns) as u32),
        cross_q.into_tensor_arg(), delta.into_tensor_arg(), grad.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
        rows.into_tensor_arg(), relay_starts.into_tensor_arg(), relay_ends.into_tensor_arg(), normalization.into_tensor_arg(),
        drk.clone().into_tensor_arg(), drv.clone().into_tensor_arg(), types, tile.relay_rows, tile.columns,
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
        let tile = AttentionTile::for_device(&q.device);
        if documents > 0 {
            let client = q.client.clone();
            let types = [dtype_to_storage_type(q.dtype), dtype_to_storage_type(DType::F32), dtype_to_storage_type(rows.dtype)];
            relay_forward_kernel::launch(
                &client, super::attention_kernel::attention_cube_count(&client, documents * heads * queries.div_ceil(tile.rows)), tile.dim(),
                q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
                q.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
                rows.into_tensor_arg(), starts.into_tensor_arg(), stops.into_tensor_arg(),
                output.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), types, true, true, tile.rows, tile.columns,
            );
        }
        (output, normalization)
    }

    fn relay_read_backward(
        q: CubeTensor, k: CubeTensor, v: CubeTensor, rk: CubeTensor, rv: CubeTensor,
        ids: CubeTensor, ends: CubeTensor, rows: CubeTensor, starts: CubeTensor, stops: CubeTensor,
        output: CubeTensor, normalization: CubeTensor, grad: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let [documents, heads, queries, _] = q.shape().dims::<4>();
        let [batch, _, tokens, _] = k.shape().dims::<4>();
        let zero = |tensor: &CubeTensor| super::attention_kernel::dense_zeros(tensor, tensor.shape());
        let (dq, dk, dv, drk, drv) = (zero(&q), zero(&k), zero(&v), zero(&rk), zero(&rv));
        if documents == 0 { return (dq, dk, dv, drk, drv); }

        let client = q.client.clone();
        let tile = AttentionTile::for_device(&q.device);
        let dim = tile.dim();
        let groups = documents * heads * queries.div_ceil(tile.rows);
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
            [types[0], dtype_to_storage_type(DType::F32), types[1]], true, true, tile.rows, tile.columns,
        );
        if batch * tokens > 0 {
            key_backward_kernel::launch(
                &client, count(batch * heads * tokens.div_ceil(tile.rows)), dim,
                q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(),
                ids.into_tensor_arg(), ends.into_tensor_arg(), delta.clone().into_tensor_arg(),
                normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(),
                dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), [types[0], dtype_to_storage_type(DType::F32), types[1]], false, false, tile.rows, tile.columns,
            );
        }
        key_backward_kernel::launch(
            &client, count(groups), dim,
            q.into_tensor_arg(), rk.into_tensor_arg(), rv.into_tensor_arg(),
            starts.into_tensor_arg(), stops.into_tensor_arg(), delta.into_tensor_arg(),
            normalization.into_tensor_arg(), grad.into_tensor_arg(),
            drk.clone().into_tensor_arg(), drv.clone().into_tensor_arg(), [types[0], dtype_to_storage_type(DType::F32), types[1]], false, true, tile.rows, tile.columns,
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
