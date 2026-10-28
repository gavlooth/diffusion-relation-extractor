//! Document-relative exact HOLA memory (HOLA, arXiv:2607.02303).
//!
//! Selection and attention identities follow delta-block-lm 6231ba0a's
//! kernels/hola.rs. Unlike its physical execution chunks, these logical chunks
//! start at each document boundary. Source features are immutable; only original
//! positions are cached. The recurrence's numerical tile is not a HOLA span.
//! Mutable state initialized from folded literals or compile-time dimensions is
//! explicitly promoted to runtime scalars for CubeCL's dynamic control flow.
use std::ops::Range;
use burn::prelude::*;
use burn::tensor::{DType, Tensor, TensorData};
use burn::backend::{TensorMetadata, ops::FloatTensorOps, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use cubecl::frontend::Tensor as View;

pub const DEFAULT_CAPACITY: usize = 64;
pub const DEFAULT_LOGICAL_SPAN: usize = 256;
const K: usize = 32;
const V: usize = 64;
const SCALE: f32 = 0.1767766952966369;

/// Reusable host-planned source boundaries, independent of head and score.
///
/// `ranges[row]` contains disjoint, increasing half-open source documents.
/// Reverse-direction callers reverse tokens *within* these same ranges first.
/// Positions outside every range are padding and always emit zero. No source
/// scores or GPU tensors are read back to construct this plan.
#[derive(Clone, Debug)]
pub struct HolaPlan {
    pub(crate) map: Tensor<3>,
    pub(crate) documents: Tensor<2>,
    pub(crate) snapshots: usize,
    pub(crate) logical_span: usize,
    pub(crate) capacity: usize,
    batch: usize,
    time: usize,
}

impl HolaPlan {
    pub fn new(ranges: &[Vec<Range<usize>>], sequence_len: usize, logical_span: usize,
        capacity: usize, device: &Device) -> Self {
        assert!(!ranges.is_empty() && sequence_len > 0, "HOLA requires nonempty batch/time");
        assert!(sequence_len <= 1 << 24, "HOLA float positions must be exact");
        assert!((1..=256).contains(&logical_span), "HOLA logical span must be 1..=256");
        assert!((1..=64).contains(&capacity), "HOLA capacity must be 1..=64");
        let batch = ranges.len();
        let mut map = vec![-1.0f32; batch * sequence_len * 3];
        for row in 0..batch { for t in 0..sequence_len {
            let i = (row * sequence_len + t) * 3;
            map[i] = t as f32;
            map[i + 1] = t as f32;
        }}
        let mut documents = Vec::new();
        let mut snapshots = 0usize;
        for (row, docs) in ranges.iter().enumerate() {
            let mut previous_end = 0;
            for doc in docs {
                assert!(doc.start >= previous_end && doc.start < doc.end && doc.end <= sequence_len,
                    "HOLA document ranges must be nonempty, disjoint, ordered and in bounds");
                previous_end = doc.end;
                let base = snapshots;
                let count = (doc.len() - 1) / logical_span;
                snapshots += count;
                assert!(snapshots <= 1 << 24, "HOLA snapshot positions must be exact");
                documents.extend([row as f32, doc.start as f32, doc.end as f32, base as f32]);
                for first in (doc.start..doc.end).step_by(logical_span) {
                    let end = (first + logical_span).min(doc.end);
                    let chunk = (first - doc.start) / logical_span;
                    let snapshot = if chunk == 0 { -1.0 } else { (base + chunk - 1) as f32 };
                    for t in first..end {
                        let i = (row * sequence_len + t) * 3;
                        map[i..i + 3].copy_from_slice(&[first as f32, end as f32, snapshot]);
                    }
                }
            }
        }
        // A single empty descriptor permits an entirely padded batch; no source
        // or snapshot is written by its selection group.
        if documents.is_empty() { documents.extend([0.0; 4]); }
        let document_count = documents.len() / 4;
        Self {
            map: Tensor::from_data(TensorData::new(map, [batch, sequence_len, 3]), device),
            documents: Tensor::from_data(TensorData::new(documents, [document_count, 4]), device),
            snapshots, logical_span, capacity, batch, time: sequence_len,
        }
    }

    /// Number of full position snapshots (the empty first-chunk cache is implicit).
    /// At most floor(T/logical_span) per row, not one capacity-sized cache per token.
    pub fn snapshot_count(&self) -> usize { self.snapshots }
    pub fn logical_span(&self) -> usize { self.logical_span }
    pub fn capacity(&self) -> usize { self.capacity }
    pub(crate) fn shape(&self) -> [usize; 2] { [self.batch, self.time] }
}

#[cube]
fn ix(x: &View<f32>, b: usize, t: usize, h: usize, c: usize) -> usize {
    b * x.stride(0) + t * x.stride(1) + h * x.stride(2) + c * x.stride(3)
}
#[cube]
fn metadata(map: &View<f32>, b: usize, t: usize, c: usize) -> f32 {
    map[b * map.stride(0) + t * map.stride(1) + c * map.stride(2)]
}
#[cube]
fn active(map: &View<f32>, b: usize, t: usize) -> bool {
    metadata(map, b, t, 1) > metadata(map, b, t, 0)
}
#[cube]
fn earlier(score: f32, position: f32, other_score: f32, other_position: f32) -> bool {
    score > other_score || (score == other_score && position < other_position)
}

#[cube(launch)]
fn selection_kernel(scores: &View<f32>, documents: &View<f32>,
    schedule: &mut View<f32>, expiry: &mut View<f32>,
    #[comptime] capacity: usize, #[comptime] span: usize) {
    let lane = UNIT_POS as usize;
    let group = CUBE_POS as usize;
    let heads = scores.shape(2);
    let d = group / heads;
    let h = group % heads;
    if d >= documents.shape(0) { terminate!(); }
    let row = d * documents.stride(0);
    let b = documents[row] as usize;
    let start = documents[row + documents.stride(1)] as usize;
    let end = documents[row + 2 * documents.stride(1)] as usize;
    let base = documents[row + 3 * documents.stride(1)] as usize;
    let time = scores.shape(1);
    let mut cache = Shared::<[f32]>::new_slice(capacity);
    let mut next = Shared::<[f32]>::new_slice(capacity);
    let mut positions = Shared::<[f32]>::new_slice(capacity + span);
    let mut priorities = Shared::<[f32]>::new_slice(capacity + span);
    if lane < capacity { cache[lane] = -1.0f32; }
    sync_cube();
    let mut first = start;
    while first < end {
        let last = usize::min(first + span, end);
        if lane < capacity { next[lane] = -1.0f32; }
        let mut i = lane;
        while i < capacity + span {
            let mut p: f32 = f32::new(-1.0f32);
            if i < capacity { p = cache[i]; }
            else {
                let t = first + i - capacity;
                if t < last {
                    p = t as f32;
                    expiry[(b * time + t) * heads + h] = last as f32;
                }
            }
            positions[i] = p;
            let mut score = 0.0f32;
            if p >= 0.0f32 { score = scores[ix(scores, b, p as usize, h, 0)]; }
            priorities[i] = score;
            i += V;
        }
        sync_cube();
        // The final chunk has no successor read and needs no cache snapshot.
        if last < end {
            i = lane;
            while i < capacity + span {
                let p = positions[i];
                if p >= 0.0f32 {
                    let mut rank = 0usize;
                    if i < capacity { rank = i; }
                    else {
                        let mut j = 0usize;
                        while j < capacity {
                            if positions[j] >= 0.0f32 && earlier(priorities[j], positions[j], priorities[i], p) {
                                rank += 1;
                            }
                            j += 1;
                        }
                    }
                    let mut j: usize = capacity.runtime();
                    while j < capacity + span {
                        if positions[j] >= 0.0f32 && earlier(priorities[j], positions[j], priorities[i], p) {
                            rank += 1;
                        }
                        j += 1;
                    }
                    if rank < capacity { next[rank] = p; }
                }
                i += V;
            }
        }
        sync_cube();
        if last < end && lane < capacity {
            let p = next[lane];
            cache[lane] = p;
            let snapshot = base + (first - start) / span;
            schedule[(snapshot * heads + h) * capacity + lane] = p;
            if p >= 0.0f32 {
                expiry[(b * time + p as usize) * heads + h] = usize::min(last + span, end) as f32;
            }
        }
        sync_cube();
        first += span;
    }
}

#[cube]
fn source(schedule: &View<f32>, map: &View<f32>, b: usize, t: usize, h: usize,
    heads: usize, slot: usize, #[comptime] capacity: usize) -> f32 {
    let first = metadata(map, b, t, 0) as usize;
    let end = metadata(map, b, t, 1) as usize;
    let snapshot = metadata(map, b, t, 2);
    let mut p: f32 = f32::new(-1.0f32);
    if slot < capacity {
        if snapshot >= 0.0f32 { p = schedule[(snapshot as usize * heads + h) * capacity + slot]; }
    } else {
        let s = first + slot - capacity;
        if s <= t && s < end { p = s as f32; }
    }
    p
}
#[cube]
fn logit(q: &View<f32>, k: &View<f32>, b: usize, t: usize, s: usize, h: usize) -> f32 {
    let mut result = 0.0f32;
    let mut i = 0usize;
    while i < K { result += q[ix(q, b, t, h, i)] * k[ix(k, b, s, h, i)]; i += 1; }
    result * SCALE
}

#[cube(launch)]
fn forward_kernel(q: &View<f32>, k: &View<f32>, v: &View<f32>, map: &View<f32>,
    sink: &View<f32>, schedule: &View<f32>, output: &mut View<f32>, stats: &mut View<f32>,
    #[comptime] capacity: usize, #[comptime] span: usize) {
    let lane = UNIT_POS as usize;
    let token = CUBE_POS as usize;
    let heads = q.shape(2);
    let time = q.shape(1);
    let h = token % heads;
    let t = token / heads % time;
    let b = token / (heads * time);
    if b >= q.shape(0) { terminate!(); }
    let valid = active(map, b, t);
    let mut probabilities = Shared::<[f32]>::new_slice(capacity + span);
    let mut positions = Shared::<[f32]>::new_slice(capacity + span);
    let mut reduction = Shared::<[f32]>::new_slice(V);
    let sink_logit = sink[h * sink.stride(0)];
    let mut maximum = sink_logit;
    let mut i = lane;
    while i < capacity + span {
        let p = source(schedule, map, b, t, h, heads, i, capacity);
        positions[i] = p;
        let mut score: f32 = f32::new(-3.402823466e38f32);
        if valid && p >= 0.0f32 { score = logit(q, k, b, t, p as usize, h); }
        probabilities[i] = score;
        maximum = f32::max(maximum, score);
        i += V;
    }
    reduction[lane] = maximum;
    sync_cube();
    let mut stride: usize = (V / 2).runtime();
    while stride > 0 {
        if lane < stride { reduction[lane] = f32::max(reduction[lane], reduction[lane + stride]); }
        sync_cube(); stride /= 2;
    }
    maximum = reduction[0];
    sync_cube();
    let mut total = 0.0f32;
    i = lane;
    while i < capacity + span {
        let mut weight = 0.0f32;
        if valid && positions[i] >= 0.0f32 { weight = f32::exp(probabilities[i] - maximum); }
        probabilities[i] = weight;
        total += weight;
        i += V;
    }
    if lane == 0 { total += f32::exp(sink_logit - maximum); }
    reduction[lane] = total;
    sync_cube();
    stride = V / 2;
    while stride > 0 {
        if lane < stride { reduction[lane] += reduction[lane + stride]; }
        sync_cube(); stride /= 2;
    }
    let inverse = 1.0f32 / reduction[0];
    i = lane;
    while i < capacity + span { probabilities[i] *= inverse; i += V; }
    sync_cube();
    if lane == 0 { stats[token * 2] = maximum; stats[token * 2 + 1] = inverse; }
    let mut result = 0.0f32;
    if valid {
        i = 0usize;
        while i < capacity + span {
            if positions[i] >= 0.0f32 { result += probabilities[i] * v[ix(v, b, positions[i] as usize, h, lane)]; }
            i += 1;
        }
    }
    // Normalize weights before multiplying original V, including very large V.
    output[token * V + lane] = result;
}

#[cube(launch)]
fn query_backward_kernel(q: &View<f32>, k: &View<f32>, v: &View<f32>, map: &View<f32>,
    sink: &View<f32>, schedule: &View<f32>, output: &View<f32>, stats: &View<f32>,
    upstream: &View<f32>, dq: &mut View<f32>, auxiliary: &mut View<f32>, pairs: &mut View<f32>,
    #[comptime] capacity: usize, #[comptime] span: usize) {
    let lane = UNIT_POS as usize;
    let token = CUBE_POS as usize;
    let heads = q.shape(2);
    let time = q.shape(1);
    let h = token % heads;
    let t = token / heads % time;
    let b = token / (heads * time);
    if b >= q.shape(0) { terminate!(); }
    let valid = active(map, b, t);
    let mut reduction = Shared::<[f32]>::new_slice(V);
    let mut derivatives = Shared::<[f32]>::new_slice(capacity + span);
    let mut positions = Shared::<[f32]>::new_slice(capacity + span);
    let mut delta = 0.0f32;
    if valid { delta = upstream[ix(upstream, b, t, h, lane)] * output[token * V + lane]; }
    reduction[lane] = delta;
    sync_cube();
    let mut stride: usize = (V / 2).runtime();
    while stride > 0 {
        if lane < stride { reduction[lane] += reduction[lane + stride]; }
        sync_cube(); stride /= 2;
    }
    delta = reduction[0];
    let maximum = stats[token * 2];
    let inverse = stats[token * 2 + 1];
    if lane == 0 {
        auxiliary[token * 2] = delta;
        let mut ds = 0.0f32;
        if valid { ds = -delta * f32::exp(sink[h * sink.stride(0)] - maximum) * inverse; }
        auxiliary[token * 2 + 1] = ds;
    }
    let mut i = lane;
    while i < capacity + span {
        let p = source(schedule, map, b, t, h, heads, i, capacity);
        positions[i] = p;
        let mut derivative = 0.0f32;
        let mut probability = 0.0f32;
        if valid && p >= 0.0f32 {
            let s = p as usize;
            probability = f32::exp(logit(q, k, b, t, s, h) - maximum) * inverse;
            let mut dot = 0.0f32;
            let mut j = 0usize;
            while j < V { dot += upstream[ix(upstream, b, t, h, j)] * v[ix(v, b, s, h, j)]; j += 1; }
            derivative = probability * (dot - delta) * SCALE;
        }
        derivatives[i] = derivative;
        let edge = (token * (capacity + span) + i) * 2;
        pairs[edge] = probability;
        pairs[edge + 1] = derivative;
        i += V;
    }
    sync_cube();
    if lane < K {
        let mut result = 0.0f32;
        if valid {
            i = 0usize;
            while i < capacity + span {
                if positions[i] >= 0.0f32 { result += derivatives[i] * k[ix(k, b, positions[i] as usize, h, lane)]; }
                i += 1;
            }
        }
        dq[token * K + lane] = result;
    }
}

// A selected source has one continuous cache lifetime: selection never
// reintroduces an evicted source. Reuse the query VJP's exact FP32 edge scalars,
// in increasing query order, with two barriers per logical chunk, not per query.
#[cube(launch)]
fn key_value_backward_kernel(q: &View<f32>, map: &View<f32>, schedule: &View<f32>,
    expiry: &View<f32>, pairs: &View<f32>, upstream: &View<f32>,
    dk: &mut View<f32>, dv: &mut View<f32>,
    #[comptime] capacity: usize, #[comptime] span: usize) {
    let lane = UNIT_POS as usize;
    let token = CUBE_POS as usize;
    let heads = q.shape(2);
    let time = q.shape(1);
    let h = token % heads;
    let s = token / heads % time;
    let b = token / (heads * time);
    if b >= q.shape(0) { terminate!(); }
    let mut key_gradient = 0.0f32;
    let mut value_gradient = 0.0f32;
    let mut slot_shared = Shared::<[usize]>::new_slice(1usize);
    if active(map, b, s) {
        // Expiry is capped at this document's end by selection. Reading map at
        // each successor boundary therefore never reaches the next document.
        let end = expiry[token] as usize;
        let mut first = metadata(map, b, s, 0) as usize;
        while first < end {
            if lane == 0 {
                let mut slot: usize = capacity.runtime();
                if first > s {
                    // Compact snapshots are document-relative, not physical
                    // row chunks; the first chunk's empty cache is implicit.
                    let snapshot = metadata(map, b, first, 2) as usize;
                    slot = 0usize;
                    while slot < capacity {
                        if schedule[(snapshot * heads + h) * capacity + slot] == s as f32 { break; }
                        slot += 1;
                    }
                } else {
                    slot = capacity + s - first;
                }
                slot_shared[0] = slot;
            }
            sync_cube();
            let slot = slot_shared[0];
            let last = usize::min(metadata(map, b, first, 1) as usize, end);
            let mut t = usize::max(first, s);
            while t < last {
                let query_token = (b * time + t) * heads + h;
                let edge = (query_token * (capacity + span) + slot) * 2;
                if lane < K { key_gradient += pairs[edge + 1] * q[ix(q, b, t, h, lane)]; }
                value_gradient += pairs[edge] * upstream[ix(upstream, b, t, h, lane)];
                t += 1;
            }
            sync_cube();
            first = last;
        }
    }
    if lane < K { dk[token * K + lane] = key_gradient; }
    dv[token * V + lane] = value_gradient;
}

#[cube(launch)]
fn sink_backward_kernel(auxiliary: &View<f32>, sink_gradient: &mut View<f32>) {
    let lane = UNIT_POS as usize;
    let h = CUBE_POS as usize;
    let heads = auxiliary.shape(2);
    if h >= heads { terminate!(); }
    let mut result = 0.0f32;
    let mut row = lane;
    let rows = auxiliary.shape(0) * auxiliary.shape(1);
    while row < rows { result += auxiliary[(row * heads + h) * 2 + 1]; row += V; }
    let mut reduction = Shared::<[f32]>::new_slice(V);
    reduction[lane] = result;
    sync_cube();
    let mut stride: usize = (V / 2).runtime();
    while stride > 0 {
        if lane < stride { reduction[lane] += reduction[lane + stride]; }
        sync_cube(); stride /= 2;
    }
    if lane == 0 { sink_gradient[h] = reduction[0]; }
}

fn checked_elements(dims: &[usize]) -> usize {
    let elements = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).expect("HOLA element count overflow");
    assert!(elements <= u32::MAX as usize, "HOLA tensor exceeds 32-bit addressing");
    elements
}
fn check_tensor(tensor: &CubeTensor, reference: &CubeTensor) {
    assert_eq!(tensor.dtype, DType::F32, "HOLA requires FP32 inputs");
    assert_eq!(tensor.device, reference.device, "HOLA inputs must share a device");
    checked_elements(tensor.meta.shape().as_slice());
    let mut span = 1usize;
    for (&d, &s) in tensor.meta.shape().as_slice().iter().zip(tensor.meta.strides().iter()) {
        assert!(s <= u32::MAX as usize, "HOLA stride exceeds 32-bit addressing");
        span = d.saturating_sub(1).checked_mul(s).and_then(|offset| span.checked_add(offset)).expect("HOLA address overflow");
    }
    assert!(span <= u32::MAX as usize && tensor.handle.size() / tensor.elem_size() as u64 <= u32::MAX as u64,
        "HOLA storage exceeds 32-bit addressing");
}
fn empty(reference: &CubeTensor, dims: impl Into<Shape>) -> CubeTensor {
    let shape = dims.into();
    checked_elements(shape.as_slice());
    CubeBackend::float_empty(shape, &reference.device, DType::F32.into())
}
fn count(reference: &CubeTensor, groups: usize) -> CubeCount {
    let (max_x, max_y, _) = reference.client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(65535) as usize).max(1);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize, "HOLA exceeds workgroup limits");
    CubeCount::Static(x as u32, y as u32, 1)
}

pub(crate) fn run_read(q: CubeTensor, k: CubeTensor, v: CubeTensor, scores: CubeTensor,
    map: CubeTensor, documents: CubeTensor, sink: CubeTensor, capacity: usize,
    span: usize, snapshots: usize) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
    let [batch, time, heads, keys] = q.shape().dims::<4>();
    assert!(batch > 0 && time > 0 && heads > 0 && time <= 1 << 24);
    assert_eq!(keys, K);
    assert_eq!(k.shape().dims::<4>(), [batch, time, heads, K]);
    assert_eq!(v.shape().dims::<4>(), [batch, time, heads, V]);
    assert_eq!(scores.shape().dims::<4>(), [batch, time, heads, 1]);
    assert_eq!(map.shape().dims::<3>(), [batch, time, 3]);
    assert_eq!(documents.shape()[1], 4);
    assert_eq!(sink.shape().dims::<1>(), [heads]);
    assert!((1..=64).contains(&capacity) && (1..=256).contains(&span));
    for x in [&q, &k, &v, &scores, &map, &documents, &sink] { check_tensor(x, &q); }
    let schedule_elements = snapshots.checked_mul(heads).and_then(|n| n.checked_mul(capacity)).expect("HOLA schedule overflow");
    // When all documents fit one chunk, a single unused scalar replaces the
    // otherwise empty GPU binding; no capacity-sized empty snapshot is stored.
    let schedule = empty(&q, [schedule_elements.max(1)]);
    let expiry = empty(&q, [batch, time, heads]);
    let output = empty(&q, [batch, time, heads, V]);
    let stats = empty(&q, [batch, time, heads, 2]);
    selection_kernel::launch(&q.client, count(&q, documents.shape()[0] * heads), CubeDim::new_1d(V as u32),
        scores.into_tensor_arg(), documents.into_tensor_arg(), schedule.clone().into_tensor_arg(),
        expiry.clone().into_tensor_arg(), capacity, span);
    forward_kernel::launch(&q.client, count(&q, batch * time * heads), CubeDim::new_1d(V as u32),
        q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), map.into_tensor_arg(),
        sink.into_tensor_arg(), schedule.clone().into_tensor_arg(), output.clone().into_tensor_arg(),
        stats.clone().into_tensor_arg(), capacity, span);
    (output, schedule, expiry, stats)
}

pub(crate) fn run_backward(q: CubeTensor, k: CubeTensor, v: CubeTensor, map: CubeTensor,
    sink: CubeTensor, schedule: CubeTensor, expiry: CubeTensor, output: CubeTensor,
    stats: CubeTensor, upstream: CubeTensor, capacity: usize, span: usize)
    -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
    let [batch, time, heads, _] = q.shape().dims::<4>();
    for x in [&q, &k, &v, &map, &sink, &schedule, &expiry, &output, &stats, &upstream] { check_tensor(x, &q); }
    let dq = empty(&q, q.shape());
    let dk = empty(&q, k.shape());
    let dv = empty(&q, v.shape());
    let ds = empty(&q, [heads]);
    let auxiliary = empty(&q, [batch, time, heads, 2]);
    // Sparse candidate slots (cache + logical prefix), never a dense T-by-T
    // matrix. Both scalars are produced by the unchanged query-VJP arithmetic.
    let pairs = empty(&q, [batch, time, heads, (capacity + span) * 2]);
    query_backward_kernel::launch(&q.client, count(&q, batch * time * heads), CubeDim::new_1d(V as u32),
        q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(), map.clone().into_tensor_arg(),
        sink.into_tensor_arg(), schedule.clone().into_tensor_arg(), output.into_tensor_arg(), stats.into_tensor_arg(),
        upstream.clone().into_tensor_arg(), dq.clone().into_tensor_arg(), auxiliary.clone().into_tensor_arg(),
        pairs.clone().into_tensor_arg(), capacity, span);
    key_value_backward_kernel::launch(&q.client, count(&q, batch * time * heads), CubeDim::new_1d(V as u32),
        q.clone().into_tensor_arg(), map.into_tensor_arg(), schedule.into_tensor_arg(), expiry.into_tensor_arg(),
        pairs.into_tensor_arg(), upstream.into_tensor_arg(), dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), capacity, span);
    sink_backward_kernel::launch(&q.client, count(&q, heads), CubeDim::new_1d(V as u32),
        auxiliary.into_tensor_arg(), ds.clone().into_tensor_arg());
    (dq, dk, dv, ds)
}
