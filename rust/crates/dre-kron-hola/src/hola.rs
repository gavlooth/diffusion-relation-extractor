//! Document-relative exact HOLA memory (HOLA, arXiv:2607.02303).
//!
//! Selection and attention identities follow delta-block-lm 6231ba0a's
//! kernels/hola.rs. Unlike its physical execution chunks, these logical chunks
//! start at each document boundary. Source features are immutable; only original
//! positions are cached. The recurrence's numerical tile is not a HOLA span.
//! Mutable state initialized from folded literals or compile-time dimensions is
//! explicitly promoted to runtime scalars for CubeCL's dynamic branches.
//! Every buffer, including the ones the kernels allocate, is indexed through its
//! strides: CUDA pads a fresh row whose width is not a power of two (`stats` and
//! `auxiliary` always, `expiry` for an odd head count), and a consumer reads them
//! through their tensor metadata.
use std::{cell::RefCell, ops::Range, rc::Rc};
use burn::prelude::{Device, Shape};
use burn::tensor::{DType, Tensor, TensorData};
use burn::backend::{TensorMetadata, ops::FloatTensorOps, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use cubecl::frontend::Tensor as View;
use crate::kron::{count, workgroup_lanes};

pub const DEFAULT_CAPACITY: usize = 64;
pub const DEFAULT_LOGICAL_SPAN: usize = 256;
const K: usize = 32;
const V: usize = 64;
const KEY_QUERY_GROUPS: usize = 4;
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

struct CachedHolaPlan {
    ranges: Vec<Vec<Range<usize>>>,
    plan: Rc<HolaPlan>,
}

thread_local! {
    // Consecutive encoder layers ask for the same topology. Keep only the most
    // recent plan for this thread, with device tensors detached from autodiff.
    static LAST_HOLA_PLAN: RefCell<Option<CachedHolaPlan>> = const { RefCell::new(None) };
}

impl HolaPlan {
    pub fn new(ranges: &[Vec<Range<usize>>], sequence_len: usize, logical_span: usize,
        capacity: usize, device: &Device) -> Self {
        let topology = Self::shared_topology(
            ranges, sequence_len, logical_span, capacity, &device.clone().without_autodiff(),
        );
        let mut plan = (*topology).clone();
        if let Some(strategy) = device.gradient_checkpointing_strategy() {
            plan.map = plan.map.autodiff().with_gradient_checkpointing_strategy(strategy);
            plan.documents = plan.documents.autodiff().with_gradient_checkpointing_strategy(strategy);
        }
        plan
    }

    fn shared_topology(ranges: &[Vec<Range<usize>>], sequence_len: usize, logical_span: usize,
        capacity: usize, device: &Device) -> Rc<Self> {
        LAST_HOLA_PLAN.with_borrow_mut(|last| {
            if let Some(cached) = last.as_ref() {
                if cached.plan.time == sequence_len && cached.plan.logical_span == logical_span
                    && cached.plan.capacity == capacity && cached.plan.map.device() == *device
                    && cached.ranges.as_slice() == ranges
                {
                    return Rc::clone(&cached.plan);
                }
            }
            let plan = Rc::new(Self::build(ranges, sequence_len, logical_span, capacity, device));
            *last = Some(CachedHolaPlan { ranges: ranges.to_vec(), plan: Rc::clone(&plan) });
            plan
        })
    }

    fn build(ranges: &[Vec<Range<usize>>], sequence_len: usize, logical_span: usize,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hola_plan_reuses_only_matching_topology_cpu() {
        let device = Device::ndarray();
        let ranges = [vec![0..7, 7..9], vec![1..6]];
        let first = HolaPlan::shared_topology(&ranges, 12, 3, 2, &device);
        let next = HolaPlan::shared_topology(&ranges, 12, 3, 2, &device);
        assert!(Rc::ptr_eq(&first, &next));
        assert_eq!(next.snapshot_count(), 3);
        let training_device = device.clone().autodiff().gradient_checkpointing();
        let training = HolaPlan::new(&ranges, 12, 3, 2, &training_device);
        assert!(!training.map.is_tracked());
        assert_eq!(training.map.gradient_checkpointing_strategy(), training_device.gradient_checkpointing_strategy());
        assert_eq!(training.map.into_data(), first.map.clone().into_data());
        assert!(!first.map.device().is_autodiff());

        let changed_ranges = [vec![0..6, 6..9], vec![1..6]];
        let changed = HolaPlan::shared_topology(&changed_ranges, 12, 3, 2, &device);
        assert!(!Rc::ptr_eq(&next, &changed));
        assert_ne!(changed.map.clone().into_data(), first.map.clone().into_data());
        let wider = HolaPlan::shared_topology(&changed_ranges, 13, 3, 2, &device);
        assert!(!Rc::ptr_eq(&changed, &wider));
        let other_span = HolaPlan::shared_topology(&changed_ranges, 13, 4, 2, &device);
        assert!(!Rc::ptr_eq(&wider, &other_span));
        let other_capacity = HolaPlan::shared_topology(&changed_ranges, 13, 4, 3, &device);
        assert!(!Rc::ptr_eq(&other_span, &other_capacity));
    }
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
    schedule: &mut View<f32>, mut expiry: ComptimeOption<&mut View<f32>>,
    #[comptime] capacity: usize, #[comptime] span: usize, #[comptime] lanes: usize) {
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
    let mut cache = Shared::<[f32]>::new_slice(capacity);
    let mut next = Shared::<[f32]>::new_slice(capacity);
    let mut positions = Shared::<[f32]>::new_slice(capacity + span);
    let mut priorities = Shared::<[f32]>::new_slice(capacity + span);
    let mut slot = lane;
    while slot < capacity { cache[slot] = -1.0f32; slot += lanes; }
    if comptime!(lanes > 1) { sync_cube(); }
    let mut first = start;
    while first < end {
        let last = usize::min(first + span, end);
        slot = lane;
        while slot < capacity { next[slot] = -1.0f32; slot += lanes; }
        let mut i = lane;
        while i < capacity + span {
            let mut p: f32 = f32::new(-1.0f32);
            if i < capacity { p = cache[i]; }
            else {
                let t = first + i - capacity;
                if t < last {
                    p = t as f32;
                    #[comptime]
                    if let ComptimeOption::Some(expiry) = expiry.as_mut() {
                        let at = b * expiry.stride(0) + t * expiry.stride(1) + h * expiry.stride(2);
                        expiry[at] = last as f32;
                    }
                }
            }
            positions[i] = p;
            let mut score = 0.0f32;
            if p >= 0.0f32 { score = scores[ix(scores, b, p as usize, h, 0)]; }
            priorities[i] = score;
            i += lanes;
        }
        if comptime!(lanes > 1) { sync_cube(); }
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
                i += lanes;
            }
        }
        if comptime!(lanes > 1) { sync_cube(); }
        if last < end {
            slot = lane;
            while slot < capacity {
                let p = next[slot];
                cache[slot] = p;
                let snapshot = base + (first - start) / span;
                let dst = ((snapshot * heads + h) * capacity + slot) * schedule.stride(0);
                schedule[dst] = p;
                #[comptime]
                if let ComptimeOption::Some(expiry) = expiry.as_mut() {
                    if p >= 0.0f32 {
                        let dst = b * expiry.stride(0) + p as usize * expiry.stride(1) + h * expiry.stride(2);
                        expiry[dst] = usize::min(last + span, end) as f32;
                    }
                }
                slot += lanes;
            }
        }
        if comptime!(lanes > 1) { sync_cube(); }
        first += span;
    }
}

#[cube]
fn source(schedule: &View<f32>, first: usize, snapshot: f32, h: usize, heads: usize, slot: usize,
    #[comptime] capacity: usize) -> f32 {
    if slot < capacity {
        schedule[((snapshot as usize * heads + h) * capacity + slot) * schedule.stride(0)]
    } else {
        (first + slot - capacity) as f32
    }
}

#[cube(launch)]
fn forward_kernel(q: &View<f32>, k: &View<f32>, v: &View<f32>, map: &View<f32>,
    sink: &View<f32>, schedule: &View<f32>, output: &mut View<f32>, mut stats: ComptimeOption<&mut View<f32>>,
    #[comptime] capacity: usize, #[comptime] span: usize, #[comptime] lanes: usize) {
    let lane = UNIT_POS as usize;
    let token = CUBE_POS as usize;
    let heads = q.shape(2);
    let time = q.shape(1);
    let h = token % heads;
    let t = token / heads % time;
    let b = token / (heads * time);
    if b >= q.shape(0) { terminate!(); }
    let first = metadata(map, b, t, 0usize) as usize;
    let snapshot = metadata(map, b, t, 2usize);
    let valid = metadata(map, b, t, 1usize) as usize > first;
    let first_slot = if snapshot < 0.0f32 { capacity.runtime() } else { 0usize };
    let last_slot = if valid { capacity + (t - first) + 1usize } else { first_slot };
    let mut probabilities = Shared::<[f32]>::new_slice(capacity + span);
    let mut positions = Shared::<[f32]>::new_slice(capacity + span);
    let mut reduction = Shared::<[f32]>::new_slice(lanes);
    let mut query = Shared::<[f32]>::new_slice(K);
    if valid {
        let mut channel = lane;
        while channel < K {
            query[channel] = q[ix(q, b, t, h, channel)];
            channel += lanes;
        }
    }
    if comptime!(lanes > 1) { sync_cube(); }
    let sink_logit = sink[h * sink.stride(0)];
    let mut maximum = sink_logit;
    let mut i = first_slot + lane;
    while i < last_slot {
        let p = source(schedule, first, snapshot, h, heads, i, capacity);
        positions[i] = p;
        let mut score: f32 = f32::new(-3.402823466e38f32);
        if valid && p >= 0.0f32 {
            let s = p as usize;
            score = 0.0f32;
            let mut j = 0usize;
            while j < K {
                score += query[j] * k[ix(k, b, s, h, j)];
                j += 1usize;
            }
            score *= SCALE;
        }
        probabilities[i] = score;
        maximum = f32::max(maximum, score);
        i += lanes;
    }
    reduction[lane] = maximum;
    if comptime!(lanes > 1) { sync_cube(); }
    let mut live = lanes.runtime();
    while live > 1usize {
        let pairs = live / 2usize;
        let next = live - pairs;
        if lane < pairs { reduction[lane] = f32::max(reduction[lane], reduction[lane + next]); }
        if comptime!(lanes > 1) { sync_cube(); }
        live = next;
    }
    maximum = reduction[0];
    if comptime!(lanes > 1) { sync_cube(); }
    let mut total = 0.0f32;
    i = first_slot + lane;
    while i < last_slot {
        let mut weight = 0.0f32;
        if valid && positions[i] >= 0.0f32 { weight = f32::exp(probabilities[i] - maximum); }
        probabilities[i] = weight;
        total += weight;
        i += lanes;
    }
    if lane == 0 { total += f32::exp(sink_logit - maximum); }
    reduction[lane] = total;
    if comptime!(lanes > 1) { sync_cube(); }
    live = lanes.runtime();
    while live > 1usize {
        let pairs = live / 2usize;
        let next = live - pairs;
        if lane < pairs { reduction[lane] += reduction[lane + next]; }
        if comptime!(lanes > 1) { sync_cube(); }
        live = next;
    }
    let inverse = 1.0f32 / reduction[0];
    i = first_slot + lane;
    while i < last_slot { probabilities[i] *= inverse; i += lanes; }
    if comptime!(lanes > 1) { sync_cube(); }
    #[comptime]
    if let ComptimeOption::Some(stats) = stats.as_mut() {
        if lane == 0 {
            let row = b * stats.stride(0) + t * stats.stride(1) + h * stats.stride(2);
            stats[row] = maximum;
            let next = row + stats.stride(3);
            stats[next] = inverse;
        }
    }
    let mut channel = lane;
    while channel < V {
        let mut result = 0.0f32;
        if valid {
            i = first_slot;
            while i < last_slot {
                if positions[i] >= 0.0f32 {
                    result += probabilities[i] * v[ix(v, b, positions[i] as usize, h, channel)];
                }
                i += 1usize;
            }
        }
        // Normalize before multiplying the original source values.
        let dst = b * output.stride(0) + t * output.stride(1) + h * output.stride(2) + channel * output.stride(3);
        output[dst] = result;
        channel += lanes;
    }
}

#[cube(launch)]
fn query_backward_kernel(q: &View<f32>, k: &View<f32>, v: &View<f32>, map: &View<f32>,
    sink: &View<f32>, schedule: &View<f32>, output: &View<f32>, stats: &View<f32>,
    upstream: &View<f32>, dq: &mut View<f32>, auxiliary: &mut View<f32>,
    #[comptime] capacity: usize, #[comptime] span: usize, #[comptime] lanes: usize) {
    let lane = UNIT_POS as usize;
    let token = CUBE_POS as usize;
    let heads = q.shape(2);
    let time = q.shape(1);
    let h = token % heads;
    let t = token / heads % time;
    let b = token / (heads * time);
    if b >= q.shape(0) { terminate!(); }
    let first = metadata(map, b, t, 0usize) as usize;
    let snapshot = metadata(map, b, t, 2usize);
    let valid = metadata(map, b, t, 1usize) as usize > first;
    let first_slot = if snapshot < 0.0f32 { capacity.runtime() } else { 0usize };
    let last_slot = if valid { capacity + (t - first) + 1usize } else { first_slot };
    let mut reduction = Shared::<[f32]>::new_slice(lanes);
    let mut derivatives = Shared::<[f32]>::new_slice(capacity + span);
    let mut positions = Shared::<[f32]>::new_slice(capacity + span);
    let mut query = Shared::<[f32]>::new_slice(K);
    let mut gradient = Shared::<[f32]>::new_slice(V);
    let mut delta = 0.0f32;
    if valid {
        let mut channel = lane;
        while channel < V {
            let u = upstream[ix(upstream, b, t, h, channel)];
            gradient[channel] = u;
            delta += u * output[ix(output, b, t, h, channel)];
            if channel < K { query[channel] = q[ix(q, b, t, h, channel)]; }
            channel += lanes;
        }
    }
    reduction[lane] = delta;
    if comptime!(lanes > 1) { sync_cube(); }
    let mut live = lanes.runtime();
    while live > 1usize {
        let pairs = live / 2usize;
        let next = live - pairs;
        if lane < pairs { reduction[lane] += reduction[lane + next]; }
        if comptime!(lanes > 1) { sync_cube(); }
        live = next;
    }
    delta = reduction[0];
    let maximum = stats[ix(stats, b, t, h, 0)];
    let inverse = stats[ix(stats, b, t, h, 1)];
    if lane == 0 {
        let row = b * auxiliary.stride(0) + t * auxiliary.stride(1) + h * auxiliary.stride(2);
        auxiliary[row] = delta;
        let mut ds = 0.0f32;
        if valid { ds = -delta * f32::exp(sink[h * sink.stride(0)] - maximum) * inverse; }
        let next = row + auxiliary.stride(3);
        auxiliary[next] = ds;
    }
    let mut i = first_slot + lane;
    while i < last_slot {
        let p = source(schedule, first, snapshot, h, heads, i, capacity);
        positions[i] = p;
        let mut derivative = 0.0f32;
        if valid && p >= 0.0f32 {
            let s = p as usize;
            let mut score = 0.0f32;
            let mut j = 0usize;
            while j < K {
                score += query[j] * k[ix(k, b, s, h, j)];
                j += 1usize;
            }
            let probability = f32::exp(score * SCALE - maximum) * inverse;
            let mut dot = 0.0f32;
            let mut j = 0usize;
            while j < V { dot += gradient[j] * v[ix(v, b, s, h, j)]; j += 1; }
            derivative = probability * (dot - delta) * SCALE;
        }
        derivatives[i] = derivative;
        i += lanes;
    }
    if comptime!(lanes > 1) { sync_cube(); }
    let mut channel = lane;
    while channel < K {
        let mut result = 0.0f32;
        if valid {
            i = first_slot;
            while i < last_slot {
                if positions[i] >= 0.0f32 {
                    result += derivatives[i] * k[ix(k, b, positions[i] as usize, h, channel)];
                }
                i += 1usize;
            }
        }
        let dst = b * dq.stride(0) + t * dq.stride(1) + h * dq.stride(2) + channel * dq.stride(3);
        dq[dst] = result;
        channel += lanes;
    }
}

// A selected source has one continuous cache lifetime. On GPU, split the
// interval across planes. On CPU, one unit evaluates the whole source so its
// gradients and query reductions never rendezvous with other workers.
#[cube(launch)]
fn key_value_backward_kernel(q: &View<f32>, k: &View<f32>, v: &View<f32>, map: &View<f32>,
    expiry: &View<f32>, stats: &View<f32>, auxiliary: &View<f32>, upstream: &View<f32>,
    dk: &mut View<f32>, dv: &mut View<f32>, #[comptime] shuffle: bool, #[comptime] group_lanes: usize,
    #[comptime] query_groups: usize) {
    let thread = UNIT_POS as usize;
    let lane = thread % group_lanes;
    let group = thread / group_lanes;
    let token = CUBE_POS as usize;
    let heads = q.shape(2);
    let time = q.shape(1);
    let h = token % heads;
    let source = token / heads % time;
    let batch = token / (heads * time);
    if batch >= q.shape(0) { terminate!(); }

    let columns = comptime!(K / group_lanes);
    let mut key_grads = Array::<f32>::new(columns);
    let mut first_grads = Array::<f32>::new(columns);
    let mut second_grads = Array::<f32>::new(columns);
    let mut keys = Array::<f32>::new(columns);
    let mut first_values = Array::<f32>::new(columns);
    let mut second_values = Array::<f32>::new(columns);
    let mut queries = Array::<f32>::new(columns);
    let mut first_upstream = Array::<f32>::new(columns);
    let mut second_upstream = Array::<f32>::new(columns);

    let active = active(map, batch, source);
    let mut col = 0usize;
    while col < columns {
        key_grads[col] = 0.0f32;
        first_grads[col] = 0.0f32;
        second_grads[col] = 0.0f32;
        if active {
            let channel = lane + col * group_lanes;
            keys[col] = k[ix(k, batch, source, h, channel)];
            first_values[col] = v[ix(v, batch, source, h, channel)];
            second_values[col] = v[ix(v, batch, source, h, channel + K)];
        }
        col += 1usize;
    }

    let scratch_len = comptime!(if !shuffle && group_lanes > 1 { query_groups * group_lanes } else { 1usize });
    let mut scores = Shared::<[f32]>::new_slice(scratch_len);
    let mut products = Shared::<[f32]>::new_slice(scratch_len);
    if active {
        let expiry_offset = batch * expiry.stride(0) + source * expiry.stride(1) + h * expiry.stride(2);
        let end = usize::min(expiry[expiry_offset] as usize, time);
        let length = if end > source { end - source } else { 0usize };
        let size = (length + query_groups - 1usize) / query_groups;
        let first = source + size * group;
        let mut offset = 0usize;
        while offset < size {
            let t = first + offset;
            let present = t < end;
            let mut dot = 0.0f32;
            let mut product = 0.0f32;
            if present {
                col = 0usize;
                while col < columns {
                    let channel = lane + col * group_lanes;
                    let q_value = q[ix(q, batch, t, h, channel)];
                    let first_up = upstream[ix(upstream, batch, t, h, channel)];
                    let second_up = upstream[ix(upstream, batch, t, h, channel + K)];
                    queries[col] = q_value;
                    first_upstream[col] = first_up;
                    second_upstream[col] = second_up;
                    dot += q_value * keys[col];
                    product += first_up * first_values[col] + second_up * second_values[col];
                    col += 1usize;
                }
            }
            if comptime!(shuffle) {
                dot = plane_sum(dot);
                product = plane_sum(product);
            } else if comptime!(group_lanes > 1) {
                scores[thread] = dot;
                products[thread] = product;
                sync_cube();
                let mut live = group_lanes.runtime();
                while live > 2usize {
                    let pairs = live / 2usize;
                    let next = live - pairs;
                    if lane < pairs {
                        scores[thread] += scores[thread + next];
                        products[thread] += products[thread + next];
                    }
                    sync_cube();
                    live = next;
                }
                let base = group * group_lanes;
                dot = scores[base] + scores[base + 1usize];
                product = products[base] + products[base + 1usize];
                sync_cube();
            }
            if present {
                let maximum = stats[ix(stats, batch, t, h, 0usize)];
                let inverse = stats[ix(stats, batch, t, h, 1usize)];
                let correction = auxiliary[ix(auxiliary, batch, t, h, 0usize)];
                let probability = f32::exp(dot * SCALE - maximum) * inverse;
                let ds = probability * (product - correction) * SCALE;
                col = 0usize;
                while col < columns {
                    key_grads[col] += ds * queries[col];
                    first_grads[col] += probability * first_upstream[col];
                    second_grads[col] += probability * second_upstream[col];
                    col += 1usize;
                }
            }
            offset += 1usize;
        }
    }

    let group_width = comptime!(query_groups * group_lanes);
    let mut partials = Shared::<[f32]>::new_slice(3usize * group_width);
    if comptime!(query_groups > 1) {
        partials[thread] = key_grads[0usize];
        partials[group_width + thread] = first_grads[0usize];
        partials[2usize * group_width + thread] = second_grads[0usize];
        sync_cube();
    }
    if group == 0usize {
        col = 0usize;
        while col < columns {
            let channel = lane + col * group_lanes;
            let mut key_total = key_grads[col];
            let mut first_total = first_grads[col];
            let mut second_total = second_grads[col];
            if comptime!(query_groups > 1) {
                let mut part = 1usize;
                while part < query_groups {
                    let index = part * group_lanes + lane;
                    key_total += partials[index];
                    first_total += partials[group_width + index];
                    second_total += partials[2usize * group_width + index];
                    part += 1usize;
                }
            }
            let dst = batch * dk.stride(0) + source * dk.stride(1) + h * dk.stride(2) + channel * dk.stride(3);
            dk[dst] = key_total;
            let dst = batch * dv.stride(0) + source * dv.stride(1) + h * dv.stride(2) + channel * dv.stride(3);
            dv[dst] = first_total;
            let dst = dst + K * dv.stride(3);
            dv[dst] = second_total;
            col += 1usize;
        }
    }
}

#[cube(launch)]
fn sink_backward_kernel(auxiliary: &View<f32>, sink_gradient: &mut View<f32>, #[comptime] lanes: usize) {
    let lane = UNIT_POS as usize;
    let h = CUBE_POS as usize;
    let heads = auxiliary.shape(2);
    if h >= heads { terminate!(); }
    let mut result = 0.0f32;
    let mut row = lane;
    let time = auxiliary.shape(1);
    let rows = auxiliary.shape(0) * time;
    while row < rows { result += auxiliary[ix(auxiliary, row / time, row % time, h, 1)]; row += lanes; }
    let mut reduction = Shared::<[f32]>::new_slice(lanes);
    reduction[lane] = result;
    if comptime!(lanes > 1) { sync_cube(); }
    let mut live = lanes.runtime();
    while live > 1usize {
        let pairs = live / 2usize;
        let next = live - pairs;
        if lane < pairs { reduction[lane] += reduction[lane + next]; }
        if comptime!(lanes > 1) { sync_cube(); }
        live = next;
    }
    if lane == 0 {
        let dst = h * sink_gradient.stride(0);
        sink_gradient[dst] = reduction[0usize];
    }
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
pub(crate) fn run_read(q: CubeTensor, k: CubeTensor, v: CubeTensor, scores: CubeTensor,
    map: CubeTensor, documents: CubeTensor, sink: CubeTensor, capacity: usize,
    span: usize, snapshots: usize, save_for_backward: bool) -> (CubeTensor, CubeTensor, Option<(CubeTensor, CubeTensor)>) {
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
    let output = empty(&q, [batch, time, heads, V]);
    let saved = save_for_backward.then(|| (empty(&q, [batch, time, heads]), empty(&q, [batch, time, heads, 2])));
    let lanes = workgroup_lanes(&q, V);
    selection_kernel::launch(&q.client, count(&q, documents.shape()[0] * heads), CubeDim::new_1d(lanes as u32),
        scores.into_tensor_arg(), documents.into_tensor_arg(), schedule.clone().into_tensor_arg(),
        saved.as_ref().map(|(expiry, _)| expiry.clone().into_tensor_arg()).into(), capacity, span, lanes);
    forward_kernel::launch(&q.client, count(&q, batch * time * heads), CubeDim::new_1d(lanes as u32),
        q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), map.into_tensor_arg(),
        sink.into_tensor_arg(), schedule.clone().into_tensor_arg(), output.clone().into_tensor_arg(),
        saved.as_ref().map(|(_, stats)| stats.clone().into_tensor_arg()).into(), capacity, span, lanes);
    (output, schedule, saved)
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
    let lanes = workgroup_lanes(&q, V);
    query_backward_kernel::launch(&q.client, count(&q, batch * time * heads), CubeDim::new_1d(lanes as u32),
        q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(), map.clone().into_tensor_arg(),
        sink.into_tensor_arg(), schedule.into_tensor_arg(), output.into_tensor_arg(), stats.clone().into_tensor_arg(),
        upstream.clone().into_tensor_arg(), dq.clone().into_tensor_arg(), auxiliary.clone().into_tensor_arg(), capacity, span, lanes);
    let group_lanes = workgroup_lanes(&q, K);
    let query_groups = workgroup_lanes(&q, KEY_QUERY_GROUPS);
    key_value_backward_kernel::launch(&q.client, count(&q, batch * time * heads), CubeDim::new_1d((group_lanes * query_groups) as u32),
        q.clone().into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), map.into_tensor_arg(), expiry.into_tensor_arg(),
        stats.into_tensor_arg(), auxiliary.clone().into_tensor_arg(), upstream.into_tensor_arg(), dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(),
        crate::kron::reduction_plane_width(&q) == K, group_lanes, query_groups);
    sink_backward_kernel::launch(&q.client, count(&q, heads), CubeDim::new_1d(lanes as u32),
        auxiliary.into_tensor_arg(), ds.clone().into_tensor_arg(), lanes);
    (dq, dk, dv, ds)
}
