//! Native NdArray implementation of the HOLA extension, including its exact VJP.
//! This is not a Dispatch fallback and does not call the independent f64 oracle.
use burn::backend::{NdArray, TensorMetadata, ndarray::NdArrayTensor, ops::FloatTensorOps};
use burn::tensor::TensorData;
use crate::hola_ops::HolaOps;

const SCALE: f32 = 0.1767766952966369;
macro_rules! view {
    ($tensor:expr) => {{
        let NdArrayTensor::F32(storage) = $tensor else { panic!("HOLA requires FP32 inputs"); };
        storage.view()
    }};
}
fn tensor(values: Vec<f32>, shape: impl Into<burn::prelude::Shape>) -> NdArrayTensor {
    let shape: burn::prelude::Shape = shape.into();
    NdArray::float_from_data(TensorData::new(values, shape), &Default::default())
}

impl HolaOps for NdArray {
    fn hola_read(q: NdArrayTensor, k: NdArrayTensor, v: NdArrayTensor, scores: NdArrayTensor,
        map: NdArrayTensor, documents: NdArrayTensor, sink: NdArrayTensor, capacity: usize,
        span: usize, snapshots: usize) -> (NdArrayTensor, NdArrayTensor, NdArrayTensor, NdArrayTensor) {
        let [batch, time, heads, keys] = q.shape().dims::<4>();
        assert_eq!(keys, 32);
        assert_eq!(k.shape().dims::<4>(), [batch, time, heads, 32]);
        assert_eq!(v.shape().dims::<4>(), [batch, time, heads, 64]);
        assert_eq!(scores.shape().dims::<4>(), [batch, time, heads, 1]);
        assert_eq!(map.shape().dims::<3>(), [batch, time, 3]);
        assert_eq!(sink.shape().dims::<1>(), [heads]);
        let q = view!(&q); let k = view!(&k); let v = view!(&v);
        let scores = view!(&scores); let map = view!(&map);
        let documents = view!(&documents); let sink = view!(&sink);
        let mut schedule = vec![-1.0f32; (snapshots * heads * capacity).max(1)];
        let mut expiry = vec![0.0f32; batch * time * heads];
        let mut candidates = Vec::<usize>::with_capacity(capacity + span);
        for d in 0..documents.shape()[0] {
            let b = documents[[d, 0]] as usize;
            let start = documents[[d, 1]] as usize;
            let end = documents[[d, 2]] as usize;
            let base = documents[[d, 3]] as usize;
            for h in 0..heads {
                candidates.clear();
                for first in (start..end).step_by(span) {
                    let last = (first + span).min(end);
                    for s in first..last { expiry[(b * time + s) * heads + h] = last as f32; }
                    if last == end { continue; }
                    candidates.extend(first..last);
                    candidates.sort_unstable_by(|&left, &right| {
                        let l = scores[[b, left, h, 0]];
                        let r = scores[[b, right, h, 0]];
                        r.partial_cmp(&l).expect("HOLA surprise must be finite").then_with(|| left.cmp(&right))
                    });
                    candidates.truncate(capacity);
                    let snapshot = base + (first - start) / span;
                    for (slot, &s) in candidates.iter().enumerate() {
                        schedule[(snapshot * heads + h) * capacity + slot] = s as f32;
                        expiry[(b * time + s) * heads + h] = (last + span).min(end) as f32;
                    }
                }
            }
        }
        let mut output = vec![0.0f32; batch * time * heads * 64];
        let mut stats = vec![0.0f32; batch * time * heads * 2];
        let mut positions = vec![-1.0f32; capacity + span];
        let mut probabilities = vec![0.0f32; capacity + span];
        for b in 0..batch { for t in 0..time { for h in 0..heads {
            let token = (b * time + t) * heads + h;
            let first = map[[b, t, 0]] as usize;
            let end = map[[b, t, 1]] as usize;
            if first >= end {
                stats[token * 2] = sink[[h]];
                stats[token * 2 + 1] = 1.0;
                continue;
            }
            let snapshot = map[[b, t, 2]];
            let mut maximum = sink[[h]];
            for slot in 0..capacity + span {
                let p = if slot < capacity {
                    if snapshot < 0.0 { -1.0 } else { schedule[(snapshot as usize * heads + h) * capacity + slot] }
                } else {
                    let s = first + slot - capacity;
                    if s <= t && s < end { s as f32 } else { -1.0 }
                };
                positions[slot] = p;
                if p >= 0.0 {
                    let mut dot = 0.0f32;
                    for c in 0..32 { dot += q[[b, t, h, c]] * k[[b, p as usize, h, c]]; }
                    probabilities[slot] = dot * SCALE;
                    maximum = maximum.max(probabilities[slot]);
                }
            }
            let mut total = (sink[[h]] - maximum).exp();
            for slot in 0..capacity + span {
                probabilities[slot] = if positions[slot] < 0.0 { 0.0 } else { (probabilities[slot] - maximum).exp() };
                total += probabilities[slot];
            }
            let inverse = 1.0 / total;
            for slot in 0..capacity + span {
                if positions[slot] < 0.0 { continue; }
                let probability = probabilities[slot] * inverse;
                for c in 0..64 { output[token * 64 + c] += probability * v[[b, positions[slot] as usize, h, c]]; }
            }
            stats[token * 2] = maximum;
            stats[token * 2 + 1] = inverse;
        }}}
        (tensor(output, [batch, time, heads, 64]), tensor(schedule, [(snapshots * heads * capacity).max(1)]),
            tensor(expiry, [batch, time, heads]), tensor(stats, [batch, time, heads, 2]))
    }

    fn hola_backward(q: NdArrayTensor, k: NdArrayTensor, v: NdArrayTensor, map: NdArrayTensor,
        sink: NdArrayTensor, schedule: NdArrayTensor, _expiry: NdArrayTensor, output: NdArrayTensor,
        stats: NdArrayTensor, upstream: NdArrayTensor, capacity: usize, span: usize)
        -> (NdArrayTensor, NdArrayTensor, NdArrayTensor, NdArrayTensor) {
        let [batch, time, heads, _] = q.shape().dims::<4>();
        let q = view!(&q); let k = view!(&k); let v = view!(&v); let map = view!(&map);
        let sink = view!(&sink); let schedule = view!(&schedule); let output = view!(&output);
        let stats = view!(&stats); let upstream = view!(&upstream);
        let mut dq = vec![0.0f32; batch * time * heads * 32];
        let mut dk = vec![0.0f32; dq.len()];
        let mut dv = vec![0.0f32; batch * time * heads * 64];
        let mut ds = vec![0.0f32; heads];
        for b in 0..batch { for t in 0..time { for h in 0..heads {
            let first = map[[b, t, 0]] as usize;
            let end = map[[b, t, 1]] as usize;
            if first >= end { continue; }
            let qi = ((b * time + t) * heads + h) * 32;
            let snapshot = map[[b, t, 2]];
            let maximum = stats[[b, t, h, 0]];
            let inverse = stats[[b, t, h, 1]];
            let mut delta = 0.0f32;
            for c in 0..64 { delta += upstream[[b, t, h, c]] * output[[b, t, h, c]]; }
            ds[h] -= delta * (sink[[h]] - maximum).exp() * inverse;
            for slot in 0..capacity + span {
                let p = if slot < capacity {
                    if snapshot < 0.0 { -1.0 } else { schedule[[(snapshot as usize * heads + h) * capacity + slot]] }
                } else {
                    let s = first + slot - capacity;
                    if s <= t && s < end { s as f32 } else { -1.0 }
                };
                if p < 0.0 { continue; }
                let s = p as usize;
                let ki = ((b * time + s) * heads + h) * 32;
                let vi = ((b * time + s) * heads + h) * 64;
                let mut dot = 0.0f32;
                for c in 0..32 { dot += q[[b, t, h, c]] * k[[b, s, h, c]]; }
                let probability = (dot * SCALE - maximum).exp() * inverse;
                let mut value_dot = 0.0f32;
                for c in 0..64 {
                    value_dot += upstream[[b, t, h, c]] * v[[b, s, h, c]];
                    dv[vi + c] += probability * upstream[[b, t, h, c]];
                }
                let derivative = probability * (value_dot - delta) * SCALE;
                for c in 0..32 {
                    dq[qi + c] += derivative * k[[b, s, h, c]];
                    dk[ki + c] += derivative * q[[b, t, h, c]];
                }
            }
        }}}
        (tensor(dq, [batch, time, heads, 32]), tensor(dk, [batch, time, heads, 32]),
            tensor(dv, [batch, time, heads, 64]), tensor(ds, [heads]))
    }
}
