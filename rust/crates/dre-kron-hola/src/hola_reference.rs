//! Independent f64 HOLA equations and analytic source-feature gradients.
//!
//! HOLA (arXiv:2607.02303): exact original KV attention over previous completed
//! chunk cache plus causal current chunk, with a zero-valued learned-logit sink.
//! This is the plain scalar reference port of delta-block-lm 6231ba0a's
//! mixers/cache_reference.rs and hola_checks.rs, adapted to document-relative
//! spans and an arbitrary learned sink. It does not call the GPU/CPU extension,
//! consume its schedule, or use Burn tensor arithmetic. Q/K RMS learning and
//! KronLSTM (arXiv:2610.26834) recurrence stay outside this attention equation.
use std::ops::Range;

#[derive(Debug)]
pub struct Snapshot {
    pub row: usize,
    pub head: usize,
    /// First query position that consumes this cache.
    pub next_chunk: usize,
    /// Descending surprise, then ascending source position.
    pub positions: Vec<usize>,
}
#[derive(Debug)]
pub struct Result {
    pub output: Vec<f64>,
    pub dq: Vec<f64>,
    pub dk: Vec<f64>,
    pub dv: Vec<f64>,
    pub dsink: Vec<f64>,
    pub snapshots: Vec<Snapshot>,
}

/// Flat input/output layout [batch,time,head,channel], scores [batch,time,head].
/// Every source Q/K/V and sink has its exact first-order gradient. Discrete
/// membership intentionally has no derivative. Source dimensions are explicit
/// so this oracle is not specialized to the production key32/value64 kernels.
pub fn evaluate(q: &[f64], k: &[f64], v: &[f64], scores: &[f64], sink: &[f64],
    ranges: &[Vec<Range<usize>>], dims: [usize; 5], capacity: usize, span: usize,
    upstream: &[f64]) -> Result {
    let [batch, time, heads, keys, values] = dims;
    assert_eq!(ranges.len(), batch);
    assert_eq!(q.len(), batch * time * heads * keys);
    assert_eq!(k.len(), q.len());
    assert_eq!(v.len(), batch * time * heads * values);
    assert_eq!(upstream.len(), v.len());
    assert_eq!(scores.len(), batch * time * heads);
    assert_eq!(sink.len(), heads);
    assert!(capacity > 0 && span > 0 && keys > 0 && values > 0);
    let mut result = Result {
        output: vec![0.0; v.len()], dq: vec![0.0; q.len()], dk: vec![0.0; k.len()],
        dv: vec![0.0; v.len()], dsink: vec![0.0; heads], snapshots: Vec::new(),
    };
    let scale = (keys as f64).sqrt();
    for (b, docs) in ranges.iter().enumerate() {
        let mut previous_end = 0;
        for doc in docs {
            assert!(doc.start >= previous_end && doc.start < doc.end && doc.end <= time);
            previous_end = doc.end;
            for (h, &sink_logit) in sink.iter().enumerate() {
                let mut cache = Vec::<usize>::new();
                for first in (doc.start..doc.end).step_by(span) {
                    let end = (first + span).min(doc.end);
                    for t in first..end {
                        let visible = cache.iter().copied().chain(first..=t).collect::<Vec<_>>();
                        let qi = ((b * time + t) * heads + h) * keys;
                        let oi = ((b * time + t) * heads + h) * values;
                        let mut logits = visible.iter().map(|&s| {
                            let ki = ((b * time + s) * heads + h) * keys;
                            (0..keys).map(|c| q[qi + c] * k[ki + c]).sum::<f64>() / scale
                        }).collect::<Vec<_>>();
                        logits.push(sink_logit);
                        let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let total = logits.iter().map(|&l| (l - maximum).exp()).sum::<f64>();
                        let probabilities = logits.iter().map(|&l| (l - maximum).exp() / total).collect::<Vec<_>>();
                        for (edge, &s) in visible.iter().enumerate() {
                            let vi = ((b * time + s) * heads + h) * values;
                            for c in 0..values { result.output[oi + c] += probabilities[edge] * v[vi + c]; }
                        }
                        for (edge, &s) in visible.iter().enumerate() {
                            let ki = ((b * time + s) * heads + h) * keys;
                            let vi = ((b * time + s) * heads + h) * values;
                            // Softmax Jacobian: p_s * upstream dot (V_s - O).
                            let dlogit = probabilities[edge] * (0..values)
                                .map(|c| upstream[oi + c] * (v[vi + c] - result.output[oi + c])).sum::<f64>();
                            for c in 0..values { result.dv[vi + c] += probabilities[edge] * upstream[oi + c]; }
                            for c in 0..keys {
                                result.dq[qi + c] += dlogit * k[ki + c] / scale;
                                result.dk[ki + c] += dlogit * q[qi + c] / scale;
                            }
                        }
                        result.dsink[h] -= probabilities[visible.len()] * (0..values)
                            .map(|c| upstream[oi + c] * result.output[oi + c]).sum::<f64>();
                    }
                    if end < doc.end {
                        cache.extend(first..end);
                        cache.sort_unstable_by(|&left, &right| {
                            let l = scores[(b * time + left) * heads + h];
                            let r = scores[(b * time + right) * heads + h];
                            r.partial_cmp(&l).expect("finite surprise").then_with(|| left.cmp(&right))
                        });
                        cache.truncate(capacity);
                        result.snapshots.push(Snapshot { row: b, head: h, next_chunk: end, positions: cache.clone() });
                    }
                }
            }
        }
    }
    result
}
