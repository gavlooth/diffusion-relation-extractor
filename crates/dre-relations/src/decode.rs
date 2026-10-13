//! Inference decode of the final soft state into per-slot annotations (spec §9): label, calibrated probability
//! and evidence span as document-relative token indices. Mapping tokens to source byte offsets is the caller's
//! job (offset map of the text crate); nothing here produces text.

use burn::tensor::TensorData;

use crate::plan::{SlotPlan, TokenSpan};
use crate::state::SoftState;

/// Decoded annotation of one real slot.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotPrediction {
    pub row: usize,
    pub document: usize,
    /// Observed subject / object pointers (entity indices of the document).
    pub subject: usize,
    pub object: usize,
    /// `argmax Z_rel`.
    pub label: usize,
    /// Temperature-scaled posterior of `label`: `Z^{1/T} / Σ Z^{1/T}` (`T = 1` returns `Z_rel[label]`).
    pub probability: f32,
    /// Most probable evidence span `[start, end)` in document tokens, maximizing `log Z_start[s] + log Z_end[e]`
    /// over `s <= e` inside the document; `None` for `NO_RELATION`.
    pub evidence: Option<TokenSpan>,
}

fn host(data: TensorData) -> Vec<f32> {
    data.try_to_vec_as::<f32>().expect("float tensor data")
}

/// Decodes every real slot of the plan from the final state.
pub fn decode(
    plan: &SlotPlan,
    state: &SoftState,
    no_relation_label: usize,
    calibration_temperature: f64,
) -> Vec<SlotPrediction> {
    assert!(calibration_temperature > 0.0, "calibration temperature must be positive");
    let [_, m, labels] = state.relation.dims();
    let t = plan.tokens();
    let relation = host(state.relation.to_data());
    let start = host(state.evidence_start.to_data());
    let end = host(state.evidence_end.to_data());
    let power = 1.0 / calibration_temperature;

    let mut predictions = Vec::with_capacity(plan.slot_count());
    for (row, slots) in plan.rows().iter().enumerate() {
        for (k, slot) in slots.iter().enumerate() {
            let flat = row * m + k;
            let z = &relation[flat * labels..(flat + 1) * labels];
            let (label, _) = z
                .iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (index, &p)| if p > best.1 { (index, p) } else { best });
            let scaled: Vec<f64> = z.iter().map(|&p| f64::from(p.max(0.0)).powf(power)).collect();
            let probability = (scaled[label] / scaled.iter().sum::<f64>()) as f32;

            let evidence = (label != no_relation_label).then(|| {
                let (first, last) = plan.document_range(row, slot.document);
                let base = flat * t;
                best_span(&start[base + first..=base + last], &end[base + first..=base + last])
            });
            predictions.push(SlotPrediction {
                row,
                document: slot.document,
                subject: slot.subject,
                object: slot.object,
                label,
                probability,
                evidence,
            });
        }
    }
    predictions
}

/// `argmax_{s <= e} log p_start[s] + log p_end[e]`, as a half-open span, in one pass.
fn best_span(start: &[f32], end: &[f32]) -> TokenSpan {
    let log = |p: f32| f64::from(p).ln();
    let mut best_start = 0;
    let mut best = (f64::NEG_INFINITY, 0, 0);
    for e in 0..end.len() {
        if log(start[e]) > log(start[best_start]) {
            best_start = e;
        }
        let score = log(start[best_start]) + log(end[e]);
        if score > best.0 {
            best = (score, best_start, e);
        }
    }
    TokenSpan::new(best.1, best.2 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_span_keeps_start_before_end() {
        // The best start (index 3) lies after the best end (index 1); the best ordered pair wins.
        let start = [0.1, 0.2, 0.1, 0.6];
        let end = [0.05, 0.8, 0.1, 0.05];
        assert_eq!(best_span(&start, &end), TokenSpan::new(1, 2));
        assert_eq!(best_span(&[1.0], &[1.0]), TokenSpan::new(0, 1));
    }
}
