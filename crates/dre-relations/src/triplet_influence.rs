//! Frozen-feature intervention gate for the current shared-root triplet circuit.
//!
//! This measures probabilistic cross-slot use, not graph-mixer feature changes.
//! Supply `circuit.zero_coupling()` from the SAME frozen call as the ablation.
use burn::prelude::*;
use serde::{Deserialize, Serialize};
use crate::joint_circuit::{CircuitEvidence, SharedRootCircuit};

/// Predeclared floor, well above the tiny FP64 initialization-oracle residual.
pub const MINIMUM_INFLUENCE: f64 = 1e-5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotInfluence {
    pub row: usize,
    pub document: usize,
    pub source_slot: usize,
    pub affected_slot: usize,
    pub relation_tv: f64,
    /// KL(baseline || intervened), normalized over the same legal relation domain.
    pub relation_kl: f64,
    pub zero_coupling_tv: f64,
    pub zero_coupling_kl: f64,
    pub excess_tv: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentInfluence {
    pub row: usize,
    pub document: usize,
    pub source_slot: usize,
    pub root_posterior_tv: f64,
    pub zero_coupling_root_tv: f64,
    pub maximum_other_slot_tv: f64,
    pub influenced_slots: usize,
    pub passed: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InfluenceReport {
    pub floor: f64,
    pub passed: bool,
    pub documents: Vec<DocumentInfluence>,
    pub slots: Vec<SlotInfluence>,
    pub maximum_cross_slot_tv: f64,
    pub maximum_zero_coupling_tv: f64,
    pub maximum_cross_document_tv: f64,
    /// Optional caller-measured NLLs. This helper never invents a training run.
    pub training_nll_before: Option<f64>,
    pub training_nll_after: Option<f64>,
    pub frozen_zero_coupling_nll: Option<f64>,
}

struct Readout {
    fields: [Vec<f32>; 5],
    widths: [usize; 5],
    roots: Vec<f32>,
    root_states: usize,
}
fn readout(circuit: &SharedRootCircuit, supplied: &CircuitEvidence) -> Result<Readout, String> {
    let (batch, queries, _) = circuit.shape();
    let prepared = circuit.prepared(supplied);
    let (relation, [ss, se, os, oe]) = prepared.conditional_log_marginals(false);
    let tensors = [relation, ss, se, os, oe];
    let widths = tensors.each_ref().map(|tensor| tensor.dims()[2]);
    if tensors.iter().any(|tensor| tensor.dims()[..2] != [batch, queries]) {
        return Err("influence readout has an inconsistent slot layout".into());
    }
    let fields = tensors.into_iter().map(|tensor| tensor.to_data().try_to_vec_as::<f32>().map_err(|error| format!("{error:?}")))
        .collect::<Result<Vec<_>, _>>()?.try_into().map_err(|_| "influence field count differs from five")?;
    let roots = prepared.root_log_posterior();
    if roots.dims()[0] != batch || roots.dims()[1] != circuit.documents() || roots.dims()[2] == 0 {
        return Err("influence root readout has an inconsistent document layout".into());
    }
    let root_states = roots.dims()[2];
    let roots = roots.to_data().try_to_vec_as::<f32>().map_err(|error| format!("{error:?}"))?;
    Ok(Readout { fields, widths, roots, root_states })
}

fn log_normalizer(values: &[f32]) -> Result<f64, String> {
    if values.is_empty() || values.iter().any(|value| value.is_nan() || *value == f32::INFINITY) {
        return Err("influence distribution contains nonfinite mass".into());
    }
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    if !maximum.is_finite() { return Err("influence conditional distribution is undefined".into()); }
    let total: f64 = values.iter().map(|&value| (f64::from(value) - maximum).exp()).sum();
    Ok(maximum + total.ln())
}
fn distance(before: &[f32], after: &[f32]) -> Result<(f64, f64), String> {
    if before.len() != after.len() { return Err("influence domains differ".into()); }
    let normalizer_p = log_normalizer(before)?; let normalizer_q = log_normalizer(after)?;
    let mut tv = 0.0; let mut kl = 0.0;
    for (&before, &after) in before.iter().zip(after) {
        let log_p = f64::from(before) - normalizer_p; let log_q = f64::from(after) - normalizer_q;
        let a = log_p.exp(); let b = log_q.exp();
        tv += (a - b).abs();
        if a > 0.0 {
            if !log_q.is_finite() { return Err("positive soft intervention removed baseline support".into()); }
            kl += a * (log_p - log_q);
        }
    }
    Ok((0.5 * tv, kl.max(0.0)))
}
fn slot_relation(readout: &Readout, owner: usize) -> &[f32] {
    &readout.fields[0][owner * readout.widths[0]..(owner + 1) * readout.widths[0]]
}
fn root_distribution(readout: &Readout, document_owner: usize) -> &[f32] {
    &readout.roots[document_owner * readout.root_states..(document_owner + 1) * readout.root_states]
}

/// Intervene on at most ONE real slot per document, preserving frozen neural
/// features and all hard supplied evidence. Nonzero log factors must touch legal
/// conditional support; finite log weights retain strictly positive likelihoods.
/// `logical_doc_slots` is [batch][document][physical query], containing every
/// real slot exactly once. Missing/padded documents may have empty slot lists.
///
/// Every selected document must influence another slot above `floor`, its
/// zero-coupling ablation must remain below the floor, and unperturbed documents
/// must not change. A no-op intervention returns `passed=false`, not evidence of
/// joint denoising. All reported TV/KL values are recomputed from normalized f64
/// probabilities after device readback; this does not train or update the model.
pub fn evaluate_influence(circuit: &SharedRootCircuit, zero_coupling: &SharedRootCircuit,
    supplied: &CircuitEvidence, no_relation: usize, intervention: &[Option<Tensor<3>>; 5],
    logical_doc_slots: &[Vec<Vec<usize>>], floor: f64) -> Result<InfluenceReport, String> {
    if !floor.is_finite() || floor < MINIMUM_INFLUENCE {
        return Err(format!("influence floor must be finite and at least {MINIMUM_INFLUENCE}"));
    }
    let (batch, queries, _) = circuit.shape(); let documents = circuit.documents();
    if zero_coupling.shape() != circuit.shape() || zero_coupling.documents() != documents
        || logical_doc_slots.len() != batch {
        return Err("influence circuit/ablation/document layouts differ".into());
    }
    let mut owners = vec![None; batch * queries];
    for (row, document_slots) in logical_doc_slots.iter().enumerate() {
        if document_slots.len() > documents { return Err("too many influence documents in row".into()); }
        for (document, slots) in document_slots.iter().enumerate() {
            for &query in slots {
                if query >= queries || owners[row * queries + query].replace(document).is_some() {
                    return Err("influence slots are outside layout or repeated".into());
                }
            }
        }
    }
    for row in 0..batch { for query in 0..queries {
        let owner = row * queries + query;
        if owners[owner] != circuit.slot_documents()[row][query]
            || owners[owner] != zero_coupling.slot_documents()[row][query] {
            return Err("influence document mapping differs from frozen circuit".into());
        }
    }}
    let frozen = circuit.detach(); let ablation = zero_coupling.detach();
    let baseline = readout(&frozen, supplied)?;
    let zero_baseline = readout(&ablation, supplied)?;
    if baseline.widths != zero_baseline.widths || baseline.root_states != zero_baseline.root_states {
        return Err("influence ablation value/state domains differ".into());
    }
    let factors = intervention.each_ref().map(|factor| factor.as_ref().map(|value| value.clone().detach()));
    let mut sources = vec![None; batch * documents];
    for (field, factor) in factors.iter().enumerate() {
        let Some(factor) = factor else { continue; };
        let width = baseline.widths[field];
        if factor.dims() != [batch, queries, width] { return Err("influence likelihood shape differs from value domain".into()); }
        let weights = factor.to_data().try_to_vec_as::<f32>().map_err(|error| format!("{error:?}"))?;
        for (index, &weight) in weights.iter().enumerate() {
            if !weight.is_finite() { return Err("influence requires finite positive soft likelihoods".into()); }
            if weight == 0.0 { continue; }
            let owner = index / width; let row = owner / queries; let query = owner % queries;
            let document = owners[owner].ok_or("influence likelihood modifies a padding slot")?;
            if !baseline.fields[field][index].is_finite() {
                return Err("influence likelihood modifies impossible source/schema/observed support".into());
            }
            let source = &mut sources[row * documents + document];
            if source.is_some_and(|previous| previous != query) {
                return Err("influence attribution requires a single intervened slot per document".into());
            }
            *source = Some(query);
        }
    }
    let changed = readout(&frozen.weighted(&factors, no_relation), supplied)?;
    let zero_changed = readout(&ablation.weighted(&factors, no_relation), supplied)?;
    let mut result = InfluenceReport { floor, passed: false, documents: Vec::new(), slots: Vec::new(),
        maximum_cross_slot_tv: 0.0, maximum_zero_coupling_tv: 0.0, maximum_cross_document_tv: 0.0,
        training_nll_before: None, training_nll_after: None, frozen_zero_coupling_nll: None };
    for (row, document_slots) in logical_doc_slots.iter().enumerate() {
        for (document, slots) in document_slots.iter().enumerate() {
            let document_owner = row * documents + document;
            let Some(source_slot) = sources[document_owner] else {
                for &query in slots {
                    let owner = row * queries + query;
                    let (tv, _) = distance(slot_relation(&baseline, owner), slot_relation(&changed, owner))?;
                    result.maximum_cross_document_tv = result.maximum_cross_document_tv.max(tv);
                }
                continue;
            };
            let (root_posterior_tv, _) = distance(root_distribution(&baseline, document_owner), root_distribution(&changed, document_owner))?;
            let (zero_coupling_root_tv, _) = distance(root_distribution(&zero_baseline, document_owner), root_distribution(&zero_changed, document_owner))?;
            let mut report = DocumentInfluence { row, document, source_slot, root_posterior_tv, zero_coupling_root_tv,
                maximum_other_slot_tv: 0.0, influenced_slots: 0, passed: false };
            let mut largest_zero: f64 = 0.0;
            for &affected_slot in slots {
                if affected_slot == source_slot { continue; }
                let owner = row * queries + affected_slot;
                let (relation_tv, relation_kl) = distance(slot_relation(&baseline, owner), slot_relation(&changed, owner))?;
                let (zero_coupling_tv, zero_coupling_kl) = distance(slot_relation(&zero_baseline, owner), slot_relation(&zero_changed, owner))?;
                let excess_tv = relation_tv - zero_coupling_tv;
                report.maximum_other_slot_tv = report.maximum_other_slot_tv.max(relation_tv);
                largest_zero = largest_zero.max(zero_coupling_tv);
                if relation_tv > floor && excess_tv > floor { report.influenced_slots += 1; }
                result.maximum_cross_slot_tv = result.maximum_cross_slot_tv.max(relation_tv);
                result.maximum_zero_coupling_tv = result.maximum_zero_coupling_tv.max(zero_coupling_tv);
                result.slots.push(SlotInfluence { row, document, source_slot, affected_slot,
                    relation_tv, relation_kl, zero_coupling_tv, zero_coupling_kl, excess_tv });
            }
            report.passed = report.influenced_slots > 0 && largest_zero <= floor
                && root_posterior_tv > floor && zero_coupling_root_tv <= floor;
            result.documents.push(report);
        }
    }
    result.passed = !result.documents.is_empty() && result.documents.iter().all(|document| document.passed)
        && result.maximum_cross_document_tv <= floor;
    Ok(result)
}
