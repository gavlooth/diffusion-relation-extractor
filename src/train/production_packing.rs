//! Deterministic CPU planning for token- and candidate-bounded physical microbatches.
//!
//! Logical batches retain every document and candidate. This planner changes physical placement only:
//! documents above row targets get their own rows; only physical-budget exceptions stand alone.

use serde::{Deserialize, Serialize};

use crate::train::multilingual_sampling::padded_length;

/// Checkpoint identity: bump whenever physical ordering or RNG partition policy changes.
pub const PACKING_POLICY: &str = "token_candidate_rows_v2";

/// Serializable physical limits, compared exactly when restoring a production checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicrobatchLimits {
    pub row_tokens: usize,
    pub row_slots: usize,
    pub max_padded_tokens: usize,
    pub max_padded_slots: usize,
    pub length_bucket: usize,
    /// Encoder capacity. Documents above this value are invalid input, not silently dropped.
    pub max_document_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedMicrobatch {
    /// `[physical row][document]`, referring to the original example slice.
    pub placement: Vec<Vec<usize>>,
    /// Padded token axis T, shared by every physical row.
    pub tokens: usize,
    /// Exact candidate axis M, including zero for an all-zero-candidate microbatch.
    pub slots_per_row: usize,
    /// The plan contains a one-document row exceeding a row target or physical budget.
    /// Row-target exceptions can share physical batches; physical-budget exceptions cannot.
    pub oversized_document: bool,
}

struct PackedRow {
    documents: Vec<usize>,
    tokens: usize,
    slots: usize,
    oversized: bool,
}

/// Upper power-of-two shape bucket. Saturation preserves the final usize range without overflow.
fn shape_bucket(value: usize) -> usize {
    if value == 0 { 0 } else { value.checked_next_power_of_two().unwrap_or(usize::MAX) }
}

fn within_physical_limits(rows: usize, tokens: usize, slots: usize, limits: &MicrobatchLimits) -> bool {
    // Divide instead of multiplying to make the limit checks safe even for oversized native inputs.
    rows <= limits.max_padded_tokens / tokens && (slots == 0 || rows <= limits.max_padded_slots / slots)
}

/// First-fit decreasing in the dominant normalized token/slot resource, then first-fit physical rows.
///
/// Rows from different power-of-two token or slot shape buckets never share a physical microbatch.
/// Consequently, a small-M row cannot acquire an orders-of-magnitude larger padded slot axis because
/// an unrelated dense document happened to occur in the same logical batch. Row-target exceptions
/// retain their own rows but can share physical batches. Physical-budget exceptions are isolated
/// single documents; no candidate or label is dropped.
pub fn plan_microbatches(
    lengths: &[usize],
    candidates: &[usize],
    limits: &MicrobatchLimits,
) -> Result<Vec<PlannedMicrobatch>, String> {
    if lengths.len() != candidates.len() {
        return Err(format!("{} token lengths but {} candidate counts", lengths.len(), candidates.len()));
    }
    if limits.row_tokens == 0 || limits.row_slots == 0 || limits.max_padded_tokens == 0
        || limits.max_padded_slots == 0 || limits.length_bucket == 0 || limits.max_document_tokens == 0
    {
        return Err("all microbatch limits must be positive".into());
    }
    for (index, &length) in lengths.iter().enumerate() {
        if length == 0 || length > limits.max_document_tokens {
            return Err(format!("document {index} has {length} tokens, outside encoder range 1..={}", limits.max_document_tokens));
        }
    }
    let token_capacity = limits.row_tokens.min(limits.max_document_tokens).min(limits.max_padded_tokens);
    let slot_capacity = limits.row_slots.min(limits.max_padded_slots);
    let padded = |tokens| padded_length(tokens, limits.length_bucket, limits.max_document_tokens);
    let mut order: Vec<_> = (0..lengths.len()).collect();
    // u128 cross-products give exact normalized comparisons for 32/64-bit usize, without floats.
    let dominant = |index: usize| {
        (lengths[index] as u128 * limits.row_slots as u128).max(candidates[index] as u128 * limits.row_tokens as u128)
    };
    order.sort_unstable_by(|&a, &b| {
        dominant(b).cmp(&dominant(a))
            .then(lengths[b].cmp(&lengths[a]))
            .then(candidates[b].cmp(&candidates[a]))
            .then(a.cmp(&b))
    });
    let mut rows: Vec<PackedRow> = Vec::new();
    for index in order {
        let tokens = lengths[index];
        let slots = candidates[index];
        let oversized = tokens > token_capacity || slots > slot_capacity
            || !within_physical_limits(1, padded(tokens), slots, limits);
        if oversized {
            rows.push(PackedRow { documents: vec![index], tokens, slots, oversized: true });
            continue;
        }
        let destination = rows.iter_mut().find(|row| {
            !row.oversized && tokens <= token_capacity - row.tokens && slots <= slot_capacity - row.slots
                && within_physical_limits(1, padded(row.tokens + tokens), row.slots + slots, limits)
        });
        if let Some(row) = destination {
            row.tokens += tokens;
            row.slots += slots;
            row.documents.push(index);
        } else {
            rows.push(PackedRow { documents: vec![index], tokens, slots, oversized: false });
        }
    }
    // Dense rows first within similar shape classes. Original indices break all remaining ties.
    rows.sort_unstable_by(|a, b| {
        shape_bucket(b.slots).cmp(&shape_bucket(a.slots))
            .then(shape_bucket(padded(b.tokens)).cmp(&shape_bucket(padded(a.tokens))))
            .then(b.slots.cmp(&a.slots))
            .then(b.tokens.cmp(&a.tokens))
            .then(a.documents[0].cmp(&b.documents[0]))
    });
    let mut physical: Vec<PlannedMicrobatch> = Vec::new();
    for row in rows {
        let tokens = padded(row.tokens);
        let key = (shape_bucket(tokens), shape_bucket(row.slots));
        if within_physical_limits(1, tokens, row.slots, limits) {
            let destination = physical.iter_mut().find(|batch| {
                (shape_bucket(batch.tokens), shape_bucket(batch.slots_per_row)) == key
                    && within_physical_limits(batch.placement.len() + 1, batch.tokens.max(tokens), batch.slots_per_row.max(row.slots), limits)
            });
            if let Some(batch) = destination {
                batch.tokens = batch.tokens.max(tokens);
                batch.slots_per_row = batch.slots_per_row.max(row.slots);
                batch.oversized_document |= row.oversized;
                batch.placement.push(row.documents);
                continue;
            }
        }
        physical.push(PlannedMicrobatch {
            placement: vec![row.documents], tokens, slots_per_row: row.slots, oversized_document: row.oversized,
        });
    }
    Ok(physical)
}
