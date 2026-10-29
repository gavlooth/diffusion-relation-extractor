//! Deterministic CPU planning for physical microbatches with token and candidate capacity limits.
//!
//! Logical batches retain every document and candidate. This planner changes physical placement only:
//! documents above row targets get their own rows; only physical-budget exceptions stand alone.

use serde::{Deserialize, Serialize};

fn padded_length(longest:usize,length_bucket:usize,max_tokens:usize)->usize {
    longest.div_ceil(length_bucket.max(1)).saturating_mul(length_bucket.max(1)).min(max_tokens).max(longest)
}

/// Checkpoint identity: bump whenever physical ordering or RNG partition policy changes.
pub const PACKING_POLICY: &str = "triplet_source_rows_v1";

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
    /// `[physical row][document]`; phase-2 execution appends genuinely empty rows to a power-of-two B.
    pub placement: Vec<Vec<usize>>,
    /// Padded token axis T, shared by every physical row.
    pub tokens: usize,
    /// Padded execution slot axis M; zero for an all-zero-query physical microbatch.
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

struct PhysicalGroup {
    rows:Vec<usize>,tokens:usize,slots_per_row:usize,oversized_document:bool,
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
    plan_with_axes(lengths,candidates,limits,false)
}

/// Source-query execution pads axes, then regroups whole rows across shape classes within both budgets.
pub fn plan_query_microbatches(lengths:&[usize],candidates:&[usize],limits:&MicrobatchLimits)->Result<Vec<PlannedMicrobatch>,String> {
    plan_with_axes(lengths,candidates,limits,true)
}

fn plan_with_axes(lengths:&[usize],candidates:&[usize],limits:&MicrobatchLimits,query_axes:bool)->Result<Vec<PlannedMicrobatch>,String> {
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
    let padded=|tokens|if query_axes {padded_length(tokens,256,limits.max_document_tokens.div_ceil(256)*256)}
        else {padded_length(tokens,limits.length_bucket,limits.max_document_tokens)};
    let padded_slots=|slots|if query_axes {dre_relations::query_axis_bucket(slots)} else {slots};
    let fits=|rows,tokens,slots|within_physical_limits(if query_axes {shape_bucket(rows)} else {rows},tokens,slots,limits);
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
            || !fits(1,padded(tokens),padded_slots(slots));
        if oversized {
            rows.push(PackedRow { documents: vec![index], tokens, slots, oversized: true });
            continue;
        }
        let destination = rows.iter_mut().find(|row| {
            !row.oversized && tokens <= token_capacity - row.tokens && slots <= slot_capacity - row.slots
                && fits(1,padded(row.tokens+tokens),padded_slots(row.slots+slots))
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
        shape_bucket(padded_slots(b.slots)).cmp(&shape_bucket(padded_slots(a.slots)))
            .then(shape_bucket(padded(b.tokens)).cmp(&shape_bucket(padded(a.tokens))))
            .then(b.slots.cmp(&a.slots))
            .then(b.tokens.cmp(&a.tokens))
            .then(a.documents[0].cmp(&b.documents[0]))
    });
    if !query_axes {
        // Keep phase-1 placement and ownership unchanged; the competing candidates below are phase 2 only.
        let mut physical:Vec<PlannedMicrobatch>=Vec::new();
        for row in rows {
            let tokens=padded(row.tokens);let slots=padded_slots(row.slots);
            let key=(shape_bucket(tokens),shape_bucket(slots));
            if fits(1,tokens,slots) {
                if let Some(batch)=physical.iter_mut().find(|batch| {
                    (shape_bucket(batch.tokens),shape_bucket(batch.slots_per_row))==key
                        &&fits(batch.placement.len()+1,batch.tokens.max(tokens),batch.slots_per_row.max(slots))
                }) {
                    batch.tokens=batch.tokens.max(tokens);batch.slots_per_row=batch.slots_per_row.max(slots);
                    batch.oversized_document|=row.oversized;batch.placement.push(row.documents);
                    continue;
                }
            }
            physical.push(PlannedMicrobatch {placement:vec![row.documents],tokens,slots_per_row:slots,
                oversized_document:row.oversized});
        }
        return Ok(physical);
    }
    let mut physical:Vec<PhysicalGroup>=Vec::new();
    let mut descending:Vec<PhysicalGroup>=Vec::new();
    for (index,row) in rows.iter().enumerate() {
        let tokens=padded(row.tokens);let slots=padded_slots(row.slots);
        if query_axes {
            // Keep a second, most-constrained-first placement: local padding savings can otherwise
            // strand a dense row when B rounds up at the next power-of-two boundary.
            if let Some(batch)=descending.iter_mut().find(|batch|fits(
                batch.rows.len()+1,batch.tokens.max(tokens),batch.slots_per_row.max(slots))) {
                batch.tokens=batch.tokens.max(tokens);batch.slots_per_row=batch.slots_per_row.max(slots);
                batch.oversized_document|=row.oversized;batch.rows.push(index);
            } else {
                descending.push(PhysicalGroup {rows:vec![index],tokens,slots_per_row:slots,oversized_document:row.oversized});
            }
        }
        let key=(shape_bucket(tokens),shape_bucket(slots));
        if fits(1,tokens,slots) {
            let destination=physical.iter_mut().find(|batch| {
                (shape_bucket(batch.tokens),shape_bucket(batch.slots_per_row))==key
                    &&fits(batch.rows.len()+1,batch.tokens.max(tokens),batch.slots_per_row.max(slots))
            });
            if let Some(batch)=destination {
                batch.tokens=batch.tokens.max(tokens);batch.slots_per_row=batch.slots_per_row.max(slots);
                batch.oversized_document|=row.oversized;batch.rows.push(index);
                continue;
            }
        }
        physical.push(PhysicalGroup {rows:vec![index],tokens,slots_per_row:slots,oversized_document:row.oversized});
    }
    if query_axes {
        regroup_query_rows(&mut physical,limits);
        if query_group_cost(&descending)<query_group_cost(&physical) {physical=descending;}
    }
    Ok(physical.into_iter().map(|group| {
        let mut placement=group.rows.into_iter().map(|index|std::mem::take(&mut rows[index].documents)).collect::<Vec<_>>();
        if query_axes {placement.resize_with(shape_bucket(placement.len()),Vec::new);}
        PlannedMicrobatch {placement,tokens:group.tokens,slots_per_row:group.slots_per_row,oversized_document:group.oversized_document}
    }).collect())
}

/// Merge the cheapest additional padded source/query rectangle first. No row is repacked or split.
/// The shape-class pass above keeps cheap same-shape groups intact before cross-shape merging.
fn regroup_query_rows(physical:&mut Vec<PhysicalGroup>,limits:&MicrobatchLimits) {
    loop {
        let mut best=None;
        for left in 0..physical.len() {
            for right in left+1..physical.len() {
                let a=&physical[left];let b=&physical[right];
                let rows=a.rows.len()+b.rows.len();
                let tokens=a.tokens.max(b.tokens);let slots=a.slots_per_row.max(b.slots_per_row);
                let padded_rows=shape_bucket(rows);
                if !within_physical_limits(padded_rows,tokens,slots,limits) {continue;}
                let next_volume=padded_rows as u128*tokens as u128*slots.max(1) as u128;
                let previous_volume=query_group_volume(a).saturating_add(query_group_volume(b));
                let added_slots=(padded_rows as u128*slots as u128).saturating_sub(
                    shape_bucket(a.rows.len()) as u128*a.slots_per_row as u128
                        +shape_bucket(b.rows.len()) as u128*b.slots_per_row as u128);
                let added_tokens=(padded_rows as u128*tokens as u128).saturating_sub(
                    shape_bucket(a.rows.len()) as u128*a.tokens as u128
                        +shape_bucket(b.rows.len()) as u128*b.tokens as u128);
                let candidate=(next_volume>previous_volume,std::cmp::Reverse(previous_volume.saturating_sub(next_volume)),
                    next_volume.saturating_sub(previous_volume),added_slots,added_tokens,left,right);
                if best.is_none_or(|current|candidate<current) {best=Some(candidate);}
            }
        }
        let Some((_,_,_,_,_,left,right))=best else {break;};
        let merged=physical.remove(right);
        let destination=&mut physical[left];
        destination.tokens=destination.tokens.max(merged.tokens);
        destination.slots_per_row=destination.slots_per_row.max(merged.slots_per_row);
        destination.oversized_document|=merged.oversized_document;
        destination.rows.extend(merged.rows);
    }
}

fn query_group_volume(group:&PhysicalGroup)->u128 {
    shape_bucket(group.rows.len()) as u128*group.tokens as u128*group.slots_per_row.max(1) as u128
}

/// Compare complete placements, never sacrifice fewer encoder passes for a local padding saving.
fn query_group_cost(groups:&[PhysicalGroup])->(usize,u128,u128,u128) {
    let (volume,queries,tokens)=groups.iter().fold((0u128,0u128,0u128),|(volume,queries,tokens),group| {
        let rows=shape_bucket(group.rows.len()) as u128;
        (volume.saturating_add(query_group_volume(group)),
            queries.saturating_add(rows*group.slots_per_row as u128),
            tokens.saturating_add(rows*group.tokens as u128))
    });
    (groups.len(),volume,queries,tokens)
}
