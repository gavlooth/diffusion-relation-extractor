//! Deterministic CPU planning for physical microbatches with token and candidate capacity limits.
//!
//! Logical batches retain every document and candidate. Documents above row targets get their own
//! rows. An individual document exceeding the token budget is a planning error.

use serde::{Deserialize, Serialize};

fn padded_length(longest:usize,length_bucket:usize,max_tokens:usize)->usize {
    longest.div_ceil(length_bucket).saturating_mul(length_bucket).min(max_tokens)
}

/// Checkpoint identity: bump whenever physical ordering or RNG partition policy changes.
pub const PACKING_POLICY: &str = "triplet_source_rows_length_grouped_v2";
/// Earlier packing identity accepted when reading saved inference weights.
pub(super) const PREVIOUS_PACKING_POLICY: &str = "triplet_source_rows_v1";

/// Serializable physical limits, compared exactly when restoring a production checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicrobatchLimits {
    pub row_tokens: usize,
    pub row_slots: usize,
    /// Maximum token cells for both the packed encoder and unpacked document batches.
    pub max_padded_tokens: usize,
    /// Maximum B*Q after execution-axis padding. Both physical budgets must hold.
    pub max_padded_slots: usize,
    pub length_bucket: usize,
    /// Encoder capacity. Documents above this value are invalid input, not silently dropped.
    pub max_document_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedMicrobatch {
    /// `[physical row][document]`; query execution appends genuinely empty rows to a power-of-two B.
    pub placement: Vec<Vec<usize>>,
    /// Padded token axis T, shared by every physical row.
    pub tokens: usize,
    /// Padded execution slot axis M; zero for an all-zero-query physical microbatch.
    pub slots_per_row: usize,
    /// The plan contains a one-document row exceeding a row target or the query budget.
    /// Row-target exceptions can share physical batches.
    pub oversized_document: bool,
}

struct PackedRow {
    documents: Vec<usize>,
    tokens: usize,
    slots: usize,
    oversized: bool,
}

struct PhysicalGroup {
    rows:Vec<usize>,shape:GroupShape,oversized_document:bool,
}

#[derive(Clone,Copy)]
struct GroupShape {
    rows:usize,
    tokens:usize,
    slots:usize,
    documents:usize,
    longest_document:usize,
}

impl GroupShape {
    fn joined(self,other:Self)->Self {
        Self {rows:self.rows+other.rows,tokens:self.tokens.max(other.tokens),slots:self.slots.max(other.slots),
            documents:self.documents+other.documents,longest_document:self.longest_document.max(other.longest_document)}
    }

    fn fits(self,limits:&MicrobatchLimits)->bool {
        within_physical_limits(shape_bucket(self.rows),self.tokens,self.slots,limits)
            && self.documents<=limits.max_padded_tokens/self.longest_document
    }
}

/// Upper power-of-two shape bucket. Saturation preserves the final usize range without overflow.
fn shape_bucket(value: usize) -> usize {
    if value == 0 { 0 } else { value.checked_next_power_of_two().unwrap_or(usize::MAX) }
}

fn within_physical_limits(rows: usize, tokens: usize, slots: usize, limits: &MicrobatchLimits) -> bool {
    // Divide instead of multiplying to make the limit checks safe even for oversized native inputs.
    rows <= limits.max_padded_tokens / tokens && (slots == 0 || rows <= limits.max_padded_slots / slots)
}

/// Sort by document length before packing and group nearby power-of-two lengths together.
/// Pack whole rows within the encoder token and query budgets and the unpacked document token budget.
/// Row-target exceptions retain their own rows. Allocation replay may split further.
pub fn plan_query_microbatches(lengths:&[usize],candidates:&[usize],limits:&MicrobatchLimits)->Result<Vec<PlannedMicrobatch>,String> {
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
        if length > limits.max_padded_tokens {
            return Err(format!("document {index} has {length} tokens, exceeding the microbatch token budget {}",limits.max_padded_tokens));
        }
    }
    let padded=|tokens|padded_length(tokens,limits.length_bucket,limits.max_document_tokens.min(limits.max_padded_tokens));
    let length_class=|index:usize|shape_bucket(padded(lengths[index]));
    let mut order:Vec<_>=(0..lengths.len()).collect();
    order.sort_unstable_by_key(|&index|(std::cmp::Reverse(lengths[index]),std::cmp::Reverse(candidates[index]),index));
    Ok(order.chunk_by(|&a,&b|length_class(a)==length_class(b)).flat_map(|group|
        plan_length_group(group,lengths,candidates,limits,&padded)).collect())
}

fn plan_length_group(order:&[usize],lengths:&[usize],candidates:&[usize],limits:&MicrobatchLimits,
    padded:&impl Fn(usize)->usize)->Vec<PlannedMicrobatch> {
    let token_capacity = limits.row_tokens.min(limits.max_document_tokens).min(limits.max_padded_tokens);
    let slot_capacity = limits.row_slots.min(limits.max_padded_slots);
    let padded_slots=dre_relations::query_axis_bucket;
    let mut rows: Vec<PackedRow> = Vec::new();
    for &index in order {
        let tokens = lengths[index];
        let slots = candidates[index];
        let oversized = tokens > token_capacity || slots > slot_capacity
            || !within_physical_limits(1,padded(tokens),padded_slots(slots),limits);
        let destination = rows.iter_mut().find(|row| {
            !oversized && !row.oversized && tokens <= token_capacity - row.tokens && slots <= slot_capacity - row.slots
                && GroupShape {rows:1,tokens:padded(row.tokens+tokens),slots:padded_slots(row.slots+slots),
                    documents:row.documents.len()+1,longest_document:lengths[row.documents[0]]}.fits(limits)
        });
        if let Some(row) = destination {
            row.tokens += tokens;
            row.slots += slots;
            row.documents.push(index);
        } else {
            rows.push(PackedRow { documents: vec![index], tokens, slots, oversized });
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
    let mut physical:Vec<PhysicalGroup>=Vec::new();
    let mut descending:Vec<PhysicalGroup>=Vec::new();
    for (index,row) in rows.iter().enumerate() {
        let shape=GroupShape {rows:1,tokens:padded(row.tokens),slots:padded_slots(row.slots),
            documents:row.documents.len(),longest_document:lengths[row.documents[0]]};
        // Keep a second, most-constrained-first placement: local padding savings can otherwise
        // strand a dense row when B rounds up at the next power-of-two boundary.
        if let Some(batch)=descending.iter_mut().find(|batch|batch.shape.joined(shape).fits(limits)) {
            batch.shape=batch.shape.joined(shape);
            batch.oversized_document|=row.oversized;batch.rows.push(index);
        } else {
            descending.push(PhysicalGroup {rows:vec![index],shape,oversized_document:row.oversized});
        }
        let shape_key=|shape:GroupShape|(shape_bucket(shape.tokens),shape_bucket(shape.slots));
        let destination=physical.iter_mut().find(|batch| {
            shape_key(batch.shape)==shape_key(shape) && batch.shape.joined(shape).fits(limits)
        });
        if let Some(batch)=destination {
            batch.shape=batch.shape.joined(shape);
            batch.oversized_document|=row.oversized;batch.rows.push(index);
        } else {
            physical.push(PhysicalGroup {rows:vec![index],shape,oversized_document:row.oversized});
        }
    }
    regroup_query_rows(&mut physical,limits);
    if query_group_cost(&descending)<query_group_cost(&physical) {physical=descending;}
    physical.into_iter().map(|group| {
        let mut placement=group.rows.into_iter().map(|index|std::mem::take(&mut rows[index].documents)).collect::<Vec<_>>();
        placement.resize_with(shape_bucket(placement.len()),Vec::new);
        PlannedMicrobatch {placement,tokens:group.shape.tokens,slots_per_row:group.shape.slots,oversized_document:group.oversized_document}
    }).collect()
}

/// Merge the cheapest additional padded source/query rectangle first. No row is repacked or split.
/// The shape-class pass above keeps cheap same-shape groups intact before cross-shape merging.
fn regroup_query_rows(physical:&mut Vec<PhysicalGroup>,limits:&MicrobatchLimits) {
    loop {
        let mut best=None;
        for left in 0..physical.len() {
            for right in left+1..physical.len() {
                let a=physical[left].shape;let b=physical[right].shape;
                let joined=a.joined(b);
                if !joined.fits(limits) {continue;}
                let next_volume=query_group_volume(joined);
                let previous_volume=query_group_volume(a).saturating_add(query_group_volume(b));
                let added_slots=(shape_bucket(joined.rows) as u128*joined.slots as u128).saturating_sub(
                    shape_bucket(a.rows) as u128*a.slots as u128
                        +shape_bucket(b.rows) as u128*b.slots as u128);
                let added_tokens=(shape_bucket(joined.rows) as u128*joined.tokens as u128).saturating_sub(
                    shape_bucket(a.rows) as u128*a.tokens as u128
                        +shape_bucket(b.rows) as u128*b.tokens as u128);
                let candidate=(next_volume>previous_volume,std::cmp::Reverse(previous_volume.saturating_sub(next_volume)),
                    next_volume.saturating_sub(previous_volume),added_slots,added_tokens,left,right);
                if best.is_none_or(|current|candidate<current) {best=Some(candidate);}
            }
        }
        let Some((_,_,_,_,_,left,right))=best else {break;};
        let merged=physical.remove(right);
        let destination=&mut physical[left];
        destination.shape=destination.shape.joined(merged.shape);
        destination.oversized_document|=merged.oversized_document;
        destination.rows.extend(merged.rows);
    }
}

fn query_group_volume(shape:GroupShape)->u128 {
    shape_bucket(shape.rows) as u128*shape.tokens as u128*shape.slots.max(1) as u128
}

/// Compare complete placements, never sacrifice fewer encoder passes for a local padding saving.
fn query_group_cost(groups:&[PhysicalGroup])->(usize,u128,u128,u128) {
    let (volume,queries,tokens)=groups.iter().fold((0u128,0u128,0u128),|(volume,queries,tokens),group| {
        let shape=group.shape;
        let rows=shape_bucket(shape.rows) as u128;
        (volume.saturating_add(query_group_volume(shape)),
            queries.saturating_add(rows*shape.slots as u128),
            tokens.saturating_add(rows*shape.tokens as u128))
    });
    (groups.len(),volume,queries,tokens)
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    fn limits()->MicrobatchLimits {
        MicrobatchLimits {row_tokens:512,row_slots:2048,max_padded_tokens:4096,max_padded_slots:8192,
            length_bucket:32,max_document_tokens:4096}
    }
    fn plan(lengths:&[usize],slots:usize,limits:&MicrobatchLimits)->Vec<PlannedMicrobatch> {
        let queries=vec![slots;lengths.len()];
        let plans=plan_query_microbatches(lengths,&queries,limits).unwrap();
        let mut documents=plans.iter().flat_map(|plan|plan.placement.iter().flatten().copied()).collect::<Vec<_>>();
        documents.sort_unstable();
        assert_eq!(documents,(0..lengths.len()).collect::<Vec<_>>(),"whole logical documents are retained exactly once");
        for plan in &plans {
            let rows=plan.placement.len();
            assert!(rows.is_power_of_two());
            assert!(rows*plan.tokens<=limits.max_padded_tokens,"padded token budget: {plan:?}");
            assert!(rows*plan.slots_per_row<=limits.max_padded_slots,"padded query budget: {plan:?}");
            let documents=plan.placement.iter().flatten().copied().collect::<Vec<_>>();
            let longest=documents.iter().map(|&index|lengths[index]).max().unwrap();
            assert!(documents.len()*longest<=limits.max_padded_tokens,"unpacked token budget: {plan:?}");
            for row in &plan.placement {
                assert!(row.iter().map(|&index|lengths[index]).sum::<usize>()<=plan.tokens);
                assert!(row.iter().map(|&index|queries[index]).sum::<usize>()<=plan.slots_per_row);
            }
        }
        plans
    }

    #[test]
    fn query_reservations_change_encoder_row_placement_cpu() {
        let limits=MicrobatchLimits {row_tokens:64,row_slots:32,max_padded_tokens:64,max_padded_slots:128,
            length_bucket:16,max_document_tokens:64};
        let reserved=plan(&[16,16],32,&limits);
        let tokens_only=plan(&[16,16],0,&limits);
        assert_eq!(reserved[0].placement,vec![vec![0],vec![1]]);
        assert_eq!(tokens_only[0].placement,vec![vec![0,1]]);
    }

    #[test]
    fn short_document_188_replay_uses_budgets_instead_of_eight_document_splits_cpu() {
        let plans=plan(&[44;188],256,&limits());
        assert!(plans.len()<=6,"188 short documents should need at most six physical batches, got {}",plans.len());
        assert!(plans.iter().any(|plan|plan.placement.iter().map(Vec::len).sum::<usize>()>8));
        assert!(plans.iter().all(|plan|plan.placement.iter().map(Vec::len).sum::<usize>()<=32));
        assert_eq!(188usize.div_ceil(8),24,"previous independent eight-document split count");
    }

    #[test]
    fn token_budget_checks_power_of_two_padding_even_when_query_budget_has_room_cpu() {
        let plans=plan(&[600;5],512,&limits());
        assert_eq!(plans.len(),2);
        let tokens=600usize.div_ceil(limits().length_bucket)*limits().length_bucket;
        assert!(plans.iter().any(|plan|plan.placement.len()==4&&plan.tokens==tokens));
        let padded_rows=8;
        assert!(padded_rows*512<=limits().max_padded_slots);
        assert!(padded_rows*tokens>limits().max_padded_tokens);
        let padded=plan(&[600;3],512,&limits());
        assert_eq!(padded.len(),1);assert_eq!(padded[0].placement.len(),4);
        assert_eq!(padded[0].placement.iter().filter(|row|row.is_empty()).count(),1);
    }

    #[test]
    fn token_padding_respects_length_bucket_and_caps_cpu() {
        assert_eq!(plan(&[65],64,&limits())[0].tokens,96);
        let wider=MicrobatchLimits {length_bucket:128,..limits()};
        assert_eq!(plan(&[65],64,&wider)[0].tokens,128);
        let near_budget=MicrobatchLimits {max_padded_tokens:105,..wider};
        assert_eq!(plan(&[103],64,&near_budget)[0].tokens,105);
        let error=plan_query_microbatches(&[106],&[64],&near_budget).unwrap_err();
        assert!(error.contains("106 tokens, exceeding the microbatch token budget 105"));
    }

    #[test]
    fn unpacked_token_budget_applies_within_rows_and_across_rows_cpu() {
        // All three documents fit in one packed encoder row of 1024 tokens.
        // Unpacking it would take 3 × 510, beyond the token budget.
        let packed_row=MicrobatchLimits {row_tokens:1056,max_padded_tokens:1056,..limits()};
        let plans=plan(&[510,257,257],64,&packed_row);
        assert_eq!(plans.len(),2);
        assert!(plans.iter().any(|plan|plan.placement==vec![vec![0,1]]));

        // Two legal packed rows fit B=2, T=768. Together their unpacked rows take 4 × 511.
        let packed_batch=MicrobatchLimits {row_tokens:768,max_padded_tokens:1536,..limits()};
        let plans=plan(&[511,257,257,257],64,&packed_batch);
        assert_eq!(plans.len(),2);
        assert!(plans.iter().all(|plan|plan.placement[0].len()==2));
    }

    #[test]
    fn length_groups_keep_distant_documents_from_padding_each_other_cpu() {
        let plans=plan(&[43,130,44,174,42,140],64,&limits());
        assert_eq!(plans.len(),2);
        assert_eq!(plans[0].placement,vec![vec![3,5,1]]);
        assert_eq!(plans[1].placement,vec![vec![2,0,4]]);
    }

    #[test]
    fn query_budget_splits_short_documents_even_when_token_budget_has_room_cpu() {
        let plans=plan(&[44;33],256,&limits());
        assert_eq!(plans.len(),2);
        assert!(plans.iter().any(|plan|plan.placement.iter().map(Vec::len).sum::<usize>()==32));
        assert!(8*512<=limits().max_padded_tokens);
        assert!(8*2048>limits().max_padded_slots);
    }

    #[test]
    fn native_long_document_keeps_all_tokens_queries_and_fits_both_budgets_cpu() {
        let plans=plan(&[4096],2048,&limits());
        assert_eq!(plans.len(),1);
        assert_eq!(plans[0].placement,vec![vec![0]]);
        assert_eq!((plans[0].tokens,plans[0].slots_per_row),(4096,2048));
        assert!(plans[0].oversized_document,"row target exceptions remain whole documents");
        // Conservative planning estimate, not a measured memory guarantee: the largest
        // native singleton rectangle is 8/3 of the measured B8/T768/Q512 rectangle.
        assert_eq!(plans[0].tokens*plans[0].slots_per_row*3,8*768*512*8);
    }

    #[test]
    fn interaction_ceiling_excludes_two_long_rows_that_fit_a_larger_token_budget_cpu() {
        let native=plan(&[3072,3072],2048,&limits());
        assert_eq!(native.len(),2);
        assert!(native.iter().all(|plan|plan.placement.len()*plan.tokens*plan.slots_per_row<=4096*2048));
        let larger=MicrobatchLimits {max_padded_tokens:6144,..limits()};
        let unsafe_estimate=plan_query_microbatches(&[3072,3072],&[2048,2048],&larger).unwrap();
        assert_eq!(unsafe_estimate.len(),1);
        let shape=&unsafe_estimate[0];
        assert_eq!(shape.placement.len()*shape.tokens*shape.slots_per_row,4*(8*768*512));
    }

    #[test]
    fn serialized_budget_replay_preserves_placement_and_seed_partition_cpu() {
        let lengths=[4096,3073,2048,1537,1024,768,600,513,512,256,128,44,44,44,44];
        let limits=limits();
        let original=plan(&lengths,512,&limits);
        let restored=serde_json::from_slice(&serde_json::to_vec(&limits).unwrap()).unwrap();
        let replay=plan(&lengths,512,&restored);
        assert_eq!(original,replay);
        let seeds=|plans:&[PlannedMicrobatch]|plans.iter().enumerate().map(|(micro,plan)|
            (plan.placement.clone(),super::super::production_loop::seed(20261015,7,micro))).collect::<Vec<_>>();
        assert_eq!(seeds(&original),seeds(&replay));
    }
}
