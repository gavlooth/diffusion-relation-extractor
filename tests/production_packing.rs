//! CPU-only shape planning regressions; no model, tensor allocation or GPU initialization.
use diffusion_relation_extractor::train::production_packing::{MicrobatchLimits, PlannedMicrobatch, plan_query_microbatches};

fn limits() -> MicrobatchLimits {
    MicrobatchLimits {
        row_tokens: 512, row_slots: 512, max_padded_tokens: 8192, max_padded_slots: 2048,
        length_bucket: 64, max_document_tokens: 4096,
    }
}

#[test]
fn empty_and_invalid_input_have_explicit_non_dropping_behavior() {
    let limits = limits();
    assert!(plan_query_microbatches(&[], &[], &limits).unwrap().is_empty());
    assert!(plan_query_microbatches(&[1], &[], &limits).is_err());
    assert!(plan_query_microbatches(&[0], &[1], &limits).is_err());
    assert!(plan_query_microbatches(&[4097], &[1], &limits).unwrap_err().contains("document 0"));
    for field in 0..6 {
        let mut invalid = limits;
        match field {
            0 => invalid.row_tokens = 0, 1 => invalid.row_slots = 0, 2 => invalid.max_padded_tokens = 0,
            3 => invalid.max_padded_slots = 0, 4 => invalid.length_bucket = 0, _ => invalid.max_document_tokens = 0,
        }
        assert!(plan_query_microbatches(&[1], &[1], &invalid).is_err());
    }
}

#[test]
fn exp004_execution_buckets_count_padding_against_both_physical_budgets() {
    let mut limits=limits();limits.row_tokens=300;limits.row_slots=100;
    limits.max_padded_tokens=1024;limits.max_padded_slots=192;
    let lengths=[257;3];let queries=[65;3];
    let plans=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_eq!(plans.len(),3,"two Q128 rows exceed the padded Q budget even though 65+65 fits");
    let mut seen=Vec::new();
    for plan in &plans {
        assert_eq!(plan.tokens,320);assert_eq!(plan.slots_per_row,128);
        assert!(!plan.oversized_document);
        assert_eq!(plan.placement.len(),1);
        seen.extend(plan.placement.iter().flatten().copied());
    }
    seen.sort_unstable();assert_eq!(seen,vec![0,1,2]);
    assert_eq!(plans,plan_query_microbatches(&lengths,&queries,&limits).unwrap());
}

#[test]
fn exp004_packed_real_query_inventories_survive_execution_padding() {
    let limits=limits();
    let plans=plan_query_microbatches(&[100,100,100],&[17,19,23],&limits).unwrap();
    assert_eq!(plans.len(),1);assert_eq!(plans[0].placement.len(),1);
    assert_eq!(plans[0].tokens,320);assert_eq!(plans[0].slots_per_row,64);
    let indices=&plans[0].placement[0];
    let queries=[17,19,23];
    assert_eq!(indices.iter().map(|&index|queries[index]).sum::<usize>(),59);
    let host=dre_core::DocumentLayout::packed(vec![indices.iter().map(|_|100).collect()],plans[0].tokens);
    let real=vec![indices.iter().map(|&index|queries[index]).collect()];
    let plan=dre_relations::SlotPlan::queries(&host,&real).unwrap().with_slot_padding(64);
    assert_eq!(plan.slot_count(),59);assert_eq!(plan.slots_per_row(),64);
    for (document,&index) in indices.iter().enumerate() {
        assert_eq!(plan.rows()[0].iter().filter(|slot|slot.document==document).count(),queries[index]);
    }
    let empty=plan_query_microbatches(&[100],&[0],&limits).unwrap();
    assert_eq!((empty[0].tokens,empty[0].slots_per_row),(128,0));
}

fn assert_query_inventory(lengths:&[usize],queries:&[usize],limits:&MicrobatchLimits,plans:&[PlannedMicrobatch]) {
    let mut seen=vec![0;lengths.len()];
    for plan in plans {
        assert!(plan.placement.len().is_power_of_two());
        let real_rows=plan.placement.iter().take_while(|row|!row.is_empty()).count();
        assert!(real_rows>0);assert_eq!(plan.placement.len(),real_rows.next_power_of_two());
        assert!(plan.placement[real_rows..].iter().all(Vec::is_empty));
        let mut real_t=0;let mut real_q=0;
        for row in &plan.placement {
            let tokens=row.iter().map(|&index|lengths[index]).sum::<usize>();
            let slots=row.iter().map(|&index|queries[index]).sum::<usize>();
            real_t=real_t.max(tokens);real_q=real_q.max(slots);
            for &index in row {seen[index]+=1;}
        }
        let padded_tokens=(real_t.div_ceil(limits.length_bucket)*limits.length_bucket)
            .min(limits.max_document_tokens.min(limits.max_padded_tokens));
        assert_eq!(plan.tokens,padded_tokens);
        assert_eq!(plan.slots_per_row,dre_relations::query_axis_bucket(real_q));
        assert!(plan.placement.len()<=limits.max_padded_tokens/plan.tokens);
        let documents=plan.placement.iter().flatten().collect::<Vec<_>>();
        let longest=documents.iter().map(|&&index|lengths[index]).max().unwrap();
        assert!(documents.len()<=limits.max_padded_tokens/longest);
        if plan.slots_per_row!=0&&plan.placement.len()>limits.max_padded_slots/plan.slots_per_row {
            assert!(plan.oversized_document);assert_eq!(plan.placement.len(),1);assert_eq!(plan.placement[0].len(),1);
        }
    }
    assert!(seen.iter().all(|&count|count==1));
}

#[test]
fn exp004_cross_shape_regrouping_keeps_dense_smoke_rows_and_isolates_the_short_outlier() {
    // Per-row values reproduce the saved smoke group totals and shape classes, not individual documents.
    let mut first_lengths=vec![506,506,480];first_lengths.extend([477;11]);first_lengths.extend([455,504,469]);
    let mut first_queries=vec![260,258,196,175];first_queries.extend([167;10]);first_queries.extend([81,25,9]);
    let mut second_lengths=vec![502,509,509,509];second_lengths.extend([511;6]);second_lengths.extend([510,510,509,508,512,512,30]);
    let second_queries=vec![1095,711,552,551,458,400,400,400,400,400,400,396,328,264,203,198,65];
    let mut limits=limits();limits.row_slots=2048;limits.max_padded_slots=8192;
    for (lengths,queries,mut shapes,dense_members) in [
        (first_lengths,first_queries,vec![(2,512,512),(16,512,256)],vec![0,1]),
        (second_lengths,second_queries,vec![(1,64,128),(4,512,2048),(16,512,512)],vec![0,1,2,3]),
    ] {
        let plans=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
        assert_query_inventory(&lengths,&queries,&limits,&plans);
        assert_eq!(plans.len(),shapes.len());
        assert!(plans.iter().flat_map(|plan|&plan.placement).all(|row|row.len()<=1));
        let mut actual=plans.iter().map(|plan|(plan.placement.len(),plan.tokens,plan.slots_per_row)).collect::<Vec<_>>();
        actual.sort_unstable();shapes.sort_unstable();assert_eq!(actual,shapes);
        let dense=plans.iter().find(|plan|plan.placement.iter().flatten().any(|&index|index==0)).unwrap();
        let mut members=dense.placement.iter().flatten().copied().collect::<Vec<_>>();
        members.sort_unstable();
        assert_eq!(members,dense_members,"the densest row shares its batch with the next-highest query rows");
        let sparse_rows=plans.iter().filter(|plan|!plan.placement.iter().flatten().any(|&index|index==0))
            .flat_map(|plan|&plan.placement).filter(|row|!row.is_empty()).count();
        assert_eq!(sparse_rows,lengths.len()-dense_members.len(),
            "all remaining rows must stay non-empty before physical batch padding");
        assert_eq!(plans,plan_query_microbatches(&lengths,&queries,&limits).unwrap());
    }
}

#[test]
fn exp004_cross_shape_merges_obey_actual_max_axes_and_keep_physical_exceptions() {
    let lengths=[500,300,200,60,100];let queries=[9000,65,0,2,130];
    let mut limits=limits();limits.row_slots=2048;limits.max_padded_slots=8192;
    let plans=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&plans);
    let exception=plans.iter().find(|plan|plan.placement.iter().flatten().any(|&index|index==0)).unwrap();
    assert_eq!(exception.placement,vec![vec![0]]);assert_eq!(exception.slots_per_row,16384);
}

#[test]
fn exp004_mixed_regrouping_is_complete_and_budget_safe_for_skewed_shapes() {
    let lengths=(0..128).map(|index|index*977%4096+1).collect::<Vec<_>>();
    let queries=(0..128).map(|index|index*index*67%5000).collect::<Vec<_>>();
    for slot_budget in [4096,8192,16384] {
        let mut limits=limits();limits.max_padded_slots=slot_budget;
        let plans=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
        assert_query_inventory(&lengths,&queries,&limits,&plans);
        assert_eq!(plans,plan_query_microbatches(&lengths,&queries,&limits).unwrap());
    }
}

#[test]
fn exp004_padded_batch_rows_are_empty_and_count_against_token_and_query_budgets() {
    let lengths=[300;3];let queries=[65;3];
    let mut limits=limits();limits.row_tokens=300;limits.max_padded_tokens=2048;limits.max_padded_slots=512;
    let plans=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&plans);
    assert_eq!(plans.len(),1);assert_eq!(plans[0].placement.len(),4);
    assert_eq!(plans[0].placement[3],Vec::<usize>::new());
    limits.max_padded_tokens=1152;
    let token_split=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&token_split);
    assert_eq!(token_split.len(),2,"three real rows fit, but four execution rows exceed token budget");
    limits.max_padded_tokens=2048;limits.max_padded_slots=384;
    let query_split=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&query_split);
    assert_eq!(query_split.len(),2,"three real rows fit, but four execution rows exceed query budget");
}


#[test]
fn dense_8896_latent_queries_survive_reduced_physical_budget_cpu() {
    use dre_relations::SlotPlan;
    use std::collections::BTreeSet;

    // Generic planner stress, not recovered documents or the production Q formula:
    // Preserve all 8,896 latent queries while changing physical grouping.
    let lengths=[350;16];
    let queries=[556;16];
    assert_eq!(queries.iter().sum::<usize>(),8896);
    let mut limits=limits();limits.row_slots=2048;limits.max_padded_slots=16_384;
    let original=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&original);
    assert_eq!(original.len(),1);
    assert_eq!((original[0].placement.len(),original[0].tokens,original[0].slots_per_row),(16,384,1024));

    let inventory=|physical:&[PlannedMicrobatch]| {
        let mut result=BTreeSet::new();
        let mut tokens=0;let mut documents=0;
        for batch in physical {
            let layout=dre_core::DocumentLayout::packed(batch.placement.iter().map(|row|
                row.iter().map(|&index|lengths[index]).collect()).collect(),batch.tokens);
            let counts=batch.placement.iter().map(|row|row.iter().map(|&index|queries[index]).collect()).collect::<Vec<_>>();
            let plan=SlotPlan::queries(&layout,&counts).unwrap();
            let axis=dre_relations::query_axis_bucket(plan.slots_per_row());
            assert!(axis<=batch.slots_per_row);
            let plan=plan.with_slot_padding(axis);
            for (row,slots) in plan.rows().iter().enumerate() {
                for slot in slots {
                    let index=batch.placement[row][slot.document];
                    assert_eq!(slot.row,row);
                    assert!(slot.logical_id<queries[index]);
                    assert!(result.insert((index,slot.logical_id)),
                        "a logical document/query must not be duplicated by replanning");
                }
            }
            documents+=layout.document_count();
            tokens+=batch.placement.iter().flatten().map(|&index|lengths[index]).sum::<usize>();
        }
        assert_eq!(documents,16);assert_eq!(tokens,lengths.iter().sum::<usize>());
        assert_eq!(result.len(),8896);
        result
    };
    let before=inventory(&original);
    limits.max_padded_slots=8192;
    let smaller=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&smaller);
    assert_eq!(smaller.len(),2);
    for batch in &smaller {
        assert!(batch.placement.len()*batch.slots_per_row<=8192);
        assert_eq!((batch.placement.len(),batch.tokens,batch.slots_per_row),(8,384,1024));
    }
    assert_eq!(inventory(&smaller),before,"every latent query identity must survive physical replanning");
}
