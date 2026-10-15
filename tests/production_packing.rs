//! CPU-only shape planning regressions; no model, tensor allocation or GPU initialization.
use diffusion_relation_extractor::train::production_packing::{MicrobatchLimits, PlannedMicrobatch, plan_microbatches, plan_query_microbatches};

fn limits() -> MicrobatchLimits {
    MicrobatchLimits {
        row_tokens: 512, row_slots: 512, max_padded_tokens: 8192, max_padded_slots: 2048,
        length_bucket: 64, max_document_tokens: 4096,
    }
}

#[test]
fn physical_limits_round_trip_without_changing_the_plan() {
    let original = limits();
    let restored: MicrobatchLimits = serde_json::from_slice(&serde_json::to_vec(&original).unwrap()).unwrap();
    assert_eq!(restored, original);
    assert_eq!(
        plan_microbatches(&[300, 200, 200], &[400, 200, 100], &original).unwrap(),
        plan_microbatches(&[300, 200, 200], &[400, 200, 100], &restored).unwrap(),
    );
}

fn assert_complete(lengths: &[usize], candidates: &[usize], limits: &MicrobatchLimits, plans: &[PlannedMicrobatch]) {
    let mut seen = vec![0; lengths.len()];
    for plan in plans {
        assert!(!plan.placement.is_empty());
        let mut longest = 0;
        let mut largest = 0;
        let mut oversized_row = false;
        for row in &plan.placement {
            assert!(!row.is_empty());
            let mut tokens = 0;
            let mut slots = 0;
            for &index in row {
                assert!(index < lengths.len());
                seen[index] += 1;
                tokens += lengths[index]; slots += candidates[index];
            }
            longest = longest.max(tokens); largest = largest.max(slots);
            if tokens > limits.row_tokens || slots > limits.row_slots {
                oversized_row = true;
                assert_eq!(row.len(), 1, "row-target exceptions must keep their document whole");
            }
        }
        assert!(plan.tokens >= longest && plan.tokens <= limits.max_document_tokens);
        assert_eq!(plan.slots_per_row, largest);
        let physical_exception = plan.tokens > limits.max_padded_tokens || plan.slots_per_row > limits.max_padded_slots;
        assert_eq!(plan.oversized_document, oversized_row || physical_exception);
        if physical_exception {
            assert_eq!(plan.placement.len(), 1);
            assert_eq!(plan.placement[0].len(), 1);
        } else {
            assert!(plan.placement.len() <= limits.max_padded_tokens / plan.tokens);
            assert!(plan.slots_per_row == 0 || plan.placement.len() <= limits.max_padded_slots / plan.slots_per_row);
        }
    }
    assert!(seen.iter().all(|&count| count == 1), "every original document must occur exactly once: {seen:?}");
}

#[test]
fn first_fit_respects_both_row_resources_and_original_indices() {
    let lengths = [300, 200, 200]; let candidates = [400, 200, 100];
    let limits = limits();
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert!(plans.iter().flat_map(|plan| &plan.placement).any(|row| row == &[0, 2]));
    assert!(plans.iter().flat_map(|plan| &plan.placement).any(|row| row == &[1]));
    assert_eq!(plans, plan_microbatches(&lengths, &candidates, &limits).unwrap());
}

#[test]
fn padded_token_and_slot_caps_independently_bound_physical_batch_rows() {
    let lengths = [512; 5]; let candidates = [400; 5];
    let mut limits = limits(); limits.max_padded_tokens = 1024; limits.max_padded_slots = 2048;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.iter().map(|plan| plan.placement.len()).collect::<Vec<_>>(), [2, 2, 1]);
    limits.max_padded_tokens = 8192; limits.max_padded_slots = 1000;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.iter().map(|plan| plan.placement.len()).collect::<Vec<_>>(), [2, 2, 1]);
}

#[test]
fn physical_token_cap_counts_padding_not_only_real_document_tokens() {
    let lengths = [300; 4]; let candidates = [60; 4];
    let mut limits = limits(); limits.row_tokens = 300; limits.max_padded_tokens = 1000;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.iter().map(|plan| (plan.placement.len(), plan.tokens)).collect::<Vec<_>>(), [(3, 320), (1, 320)]);
}

#[test]
fn skewed_candidate_axis_does_not_pad_many_sparse_rows_to_dense_m() {
    let lengths = [300; 4]; let candidates = [256, 1, 1, 1];
    let limits = limits();
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    let dense = plans.iter().find(|plan| plan.slots_per_row == 256).unwrap();
    assert_eq!(dense.placement, vec![vec![0]]);
    let sparse = plans.iter().find(|plan| plan.slots_per_row == 1).unwrap();
    assert_eq!(sparse.placement.len(), 3);
}

#[test]
fn dissimilar_token_shapes_do_not_share_wasteful_physical_padding() {
    let lengths = [500, 100]; let candidates = [256, 256]; let limits = limits();
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.len(), 2);
    assert!(plans.iter().any(|plan| plan.tokens == 128));
    assert!(plans.iter().any(|plan| plan.tokens == 512));
}

#[test]
fn row_target_exceptions_keep_whole_rows_and_physical_exceptions_stay_isolated() {
    let lengths = [1500, 100, 100, 64]; let candidates = [10, 10, 10, 3000]; let limits = limits();
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.iter().filter(|plan| plan.oversized_document).count(), 2);
    let dense = plans.iter().find(|plan| plan.placement == vec![vec![3]]).unwrap();
    assert_eq!(dense.slots_per_row, 3000);
    let long = plans.iter().find(|plan| plan.placement == vec![vec![0]]).unwrap();
    assert_eq!(long.tokens, 1536);
}

#[test]
fn a_single_document_over_physical_budgets_is_flagged_not_discarded() {
    let mut limits = limits(); limits.max_padded_tokens = 256; limits.max_padded_slots = 128;
    let lengths = [500, 100]; let candidates = [10, 200];
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert!(plans.iter().all(|plan| plan.oversized_document));
}

#[test]
fn zero_candidate_documents_use_exact_zero_m_and_token_limited_rows() {
    let lengths = [256; 4]; let candidates = [0; 4];
    let mut limits = limits(); limits.max_padded_tokens = 1024;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].placement.len(), 2);
    assert_eq!(plans[0].slots_per_row, 0);
}

#[test]
fn padding_clamps_to_encoder_capacity_without_truncating_a_valid_document() {
    let lengths = [4090]; let candidates = [4]; let mut limits = limits(); limits.length_bucket = 100;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans[0].tokens, 4096);
}

#[test]
fn slot_cap_arithmetic_does_not_overflow_for_native_candidate_counts() {
    let lengths = [1, 1]; let candidates = [usize::MAX, usize::MAX];
    let limits = MicrobatchLimits { row_tokens: 1, row_slots: usize::MAX, max_padded_tokens: 2, max_padded_slots: usize::MAX, length_bucket: 1, max_document_tokens: 1 };
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.len(), 2);
    assert!(plans.iter().all(|plan| !plan.oversized_document));
}

#[test]
fn mixed_shapes_are_complete_deterministic_and_physically_bounded() {
    let lengths: Vec<_> = (0..128).map(|index| (index * 977 % 4096) + 1).collect();
    let candidates: Vec<_> = (0..128).map(|index| index * index * 67 % 5000).collect();
    let limits = limits();
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans, plan_microbatches(&lengths, &candidates, &limits).unwrap());
}

#[test]
fn empty_and_invalid_input_have_explicit_non_dropping_behavior() {
    let limits = limits();
    assert!(plan_microbatches(&[], &[], &limits).unwrap().is_empty());
    assert!(plan_microbatches(&[1], &[], &limits).is_err());
    assert!(plan_microbatches(&[0], &[1], &limits).is_err());
    assert!(plan_microbatches(&[4097], &[1], &limits).unwrap_err().contains("document 0"));
    for field in 0..6 {
        let mut invalid = limits;
        match field {
            0 => invalid.row_tokens = 0, 1 => invalid.row_slots = 0, 2 => invalid.max_padded_tokens = 0,
            3 => invalid.max_padded_slots = 0, 4 => invalid.length_bucket = 0, _ => invalid.max_document_tokens = 0,
        }
        assert!(plan_microbatches(&[1], &[1], &invalid).is_err());
    }
}

#[test]
fn many_long_sparse_rows_share_physical_batches_instead_of_serializing_every_document() {
    let lengths: Vec<_> = (0..33).map(|index| 544 + (index % 6) * 32).collect();
    let candidates: Vec<_> = (0..33).map(|index| 1 + index % 19).collect();
    let mut limits = limits(); limits.max_padded_tokens = 16384; limits.max_padded_slots = 8192;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.len(), 6, "similar long rows should share a plan within each slot shape bucket");
    assert!(plans.iter().all(|plan| plan.placement.len() > 1 && plan.oversized_document));
    assert!(plans.iter().flat_map(|plan| &plan.placement).all(|row| row.len() == 1));
}

#[test]
fn above_row_slot_targets_share_physical_batches_up_to_padded_slot_budget() {
    let lengths = [64; 20]; let candidates = [600; 20];
    let mut limits = limits(); limits.max_padded_tokens = 16384; limits.max_padded_slots = 8192;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.iter().map(|plan| plan.placement.len()).collect::<Vec<_>>(), [13, 7]);
    assert!(plans.iter().all(|plan| plan.slots_per_row == 600 && plan.oversized_document));
}

#[test]
fn matching_normal_and_row_target_exception_rows_can_share_a_physical_batch() {
    let lengths = [320, 300]; let candidates = [10, 10];
    let mut limits = limits(); limits.row_tokens = 300;
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    assert_complete(&lengths, &candidates, &limits, &plans);
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].placement.len(), 2);
    assert!(plans[0].oversized_document);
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
        assert_eq!(plan.tokens,512);assert_eq!(plan.slots_per_row,128);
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
    assert_eq!(plans[0].tokens,512);assert_eq!(plans[0].slots_per_row,64);
    let indices=&plans[0].placement[0];
    let queries=[17,19,23];
    assert_eq!(indices.iter().map(|&index|queries[index]).sum::<usize>(),59);
    let host=dre_core::DocumentLayout::packed(vec![indices.iter().map(|_|100).collect()],512);
    let real=vec![indices.iter().map(|&index|queries[index]).collect()];
    let plan=dre_relations::SlotPlan::queries(&host,&real).unwrap().with_slot_padding(64);
    assert_eq!(plan.slot_count(),59);assert_eq!(plan.slots_per_row(),64);
    for (document,&index) in indices.iter().enumerate() {
        assert_eq!(plan.rows()[0].iter().filter(|slot|slot.document==document).count(),queries[index]);
    }
    let empty=plan_query_microbatches(&[100],&[0],&limits).unwrap();
    assert_eq!((empty[0].tokens,empty[0].slots_per_row),(256,0));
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
        assert_eq!(plan.tokens,real_t.div_ceil(256)*256);
        assert_eq!(plan.slots_per_row,dre_relations::query_axis_bucket(real_q));
        let fits=plan.placement.len()<=limits.max_padded_tokens/plan.tokens
            &&(plan.slots_per_row==0||plan.placement.len()<=limits.max_padded_slots/plan.slots_per_row);
        if !fits {
            assert!(plan.oversized_document);assert_eq!(plan.placement.len(),1);assert_eq!(plan.placement[0].len(),1);
        }
    }
    assert!(seen.iter().all(|&count|count==1));
}

#[test]
fn exp004_cross_shape_regrouping_reaches_two_smoke_class_batches_without_query_loss() {
    // Per-row values reproduce the saved smoke group totals and shape classes, not individual documents.
    let mut first_lengths=vec![506,506,480];first_lengths.extend([477;11]);first_lengths.extend([455,504,469]);
    let mut first_queries=vec![260,258,196,175];first_queries.extend([167;10]);first_queries.extend([81,25,9]);
    let mut second_lengths=vec![502,509,509,509];second_lengths.extend([511;6]);second_lengths.extend([510,510,509,508,512,512,30]);
    let second_queries=vec![1095,711,552,551,458,400,400,400,400,400,400,396,328,264,203,198,65];
    let mut limits=limits();limits.row_slots=2048;limits.max_padded_slots=8192;
    for (lengths,queries,tokens,slots,mut shapes) in [
        (first_lengths,first_queries,8167,2674,vec![(2,512,512),(16,512,256)]),
        (second_lengths,second_queries,8186,7221,vec![(4,512,2048),(16,512,512)]),
    ] {
        assert_eq!(lengths.iter().sum::<usize>(),tokens);assert_eq!(queries.iter().sum::<usize>(),slots);
        let plans=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
        assert_query_inventory(&lengths,&queries,&limits,&plans);
        assert_eq!(plans.len(),2);
        assert!(plans.iter().flat_map(|plan|&plan.placement).all(|row|row.len()<=1));
        let mut actual=plans.iter().map(|plan|(plan.placement.len(),plan.tokens,plan.slots_per_row)).collect::<Vec<_>>();
        actual.sort_unstable();shapes.sort_unstable();assert_eq!(actual,shapes);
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
    let phase1=plan_microbatches(&[300;4],&[256,1,1,1],&limits).unwrap();
    assert_eq!(phase1.len(),2,"phase 1 retains separate query shape classes");
    assert!(phase1.iter().any(|plan|plan.slots_per_row==256&&plan.placement==vec![vec![0]]));
    assert!(phase1.iter().any(|plan|plan.slots_per_row==1&&plan.placement.len()==3));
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
    limits.max_padded_tokens=1536;
    let token_split=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&token_split);
    assert_eq!(token_split.len(),2,"three real rows fit, but four execution rows exceed token budget");
    limits.max_padded_tokens=2048;limits.max_padded_slots=384;
    let query_split=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&query_split);
    assert_eq!(query_split.len(),2,"three real rows fit, but four execution rows exceed query budget");
}

#[test]
fn exp004_batch_bucket_regrouping_does_not_strand_the_densest_row() {
    let mut lengths=vec![512;16];lengths.push(30);
    let mut queries=vec![1095,711,552,551];queries.extend([400;10]);queries.extend([203,198,65]);
    let mut limits=limits();limits.row_slots=2048;limits.max_padded_slots=8192;
    let plans=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&plans);
    assert_eq!(plans.len(),2,"a cheap low-query merge must not strand the dense row in a third encoder pass");
    let dense=plans.iter().find(|plan|plan.placement.iter().flatten().any(|&index|index==0)).unwrap();
    assert_eq!((dense.placement.len(),dense.tokens,dense.slots_per_row),(4,512,2048));
    let mut members=dense.placement.iter().flatten().copied().collect::<Vec<_>>();members.sort_unstable();
    assert_eq!(members,vec![0,1,2,3],"descending placement reserves the dense group for the three next-highest query rows");
    let rest=plans.iter().find(|plan|!plan.placement.iter().flatten().any(|&index|index==0)).unwrap();
    assert_eq!((rest.placement.len(),rest.tokens,rest.slots_per_row),(16,512,512));
    assert_eq!(rest.placement.iter().filter(|row|!row.is_empty()).count(),13);
    assert_eq!(plans,plan_query_microbatches(&lengths,&queries,&limits).unwrap());
}

#[test]
fn exp004_dense_8896_provided_queries_survive_the_reduced_physical_budget_cpu() {
    use dre_relations::{Candidates,DocumentEntities,Entity,GoldRelation,RelationTargets,SlotPlan,TokenSpan};
    use std::collections::BTreeMap;

    // Synthetic shape regression, not recovered source documents: match the observed
    // 8,896-query B16/T512/Q1024 case without inventing its unavailable per-document counts.
    let lengths=[350;16];
    let queries=[556;16];
    assert_eq!(queries.iter().sum::<usize>(),8896);
    let candidates=(0..25).flat_map(|subject|(0..25).filter(move |&object|subject!=object)
        .map(move |object|(subject,object))).take(556).collect::<Vec<_>>();
    let entities=DocumentEntities {entities:(0..25).map(|index|
        Entity::provided(vec![TokenSpan::new(index,index+1)])).collect()};
    let mut limits=limits();limits.row_slots=2048;limits.max_padded_slots=16_384;
    let original=plan_query_microbatches(&lengths,&queries,&limits).unwrap();
    assert_query_inventory(&lengths,&queries,&limits,&original);
    assert_eq!(original.len(),1);
    assert_eq!((original[0].placement.len(),original[0].tokens,original[0].slots_per_row),(16,512,1024));

    let inventory=|physical:&[PlannedMicrobatch]| {
        let mut result=BTreeMap::new();
        let mut tokens=0;let mut documents=0;
        for batch in physical {
            let layout=dre_core::DocumentLayout::packed(batch.placement.iter().map(|row|
                row.iter().map(|&index|lengths[index]).collect()).collect(),batch.tokens);
            let given=batch.placement.iter().map(|row|row.iter().map(|_|entities.clone()).collect()).collect::<Vec<_>>();
            let pairs=batch.placement.iter().map(|row|row.iter().map(|_|candidates.clone()).collect()).collect::<Vec<_>>();
            let plan=SlotPlan::new(&layout,&given,&Candidates::Supplied(pairs)).unwrap();
            let axis=dre_relations::query_axis_bucket(plan.slots_per_row());
            assert!(axis<=batch.slots_per_row);
            let plan=plan.with_slot_padding(axis);
            let mut gold=Vec::with_capacity(plan.slot_count());
            for (row,indices) in batch.placement.iter().enumerate() {
                for document in 0..indices.len() {
                    for &(subject,object) in &candidates {
                        gold.push(GoldRelation {row,document,subject,object,label:1,
                            evidence:Some(TokenSpan::new(subject,subject+1))});
                    }
                }
            }
            let targets=RelationTargets::new(&plan,&gold,3,0,0.25).unwrap();
            for (row,slots) in plan.rows().iter().enumerate() {
                for (query,slot) in slots.iter().enumerate() {
                    let index=batch.placement[row][slot.document];
                    let flat=row*plan.slots_per_row()+query;
                    let previous=result.insert((index,slot.subject,slot.object),
                        (targets.labels(flat).to_vec(),targets.evidence_spans(flat).to_vec(),
                            targets.relation_weight(flat),targets.evidence_weight(flat)));
                    assert!(previous.is_none(),"a document/query must not be duplicated by replanning");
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
        assert_eq!((batch.placement.len(),batch.tokens,batch.slots_per_row),(8,512,1024));
    }
    assert_eq!(inventory(&smaller),before,"every provided query, gold label, evidence and loss weight must survive");
}
