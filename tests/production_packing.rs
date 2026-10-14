//! CPU-only shape planning regressions; no model, tensor allocation or GPU initialization.
use diffusion_relation_extractor::train::production_packing::{MicrobatchLimits, PlannedMicrobatch, plan_microbatches};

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
