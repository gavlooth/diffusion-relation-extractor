use diffusion_relation_extractor::extract::ExtractionMode;
use diffusion_relation_extractor::train::production_checkpoint::ResumeState;
use diffusion_relation_extractor::train::production_packing::{MicrobatchLimits, PACKING_POLICY};

pub fn resume_state() -> ResumeState {
    ResumeState {
        version: 5,
        next_step: 0,
        total_steps: 200,
        phase1_steps: 100,
        phase1_finished_at: None,
        elapsed_seconds: 0.0,
        consumed_tokens: 0,
        rng_seed: 1,
        accumulation: 1,
        batch_documents: 1,
        packing: MicrobatchLimits {
            row_tokens: 512, row_slots: 512, max_padded_tokens: 8192,
            max_padded_slots: 2048, length_bucket: 32, max_document_tokens: 4096,
        },
        packing_policy: PACKING_POLICY.into(),
        best_f1: None,
        baseline_best_f1: None,
        selection_phase: None,
        selection_mode: ExtractionMode::ProposedEntities,
        latest_f1: None,
        loader: serde_json::Value::Null,
        validation_identity: String::new(),
        validation_per_shard: 8,
        token_budget_schedule: true,
        batch_tokens: 0,
        schedule_changes: vec![],
        recorded_options: serde_json::Value::Null,
        nonfinite_gradient_retries: 0,
        nonfinite_gradient_failures: 0,
        nonfinite_gradient_batch: None,
        nonfinite_gradient_recovery_changes: vec![],
        excluded_nonfinite_batches: vec![],
        indefinite_continuation:None,
    }
}
