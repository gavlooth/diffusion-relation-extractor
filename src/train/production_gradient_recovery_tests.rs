//! CPU tests of the single nonfinite-gradient retry (EXP-004): the real `ResumeState` policy methods, a tiny
//! `Linear` model and the production AdamW `ModuleOptimizer` on the ndarray autodiff device.
//!
//! A nonfinite global gradient norm on the first attempt of a batch leaves the weights and the AdamW state exactly
//! as they were and asks for one recomputation of the same batch; the recomputed finite gradients then produce
//! exactly the update a fresh optimizer step from the pre-failure snapshot produces. A second nonfinite attempt on
//! the same batch, a pending failure carried through a resume, or a disabled policy never starts another attempt.

use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use serde_json::{Value, json};

use crate::extract::ExtractionMode;
use crate::train::production_checkpoint::{
    ExcludedNonfiniteBatch, NONFINITE_GRADIENT_RETRY_EXHAUSTED, NonfiniteGradientRecoveryChange, NonfiniteQuantity, ResumeState,
};
use crate::train::production_packing::{MicrobatchLimits, PACKING_POLICY, PlannedMicrobatch};
use crate::train::training_loop::global_gradient_norm;

const LEARNING_RATE: f64 = 1e-2;
const BATCH: &str = "batch-0123";
const OTHER_BATCH: &str = "batch-4567";

fn state(next_step: usize, recorded_options: Value) -> ResumeState {
    ResumeState {
        version: 5,
        next_step,
        total_steps: 100,
        phase1_steps: 10,
        phase1_finished_at: Some(10),
        elapsed_seconds: 1.0,
        consumed_tokens: 4096,
        rng_seed: 77,
        accumulation: 1,
        batch_documents: 2,
        packing: MicrobatchLimits {
            row_tokens: 128,
            row_slots: 64,
            max_padded_tokens: 512,
            max_padded_slots: 128,
            length_bucket: 32,
            max_document_tokens: 4096,
        },
        packing_policy: PACKING_POLICY.into(),
        best_f1: None,
        baseline_best_f1: None,
        selection_phase: None,
        selection_mode: ExtractionMode::ProposedEntities,
        latest_f1: None,
        loader: json!({"rng_state": 5, "committed_byte_offset": 91}),
        validation_identity: "gradient-recovery-cpu".into(),
        validation_per_shard: 1,
        token_budget_schedule: false,
        batch_tokens: 0,
        schedule_changes: vec![],
        recorded_options,
        nonfinite_gradient_retries: 0,
        nonfinite_gradient_failures: 0,
        nonfinite_gradient_batch: None,
        excluded_nonfinite_batches: vec![],
        nonfinite_gradient_recovery_changes: vec![],
    }
}

/// The production optimizer family (decoupled weight decay) on the tiny model.
fn optimizer() -> ModuleOptimizer {
    AdamWConfig::new().with_weight_decay(0.05).init()
}

fn device() -> Device {
    let device = Device::ndarray().autodiff();
    device.seed(4242);
    device
}

fn batch(device: &Device) -> Tensor<2> {
    Tensor::from_floats([[1.0, -2.0, 0.5], [0.25, 3.0, -1.5]], device)
}

/// One attempt of the same batch: same input, same parameters, fresh backward graph.
fn gradients(model: &Linear, input: &Tensor<2>) -> GradientsParams {
    let loss = model.forward(input.clone()).square().mean();
    GradientsParams::from_grads(loss.backward(), model)
}

/// The first attempt's gradients with every weight element turned into NaN.
fn nonfinite_gradients(model: &Linear, input: &Tensor<2>) -> GradientsParams {
    let mut grads = gradients(model, input);
    let weight = grads.remove::<2>(model.weight.id).expect("weight gradient");
    grads.register(model.weight.id, weight.add_scalar(f32::NAN));
    grads
}

fn parameters(model: &Linear) -> Vec<Vec<u32>> {
    let bits = |data: burn::tensor::TensorData| {
        data.try_to_vec_as::<f32>().expect("float parameter").into_iter().map(f32::to_bits).collect()
    };
    let mut values = vec![bits(model.weight.val().into_data())];
    if let Some(bias) = &model.bias {
        values.push(bits(bias.val().into_data()));
    }
    values
}

/// A model that already took one finite step, so the AdamW moments are not empty.
fn trained(device: &Device) -> (Linear, ModuleOptimizer, Tensor<2>) {
    let model = LinearConfig::new(3, 2).init(device);
    let input = batch(device);
    let mut optimizer = optimizer();
    let grads = gradients(&model, &input);
    let model = optimizer.step(LEARNING_RATE, model, grads);
    (model, optimizer, input)
}

#[test]
fn exp004_nonfinite_retry_keeps_weights_and_adam_then_applies_exactly_one_update_cpu() {
    let device = device();
    let (mut model, mut optimizer, input) = trained(&device);
    let mut state = state(12, json!({"retry_nonfinite_gradient_once": true}));
    let weights_before = parameters(&model);
    let adam_before = optimizer.into_bytes().expect("optimizer bytes");
    let snapshot = model.clone();

    // First attempt: nonfinite norm; the policy asks for one retry and no update is applied.
    state.validate_gradient_batch(BATCH, true).expect("a fresh batch may start");
    let grads = nonfinite_gradients(&model, &input);
    assert!(!global_gradient_norm(&model, &grads).is_finite(), "injected NaN must make the norm nonfinite");
    drop(grads);
    assert!(state.record_nonfinite_batch(BATCH, true, NonfiniteQuantity::Gradient).expect("first failure is recorded"), "one retry is allowed");
    assert_eq!((state.nonfinite_gradient_failures, state.nonfinite_gradient_retries), (1, 1));
    let pending = state.nonfinite_gradient_batch.clone().expect("pending failure");
    assert_eq!((pending.step, pending.batch_hash.as_str(), pending.failed_attempts), (12, BATCH, 1));
    assert_eq!(parameters(&model), weights_before, "a nonfinite attempt must not change any weight");
    assert_eq!(optimizer.into_bytes().expect("optimizer bytes"), adam_before, "a nonfinite attempt must not touch AdamW");

    // Only the same batch at the same step may be recomputed.
    let error = state.validate_gradient_batch(OTHER_BATCH, true).unwrap_err();
    assert!(error.starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED), "{error}");
    let mut next_step = state.clone();
    next_step.next_step += 1;
    assert!(next_step.validate_gradient_batch(BATCH, true).is_err(), "the retry must use the failed step");
    state.validate_gradient_batch(BATCH, true).expect("the failed batch may be recomputed once");

    // Retry: fresh finite backward of the same batch, exactly one optimizer update, then the pending state clears.
    let grads = gradients(&model, &input);
    assert!(global_gradient_norm(&model, &grads).is_finite());
    model = optimizer.step(LEARNING_RATE, model, grads);
    state.clear_gradient_batch();
    assert!(state.nonfinite_gradient_batch.is_none());
    assert_eq!((state.nonfinite_gradient_failures, state.nonfinite_gradient_retries), (1, 1), "counters are cumulative");

    // Reference: one step from the pre-failure snapshot with a freshly loaded copy of the pre-failure AdamW state.
    let mut reference_optimizer = optimizer_from(adam_before.clone());
    let reference_grads = gradients(&snapshot, &input);
    let reference = reference_optimizer.step(LEARNING_RATE, snapshot, reference_grads);
    assert_ne!(parameters(&model), weights_before, "the finite retry must update the weights");
    assert_eq!(parameters(&model), parameters(&reference), "the retry is exactly one update");
    assert_eq!(adam_state(&optimizer), adam_state(&reference_optimizer), "AdamW advanced exactly once");
}

fn optimizer_from(bytes: burn::tensor::Bytes) -> ModuleOptimizer {
    optimizer().from_bytes(bytes).expect("optimizer state loads")
}

/// AdamW state as named values: every scalar (step counts, parameter ranks), every parameter path, and every state
/// tensor (moments) by name with its parameter id, dtype, shape and exact element bytes. Container layout (tensor
/// order and alignment padding inside the burnpack buffer) is not part of the state.
#[derive(Debug, PartialEq)]
struct AdamState {
    scalars: std::collections::BTreeMap<String, burn::store::burn_pack::Scalar>,
    paths: std::collections::BTreeMap<String, String>,
    tensors: Vec<(String, Option<u64>, String, Vec<u8>)>,
}

fn adam_state(optimizer: &ModuleOptimizer) -> AdamState {
    let reader = burn::store::burn_pack::Reader::from_bytes(optimizer.into_bytes().expect("optimizer bytes"))
        .expect("optimizer burnpack");
    let scalars = reader.scalars().clone();
    let paths = reader.metadata().clone();
    let mut tensors: Vec<_> = reader
        .into_tensors()
        .expect("optimizer tensors")
        .into_iter()
        .map(|tensor| {
            let (name, dtype, shape, param_id, bytes) = tensor.into_parts().expect("optimizer tensor");
            let layout = format!("{dtype:?} {shape:?}");
            let data = burn::tensor::TensorData::from_bytes(bytes, shape, dtype);
            let length = data.num_elements() * dtype.size();
            (name, param_id, layout, data.as_bytes()[..length].to_vec())
        })
        .collect();
    tensors.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
    assert!(!tensors.is_empty() && !scalars.is_empty(), "AdamW state must hold moments and step counts");
    AdamState { scalars, paths, tensors }
}

#[test]
fn exp004_second_nonfinite_on_same_batch_exhausts_retry_budget_cpu() {
    let device = device();
    let (model, optimizer, input) = trained(&device);
    let mut state = state(30, json!({"retry_nonfinite_gradient_once": true}));
    let weights_before = parameters(&model);
    let adam_before = optimizer.into_bytes().expect("optimizer bytes");

    for attempt in 1..=2u8 {
        state.validate_gradient_batch(BATCH, true).expect("first attempt and its single retry may start");
        let grads = nonfinite_gradients(&model, &input);
        assert!(!global_gradient_norm(&model, &grads).is_finite());
        let retry = state.record_nonfinite_batch(BATCH, true, NonfiniteQuantity::Gradient).expect("failure is recorded before stopping");
        assert_eq!(retry, attempt == 1, "attempt {attempt}");
        assert_eq!(state.nonfinite_gradient_batch.as_ref().map(|pending| pending.failed_attempts), Some(attempt));
    }
    assert_eq!((state.nonfinite_gradient_failures, state.nonfinite_gradient_retries), (2, 1));
    // The exhausted state is kept (so it can be saved with the failure capture) and blocks every further attempt.
    for (hash, enabled) in [(BATCH, true), (OTHER_BATCH, true), (BATCH, false)] {
        let error = state.validate_gradient_batch(hash, enabled).unwrap_err();
        assert!(error.starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED), "{error}");
    }
    let error = state.record_nonfinite_batch(BATCH, true, NonfiniteQuantity::Gradient).unwrap_err();
    assert!(error.starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED), "{error}");
    assert_eq!(state.nonfinite_gradient_failures, 2, "a refused attempt is not another failure");
    assert_eq!(parameters(&model), weights_before);
    assert_eq!(optimizer.into_bytes().expect("optimizer bytes"), adam_before);
}

#[test]
fn exp004_disabled_retry_records_failure_without_retry_cpu() {
    let mut state = state(8, json!({"retry_nonfinite_gradient_once": false}));
    state.validate_gradient_batch(BATCH, false).expect("a fresh batch may start");
    assert!(!state.record_nonfinite_batch(BATCH, false, NonfiniteQuantity::Gradient).expect("failure is recorded"), "no retry when disabled");
    assert_eq!((state.nonfinite_gradient_failures, state.nonfinite_gradient_retries), (1, 0));
    assert!(state.nonfinite_gradient_batch.is_none(), "a disabled policy keeps no pending retry");
}

#[test]
fn exp004_pending_nonfinite_batch_survives_resume_serialization_cpu() {
    let mut state = state(44, json!({"retry_nonfinite_gradient_once": true}));
    assert!(state.record_nonfinite_batch(BATCH, true, NonfiniteQuantity::Gradient).unwrap());
    let json = serde_json::to_value(&state).expect("resume state serializes");
    assert_eq!(json["nonfinite_gradient_batch"], json!({"step": 44, "batch_hash": BATCH, "failed_attempts": 1}));
    // Gradient records retain the original format, whose missing quantity loads as gradient.
    let mut restored: ResumeState = serde_json::from_value(json).expect("old pending resume state deserializes");
    assert_eq!(restored.nonfinite_gradient_batch.as_ref().unwrap().quantity,NonfiniteQuantity::Gradient);
    assert_eq!((restored.nonfinite_gradient_failures, restored.nonfinite_gradient_retries), (1, 1));
    restored.validate_gradient_batch(BATCH, true).expect("the restored pending batch may be recomputed once");
    assert!(restored.validate_gradient_batch(OTHER_BATCH, true).is_err(), "a resume must recompute the same batch");
    assert!(restored.validate_gradient_batch(BATCH, false).is_err(), "disabling the policy cannot drop a pending failure");
    assert!(!restored.record_nonfinite_batch(BATCH, true, NonfiniteQuantity::Objective).unwrap(),
        "an objective failure after a restored gradient failure exhausts the same retry");
    assert_eq!(restored.nonfinite_gradient_batch.as_ref().unwrap().quantity,NonfiniteQuantity::Objective);
    assert_eq!((restored.nonfinite_gradient_failures, restored.nonfinite_gradient_retries), (2, 1));

    // A version-5 resume file written before these fields existed loads with an empty recovery state.
    let mut old = serde_json::to_value(self::state(3, json!({}))).unwrap();
    let object = old.as_object_mut().unwrap();
    for key in ["nonfinite_gradient_retries", "nonfinite_gradient_failures", "nonfinite_gradient_batch",
        "nonfinite_gradient_recovery_changes", "excluded_nonfinite_batches"] {
        object.remove(key);
    }
    let old: ResumeState = serde_json::from_value(old).expect("pre-recovery v5 resume loads");
    assert_eq!((old.nonfinite_gradient_failures, old.nonfinite_gradient_retries), (0, 0));
    assert!(old.nonfinite_gradient_batch.is_none() && old.nonfinite_gradient_recovery_changes.is_empty());
    assert!(old.excluded_nonfinite_batches.is_empty());

    // Unknown fields inside the pending record are refused.
    let mut unknown = serde_json::to_value(&restored).unwrap();
    unknown["nonfinite_gradient_batch"]["extra"] = json!(1);
    assert!(serde_json::from_value::<ResumeState>(unknown).is_err());
}

fn planned(placement: Vec<Vec<usize>>, tokens: usize, slots_per_row: usize) -> PlannedMicrobatch {
    PlannedMicrobatch { placement, tokens, slots_per_row, oversized_document: false }
}

fn identity(plans: &[PlannedMicrobatch], rng_seed: u64, step: usize) -> String {
    super::gradient_diagnostics::plan_identity(&super::gradient_diagnostics::physical_plans(plans, rng_seed, step))
        .expect("plan identity")
}

#[test]
fn exp004_retry_rejects_changed_physical_plans_or_seeds_after_resume_cpu() {
    let (seed, step) = (77, 61);
    let plans = vec![planned(vec![vec![0, 2], vec![1]], 256, 64), planned(vec![vec![3]], 512, 128)];
    let frozen = identity(&plans, seed, step);
    assert_eq!(identity(&plans.clone(), seed, step), frozen, "the same frozen plans and seed give the same identity");

    let mut state = state(step, json!({"retry_nonfinite_gradient_once": true}));
    state.bind_gradient_plans(&frozen).expect("without a pending failure binding is a no-op");
    assert!(state.nonfinite_gradient_batch.is_none());
    assert!(state.record_nonfinite_batch(BATCH, true, NonfiniteQuantity::Gradient).unwrap());
    assert_eq!(state.nonfinite_gradient_batch.as_ref().unwrap().plan_identity, None, "recording does not bind");
    state.bind_gradient_plans(&frozen).expect("the failed attempt binds its plans");

    let json = serde_json::to_value(&state).unwrap();
    assert_eq!(json["nonfinite_gradient_batch"]["plan_identity"], json!(frozen));
    let mut restored: ResumeState = serde_json::from_value(json).unwrap();
    let counts = (restored.nonfinite_gradient_failures, restored.nonfinite_gradient_retries);
    assert_eq!(counts, (1, 1));
    restored.validate_gradient_batch(BATCH, true).expect("the pending batch may be recomputed");
    restored.bind_gradient_plans(&frozen).expect("identical plans and seeds after a resume are accepted");

    let mut moved = plans.clone();
    moved[0].placement = vec![vec![0], vec![1, 2]];
    let mut queries = plans.clone();
    queries[1].slots_per_row = 64;
    let mut tokens = plans.clone();
    tokens[0].tokens = 512;
    let changed = [
        ("placement", identity(&moved, seed, step)),
        ("query axis", identity(&queries, seed, step)),
        ("token axis", identity(&tokens, seed, step)),
        ("seed", identity(&plans, seed + 1, step)),
        ("step seeds", identity(&plans, seed, step + 1)),
        ("dropped microbatch", identity(&plans[..1], seed, step)),
    ];
    for (what, other) in &changed {
        assert_ne!(other, &frozen, "{what} must change the identity");
        let mut attempt = restored.clone();
        let error = attempt.bind_gradient_plans(other).unwrap_err();
        assert!(error.starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED), "{what}: {error}");
        assert_eq!(attempt.nonfinite_gradient_batch.as_ref().unwrap().plan_identity.as_deref(), Some(frozen.as_str()));
        assert_eq!((attempt.nonfinite_gradient_failures, attempt.nonfinite_gradient_retries), counts, "{what}");
    }
}

#[test]
fn exp004_resume_may_enable_retry_only_by_a_flag_only_change_cpu() {
    let options = json!({"steps": 100, "batch_documents": 2, "learning_rate": 2e-4, "retry_nonfinite_gradient_once": false});
    let mut enabled = options.clone();
    enabled["retry_nonfinite_gradient_once"] = json!(true);
    let original = state(57, options.clone());

    // Successful authorization: only the flag and its audit record change.
    let mut resumed = original.clone();
    assert!(resumed.enable_nonfinite_gradient_recovery(&enabled).expect("flag-only enable"));
    assert_eq!(resumed.recorded_options, enabled);
    assert_eq!(resumed.nonfinite_gradient_recovery_changes.len(), 1);
    let NonfiniteGradientRecoveryChange { step, previous_enabled, enabled: now, approval } =
        resumed.nonfinite_gradient_recovery_changes[0].clone();
    assert_eq!((step, previous_enabled, now), (57, false, true));
    assert!(!approval.is_empty());
    let mut expected = serde_json::to_value(&original).unwrap();
    let mut actual = serde_json::to_value(&resumed).unwrap();
    for value in [&mut expected, &mut actual] {
        let object = value.as_object_mut().unwrap();
        object.remove("recorded_options");
        object.remove("nonfinite_gradient_recovery_changes");
    }
    assert_eq!(actual, expected, "learning-rate schedule, loader, counters and every other field stay unchanged");
    // The same options again are not another change.
    assert!(!resumed.enable_nonfinite_gradient_recovery(&enabled).unwrap());
    assert_eq!(resumed.nonfinite_gradient_recovery_changes.len(), 1);

    // Rejected: another option changes together with the flag, the flag is turned off, or it is not a boolean.
    let mut other = enabled.clone();
    other["learning_rate"] = json!(3e-4);
    let mut rejected = original.clone();
    assert!(rejected.enable_nonfinite_gradient_recovery(&other).is_err());
    assert_eq!(rejected.recorded_options, options);
    assert!(rejected.nonfinite_gradient_recovery_changes.is_empty());
    let mut reverse = resumed.clone();
    assert!(reverse.enable_nonfinite_gradient_recovery(&options).is_err(), "the retry cannot be disabled on resume");
    assert_eq!(reverse.recorded_options, enabled);
    let mut malformed = enabled.clone();
    malformed["retry_nonfinite_gradient_once"] = json!("yes");
    assert!(original.clone().enable_nonfinite_gradient_recovery(&malformed).is_err());
}

#[test]
fn exp004_resume_may_disable_checked_diagnostics_only_by_flag_only_change_cpu() {
    let options=serde_json::to_value(crate::train::production_loop::ProductionOptions::default()).unwrap();
    let mut disabled=options.clone();disabled["checked_diagnostics"]=json!(false);
    let mut original=state(57,options.clone());
    original.record_selection(2,0.25);
    original.validation_identity="native-and-checked-identity".into();
    let mut resumed=original.clone();
    assert!(resumed.disable_checked_diagnostics(&disabled).unwrap());
    assert_eq!(resumed.recorded_options,disabled);
    let mut expected=serde_json::to_value(&original).unwrap();
    let mut actual=serde_json::to_value(&resumed).unwrap();
    expected.as_object_mut().unwrap().remove("recorded_options");
    actual.as_object_mut().unwrap().remove("recorded_options");
    assert_eq!(actual,expected,"LR schedule, loader, native cohort identity, selection, counters and every other field stay unchanged");
    assert!(!resumed.disable_checked_diagnostics(&disabled).unwrap(),"the same options are an exact resume");
    let mut explicit=original.clone();explicit.recorded_options["checked_diagnostics"]=json!(true);
    assert!(explicit.disable_checked_diagnostics(&disabled).unwrap());
    for key in ["learning_rate","encoder_learning_rate","selection_mode","checked_root","batch_tokens","retry_nonfinite_gradient_once"] {
        let mut changed=disabled.clone();changed[key]=json!("different");
        let mut rejected=original.clone();
        assert!(rejected.disable_checked_diagnostics(&changed).is_err(),"{key} must remain unchanged");
        assert_eq!(rejected.recorded_options,options);
    }
    assert!(resumed.clone().disable_checked_diagnostics(&options).is_err(),"ordinary resume cannot reenable diagnostics");
    let mut malformed=disabled.clone();malformed["checked_diagnostics"]=json!("false");
    assert!(original.clone().disable_checked_diagnostics(&malformed).is_err());
}

#[test]
fn exp004_resume_extends_evaluation_interval_only_from_50_to_150_without_other_changes_cpu() {
    let mut options=serde_json::to_value(crate::train::production_loop::ProductionOptions::default()).unwrap();
    options["eval_interval"]=json!(50);options["checked_diagnostics"]=json!(false);
    let mut extended=options.clone();extended["eval_interval"]=json!(150);
    let mut original=state(5450,options.clone());original.total_steps=10_000;
    original.record_selection(2,0.25);original.validation_identity="native216-and-checked88".into();
    let mut resumed=original.clone();
    assert!(resumed.extend_evaluation_interval(&extended).unwrap());
    assert_eq!(resumed.recorded_options,extended);
    let mut expected=serde_json::to_value(&original).unwrap();
    let mut actual=serde_json::to_value(&resumed).unwrap();
    expected.as_object_mut().unwrap().remove("recorded_options");
    actual.as_object_mut().unwrap().remove("recorded_options");
    assert_eq!(actual,expected,"weights-independent resume state, LR schedule, loader and native selection remain exact");
    assert!(!resumed.extend_evaluation_interval(&extended).unwrap(),"a subsequent exact resume records no second change");
    let current:crate::train::production_loop::ProductionOptions=serde_json::from_value(resumed.recorded_options.clone()).unwrap();
    assert!(!current.checked_diagnostics);
    let evaluations=(resumed.next_step+1..=5700).filter(|step|step%current.eval_interval==0).collect::<Vec<_>>();
    assert_eq!(evaluations,vec![5550,5700],"cadence uses global steps, not a relative offset from 5450");
    for key in ["learning_rate","encoder_learning_rate","checked_diagnostics","selection_mode","batch_tokens","retry_nonfinite_gradient_once"] {
        let mut changed=extended.clone();changed[key]=json!("different");
        let mut rejected=original.clone();
        assert!(rejected.extend_evaluation_interval(&changed).is_err(),"{key} must remain unchanged");
        assert_eq!(rejected.recorded_options,options);
    }
    for interval in [json!(0),json!(-1),json!(150.5),json!("150"),json!(100)] {
        let mut changed=options.clone();changed["eval_interval"]=interval;
        let mut rejected=original.clone();
        assert!(rejected.extend_evaluation_interval(&changed).is_err());
        assert_eq!(rejected.recorded_options,options);
    }
    assert!(resumed.clone().extend_evaluation_interval(&options).is_err(),"reverse cadence change is not approved");
}

#[test]
fn exp004_excluded_nonfinite_batch_keeps_weights_adam_and_next_loader_batch_cpu() {
    use crate::train::production_data::{Loader, LoaderConfig};
    use crate::train::production_recovery::batch_identity;

    let root=std::env::temp_dir().join(format!("dre-nonfinite-exclusion-{}",std::process::id()));
    let shard=root.join("prepared/klue/en");
    std::fs::create_dir_all(&shard).unwrap();
    let records=(0..40).map(|index|serde_json::to_string(&super::review_regressions::fixture_record("train",index)).unwrap()+"\n")
        .collect::<String>();
    std::fs::write(shard.join("train.jsonl"),records).unwrap();
    let ontology=crate::OntologyConfig::new(vec!["NO_RELATION".into(),"klue:works".into()],"NO_RELATION".into());
    let config=LoaderConfig {prepared_root:root.join("prepared"),checked_root:root.join("checked"),
        tokenizer_config:crate::fixture_tokenizer_config(),max_tokens:4096,documents_per_batch:2,tokens_per_batch:0,
        workers:2,seed:77,warm_start_tokens:0,phase1_consolidation_tokens:1000,phase2_consolidation_tokens:1000,
        allocation_recovery:None};
    let mut reference=Loader::new(config.clone(),&ontology).unwrap();
    let before=reference.snapshot();
    let mut skipped=Loader::restore(config.clone(),&ontology,before.clone()).unwrap();
    // Match the production loop's accumulation: one exclusion covers all logical draws in this step.
    let draw=|loader:&mut Loader| {
        (0..2).flat_map(|_|loader.next_batch(2).unwrap()).collect::<Vec<_>>()
    };
    let reference_batch=draw(&mut reference);
    let skipped_batch=draw(&mut skipped);
    assert_eq!(batch_identity(&reference_batch),batch_identity(&skipped_batch));
    let hash=batch_identity(&skipped_batch);
    let tokens=skipped_batch.iter().map(|example|example.tokenized.len()).sum::<usize>();
    assert!(tokens>0);
    let mut state=state(12,json!({"retry_nonfinite_gradient_once":true}));
    state.accumulation=2;
    state.schedule_changes.push(crate::train::production_checkpoint::ScheduleChange {
        step:10,phase1_finished_at:10,reason:"token LR continuation".into(),checkpoint:"source/latest".into(),
        old_options:json!({}),new_options:json!({}),remaining_tokens:10_000,phase2_steps:100,
        initial_learning_rate:1e-4,
        token_learning_rate:Some(crate::train::production_checkpoint::TokenLearningRateSchedule {
            start_consumed_tokens:0,peak_learning_rate:2e-4,warmup_tokens:1000}),
        continue_learning_rate:false,
    });
    state.loader=serde_json::to_value(before).unwrap();
    let mut reference_state=state.clone();
    reference_state.next_step+=1;
    reference_state.consumed_tokens+=tokens as u64;
    state.excluded_nonfinite_batches.push(ExcludedNonfiniteBatch {step:12,batch_hash:hash.clone(),
        reason:"non-finite gradients repeated after one fresh-process retry".into()});
    // Exercise the serialized exclusion request, just as the watchdog's copied resume is loaded.
    let mut state:ResumeState=serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    let device=device();
    let (model,optimizer,_)=trained(&device);
    let weights_before=parameters(&model);
    let adam_before=adam_state(&optimizer);
    assert!(state.exclude_gradient_batch(&hash,tokens).unwrap(),"the batch is consumed before any forward/backward or update");
    assert_eq!(parameters(&model),weights_before);
    assert_eq!(adam_state(&optimizer),adam_before,"AdamW moments and per-parameter step counters stay exact");
    assert_eq!((state.next_step,state.consumed_tokens),(reference_state.next_step,reference_state.consumed_tokens));
    let schedule=crate::config::OptimizerConfig::new();
    assert_eq!(state.learning_rate(&schedule,state.next_step),reference_state.learning_rate(&schedule,reference_state.next_step));
    assert_eq!(super::seed(state.rng_seed,state.next_step,0),super::seed(reference_state.rng_seed,reference_state.next_step,0));
    assert_eq!(skipped.snapshot(),reference.snapshot(),"loader offsets, buckets, mixture counters and RNG advance normally");

    // Save and restore the post-exclusion loader before drawing the following accumulated batch.
    state.loader=serde_json::to_value(skipped.snapshot()).unwrap();
    drop(skipped);
    let mut resumed=Loader::restore(config,&ontology,serde_json::from_value(state.loader.clone()).unwrap()).unwrap();
    let next_reference=draw(&mut reference);
    let next_resumed=draw(&mut resumed);
    assert!(!next_reference.is_empty());
    assert_eq!(batch_identity(&next_resumed),batch_identity(&next_reference),"the subsequent batch is not redrawn or shifted");
    assert_eq!(resumed.snapshot(),reference.snapshot());
    let unchanged=serde_json::to_value(&state).unwrap();
    assert!(!state.exclude_gradient_batch(&batch_identity(&next_resumed),1).unwrap(),"historical exclusions do not skip later steps");
    assert_eq!(serde_json::to_value(&state).unwrap(),unchanged);
    drop(reference);
    drop(resumed);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn exp004_excluded_nonfinite_batch_mismatch_is_exit78_error_without_consuming_step_cpu() {
    let mut state=state(44,json!({}));
    state.excluded_nonfinite_batches.push(ExcludedNonfiniteBatch {step:44,batch_hash:BATCH.into(),reason:"repeated nonfinite".into()});
    let before=serde_json::to_value(&state).unwrap();
    let error=state.exclude_gradient_batch(OTHER_BATCH,123).unwrap_err();
    assert!(error.starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED),"{error}");
    assert!(error.contains("excluded batch mismatch at step 44"),"{error}");
    assert!(state.validate_gradient_batch(OTHER_BATCH,true).unwrap_err().starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED));
    assert_eq!(serde_json::to_value(&state).unwrap(),before);
}

#[test]
fn exp004_resume_without_nonfinite_exclusions_loads_with_empty_list_cpu() {
    let root=std::env::temp_dir().join(format!("dre-pre-exclusion-resume-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut value=serde_json::to_value(state(44,json!({}))).unwrap();
    value.as_object_mut().unwrap().remove("excluded_nonfinite_batches");
    std::fs::write(root.join("resume.json"),serde_json::to_vec(&value).unwrap()).unwrap();
    let restored=crate::train::production_checkpoint::read_resume(&root).expect("old version-5 resume loads");
    assert!(restored.excluded_nonfinite_batches.is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

std::thread_local! {
    static OBJECTIVE_FAILURES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
}

pub(super) fn injected_objective(examples:&[super::ProductionExample],physical:&PlannedMicrobatch,
    device:&Device)->Option<super::JointObjective> {
    OBJECTIVE_FAILURES.with(|remaining| {
        if remaining.get()==0 {return None;}
        remaining.set(remaining.get()-1);
        let tokens=physical.placement.iter().flatten().map(|&index|examples[index].tokenized.len()).sum();
        let mut objective=super::JointObjective::zero(device,tokens);
        objective.total=Tensor::from_floats([f32::NAN],device);
        Some(objective)
    })
}

fn extractor_parameters(model:&impl burn::module::Module)->std::collections::BTreeMap<u64,String> {
    struct Visitor(std::collections::BTreeMap<u64,String>);
    impl burn::module::ModuleVisitor for Visitor {
        fn visit_float<const D:usize>(&mut self,param:&burn::module::Param<Tensor<D>>) {
            let data=param.val().into_data();
            let values=data.try_to_vec::<f32>().unwrap();
            let bytes=values.iter().flat_map(|value|value.to_bits().to_le_bytes()).collect::<Vec<_>>();
            self.0.insert(param.id.val(),dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes)));
        }
    }
    let mut visitor=Visitor(Default::default());model.visit(&mut visitor);visitor.0
}

#[test]
fn phase2_nonfinite_objective_saves_pre_step_retry_and_excludes_same_batch_cpu() {
    phase2_objective_recovery_case(true);
}

#[test]
fn phase2_nonfinite_objective_without_retry_keeps_weights_and_adam_cpu() {
    phase2_objective_recovery_case(false);
}

fn phase2_objective_recovery_case(retry_enabled:bool) {
    use super::{ProductionOptions,InitializeParameters,production_train_with_device};
    use crate::{OntologyConfig,RelationExtractorConfig,TextConfig};
    use crate::train::checkpoint_bundle::{TokenizerFiles,load_bundle};
    use crate::train::production_checkpoint::{OPTIMIZER_FILE,read_resume,save_production_bundle};
    use crate::train::production_data::Loader;
    use crate::train::production_recovery::batch_identity;

    let root=std::env::temp_dir().join(format!("dre-objective-recovery-{}-{retry_enabled}",std::process::id()));
    let data=root.join("prepared/klue/en");std::fs::create_dir_all(&data).unwrap();
    // Inject the forward result only; exercise the real loader, readback, retry loop and checkpoint writes.
    let record=super::review_regressions::fixture_record;
    std::fs::write(data.join("train.jsonl"),(0..40).map(|id|
        serde_json::to_string(&record("train",id)).unwrap()+"\n").collect::<String>()).unwrap();
    std::fs::write(data.join("validation.jsonl"),serde_json::to_string(&record("validation",100)).unwrap()+"\n").unwrap();
    let options=ProductionOptions {prepared_root:root.join("prepared"),checked_root:root.join("checked"),
        tokenizer:crate::fixture_tokenizer_config(),output:root.join("output"),steps:3,phase1_steps:1,
        batch_documents:1,accumulation:1,workers:1,validation_per_shard:1,row_tokens:256,row_slots:64,
        max_padded_tokens:256,max_padded_slots:64,trial:true,throughput_only:true,
        retry_nonfinite_gradient_once:retry_enabled,..Default::default()};
    let (files,tokenizer)=TokenizerFiles::read(&options.tokenizer).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(
        TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        OntologyConfig::new(vec!["NO_RELATION".into(),"klue:works".into()],"NO_RELATION".into()));
    config.encoder.embedding.embedding_dim=16;
    config.encoder.backbone.lngram.routes=4;config.encoder.backbone.lngram.bits_per_route=4;
    config.encoder.backbone.lngram.memory_dim=8;config.encoder.backbone.swiglu.d_ff=64;
    config.pairs.distance_features=8;
    config.guidance=options.guidance.clone();
    config.train.optimizer.learning_rate=options.learning_rate;config.train.optimizer.warmup_steps=options.warmup_steps;
    let device=device();
    let model=config.init(&device).unwrap();model.visit(&mut InitializeParameters);
    let mut optimizer=optimizer();
    let loss=model.baseline.output.weight.val().square().mean();
    let grads=GradientsParams::from_grads(loss.backward(),&model);
    let model=optimizer.step(LEARNING_RATE,model,grads);
    let weights_before=extractor_parameters(&model);let adam_before=adam_state(&optimizer);
    let mut state=state(2,serde_json::to_value(&options).unwrap());
    state.total_steps=options.steps;state.phase1_steps=options.phase1_steps;state.phase1_finished_at=Some(1);
    assert_eq!(state.phase(),2);
    state.rng_seed=options.seed;state.batch_documents=1;state.packing=options.packing_limits(&config);
    state.validation_identity.clear();state.validation_per_shard=1;
    let mut loader=Loader::new(options.loader_config(),&config.ontology).unwrap();
    state.loader=serde_json::to_value(loader.snapshot()).unwrap();
    let batch=loader.next_batch(2).unwrap();assert_eq!(batch.len(),1);
    let hash=batch_identity(&batch);
    let tokens=batch.iter().map(|example|example.tokenized.len() as u64).sum::<u64>();
    save_production_bundle(&options.output,"latest",&model,&config,&files,&optimizer,&state,None).unwrap();
    drop(loader);drop(model);drop(optimizer);

    OBJECTIVE_FAILURES.with(|remaining|remaining.set(2));
    let result=production_train_with_device(&options,Device::ndarray);
    let failures_left=OBJECTIVE_FAILURES.with(|remaining|remaining.replace(0));
    let error=result.unwrap_err();
    if !retry_enabled {
        assert!(error.starts_with("non-finite joint objective at 2/0"),"{error}");
        assert!(!error.starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED),"{error}");
        assert_eq!(failures_left,1,"disabled recovery must stop after the first failed objective");
        let failed=read_resume(&options.output.join("latest")).unwrap();
        assert_eq!(serde_json::to_value(&failed).unwrap(),serde_json::to_value(&state).unwrap(),
            "disabled recovery must not replace the last committed native resume");
        let loaded=load_bundle(&options.output.join("latest"),&device).unwrap();
        assert_eq!(extractor_parameters(&loaded.model),weights_before);
        let saved_optimizer=super::super::production_import::load_exp004_optimizer(
            &options.output.join("latest").join(OPTIMIZER_FILE),&loaded.model,&config.train.optimizer).unwrap().0;
        assert_eq!(adam_state(&saved_optimizer),adam_before);
        drop(loaded);drop(saved_optimizer);
        let events=std::fs::read_to_string(options.output.join("metrics.jsonl")).unwrap().lines()
            .map(|line|serde_json::from_str::<Value>(line).unwrap()).collect::<Vec<_>>();
        assert!(!events.iter().any(|event|matches!(event["kind"].as_str(),
            Some("nonfinite_gradient_retry"|"nonfinite_gradient_retry_exhausted"))));
        let event=events.iter().find(|event|event["kind"]=="nonfinite_gradient").unwrap();
        assert_eq!(event["quantity"],"objective");
        let snapshot=std::path::Path::new(event["pre_step_checkpoint"].as_str().unwrap());
        let captured=read_resume(snapshot).unwrap();
        assert_eq!(captured.phase(),2);
        assert_eq!((captured.next_step,captured.consumed_tokens),(state.next_step,state.consumed_tokens));
        assert_eq!((captured.nonfinite_gradient_failures,captured.nonfinite_gradient_retries),(1,0));
        assert!(captured.nonfinite_gradient_batch.is_none());
        let captured_bundle=load_bundle(snapshot,&device).unwrap();
        assert_eq!(captured_bundle.manifest.phase,2);
        assert_eq!(extractor_parameters(&captured_bundle.model),weights_before);
        let captured_optimizer=super::super::production_import::load_exp004_optimizer(
            &snapshot.join(OPTIMIZER_FILE),&captured_bundle.model,&config.train.optimizer).unwrap().0;
        assert_eq!(adam_state(&captured_optimizer),adam_before);
        drop(captured_bundle);drop(captured_optimizer);
        std::fs::remove_dir_all(root).unwrap();
        return;
    }
    assert!(error.starts_with(NONFINITE_GRADIENT_RETRY_EXHAUSTED),"{error}");
    assert_eq!(failures_left,0,"the identical batch must be attempted twice in process");
    let mut failed=read_resume(&options.output.join("latest")).unwrap();
    assert_eq!((failed.next_step,failed.consumed_tokens),(state.next_step,state.consumed_tokens));
    let pending=failed.nonfinite_gradient_batch.as_ref().expect("objective failure is pending");
    assert_eq!((pending.step,pending.batch_hash.as_str(),pending.failed_attempts),(2,hash.as_str(),2));
    assert!(pending.plan_identity.is_some(),"physical plans and seeds bind the retry");
    assert_eq!(serde_json::to_value(pending).unwrap()["quantity"],"objective");
    assert_eq!((failed.nonfinite_gradient_failures,failed.nonfinite_gradient_retries),(2,1));
    let loaded=load_bundle(&options.output.join("latest"),&device).unwrap();
    assert_eq!(extractor_parameters(&loaded.model),weights_before,"failed objectives must not update weights");
    let saved_optimizer=super::super::production_import::load_exp004_optimizer(
        &options.output.join("latest").join(OPTIMIZER_FILE),&loaded.model,&config.train.optimizer).unwrap().0;
    assert_eq!(adam_state(&saved_optimizer),adam_before);
    drop(loaded);drop(saved_optimizer);
    let events=std::fs::read_to_string(options.output.join("metrics.jsonl")).unwrap().lines()
        .map(|line|serde_json::from_str::<Value>(line).unwrap()).collect::<Vec<_>>();
    let exhausted=events.iter().find(|event|event["kind"]=="nonfinite_gradient_retry_exhausted").unwrap();
    assert_eq!(exhausted["quantity"],"objective");
    let retry=events.iter().find(|event|event["kind"]=="nonfinite_gradient_retry").unwrap();
    assert_eq!(retry["quantity"],"objective");
    assert_eq!(retry["pending_batch"]["failed_attempts"],1);
    assert_eq!(retry["pending_batch"]["plan_identity"],exhausted["pending_batch"]["plan_identity"]);
    assert_eq!(retry["batch_hash"],exhausted["batch_hash"]);
    let snapshot=std::path::Path::new(exhausted["pre_step_checkpoint"].as_str().unwrap());
    let captured=read_resume(snapshot).unwrap();
    assert_eq!(captured.phase(),2);
    assert_eq!(captured.loader,failed.loader,"the diagnostic and native resume both keep the pre-batch cursor");
    assert_eq!(captured.nonfinite_gradient_batch.as_ref().unwrap().failed_attempts,2);
    let captured_bundle=load_bundle(snapshot,&device).unwrap();
    assert_eq!(captured_bundle.manifest.phase,2);
    assert_eq!(extractor_parameters(&captured_bundle.model),weights_before);
    drop(captured_bundle);

    // The watchdog clears pending state and requests exclusion on the repeat in a fresh process.
    failed.clear_gradient_batch();
    failed.excluded_nonfinite_batches.push(ExcludedNonfiniteBatch {step:2,batch_hash:hash,
        reason:"non-finite objective repeated after fresh-process retry".into()});
    let loaded=load_bundle(&options.output.join("latest"),&device).unwrap();
    let saved_optimizer=super::super::production_import::load_exp004_optimizer(
        &options.output.join("latest").join(OPTIMIZER_FILE),&loaded.model,&config.train.optimizer).unwrap().0;
    save_production_bundle(&options.output,"latest",&loaded.model,&config,&files,&saved_optimizer,&failed,None).unwrap();
    drop(loaded);drop(saved_optimizer);
    OBJECTIVE_FAILURES.with(|remaining|remaining.set(1));
    let result=production_train_with_device(&options,Device::ndarray);
    let failures_left=OBJECTIVE_FAILURES.with(|remaining|remaining.replace(0));
    result.expect("an excluded objective-failure batch is consumed without training");
    assert_eq!(failures_left,1,"exclusion must skip the forward pass, not only the optimizer update");
    let excluded=read_resume(&options.output.join("latest")).unwrap();
    assert_eq!((excluded.next_step,excluded.consumed_tokens),(3,failed.consumed_tokens+tokens));
    let loaded=load_bundle(&options.output.join("latest"),&device).unwrap();
    assert_eq!(extractor_parameters(&loaded.model),weights_before);
    let saved_optimizer=super::super::production_import::load_exp004_optimizer(
        &options.output.join("latest").join(OPTIMIZER_FILE),&loaded.model,&config.train.optimizer).unwrap().0;
    assert_eq!(adam_state(&saved_optimizer),adam_before,"exclusion must preserve moments and Adam step counts");
    drop(loaded);drop(saved_optimizer);std::fs::remove_dir_all(root).unwrap();
}
