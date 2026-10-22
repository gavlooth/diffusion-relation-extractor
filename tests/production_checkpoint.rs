//! Production checkpoint regressions. GPU test; run alone with timeout600 on the selected backend.
use std::path::PathBuf;

use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use diffusion_relation_extractor::{OntologyConfig, RelationExtractor, RelationExtractorConfig, TextConfig, TokenizerFiles, fixture_tokenizer_config, load_bundle};
use diffusion_relation_extractor::train::production_checkpoint::{OPTIMIZER_FILE, ResumeState, cleanup_incomplete_bundles, read_resume, save_production_bundle};
use diffusion_relation_extractor::train::production_packing::{PACKING_POLICY, MicrobatchLimits};
use dre_core::gpu_device;

fn update(mut optimizer: ModuleOptimizer, model: RelationExtractor) -> (ModuleOptimizer, RelationExtractor) {
    // Exercise real model parameter IDs and FP32 Adam moments without inventing a training corpus.
    let loss = model.baseline.output.weight.val().square().mean();
    let gradients = GradientsParams::from_grads(loss.backward(), &model);
    let model = optimizer.step(2e-4, model, gradients);
    (optimizer, model)
}

#[test]
fn production_optimizer_and_atomic_bundles_resume_exactly() {
    let device = gpu_device().autodiff();
    device.seed(71);
    let (files, tokenizer) = TokenizerFiles::read(&fixture_tokenizer_config()).unwrap();
    let config = RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(), tokenizer.model_sha256_hex(), tokenizer.vocab_size()), OntologyConfig::synthetic());
    let model = config.init(&device).unwrap();
    let optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(0.05).init();
    let (optimizer, model) = update(optimizer, model);
    let root: PathBuf = std::env::temp_dir().join(format!("dre-prod-resume-{}",std::process::id()));
    let mut state = ResumeState {
        version:5,next_step:1,total_steps:4,phase1_steps:0,phase1_finished_at:Some(0),elapsed_seconds:1.0,
        consumed_tokens:128,rng_seed:71,accumulation:1,batch_documents:2,
        packing:MicrobatchLimits {row_tokens:128,row_slots:64,max_padded_tokens:4096,max_padded_slots:1024,length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),
        best_f1:Some(0.1),baseline_best_f1:Some(0.9),selection_phase:Some(2),selection_mode:diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities,
        latest_f1:Some(0.1),loader:serde_json::json!({"rng_state":17,"committed_byte_offset":491}),
        validation_identity:"fixed-checked-and-native".into(),
        validation_per_shard:8,
        token_budget_schedule:false,
        batch_tokens:0,schedule_changes:vec![],recorded_options:serde_json::Value::Null,
        nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,
        nonfinite_gradient_batch:None,nonfinite_gradient_recovery_changes:vec![],
        excluded_nonfinite_batches:vec![],
    };
    save_production_bundle(&root,"latest",&model,&config,&files,&optimizer,&state,None).unwrap();
    save_production_bundle(&root,"best",&model,&config,&files,&optimizer,&state,None).unwrap();
    let loaded = load_bundle(&root.join("latest"),&device).unwrap();
    let selected=load_bundle(&root.join("best"),&device).unwrap();
    assert!(diffusion_relation_extractor::eval::calibration::read_bundle(&root.join("best")).unwrap().is_none());
    assert!(selected.manifest.files.iter().all(|entry|entry.file!=diffusion_relation_extractor::eval::calibration::CALIBRATION_FILE
        &&entry.file!=diffusion_relation_extractor::eval::calibration::REPORT_FILE),
        "ordinary best checkpoints must not invent a fit for the raw Fact head");
    assert_eq!(loaded.model.baseline.output.weight.id,model.baseline.output.weight.id);
    let loaded_state = read_resume(&root.join("latest")).unwrap();
    assert_eq!(serde_json::to_value(&loaded_state).unwrap(),serde_json::to_value(&state).unwrap());
    let loaded_optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(0.05).init();
    let loaded_optimizer = loaded_optimizer.load(root.join("latest").join(OPTIMIZER_FILE)).unwrap();
    let (optimizer, uninterrupted) = update(optimizer,model);
    let (_, resumed) = update(loaded_optimizer,loaded.model);
    let a = uninterrupted.baseline.output.weight.val().into_data().try_to_vec_as::<f32>().unwrap();
    let b = resumed.baseline.output.weight.val().into_data().try_to_vec_as::<f32>().unwrap();
    assert_eq!(a,b,"restored Adam moments must reproduce the next update exactly");
    state.next_step = 2;
    save_production_bundle(&root,"latest",&uninterrupted,&config,&files,&optimizer,&state,None).unwrap();
    assert_eq!(read_resume(&root.join("latest")).unwrap().next_step,2);
    assert_eq!(read_resume(&root.join("best")).unwrap().next_step,1);
    let mut directories = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect::<Vec<_>>();
    directories.sort();
    assert_eq!(directories,["best","latest"]);
    use diffusion_relation_extractor::eval::calibration::{CalibrationExample,CalibrationField,read_bundle};
    let calibration = vec![CalibrationExample {
        split:"validation".into(),native_validation:true,namespace:"synthetic-v1".into(),
        language:"en".into(),script:"Latn".into(),source:"native-test-fixture".into(),
        field:CalibrationField::Relation,probabilities:vec![0.1,0.6,0.1,0.1,0.1],
        gold_labels:vec![1],
    }];
    state.next_step = 3;
    save_production_bundle(&root,"best",&uninterrupted,&config,&files,&optimizer,&state,Some(&calibration)).unwrap();
    assert!(read_bundle(&root.join("best")).unwrap().is_some());
    load_bundle(&root.join("best"),&device).expect("calibration artifacts are covered by atomic bundle checksums");
    let mut invalid = calibration.clone();
    invalid[0].split = "test".into();
    assert!(save_production_bundle(&root,"best",&uninterrupted,&config,&files,&optimizer,&state,Some(&invalid)).is_err());
    assert!(read_bundle(&root.join("best")).unwrap().is_some(),"failed fit must not replace committed best");
    cleanup_incomplete_bundles(&root).unwrap();
    save_production_bundle(&root,"best",&uninterrupted,&config,&files,&optimizer,&state,None).unwrap();
    assert!(read_bundle(&root.join("best")).unwrap().is_none(),"new uncalibrated weights must remove old fits");
    // A checksum mismatch must never silently initialize missing optimizer history.
    std::fs::write(root.join("latest").join(OPTIMIZER_FILE),b"corrupted").unwrap();
    assert!(load_bundle(&root.join("latest"),&device).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn production_token_budget_phase_does_not_follow_estimated_step_boundary() {
    let mut state = ResumeState {
        version:5,next_step:120,total_steps:200,phase1_steps:100,phase1_finished_at:None,
        elapsed_seconds:0.0,consumed_tokens:0,rng_seed:1,accumulation:1,batch_documents:1,
        packing:MicrobatchLimits {row_tokens:512,row_slots:512,max_padded_tokens:8192,max_padded_slots:2048,length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),best_f1:None,baseline_best_f1:None,selection_phase:None,
        selection_mode:diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities,latest_f1:None,
        loader:serde_json::Value::Null,
        validation_identity:String::new(),validation_per_shard:8,token_budget_schedule:true,
        batch_tokens:0,schedule_changes:vec![],recorded_options:serde_json::Value::Null,
        nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,
        nonfinite_gradient_batch:None,nonfinite_gradient_recovery_changes:vec![],
        excluded_nonfinite_batches:vec![],
    };
    assert_eq!(state.phase(),1,"encoder must finish its token-budget consolidation before freezing");
    state.phase1_finished_at = Some(120);
    assert_eq!(state.phase(),1,"a transition checkpoint still contains phase1-only weights");
    state.next_step = 121;
    assert_eq!(state.phase(),2);
    state.token_budget_schedule = false;
    state.phase1_finished_at = None;
    assert_eq!(state.phase(),2,"short marked trials retain their fixed-step schedule");
    assert!(!state.record_selection(1,0.99));
    assert_eq!(state.baseline_best_f1,Some(0.99));
    assert_eq!(state.best_f1,None);
    assert!(state.record_selection(2,0.2));
    assert_eq!(state.selection_phase,Some(2));
    assert!(!state.record_selection(1,1.0));
    assert_eq!(state.best_f1,Some(0.2),"baseline cannot outrank the deployable denoiser");
    assert!(state.record_selection(2,0.3));
    assert_eq!(state.best_f1,Some(0.3));
    state.selection_mode=diffusion_relation_extractor::extract::ExtractionMode::ProvidedEntities;
    let restored:ResumeState=serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(restored.selection_mode,state.selection_mode);
    assert_eq!(restored.selection_phase,Some(2));
    assert_eq!(restored.best_f1,Some(0.3));
    assert_eq!(restored.baseline_best_f1,Some(1.0));
}

#[test]
fn extraction_refuses_non_deployable_bundles_before_device_initialization() {
    use diffusion_relation_extractor::train::checkpoint_bundle::{BundleManifest,BUNDLE_FORMAT,MANIFEST_FILE};
    let root=std::env::temp_dir().join(format!("dre-nondeployable-cpu-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    for phase in [0,1] {
        let manifest=BundleManifest {format:BUNDLE_FORMAT.into(),phase,optimizer_steps:7,
            relation_prior:"uniform".into(),ablation_switches:Default::default(),files:vec![]};
        std::fs::write(root.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
        let error=diffusion_relation_extractor::Extractor::from_bundle(&root).unwrap_err().to_string();
        assert!(error.contains("non-deployable") && error.contains("train phase 2"));
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn exp004_normal_resume_rejects_old_packing_and_restores_current_policy_exactly() {
    let root=std::env::temp_dir().join(format!("dre-exp004-packing-resume-cpu-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut value=serde_json::json!({
        "version":5,"next_step":5250,"total_steps":6000,"phase1_steps":1489,"phase1_finished_at":1489,
        "elapsed_seconds":100000.0,"consumed_tokens":69428850u64,"rng_seed":20261015u64,
        "accumulation":1,"batch_documents":128,
        "packing":{"row_tokens":512,"row_slots":2048,"max_padded_tokens":8192,"max_padded_slots":8192,
            "length_bucket":32,"max_document_tokens":4096},
        "packing_policy":"token_candidate_rows_v2","best_f1":0.4,"baseline_best_f1":0.1,
        "selection_phase":2,"selection_mode":"proposed_entities","latest_f1":0.3,
        "loader":{"source_position":"unchanged"},"validation_identity":"native216",
        "validation_per_shard":216,"token_budget_schedule":true,"batch_tokens":8192,
        "schedule_changes":[],"recorded_options":{"source":"immutable5250"}
    });
    let path=root.join(diffusion_relation_extractor::train::production_checkpoint::RESUME_FILE);
    for policy in ["token_candidate_rows_v2","token_candidate_rows_v3","token_candidate_rows_v4"] {
        value["packing_policy"]=policy.into();
        std::fs::write(&path,serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(read_resume(&root).unwrap_err().to_string().contains("physical planning/RNG policy"));
    }
    assert_eq!(PACKING_POLICY,"token_candidate_rows_v5");
    value["packing_policy"]=PACKING_POLICY.into();
    std::fs::write(&path,serde_json::to_vec(&value).unwrap()).unwrap();
    let restored=read_resume(&root).unwrap();
    assert_eq!(restored.nonfinite_gradient_retries,0);
    assert_eq!(restored.nonfinite_gradient_failures,0);
    assert!(restored.nonfinite_gradient_batch.is_none());
    assert!(restored.nonfinite_gradient_recovery_changes.is_empty());
    assert!(restored.excluded_nonfinite_batches.is_empty());
    value["nonfinite_gradient_retries"]=0.into();
    value["nonfinite_gradient_failures"]=0.into();
    value["nonfinite_gradient_batch"]=serde_json::Value::Null;
    value["nonfinite_gradient_recovery_changes"]=serde_json::json!([]);
    value["excluded_nonfinite_batches"]=serde_json::json!([]);
    assert_eq!(serde_json::to_value(&restored).unwrap(),value);
    value["nonfinite_gradient_retries"]=1.into();
    value["nonfinite_gradient_failures"]=1.into();
    std::fs::write(&path,serde_json::to_vec(&value).unwrap()).unwrap();
    let restored=read_resume(&root).unwrap();
    assert_eq!(restored.nonfinite_gradient_retries,1);
    assert_eq!(restored.nonfinite_gradient_failures,1);
    assert_eq!(serde_json::to_value(restored).unwrap(),value);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn exp004_first_zero_proposed_f1_selects_best_without_baseline_or_calibration_gate_cpu() {
    let mut state=ResumeState {
        version:5,next_step:5251,total_steps:6000,phase1_steps:1489,phase1_finished_at:Some(1489),
        elapsed_seconds:0.0,consumed_tokens:0,rng_seed:1,accumulation:1,batch_documents:1,
        packing:MicrobatchLimits {row_tokens:512,row_slots:2048,max_padded_tokens:8192,max_padded_slots:16384,length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),best_f1:None,baseline_best_f1:Some(0.99),selection_phase:None,
        selection_mode:diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities,latest_f1:None,
        loader:serde_json::Value::Null,validation_identity:"native216".into(),validation_per_shard:216,
        token_budget_schedule:true,batch_tokens:8192,schedule_changes:vec![],recorded_options:serde_json::Value::Null,
        nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,
        nonfinite_gradient_batch:None,nonfinite_gradient_recovery_changes:vec![],
        excluded_nonfinite_batches:vec![],
    };
    assert!(state.record_selection(2,0.0),"the first strict proposed-mode result writes best even at zero F1");
    assert_eq!(state.best_f1,Some(0.0));assert_eq!(state.selection_phase,Some(2));
    assert_eq!(state.selection_mode,diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities);
    assert!(!state.record_selection(2,0.0),"an equal result is not a new best");
    assert!(state.record_selection(2,0.01));assert_eq!(state.best_f1,Some(0.01));
    assert_eq!(state.baseline_best_f1,Some(0.99),"phase-1 quality never gates a deployable best");
}
