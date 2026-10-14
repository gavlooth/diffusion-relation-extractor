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
        version:4,next_step:1,total_steps:4,phase1_steps:0,phase1_finished_at:Some(0),elapsed_seconds:1.0,
        consumed_tokens:128,rng_seed:71,accumulation:1,batch_documents:2,
        packing:MicrobatchLimits {row_tokens:128,row_slots:64,max_padded_tokens:4096,max_padded_slots:1024,length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),
        best_f1:Some(0.1),baseline_best_f1:Some(0.9),selection_phase:Some(2),selection_mode:diffusion_relation_extractor::extract::ExtractionMode::MaskedPointer,
        latest_f1:Some(0.1),loader:serde_json::json!({"rng_state":17,"committed_byte_offset":491}),
        self_conditioning:dre_relations::SelfConditioningSchedule::new(config.train.self_conditioning.clone()),validation_identity:"fixed-checked-and-native".into(),
        validation_per_shard:8,
        token_budget_schedule:false,
    };
    save_production_bundle(&root,"latest",&model,&config,&files,&optimizer,&state,None).unwrap();
    save_production_bundle(&root,"best",&model,&config,&files,&optimizer,&state,None).unwrap();
    let loaded = load_bundle(&root.join("latest"),&device).unwrap();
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
        gold_labels:vec![1],mention_confidence:None,no_relation:Some(0),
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
fn persisted_conditioning_covers_every_schedule_policy() {
    use dre_relations::{SelfConditioningConfig,SelfConditioningSchedule};
    for wait in [true,false] { for ramp in [0,4] {
        let config=SelfConditioningConfig::new().with_window(2).with_ramp_steps(ramp)
            .with_initial_fraction(0.25).with_final_fraction(0.75).with_wait_for_plateau(wait);
        let mut reference=SelfConditioningSchedule::new(config.clone());
        let mut persisted=SelfConditioningSchedule::new(config);
        assert_eq!(persisted.fraction(),if !wait && ramp==0 {0.75} else {0.25});
        for loss in [4.0,3.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0] {
            reference.record_loss(loss);persisted.record_loss(loss);
            // Includes serialization before convergence and in the middle of the nonzero ramp.
            persisted=serde_json::from_slice(&serde_json::to_vec(&persisted).unwrap()).unwrap();
            assert_eq!(persisted.fraction(),reference.fraction());
            assert_eq!(persisted.converged_at(),reference.converged_at());
        }
        assert_eq!(persisted.fraction(),0.75);
    }}
}

#[test]
fn production_token_budget_phase_does_not_follow_estimated_step_boundary() {
    let mut state = ResumeState {
        version:4,next_step:120,total_steps:200,phase1_steps:100,phase1_finished_at:None,
        elapsed_seconds:0.0,consumed_tokens:0,rng_seed:1,accumulation:1,batch_documents:1,
        packing:MicrobatchLimits {row_tokens:512,row_slots:512,max_padded_tokens:8192,max_padded_slots:2048,length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),best_f1:None,baseline_best_f1:None,selection_phase:None,
        selection_mode:diffusion_relation_extractor::extract::ExtractionMode::MaskedPointer,latest_f1:None,
        loader:serde_json::Value::Null,self_conditioning:dre_relations::SelfConditioningSchedule::new(dre_relations::SelfConditioningConfig::new()),
        validation_identity:String::new(),validation_per_shard:8,token_budget_schedule:true,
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
        let manifest=BundleManifest {format:BUNDLE_FORMAT.into(),phase,optimizer_steps:7,self_conditioning_converged_at:None,
            relation_prior:"uniform".into(),ablation_switches:Default::default(),files:vec![]};
        std::fs::write(root.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
        let error=diffusion_relation_extractor::Extractor::from_bundle(&root).unwrap_err().to_string();
        assert!(error.contains("non-deployable") && error.contains("train phase 2"));
    }
    std::fs::remove_dir_all(root).unwrap();
}
