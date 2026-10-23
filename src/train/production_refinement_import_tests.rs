// Native architecture-import regressions with generated old-policy tensors and Adam records.
use super::*;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::optim::GradientsParams;
use burn::prelude::*;
use crate::config::{OntologyConfig, TextConfig};
use crate::model::RelationExtractor;
use super::super::checkpoint_bundle::{BundleManifest, FileChecksum, TokenizerFiles, BUNDLE_FORMAT, TOKENIZER_CONFIG_FILE, checksum, load_bundle};
use super::super::production_checkpoint::{ScheduleChange, TokenLearningRateSchedule};

#[derive(Module, Debug)]
struct V2Remask {
    mlp: dre_relations::learned_output::LearnedOutputMlp,
    output: Linear,
    round_embedding: Embedding,
}
impl V2Remask {
    fn new(hidden: usize, device: &Device) -> Self {
        Self {
            mlp: dre_relations::learned_output::LearnedOutputMlp::new(hidden + 602, device),
            output: LinearConfig::new(512, 7).init(device),
            round_embedding: EmbeddingConfig::new(8, 512).init(device),
        }
    }
}

#[derive(Module, Debug)]
struct V2Source {
    encoder: dre_encoder::Encoder,
    pairs: dre_relations::PairEncoder,
    baseline: dre_relations::BaselineRelationHead,
    denoiser: dre_relations::AnnotationDenoiser,
    energy: dre_relations::energy_guidance::EnergyGuidance,
    boundary_pair_scorer: dre_relations::BoundaryPairScorer,
    fact_output_decider: dre_relations::FactOutputDecider,
    duplicate_fact_detector: dre_relations::DuplicateFactDetector,
    same_entity_linker: dre_relations::SameEntityLinker,
    remask_decider: V2Remask,
}
impl V2Source {
    fn new(config: &RelationExtractorConfig, device: &Device) -> Self {
        let model = config.init(device).unwrap();
        Self {
            encoder: model.encoder, pairs: model.pairs, baseline: model.baseline,
            denoiser: model.denoiser, energy: model.energy,
            boundary_pair_scorer: model.boundary_pair_scorer,
            fact_output_decider: model.fact_output_decider,
            duplicate_fact_detector: model.duplicate_fact_detector,
            same_entity_linker: model.same_entity_linker,
            remask_decider: V2Remask::new(config.denoiser.hidden, device),
        }
    }
    fn compatible_loss(&self) -> Tensor<1> {
        self.encoder.embedding.projection.weight.val().sum()
            + self.pairs.span_score.weight.val().sum()
            + self.baseline.output.weight.val().sum()
            + self.denoiser.pointer_head.subject_start_query.weight.val().sum()
            + self.energy.local.weight.val().sum()
            + self.boundary_pair_scorer.score_projection.weight.val().sum()
            + self.fact_output_decider.output.weight.val().sum()
            + self.duplicate_fact_detector.output.weight.val().sum()
            + self.same_entity_linker.output.weight.val().sum()
    }
    fn tensors(&self) -> Vec<PackedTensor> {
        // Serialize the actual v2 inventory: the old 90-feature/seven-logit head, no new module
        // and no retained-context markers. The shared denoiser fields are otherwise unchanged.
        self.collect(None, None, false).into_iter()
            .filter(|tensor| tensor.name != "denoiser.retained_markers"&&!tensor.name.starts_with("denoiser.joint_circuit.")).collect()
    }
}

fn compatible_loss(model: &RelationExtractor) -> Tensor<1> {
    model.encoder.embedding.projection.weight.val().sum()
        + model.pairs.span_score.weight.val().sum()
        + model.baseline.output.weight.val().sum()
        + model.denoiser.pointer_head.subject_start_query.weight.val().sum()
        + model.energy.local.weight.val().sum()
        + model.boundary_pair_scorer.score_projection.weight.val().sum()
        + model.fact_output_decider.output.weight.val().sum()
        + model.duplicate_fact_detector.output.weight.val().sum()
        + model.same_entity_linker.output.weight.val().sum()
}

pub(super) fn fixture_config(files: &TokenizerFiles, tokenizer: &dre_text::SentencePieceTokenizer) -> RelationExtractorConfig {
    let mut config = RelationExtractorConfig::for_tokenizer(
        TextConfig::new(files.model_file_name(), tokenizer.model_sha256_hex(), tokenizer.vocab_size()),
        OntologyConfig::synthetic());
    config.encoder.embedding.embedding_dim = 16;
    config.encoder.backbone.lngram.routes = 4;
    config.encoder.backbone.lngram.bits_per_route = 4;
    config.encoder.backbone.lngram.memory_dim = 8;
    config.encoder.backbone.swiglu.d_ff = 64;
    config.pairs.distance_features = 8;
    config.guidance.constraint_specs.clear();
    config
}

pub(super) fn resume_state() -> ResumeState {
    serde_json::from_value(serde_json::json!({
        "version":5,"next_step":77,"total_steps":100,"phase1_steps":3,"phase1_finished_at":3,
        "elapsed_seconds":1234.5,"consumed_tokens":450000,"rng_seed":71,
        "accumulation":2,"batch_documents":8,
        "packing":{"row_tokens":512,"row_slots":2048,"max_padded_tokens":8192,"max_padded_slots":8192,
            "length_bucket":32,"max_document_tokens":4096},
        "packing_policy":super::super::production_packing::PACKING_POLICY,
        "best_f1":0.4,"baseline_best_f1":0.1,"selection_phase":2,"selection_mode":"proposed_entities",
        "latest_f1":0.3,"loader":{"draws":159,"pending":[{"document":"queued","offset":381}],
            "readers":{"native":{"position":78312,"cycle":2}},"rng_state":"preserve-exactly"},
        "validation_identity":"fixed-native-and-checked","validation_per_shard":8,
        "token_budget_schedule":true,"batch_tokens":8192,"schedule_changes":[],
        "recorded_options":{"learning_rate":0.0002,"encoder_learning_rate":0.00002,
            "steps":100,"seed":71,"historical":"preserved"}
    })).unwrap()
}

fn write_v2_source(dir: &Path, config: &RelationExtractorConfig, files: &TokenizerFiles,
    model: &V2Source, optimizer: &ModuleOptimizer, state: &ResumeState) -> BundleManifest {
    std::fs::create_dir(dir).unwrap();
    let mut value = serde_json::to_value(config).unwrap();
    value["learned_output_policy"] = Value::String(V2_LEARNED_OUTPUT_POLICY.into());
    for field in ["circuit_states","circuit_leaf_bound"] {value["denoiser"].as_object_mut().unwrap().remove(field);}
    value["train"].as_object_mut().unwrap().remove("coupling_loss_weight");
    for field in ["refinement_exploration_probability", "refinement_exploration_seed", "refinement_exploration_seed_contract"] {
        value["train"].as_object_mut().unwrap().remove(field);
    }
    std::fs::write(dir.join(CONFIG_FILE), serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    Writer::new(model.tensors()).write_to_file(dir.join(WEIGHTS_FILE)).unwrap();
    optimizer.to_record().save(dir.join(OPTIMIZER_FILE)).unwrap();
    std::fs::write(dir.join(RESUME_FILE), serde_json::to_vec_pretty(state).unwrap()).unwrap();
    let model_name = files.model_file_name();
    std::fs::write(dir.join(&model_name), &files.model_bytes).unwrap();
    let tokenizer = dre_text::TokenizerConfig { model_file: model_name.clone(), ..files.config.clone() };
    std::fs::write(dir.join(TOKENIZER_CONFIG_FILE), tokenizer.to_json()).unwrap();
    // Even obsolete calibration is verified before it is deliberately left behind.
    std::fs::write(dir.join("calibration.json"), b"v2-only calibration bytes").unwrap();
    let manifest = BundleManifest {
        format: BUNDLE_FORMAT.into(), phase: state.phase(), optimizer_steps: state.next_step,
        relation_prior: "uniform".into(),
        ablation_switches: BTreeMap::from([("learned_output_policy".into(), V2_LEARNED_OUTPUT_POLICY.into())]),
        files: [CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, RESUME_FILE, TOKENIZER_CONFIG_FILE, model_name.as_str(), "calibration.json"]
            .into_iter().map(|file| FileChecksum { file: file.into(), sha256: checksum(&dir.join(file)).unwrap() }).collect(),
    };
    std::fs::write(dir.join(MANIFEST_FILE), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    manifest
}

#[test]
fn explicit_v2_import_preserves_full_native_state_and_initializes_only_refinement() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(explicit_v2_import_preserves_full_native_state_and_initializes_only_refinement))) { return; }
    assert_eq!(Device::default(), Device::ndarray());
    let device = Device::ndarray().autodiff();
    device.seed(71);
    let (files, tokenizer) = TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config = fixture_config(&files, &tokenizer);
    config.train.optimizer.warmup_steps = 10;
    let mut source_model = V2Source::new(&config, &device);
    assert_eq!(source_model.remask_decider.num_params(), 512 * config.denoiser.hidden + 581_127);
    let mut source_optimizer = adamw(&config.train.optimizer);
    let loss = source_model.compatible_loss() + source_model.remask_decider.output.weight.val().sum();
    let gradients = GradientsParams::from_grads(loss.backward(), &source_model);
    source_model = source_optimizer.step(module_learning_rate(0.0002, 0.00002, 0.0002), source_model, gradients);
    let root = std::env::temp_dir().join(format!("dre-refinement-v2-import-{}-{}", std::process::id(), source_model.encoder.embedding.projection.weight.id.val()));
    std::fs::create_dir(&root).unwrap();
    let cleanup = ImportScratch(root.clone());
    let source = root.join("source");
    let output = root.join("imported");
    let mut state = resume_state();
    state.schedule_changes.push(ScheduleChange {
        step: 50, phase1_finished_at: 3, reason: "recorded source token schedule".into(), checkpoint: "historical-source".into(),
        old_options: serde_json::json!({"old":"preserved"}), new_options: state.recorded_options.clone(),
        remaining_tokens: 900000, phase2_steps: 110, initial_learning_rate: 0.0001,
        token_learning_rate: Some(TokenLearningRateSchedule {start_consumed_tokens:10000,peak_learning_rate:0.0002,warmup_tokens:5000,a5_parameter_groups:None}),
        continue_learning_rate: false,
    });
    // The v2 run stopped after its retry of this batch also failed.
    state.nonfinite_gradient_retries = 6;
    state.nonfinite_gradient_failures = 8;
    state.nonfinite_gradient_batch = Some(NonfiniteGradientBatch {
        step: state.next_step, batch_hash: "v2-exhausted-batch".into(), failed_attempts: 2, plan_identity: Some("v2-plans".into()),quantity:Default::default()});
    let manifest = write_v2_source(&source, &config, &files, &source_model, &source_optimizer, &state);
    let source_manifest_hash = checksum(&source.join(MANIFEST_FILE)).unwrap();
    assert!(matches!(load_bundle(&source, &device), Err(BundleError::Format(message)) if message.contains("--import-v2")));
    let report = import_v2_bundle(&source, &output, &device).unwrap();
    assert_eq!(report.source_learned_output_policy, V2_LEARNED_OUTPUT_POLICY);
    assert_eq!(report.source_manifest_sha256, source_manifest_hash);
    assert_eq!(report.next_step, state.next_step);
    assert_eq!(report.consumed_tokens, state.consumed_tokens);
    assert_eq!(report.learning_rate, state.learning_rate(&config.train.optimizer, state.next_step));
    assert!(!report.model.calibration_reused);
    assert_eq!(report.optimizer.newly_initialized_states, 0);
    assert!(report.model.missing_names.iter().all(|name|name.starts_with("refinement_decider.")
        ||name=="denoiser.retained_markers"||name.starts_with("denoiser.joint_circuit.")));
    assert!(report.model.missing_names.contains(&"denoiser.retained_markers".into()));
    assert!(report.model.missing_names.iter().any(|name|name.starts_with("refinement_decider.acceptance_output.")));
    assert!(report.model.missing_names.iter().any(|name|name.starts_with("refinement_decider.outcome_output.")));
    assert!(report.model.unused_names.iter().all(|name|name.starts_with("remask_decider.")));
    let loaded = load_bundle(&output.join("latest"), &device).unwrap();
    let loaded_state = read_resume(&output.join("latest")).unwrap();
    let pending = report.source_pending_nonfinite_gradient.as_ref().expect("the v2 pending failure is reported");
    assert_eq!((pending.step, pending.batch_hash.as_str(), pending.failed_attempts), (77, "v2-exhausted-batch", 2));
    assert!(loaded_state.nonfinite_gradient_batch.is_none(), "a retired-architecture failure must not block the first v3 attempt");
    loaded_state.validate_gradient_batch("v2-exhausted-batch", true).expect("v3 may make a fresh first attempt at the same batch");
    let mut expected_state = state.clone();
    expected_state.nonfinite_gradient_batch = None;
    assert_eq!(serde_json::to_value(&loaded_state).unwrap(), serde_json::to_value(&expected_state).unwrap(), "loader, options, RNG, LR history and cumulative counters must not change");
    assert_eq!(loaded.config.train.refinement_exploration_probability, 0.05);
    assert_eq!(loaded.config.train.refinement_exploration_seed, 4);
    assert_eq!(loaded.config.train.refinement_exploration_seed_contract, crate::config::REFINEMENT_EXPLORATION_SEED_CONTRACT);
    assert!(!output.join("latest/calibration.json").exists());
    for parameter in [loaded.model.denoiser.retained_markers.val().reshape([4 * config.denoiser.hidden]),
        loaded.model.refinement_decider.outcome_output.weight.val().reshape([512 * 12]),
        loaded.model.refinement_decider.outcome_output.bias.as_ref().unwrap().val()] {
        assert!(parameter.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|value|*value==0.0));
    }
    let source_weights = Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let destination_weights = Reader::from_file_exact(output.join("latest").join(WEIGHTS_FILE)).unwrap();
    for name in &report.model.retained_names {
        assert_eq!(source_weights.tensor_data(name).unwrap(), destination_weights.tensor_data(name).unwrap(), "compatible weight {name}");
    }
    let source_adam = Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let destination_adam = Reader::from_file_exact(output.join("latest").join(OPTIMIZER_FILE)).unwrap();
    let retired_ids:BTreeSet<_>=report.model.source_unused_tensors.iter().filter_map(|tensor|tensor.param_id).collect();
    let expected_state_ids:BTreeSet<_>=source_adam.metadata().keys().map(|key|key.parse::<u64>().unwrap())
        .filter(|id|!retired_ids.contains(id)).collect();
    assert_eq!(report.optimizer.retained_param_ids.iter().copied().collect::<BTreeSet<_>>(),expected_state_ids);
    assert_eq!(destination_adam.metadata().len(),expected_state_ids.len());
    let expected_tensors:BTreeSet<_>=source_adam.tensor_names().into_iter()
        .filter(|name|!retired_ids.contains(&record_id(name).unwrap())).collect();
    assert_eq!(destination_adam.tensor_names().into_iter().collect::<BTreeSet<_>>(),expected_tensors);
    let expected_scalars:BTreeSet<_>=source_adam.scalars().keys()
        .filter(|name|!retired_ids.contains(&record_id(name).unwrap())).collect();
    assert_eq!(destination_adam.scalars().keys().collect::<BTreeSet<_>>(),expected_scalars);
    for name in destination_adam.tensor_names() {
        assert_eq!(source_adam.tensor_data(name).unwrap(), destination_adam.tensor_data(name).unwrap(), "compatible Adam moment {name}");
    }
    for (name, value) in destination_adam.scalars() {assert_eq!(source_adam.scalars().get(name), Some(value));}
    for (name, value) in destination_adam.metadata() {assert_eq!(source_adam.metadata().get(name), Some(value));}
    for id in report.model.initialized_param_ids.values() {
        assert!(!destination_adam.metadata().contains_key(&id.to_string()), "new parameters must have fresh lazy Adam state");
    }
    assert!(report.optimizer.removed_param_ids.contains(&source_model.remask_decider.output.weight.id.val()));
    let mut imported_optimizer = adamw(&config.train.optimizer).load(output.join("latest").join(OPTIMIZER_FILE)).unwrap();
    let mut imported_model = loaded.model;
    let source_gradients = GradientsParams::from_grads(source_model.compatible_loss().backward(), &source_model);
    let imported_loss = compatible_loss(&imported_model) + imported_model.refinement_decider.outcome_output.weight.val().sum()
        + imported_model.denoiser.retained_markers.val().sum();
    let imported_gradients = GradientsParams::from_grads(imported_loss.backward(), &imported_model);
    let rate = state.learning_rate(&config.train.optimizer, state.next_step);
    source_model = source_optimizer.step(module_learning_rate(rate, 0.00002, 0.0002), source_model, source_gradients);
    imported_model = imported_optimizer.step(module_learning_rate(rate, 0.00002, 0.0002), imported_model, imported_gradients);
    assert_eq!(source_model.encoder.embedding.projection.weight.val().to_data(), imported_model.encoder.embedding.projection.weight.val().to_data());
    assert_eq!(source_model.denoiser.pointer_head.subject_start_query.weight.val().to_data(), imported_model.denoiser.pointer_head.subject_start_query.weight.val().to_data());
    assert_eq!(source_model.fact_output_decider.output.weight.val().to_data(), imported_model.fact_output_decider.output.weight.val().to_data());
    let updated = root.join("updated-adam.bpk");
    imported_optimizer.to_record().save(&updated).unwrap();
    let updated = Reader::from_file_exact(&updated).unwrap();
    for id in [imported_model.denoiser.retained_markers.id.val(), imported_model.refinement_decider.outcome_output.weight.id.val()] {
        assert_eq!(usize::try_from(updated.scalars()[&format!("{id}.momentum.time")]).unwrap(), 1);
    }
    assert_eq!(usize::try_from(updated.scalars()[&format!("{}.momentum.time", imported_model.fact_output_decider.output.weight.id.val())]).unwrap(), 2);
    assert!(import_v2_bundle(&source, &output, &device).is_err(), "an existing destination must never be overwritten");
    assert!(import_v2_bundle(&source, &source.join("child"), &device).is_err(), "the immutable source cannot contain the destination");
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(), source_manifest_hash);
    for file in &manifest.files {assert_eq!(checksum(&source.join(&file.file)).unwrap(), file.sha256, "immutable source {}", file.file);}
    // A mismatched obsolete calibration must still prevent an import before any destination is created.
    std::fs::write(source.join("calibration.json"), b"changed calibration").unwrap();
    let rejected = root.join("rejected");
    assert!(matches!(import_v2_bundle(&source, &rejected, &device), Err(BundleError::Checksum {file,..}) if file=="calibration.json"));
    assert!(!rejected.exists());
    drop(cleanup);
}

#[test]
fn v2_config_import_changes_only_policy_and_new_replay_controls() {
    let mut source = serde_json::to_value(RelationExtractorConfig::for_tokenizer(
        TextConfig::new("fixture.model".into(), "0".repeat(64), 4099), OntologyConfig::synthetic())).unwrap();
    source["learned_output_policy"] = Value::String(V2_LEARNED_OUTPUT_POLICY.into());
    for field in ["refinement_exploration_probability", "refinement_exploration_seed", "refinement_exploration_seed_contract"] {
        source["train"].as_object_mut().unwrap().remove(field);
    }
    let imported = migrate_v2_config(source.clone()).unwrap();
    let mut expected = source.clone();
    expected["learned_output_policy"] = Value::String(crate::config::LEARNED_OUTPUT_POLICY.into());
    insert_exploration_defaults(expected["train"].as_object_mut().unwrap());
    insert_circuit_defaults(expected.as_object_mut().unwrap()).unwrap();
    assert_eq!(serde_json::to_value(imported).unwrap(), expected);
    assert_eq!(source["learned_output_policy"], V2_LEARNED_OUTPUT_POLICY);
    assert!(migrate_v2_config(expected).is_err(), "native sources must not be accepted by the v2 import");
    source["train"]["refinement_exploration_probability"] = Value::from(0.0);
    assert_eq!(migrate_v2_config(source.clone()).unwrap().train.refinement_exploration_probability, 0.0);
    source["train"]["refinement_exploration_probability"] = Value::from(0.6);
    assert!(migrate_v2_config(source).is_err());
}

#[test]
fn v2_import_rejects_missing_compatible_heads_and_unexpected_parameters() {
    #[derive(Module, Debug)]
    struct MarkerProbe {retained_markers: burn::module::Param<Tensor<2>>}
    #[derive(Module, Debug)]
    struct Destination {
        encoder: Linear,
        boundary_pair_scorer: Linear,
        denoiser: MarkerProbe,
        refinement_decider: dre_relations::remask::RefinementDecider,
    }
    #[derive(Module, Debug)]
    struct OldHead {remask_decider: V2Remask}
    let device=Device::ndarray().autodiff();
    let destination=|| Destination {
        encoder: LinearConfig::new(2,2).init(&device),
        boundary_pair_scorer: LinearConfig::new(2,2).init(&device),
        denoiser: MarkerProbe {retained_markers:burn::module::Param::from_tensor(Tensor::zeros([4,2],&device))},
        refinement_decider:dre_relations::remask::RefinementDecider::new(2,8,&device),
    };
    let source=destination();
    let mut tensors:Vec<_>=source.collect(None,None,false).into_iter()
        .filter(|tensor|!tensor.name.starts_with("refinement_decider.")&&tensor.name!="denoiser.retained_markers").collect();
    tensors.extend(OldHead {remask_decider:V2Remask::new(2,&device)}.collect(None,None,false));
    let event=apply_v2_weights(&mut destination(),tensors.clone()).unwrap();
    assert!(event.retained_names.contains(&"boundary_pair_scorer.weight".into()));
    for name in ["encoder.weight","boundary_pair_scorer.weight"] {
        let incomplete=tensors.iter().filter(|tensor|tensor.name!=name).cloned().collect();
        assert!(apply_v2_weights(&mut destination(),incomplete).is_err(),"v2 must not initialize missing compatible parameter {name}");
    }
    let mut unexpected=tensors.clone();
    let mut extra=tensors[0].clone();extra.name="unrecognized.weight".into();unexpected.push(extra);
    assert!(apply_v2_weights(&mut destination(),unexpected).is_err());
    let without_old=tensors.iter().filter(|tensor|!tensor.name.starts_with("remask_decider.")).cloned().collect();
    assert!(apply_v2_weights(&mut destination(),without_old).is_err());
    let mut duplicate=tensors.clone();duplicate.push(tensors[0].clone());
    assert!(apply_v2_weights(&mut destination(),duplicate).is_err());
    let mut wrong_shape=tensors.clone();
    let index=wrong_shape.iter().position(|tensor|tensor.name=="boundary_pair_scorer.weight").unwrap();
    wrong_shape[index].shape=burn::tensor::Shape::new([4,1]);
    assert!(apply_v2_weights(&mut destination(),wrong_shape).is_err());
}

fn write_v3_source(dir:&Path,config:&RelationExtractorConfig,files:&TokenizerFiles,
    model:&RelationExtractor,optimizer:&ModuleOptimizer,state:&ResumeState)->BundleManifest {
    std::fs::create_dir_all(dir).unwrap();
    let mut value=serde_json::to_value(config).unwrap();
    value["learned_output_policy"]=Value::String(V3_LEARNED_OUTPUT_POLICY.into());
    for field in ["circuit_states","circuit_leaf_bound"] {value["denoiser"].as_object_mut().unwrap().remove(field);}
    value["train"].as_object_mut().unwrap().remove("coupling_loss_weight");
    std::fs::write(dir.join(CONFIG_FILE),serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    let tensors=model.collect(None,None,false).into_iter()
        .filter(|tensor|!tensor.name.starts_with("denoiser.joint_circuit.")).collect();
    Writer::new(tensors).write_to_file(dir.join(WEIGHTS_FILE)).unwrap();
    optimizer.to_record().save(dir.join(OPTIMIZER_FILE)).unwrap();
    std::fs::write(dir.join(RESUME_FILE),serde_json::to_vec_pretty(state).unwrap()).unwrap();
    let model_name=files.model_file_name();
    std::fs::write(dir.join(&model_name),&files.model_bytes).unwrap();
    let tokenizer=dre_text::TokenizerConfig {model_file:model_name.clone(),..files.config.clone()};
    std::fs::write(dir.join(TOKENIZER_CONFIG_FILE),tokenizer.to_json()).unwrap();
    std::fs::write(dir.join("calibration.json"),b"v3 calibration must not transfer").unwrap();
    let manifest=BundleManifest {format:BUNDLE_FORMAT.into(),phase:state.phase(),optimizer_steps:state.next_step,
        relation_prior:"uniform".into(),ablation_switches:BTreeMap::from([
            ("learned_output_policy".into(),V3_LEARNED_OUTPUT_POLICY.into()),
            ("refinement_exploration_probability".into(),config.train.refinement_exploration_probability.to_string()),
            ("refinement_exploration_seed".into(),config.train.refinement_exploration_seed.to_string()),
            ("refinement_exploration_seed_contract".into(),config.train.refinement_exploration_seed_contract.clone()),
        ]),
        files:[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE,TOKENIZER_CONFIG_FILE,model_name.as_str(),"calibration.json"]
            .into_iter().map(|file|FileChecksum {file:file.into(),sha256:checksum(&dir.join(file)).unwrap()}).collect()};
    std::fs::write(dir.join(MANIFEST_FILE),serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    manifest
}

fn assert_widened_bytes(source:&[u8],destination:&[u8],widening:&WidenedParameter,element_bytes:usize) {
    let split=widening.input_insertion*widening.source_shape[1]*element_bytes;
    let added=widening.added_inputs*widening.source_shape[1]*element_bytes;
    assert_eq!(destination.len(),source.len()+added);
    assert_eq!(&destination[..split],&source[..split],"hidden and original feature rows stay exact");
    assert!(destination[split..split+added].iter().all(|&byte|byte==0),"new feature weights/moments are positive zero");
    assert_eq!(&destination[split+added..],&source[split..],"round-embedding rows must shift, not be overwritten");
}

fn v3_import_case(device:&Device) {
    device.seed(731);
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=fixture_config(&files,&tokenizer);
    config.train.optimizer.warmup_steps=10;
    let mut model=config.init(device).unwrap();
    let old_inputs=config.denoiser.hidden+V3_REMASK_FEATURES+512;
    model.refinement_decider.mlp.first=LinearConfig::new(old_inputs,512).init(device);
    let old_first_id=model.refinement_decider.mlp.first.weight.id;
    let mut optimizer=adamw(&config.train.optimizer);
    let loss=compatible_loss(&model)+model.refinement_decider.mlp.first.weight.val().square().sum()
        +model.refinement_decider.mlp.first.bias.as_ref().unwrap().val().sum()
        +model.refinement_decider.round_embedding.weight.val().sum()
        +model.denoiser.retained_markers.val().sum();
    let gradients=GradientsParams::from_grads(loss.backward(),&model);
    model=optimizer.step(module_learning_rate(0.0002,0.00002,0.0002),model,gradients);
    let root=std::env::temp_dir().join(format!("dre-joint-circuit-v3-import-{}-{}",std::process::id(),old_first_id.val()));
    std::fs::create_dir(&root).unwrap();
    let cleanup=ImportScratch(root.clone());
    let source=root.join("source");
    let output=root.join("imported");
    let mut state=resume_state();
    state.nonfinite_gradient_retries=6;
    state.nonfinite_gradient_failures=8;
    state.schedule_changes.push(ScheduleChange {step:50,phase1_finished_at:3,
        reason:"source token schedule".into(),checkpoint:"historical-source".into(),
        old_options:serde_json::json!({"previous":"unchanged"}),new_options:state.recorded_options.clone(),
        remaining_tokens:900000,phase2_steps:110,initial_learning_rate:0.0001,
        token_learning_rate:Some(TokenLearningRateSchedule {start_consumed_tokens:10000,peak_learning_rate:0.0002,warmup_tokens:5000,a5_parameter_groups:None}),
        continue_learning_rate:false});
    state.nonfinite_gradient_batch=Some(NonfiniteGradientBatch {step:state.next_step,batch_hash:"must-not-transfer".into(),
        failed_attempts:1,plan_identity:Some("exact-v3-plan".into()),quantity:Default::default()});
    write_v3_source(&source,&config,&files,&model,&optimizer,&state);
    let rejected=root.join("pending-rejected");
    assert!(matches!(import_v3_bundle(&source,&rejected,device),
        Err(BundleError::Format(message)) if message.contains("pending non-finite")));
    assert!(!rejected.exists(),"pending failure rejection must precede destination creation");
    state.nonfinite_gradient_batch=None;
    let manifest=write_v3_source(&source,&config,&files,&model,&optimizer,&state);
    let manifest_hash=checksum(&source.join(MANIFEST_FILE)).unwrap();
    assert!(matches!(load_bundle(&source,device),Err(BundleError::Format(message)) if message.contains("--import-v3")));
    let report=import_v3_bundle(&source,&output,device).unwrap();
    assert_eq!(report.source_learned_output_policy,V3_LEARNED_OUTPUT_POLICY);
    assert_eq!(report.source_manifest_sha256,manifest_hash);
    assert_eq!(report.widened_parameter.param_id,old_first_id.val());
    assert_eq!(report.widened_parameter.source_shape,vec![old_inputs,512]);
    assert_eq!(report.widened_parameter.shape,vec![old_inputs+6,512]);
    assert_eq!(report.widened_parameter.input_insertion,config.denoiser.hidden+112);
    assert_eq!(report.widened_parameter.added_inputs,6);
    assert!(report.loader_preserved&&report.schedule_preserved&&report.resume_preserved);
    assert!(report.model.unused_names.is_empty());
    assert!(report.model.missing_names.iter().all(|name|name.starts_with("denoiser.joint_circuit.")));
    assert!(!report.model.missing_names.is_empty());
    assert!(!report.model.calibration_reused);
    assert_eq!(report.model.retained_parameter_count,model.num_params()-model.denoiser.joint_circuit.num_params());
    assert_eq!(report.optimizer.newly_initialized_states,0);
    assert!(report.optimizer.removed_param_ids.is_empty());
    assert_eq!(report.learning_rate,state.learning_rate(&config.train.optimizer,state.next_step));
    assert_eq!(report.next_step,state.next_step);
    assert_eq!(report.consumed_tokens,state.consumed_tokens);
    assert!(output.join("circuit_import.json").is_file());
    let loaded=load_bundle(&output.join("latest"),device).unwrap();
    let loaded_state=read_resume(&output.join("latest")).unwrap();
    assert_eq!(serde_json::to_value(&loaded_state).unwrap(),serde_json::to_value(&state).unwrap(),
        "all loader, LR/token history, counters, options, seeds and selection metadata are preserved");
    let source_config:Value=serde_json::from_slice(&std::fs::read(source.join(CONFIG_FILE)).unwrap()).unwrap();
    let mut expected_config=source_config.clone();
    expected_config["learned_output_policy"]=Value::String(crate::config::LEARNED_OUTPUT_POLICY.into());
    insert_circuit_defaults(expected_config.as_object_mut().unwrap()).unwrap();
    assert_eq!(serde_json::to_value(&loaded.config).unwrap(),expected_config);
    assert_eq!(loaded.model.refinement_decider.mlp.first.weight.id,old_first_id);
    assert_eq!(loaded.config.denoiser.circuit_states,32);
    assert_eq!(loaded.config.denoiser.circuit_leaf_bound,8.0);
    assert_eq!(loaded.config.train.coupling_loss_weight,1.0);
    assert!(!output.join("latest/calibration.json").exists());
    let source_weights=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let destination_weights=Reader::from_file_exact(output.join("latest").join(WEIGHTS_FILE)).unwrap();
    let source_tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let destination_tensors:BTreeMap<_,_>=Reader::from_file_exact(output.join("latest").join(WEIGHTS_FILE)).unwrap()
        .into_tensors().unwrap().into_iter().map(|tensor|(tensor.name.clone(),tensor)).collect();
    assert_eq!(report.model.retained_names.len(),source_tensors.len());
    for tensor in source_tensors {
        let destination=&destination_tensors[&tensor.name];
        assert_eq!(destination.param_id,tensor.param_id,"retained identity {}",tensor.name);
        assert_eq!(destination.dtype,tensor.dtype,"retained dtype {}",tensor.name);
        let left=source_weights.tensor_data(&tensor.name).unwrap();
        let right=destination_weights.tensor_data(&tensor.name).unwrap();
        if tensor.name==DECIDER_FIRST_WEIGHT {
            assert_eq!(destination.shape.to_vec(),report.widened_parameter.shape);
            assert_widened_bytes(left.as_ref(),right.as_ref(),&report.widened_parameter,tensor.dtype.size());
        } else {
            assert_eq!(destination.shape,tensor.shape);
            assert_eq!(left,right,"every existing weight {}",tensor.name);
        }
    }
    let source_adam=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let destination_adam=Reader::from_file_exact(output.join("latest").join(OPTIMIZER_FILE)).unwrap();
    assert_eq!(source_adam.metadata(),destination_adam.metadata());
    assert_eq!(source_adam.scalars(),destination_adam.scalars(),"Adam times/ranks are unchanged");
    assert_eq!(source_adam.tensor_names(),destination_adam.tensor_names());
    assert_eq!(report.optimizer.retained_param_ids.iter().copied().collect::<BTreeSet<_>>(),
        source_adam.metadata().keys().map(|id|id.parse::<u64>().unwrap()).collect());
    for tensor in Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap().into_tensors().unwrap() {
        let left=source_adam.tensor_data(&tensor.name).unwrap();
        let right=destination_adam.tensor_data(&tensor.name).unwrap();
        if record_id(&tensor.name).unwrap()==old_first_id.val() {
            assert_widened_bytes(left.as_ref(),right.as_ref(),&report.widened_parameter,tensor.dtype.size());
        } else {assert_eq!(left,right,"every existing Adam moment {}",tensor.name);}
    }
    for id in report.model.initialized_param_ids.values() {
        assert!(!destination_adam.metadata().contains_key(&id.to_string()),"new circuit moments start at zero lazily");
    }
    // A following native Adam update exercises the widened state instead of merely checking its headers.
    let mut resumed_optimizer=adamw(&config.train.optimizer).load(output.join("latest").join(OPTIMIZER_FILE)).unwrap();
    let resumed_model=loaded.model;
    let gradients=GradientsParams::from_grads(resumed_model.refinement_decider.mlp.first.weight.val().sum().backward(),&resumed_model);
    let resumed_model=resumed_optimizer.step(0.0001,resumed_model,gradients);
    assert_eq!(resumed_model.refinement_decider.mlp.first.weight.val().dims(),[old_inputs+6,512]);
    let updated=root.join("updated-adam.bpk");
    resumed_optimizer.to_record().save(&updated).unwrap();
    assert_eq!(usize::try_from(Reader::from_file_exact(&updated).unwrap().scalars()
        [&format!("{}.momentum.time",old_first_id.val())]).unwrap(),2);
    assert!(import_v3_bundle(&source,&output,device).is_err());
    assert!(import_v3_bundle(&source,&source.join("child"),device).is_err());
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),manifest_hash);
    for file in &manifest.files {assert_eq!(checksum(&source.join(&file.file)).unwrap(),file.sha256,"immutable source {}",file.file);}
    std::fs::write(source.join("calibration.json"),b"changed retired calibration").unwrap();
    let rejected=root.join("checksum-rejected");
    assert!(matches!(import_v3_bundle(&source,&rejected,device),Err(BundleError::Checksum {file,..}) if file=="calibration.json"));
    assert!(!rejected.exists());
    drop(cleanup);
}

#[test]
fn explicit_v3_import_preserves_all_existing_tensors_adam_and_resume() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(explicit_v3_import_preserves_all_existing_tensors_adam_and_resume))) { return; }
    assert_eq!(Device::default(),Device::ndarray());
    v3_import_case(&Device::ndarray().autodiff());
}

#[cfg(feature="cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn explicit_v3_import_preserves_all_existing_tensors_adam_and_resume_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    assert_eq!(Device::default(),dre_core::gpu_device(),"native Adam restore must use the requested CUDA backend");
    v3_import_case(&dre_core::gpu_device().autodiff());
}

#[test]
fn v3_config_import_changes_only_policy_and_new_circuit_defaults() {
    let mut source=serde_json::to_value(RelationExtractorConfig::for_tokenizer(
        TextConfig::new("fixture.model".into(),"0".repeat(64),4099),OntologyConfig::synthetic())).unwrap();
    source["learned_output_policy"]=Value::String(V3_LEARNED_OUTPUT_POLICY.into());
    for field in ["circuit_states","circuit_leaf_bound"] {source["denoiser"].as_object_mut().unwrap().remove(field);}
    source["train"].as_object_mut().unwrap().remove("coupling_loss_weight");
    let imported=migrate_v3_config(source.clone()).unwrap();
    let mut expected=source.clone();
    expected["learned_output_policy"]=Value::String(crate::config::LEARNED_OUTPUT_POLICY.into());
    insert_circuit_defaults(expected.as_object_mut().unwrap()).unwrap();
    assert_eq!(serde_json::to_value(imported).unwrap(),expected);
    assert_eq!(source["learned_output_policy"],V3_LEARNED_OUTPUT_POLICY);
    for policy in ["learned_output_heads_v2",crate::config::LEARNED_OUTPUT_POLICY,"unrecognized"] {
        let mut invalid=source.clone();invalid["learned_output_policy"]=Value::String(policy.into());
        assert!(migrate_v3_config(invalid).is_err());
    }
}

#[test]
fn v3_import_rejects_missing_duplicate_unexpected_and_wrong_shape_parameters() {
    #[derive(Module,Debug)]
    struct Denoiser {joint_circuit:Linear}
    #[derive(Module,Debug)]
    struct Mlp {first:Linear}
    #[derive(Module,Debug)]
    struct Decider {mlp:Mlp}
    #[derive(Module,Debug)]
    struct Probe {encoder:Linear,denoiser:Denoiser,refinement_decider:Decider}
    let device=Device::ndarray().autodiff();
    let probe=|inputs|Probe {encoder:LinearConfig::new(2,2).init(&device),
        denoiser:Denoiser {joint_circuit:LinearConfig::new(2,2).init(&device)},
        refinement_decider:Decider {mlp:Mlp {first:LinearConfig::new(inputs,512).init(&device)}}};
    let source=probe(2+112+512);
    let tensors:Vec<_>=source.collect(None,None,false).into_iter()
        .filter(|tensor|!tensor.name.starts_with("denoiser.joint_circuit.")).collect();
    let destination=||probe(2+118+512);
    let (event,widening)=apply_v3_weights(&mut destination(),tensors.clone(),2).unwrap();
    assert_eq!(widening.input_insertion,114);
    assert_eq!(widening.added_inputs,6);
    assert!(event.missing_names.iter().all(|name|name.starts_with("denoiser.joint_circuit.")));
    for name in ["encoder.weight",DECIDER_FIRST_WEIGHT,"refinement_decider.mlp.first.bias"] {
        let incomplete=tensors.iter().filter(|tensor|tensor.name!=name).cloned().collect();
        assert!(apply_v3_weights(&mut destination(),incomplete,2).is_err(),"must not initialize existing source parameter {name}");
    }
    let mut duplicate=tensors.clone();duplicate.push(tensors[0].clone());
    assert!(apply_v3_weights(&mut destination(),duplicate,2).is_err());
    let mut unexpected=tensors.clone();
    let mut extra=tensors[0].clone();extra.name="unknown.weight".into();unexpected.push(extra);
    assert!(apply_v3_weights(&mut destination(),unexpected,2).is_err());
    let mut wrong_shape=tensors.clone();
    let first=wrong_shape.iter_mut().find(|tensor|tensor.name==DECIDER_FIRST_WEIGHT).unwrap();
    first.shape=Shape::new([2+118+512,512]);
    assert!(apply_v3_weights(&mut destination(),wrong_shape,2).is_err());
    assert!(apply_v3_weights(&mut destination(),source.collect(None,None,false),2).is_err(),
        "a source that already has circuit tensors is not the declared v3 architecture");
}
