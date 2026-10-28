//! Production objective replay, validation/extraction agreement, resume options and checkpoint selection.
use super::*;
use burn::module::Module;
use crate::train::production_data::prepare_example;
use crate::extract::{EntityMentions,Extractor,SpanInput};
use crate::eval::production_validation::calibration_examples;

#[test]
fn exp004_fact_training_positive_rate_pools_known_counts_and_serializes_empty_as_null_cpu() {
    let known=[1usize,9];let positive=[1usize,0];
    let metrics=fact_output_supervision(known.iter().sum(),positive.iter().sum(),true);
    assert_eq!(metrics["known"],10);
    assert_eq!(metrics["positive"],1);
    assert_eq!(metrics["positive_rate"],0.1);
    assert_eq!(metrics["has_gradient_tensor"],true);
    assert_ne!(metrics["positive_rate"].as_f64().unwrap(),
        (positive[0] as f64/known[0] as f64+positive[1] as f64/known[1] as f64)/2.0);
    let empty=fact_output_supervision(0,0,false);
    assert_eq!(empty["known"],0);
    assert_eq!(empty["positive"],0);
    assert!(empty["positive_rate"].is_null());
}

#[test]
fn exp004_checked_diagnostics_default_preserves_legacy_options_and_fixed_cohort_identity_cpu() {
    let options=ProductionOptions::default();
    assert!(options.checked_diagnostics);
    assert!(options.run_checked_diagnostics(88));
    assert!(!options.run_checked_diagnostics(0));
    let legacy=serde_json::to_value(&options).unwrap();
    assert!(legacy.get("checked_diagnostics").is_none(),"default must not change old recorded options");
    let restored:ProductionOptions=serde_json::from_value(legacy.clone()).unwrap();
    assert!(restored.checked_diagnostics);
    assert_eq!(serde_json::to_value(&restored).unwrap(),legacy);
    let mut disabled=restored.clone();disabled.checked_diagnostics=false;
    assert!(!disabled.run_checked_diagnostics(88));
    assert_eq!(serde_json::to_value(&disabled).unwrap()["checked_diagnostics"],false);
    assert_eq!(serde_json::to_value(options.loader_config()).unwrap(),serde_json::to_value(disabled.loader_config()).unwrap(),
        "checked records must still be loaded with the identical native/checked cohort and RNG configuration");
    assert_eq!(options.validation_per_shard,disabled.validation_per_shard);
    assert_eq!(options.selection_mode,disabled.selection_mode);
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let config=fixture_config(&files,&tokenizer);
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    let native=vec![prepare_example(fixture_record("validation",0),&tokenizer,&labels,4096).unwrap().unwrap()];
    let checked=vec![prepare_example(fixture_record("test",1),&tokenizer,&labels,4096).unwrap().unwrap()];
    let legacy_identity=dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(
        &native.iter().chain(&checked).map(|example|&example.record).collect::<Vec<_>>()).unwrap()));
    assert_eq!(fixed_validation_identity(&native,&checked).unwrap(),legacy_identity);
    assert_ne!(fixed_validation_identity(&native,&[]).unwrap(),legacy_identity,
        "disabling execution must not remove checked records from the cohort identity");
}

fn fixture_config(files:&TokenizerFiles,tokenizer:&dre_text::SentencePieceTokenizer)->RelationExtractorConfig {
    let mut c=RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        OntologyConfig::new(vec!["NO_RELATION".into(),"klue:works".into(),"klue:other".into()],"NO_RELATION".into()));
    // Keep the production key/value widths and every encoder operator;
    // only configurable table and feed-forward capacity are smaller in this fixture.
    c.encoder.embedding.embedding_dim=16;
    c.encoder.backbone.lngram.routes=4;c.encoder.backbone.lngram.bits_per_route=4;c.encoder.backbone.lngram.memory_dim=8;
    c.encoder.backbone.swiglu.d_ff=64;
    c.encoder.backbone=c.encoder.backbone.clone().with_shared_operator_settings();
    c.pairs.distance_features=8;
    c.denoiser.refinement_steps=10;c.denoiser.max_refinement_steps=10;
    c.denoiser.source_queries=dre_relations::SourceQueryConfig::new().with_minimum(2).with_density_numerator(1).with_density_denominator(32);
    c.guidance.constraint_specs.clear();
    c.train.energy_rank_margin=100.0;
    c
}

pub(super) fn fixture_record(split:&str,id:usize)->crate::data::Record {
    serde_json::from_value(json!({"id":format!("review-{id}"),"text":"Alice founded Acme.",
        "entities":[{"id":0,"mentions":[{"start":0,"end":5,"text":"Alice"}],"entity_type":"PER","source_id":null},
            {"id":1,"mentions":[{"start":14,"end":18,"text":"Acme"}],"entity_type":"ORG","source_id":null}],
        "relations":[{"subject":0,"object":1,"label":"klue:works","evidence":[{"start":0,"end":5,"text":"Alice"},{"start":14,"end":18,"text":"Acme"}],"evidence_granularity":null,"metadata":null}],
        "language":"en","source":"klue","split":split,"licence":"fixture","annotation_quality":"human","text_origin":"released_raw_text",
        "source_id":null,"source_title":null,"converter_version":"review-fixture"})).unwrap()
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn validation_and_extraction_share_full_graph_and_pointer_endpoint_scoring() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=fixture_config(&files,&tokenizer);
    config.guidance.energy_step_guidance=true;
    let device=gpu_device();device.seed(5401);
    let hidden=config.denoiser.hidden;
    let mut model=config.init(&device).unwrap();model.visit(&mut InitializeParameters);
    model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros([hidden,3],&device));
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,8.0,-2.0],&device)));
    model.energy.local.weight=Param::from_tensor(Tensor::zeros([hidden,3],&device));
    model.energy.local.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,-1.0,1.0],&device)));
    model.energy.interaction.weight=Param::from_tensor(Tensor::zeros([3,3],&device));
    model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::from_floats([10.0],&device)));
    model.duplicate_fact_detector.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    model.duplicate_fact_detector.output.bias=Some(Param::from_tensor(Tensor::from_floats([-10.0],&device)));
    // A uniform start distribution cannot identify the gold object in this fixture.
    for query in [&mut model.denoiser.pointer_head.subject_start_query,&mut model.denoiser.pointer_head.subject_end_query,
        &mut model.denoiser.pointer_head.object_start_query,&mut model.denoiser.pointer_head.object_end_query] {
        query.weight=Param::from_tensor(Tensor::zeros([hidden,hidden],&device));
    }
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(i,s)|(s,i)).collect();
    let example=prepare_example(fixture_record("validation",0),&tokenizer,&labels,4096).unwrap().unwrap();
    assert_eq!(example.candidate_pairs,vec![(0,1)]);
    let provided=vec![EntityMentions {id:"e0".into(),mentions:vec![SpanInput {start_byte:0,end_byte:5}]},EntityMentions {id:"e1".into(),mentions:vec![SpanInput {start_byte:14,end_byte:18}]}];
        let (_,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let mut extractor=Extractor::new(config.clone(),model.clone(),tokenizer,device.clone()).unwrap();
        extractor.entity_facts=Some(crate::guidance::record_facts(&example.record));
        let extraction=extractor.extract_mode("same",example.record.text.as_bytes(),Some(&provided),ExtractionMode::ProvidedEntities).unwrap();
        assert_eq!(extraction.slots.len(),2,"the unrated reverse pair must remain in the inference graph");
        assert_eq!(extraction_counts(&example,&extraction,&config),[1,0,0],"the unknown reverse prediction is not a negative");
        use rayon::prelude::*;
        let parallel = dre_relations::factor_constraints::inference_cpu_pool().install(|| {
            (0..2).into_par_iter().map(|_|extractor.extract_mode("same",example.record.text.as_bytes(),Some(&provided),ExtractionMode::ProvidedEntities).unwrap()).collect::<Vec<_>>()
        });
        assert!(parallel.iter().all(|output| output.slots == extraction.slots),"parallel extraction preserves every posterior/report");
        let (_,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let report=crate::eval::production_validation::extraction_validation(&model,&config,&[example.clone(),example.clone()],tokenizer,ExtractionMode::ProvidedEntities,&device).unwrap();
        let counts=extraction_counts(&example,&extraction,&config);
        assert_eq!(report["counts"],json!(counts.map(|n|n*2)));
        assert!(report["modes"].get("proposed_entities").is_some());
            let limits=ProductionOptions::default().packing_limits(&config);
            let tokenizer=||TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap().1;
            let serial=calibration_examples(&model,&config,std::slice::from_ref(&example),tokenizer(),2,&limits,3,&device).unwrap();
            let parallel=calibration_examples(&model,&config,&[example.clone(),example.clone()],tokenizer(),2,&limits,3,&device).unwrap();
            let expected:Vec<_>=serial.iter().chain(&serial).collect();
            assert_eq!(serde_json::to_value(parallel).unwrap(),serde_json::to_value(expected).unwrap(),
                "parallel calibration preserves row order and every raw posterior");
}

struct ParameterSnapshot {path:Vec<String>,values:BTreeMap<String,Vec<f32>>}
impl ModuleVisitor for ParameterSnapshot {
    fn enter_module(&mut self,name:&str,_container_type:&str){self.path.push(name.into());}
    fn exit_module(&mut self,_name:&str,_container_type:&str){self.path.pop();}
    fn visit_float<const D:usize>(&mut self,p:&Param<Tensor<D>>){self.values.insert(self.path.join("."),host(p.val()));}
}
fn parameters(model:&RelationExtractor)->BTreeMap<String,Vec<f32>> {
    let mut snapshot=ParameterSnapshot {path:vec![],values:BTreeMap::new()};model.visit(&mut snapshot);snapshot.values
}

fn replay_step(mut model:RelationExtractor,mut optimizer:ModuleOptimizer,config:&RelationExtractorConfig,
    loader:&mut Loader,state:&mut ResumeState,device:&Device)->(RelationExtractor,ModuleOptimizer,Vec<f32>) {
    model.pairs=pair_parameters_for_phase(model.pairs,2);
    let examples=loader.next_batch(2).unwrap();assert!(!examples.is_empty());
    let physical=phase2_plans(&examples,config,&state.packing,state.next_step,state.rng_seed).unwrap();assert_eq!(physical.len(),1);
    device.seed(seed(state.rng_seed,state.next_step,0));
    let objective=phase2_objective(&model,config,&examples,&physical[0],state.next_step,state.rng_seed,state.consumed_tokens,0,3,examples.len(),device).unwrap();
    let loss=objective.total;
    let parts=host(Tensor::cat(vec![loss.clone().inner(),objective.joint_nll.inner(),objective.evidence.inner(),
        objective.pointer.inner(),objective.mention.inner(),objective.energy.inner(),objective.boundary_pair.inner(),
        objective.fact_output.inner(),objective.duplicate_fact.inner(),objective.same_entity.inner()],0));
    assert!(parts.iter().all(|value|value.is_finite()) && parts[0]>0.0);
    let gradients=GradientsParams::from_grads(loss.backward(),&model);
    let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);assert!(norm.is_finite() && norm>0.0);
    let lr=config.train.optimizer.learning_rate_at(state.next_step,state.total_steps);
    let rate=super::super::production_import::module_learning_rate(lr,1e-5,config.train.optimizer.learning_rate);
    let model=optimizer.step(rate,model,gradients);
    state.next_step+=1;
    state.consumed_tokens+=objective.tokens as u64;
    (model,optimizer,parts)
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn source_pointer_energy_resume_replays_next_loss_and_every_parameter() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let root=std::env::temp_dir().join(format!("dre-review-replay-{}",std::process::id()));
    let data=root.join("prepared/klue/en");std::fs::create_dir_all(&data).unwrap();
    let records:String=(0..12).map(|id|serde_json::to_string(&fixture_record("train",id)).unwrap()+"\n").collect();
    std::fs::write(data.join("train.jsonl"),records).unwrap();
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let config=fixture_config(&files,&tokenizer);
    let loader_config=LoaderConfig {prepared_root:root.join("prepared"),checked_root:root.join("checked"),tokenizer_config:crate::fixture_tokenizer_config(),
        train_indefinitely:false,allocation_recovery:None,
        max_tokens:4096,documents_per_batch:2,tokens_per_batch:0,workers:1,seed:17,warm_start_tokens:0,phase1_consolidation_tokens:1000,phase2_consolidation_tokens:1000};
    let mut loader=Loader::new(loader_config,&config.ontology).unwrap();
    let device=gpu_device().autodiff();device.seed(8081);
    let mut model=config.init(&device).unwrap();model.visit(&mut InitializeParameters);
    let initial=parameters(&model);
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.05).init();
    let mut state=ResumeState {version:5,next_step:0,total_steps:8,phase1_steps:0,phase1_finished_at:Some(0),elapsed_seconds:0.0,
        consumed_tokens:0,rng_seed:8081,accumulation:1,batch_documents:2,
        batch_tokens:0,schedule_changes:vec![],recorded_options:Value::Null,
        nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,nonfinite_gradient_batch:None,nonfinite_gradient_recovery_changes:vec![],
        excluded_nonfinite_batches:vec![],
        indefinite_continuation:None,
        packing:MicrobatchLimits {row_tokens:128,row_slots:64,max_padded_tokens:512,max_padded_slots:128,length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),best_f1:None,baseline_best_f1:Some(0.99),selection_phase:None,selection_mode:ExtractionMode::ProposedEntities,latest_f1:None,
        loader:Value::Null,
        validation_identity:"review-replay-native-validation".into(),validation_per_shard:1,token_budget_schedule:false};
    for _ in 0..2 {(model,optimizer,_)=replay_step(model,optimizer,&config,&mut loader,&mut state,&device);}
    let trained=parameters(&model);
    for (path,value) in &trained {
        if path.starts_with("pairs.") {assert_eq!(value,&initial[path],"phase2 pair parameters must stay fixed: {path}");}
    }
    for prefix in ["denoiser.pointer_head.subject_start_query","encoder","denoiser.relation_head"] {
        assert!(trained.iter().any(|(path,value)|path.starts_with(prefix) && initial[path]!=*value),"real updates required for {prefix}");
    }
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(i,label)|(label,i)).collect();
    let diagnostic_examples=vec![prepare_example(fixture_record("train",0),&tokenizer,&labels,4096).unwrap().unwrap()];
    let diagnostic_plans=phase2_plans(&diagnostic_examples,&config,&state.packing,state.next_step,state.rng_seed).unwrap();
    let recovery=super::super::production_recovery::AllocationRecovery::install(root.join("diagnostic-allocation.json"),Default::default());
    let mut component_metrics=File::create(root.join("component-gradients.jsonl")).unwrap();
    let diagnostic=gradient_diagnostics::component_norms(&model,&config,&diagnostic_examples,&diagnostic_plans,
        &state,3,&recovery,&device,&mut component_metrics).unwrap();
    for component in gradient_diagnostics::COMPONENTS {
        let norm=diagnostic[component]["gradient_norm"].as_f64().unwrap();
        assert!(norm.is_finite() && norm>=0.0,"component gradient must be finite: {diagnostic}");
    }
    assert!(diagnostic["relation"]["gradient_norm"].as_f64().unwrap()>0.0);
    assert_eq!(trained,parameters(&model),"automatic diagnostics must not update any model parameter");
    drop(recovery);
    assert!(!state.record_selection(1,0.99));
    assert!(state.record_selection(2,0.2),"a lower phase-2 extraction score must beat the non-deployable baseline");
    state.loader=loader_snapshot(&loader,&root.join("latest/tokenizer.json")).unwrap();
    save_production_bundle(&root,"best",&model,&config,&files,&optimizer,&state,None).unwrap();
    let selected=load_bundle(&root.join("best"),&device).unwrap();
    assert_eq!(selected.manifest.phase,2);
    assert_eq!(selected.manifest.ablation_switches["selection_phase"],"2");
    assert_eq!(selected.manifest.ablation_switches["selection_mode"],"proposed_entities");
    assert_eq!(read_resume(&root.join("best")).unwrap().best_f1,Some(0.2));
    state.loader=loader_snapshot(&loader,&root.join("latest/tokenizer.json")).unwrap();
    save_production_bundle(&root,"latest",&model,&config,&files,&optimizer,&state,None).unwrap();
    let bundle=load_bundle(&root.join("latest"),&device).unwrap();
    let mut restored_state=read_resume(&root.join("latest")).unwrap();
    let snapshot:LoaderState=serde_json::from_value(restored_state.loader.clone()).unwrap();
    let mut restored_loader=Loader::restore(snapshot.config.clone(),&bundle.config.ontology,snapshot).unwrap();
    let restored_optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.05).init();
    let restored_optimizer=restored_optimizer.load(root.join("latest").join(OPTIMIZER_FILE)).unwrap();
    let (uninterrupted,_,loss)=replay_step(model,optimizer,&config,&mut loader,&mut state,&device);
    let (resumed,_,replayed_loss)=replay_step(bundle.model,restored_optimizer,&bundle.config,&mut restored_loader,&mut restored_state,&device);
    assert_eq!(loss,replayed_loss,"step N+1 total and every component must replay exactly");
    assert_eq!(parameters(&uninterrupted),parameters(&resumed),"every parameter, not only one baseline tensor, must replay exactly");
    assert_eq!(loader.snapshot().pending,restored_loader.snapshot().pending);
    std::fs::remove_dir_all(root).unwrap();
}

/// Source selection reads real resume metadata, but must not initialize a model or GPU.
fn write_source_selection_resume(options:&ProductionOptions,applied:Option<&Phase2Restart>) {
    let mut state=ResumeState {
        version:5,next_step:120,total_steps:200,phase1_steps:100,phase1_finished_at:Some(100),
        elapsed_seconds:12.0,consumed_tokens:1000,rng_seed:options.seed,
        accumulation:options.accumulation,batch_documents:options.batch_documents,
        packing:MicrobatchLimits {row_tokens:512,row_slots:512,max_padded_tokens:8192,max_padded_slots:2048,
            length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),best_f1:Some(0.2),baseline_best_f1:Some(0.4),
        selection_phase:Some(2),selection_mode:options.selection_mode,latest_f1:Some(0.2),
        loader:Value::Null,
        validation_identity:"source-selection-cpu-fixture".into(),validation_per_shard:options.validation_per_shard,
        token_budget_schedule:!options.trial,batch_tokens:options.batch_tokens,
        schedule_changes:vec![],recorded_options:serde_json::to_value(options).unwrap(),
        nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,nonfinite_gradient_batch:None,nonfinite_gradient_recovery_changes:vec![],
        excluded_nonfinite_batches:vec![],
        indefinite_continuation:None,
    };
    if let Some(restart)=applied {
        state.schedule_changes.push(super::super::production_checkpoint::ScheduleChange {
            step:100,phase1_finished_at:100,reason:restart.reason.clone(),
            checkpoint:restart.checkpoint.display().to_string(),old_options:Value::Null,
            new_options:json!({"phase2_restart":restart}),remaining_tokens:restart.remaining_tokens,
            phase2_steps:100,initial_learning_rate:2e-4,
            token_learning_rate:None,
            continue_learning_rate:false,
        });
    }
    let latest=options.output.join("latest");
    std::fs::create_dir_all(&latest).unwrap();
    std::fs::write(latest.join(super::super::production_checkpoint::RESUME_FILE),
        serde_json::to_vec(&state).unwrap()).unwrap();
}

#[test]
fn resume_source_selection_new_explicit_checkpoint_wins_existing_latest() {
    let root=std::env::temp_dir().join(format!("dre-new-resume-source-{}",std::process::id()));
    let source=root.join("preserved-phase2");
    let options=ProductionOptions {
        output:root.clone(),phase2_restart:Some(Phase2Restart {
            checkpoint:source.clone(),reason:"use preserved phase-2 state".into(),remaining_tokens:10000,trial_steps:None,
        }),..Default::default()
    };
    write_source_selection_resume(&options,None);
    assert!(select_resume_checkpoint(&options).is_err(),"an existing latest must not hide a missing explicit source");
    std::fs::write(&source,b"not a checkpoint directory").unwrap();
    assert!(select_resume_checkpoint(&options).is_err(),"an explicit regular file is not a checkpoint directory");
    std::fs::remove_file(&source).unwrap();
    std::fs::create_dir(&source).unwrap();
    assert_eq!(select_resume_checkpoint(&options).unwrap(),source,
        "a new restart must load its explicit source, not the already existing output/latest");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn resume_source_selection_applied_request_uses_latest_after_historical_source_is_gone() {
    let root=std::env::temp_dir().join(format!("dre-applied-resume-source-{}",std::process::id()));
    let source=root.join("retired-source");
    let mut options=ProductionOptions {
        output:root.clone(),phase2_restart:Some(Phase2Restart {
            checkpoint:source.clone(),reason:"already applied restart".into(),remaining_tokens:10000,trial_steps:None,
        }),..Default::default()
    };
    write_source_selection_resume(&options,options.phase2_restart.as_ref());
    assert!(!source.exists());
    assert_eq!(select_resume_checkpoint(&options).unwrap(),root.join("latest"),
        "an identical applied request must resume new progress without reopening the historical source");
    options.phase2_restart.as_mut().unwrap().remaining_tokens+=1;
    assert!(select_resume_checkpoint(&options).is_err(),"changing the request creates a new restart even at the same source path");
    std::fs::create_dir(&source).unwrap();
    assert_eq!(select_resume_checkpoint(&options).unwrap(),source,
        "a changed request must select its source instead of continuing latest");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn resume_source_selection_without_request_uses_output_latest() {
    let root=std::env::temp_dir().join(format!("dre-ordinary-resume-source-{}",std::process::id()));
    let options=ProductionOptions {output:root.clone(),..Default::default()};
    assert_eq!(select_resume_checkpoint(&options).unwrap(),root.join("latest"),
        "a fresh run without a request keeps the ordinary latest path");
    let historical=Phase2Restart {
        checkpoint:root.join("retired-source"),reason:"historical restart".into(),remaining_tokens:10000,trial_steps:None,
    };
    write_source_selection_resume(&options,Some(&historical));
    assert_eq!(select_resume_checkpoint(&options).unwrap(),root.join("latest"),
        "historical restart metadata must not override an ordinary latest resume");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn resume_loader_tokenizer_rebind_uses_selected_bundle_without_changing_loader_progress() {
    let root=std::env::temp_dir().join(format!("dre-loader-tokenizer-rebind-{}",std::process::id()));
    let data=root.join("prepared/klue/en");
    std::fs::create_dir_all(&data).unwrap();
    let records:String=(0..8).map(|id|serde_json::to_string(&fixture_record("train",id)).unwrap()+"\n").collect();
    std::fs::write(data.join("train.jsonl"),records).unwrap();
    let options=ProductionOptions {output:root.join("output"),..Default::default()};
    write_source_selection_resume(&options,None);
    let mut state=read_resume(&options.output.join("latest")).unwrap();
    let ontology=OntologyConfig::new(vec!["NO_RELATION".into(),"klue:works".into(),"klue:other".into()],"NO_RELATION".into());
    let loader_config=LoaderConfig {
        prepared_root:root.join("prepared"),checked_root:root.join("checked"),
        tokenizer_config:crate::fixture_tokenizer_config(),train_indefinitely:false,allocation_recovery:None,
        max_tokens:4096,documents_per_batch:2,tokens_per_batch:0,workers:1,seed:17,
        warm_start_tokens:0,phase1_consolidation_tokens:1000,phase2_consolidation_tokens:1000,
    };
    let mut loader=Loader::new(loader_config,&ontology).unwrap();
    assert_eq!(loader.next_batch(2).unwrap().len(),2);
    let mut saved_loader=loader.snapshot();
    assert!(!saved_loader.pending.is_empty(),"rebind must retain a real pending bucketing pool");
    saved_loader.config.tokenizer_config=root.join("removed-original-bundle/tokenizer.json");
    assert!(!saved_loader.config.tokenizer_config.exists());
    state.loader=serde_json::to_value(&saved_loader).unwrap();
    let before=serde_json::to_value(&state).unwrap();

    // Copy and verify tokenizer artifacts only: this fixture never creates model tensors.
    let selected=root.join("selected-bundle");
    std::fs::create_dir(&selected).unwrap();
    let (files,_)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let model_name=files.model_file_name();
    std::fs::write(selected.join(&model_name),&files.model_bytes).unwrap();
    let mut tokenizer_config=files.config.clone();
    tokenizer_config.model_file=model_name;
    let selected_tokenizer=selected.join(TOKENIZER_CONFIG_FILE);
    std::fs::write(&selected_tokenizer,serde_json::to_vec(&tokenizer_config).unwrap()).unwrap();
    TokenizerFiles::read(&selected_tokenizer).expect("selected tokenizer artifacts satisfy their checksum contract");

    rebind_loader_tokenizer(&mut state,&selected_tokenizer).unwrap();
    let mut expected=before;
    expected["loader"]["config"]["tokenizer_config"]=json!(&selected_tokenizer);
    assert_eq!(serde_json::to_value(&state).unwrap(),expected,
        "rebind may change only the loader tokenizer path, not resume, RNG, schedule or pending metadata");
    let rebound:LoaderState=serde_json::from_value(state.loader).unwrap();
    let mut restored=Loader::restore(rebound.config.clone(),&ontology,rebound).unwrap();
    let expected_batch=loader.next_batch(2).unwrap();
    let actual_batch=restored.next_batch(2).unwrap();
    assert_eq!(actual_batch.len(),expected_batch.len());
    for (actual,expected) in actual_batch.iter().zip(&expected_batch) {
        assert_eq!(actual.record,expected.record);
        assert_eq!(actual.tokenized.ids(),expected.tokenized.ids());
        assert_eq!(actual.entities,expected.entities);
        assert_eq!(actual.gold,expected.gold);
        assert_eq!(actual.candidate_pairs,expected.candidate_pairs);
    }
    let mut expected_progress=loader.snapshot();
    expected_progress.config.tokenizer_config=selected_tokenizer;
    assert_eq!(restored.snapshot(),expected_progress,"relocation must preserve the next delivered batch and loader state");
    drop(loader);
    drop(restored);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn experiment_request_selection_is_separate_and_exclusive_cpu() {
    let root=std::env::temp_dir().join(format!("dre-experiment-source-{}",std::process::id()));
    let source=root.join("source/latest");
    std::fs::create_dir_all(&source).unwrap();
    let mut options=ProductionOptions {output:root.join("runs/exp/arm"),experiment_start:Some(Phase2Restart {
        checkpoint:source.clone(),reason:"joint source pointer experiment".into(),remaining_tokens:2_000_000,trial_steps:None,
    }),selection_mode:ExtractionMode::ProposedEntities,..Default::default()};
    assert_eq!(select_resume_checkpoint(&options).unwrap(),source);
    write_source_selection_resume(&options,None);
    let latest=options.output.join("latest");
    let mut state=read_resume(&latest).unwrap();
    state.schedule_changes.push(super::super::production_checkpoint::ScheduleChange {
        step:120,phase1_finished_at:100,reason:"recorded objective".into(),
        checkpoint:source.display().to_string(),old_options:Value::Null,
        new_options:serde_json::to_value(&options).unwrap(),remaining_tokens:2_000_000,
        phase2_steps:62,initial_learning_rate:1e-4,
        token_learning_rate:None,
        continue_learning_rate:false,
    });
    std::fs::write(latest.join(super::super::production_checkpoint::RESUME_FILE),serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(select_resume_checkpoint(&options).unwrap(),latest);
    options.output=root.join("runs/exp/../prod");
    assert!(select_resume_checkpoint(&options).is_err());
    for name in ["latest","best","preserved-2428"] {
        options.output=root.join("runs/prod").join(name);
        assert!(select_resume_checkpoint(&options).is_err(),"protected destination {name}");
    }
    options.output=root.join("runs/prod/e2e-new");
    assert_eq!(select_resume_checkpoint(&options).unwrap(),source);
    #[cfg(unix)] {
        let alias=root.join("runs/prod/e2e-alias");
        std::os::unix::fs::symlink(root.join("source"),&alias).unwrap();
        options.output=alias;
        assert!(select_resume_checkpoint(&options).is_err());
    }
    options.output=root.join("runs/exp/arm");
    options.phase2_restart=options.experiment_start.clone();
    assert!(select_resume_checkpoint(&options).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn exp004_options_have_no_shortlist_or_old_pointer_mode() {
    let options=ProductionOptions::default();
    let value=serde_json::to_value(&options).unwrap();
    for name in ["span_loss_weight","span_balance_exhaustive","joint_span_scorer","proposal_max_spans",
        "proposal_min_confidence","masked_pointer_training","selection_proposal_max_spans","bank_aware_adaptation","adaptive_refinement"] {
        assert!(value.get(name).is_none());
        let mut obsolete=value.clone();obsolete[name]=json!(true);
        assert!(serde_json::from_value::<ProductionOptions>(obsolete).is_err());
    }
}

#[test]
fn experiment_lr_restart_is_token_indexed_cpu() {
    let root=std::env::temp_dir().join(format!("dre-token-lr-{}",std::process::id()));
    let options=ProductionOptions {output:root.clone(),..Default::default()};
    write_source_selection_resume(&options,None);
    let mut state=read_resume(&root.join("latest")).unwrap();
    let mut optimizer=crate::config::OptimizerConfig::new();
    optimizer.learning_rate=2e-4;
    optimizer.final_learning_rate_fraction=0.1;
    let request=LearningRateRestart {peak_learning_rate:2e-4,warmup_tokens:100};
    request.validate(1000,2e-5).unwrap();
    assert!(LearningRateRestart {warmup_tokens:0,..request.clone()}.validate(1000,2e-5).is_err());
    assert!(LearningRateRestart {warmup_tokens:1000,..request.clone()}.validate(1000,2e-5).is_err());
    state.schedule_changes.push(super::super::production_checkpoint::ScheduleChange {
        step:120,phase1_finished_at:100,reason:"explicit token LR reset".into(),checkpoint:"copied".into(),
        old_options:Value::Null,new_options:json!({"experiment_learning_rate_restart":request}),
        remaining_tokens:1000,phase2_steps:10,initial_learning_rate:2e-5,
        continue_learning_rate:false,
        token_learning_rate:Some(super::super::production_checkpoint::TokenLearningRateSchedule {
            start_consumed_tokens:5000,peak_learning_rate:2e-4,warmup_tokens:100,a5_parameter_groups:None,
        }),
    });
    for (tokens,expected) in [(5000,2e-5),(5050,1.1e-4),(5100,2e-4),(5550,1.1e-4),(6000,2e-5),(6100,2e-5)] {
        state.consumed_tokens=tokens;
        assert!((state.learning_rate(&optimizer,120)-expected).abs()<1e-15);
        assert_eq!(state.learning_rate(&optimizer,120),state.learning_rate(&optimizer,9999),"tokens, not estimated steps, index the reset");
        let restored:ResumeState=serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
        assert_eq!(restored.learning_rate(&optimizer,120),state.learning_rate(&optimizer,120));
    }
    std::fs::remove_dir_all(root).unwrap();
}


#[test]
fn update_checkpoint_interval_overrides_minutes_and_keeps_legacy_records_cpu() {
    let mut options=ProductionOptions {checkpoint_minutes:1.0,..Default::default()};
    assert!(!options.checkpoint_due(25,59.0));
    assert!(options.checkpoint_due(1,60.0));
    let legacy=serde_json::to_value(&options).unwrap();
    assert!(legacy.get("checkpoint_steps").is_none());
    options.checkpoint_steps=Some(25);
    assert!(!options.checkpoint_due(24,3600.0));
    assert!(options.checkpoint_due(25,0.0));
    let restored:ProductionOptions=serde_json::from_value(serde_json::to_value(&options).unwrap()).unwrap();
    assert_eq!(restored.checkpoint_steps,Some(25));
    assert_eq!(serde_json::from_value::<ProductionOptions>(legacy).unwrap().checkpoint_steps,None);
}


#[test]
fn experiment_lr_continuation_preserves_token_curve_without_new_warmup_cpu() {
    let root=std::env::temp_dir().join(format!("dre-token-lr-continue-{}",std::process::id()));
    let mut options=ProductionOptions {output:root.clone(),..Default::default()};
    assert!(serde_json::to_value(&options).unwrap().get("experiment_learning_rate_continue").is_none());
    write_source_selection_resume(&options,None);
    let mut source=read_resume(&root.join("latest")).unwrap();
    let mut optimizer=crate::config::OptimizerConfig::new();
    optimizer.learning_rate=2e-4;optimizer.final_learning_rate_fraction=0.1;
    source.consumed_tokens=5350;
    source.schedule_changes.push(super::super::production_checkpoint::ScheduleChange {
        step:100,phase1_finished_at:100,reason:"existing token curve".into(),checkpoint:"source".into(),
        old_options:Value::Null,new_options:Value::Null,remaining_tokens:1000,phase2_steps:100,
        initial_learning_rate:2e-5,continue_learning_rate:false,
        token_learning_rate:Some(super::super::production_checkpoint::TokenLearningRateSchedule {
            start_consumed_tokens:5000,peak_learning_rate:2e-4,warmup_tokens:100,a5_parameter_groups:None,
        }),
    });
    options.experiment_learning_rate_continue=true;
    assert!(options.restart_request().is_err());
    options.experiment_start=Some(Phase2Restart {checkpoint:root.join("latest"),reason:"new output, same curve".into(),
        remaining_tokens:650,trial_steps:None});
    assert!(options.restart_request().is_ok());
    assert!(options.validate_learning_rate_continuation(&source,650).is_ok());
    assert!(options.validate_learning_rate_continuation(&source,651).is_err());
    options.experiment_learning_rate_restart=Some(LearningRateRestart {peak_learning_rate:2e-4,warmup_tokens:10});
    assert!(options.restart_request().is_err());
    options.experiment_learning_rate_restart=None;
    let mut continued=source.clone();
    continued.schedule_changes.push(super::super::production_checkpoint::ScheduleChange {
        step:120,phase1_finished_at:100,reason:"new output, same curve".into(),checkpoint:"copied".into(),
        old_options:Value::Null,new_options:serde_json::to_value(&options).unwrap(),remaining_tokens:650,
        phase2_steps:65,initial_learning_rate:source.learning_rate(&optimizer,120),
        continue_learning_rate:true,token_learning_rate:None,
    });
    for tokens in [5350,5400,5550,5999,6000,6100] {
        source.consumed_tokens=tokens;continued.consumed_tokens=tokens;
        assert_eq!(source.learning_rate(&optimizer,120),continued.learning_rate(&optimizer,9999));
        let restored:ResumeState=serde_json::from_value(serde_json::to_value(&continued).unwrap()).unwrap();
        assert_eq!(source.learning_rate(&optimizer,120),restored.learning_rate(&optimizer,130));
    }
    let mut legacy=serde_json::to_value(&source.schedule_changes[0]).unwrap();
    assert!(legacy.get("continue_learning_rate").is_none());
    legacy.as_object_mut().unwrap().remove("token_learning_rate");
    assert!(!serde_json::from_value::<super::super::production_checkpoint::ScheduleChange>(legacy).unwrap().continue_learning_rate);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn exp004_normal_resume_rejects_legacy_and_retired_schedule_state() {
    let root=std::env::temp_dir().join(format!("dre-exp004-resume-{}",std::process::id()));
    let options=ProductionOptions {output:root.clone(),..Default::default()};
    write_source_selection_resume(&options,None);
    let path=root.join("latest").join(super::super::production_checkpoint::RESUME_FILE);
    let mut value:Value=serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    value["version"]=json!(4);
    std::fs::write(&path,serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(read_resume(&root.join("latest")).is_err());
    value["version"]=json!(5);
    value["self_conditioning"]=json!({});
    std::fs::write(&path,serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(read_resume(&root.join("latest")).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn exp004_document_cap_options_are_recorded_and_checked_on_native_resume_cpu() {
    let root=std::env::temp_dir().join(format!("dre-document-cap-options-{}",std::process::id()));
    let mut options=ProductionOptions {output:root.clone(),batch_tokens:8192,..Default::default()};
    assert_eq!(options.max_documents_per_microbatch,None);
    assert!(serde_json::to_value(&options).unwrap().get("max_documents_per_microbatch").is_none());
    assert!(options.validate_document_cap_resume(&json!({})).is_ok(),"older uncapped native options remain uncapped");
    options.max_documents_per_microbatch=Some(0);
    assert!(options.restart_request().is_err());
    options.max_documents_per_microbatch=Some(64);
    assert!(options.restart_request().is_ok());
    let encoded=serde_json::to_value(&options).unwrap();
    assert_eq!(encoded["max_documents_per_microbatch"],64);assert_eq!(encoded["batch_tokens"],8192);
    let decoded:ProductionOptions=serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(decoded.max_documents_per_microbatch,Some(64));assert_eq!(decoded.batch_tokens,8192);
    assert!(decoded.validate_document_cap_resume(&encoded).is_ok());
    write_source_selection_resume(&options,None);
    let restored=read_resume(&root.join("latest")).unwrap();
    assert_eq!(restored.recorded_options["max_documents_per_microbatch"],64);
    assert!(options.validate_document_cap_resume(&restored.recorded_options).is_ok());
    options.max_documents_per_microbatch=Some(32);
    assert!(options.validate_document_cap_resume(&restored.recorded_options).is_err());
    options.max_documents_per_microbatch=None;
    assert!(options.validate_document_cap_resume(&restored.recorded_options).is_err());
    assert!(decoded.validate_document_cap_resume(&json!({})).is_err(),
        "enabling a cap is a recorded restart, not a silent exact-resume layout change");
    std::fs::remove_dir_all(root).unwrap();
}

fn validation_size_fixture(name:&str)->(PathBuf,ProductionOptions,RelationExtractorConfig,ResumeState) {
    let root=std::env::temp_dir().join(format!("dre-validation-size-{name}-{}",std::process::id()));
    let data=root.join("prepared/klue/en");
    std::fs::create_dir_all(&data).unwrap();
    for split in ["train","validation"] {
        let records:String=(0..8).map(|id|serde_json::to_string(&fixture_record(split,id)).unwrap()+"\n").collect();
        std::fs::write(data.join(format!("{split}.jsonl")),records).unwrap();
    }
    let options=ProductionOptions {output:root.join("runs/exp/validation-size"),
        prepared_root:root.join("prepared"),checked_root:root.join("checked"),
        tokenizer:crate::fixture_tokenizer_config(),workers:1,batch_documents:2,batch_tokens:8192,
        warm_start_tokens:0,phase1_consolidation_tokens:1000,phase2_consolidation_tokens:1000,
        ..Default::default()};
    let (files,tokenizer)=TokenizerFiles::read(&options.tokenizer).unwrap();
    let config=fixture_config(&files,&tokenizer);
    write_source_selection_resume(&options,None);
    let mut state=read_resume(&options.output.join("latest")).unwrap();
    let mut loader=Loader::new(options.loader_config(),&config.ontology).unwrap();
    assert!(!loader.next_batch(2).unwrap().is_empty());
    state.loader=serde_json::to_value(loader.snapshot()).unwrap();
    (root,options,config,state)
}

#[test]
fn validation_size_ordinary_resume_rejects_changed_value_cpu() {
    let (root,mut options,_,state)=validation_size_fixture("ordinary");
    assert!(options.validate_validation_resume(&state,false).is_ok());
    options.validation_per_shard=2;
    assert!(options.validate_validation_resume(&state,false).unwrap_err().contains("experiment_start"));
    options.experiment_start=Some(Phase2Restart {checkpoint:root.join("source/latest"),
        reason:"already recorded request".into(),remaining_tokens:1000,trial_steps:None});
    assert!(options.validate_validation_resume(&state,false).is_err(),
        "keeping an already applied experiment_start in options is not a new restart");
    options.validation_per_shard=0;
    assert!(options.validate_validation_resume(&state,true).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn validation_size_phase2_restart_alone_rejects_changed_value_cpu() {
    let (root,mut options,config,mut state)=validation_size_fixture("phase2");
    options.validation_per_shard=2;
    options.phase2_restart=Some(Phase2Restart {checkpoint:root.join("source/latest"),
        reason:"batching only".into(),remaining_tokens:1000,trial_steps:None});
    let before=serde_json::to_value(&state).unwrap();
    assert!(apply_phase2_restart(&mut state,&config,&options,Value::Null).unwrap_err().contains("experiment_start"));
    assert_eq!(serde_json::to_value(&state).unwrap(),before);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn validation_size_recorded_restart_updates_state_and_resets_selection_cpu() {
    let (root,mut options,config,mut state)=validation_size_fixture("recorded");
    let source=state.clone();
    let source_path=root.join("source/latest");
    std::fs::create_dir_all(&source_path).unwrap();
    options.validation_per_shard=2;
    options.experiment_start=Some(Phase2Restart {checkpoint:source_path,
        reason:"smaller native validation cohort".into(),remaining_tokens:1000,trial_steps:None});
    let mut old_options=state.recorded_options.clone();
    old_options["validation_per_shard"]=json!(999);
    options.validate_validation_resume(&state,true).unwrap();
    apply_phase2_restart(&mut state,&config,&options,old_options).unwrap();
    assert_eq!(state.validation_per_shard,2);
    assert!(state.validation_identity.is_empty());
    assert_eq!(state.best_f1,None);
    assert_eq!(state.baseline_best_f1,None);
    assert_eq!(state.latest_f1,None);
    assert_eq!(state.selection_phase,None);
    assert_eq!(state.selection_mode,source.selection_mode);
    assert_eq!(state.next_step,source.next_step);
    assert_eq!(state.consumed_tokens,source.consumed_tokens);
    assert_eq!(state.rng_seed,source.rng_seed);
    assert_eq!(state.elapsed_seconds,source.elapsed_seconds);
    let before:LoaderState=serde_json::from_value(source.loader.clone()).unwrap();
    let after:LoaderState=serde_json::from_value(state.loader.clone()).unwrap();
    assert_eq!(after.positions,before.positions);
    assert_eq!(after.pending,before.pending);
    assert_eq!(after.rng_state,before.rng_state);
    let change=state.schedule_changes.last().unwrap();
    assert_eq!(change.old_options["validation_per_shard"],8,"record the actual source state, not stale options");
    assert_eq!(change.new_options["validation_per_shard"],2);
    assert_eq!(state.recorded_options["validation_per_shard"],2);
    let restored:ResumeState=serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
    assert_eq!(restored.validation_per_shard,2);
    assert!(restored.validation_identity.is_empty());
    options.validate_validation_resume(&restored,false).unwrap();
    let validation=fixed_validation(&options.loader_config(),&config.ontology,state.validation_per_shard).unwrap();
    let (native,checked):(Vec<_>,Vec<_>)=validation.examples.into_iter().partition(|example|example.record.split=="validation");
    assert_eq!(native.len(),2);
    state.validation_identity=fixed_validation_identity(&native,&checked).unwrap();
    assert!(!state.validation_identity.is_empty());
    restore_best_selection(&mut state,&source).unwrap();
    assert_eq!(state.best_f1,None,"a previous output best cannot restore the old cohort's score");
    assert!(state.record_selection(2,0.0),"the first new-cohort result selects best even below the old F1");
    options.validation_per_shard=1;
    assert!(options.validate_validation_resume(&state,false).is_err(),"the applied request cannot change the cohort again");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn validation_size_best_restore_requires_matching_size_and_identity_cpu() {
    let (root,_,_,mut state)=validation_size_fixture("best");
    let mut saved=state.clone();
    saved.best_f1=Some(0.9);
    saved.validation_per_shard=2;
    restore_best_selection(&mut state,&saved).unwrap();
    assert_eq!(state.best_f1,Some(0.2),"even matching identity metadata cannot override a different configured size");
    saved.validation_per_shard=state.validation_per_shard;
    saved.validation_identity="another-cohort".into();
    restore_best_selection(&mut state,&saved).unwrap();
    assert_eq!(state.best_f1,Some(0.2),"equal document limits do not prove the cohort matches");
    saved.validation_identity=state.validation_identity.clone();
    restore_best_selection(&mut state,&saved).unwrap();
    assert_eq!(state.best_f1,Some(0.9),"ordinary same-cohort best restoration remains unchanged");
    saved.selection_mode=ExtractionMode::ProvidedEntities;
    assert!(restore_best_selection(&mut state,&saved).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn indefinite_conversion_preserves_trained_counters_stream_and_selection_cpu() {
    let root=std::env::temp_dir().join(format!("dre-indefinite-conversion-{}",std::process::id()));
    let original=ProductionOptions {output:root.clone(),..Default::default()};
    write_source_selection_resume(&original,None);
    let mut state=read_resume(&root.join("latest")).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(
        TextConfig::new("fixture.model".into(),"0".repeat(64),32),OntologyConfig::synthetic());
    let loader=LoaderState {version:1,config:original.loader_config(),labels:config.ontology.labels.clone(),
        shards:vec![],phase:2,stage:2,
        positions:vec![super::super::production_data::ShardPosition {shard_index:0,line_offset:5,
            byte_offset:91,completed_passes:3,documents:77,tokens:4096,..Default::default()}],
        rng_state:1234,phase_documents:77,phase_tokens:4096,stage_documents:77,stage_tokens:4096,
        realized:Default::default(),pending:vec![super::super::production_data::BufferedPosition {
            shard_index:0,byte_offset:91,phase:2,stage:2,sequence:88}],
        next_sequence:89,emitted_documents:76,emitted_tokens:4000,allocation_recovery:Default::default()};
    state.loader=serde_json::to_value(&loader).unwrap();
    let before=serde_json::to_value(&state).unwrap();
    let new_output=root.join("retrain");
    std::fs::create_dir_all(new_output.join("latest")).unwrap();
    std::fs::copy(root.join("latest/resume.json"),new_output.join("latest/resume.json")).unwrap();
    let options=ProductionOptions {output:new_output.clone(),train_indefinitely:true,indefinite_continuation:Some(IndefiniteContinuationRequest {
        checkpoint:new_output.join("latest"),reason:"explicit new-output retrain from imported checkpoint".into()}),..original};
    let mut wrong_source=options.clone();
    wrong_source.indefinite_continuation.as_mut().unwrap().checkpoint=root.clone();
    assert!(select_resume_checkpoint(&wrong_source).is_err(),"conversion must load current latest, never an arbitrary checkpoint string");
    apply_indefinite_continuation(&mut state,&config,&options).unwrap();
    let mut expected_loader=loader;expected_loader.config.train_indefinitely=true;
    expected_loader.config.allocation_recovery=options.loader_config().allocation_recovery;
    assert_eq!(state.loader,serde_json::to_value(expected_loader).unwrap());
    let mut after=serde_json::to_value(&state).unwrap();
    for key in ["loader","recorded_options","indefinite_continuation"] {
        after.as_object_mut().unwrap().remove(key);
    }
    let mut expected=before;
    for key in ["loader","recorded_options","indefinite_continuation"] {
        expected.as_object_mut().unwrap().remove(key);
    }
    assert_eq!(after,expected,"all trained counters, finite provenance and same-cohort selection state survive");
    assert_eq!(select_resume_checkpoint(&options).unwrap(),new_output.join("latest"));
    assert!(apply_indefinite_continuation(&mut state,&config,&options).is_err(),"ordinary resume must not recapture LR");
    let trained=serde_json::to_value(&state).unwrap();
    let replacement=root.join("replacement");
    let paths=super::super::production_import::relocate_v10_resume(&mut state,&config,&replacement).unwrap();
    assert_eq!(paths.previous_output,new_output);
    let relocated:ProductionOptions=serde_json::from_value(state.recorded_options.clone()).unwrap();
    let saved_loader:LoaderState=serde_json::from_value(state.loader.clone()).unwrap();
    assert_eq!(saved_loader.config,relocated.loader_config(),"the native loader must accept the relocated config exactly");
    let mut relocated_state=serde_json::to_value(&state).unwrap();
    let mut trained_state=trained.clone();
    for value in [&mut relocated_state,&mut trained_state] {
        for key in ["loader","recorded_options"] {value.as_object_mut().unwrap().remove(key);}
    }
    assert_eq!(relocated_state,trained_state,"captured LR, request, clocks, RNG and schedule history must not be recaptured");
    let mut saved_stream=state.loader.clone();
    let mut original_stream=trained["loader"].clone();
    for value in [&mut saved_stream,&mut original_stream] {
        for key in ["tokenizer_config","allocation_recovery"] {value["config"].as_object_mut().unwrap().remove(key);}
    }
    assert_eq!(saved_stream,original_stream,"positions, pending records, stream RNG and recovery decisions stay exact");
    std::fs::create_dir_all(replacement.join("latest")).unwrap();
    std::fs::write(replacement.join("latest/resume.json"),serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(select_resume_checkpoint(&relocated).unwrap(),replacement.join("latest"),
        "the historical indefinite request must select this imported latest without rereading its old source");
    relocated.validate_document_cap_resume(&state.recorded_options).unwrap();
    relocated.validate_validation_resume(&state,false).unwrap();
    assert!(!state.enable_nonfinite_gradient_recovery(&serde_json::to_value(&relocated).unwrap()).unwrap());
    assert!(!state.disable_checked_diagnostics(&serde_json::to_value(&relocated).unwrap()).unwrap());
    assert!(!state.extend_evaluation_interval(&serde_json::to_value(&relocated).unwrap()).unwrap());
    let mut changed=options;changed.trial=true;
    assert!(changed.restart_request().is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn indefinite_physical_document_cap_change_preserves_native_state_cpu() {
    let root=std::env::temp_dir().join(format!("dre-indefinite-physical-cap-{}",std::process::id()));
    let data=root.join("prepared/klue/en");
    std::fs::create_dir_all(&data).unwrap();
    let records:String=(0..64).map(|id| {
        let mut record=fixture_record("train",id);
        record.text.push_str(&" background".repeat(64));
        serde_json::to_string(&record).unwrap()+"\n"
    }).collect();
    std::fs::write(data.join("train.jsonl"),records).unwrap();
    let original=ProductionOptions {output:root.join("donor"),prepared_root:root.join("prepared"),
        checked_root:root.join("checked"),tokenizer:crate::fixture_tokenizer_config(),
        workers:1,batch_documents:2,batch_tokens:8192,max_documents_per_microbatch:Some(8),
        seed:0xf123_4567_89ab_cdef,learning_rate:0.0123,warm_start_tokens:0,
        phase1_consolidation_tokens:1000,phase2_consolidation_tokens:1_000_000,..Default::default()};
    let history=Phase2Restart {checkpoint:root.join("historical-source"),reason:"finite phase-2 history".into(),
        remaining_tokens:1_000_000,trial_steps:None};
    write_source_selection_resume(&original,Some(&history));
    let mut state=read_resume(&original.output.join("latest")).unwrap();
    let (files,tokenizer)=TokenizerFiles::read(&original.tokenizer).unwrap();
    let mut config=fixture_config(&files,&tokenizer);
    config.train.optimizer.learning_rate=original.learning_rate;
    state.packing=original.packing_limits(&config);
    let mut loader=Loader::new(original.loader_config(),&config.ontology).unwrap();
    assert!(!loader.next_batch(2).unwrap().is_empty());
    let snapshot=loader.snapshot();
    assert!(!snapshot.pending.is_empty(),"exercise committed pending records, not an empty loader");
    assert!(snapshot.rng_state>(1u64<<53),"retain raw integer RNG precision");
    state.loader=serde_json::to_value(snapshot).unwrap();
    let native_output=root.join("native");
    std::fs::create_dir_all(native_output.join("latest")).unwrap();
    let options=ProductionOptions {output:native_output.clone(),train_indefinitely:true,
        indefinite_continuation:Some(IndefiniteContinuationRequest {checkpoint:native_output.join("latest"),
            reason:"continue the imported trained stream".into()}),..original.clone()};
    let mut finite=state.clone();
    let finite_before=serde_json::to_vec(&finite).unwrap();
    let finite_change=ProductionOptions {max_documents_per_microbatch:Some(4),..original.clone()};
    let finite_current=serde_json::to_value(&finite_change).unwrap();
    assert_eq!(physical_document_cap_change(&finite.recorded_options,&finite_current),Some((8,4)));
    assert_eq!(apply_indefinite_physical_document_cap_change(&mut finite,&finite_current),None);
    assert_eq!(serde_json::to_vec(&finite).unwrap(),finite_before,"finite resumes must not acquire the native indefinite exception");
    apply_indefinite_continuation(&mut state,&config,&options).unwrap();
    let latest=native_output.join("latest");
    std::fs::write(latest.join(super::super::production_checkpoint::RESUME_FILE),serde_json::to_vec(&state).unwrap()).unwrap();
    drop(loader);
    std::fs::remove_dir_all(&original.output).unwrap();
    assert!(!original.output.exists());
    let before=serde_json::to_vec(&state).unwrap();
    let learning_rate=state.learning_rate(&config.train.optimizer,state.next_step);
    assert_ne!(learning_rate.to_bits(),options.learning_rate.to_bits(),"the effective captured rate is not the nominal option");
    let mut changed=options.clone();
    changed.max_documents_per_microbatch=Some(4);
    let current=serde_json::to_value(&changed).unwrap();
    assert_eq!(physical_document_cap_change(&state.recorded_options,&current),Some((8,4)));
    assert_eq!(select_resume_checkpoint(&changed).unwrap(),latest,
        "the same native continuation request must not reopen the retired donor");
    assert_eq!(std::fs::read(latest.join(super::super::production_checkpoint::RESUME_FILE)).unwrap(),before);
    let mut resumed=state.clone();
    assert_eq!(apply_indefinite_physical_document_cap_change(&mut resumed,&current),Some((8,4)));
    assert_eq!(resumed.recorded_options["max_documents_per_microbatch"],4);
    changed.validate_document_cap_resume(&resumed.recorded_options).unwrap();
    assert_eq!(serde_json::to_vec(&resumed.packing).unwrap(),serde_json::to_vec(&state.packing).unwrap());
    assert_eq!(resumed.batch_tokens,8192);
    assert_eq!(resumed.learning_rate(&config.train.optimizer,resumed.next_step).to_bits(),learning_rate.to_bits());
    assert_eq!(resumed.learning_rate(&config.train.optimizer,resumed.next_step+1000).to_bits(),learning_rate.to_bits());
    let mut restored_fields=resumed.clone();
    restored_fields.recorded_options["max_documents_per_microbatch"]=state.recorded_options["max_documents_per_microbatch"].clone();
    assert_eq!(serde_json::to_vec(&restored_fields).unwrap(),before,
        "only the active cap may change; packing, clocks, raw RNG, loader, selection, captured LR and all historical options/schedules stay byte-exact");
    let saved_loader:LoaderState=serde_json::from_value(state.loader.clone()).unwrap();
    let resumed_loader:LoaderState=serde_json::from_value(resumed.loader.clone()).unwrap();
    let mut expected_loader=Loader::restore(saved_loader.config.clone(),&config.ontology,saved_loader).unwrap();
    let mut actual_loader=Loader::restore(changed.loader_config(),&config.ontology,resumed_loader).unwrap();
    let expected_batch=expected_loader.next_batch(2).unwrap();
    let actual_batch=actual_loader.next_batch(2).unwrap();
    assert!(!expected_batch.is_empty());
    assert_eq!(actual_batch.len(),expected_batch.len());
    for (actual,expected) in actual_batch.iter().zip(&expected_batch) {
        assert_eq!(actual.record,expected.record);
        assert_eq!(actual.tokenized.ids(),expected.tokenized.ids());
        assert_eq!(actual.candidate_pairs,expected.candidate_pairs);
    }
    assert_eq!(serde_json::to_vec(&actual_loader.snapshot()).unwrap(),serde_json::to_vec(&expected_loader.snapshot()).unwrap());
    drop(actual_loader);
    drop(expected_loader);
    for name in ["logical_batch","nominal_lr","seed","validation","missing_cap","zero_cap"] {
        let mut rejected=changed.clone();
        match name {
            "logical_batch"=>rejected.batch_tokens+=1,
            "nominal_lr"=>rejected.learning_rate*=2.0,
            "seed"=>rejected.seed^=1,
            "validation"=>rejected.validation_per_shard+=1,
            "missing_cap"=>rejected.max_documents_per_microbatch=None,
            "zero_cap"=>rejected.max_documents_per_microbatch=Some(0),
            _=>unreachable!(),
        }
        let rejected_options=serde_json::to_value(&rejected).unwrap();
        assert_eq!(physical_document_cap_change(&state.recorded_options,&rejected_options),None,"{name}");
        let mut untouched=state.clone();
        assert_eq!(apply_indefinite_physical_document_cap_change(&mut untouched,&rejected_options),None,"{name}");
        assert!(rejected.validate_document_cap_resume(&untouched.recorded_options).is_err(),"{name} must not accompany a physical cap change");
        assert_eq!(serde_json::to_vec(&untouched).unwrap(),before,"{name} must not mutate native state");
        assert_eq!(std::fs::read(latest.join(super::super::production_checkpoint::RESUME_FILE)).unwrap(),before,"{name} must not mutate saved state");
    }
    for invalid_old in [None,Some(0)] {
        let mut recorded=state.recorded_options.clone();
        match invalid_old {
            Some(cap)=>recorded["max_documents_per_microbatch"]=json!(cap),
            None=>{recorded.as_object_mut().unwrap().remove("max_documents_per_microbatch");}
        }
        assert_eq!(physical_document_cap_change(&recorded,&current),None,"the saved cap must also be positive");
    }
    std::fs::write(latest.join(super::super::production_checkpoint::RESUME_FILE),serde_json::to_vec(&resumed).unwrap()).unwrap();
    assert_eq!(select_resume_checkpoint(&changed).unwrap(),latest,
        "the persisted active cap must resume without rewriting the original continuation request");
    let persisted=read_resume(&latest).unwrap();
    assert_eq!(persisted.recorded_options["max_documents_per_microbatch"],4);
    changed.validate_document_cap_resume(&persisted.recorded_options).unwrap();
    assert_eq!(serde_json::to_vec(&persisted.packing).unwrap(),serde_json::to_vec(&state.packing).unwrap());
    assert_eq!(serde_json::to_vec(&persisted).unwrap(),serde_json::to_vec(&resumed).unwrap());
    assert_eq!(persisted.learning_rate(&config.train.optimizer,persisted.next_step).to_bits(),learning_rate.to_bits());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn indefinite_loop_budget_ignores_old_step_endpoint_cpu() {
    let options=ProductionOptions::default();
    let legacy=serde_json::to_value(&options).unwrap();
    assert!(legacy.get("train_indefinitely").is_none());
    assert!(!serde_json::from_value::<ProductionOptions>(legacy).unwrap().train_indefinitely);
    let root=std::env::temp_dir().join(format!("dre-indefinite-budget-{}",std::process::id()));
    let finite=ProductionOptions {output:root.clone(),trial:true,..options};
    write_source_selection_resume(&finite,None);
    let mut state=read_resume(&root.join("latest")).unwrap();
    state.next_step=state.total_steps+1;
    assert!(!finite.loop_budget_allows(&state));
    let indefinite=ProductionOptions {trial:false,train_indefinitely:true,..finite};
    assert!(indefinite.loop_budget_allows(&state));
    assert!(ProductionOptions::default().loop_budget_allows(&state),
        "finite production still uses its loader token budget, not estimated steps");
    std::fs::remove_dir_all(root).unwrap();
}
