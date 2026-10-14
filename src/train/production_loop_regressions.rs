//! Review regressions using the real production objective and extraction entry point.
use super::*;
use burn::module::Module;
use crate::train::production_data::prepare_example;

fn fixture_config(files:&TokenizerFiles,tokenizer:&dre_text::SentencePieceTokenizer)->RelationExtractorConfig {
    let mut c=RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        OntologyConfig::new(vec!["NO_RELATION".into(),"klue:works".into(),"klue:other".into()],"NO_RELATION".into()));
    // GDN-2's checked kernels require the production width/head dimensions. Keep every
    // encoder operator, while reducing only configurable table/FFN capacity for this fixture.
    c.encoder.embedding.embedding_dim=16;
    c.encoder.backbone.lngram.routes=4;c.encoder.backbone.lngram.bits_per_route=4;c.encoder.backbone.lngram.memory_dim=8;
    c.encoder.backbone.swiglu.d_ff=64;
    c.pairs.distance_features=8;
    c.denoiser.refinement_steps=2;c.train.denoiser.refinement_chain_steps=2;
    c.span_proposer.max_spans=2;c.span_proposer.max_span_tokens=8;c.span_proposer.min_confidence=0.0;
    c.guidance.constraint_specs.clear();
    c.train.energy_rank_margin=100.0;
    c.train.self_conditioning=dre_relations::SelfConditioningConfig::new().with_initial_fraction(0.25)
        .with_final_fraction(0.75).with_wait_for_plateau(false).with_ramp_steps(8);
    c
}

fn fixture_record(split:&str,id:usize)->crate::data::Record {
    serde_json::from_value(json!({"id":format!("review-{id}"),"text":"Alice founded Acme.",
        "entities":[{"id":0,"mentions":[{"start":0,"end":5,"text":"Alice"}],"entity_type":"PER","source_id":null},
            {"id":1,"mentions":[{"start":14,"end":18,"text":"Acme"}],"entity_type":"ORG","source_id":null}],
        "relations":[{"subject":0,"object":1,"label":"klue:works","evidence":[{"start":0,"end":5,"text":"Alice"},{"start":14,"end":18,"text":"Acme"}],"evidence_granularity":null,"metadata":null}],
        "language":"en","source":"klue","split":split,"licence":"fixture","annotation_quality":"human","text_origin":"released_raw_text",
        "source_id":null,"source_title":null,"converter_version":"review-fixture"})).unwrap()
}

#[test]
fn validation_and_extraction_share_full_graph_and_pointer_endpoint_scoring() {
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
    // Uniform endpoint logits deterministically select NONE, so endpoint mistakes must cost recall.
    model.denoiser.pointer_head.subject_query.weight=Param::from_tensor(Tensor::zeros([hidden,hidden],&device));
    model.denoiser.pointer_head.object_query.weight=Param::from_tensor(Tensor::zeros([hidden,hidden],&device));
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(i,s)|(s,i)).collect();
    let example=prepare_example(fixture_record("validation",0),&tokenizer,&labels,4096).unwrap().unwrap();
    assert_eq!(example.candidate_pairs,vec![(0,1)]);
    let provided=vec![EntityMentions {id:"e0".into(),mentions:vec![SpanInput {start_byte:0,end_byte:5}]},EntityMentions {id:"e1".into(),mentions:vec![SpanInput {start_byte:14,end_byte:18}]}];
    for adaptive in [false,true] {
        config.train.adaptive_refinement=adaptive;
        let (_,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let mut extractor=Extractor::new(config.clone(),model.clone(),tokenizer,device.clone()).unwrap();
        extractor.entity_facts=Some(crate::guidance::record_facts(&example.record));
        let extraction=extractor.extract_mode("same",example.record.text.as_bytes(),Some(&provided),ExtractionMode::ProvidedEntities).unwrap();
        assert_eq!(extraction.slots.len(),2,"the unrated reverse pair must remain in the inference graph");
        let validated=validation_extraction(&mut extractor,&example,ExtractionMode::ProvidedEntities).unwrap();
        assert_eq!(validated.slots,extraction.slots,"validation and extraction must agree even on the unrated reverse decision");
        assert_eq!(extraction_counts(&example,&extraction,&config),[1,0,0],"the unknown reverse prediction is not a negative");
        let (_,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let report=extraction_validation(&model,&config,std::slice::from_ref(&example),tokenizer,ExtractionMode::ProvidedEntities,&device).unwrap();
        assert_eq!(report["counts"],json!(extraction_counts(&example,&extraction,&config)));
        assert_eq!(report["modes"]["masked_pointer"]["counts"],json!([0,0,1]),"incorrect/NONE endpoints must miss the gold triple");
        assert!(report["modes"].get("proposed_entities").is_some());
    }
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

fn replay_step(model:RelationExtractor,mut optimizer:ModuleOptimizer,config:&RelationExtractorConfig,
    loader:&mut Loader,state:&mut ResumeState,device:&Device)->(RelationExtractor,ModuleOptimizer,Vec<f32>) {
    let examples=loader.next_batch(2).unwrap();assert!(!examples.is_empty());
    let physical=physical_plans(&examples,&state.packing).unwrap();assert_eq!(physical.len(),1);
    let micro_seed=seed(state.rng_seed,state.next_step,0);device.seed(micro_seed);
    let mut rng=StdRng::seed_from_u64(micro_seed);
    let batch=make_batch(&examples,config,&physical[0],3,device).unwrap();
    let plain=device.clone().without_autodiff();
    let layout=BatchLayout::new(batch.inputs.layout.host.clone(),&plain);
    let encoded=model.encoder.valid().forward(&batch.inputs.input_ids.clone().inner(),&layout);
    let span=proposer_training_loss(&model,encoded.h_final.clone().autodiff(),&examples,batch.placement,examples.len(),device);
    let objective=phase2_objective(&model,config,&batch,encoded,&model.pairs.valid(),&state.self_conditioning,&mut rng,device).unwrap();
    let (subject,object)=objective.pointer.expect("pointer objective enabled");
    let pointer=subject.mean()+object.mean();let energy=objective.energy.expect("energy objective enabled");
    let loss=objective.relation.clone()+objective.evidence.clone()*config.train.denoiser.evidence_loss_weight+
        pointer.clone()*config.train.pointer_loss_weight+span.clone()*config.train.span_loss_weight+energy.clone()*config.train.energy_rank_weight;
    let parts=host(Tensor::cat(vec![loss.clone().inner(),objective.relation.inner(),objective.evidence.inner(),pointer.inner(),span.inner(),energy.inner()],0));
    assert!(parts.iter().all(|x|x.is_finite() && *x>0.0),"all real training heads contribute: {parts:?}");
    let gradients=GradientsParams::from_grads(loss.backward(),&model);
    let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);assert!(norm.is_finite() && norm>0.0);
    let model=optimizer.step(config.train.optimizer.learning_rate_at(state.next_step,state.total_steps),model,gradients);
    state.self_conditioning.record_loss(f64::from(parts[0]));state.next_step+=1;
    state.consumed_tokens+=batch.tokens as u64;
    (model,optimizer,parts)
}

#[test]
fn pointer_proposer_energy_resume_replays_next_loss_and_every_parameter() {
    let root=std::env::temp_dir().join(format!("dre-review-replay-{}",std::process::id()));
    let data=root.join("prepared/klue/en");std::fs::create_dir_all(&data).unwrap();
    let records:String=(0..12).map(|id|serde_json::to_string(&fixture_record("train",id)).unwrap()+"\n").collect();
    std::fs::write(data.join("train.jsonl"),records).unwrap();
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let config=fixture_config(&files,&tokenizer);
    let loader_config=LoaderConfig {prepared_root:root.join("prepared"),checked_root:root.join("checked"),tokenizer_config:crate::fixture_tokenizer_config(),
        max_tokens:4096,documents_per_batch:2,workers:1,seed:17,warm_start_tokens:0,phase1_consolidation_tokens:1000,phase2_consolidation_tokens:1000};
    let mut loader=Loader::new(loader_config,&config.ontology).unwrap();
    let device=gpu_device().autodiff();device.seed(8081);
    let mut model=config.init(&device).unwrap();model.visit(&mut InitializeParameters);
    let initial=parameters(&model);
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.05).init();
    let mut state=ResumeState {version:4,next_step:0,total_steps:8,phase1_steps:0,phase1_finished_at:Some(0),elapsed_seconds:0.0,
        consumed_tokens:0,rng_seed:8081,accumulation:1,batch_documents:2,
        packing:MicrobatchLimits {row_tokens:128,row_slots:64,max_padded_tokens:512,max_padded_slots:128,length_bucket:32,max_document_tokens:4096},
        packing_policy:PACKING_POLICY.into(),best_f1:None,baseline_best_f1:Some(0.99),selection_phase:None,selection_mode:ExtractionMode::MaskedPointer,latest_f1:None,
        loader:Value::Null,self_conditioning:dre_relations::SelfConditioningSchedule::new(config.train.self_conditioning.clone()),
        validation_identity:"review-replay-native-validation".into(),validation_per_shard:1,token_budget_schedule:false};
    for _ in 0..2 {(model,optimizer,_)=replay_step(model,optimizer,&config,&mut loader,&mut state,&device);}
    let trained=parameters(&model);
    for prefix in ["denoiser.pointer_head.subject_query","span_proposer.start","energy.local"] {
        assert!(trained.iter().any(|(path,value)|path.starts_with(prefix) && initial[path]!=*value),"real updates required for {prefix}");
    }
    assert!(!state.record_selection(1,0.99));
    assert!(state.record_selection(2,0.2),"a lower phase-2 extraction score must beat the non-deployable baseline");
    state.loader=loader_snapshot(&loader,&root.join("latest/tokenizer.json")).unwrap();
    save_production_bundle(&root,"best",&model,&config,&files,&optimizer,&state,None).unwrap();
    let selected=load_bundle(&root.join("best"),&device).unwrap();
    assert_eq!(selected.manifest.phase,2);
    assert_eq!(selected.manifest.ablation_switches["selection_phase"],"2");
    assert_eq!(selected.manifest.ablation_switches["selection_mode"],"masked_pointer");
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
    assert_eq!(serde_json::to_value(&state.self_conditioning).unwrap(),serde_json::to_value(&restored_state.self_conditioning).unwrap());
    std::fs::remove_dir_all(root).unwrap();
}
