//! Opt-in real native-model training, checkpoint migration and twelve-call GPU extraction.
use super::*;
use std::path::{Path,PathBuf};
use burn::optim::ModuleOptimizer;
use burn::store::{bridge,burn_pack::Reader};
use crate::train::checkpoint_bundle::{self,TokenizerFiles,WEIGHTS_FILE,MANIFEST_FILE};
use crate::train::checkpoint_conversion::{self,SOURCE_COMMIT};
use crate::train::production_checkpoint::{self,ResumeState,OPTIMIZER_FILE};
use crate::train::production_data::Loader;
use crate::train::production_loop::ProductionOptions;

const FRESH_PARAMETERS:[(&str,&[usize]);5]=[
    ("denoiser.time_input.weight",&[15,64]),
    ("denoiser.time_input.bias",&[64]),
    ("denoiser.time_output.weight",&[64,1024]),
    ("denoiser.time_output.bias",&[1024]),
    ("denoiser.inactive_endpoint",&[4,512]),
];

struct SmokeRoot {path:PathBuf,retain:bool}
impl SmokeRoot {
    fn new()->Self {
        let requested=std::env::var_os("DRE_SMOKE_OUTPUT");
        let retain=requested.is_some();
        let path=requested.map(PathBuf::from).unwrap_or_else(||std::env::temp_dir().join(format!(
            "dre-native-gaussian-smoke-{}-{}",std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos())));
        std::fs::create_dir(&path).expect("smoke bundle root must be a new directory");
        let path=std::fs::canonicalize(path).unwrap();
        Self {path,retain}
    }
}
impl Drop for SmokeRoot {
    fn drop(&mut self){if !self.retain{std::fs::remove_dir_all(&self.path).unwrap();}}
}

fn source_path(root:&Path,name:&str)->String{root.join(name).to_string_lossy().into_owned()}

fn direct_then_own_seed(example:&ProductionExample)->u64 {
    let document=Document{example:0,row:0,document:0,first_token:0,queries:0..triplet_slot_count(example)};
    (1..1024).find(|&seed|(0..2).all(|update|{
        let key=source_key(example,update,0,seed);
        let draw=training_draws(std::slice::from_ref(&document),&[vec![key]],seed,update)[0];
        (2..TRAINING_TIMES).contains(&draw.target)
            &&if update==0{draw.direct}else{!draw.direct&&draw.prefix()==1}
    })).expect("one replay seed selects direct corruption followed by a real one-call own prefix")
}

fn assert_nonzero_gradient<const D:usize>(gradients:&GradientsParams,parameter:&Param<Tensor<D>>,name:&str){
    let gradient=gradients.get::<D>(parameter.id).unwrap_or_else(||panic!("{name} receives an actual production adjoint"));
    let elements=gradient.dims().iter().product::<usize>();
    let values=host(Tensor::cat(vec![gradient.clone().is_finite().int().sum().float(),gradient.abs().sum()],0));
    assert_eq!(values[0] as usize,elements,"{name} adjoint is finite");
    assert!(values[1]>0.0&&values[1].is_finite(),"{name} adjoint is nonzero");
}

fn production_update(model:RelationExtractor,config:&RelationExtractorConfig,example:&ProductionExample,
    tokenizer:&dre_text::SentencePieceTokenizer,optimizer:&mut ModuleOptimizer,seed:u64,update:usize,
    require_fresh_gradients:bool,device:&Device)->(RelationExtractor,Vec<f32>){
    let slots=triplet_slot_count(example);
    assert_eq!(slots,dre_relations::triplet_head::TripletDenoiserConfig::query_count(example.tokenized.len()));
    let physical=PlannedMicrobatch{placement:vec![vec![0]],tokens:example.tokenized.len(),
        slots_per_row:slots,oversized_document:false};
    let relation_inventory=model.prepare_relation_inventory(tokenizer,&config.ontology.relations,device).unwrap();
    let mut objective=crate::train::production_loop::triplet_objective(&model,config,
        std::slice::from_ref(example),&physical,update,seed,0,tokenizer.special_id("<pad>").unwrap(),&relation_inventory,
        &crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(config),dre_relations::triplet_head::DOCUMENT_STATES,seed),device)
        .expect("real native production objective and streaming encoder backward");
    let total=host(objective.total.inner())[0];
    assert!(total.is_finite());
    let values=host(objective.denoising_metrics.inner().reshape([JOINT_METRIC_VALUES]));
    assert!(values.iter().all(|v|v.is_finite()));
    assert_eq!(values[DenoisingMetric::DirectDocuments as usize],if update==0{1.0}else{0.0});
    assert_eq!(values[DenoisingMetric::OwnDocuments as usize],if update==0{0.0}else{1.0});
    if update==1 {
        assert_eq!(values[DenoisingMetric::RequestedPrefixCalls as usize],1.0);
        assert_eq!(values[DenoisingMetric::ExecutedPrefixCalls as usize],1.0);
        assert_eq!(values[DenoisingMetric::DetachedPasses as usize],2.0);
        assert!(values[DenoisingMetric::OwnObservedLoss as usize]>0.0);
    }
    assert_eq!(values[DenoisingMetric::KnownTargets as usize],slots as f32);
    assert_eq!(values[DenoisingMetric::TotalDraws as usize],(40*slots) as f32);
    assert_eq!(objective.slots,slots);
    let gradients=objective.gradients.take().expect("one attached production pass supplies real parameter gradients");
    let flows=objective.circuit_flows.take().expect("the real production objective supplies separate intrinsic logflow channels");
    let circuit=&model.denoiser.joint_circuit;
    let intrinsic_ids=[circuit.initial_log_weights.id,circuit.transition_log_weights.id];
    let initial_before=host(circuit.initial_log_weights.val().inner());
    let transition_before=host(circuit.transition_log_weights.val().inner());
    let circuit_update=crate::train::production_circuit_optimizer::prepare_circuit_update(circuit,Some(&flows),
        crate::config::CIRCUIT_DUAL_FLOW_ALPHA).expect("pre-update Eq9 preparation succeeds before either parameter block changes");
    assert_nonzero_gradient(&gradients,&model.denoiser.relation_head.weight,"relation circuit projection");
    assert_nonzero_gradient(&gradients,&model.encoder.embedding.table.weight,"640-wide source and definition encoder");
    if require_fresh_gradients {
        assert_nonzero_gradient(&gradients,&model.denoiser.time_input.weight,"time input weight");
        assert_nonzero_gradient(&gradients,model.denoiser.time_input.bias.as_ref().unwrap(),"time input bias");
        assert_nonzero_gradient(&gradients,&model.denoiser.time_output.weight,"time output weight");
        assert_nonzero_gradient(&gradients,model.denoiser.time_output.bias.as_ref().unwrap(),"time output bias");
        assert_nonzero_gradient(&gradients,&model.denoiser.inactive_endpoint,"inactive endpoint embeddings");
    }
    let (gradients,norm)=crate::train::production_gradient::clip_neural_gradients(&model,&model.denoiser.joint_circuit,
        gradients,config.train.optimizer.gradient_clip_norm);
    assert!(norm.is_finite()&&norm>0.0);
    assert!(gradients.get::<1>(intrinsic_ids[0]).is_none());
    assert!(gradients.get::<2>(intrinsic_ids[1]).is_none());
    let model=optimizer.step(config.train.optimizer.learning_rate_at(update,100),model,gradients);
    assert_eq!(host(model.denoiser.joint_circuit.initial_log_weights.val().inner()),initial_before,
        "neural AdamW must not change the intrinsic initial distribution");
    assert_eq!(host(model.denoiser.joint_circuit.transition_log_weights.val().inner()),transition_before,
        "neural AdamW must not change the tied intrinsic transition");
    let model=circuit_update.apply(model);
    assert_eq!(model.denoiser.joint_circuit.initial_log_weights.id,intrinsic_ids[0]);
    assert_eq!(model.denoiser.joint_circuit.transition_log_weights.id,intrinsic_ids[1]);
    assert_ne!(host(model.denoiser.joint_circuit.initial_log_weights.val().inner()),initial_before,
        "the actual Eq9 update changes initial probabilities");
    assert_ne!(host(model.denoiser.joint_circuit.transition_log_weights.val().inner()),transition_before,
        "the actual Eq9 update changes the four-use tied transition");
    (model,values)
}

fn resume_state(example:&ProductionExample,config:&RelationExtractorConfig,options:&ProductionOptions,loader:&Loader)->ResumeState {
    ResumeState{version:1,next_step:1,total_steps:options.steps,elapsed_seconds:0.0,consumed_tokens:example.tokenized.len() as u64,
        rng_seed:options.seed,accumulation:options.accumulation,batch_documents:options.batch_documents,batch_tokens:options.batch_tokens,
        packing:options.packing_limits(config),
        packing_policy:crate::train::production_packing::PACKING_POLICY.into(),best_f1:None,latest_f1:None,
        selection_score_identity:Some(crate::eval::production_validation::SELECTION_SCORE_IDENTITY.into()),
        loader:serde_json::to_value(loader.snapshot()).unwrap(),validation_identity:String::new(),
        validation_per_shard:options.validation_per_shard,recorded_options:serde_json::to_value(options).unwrap(),
        tensor_transfer:None,nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,failed_batch:None}
}

fn fresh_optimizer_ids(source:&Path,converted:&Path)->BTreeMap<String,u64>{
    let old_ids=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap()
        .into_iter().filter_map(|tensor|tensor.param_id).collect::<BTreeSet<_>>();
    let tensors=Reader::from_file_exact(converted.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    assert!(!tensors.iter().any(|tensor|tensor.name=="denoiser.empty_depth_bias"));
    let mut fresh=BTreeMap::new();
    for (name,shape) in FRESH_PARAMETERS {
        let parameter=tensors.iter().find(|tensor|tensor.name==name).unwrap();
        assert_eq!(parameter.shape.iter().map(|&n|n as usize).collect::<Vec<_>>(),shape);
        let id=parameter.param_id.unwrap();assert!(!old_ids.contains(&id));fresh.insert(name.to_owned(),id);
    }
    drop(tensors);
    let reader=Reader::from_file_exact(converted.join(OPTIMIZER_FILE)).unwrap();
    for (name,id) in &fresh {
        assert_eq!(reader.metadata()[&id.to_string()],*name);
        assert_eq!(usize::try_from(reader.scalars()[&format!("{id}.momentum.time")]).unwrap(),0);
    }
    let moments=reader.into_tensors().unwrap();
    for id in fresh.values(){for suffix in ["momentum.moment_1","momentum.moment_2"]{
        let moment=moments.iter().find(|tensor|tensor.name==format!("{id}.{suffix}")).unwrap();
        assert!(bridge::to_data(moment).unwrap().iter::<f32>().all(|value|value==0.0));
    }}
    fresh
}

fn assert_next_adam(path:&Path,fresh:&BTreeMap<String,u64>,retained:u64){
    let reader=Reader::from_file_exact(path).unwrap();
    assert_eq!(usize::try_from(reader.scalars()[&format!("{retained}.momentum.time")]).unwrap(),2);
    for id in fresh.values(){
        assert_eq!(usize::try_from(reader.scalars()[&format!("{id}.momentum.time")]).unwrap(),1);
    }
    let moments=reader.into_tensors().unwrap();
    for (name,id) in fresh {for suffix in ["momentum.moment_1","momentum.moment_2"]{
        let moment=moments.iter().find(|tensor|tensor.name==format!("{id}.{suffix}")).unwrap();
        let data=bridge::to_data(moment).unwrap();
        assert!(data.iter::<f32>().all(|value|value.is_finite()),"{name} Adam state is finite");
        assert!(data.iter::<f32>().any(|value|value!=0.0),"{name} Adam state comes from the real objective");
    }}
}

fn assert_no_intrinsic_adam(path:&Path,ids:[burn::module::ParamId;2]){
    let reader=Reader::from_file_exact(path).unwrap();
    for id in ids {
        assert!(!reader.metadata().contains_key(&id.val().to_string()),"intrinsic PC parameters have no Adam owner");
        let prefix=format!("{}.",id.val());
        assert!(!reader.scalars().keys().any(|key|key.starts_with(&prefix)),"intrinsic PC parameters have no Adam clock/state");
    }
}

#[test]
#[ignore="Full native GPU smoke; requires DRE_TEST_GPU=1"]
fn gaussian_diffusion_native_conversion_train_extract_smoke_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    assert_eq!(TRAINING_TIMES,12);
    let root=SmokeRoot::new();let plain=dre_core::gpu_device();let device=plain.clone().autodiff();
    device.seed(5183);
    let (original,config)=rollout_fixture();config.validate().unwrap();
    assert_eq!(config.encoder.embedding.d_model,640);
    assert_eq!(config.encoder.backbone.schedule.len(),20);
    assert_eq!(config.denoiser.hidden,512);
    assert!(!config.train.freeze_encoder);
    let (tokenizer_files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let prefix="\u{10ffff} ";
    let mut record=original.record;record.text=format!("{prefix}{}",record.text);
    for entity in &mut record.entities {for mention in &mut entity.mentions {
        mention.start+=prefix.len();mention.end+=prefix.len();
    }}
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    let example=crate::train::production_data::prepare_example(record,&tokenizer,&labels,config.train.max_document_tokens).unwrap().unwrap();
    let source_bytes=example.record.text.as_bytes().to_vec();let input_ids=example.tokenized.ids().to_vec();
    let record_line=format!("{}\n",serde_json::to_string(&example.record).unwrap());
    std::fs::write(root.path.join("document.txt"),&source_bytes).unwrap();
    std::fs::write(root.path.join("fixture.jsonl"),&record_line).unwrap();
    let shard=root.path.join("prepared/redocred/en");std::fs::create_dir_all(&shard).unwrap();
    std::fs::write(shard.join("train.jsonl"),&record_line).unwrap();
    let mut validation_record=example.record.clone();validation_record.split="validation".into();
    validation_record.id=format!("{}-validation",validation_record.id);
    std::fs::write(shard.join("validation.jsonl"),format!("{}\n",serde_json::to_string(&validation_record).unwrap())).unwrap();
    let tokenizer_root=root.path.join("tokenizer");std::fs::create_dir(&tokenizer_root).unwrap();
    let tokenizer_config=dre_text::TokenizerConfig{model_file:tokenizer_files.model_file_name(),..tokenizer_files.config.clone()};
    std::fs::write(tokenizer_root.join(&tokenizer_config.model_file),&tokenizer_files.model_bytes).unwrap();
    let tokenizer_path=tokenizer_root.join("tokenizer.json");
    std::fs::write(&tokenizer_path,tokenizer_config.to_json()).unwrap();
    let seed=direct_then_own_seed(&example);
    let production_options=ProductionOptions{
        prepared_root:root.path.join("prepared"),checked_root:root.path.join("checked"),tokenizer:tokenizer_path,
        output:root.path.join("native"),steps:100,training_tokens:1_000_000,batch_documents:1,batch_tokens:0,
        accumulation:1,workers:1,row_tokens:64,row_slots:256,max_padded_tokens:64,max_padded_slots:256,
        slot_chunk:config.denoiser.slot_chunk,validation_per_shard:1,eval_interval:100,checkpoint_steps:Some(1),
        seed,precision:config.encoder.precision,learning_rate:config.train.optimizer.learning_rate,
        warmup_steps:config.train.optimizer.warmup_steps,freeze_encoder:false,trial:true,throughput_only:true,
        ..Default::default()
    };
    let mut cli_training_options=production_options.clone();cli_training_options.output=root.path.join("cli-gaussian");
    std::fs::create_dir(&cli_training_options.output).unwrap();
    std::fs::write(root.path.join("train-options.json"),serde_json::to_vec_pretty(&cli_training_options).unwrap()).unwrap();
    let mut loader=Loader::new(production_options.loader_config(),&config.ontology).unwrap();
    let mut batch=loader.next_batch().unwrap();assert_eq!(batch.len(),1);
    let loaded=batch.remove(0);assert_eq!(loaded.tokenized.ids(),input_ids);assert_eq!(loaded.record.text.as_bytes(),source_bytes);
    let example=loaded;
    std::fs::write(root.path.join("config.json"),serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let options=json!({"source_commit":SOURCE_COMMIT,"backend":if cfg!(feature="cuda"){"cuda"}else{"vulkan"},
        "native_architecture":{"encoder_width":640,"head_width":512,"encoder_blocks":20},
        "native_v9_fixture_semantics":"complete native module after a real Gaussian-objective Eq9 intrinsic plus neural AdamW update; only historical serialization is injected, not a claim of historical training",
        "migration_cli":["--source",source_path(&root.path,"source-v9"),"--output",source_path(&root.path,"cli-gaussian/latest"),"--source-commit",SOURCE_COMMIT],
        "train_cli":["--config",source_path(&root.path,"train-options.json"),"--stop-at-step","2"],
        "training_options":cli_training_options,
        "extract_cli":["--bundle",source_path(&root.path,"cli-gaussian/latest"),"--schema",example.output_schema,
            "--mode","proposed_entities","--input",source_path(&root.path,"document.txt"),"--source-id",example.record.id,
            "--report",source_path(&root.path,"cli-extract-report.json")]});
    std::fs::write(root.path.join("options.json"),serde_json::to_vec_pretty(&options).unwrap()).unwrap();
    let model=config.init(&device).expect("strict full native640/512 model initialization");
    let before=host(model.denoiser.relation_head.weight.val().inner());
    let mut optimizer=production_checkpoint::production_optimizer(&config.train.optimizer);
    let (model,first_metrics)=production_update(model,&config,&example,&tokenizer,&mut optimizer,seed,0,false,&device);
    let trained_relation=host(model.denoiser.relation_head.weight.val().inner());
    assert_ne!(before,trained_relation,"the real AdamW update changes the neural relation head");
    let trained_initial=host(model.denoiser.joint_circuit.initial_log_weights.val().inner());
    let trained_transition=host(model.denoiser.joint_circuit.transition_log_weights.val().inner());
    let intrinsic_ids=[model.denoiser.joint_circuit.initial_log_weights.id,model.denoiser.joint_circuit.transition_log_weights.id];
    let resume=resume_state(&example,&config,&production_options,&loader);
    let native_root=root.path.join("native");
    production_checkpoint::save_production_bundle(&native_root,"latest",&model,&config,&tokenizer_files,&optimizer,
        &crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,1),&resume).unwrap();
    assert_no_intrinsic_adam(&native_root.join("latest").join(OPTIMIZER_FILE),intrinsic_ids);
    drop(model);drop(optimizer);device.sync().unwrap();
    let bundle=checkpoint_bundle::load_bundle(&native_root.join("latest"),&device).expect("strict complete native model load");
    assert_eq!(bundle.config.encoder.embedding.d_model,640);assert_eq!(bundle.config.denoiser.hidden,512);
    assert_eq!(host(bundle.model.denoiser.relation_head.weight.val().inner()),trained_relation);
    assert_eq!(host(bundle.model.denoiser.joint_circuit.initial_log_weights.val().inner()),trained_initial);
    assert_eq!(host(bundle.model.denoiser.joint_circuit.transition_log_weights.val().inner()),trained_transition);
    assert_eq!(bundle.model.denoiser.joint_circuit.initial_log_weights.id,intrinsic_ids[0]);
    assert_eq!(bundle.model.denoiser.joint_circuit.transition_log_weights.id,intrinsic_ids[1]);
    let restored=checkpoint_bundle::verified_training_resume(&bundle.dir,&bundle.manifest).unwrap();
    assert_eq!(serde_json::to_value(&restored).unwrap(),serde_json::to_value(&resume).unwrap());
    let optimizer=production_checkpoint::production_optimizer(&config.train.optimizer).load(bundle.dir.join(OPTIMIZER_FILE)).unwrap();
    let source=root.path.join("source-v9");let converted=root.path.join("gaussian");
    let original=checkpoint_conversion::tests::write_native_v9_fixture(&source,&bundle.model,&bundle.config,
        &bundle.tokenizer_files,&optimizer,&restored);
    let source_manifest_hash=checkpoint_bundle::checksum(&source.join(MANIFEST_FILE)).unwrap();
    assert!(checkpoint_bundle::load_bundle(&source,&plain).is_err(),"historical source is never loaded natively as Gaussian");
    let migrated=checkpoint_conversion::migrate_soft_diffusion(&source,&converted,SOURCE_COMMIT).unwrap();
    assert_eq!(checkpoint_bundle::checksum(&source.join(MANIFEST_FILE)).unwrap(),source_manifest_hash);
    for file in &original.files{assert_eq!(checkpoint_bundle::checksum(&source.join(&file.file)).unwrap(),file.sha256);}
    assert_eq!(migrated.optimizer_steps,1);
    let fresh=fresh_optimizer_ids(&source,&converted);
    drop(optimizer);drop(bundle);device.sync().unwrap();
    let bundle=checkpoint_bundle::load_bundle(&converted,&device).expect("strict full converted native model load");
    let migrated_resume=checkpoint_bundle::verified_training_resume(&converted,&bundle.manifest).unwrap();
    assert_eq!(migrated_resume.next_step,1);assert_eq!(migrated_resume.consumed_tokens,resume.consumed_tokens);
    assert_eq!(migrated_resume.loader,resume.loader);
    let retained=bundle.model.denoiser.relation_head.weight.id.val();
    let mut optimizer=production_checkpoint::production_optimizer(&bundle.config.train.optimizer).load(converted.join(OPTIMIZER_FILE)).unwrap();
    assert_eq!(migrated_resume.rng_seed,resume.rng_seed);
    let mut batch=loader.next_batch().unwrap();assert_eq!(batch.len(),1);
    let next_example=batch.remove(0);assert_eq!(next_example.tokenized.ids(),input_ids);
    let (model,second_metrics)=production_update(bundle.model,&bundle.config,&next_example,&bundle.tokenizer,
        &mut optimizer,migrated_resume.rng_seed,migrated_resume.next_step,true,&device);
    let mut next_resume=migrated_resume;
    next_resume.next_step=2;next_resume.consumed_tokens+=example.tokenized.len() as u64;
    next_resume.loader=serde_json::to_value(loader.snapshot()).unwrap();drop(loader);
    let trained_root=root.path.join("trained");
    production_checkpoint::save_production_bundle(&trained_root,"latest",&model,&bundle.config,
        &bundle.tokenizer_files,&optimizer,&crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&bundle.config),dre_relations::triplet_head::DOCUMENT_STATES,1),&next_resume).unwrap();
    let trained_dir=trained_root.join("latest");
    assert_next_adam(&trained_dir.join(OPTIMIZER_FILE),&fresh,retained);
    assert_no_intrinsic_adam(&trained_dir.join(OPTIMIZER_FILE),intrinsic_ids);
    drop(model);drop(optimizer);device.sync().unwrap();
    let mut extractor=crate::extract::Extractor::from_bundle(&trained_dir).expect("actual strict production extractor bundle load");
    let trained_resume=checkpoint_bundle::verified_training_resume(&trained_dir,extractor.manifest.as_ref().unwrap()).unwrap();
    assert_eq!(trained_resume.next_step,2);
    extractor.record_step_readouts=true;extractor.capture_diagnostics=true;
    extractor.diagnostic_gold=vec![crate::extract::integration_probe::GoldRelation{triple:[0,1,1],
        subject_spans:example.record.entities[0].mentions.iter().map(|mention|[mention.start,mention.end]).collect(),
        object_spans:example.record.entities[1].mentions.iter().map(|mention|[mention.start,mention.end]).collect()}];
    let definitions=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&plain).unwrap();
    let (extraction,gold)=extractor.extract_with_gold_likelihood(&example,&definitions,None,crate::extract::ExtractionMode::ProposedEntities,None).unwrap();
    let calls=(1..=TRAINING_TIMES).collect::<Vec<_>>();
    assert_eq!(extraction.refinement.steps.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
    assert_eq!(extraction.step_readouts.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
    assert_eq!(extraction.step_checks.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
    assert!(extraction.step_checks.iter().all(|row|row.source_unchanged&&row.input_ids_unchanged));
    assert_eq!(extraction.input_ids,input_ids);assert_eq!(example.tokenized.ids(),input_ids);
    assert_eq!(example.record.text.as_bytes(),source_bytes);assert!(extraction.output.source_text_unchanged);
    assert!(extraction.slot_steps.iter().all(|&steps|steps==TRAINING_TIMES));
    assert_eq!(extraction.slot_steps.len(),triplet_slot_count(&example));
    assert!(gold.unavailable.is_none(),"{:?}",gold.unavailable);
    assert_eq!(gold.joint_nll.len(),TRAINING_TIMES);assert!(gold.joint_nll.iter().all(|v|v.is_finite()));
    assert_eq!(gold.triples.len(),1);
    assert!(gold.fixed_events.is_some());
    assert_eq!(gold.fixed_event_sha256_by_step.len(),TRAINING_TIMES);
    assert!(gold.fixed_event_sha256_by_step.iter().all(|hash|
        hash.len()==64&&hash==&gold.fixed_event_sha256_by_step[0]));
    for triple in &gold.triples{
        assert_eq!(triple.steps.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
        let fixed=triple.steps[0].training_slot;
        assert!(triple.steps.iter().all(|row|row.training_slot==fixed&&row.training_joint_log_p.is_finite()));
    }
    let probe=extraction.integration_probe.as_ref().expect("actual final circuit probe");
    assert!(!probe.scores.is_empty());assert!(probe.records.len()>=probe.scores.len());
    assert_eq!(probe.logp.len(),probe.records.len());
    let subject=&example.record.entities[0].mentions[0];
    let object=&example.record.entities[1].mentions[0];
    let fixed_gold=TripletValue::Fact{subject:RawSpan{start:subject.start,end:subject.end},
        relation:1,object:RawSpan{start:object.start,end:object.end}};
    let mut fixed_gold_owners=BTreeSet::new();let mut empty_owners=BTreeSet::new();
    for ((owner,candidate),&logp) in probe.records.iter().zip(&probe.logp){
        if candidate.value==fixed_gold {
            assert!(logp.is_finite()&&logp<=1e-5,"fixed gold final-circuit event has positive normalized mass");
            fixed_gold_owners.insert(*owner);
        }
        if candidate.value==TripletValue::Empty {
            assert!(logp.is_finite()&&logp<=1e-5,"fixed EMPTY final-circuit event is scored even with no emitted facts");
            empty_owners.insert(*owner);
        }
    }
    assert_eq!(fixed_gold_owners.len(),triplet_slot_count(&example));
    assert_eq!(empty_owners.len(),triplet_slot_count(&example));
    let fixed_events=&probe.fixed_events;
    assert_eq!(fixed_events.positive_relation,1);
    assert!(fixed_events.empty_logp.is_finite()&&fixed_events.empty_logp<=1e-5);
    assert!(fixed_events.positive_none_logp.is_finite()&&fixed_events.positive_none_logp<=1e-5,
        "positive NONE is a real clean event, not EMPTY and not an emitted-span candidate");
    let alias=fixed_events.alias.as_ref().expect("the raw-byte fallback fixture supplies multiple canonical encodings");
    assert!(alias.aliases.len()>1);
    assert_eq!(alias.encoding_logp.len(),alias.aliases.len().pow(4));
    assert!(alias.canonical_logp.is_finite()&&alias.canonical_logp<=1e-5);
    assert!(alias.encoding_logp.iter().all(|logp|logp.is_finite()&&*logp<=1e-5));
    let maximum=alias.encoding_logp.iter().copied().map(f64::from).fold(f64::NEG_INFINITY,f64::max);
    let independent_logp=maximum+alias.encoding_logp.iter().map(|&logp|(f64::from(logp)-maximum).exp()).sum::<f64>().ln();
    assert!((f64::from(alias.canonical_logp)-independent_logp).abs()<2e-4,
        "canonical raw-boundary mass equals the independently contracted sum of every encoding");
    let disjoint_mass=f64::from(fixed_events.empty_logp).exp()
        +f64::from(fixed_events.positive_none_logp).exp()+f64::from(alias.canonical_logp).exp();
    assert!(disjoint_mass<=1.0+2e-5);
    for (&exact,&pooled) in probe.logp.iter().zip(&probe.scores){
        assert!(exact==pooled||(exact.is_finite()&&pooled.is_finite()&&(exact-pooled).abs()<1e-4*(1.0+exact.abs())));
    }
    let diagnostics=extraction.diagnostics.as_ref().unwrap();
    assert_eq!(diagnostics.report_slot_indices.len(),extraction.slots.len());
    for (slot,&query) in extraction.slots.iter().zip(&diagnostics.report_slot_indices){
        let chosen=diagnostics.retained_candidates.chosen[query].expect("reported slot chose a fact");
        let fact=&diagnostics.retained_candidates.facts[chosen];
        let value=TripletValue::Fact{subject:RawSpan{start:fact.subject[0],end:fact.subject[1]},relation:fact.relation,
            object:RawSpan{start:fact.object[0],end:fact.object[1]}};
        let index=probe.records.iter().position(|(owner,candidate)|*owner==query&&candidate.value==value).unwrap();
        let logp=probe.logp[index];
        assert!((slot.candidate_score-logp).abs()<1e-4*(1.0+logp.abs()));
        assert!((slot.fact_probability-logp.exp()).abs()<2e-5);
        assert_eq!(slot.raw_score,slot.fact_probability);
    }
    crate::extract::verify_grounding(&extraction.output,&dre_text::SourceText::new(&example.record.text)).unwrap();
    let report=json!({"kind":"native_gpu_diffusion_smoke","root":root.path,"encoder_width":640,
        "head_width":512,"encoder_blocks":20,"source_manifest_sha256":source_manifest_hash,
        "intrinsic_circuit_optimizer":{"source_policy":crate::config::CIRCUIT_OPTIMIZER_POLICY,
            "alpha":crate::config::CIRCUIT_DUAL_FLOW_ALPHA,
            "reach":crate::train::production_circuit_optimizer::CIRCUIT_REACH_POLICY,"momentum":false,"ema":false},
        "optimizer_updates":2,"reverse_calls":TRAINING_TIMES,"first_step_gold_nll":gold.joint_nll[0],
        "last_step_gold_nll":gold.joint_nll[TRAINING_TIMES-1],"first_update":denoising_values_report(&first_metrics),
        "converted_update":denoising_values_report(&second_metrics),"retained_fixture":root.retain,
        "fixed_final_gold_owners":fixed_gold_owners.len(),"fixed_final_empty_owners":empty_owners.len(),
        "fixed_final_events":fixed_events,
        "extraction":extractor.report(&source_bytes,&extraction),"step_readouts":extraction.step_readouts,
        "gold_likelihood":gold,"options":options});
    std::fs::write(root.path.join("report.json"),serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    eprintln!("{}",json!({"kind":"native_gpu_diffusion_smoke","root":root.path,
        "encoder_width":640,"head_width":512,"optimizer_updates":2,"reverse_calls":TRAINING_TIMES,
        "report":root.path.join("report.json"),"retained_fixture":root.retain}));
}

#[path="production_frozen_diffusion_smoke.rs"]
mod authentic_frozen;
