//! Authentic frozen-v9 conversion and GPU diagnostics. The probe update is never deployable.
//! Checks serialized update payloads and optimizer reload without an additional training step.
use super::*;
use burn::module::{Module,ModuleVisitor};
use crate::data::{Entity,Record,Relation,Span};

const FROZEN_MANIFEST_SHA256:&str="0dbcc1167f6694cb217aa97b4c31d5950b6ca5da57df97466ac5647d6b508f6b";

struct ProbeOutput {path:PathBuf}
impl ProbeOutput {
    fn new(source:&Path)->Self {
        let requested=PathBuf::from(std::env::var_os("DRE_FROZEN_GPU_OUTPUT")
            .expect("explicit new diagnostic output directory"));
        let parent=requested.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let parent=std::fs::canonicalize(parent).expect("the output parent already exists");
        let path=parent.join(requested.file_name().expect("output directory name"));
        assert!(!path.starts_with(source)&&!source.starts_with(&path),"source and diagnostic output are disjoint");
        std::fs::create_dir(&path).expect("diagnostic output must not already exist");
        Self{path}
    }
}

fn adam_clocks(path:&Path)->BTreeMap<u64,usize>{
    let reader=Reader::from_file_exact(path).unwrap();
    reader.scalars().iter().filter_map(|(name,value)|name.strip_suffix(".momentum.time")
        .map(|id|(id.parse().unwrap(),usize::try_from(*value).unwrap()))).collect()
}

fn assert_saved_probe_weights(converted:&Path,updated:&Path,fresh:&BTreeMap<String,u64>,retained:u64,intrinsic:[burn::module::ParamId;2]){
    let before=Reader::from_file_exact(converted.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let after=Reader::from_file_exact(updated.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    for parameter in &after {
        assert!(bridge::to_data(parameter).unwrap().iter::<f32>().all(|value|value.is_finite()),
            "saved model tensor {} is finite",parameter.name);
    }
    for (name,id) in std::iter::once(("denoiser.relation_head.weight",retained))
        .chain(fresh.iter().map(|(name,&id)|(name.as_str(),id)))
        .chain([("denoiser.joint_circuit.initial_log_weights",intrinsic[0].val()),
            ("denoiser.joint_circuit.transition_log_weights",intrinsic[1].val())]){
        let previous=before.iter().find(|tensor|tensor.name==name).expect("converted parameter payload");
        let updated=after.iter().find(|tensor|tensor.name==name).expect("updated parameter payload");
        assert_eq!(previous.param_id,Some(id),"{name} converted parameter identity");
        assert_eq!(updated.param_id,Some(id),"{name} updated parameter identity");
        assert_eq!(previous.dtype,updated.dtype,"{name} saved dtype");
        assert_eq!(previous.shape,updated.shape,"{name} saved shape");
        let previous_data=bridge::to_data(previous).unwrap();let updated_data=bridge::to_data(updated).unwrap();
        assert!(previous_data.iter::<f32>().all(|value|value.is_finite()),"{name} starts finite");
        assert!(previous_data.iter::<f32>().zip(updated_data.iter::<f32>()).any(|(before,after)|before!=after),
            "{name} saved values actually change after the single diagnostic update");
    }
}

fn assert_saved_adam_roundtrip(saved:&Path,roundtrip:&Path,fresh:&BTreeMap<String,u64>){
    let saved=Reader::from_file_exact(saved).unwrap();let roundtrip=Reader::from_file_exact(roundtrip).unwrap();
    assert_eq!(saved.metadata(),roundtrip.metadata(),"reloaded optimizer preserves every parameter path");
    assert_eq!(saved.scalars(),roundtrip.scalars(),"reloaded optimizer preserves every local clock and scalar");
    let mut saved=saved.into_tensors().unwrap();let mut roundtrip=roundtrip.into_tensors().unwrap();
    saved.sort_unstable_by(|left,right|left.name.cmp(&right.name));
    roundtrip.sort_unstable_by(|left,right|left.name.cmp(&right.name));
    assert_eq!(saved.len(),roundtrip.len(),"reloaded optimizer preserves the full tensor inventory");
    for (previous,reloaded) in saved.iter().zip(&roundtrip){
        assert!(bridge::to_data(previous).unwrap().iter::<f32>().all(|value|value.is_finite()),
            "saved optimizer tensor {} is finite",previous.name);
        assert_eq!(previous.name,reloaded.name);assert_eq!(previous.param_id,reloaded.param_id);
        assert_eq!(previous.dtype,reloaded.dtype);assert_eq!(previous.shape,reloaded.shape);
        assert!(&previous.to_bytes().unwrap()[..]==&reloaded.to_bytes().unwrap()[..],
            "{} optimizer payload survives load/save exactly without another update",previous.name);
    }
    let maximum=saved.iter().any(|tensor|tensor.name.ends_with(".momentum.max_moment_2"));
    for (name,id) in fresh {for suffix in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"]{
        if suffix=="momentum.max_moment_2"&&!maximum{continue;}
        let key=format!("{id}.{suffix}");
        let moment=saved.iter().find(|tensor|tensor.name==key).expect("saved fresh Adam moment");
        assert_eq!(moment.param_id,Some(*id),"{name} Adam moment identity");
        assert!(bridge::to_data(moment).unwrap().iter::<f32>().any(|value|value!=0.0),
            "{name} saved {suffix} is nonzero after the real objective");
    }}
}

struct GradientIds<'a> {gradients:&'a GradientsParams,ids:BTreeSet<u64>}
impl ModuleVisitor for GradientIds<'_>{
    fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>){
        if self.gradients.get::<D>(parameter.id).is_some(){self.ids.insert(parameter.id.val());}
    }
}
fn gradient_ids(model:&RelationExtractor,gradients:&GradientsParams)->BTreeSet<u64>{
    let mut visitor=GradientIds{gradients,ids:BTreeSet::new()};model.visit(&mut visitor);visitor.ids
}

fn native_country_probe(config:&RelationExtractorConfig,tokenizer:&dre_text::SentencePieceTokenizer)
    ->(ProductionExample,usize){
    let label="redocred:P17";
    let relation=crate::schema_domain::native_label_index(config,"redocred",label).unwrap();
    assert_ne!(relation,config.no_relation_label());
    assert_eq!(config.ontology.relations[relation].id,config.ontology.labels[relation]);
    assert!(!config.ontology.relations[relation].description.is_empty());
    let text="\u{10ffff} Paris is in France.".to_owned();
    let paris=text.find("Paris").unwrap();let france=text.find("France").unwrap();
    let record=Record{
        id:"frozen-v9-country-diagnostic-probe".into(),text,
        entities:vec![
            Entity{id:0,mentions:vec![Span{start:paris,end:paris+5,text:"Paris".into(),annotation_surfaceform:None}],entity_type:"LOC".into(),source_id:None},
            Entity{id:1,mentions:vec![Span{start:france,end:france+6,text:"France".into(),annotation_surfaceform:None}],entity_type:"LOC".into(),source_id:None},
        ],
        relations:vec![Relation{subject:0,object:1,label:label.into(),evidence:vec![],evidence_granularity:None,
            metadata:json!({"purpose":"synthetic diagnostic probe, not production cursor replay"})}],
        language:"en".into(),source:"redocred".into(),split:"diagnostic".into(),licence:"diagnostic fixture".into(),
        annotation_quality:"synthetic diagnostic probe".into(),text_origin:"synthetic diagnostic probe".into(),
        source_id:None,source_title:None,converter_version:"frozen-native-diagnostic-probe-v1".into(),
    };
    record.validate().unwrap();
    let labels=crate::schema_domain::schema_label_indices(config,"redocred").unwrap();
    let example=crate::train::production_data::prepare_example(record,tokenizer,&labels,config.train.max_document_tokens)
        .unwrap().expect("the actual native tokenizer represents the diagnostic source");
    assert_eq!(example.output_schema,"redocred");assert_eq!(example.gold[0].label,relation);
    (example,relation)
}

fn finite_probe_occurrence(example:&ProductionExample,resume:&ResumeState)->(usize,TrainingDraw){
    let document=Document{example:0,row:0,document:0,first_token:0,queries:0..triplet_slot_count(example)};
    (0..4096).find_map(|occurrence|{
        let key=source_key(example,resume.next_step,occurrence,resume.rng_seed);
        let draw=training_draws(std::slice::from_ref(&document),&[vec![key]],resume.rng_seed,resume.next_step)[0];
        (draw.direct&&(2..TRAINING_TIMES).contains(&draw.target)).then_some((occurrence,draw))
    }).expect("a finite direct diagnostic occurrence under the unchanged saved RNG seed")
}

fn assert_final_probe(extraction:&crate::extract::Extraction,example:&ProductionExample,relation:usize)->Value{
    let probe=extraction.integration_probe.as_ref().expect("actual final GPU circuit probe");
    let slots=triplet_slot_count(example);
    assert!(!probe.scores.is_empty());assert_eq!(probe.records.len(),probe.logp.len());
    assert!(probe.records.len()>=probe.scores.len());
    for (&exact,&pooled) in probe.logp.iter().zip(&probe.scores){
        assert!(exact==pooled||(exact.is_finite()&&pooled.is_finite()&&(exact-pooled).abs()<1e-4*(1.0+exact.abs())));
    }
    let subject=&example.record.entities[0].mentions[0];let object=&example.record.entities[1].mentions[0];
    let gold=TripletValue::Fact{subject:RawSpan{start:subject.start,end:subject.end},relation,
        object:RawSpan{start:object.start,end:object.end}};
    let mut gold_owners=BTreeSet::new();let mut empty_owners=BTreeSet::new();
    for ((owner,candidate),&logp) in probe.records.iter().zip(&probe.logp){
        if candidate.value==gold{assert!(logp.is_finite()&&logp<=1e-5);gold_owners.insert(*owner);}
        if candidate.value==TripletValue::Empty{assert!(logp.is_finite()&&logp<=1e-5);empty_owners.insert(*owner);}
    }
    assert_eq!(gold_owners.len(),slots);assert_eq!(empty_owners.len(),slots);
    let fixed=&probe.fixed_events;assert_eq!(fixed.positive_relation,relation);
    assert!(fixed.empty_logp.is_finite()&&fixed.empty_logp<=1e-5);
    assert!(fixed.positive_none_logp.is_finite()&&fixed.positive_none_logp<=1e-5);
    let alias=fixed.alias.as_ref().expect("the native-byte diagnostic source has real canonical aliases");
    assert!(alias.aliases.len()>1);assert_eq!(alias.encoding_logp.len(),alias.aliases.len().pow(4));
    assert!(alias.canonical_logp.is_finite()&&alias.canonical_logp<=1e-5);
    assert!(alias.encoding_logp.iter().all(|logp|logp.is_finite()&&*logp<=1e-5));
    let maximum=alias.encoding_logp.iter().copied().map(f64::from).fold(f64::NEG_INFINITY,f64::max);
    let sum=maximum+alias.encoding_logp.iter().map(|&logp|(f64::from(logp)-maximum).exp()).sum::<f64>().ln();
    assert!((f64::from(alias.canonical_logp)-sum).abs()<2e-4);
    assert!(f64::from(fixed.empty_logp).exp()+f64::from(fixed.positive_none_logp).exp()
        +f64::from(alias.canonical_logp).exp()<=1.0+2e-5);
    let diagnostics=extraction.diagnostics.as_ref().unwrap();
    assert_eq!(diagnostics.report_slot_indices.len(),extraction.slots.len());
    for (slot,&query) in extraction.slots.iter().zip(&diagnostics.report_slot_indices){
        let chosen=diagnostics.retained_candidates.chosen[query].expect("reported slot selects a fact");
        let fact=&diagnostics.retained_candidates.facts[chosen];
        let value=TripletValue::Fact{subject:RawSpan{start:fact.subject[0],end:fact.subject[1]},relation:fact.relation,
            object:RawSpan{start:fact.object[0],end:fact.object[1]}};
        let index=probe.records.iter().position(|(owner,candidate)|*owner==query&&candidate.value==value).unwrap();
        let logp=probe.logp[index];assert!((slot.candidate_score-logp).abs()<1e-4*(1.0+logp.abs()));
        assert!((slot.fact_probability-logp.exp()).abs()<2e-5);assert_eq!(slot.raw_score,slot.fact_probability);
    }
    json!({"fixed_gold_owners":gold_owners.len(),"fixed_empty_owners":empty_owners.len(),
        "fixed_events":fixed,"independent_alias_union_logp":sum,"retained_rows":probe.scores.len()})
}

#[test]
#[ignore="Authentic frozen native-v9 GPU diagnostic; requires explicit immutable source, SHA and new output"]
fn gaussian_diffusion_authentic_frozen_v9_resume_extract_smoke_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));assert_eq!(TRAINING_TIMES,12);
    let source=std::fs::canonicalize(PathBuf::from(std::env::var_os("DRE_FROZEN_V9_BUNDLE")
        .expect("explicit authentic frozen source"))).unwrap();
    let expected=std::env::var("DRE_FROZEN_V9_MANIFEST_SHA256").expect("independent frozen manifest receipt");
    assert_eq!(expected,FROZEN_MANIFEST_SHA256);
    assert_eq!(checkpoint_bundle::checksum(&source.join(MANIFEST_FILE)).unwrap(),expected);
    let original=checkpoint_bundle::verified_bundle_manifest(&source).unwrap();
    assert_eq!(original.ablation_switches["model"],"multilingual_semantic_relation_soft_diffusion_z16_v9");
    assert_eq!(original.optimizer_steps,6567);
    let old_resume=production_checkpoint::read_resume(&source).unwrap();
    let old_config:Value=serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    let output=ProbeOutput::new(&source);let converted=output.path.join("converted");
    let started=std::time::Instant::now();
    let migrated=checkpoint_conversion::migrate_soft_diffusion(&source,&converted,SOURCE_COMMIT).unwrap();
    assert_eq!(migrated.optimizer_steps,old_resume.next_step);
    let conversion_seconds=started.elapsed().as_secs_f64();
    let fresh=fresh_optimizer_ids(&source,&converted);
    let before_clocks=adam_clocks(&converted.join(OPTIMIZER_FILE));
    let plain=dre_core::gpu_device();let device=plain.clone().autodiff();
    let bundle=checkpoint_bundle::load_bundle(&converted,&device).expect("strict full authentic native model load");
    bundle.config.validate().unwrap();
    assert_eq!(bundle.config.encoder.embedding.d_model,640);assert_eq!(bundle.config.encoder.embedding.vocab_size,131072);
    assert_eq!(bundle.config.encoder.backbone.schedule.len(),20);assert_eq!(bundle.config.denoiser.hidden,512);
    assert_eq!(bundle.config.ontology.labels.len(),638);assert_eq!(bundle.config.ontology.relations.len(),638);
    let converted_config:Value=serde_json::from_slice(&std::fs::read(converted.join("config.json")).unwrap()).unwrap();
    for key in ["text","ontology","encoder","denoiser","span_prior","guidance","document_guidance","constraints","output_schemas","default_output_schema"]{
        assert_eq!(converted_config[key],old_config[key],"conversion does not weaken native {key}");
    }
    for key in ["freeze_encoder","max_document_tokens","optimizer"]{
        assert_eq!(converted_config["train"][key],old_config["train"][key]);
    }
    let resume=checkpoint_bundle::verified_training_resume(&converted,&bundle.manifest).unwrap();
    let mut expected_resume=serde_json::to_value(&old_resume).unwrap();
    expected_resume["best_f1"]=Value::Null;expected_resume["latest_f1"]=Value::Null;
    expected_resume["selection_score_identity"]=json!(crate::config::SELECTION_POLICY);
    assert_eq!(serde_json::to_value(&resume).unwrap(),expected_resume,"conversion preserves the complete real progress and loader state");
    let (example,relation)=native_country_probe(&bundle.config,&bundle.tokenizer);
    let source_bytes=example.record.text.as_bytes().to_vec();let input_ids=example.tokenized.ids().to_vec();
    let definition=serde_json::to_value(&bundle.config.ontology.relations[relation]).unwrap();
    let (occurrence,draw)=finite_probe_occurrence(&example,&resume);
    std::fs::write(output.path.join("document.txt"),&source_bytes).unwrap();
    std::fs::write(output.path.join("fixture.jsonl"),format!("{}\n",serde_json::to_string(&example.record).unwrap())).unwrap();
    let options=json!({"deployment_candidate":false,"purpose":"authentic-model synthetic probe, not production cursor replay",
        "source":source,"source_manifest_sha256":expected,"source_commit":SOURCE_COMMIT,
        "unchanged_source_step":old_resume.next_step,"unchanged_rng_seed":resume.rng_seed,"probe_occurrence":occurrence,
        "target_noise":draw.target,"branch":"DIRECT","native_schema":"redocred","native_predicate":"redocred:P17",
        "canonical_relation_index":relation,"actual_definition":definition,
        "migration_cli":["--source",source,"--output",output.path.join("cli-converted"),"--source-commit",SOURCE_COMMIT],
        "extract_cli":["--bundle",output.path.join("probe-updated/latest"),"--schema","redocred","--mode","proposed_entities",
            "--input",output.path.join("document.txt"),"--report",output.path.join("cli-extract-report.json")]});
    std::fs::write(output.path.join("options.json"),serde_json::to_vec_pretty(&options).unwrap()).unwrap();
    let mut optimizer=production_checkpoint::production_optimizer(&bundle.config.train.optimizer).load(converted.join(OPTIMIZER_FILE)).unwrap();
    let slots=triplet_slot_count(&example);
    let physical=PlannedMicrobatch{placement:vec![vec![0]],tokens:example.tokenized.len(),slots_per_row:slots,oversized_document:false};
    let update_started=std::time::Instant::now();
    let relation_inventory=bundle.model.prepare_relation_inventory(&bundle.tokenizer,&bundle.config.ontology.relations,&device).unwrap();
    let mut objective=crate::train::production_loop::triplet_objective(&bundle.model,&bundle.config,
        std::slice::from_ref(&example),&physical,resume.next_step,resume.rng_seed,occurrence,
        bundle.tokenizer.special_id("<pad>").unwrap(),&relation_inventory,
        &crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&bundle.config),dre_relations::triplet_head::DOCUMENT_STATES,resume.rng_seed),&device).unwrap();
    assert!(host(objective.total.inner())[0].is_finite());assert_eq!(objective.slots,slots);
    let metrics=host(objective.denoising_metrics.inner().reshape([JOINT_METRIC_VALUES]));
    assert!(metrics.iter().all(|value|value.is_finite()));
    assert_eq!(metrics[DenoisingMetric::DirectDocuments as usize],1.0);
    assert_eq!(metrics[DenoisingMetric::OwnDocuments as usize],0.0);
    assert_eq!(metrics[DenoisingMetric::KnownTargets as usize],slots as f32);
    assert_eq!(metrics[DenoisingMetric::TotalDraws as usize],(40*slots) as f32);
    let gradients=objective.gradients.take().expect("real streaming production backward");
    let flows=objective.circuit_flows.take().expect("authentic production objective supplies exact intrinsic logflows");
    let circuit=&bundle.model.denoiser.joint_circuit;
    let intrinsic_ids=[circuit.initial_log_weights.id,circuit.transition_log_weights.id];
    let initial_before=host(circuit.initial_log_weights.val().inner());
    let transition_before=host(circuit.transition_log_weights.val().inner());
    let circuit_update=crate::train::production_circuit_optimizer::prepare_circuit_update(circuit,Some(&flows),
        crate::config::CIRCUIT_DUAL_FLOW_ALPHA).expect("authentic pre-update Eq9 validation");
    assert_nonzero_gradient(&gradients,&bundle.model.denoiser.relation_head.weight,"authentic relation projection");
    if !bundle.config.train.freeze_encoder{
        assert_nonzero_gradient(&gradients,&bundle.model.encoder.embedding.table.weight,"authentic 131072-vocabulary encoder");
    }
    assert_nonzero_gradient(&gradients,&bundle.model.denoiser.time_input.weight,"fresh time input weight");
    assert_nonzero_gradient(&gradients,bundle.model.denoiser.time_input.bias.as_ref().unwrap(),"fresh time input bias");
    assert_nonzero_gradient(&gradients,&bundle.model.denoiser.time_output.weight,"fresh time output weight");
    assert_nonzero_gradient(&gradients,bundle.model.denoiser.time_output.bias.as_ref().unwrap(),"fresh time output bias");
    assert_nonzero_gradient(&gradients,&bundle.model.denoiser.inactive_endpoint,"fresh inactive endpoint");
    let retained=bundle.model.denoiser.relation_head.weight.id.val();
    let (gradients,norm)=crate::train::production_gradient::clip_neural_gradients(&bundle.model,&bundle.model.denoiser.joint_circuit,
        gradients,bundle.config.train.optimizer.gradient_clip_norm);
    assert!(norm.is_finite()&&norm>0.0);
    let active=gradient_ids(&bundle.model,&gradients);
    assert!(!active.contains(&intrinsic_ids[0].val())&&!active.contains(&intrinsic_ids[1].val()));
    for id in fresh.values(){assert!(active.contains(id));assert_eq!(before_clocks[id],0);}
    let learning_rate=bundle.config.train.optimizer.learning_rate_at(resume.next_step,resume.total_steps);
    let model=optimizer.step(learning_rate,bundle.model,gradients);
    assert_eq!(host(model.denoiser.joint_circuit.initial_log_weights.val().inner()),initial_before);
    assert_eq!(host(model.denoiser.joint_circuit.transition_log_weights.val().inner()),transition_before);
    let model=circuit_update.apply(model);device.sync().unwrap();
    assert_ne!(host(model.denoiser.joint_circuit.initial_log_weights.val().inner()),initial_before);
    assert_ne!(host(model.denoiser.joint_circuit.transition_log_weights.val().inner()),transition_before);
    let update_seconds=update_started.elapsed().as_secs_f64();
    let mut probe_resume=resume.clone();probe_resume.next_step+=1;
    probe_resume.tensor_transfer=Some(json!({"format":"authentic-frozen-runtime-probe-v1","deployment_candidate":false,
        "purpose":"one synthetic diagnostic gradient update; production loader and consumed-token cursor were not consumed",
        "source_manifest_sha256":expected,"production_optimizer_step":resume.next_step,"probe_optimizer_updates":1,
        "previous_tensor_transfer":probe_resume.tensor_transfer.take()}));
    let updated_root=output.path.join("probe-updated");
    production_checkpoint::save_production_bundle(&updated_root,"latest",&model,&bundle.config,&bundle.tokenizer_files,&optimizer,
        &crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&bundle.config),dre_relations::triplet_head::DOCUMENT_STATES,resume.rng_seed),&probe_resume).unwrap();
    let updated=updated_root.join("latest");let after_clocks=adam_clocks(&updated.join(OPTIMIZER_FILE));
    assert_no_intrinsic_adam(&updated.join(OPTIMIZER_FILE),intrinsic_ids);
    assert_eq!(before_clocks.len(),after_clocks.len());
    for (&id,&clock) in &before_clocks{assert_eq!(after_clocks[&id],clock+usize::from(active.contains(&id)),"actual retained/local Adam clock {id}");}
    for id in fresh.values(){assert_eq!(after_clocks[id],1);}
    assert_saved_probe_weights(&converted,&updated,&fresh,retained,intrinsic_ids);
    drop(model);drop(optimizer);device.sync().unwrap();
    let optimizer_roundtrip=output.path.join("probe-optimizer-roundtrip.bpk");
    let reloaded_optimizer=production_checkpoint::production_optimizer(&bundle.config.train.optimizer)
        .load(updated.join(OPTIMIZER_FILE)).expect("actual optimizer reload from the saved single-update pack");
    reloaded_optimizer.save(&optimizer_roundtrip).expect("save reloaded optimizer without another update");
    drop(reloaded_optimizer);
    assert_saved_adam_roundtrip(&updated.join(OPTIMIZER_FILE),&optimizer_roundtrip,&fresh);
    assert_no_intrinsic_adam(&optimizer_roundtrip,intrinsic_ids);
    let mut extractor=crate::extract::Extractor::from_bundle(&updated).expect("strict native reload of probe-only updated weights");
    let saved=checkpoint_bundle::verified_training_resume(&updated,extractor.manifest.as_ref().unwrap()).unwrap();
    assert_eq!(serde_json::to_value(&saved).unwrap(),serde_json::to_value(&probe_resume).unwrap());
    assert_eq!(saved.loader,resume.loader);assert_eq!(saved.consumed_tokens,resume.consumed_tokens);
    assert_eq!(saved.tensor_transfer.as_ref().unwrap()["deployment_candidate"],json!(false));
    extractor.record_step_readouts=true;extractor.capture_diagnostics=true;
    extractor.diagnostic_gold=vec![crate::extract::integration_probe::GoldRelation{triple:[0,1,relation],
        subject_spans:example.record.entities[0].mentions.iter().map(|mention|[mention.start,mention.end]).collect(),
        object_spans:example.record.entities[1].mentions.iter().map(|mention|[mention.start,mention.end]).collect()}];
    let extraction_started=std::time::Instant::now();
    let definitions=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&plain).unwrap();
    let (extraction,gold)=extractor.extract_with_gold_likelihood(&example,&definitions,None,crate::extract::ExtractionMode::ProposedEntities,None).unwrap();plain.sync().unwrap();
    let extraction_seconds=extraction_started.elapsed().as_secs_f64();
    let calls=(1..=TRAINING_TIMES).collect::<Vec<_>>();
    assert_eq!(extraction.refinement.steps.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
    assert_eq!(extraction.step_readouts.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
    assert_eq!(extraction.step_checks.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
    assert!(extraction.step_checks.iter().all(|row|row.source_unchanged&&row.input_ids_unchanged));
    assert_eq!(extraction.input_ids,input_ids);assert_eq!(example.tokenized.ids(),input_ids);
    assert_eq!(example.record.text.as_bytes(),source_bytes);assert!(extraction.output.source_text_unchanged);
    assert_eq!(extraction.slot_steps.len(),slots);assert!(extraction.slot_steps.iter().all(|&steps|steps==TRAINING_TIMES));
    assert!(gold.unavailable.is_none(),"{:?}",gold.unavailable);assert_eq!(gold.joint_nll.len(),TRAINING_TIMES);
    assert!(gold.joint_nll.iter().all(|nll|nll.is_finite()));assert_eq!(gold.triples.len(),1);
    assert!(gold.fixed_events.is_some());
    assert_eq!(gold.fixed_event_sha256_by_step.len(),TRAINING_TIMES);
    assert!(gold.fixed_event_sha256_by_step.iter().all(|hash|
        hash.len()==64&&hash==&gold.fixed_event_sha256_by_step[0]));
    for triple in &gold.triples{
        assert_eq!(triple.steps.iter().map(|row|row.step).collect::<Vec<_>>(),calls);
        let fixed=triple.steps[0].training_slot;
        assert!(triple.steps.iter().all(|row|row.training_slot==fixed&&row.training_joint_log_p.is_finite()));
    }
    let final_probe=assert_final_probe(&extraction,&example,relation);
    crate::extract::verify_grounding(&extraction.output,&dre_text::SourceText::new(&example.record.text)).unwrap();
    assert_eq!(checkpoint_bundle::verified_bundle_manifest(&source).unwrap(),original);
    assert_eq!(checkpoint_bundle::checksum(&source.join(MANIFEST_FILE)).unwrap(),expected);
    for file in &original.files{assert_eq!(checkpoint_bundle::checksum(&source.join(&file.file)).unwrap(),file.sha256);}
    let report=json!({"kind":"authentic_frozen_v9_gpu_probe","deployment_candidate":false,
        "source":source,"source_manifest_sha256":expected,"source_manifest":original,"source_commit":SOURCE_COMMIT,
        "actual_native_geometry":{"encoder_width":640,"head_width":512,"encoder_blocks":20,"vocabulary":131072,"relations":638},
        "production_cursor_preserved_in_converted_bundle":true,"production_cursor_replay":false,
        "probe_gradient_updates":1,"saved_source_step":old_resume.next_step,"probe_only_step":probe_resume.next_step,
        "intrinsic_circuit_optimizer":{"source_policy":crate::config::CIRCUIT_OPTIMIZER_POLICY,
            "alpha":crate::config::CIRCUIT_DUAL_FLOW_ALPHA,
            "reach":crate::train::production_circuit_optimizer::CIRCUIT_REACH_POLICY,"momentum":false,"ema":false},
        "saved_intrinsic_parameters_changed":true,"intrinsic_adam_absent_before_and_after_roundtrip":true,
        "learning_rate_from_saved_schedule":learning_rate,"gradient_norm":norm,"fresh_parameter_ids":fresh,
        "all_adam_clocks_follow_actual_gradient_presence":true,"native_predicate_definition":definition,
        "saved_relation_and_all_fresh_parameters_changed":true,"all_saved_model_and_optimizer_tensors_finite":true,
        "fresh_adam_moments_nonzero":true,"optimizer_reload_roundtrip_exact":true,"optimizer_roundtrip":optimizer_roundtrip,
        "metrics":denoising_values_report(&metrics),"final_circuit_probe":final_probe,
        "gold_likelihood":gold,"step_readouts":extraction.step_readouts,"extraction":extractor.report(&source_bytes,&extraction),
        "seconds":{"conversion":conversion_seconds,"objective_gradient_dualflow_neural_adamw_probe_including_diagnostics":update_seconds,
            "extraction_with_gold_and_fixed_probes":extraction_seconds},"options":options});
    std::fs::write(output.path.join("report.json"),serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    eprintln!("{}",json!({"kind":"authentic_frozen_v9_gpu_probe","deployment_candidate":false,
        "source_manifest_sha256":expected,"output":output.path,"probe_gradient_updates":1,"reverse_calls":TRAINING_TIMES}));
}

/// The converted H049 bundle with its own config and count network: one real document through
/// one training objective and one 12-call extraction, so any width mismatch between the count
/// network and the model shows up before a GPU pause.
#[test]
#[ignore="Converted H049 bundle CPU check; needs DRE_H049_BUNDLE and DRE_H049_RECORDS (prepared JSONL)"]
fn converted_count_bundle_trains_and_extracts_one_real_document_cube_cpu(){
    let source=PathBuf::from(std::env::var_os("DRE_H049_BUNDLE").expect("converted H049 bundle"));
    let records=std::fs::read_to_string(std::env::var_os("DRE_H049_RECORDS").expect("prepared records")).unwrap();
    let plain=Device::cpu();let device=plain.clone().autodiff();
    let started=std::time::Instant::now();
    let bundle=checkpoint_bundle::load_bundle(&source,&device).expect("strict converted bundle load");
    bundle.config.validate().unwrap();
    let network=crate::train::count_network::CountNetwork::load(&source).unwrap();
    assert_eq!(network.input_width,crate::train::count_network::feature_width(&bundle.config));
    let resume=checkpoint_bundle::verified_training_resume(&source,&bundle.manifest).unwrap();
    let load_seconds=started.elapsed().as_secs_f64();
    // The shortest of the first 64 records that keeps a gold fact after preparation.
    let example=records.lines().take(64).filter_map(|line|{
        let record:Record=serde_json::from_str(line).unwrap();
        let labels=crate::schema_domain::schema_label_indices(&bundle.config,&record.source).unwrap();
        crate::train::production_data::prepare_example(record,&bundle.tokenizer,&labels,bundle.config.train.max_document_tokens).unwrap()
    }).filter(|example|!example.gold.is_empty()).min_by_key(|example|example.tokenized.len()).expect("a real document with gold facts");
    let (occurrence,_)=finite_probe_occurrence(&example,&resume);
    let slots=triplet_slot_count(&example);
    let physical=PlannedMicrobatch{placement:vec![vec![0]],tokens:example.tokenized.len(),slots_per_row:slots,oversized_document:false};
    eprintln!("{}",json!({"phase":"loaded","seconds":load_seconds,"document":example.record.id,"tokens":example.tokenized.len(),"slots":slots}));
    let objective_started=std::time::Instant::now();
    let relation_inventory=bundle.model.prepare_relation_inventory(&bundle.tokenizer,&bundle.config.ontology.relations,&device).unwrap();
    let objective=crate::train::production_loop::triplet_objective(&bundle.model,&bundle.config,
        std::slice::from_ref(&example),&physical,resume.next_step,resume.rng_seed,occurrence,
        bundle.tokenizer.special_id("<pad>").unwrap(),&relation_inventory,&network,&device)
        .expect("training objective with the converted count network");
    let total=host(objective.total.clone().inner())[0];
    assert!(total.is_finite());
    let objective_seconds=objective_started.elapsed().as_secs_f64();
    eprintln!("{}",json!({"phase":"objective","seconds":objective_seconds,"total":total}));
    drop(objective);drop(relation_inventory);
    let extractor=crate::extract::Extractor::new(bundle.config,bundle.model.valid(),bundle.tokenizer,network,plain.clone())
        .expect("extractor accepts the converted count network");
    let extraction_started=std::time::Instant::now();
    let definitions=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&plain).unwrap();
    let (extraction,_)=extractor.extract_with_gold_likelihood(&example,&definitions,None,crate::extract::ExtractionMode::ProposedEntities,None).unwrap();
    assert_eq!(extraction.refinement.steps.len(),TRAINING_TIMES);
    eprintln!("{}",json!({"kind":"h049_converted_bundle_cpu_check","bundle":source,"document":example.record.id,
        "tokens":example.tokenized.len(),"gold_facts":example.gold.len(),"slots":slots,"objective_total":total,
        "seconds":{"load":load_seconds,"objective":objective_seconds,"extraction":extraction_started.elapsed().as_secs_f64()}}));
}
