//! Opt-in deploy checks; one real rollout/update sequence supplies all three GPU gates.
use std::{collections::BTreeMap,path::PathBuf,time::Instant};
use burn::{module::Module,optim::GradientsParams,prelude::*};
use serde_json::{Value,json};
use crate::{RelationExtractor,RelationExtractorConfig,extract::{integration_probe::GoldRelation,ExtractionMode,Extractor}};
use crate::train::{checkpoint_bundle::load_bundle,production_checkpoint::{read_resume,production_optimizer,OPTIMIZER_FILE},
    production_data::{ProductionExample,prepare_example},production_loop::{ProductionOptions,triplet_objective,triplet_plans},
    production_gradient::clip_neural_gradients,completion_prior::{CompletionPrior,CompletionPriorUpdate},
    production_circuit_optimizer::{accumulate_circuit_flows,prepare_circuit_update,CIRCUIT_REACH_POLICY}};

fn env_path(name:&str,default:&str)->PathBuf{std::env::var_os(name).map(PathBuf::from).unwrap_or_else(||default.into())}

fn corpus(tokenizer:&dre_text::SentencePieceTokenizer,config:&RelationExtractorConfig)->Vec<ProductionExample>{
    let labels=crate::schema_domain::native_label_indices(&config.ontology).unwrap();
    include_str!("../../tests/fixtures/integration_documents.jsonl").lines().map(|line|{
        let record:crate::data::Record=serde_json::from_str(line).expect("real training fixture JSON");
        record.validate().unwrap();assert_eq!(record.split,"train");
        let example=prepare_example(record,tokenizer,&labels,config.train.max_document_tokens).unwrap().unwrap();
        assert!(example.tokenized.len()<=128,"fixture must stay short");example
    }).collect()
}

fn nll(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],options:&ProductionOptions,
    tokenizer:&dre_text::SentencePieceTokenizer,prior:&CompletionPrior,step:usize,rng_seed:u64,device:&Device)->f64{
    let mut nll=0.0;let pad=tokenizer.special_id("<pad>").unwrap();
    let relation_inventory=model.prepare_relation_inventory(tokenizer,&config.ontology.relations,device).unwrap();
    for (micro,physical) in triplet_plans(examples,&options.packing_limits(config)).unwrap().iter().enumerate(){
        device.seed(crate::train::production_loop::seed(rng_seed,step,micro));
        let objective=triplet_objective(model,config,examples,physical,step,rng_seed,0,pad,&relation_inventory,prior,device).unwrap();
        let width=objective.denoising_metrics.dims()[1];
        let values=objective.denoising_metrics.inner().into_data().try_to_vec_as::<f32>().unwrap();
        nll+=values.chunks_exact(width).map(|step|f64::from(step[0])).sum::<f64>();
    }
    assert!(nll.is_finite());nll
}

fn truth(example:&ProductionExample,candidate:&dre_relations::triplet::TripletCandidate,config:&RelationExtractorConfig)->Option<bool>{
    use dre_relations::triplet::TripletValue;
    let TripletValue::Fact{subject,relation,object}=candidate.value else{return None};
    let matches=|span:dre_relations::triplet::RawSpan|example.record.entities.iter().filter(|entity|
        entity.mentions.iter().any(|m|m.start==span.start&&m.end==span.end)).map(|entity|entity.id).collect::<Vec<_>>();
    let subjects=matches(subject);let objects=matches(object);
    let label=crate::schema_domain::native_label(config,&example.output_schema,relation).ok()?;
    let mut known_false=false;
    for &s in &subjects{for &o in &objects{match example.record.relation_judgement(s,o,label){
        Some(true)=>return Some(true),Some(false)=>known_false=true,None=>{},
    }}}
    if subjects.len()>1||objects.len()>1{return None;}
    // Same boundary-error rule as production: a non-alias overlapping a positive
    // mention is false only when it extends outside that mention, not merely inside it.
    let boundary=|span:dre_relations::triplet::RawSpan,aliases:&[usize]|aliases.is_empty()&&example.record.relations.iter()
        .filter(|r|r.label!="NO_RELATION").flat_map(|r|[r.subject,r.object]).flat_map(|id|&example.record.entities[id].mentions)
        .any(|m|span.start<m.end&&span.end>m.start&&(span.start<m.start||span.end>m.end));
    (known_false||example.record.source=="redocred"||boundary(subject,&subjects)||boundary(object,&objects)).then_some(false)
}

fn extraction(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    tokenizer_bytes:&[u8],device:&Device)->Value{
    let tokenizer=dre_text::SentencePieceTokenizer::from_model_bytes(tokenizer_bytes).unwrap();
    let mut extractor=Extractor::new(config.clone(),model.valid(),tokenizer,device.clone()).unwrap();
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&config.ontology.relations,device).unwrap();
    let mut counts=super::modes::Counts::default();let mut eligible=0u64;let mut reversed=0u64;
    let mut mismatches=0u64;let mut rank_mismatches=0u64;let mut maximum_error=0.0f32;let mut slots=0u64;
    for example in examples{
        extractor.diagnostic_gold=example.gold.iter().filter(|g|g.label!=config.no_relation_label()).map(|g|[g.subject,g.object,g.label])
            .collect::<std::collections::BTreeSet<_>>().into_iter().map(|triple|GoldRelation{triple,
                subject_spans:example.record.entities[triple[0]].mentions.iter().map(|m|[m.start,m.end]).collect(),
                object_spans:example.record.entities[triple[1]].mentions.iter().map(|m|[m.start,m.end]).collect()}).collect::<Vec<_>>();
        let output=extractor.extract_mode_with_schema_and_relations(&example.record.id,example.record.text.as_bytes(),None,
            ExtractionMode::ProposedEntities,None,&example.output_schema,&relations).unwrap();
        counts.add(&super::modes::score(example,&output,config,false));
        let probe=output.integration_probe.as_ref().expect("driver sets DRE_INTEGRATION_PROBE=1");
        assert_eq!(probe.records.len(),probe.logp.len());
        assert!(!probe.scores.is_empty()&&probe.scores.len()<=probe.records.len());
        for (&score,&logp) in probe.scores.iter().zip(&probe.logp){
            assert!(!score.is_nan()&&!logp.is_nan(),"circuit event scores must not be NaN");
            assert!(logp<=1e-5,"normalized event logP must not exceed zero");
            let error=if score==logp{0.0}else{(score-logp).abs()};
            maximum_error=maximum_error.max(error);
            mismatches+=u64::from(!error.is_finite()||error>1e-5*(1.0+logp.abs()));
        }
        let mut owners:BTreeMap<usize,Vec<usize>>=BTreeMap::new();
        for (index,(owner,_)) in probe.records.iter().enumerate(){owners.entry(*owner).or_default().push(index);}
        for indices in owners.values(){
            slots+=1;
            let best=|values:&[f32]|indices.iter().copied().filter(|&index|index<values.len())
                .max_by(|&a,&b|values[a].total_cmp(&values[b]).then(b.cmp(&a))).unwrap();
            let circuit=best(&probe.logp);let selected=best(&probe.scores);
            let retained_circuit=best(&probe.logp[..probe.scores.len()]);
            let rank_error=probe.logp[retained_circuit]-probe.logp[selected];
            rank_mismatches+=u64::from(rank_error>1e-5*(1.0+probe.logp[retained_circuit].abs()));
            if truth(example,&probe.records[circuit].1,config)==Some(true)&&probe.logp[circuit].is_finite(){
                eligible+=1;
                reversed+=u64::from(truth(example,&probe.records[selected].1,config)==Some(false)
                    &&probe.logp[selected]<probe.logp[circuit]);
            }
        }
    }
    json!({"tp":counts.tp,"fp":counts.fp,"fn":counts.fn_,"circuit_gold_first_slots":eligible,
        "lower_ranked_false_choices":reversed,"false_choice_fraction":(eligible>0).then(||reversed as f64/eligible as f64),
        "candidate_inventory":"retained proposals and EMPTY only; unpooled diagnostic gold never enters extraction",
        "event_score_mismatches":mismatches,"retained_rank_mismatches":rank_mismatches,
        "maximum_score_logp_error":maximum_error,"slots":slots})
}

#[test]
#[ignore="Real checkpoint production updates and extraction; requires DRE_TEST_GPU=1 and exclusive GPU"]
fn checkpoint_training_extraction_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    assert!(cfg!(feature="cuda"),"deploy integration requires CUDA");
    let started=Instant::now();
    let bundle_path=PathBuf::from(std::env::var_os("DRE_INTEGRATION_BUNDLE").expect("explicit migrated v7 raw-resume bundle required"));
    let options_path=PathBuf::from(std::env::var_os("DRE_INTEGRATION_OPTIONS").expect("explicit current production options required"));
    let options:ProductionOptions=serde_json::from_slice(&std::fs::read(options_path).unwrap()).unwrap();
    let updates:usize=std::env::var("DRE_INTEGRATION_UPDATES").unwrap_or_else(|_|"5".into()).parse().unwrap();
    assert!((5..=10).contains(&updates));
    let scale:f64=std::env::var("DRE_INTEGRATION_LR_SCALE").unwrap_or_else(|_|"1".into()).parse().unwrap();
    assert!(scale.is_finite()&&scale>0.0);
    let plain=dre_core::gpu_device();let device=plain.clone().autodiff();
    let bundle=load_bundle(&bundle_path,&device).unwrap();let config=bundle.config;
    let state=read_resume(&bundle_path).unwrap();let mut model=bundle.model;
    let mut prior=CompletionPrior::load(&bundle_path).unwrap();
    model.encoder=model.encoder.set_require_grad(!config.train.freeze_encoder);
    model.encoder_bank_projection=model.encoder_bank_projection.set_require_grad(!config.train.freeze_encoder);
    model.relation_definition_projection=model.relation_definition_projection.set_require_grad(!config.train.freeze_encoder);
    let examples=corpus(&bundle.tokenizer,&config);assert_eq!(examples.len(),8);
    let documents=examples.iter().map(|e|json!({"id":e.record.id,"source":e.record.source,"tokens":e.tokenized.len(),
        "text_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(e.record.text.as_bytes()))})).collect::<Vec<_>>();
    let mut optimizer=production_optimizer(&config.train.optimizer).load(bundle_path.join(OPTIMIZER_FILE)).unwrap();
    let mut before_nll=0.0;
    let before=extraction(&model,&config,&examples,&bundle.tokenizer_files.model_bytes,&plain);
    let plans=triplet_plans(&examples,&options.packing_limits(&config)).unwrap();
    let pad=bundle.tokenizer.special_id("<pad>").unwrap();let mut memory=Vec::new();let mut rates=Vec::new();
    let mut first_peak=0u64;
    let output=env_path("DRE_INTEGRATION_OUTPUT","/tmp/dre-integration-results");
    std::fs::create_dir_all(&output).unwrap();
    let recovery=crate::train::production_recovery::AllocationRecovery::install(output.join("allocation_recovery.json"),Default::default());
    let batch=crate::train::production_recovery::batch_identity(&examples);
    for update in 0..updates{
        let time=Instant::now();let step=state.next_step+update;let mut accumulated=GradientsParams::new();
        let mut update_nll=0.0;let mut circuit_flows=None;let mut prior_update=CompletionPriorUpdate::default();
        burn::cubecl::cuda::reset_cuda_memory_peaks();
        let relation_inventory=model.prepare_relation_inventory(&bundle.tokenizer,&config.ontology.relations,&device).unwrap();
        for (micro,physical) in plans.iter().enumerate(){
            recovery.enter(&batch,step,physical,&examples);
            device.seed(crate::train::production_loop::seed(state.rng_seed,step,micro));
            let mut objective=triplet_objective(&model,&config,&examples,physical,step,state.rng_seed,0,pad,&relation_inventory,&prior,&device).unwrap();
            prior_update.merge(std::mem::take(&mut objective.completion_prior));
            let width=objective.denoising_metrics.dims()[1];
            let metrics=objective.denoising_metrics.inner().into_data().try_to_vec_as::<f32>().unwrap();
            update_nll+=metrics.chunks_exact(width).map(|step|f64::from(step[0])).sum::<f64>();
            let flows=objective.circuit_flows.take().expect("actual production objective supplies intrinsic logflows");
            accumulate_circuit_flows(&mut circuit_flows,flows,model.denoiser.joint_circuit.initial_log_weights.val().dims()[0]).unwrap();
            let gradients=objective.gradients.take().expect("production objective gradients");
            recovery.accumulate_microbatch(&model,&mut accumulated,gradients);
        }
        if update==0{before_nll=update_nll;}
        let circuit_update=prepare_circuit_update(&model.denoiser.joint_circuit,circuit_flows.as_ref(),crate::config::CIRCUIT_DUAL_FLOW_ALPHA).unwrap();
        let (gradients,norm)=clip_neural_gradients(&model,&model.denoiser.joint_circuit,accumulated,config.train.optimizer.gradient_clip_norm);
        recovery.finish_gradient_clip(&model,&gradients);
        assert!(norm.is_finite());let rate=state.learning_rate(&config.train.optimizer,step)*scale;rates.push(rate);
        model=circuit_update.apply(optimizer.step(rate,model,gradients));recovery.finish_optimizer(&model);
        prior.online_step(&prior_update.examples).unwrap();
        let cleanup_started=Instant::now();
        device.memory_cleanup();
        let cleanup_seconds=cleanup_started.elapsed().as_secs_f64();
        let usage=burn::cubecl::cuda::cuda_memory_usage();
        if update==0{first_peak=usage.peak_committed_bytes;}
        let seconds=time.elapsed().as_secs_f64();
        memory.push(json!({"update":update+1,"committed_bytes":usage.committed_bytes,"peak_committed_bytes":usage.peak_committed_bytes,
            "seconds":seconds,"nll":update_nll,"gradient_norm":norm,"cleanup_seconds":cleanup_seconds}));
        eprintln!("INTEGRATION_UPDATE {}",memory.last().unwrap());
    }
    let after_nll=nll(&model,&config,&examples,&options,&bundle.tokenizer,&prior,state.next_step,state.rng_seed,&device);
    let after=extraction(&model,&config,&examples,&bundle.tokenizer_files.model_bytes,&plain);
    let consistency=[&before,&after].into_iter().all(|measurement|
        measurement["circuit_gold_first_slots"].as_u64().unwrap()>0
            &&measurement["event_score_mismatches"].as_u64()==Some(0)
            &&measurement["retained_rank_mismatches"].as_u64()==Some(0));
    let ratio=memory.iter().map(|row|row["committed_bytes"].as_u64().unwrap()).max().unwrap() as f64/first_peak as f64;
    let overfit=after_nll<before_nll&&after["tp"].as_u64()>=before["tp"].as_u64();
    let report=json!({"bundle":bundle_path,"updates":updates,"learning_rate_scale":scale,"learning_rates":rates,"documents":documents,
        "model":config.model,"draws":dre_relations::triplet_head::TRIPLET_DRAWS,"freeze_encoder":config.train.freeze_encoder,
        "intrinsic_circuit_optimizer":{"source_policy":crate::config::CIRCUIT_OPTIMIZER_POLICY,
            "alpha":crate::config::CIRCUIT_DUAL_FLOW_ALPHA,"reach":CIRCUIT_REACH_POLICY,"momentum":false,"ema":false},
        "learning_rate_scale_scope":"neural AdamW only; intrinsic Eq9 alpha stays fixed",
        "memory_limit_bytes":std::env::var("DRE_CUDA_MEMORY_LIMIT_BYTES").ok(),
        "before_nll":before_nll,"after_nll":after_nll,"before":before,"after":after,"memory":memory,
        "first_update_peak_bytes":first_peak,"memory_ratio":ratio,"overfit_pass":overfit,"consistency_pass":consistency,
        "memory_pass":ratio<=1.15,"seconds":started.elapsed().as_secs_f64()});
    println!("INTEGRATION_RESULT {report}");
    assert!(overfit,"NLL must decrease and extracted TP must not decrease");
    assert!(consistency,"gold-first circuit slots must exist and retained event scores/ranks must match final circuit logP");
    assert!(ratio<=1.15,"allocator committed/first-update peak ratio {ratio}");
}

#[test]
#[ignore="Real native checkpoint loader; requires DRE_TEST_GPU=1"]
fn checkpoint_compatibility_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let bundle=PathBuf::from(std::env::var_os("DRE_INTEGRATION_BUNDLE").expect("explicit comparison bundle required"));
    match load_bundle(&bundle,&dre_core::gpu_device()){
        Ok(_)=>println!("INTEGRATION_COMPATIBILITY loadable"),
        Err(crate::train::checkpoint_bundle::BundleError::Format(error))
            if error.contains("native checkpoint requires the current")=>
                println!("INTEGRATION_COMPATIBILITY incompatible: {error}"),
        Err(error)=>panic!("checkpoint load failed for a reason other than unsupported architecture: {error}"),
    }
}
