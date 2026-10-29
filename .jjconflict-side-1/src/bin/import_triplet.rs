//! One-time, explicit v10 tensor transfer into a separately named native triplet experiment.
use std::path::{Path,PathBuf};
use std::process::ExitCode;
use burn::prelude::*;
use diffusion_relation_extractor::{RelationExtractorConfig,TextConfig,OntologyConfig,OptimizerConfig};
use diffusion_relation_extractor::train::checkpoint_bundle::{TokenizerFiles,TOKENIZER_CONFIG_FILE,CONFIG_FILE};
use diffusion_relation_extractor::train::production_checkpoint::{ResumeState,save_production_bundle};
use diffusion_relation_extractor::train::production_loop::ProductionOptions;
use diffusion_relation_extractor::train::production_packing::PACKING_POLICY;
use diffusion_relation_extractor::train::triplet_import::{import_v10,TRANSFER_MANIFEST_FILE};
use serde_json::Value;

fn source_config(value:&Value,options:&ProductionOptions)->Result<RelationExtractorConfig,String> {
    let field=|key:&str|value.get(key).cloned().ok_or_else(||format!("source config is missing {key}"));
    let text:TextConfig=serde_json::from_value(field("text")?).map_err(|e|e.to_string())?;
    let ontology:OntologyConfig=serde_json::from_value(field("ontology")?).map_err(|e|e.to_string())?;
    let mut config=RelationExtractorConfig::for_tokenizer(text,ontology);
    config.encoder=serde_json::from_value(field("encoder")?).map_err(|e|e.to_string())?;
    config.output_schemas=serde_json::from_value(field("output_schemas")?).map_err(|e|e.to_string())?;
    config.default_output_schema=serde_json::from_value(field("default_output_schema")?).map_err(|e|e.to_string())?;
    config.schema_policy=field("schema_policy")?.as_str().ok_or("source schema policy must be a string")?.to_owned();
    let mut prior=field("mention_head")?;
    let prior_fields=prior.as_object_mut().ok_or("source H2 prior config must be present")?;
    for retired in ["byte_alternatives","rho","score_threshold"] {prior_fields.remove(retired);}
    config.span_prior=serde_json::from_value(prior).map_err(|e|e.to_string())?;
    let guidance=&value["guidance"];
    config.guidance.constraint_specs=serde_json::from_value(guidance["constraint_specs"].clone()).map_err(|e|e.to_string())?;
    config.guidance.max_component_slots=serde_json::from_value(guidance["max_component_slots"].clone()).map_err(|e|e.to_string())?;
    config.guidance.max_assignments=serde_json::from_value(guidance["max_assignments"].clone()).map_err(|e|e.to_string())?;
    config.guidance.max_total_assignments=serde_json::from_value(guidance["max_total_assignments"].clone()).map_err(|e|e.to_string())?;
    if options.precision!=config.encoder.precision{return Err("import must retain the exact source encoder execution precision".into());}
    let head=&value["denoiser"];
    let integer=|name:&str|head[name].as_u64().and_then(|n|usize::try_from(n).ok()).ok_or_else(||format!("source denoiser {name} must be an integer"));
    config.denoiser.hidden=integer("hidden")?;config.denoiser.heads=integer("heads")?;config.denoiser.head_dim=integer("head_dim")?;
    config.denoiser.graph_hidden=integer("graph_hidden")?;config.denoiser.labels=integer("labels")?;config.denoiser.circuit_states=integer("circuit_states")?;
    config.denoiser.slot_chunk=options.slot_chunk;config.train.slot_chunk=options.slot_chunk;
    config.train.optimizer=serde_json::from_value::<OptimizerConfig>(value["train"]["optimizer"].clone()).map_err(|e|e.to_string())?;
    if options.learning_rate!=config.train.optimizer.learning_rate||options.warmup_steps!=config.train.optimizer.warmup_steps {
        return Err("one-time import options must retain the exact source optimizer profile; choose the subsequent experiment schedule explicitly".into());
    }
    config.train.freeze_encoder=options.freeze_encoder;config.train.uniform_remask_steps=options.uniform_remask_steps;
    config.train.model_seed=options.seed;config.train.sampling_seed=options.seed;
    config.validate().map_err(|e|e.to_string())?;Ok(config)
}
fn run(source:&Path,options_path:&Path)->Result<(),String> {
    let options:ProductionOptions=serde_json::from_slice(&std::fs::read(options_path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    if options.output.exists(){return Err("import output must not exist; source checkpoints are immutable and imports start separate experiments".into());}
    if !options.freeze_encoder{return Err("replacement head warm start requires a frozen encoder until gradient and memory gates pass".into());}
    let value:Value=serde_json::from_slice(&std::fs::read(source.join(CONFIG_FILE)).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    let config=source_config(&value,&options)?;
    let device=dre_core::gpu_device().autodiff();device.seed(options.seed);
    let mut model=config.init(&device).map_err(|e|e.to_string())?;
    let scratch=options.output.with_extension("tensor-transfer.tmp");
    let imported=import_v10(source,&mut model,&config.train.optimizer,&scratch).map_err(|e|e.to_string())?;
    let (files,tokenizer)=TokenizerFiles::read(&source.join(TOKENIZER_CONFIG_FILE)).map_err(|e|e.to_string())?;
    if tokenizer.model_sha256_hex()!=config.text.tokenizer_model_sha256||tokenizer.vocab_size()!=config.text.vocab_size {
        return Err("source tokenizer identity differs from transferred encoder config".into());
    }
    let manifest=serde_json::to_value(&imported.manifest).map_err(|e|e.to_string())?;
    let state=ResumeState {version:1,next_step:0,total_steps:options.steps,elapsed_seconds:0.0,consumed_tokens:0,rng_seed:options.seed,
        accumulation:options.accumulation,batch_documents:options.batch_documents,batch_tokens:options.batch_tokens,
        packing:options.packing_limits(&config),packing_policy:PACKING_POLICY.into(),best_f1:None,latest_f1:None,
        loader:Value::Null,validation_identity:String::new(),validation_per_shard:options.validation_per_shard,
        recorded_options:serde_json::to_value(&options).map_err(|e|e.to_string())?,tensor_transfer:Some(manifest.clone()),
        nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,failed_batch:None};
    save_production_bundle(&options.output,"latest",&model,&config,&files,&imported.optimizer,&state).map_err(|e|e.to_string())?;
    println!("{}",serde_json::json!({"bundle":options.output.join("latest"),"transfer_manifest":options.output.join("latest").join(TRANSFER_MANIFEST_FILE),
        "tensor_transfer":manifest,"source_resume_provenance":imported.source_resume,"new_experiment_step":0}));
    Ok(())
}
fn main()->ExitCode {
    let args:Vec<_>=std::env::args_os().skip(1).collect();
    if args.len()!=4||args[0]!="--source"||args[2]!="--config" {
        eprintln!("usage: import_triplet --source IMMUTABLE_V10_BUNDLE --config OPTIONS.json");return ExitCode::from(2);
    }
    match run(&PathBuf::from(&args[1]),&PathBuf::from(&args[3])) {Ok(())=>ExitCode::SUCCESS,Err(error)=>{eprintln!("triplet import failed: {error}");ExitCode::FAILURE}}
}
