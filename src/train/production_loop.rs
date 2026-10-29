//! Resumable production whole-triplet diffusion training. One optimizer update per logical batch.
use std::collections::HashSet;
use std::fs::{File,OpenOptions};
use std::io::Write;
use std::path::{Path,PathBuf};
use std::sync::atomic::{AtomicBool,Ordering};
use std::time::{Instant,SystemTime,UNIX_EPOCH};
use burn::module::{Module,ModuleVisitor,Param};
use burn::optim::{GradientsAccumulator,GradientsParams};
use burn::prelude::*;
use dre_core::{BatchLayout,DocumentLayout,Precision,gpu_device};
use dre_relations::SlotPlan;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::{OntologyConfig,RelationExtractor,RelationExtractorConfig,TextConfig};
use super::checkpoint_bundle::{TOKENIZER_CONFIG_FILE,TokenizerFiles,load_bundle};
use super::production_checkpoint::{OPTIMIZER_FILE,ResumeState,cleanup_incomplete_bundles,production_optimizer,read_resume,save_production_bundle};
use super::production_data::{Loader,LoaderConfig,LoaderState,ProductionExample,fixed_validation};
use super::production_gradient::clip_and_split;
use super::production_memory::{MINIMUM_RESERVE_BYTES,MemoryGuard,memory_snapshot};
use super::production_packing::{PACKING_POLICY,MicrobatchLimits,PlannedMicrobatch,plan_query_microbatches};

static STOP:AtomicBool=AtomicBool::new(false);
unsafe extern "C" {fn signal(number:i32,handler:extern "C" fn(i32))->usize;}
extern "C" fn stop(_:i32){STOP.store(true,Ordering::Relaxed);}
struct InitializeParameters;
impl ModuleVisitor for InitializeParameters {
    fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>){let _=parameter.val();}
}

#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct ProductionOptions {
    pub prepared_root:PathBuf,pub checked_root:PathBuf,pub tokenizer:PathBuf,pub output:PathBuf,
    pub steps:usize,pub train_indefinitely:bool,pub training_tokens:u64,
    pub batch_documents:usize,pub batch_tokens:usize,pub accumulation:usize,pub workers:usize,
    pub row_tokens:usize,pub row_slots:usize,pub max_padded_tokens:usize,pub max_padded_slots:usize,
    pub max_documents_per_microbatch:Option<usize>,pub slot_chunk:usize,
    pub validation_per_shard:usize,pub checked_diagnostics:bool,pub eval_interval:usize,
    pub checkpoint_minutes:f64,pub checkpoint_steps:Option<usize>,pub seed:u64,pub precision:Precision,
    pub learning_rate:f64,pub warmup_steps:usize,pub memory_headroom_bytes:u64,
    pub freeze_encoder:bool,pub contextual_feedback:bool,
    pub trial:bool,pub throughput_only:bool,pub retry_nonfinite_gradient_once:bool,
}
impl Default for ProductionOptions {
    fn default()->Self {
        Self {prepared_root:PathBuf::from("data/relations/prepared"),checked_root:PathBuf::from("data/relations/checked"),
            tokenizer:PathBuf::from("models/tokenizer/tokenizer.json"),output:PathBuf::from("runs/triplet"),
            steps:10000,train_indefinitely:false,training_tokens:100_000_000,batch_documents:16,batch_tokens:0,accumulation:1,
            workers:4,row_tokens:512,row_slots:256,max_padded_tokens:2048,max_padded_slots:1024,
            max_documents_per_microbatch:None,slot_chunk:64,validation_per_shard:2,checked_diagnostics:false,
            eval_interval:150,checkpoint_minutes:30.0,checkpoint_steps:None,seed:20261029,precision:Precision::Fp32,
            learning_rate:2e-4,warmup_steps:500,memory_headroom_bytes:MINIMUM_RESERVE_BYTES,
            freeze_encoder:true,contextual_feedback:true,trial:false,throughput_only:false,retry_nonfinite_gradient_once:false}
    }
}
impl ProductionOptions {
    pub fn loader_config(&self)->LoaderConfig {
        LoaderConfig {prepared_root:self.prepared_root.clone(),checked_root:self.checked_root.clone(),
            tokenizer_config:self.tokenizer.clone(),max_tokens:dre_encoder::EncoderConfig::new().max_tokens,
            documents_per_batch:self.batch_documents,tokens_per_batch:self.batch_tokens,workers:self.workers,seed:self.seed,
            training_tokens:self.training_tokens,
            train_indefinitely:self.train_indefinitely,allocation_recovery:Some(self.output.join(super::production_recovery::JOURNAL_FILE))}
    }
    pub fn packing_limits(&self,config:&RelationExtractorConfig)->MicrobatchLimits {
        MicrobatchLimits {row_tokens:self.row_tokens,row_slots:self.row_slots,max_padded_tokens:self.max_padded_tokens,
            max_padded_slots:self.max_padded_slots,length_bucket:32,max_document_tokens:config.train.max_document_tokens}
    }
    fn validate(&self)->Result<(),String> {
        if self.steps==0||self.batch_documents==0||self.accumulation==0||self.workers==0||self.validation_per_shard==0
            ||self.eval_interval==0||self.slot_chunk==0||self.row_tokens==0||self.row_slots<256||self.max_padded_tokens==0
            ||self.max_padded_slots<256||self.checkpoint_steps==Some(0)||self.max_documents_per_microbatch==Some(0)
            ||!self.learning_rate.is_finite()||self.learning_rate<=0.0||!self.checkpoint_minutes.is_finite()
            ||self.checkpoint_minutes<=0.0||self.memory_headroom_bytes<MINIMUM_RESERVE_BYTES
            ||self.throughput_only&&!self.trial {
            return Err("invalid triplet production schedule, capacity, or memory policy".into());
        }
        Ok(())
    }
}
pub fn prepare_production_data(options:&ProductionOptions)->Result<Value,String> {
    let started=Instant::now();let labels=Loader::discover(&options.loader_config())?;
    Ok(json!({"kind":"data_inventory","labels":labels.len(),"seconds":started.elapsed().as_secs_f64(),"prepared_root":options.prepared_root}))
}
fn host<const D:usize>(tensor:Tensor<D>)->Vec<f32>{tensor.into_data().try_to_vec_as::<f32>().expect("float tensor")}
pub(super) fn seed(base:u64,step:usize,micro:usize)->u64 {
    let mut x=base^(step as u64).wrapping_mul(0x9e3779b97f4a7c15)^(micro as u64).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);x^(x>>31)
}
fn physical_input_data(examples:&[ProductionExample],physical:&PlannedMicrobatch,pad:u32,pad_document_axis:bool,device:&Device)->(Vec<i32>,BatchLayout,usize) {
    let host=DocumentLayout::packed(physical.placement.iter().map(|row|row.iter()
        .map(|&index|examples[index].tokenized.len()).collect()).collect(),physical.tokens);
    let capacity=host.document_capacity().next_power_of_two();
    let host=if pad_document_axis {host.with_document_padding(capacity)}else{host};
    let mut ids=vec![pad as i32;physical.placement.len()*physical.tokens];let mut used=0;
    for (row,indices) in physical.placement.iter().enumerate(){let mut offset=0;
        for &index in indices {for &id in examples[index].tokenized.ids(){ids[row*physical.tokens+offset]=id as i32;offset+=1;used+=1;}}
    }
    (ids,BatchLayout::new(host,device),used)
}
fn log(file:&mut File,mut value:Value)->Result<(),String> {
    value["unix_time"]=json!(SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e|e.to_string())?.as_secs_f64());
    writeln!(file,"{value}").and_then(|_|file.flush()).map_err(|e|e.to_string())
}
fn loader_snapshot(loader:&Loader,path:&Path)->Result<Value,String> {
    let mut snapshot=loader.snapshot();snapshot.config.tokenizer_config=path.to_owned();serde_json::to_value(snapshot).map_err(|e|e.to_string())
}
fn validation(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    tokenizer:&TokenizerFiles,device:&Device)->Result<Value,String> {
    let tokenizer=dre_text::SentencePieceTokenizer::from_model_bytes(&tokenizer.model_bytes).map_err(|e|e.to_string())?;
    crate::eval::production_validation::extraction_validation(model,config,examples,tokenizer,crate::extract::ExtractionMode::ProposedEntities,device)
}
pub fn production_train(options:&ProductionOptions)->Result<(),String>{production_train_with_device(options,gpu_device)}

fn production_train_with_device(options:&ProductionOptions,make_device:impl FnOnce()->Device)->Result<(),String> {
    options.validate()?;
    cleanup_incomplete_bundles(&options.output).map_err(|e|e.to_string())?;
    STOP.store(false,Ordering::Relaxed);
    let memory_guard=MemoryGuard::start(options.memory_headroom_bytes,&STOP)?;
    unsafe{signal(15,stop);signal(2,stop);}
    let plain=make_device();let device=plain.clone().autodiff();
    let latest=options.output.join("latest");
    let mut loader_config=options.loader_config();
    let (config,mut model,tokenizer_files,tokenizer,mut state)=if latest.exists(){
        let bundle=load_bundle(&latest,&device).map_err(|e|e.to_string())?;
        let mut state=read_resume(&latest).map_err(|e|e.to_string())?;
        if state.recorded_options!=serde_json::to_value(options).map_err(|e|e.to_string())? {
            return Err("native triplet resume options differ from saved experiment; import into a separate output to change policy".into());
        }
        if bundle.config.denoiser.contextual_feedback!=options.contextual_feedback {
            return Err("native feedback context policy differs from recorded production options".into());
        }
        loader_config.tokenizer_config=latest.join(TOKENIZER_CONFIG_FILE);
        if !state.loader.is_null(){let mut saved:LoaderState=serde_json::from_value(state.loader).map_err(|e|e.to_string())?;
            saved.config.tokenizer_config=loader_config.tokenizer_config.clone();state.loader=serde_json::to_value(saved).map_err(|e|e.to_string())?;}
        (bundle.config,bundle.model,bundle.tokenizer_files,bundle.tokenizer,state)
    }else{
        let (files,tokenizer)=TokenizerFiles::read(&options.tokenizer).map_err(|e|e.to_string())?;
        if !options.trial&&tokenizer.vocab_size()!=131072{return Err("production requires the 131072-piece tokenizer; fixture models are trial-only".into());}
        let ontology=OntologyConfig::new(Loader::discover(&loader_config)?,"NO_RELATION".into());
        let text=TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
        let mut config=RelationExtractorConfig::for_tokenizer(text,ontology);
        config.encoder=config.encoder.with_precision(options.precision);
        config.denoiser.slot_chunk=options.slot_chunk;config.train.optimizer.learning_rate=options.learning_rate;
        config.denoiser.contextual_feedback=options.contextual_feedback;
        config.train.optimizer.warmup_steps=options.warmup_steps;config.train.freeze_encoder=options.freeze_encoder;
        config.train.max_document_tokens=config.encoder.max_tokens;
        config.train.sampling_seed=options.seed;device.seed(options.seed);
        let model=config.init(&device).map_err(|e|e.to_string())?;model.visit(&mut InitializeParameters);
        let state=ResumeState{version:1,next_step:0,total_steps:options.steps,elapsed_seconds:0.0,consumed_tokens:0,
            rng_seed:options.seed,accumulation:options.accumulation,batch_documents:options.batch_documents,batch_tokens:options.batch_tokens,
            packing:options.packing_limits(&config),packing_policy:PACKING_POLICY.into(),best_f1:None,latest_f1:None,loader:Value::Null,
            validation_identity:String::new(),validation_per_shard:options.validation_per_shard,
            recorded_options:serde_json::to_value(options).map_err(|e|e.to_string())?,tensor_transfer:None,
            nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,failed_batch:None};
        (config,model,files,tokenizer,state)
    };
    config.validate().map_err(|e|e.to_string())?;
    model.encoder=model.encoder.set_require_grad(!config.train.freeze_encoder);
    let limits=options.packing_limits(&config);
    let mut loader=if state.loader.is_null(){Loader::new(loader_config.clone(),&config.ontology)?}else{
        Loader::restore(loader_config.clone(),&config.ontology,serde_json::from_value(state.loader.clone()).map_err(|e|e.to_string())?)?};
    let recovery=super::production_recovery::AllocationRecovery::install(options.output.join(super::production_recovery::JOURNAL_FILE),loader.allocation_recovery().clone());
    let validation_set=fixed_validation(&loader_config,&config.ontology,options.validation_per_shard)?;
    let (mut heldout,checked):(Vec<_>,Vec<_>)=validation_set.examples.into_iter().partition(|example|example.record.split=="validation");
    heldout.sort_by_key(|example|(example.tokenized.len()/32,triplet_slot_count(example)));
    if heldout.is_empty(){return Err("no native validation documents".into());}
    let identity=dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&heldout.iter().chain(&checked)
        .map(|example|&example.record).collect::<Vec<_>>()).map_err(|e|e.to_string())?));
    if !state.validation_identity.is_empty()&&state.validation_identity!=identity{return Err("fixed validation subset changed since checkpoint".into());}
    state.validation_identity=identity;
    let pad=tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad>")?;
    let mut optimizer=production_optimizer(&config.train.optimizer);
    if latest.exists(){optimizer=optimizer.load(latest.join(OPTIMIZER_FILE)).map_err(|e|format!("optimizer load: {e:?}"))?;}
    std::fs::create_dir_all(&options.output).map_err(|e|e.to_string())?;
    let mut metrics=OpenOptions::new().create(true).append(true).open(options.output.join("metrics.jsonl")).map_err(|e|e.to_string())?;
    let bundled_tokenizer=latest.join(TOKENIZER_CONFIG_FILE);
    state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
    if !latest.exists(){save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state).map_err(|e|e.to_string())?;}
    log(&mut metrics,json!({"kind":"start","options":options,"step":state.next_step,"model":config.model,
        "validation_identity":state.validation_identity,"query_count":"next_power_of_two(max(256,ceil(T/2)))","rounds":10,"feedback":8,"draws":16}))?;
    let started=Instant::now();let elapsed_before=state.elapsed_seconds;let mut checkpoint=Instant::now();
    let no_tables=HashSet::new();
    while (options.train_indefinitely||state.next_step<state.total_steps)&&!STOP.load(Ordering::Relaxed){
        let step_started=Instant::now();let step=state.next_step;
        let before=loader.snapshot();let mut examples=Vec::new();
        for _ in 0..options.accumulation{let batch=loader.next_batch()?;if batch.is_empty(){break;}examples.extend(batch);}
        if examples.is_empty(){break;}
        let hash=super::production_recovery::batch_identity(&examples);
        if state.failed_batch.as_ref().is_some_and(|failed|failed!=&hash){return Err("pending numeric retry drew a different logical batch".into());}
        let planned=triplet_plans(&examples,&limits)?;
        let plans=super::production_recovery::constrain_plans(planned,&examples,&limits,
            recovery.journal().batches.get(&hash),options.max_documents_per_microbatch,
            |index|triplet_slot_count(&examples[index]),plan_query_microbatches)?;
        let mut retried=state.failed_batch.is_some();
        let (grads,norm,loss,rounds,tokens,slots)=loop{
            let mut accumulated=GradientsAccumulator::<RelationExtractor>::new();let mut loss=0.0;let mut tokens=0;let mut slots=0;
            let mut rounds=[0.0f64;JOINT_METRIC_VALUES];let mut objective_failure=None;
            for (micro,physical) in plans.iter().enumerate(){
                recovery.enter(&hash,step,physical,&examples);device.seed(seed(state.rng_seed,step,micro));
                match triplet_objective(&model,&config,&examples,physical,step,state.rng_seed,0,pad,&device){
                    Ok(mut objective)=>{
                        loss+=f64::from(host(objective.total.inner())[0]);tokens+=objective.tokens;slots+=objective.slots;
                        let values=host(objective.joint_round_metrics.inner().reshape([JOINT_METRIC_VALUES]));
                        for (sum,values) in rounds.chunks_exact_mut(JOINT_METRIC_WIDTH).zip(values.chunks_exact(JOINT_METRIC_WIDTH)) {
                            for index in 0..11 {sum[index]+=f64::from(values[index]);}
                            for index in 11..29 {sum[index]+=f64::from(values[index])*f64::from(values[10]);}
                            sum[29]+=f64::from(values[29]);
                            for index in 30..40 {sum[index]+=f64::from(values[index])*f64::from(values[10]);}
                        }
                        if let Some(grads)=objective.gradients.take(){recovery.finish_microbatch(&model,&grads);accumulated.accumulate(&model,grads);}else{recovery.leave();}
                    },
                    Err(error) if error.starts_with("non-finite triplet objective")=>{objective_failure=Some(error);recovery.leave();break;},
                    Err(error)=>return Err(error),
                }
            }
            let (grads,_,norm)=clip_and_split(&model,accumulated.grads(),&no_tables,config.train.optimizer.gradient_clip_norm);
            if objective_failure.is_none()&&norm.is_finite()&&loss.is_finite(){
                for values in rounds.chunks_exact_mut(JOINT_METRIC_WIDTH){
                    let rows=values[10].max(1.0);for value in &mut values[11..29]{*value/=rows;}
                    for value in &mut values[30..40]{*value/=rows;}
                }
                break(grads,norm,loss,rounds,tokens,slots);
            }
            state.nonfinite_gradient_failures+=1;
            let reason=objective_failure.unwrap_or_else(||format!("non-finite triplet gradient norm {norm}"));
            state.failed_batch=Some(hash.clone());state.loader=serde_json::to_value(&before).map_err(|e|e.to_string())?;
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state).map_err(|e|e.to_string())?;
            if retried||!options.retry_nonfinite_gradient_once{return Err(format!("{} {reason}",super::production_checkpoint::NONFINITE_GRADIENT_RETRY_EXHAUSTED));}
            state.nonfinite_gradient_retries+=1;retried=true;
        };
        let rate=state.learning_rate(&config.train.optimizer,step);
        model=optimizer.step(rate,model,grads);recovery.finish_optimizer(&model);
        state.next_step+=1;state.consumed_tokens+=tokens as u64;state.failed_batch=None;
        state.elapsed_seconds=elapsed_before+started.elapsed().as_secs_f64();state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
        let update_seconds=step_started.elapsed().as_secs_f64();
        let cuda_memory=super::production_memory::cuda_memory_snapshot();
        log(&mut metrics,json!({"kind":"step","step":state.next_step,"loss":loss,"gradient_norm":norm,"learning_rate":rate,
            "tokens":tokens,"slots":slots,"consumed_tokens":state.consumed_tokens,"seconds":update_seconds,
            "rounds":joint_round_report(&rounds),"memory":memory_snapshot(),"cuda_memory":cuda_memory,
            "feedback_offsets":host(model.denoiser.feedback_offsets().inner()),
            "repeat_levels":host(model.denoiser.repeat_levels().inner().reshape([27])),
            "feedback_field_gates":host(model.denoiser.field_gates.val().inner()),
            "feedback_chosen_gate":host(model.denoiser.chosen_gate.val().inner()),
            "h2_endpoint_prior_strengths":host(Tensor::cat(model.mention_head.endpoint_prior_strengths()
                .into_iter().map(|value|value.inner()).collect(),0))}))?;
        let last=!options.train_indefinitely&&state.next_step==state.total_steps;
        if !options.throughput_only&&(last||state.next_step%options.eval_interval==0){
            plain.seed(seed(state.rng_seed,state.next_step,usize::MAX));
            let report=validation(&model.valid(),&config,&heldout,&tokenizer_files,&plain)?;
            let f1=report["f1"].as_f64().or_else(||report["metrics"]["f1"].as_f64()).ok_or("validation report lacks numeric f1")?;
            let best=state.record_selection(f1);log(&mut metrics,json!({"kind":"validation","step":state.next_step,"report":report}))?;
            if options.checked_diagnostics&&!checked.is_empty(){let report=validation(&model.valid(),&config,&checked,&tokenizer_files,&plain)?;
                log(&mut metrics,json!({"kind":"checked_diagnostics","step":state.next_step,"report":report}))?;}
            if best{save_production_bundle(&options.output,"best",&model,&config,&tokenizer_files,&optimizer,&state).map_err(|e|e.to_string())?;}
        }
        if last||checkpoint.elapsed().as_secs_f64()>=options.checkpoint_minutes*60.0
            ||options.checkpoint_steps.is_some_and(|interval|state.next_step%interval==0){
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state).map_err(|e|e.to_string())?;checkpoint=Instant::now();
        }
    }
    state.elapsed_seconds=elapsed_before+started.elapsed().as_secs_f64();state.loader=loader_snapshot(&loader,&bundled_tokenizer)?;
    save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state).map_err(|e|e.to_string())?;
    log(&mut metrics,json!({"kind":"finish","step":state.next_step,"consumed_tokens":state.consumed_tokens,"best_f1":state.best_f1,
        "memory_guard":memory_guard.checkpoint_requested(),"elapsed_seconds":state.elapsed_seconds}))?;
    if memory_guard.checkpoint_requested(){return Err("memory guard requested graceful checkpoint exit".into());}
    Ok(())
}

#[path="production_query.rs"]
mod source_training;
pub(crate) use source_training::{triplet_objective,triplet_plans};
use source_training::{triplet_slot_count,JOINT_METRIC_WIDTH,JOINT_METRIC_VALUES,joint_round_report};
