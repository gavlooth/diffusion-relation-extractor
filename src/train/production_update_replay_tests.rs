//! Ignored, diagnostic-only CUDA replay of an actual native production update.
//!
//! Run the SAME test executable with DRE_NATIVE_REPLAY_MODE=timed or verification:
//!   DRE_NATIVE_REPLAY_INPUT=/absolute/frozen-run/best \
//!   DRE_NATIVE_REPLAY_INPUT_MANIFEST_SHA256=<sha256> \
//!   DRE_NATIVE_REPLAY_OUTPUT=/absolute/new-diagnostic-output \
//!   DRE_NATIVE_REPLAY_BUILD_SOURCE=<commit-used-to-build-this-executable> \
//!   DRE_NATIVE_REPLAY_MODE=timed <test-executable> --ignored --exact \
//!     train::production_loop::production_update_replay_tests::actual_native_production_update_replay_cuda \
//!     --nocapture --test-threads=1
//!
//! Freeze the current native-v11 bundle, never a production rollback bundle. The
//! frozen copy's recorded_options.output and loader allocation_recovery must name
//! its immutable parent run, with that run's recovery journal frozen alongside it.
//! Re-hash the copied resume/manifest when normalizing those managed artifact paths;
//! never rewrite the production source. No data/source paths may be substituted.
//! Every replay starts with a byte-identical fresh copy of this one input bundle.
//! Production's existing resume contract alone relocates output, bundled tokenizer
//! and recovery-journal identities. Other diagnostic/provenance paths are untouched.
//!
//! Timed mode keeps one CUDA device/client/process alive for warmup1+measured3.
//! Its primary value is the existing production metrics step.seconds boundary,
//! including completed optimizer buffers, memory cleanup and loader snapshot.
//! Startup, copy, native save and total call wall are separate. Verification runs
//! once, untimed, with synchronized phase telemetry and full pre/post-clip adjoints
//! plus all four accumulated logflow channels. Its downloads NEVER enter timed
//! runs. Parameter/Adam post-state stays losslessly in native BPK files; JSON
//! inventory includes every local Adam clock, and separate indexes hash every
//! tensor payload without executing a CPU model.
//!
//! Cost: timed output retains four updated native bundles (roughly 4*input bytes;
//! atomic saving temporarily needs one additional bundle). Verification retains
//! one updated native bundle plus two full f32 adjoint archives and four small
//! circuit channels. Downloads are streamed one parameter at a time, so additional
//! host memory uses one largest parameter buffer plus BPK readers.
//! Normal training still needs its full native model/optimizer/graph GPU memory.
//! The CPU-file-only comparison test below removes only diagnostic repeat/latest
//! copies after it durably records successful equivalence. It retains tensor
//! archives, timing/phase logs and comparison receipts; immutable input is untouched.
//!
//! Capture limits: timed records expose existing shape/objective phase telemetry,
//! the ordered logical batch hash and the final microbatch's placement. Only the
//! verification observer records every record ID/hash and every full placement.
//! No individual per-example objective or per-microbatch adjoint is manufactured:
//! components come from native step/denoising telemetry; adjoints/flows are logical sums.
use super::*;
use std::cell::RefCell;
use std::collections::{BTreeMap,BTreeSet};
use std::io::{BufRead,BufReader};
use burn::store::{bridge,burn_pack::Reader};
use dre_relations::joint_circuit::LogCircuitFlows;
use sha2::{Digest,Sha256};
use super::super::checkpoint_bundle::{checksum,verified_bundle_manifest,verified_training_resume,
    is_intrinsic_parameter,MANIFEST_FILE,WEIGHTS_FILE};
use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
use super::super::production_recovery::{JOURNAL_FILE,CURRENT_BATCH_FILE,document_identity};

const TEST_NAME:&str="train::production_loop::production_update_replay_tests::actual_native_production_update_replay_cuda";

fn require(condition:bool,message:impl Into<String>)->Result<(),String>{
    if condition {Ok(())}else{Err(message.into())}
}
fn json_file(path:&Path,value:&impl Serialize)->Result<(),String>{
    let file=OpenOptions::new().write(true).create_new(true).open(path).map_err(|e|format!("{}: {e}",path.display()))?;
    let mut file=BufWriter::new(file);
    serde_json::to_writer_pretty(&mut file,value).map_err(|e|e.to_string())?;
    file.write_all(b"\n").and_then(|_|file.flush()).and_then(|_|file.get_ref().sync_all()).map_err(|e|e.to_string())?;
    if let Some(parent)=path.parent(){File::open(parent).and_then(|file|file.sync_all()).map_err(|e|e.to_string())?;}
    Ok(())
}
fn read_json(path:&Path)->Result<Value,String>{
    serde_json::from_reader(File::open(path).map_err(|e|format!("{}: {e}",path.display()))?).map_err(|e|e.to_string())
}
fn json_lines(path:&Path)->Result<Vec<Value>,String>{
    BufReader::new(File::open(path).map_err(|e|format!("{}: {e}",path.display()))?).lines()
        .map(|line|serde_json::from_str(&line.map_err(|e|e.to_string())?).map_err(|e|e.to_string())).collect()
}
fn env_string(name:&str)->Result<String,String>{
    std::env::var(name).map_err(|_|format!("set {name}; see {TEST_NAME} module documentation"))
}
fn absolute_existing(name:&str)->Result<PathBuf,String>{
    let path=PathBuf::from(env_string(name)?);
    require(path.is_absolute(),format!("{name} must be absolute"))?;
    let canonical=std::fs::canonicalize(&path).map_err(|e|format!("{}: {e}",path.display()))?;
    require(path==canonical,format!("{name} must be canonical, without symlink aliases"))?;
    Ok(canonical)
}

#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
struct SourceFile {bytes:u64,sha256:String}
#[derive(Debug,Clone,PartialEq,Eq,Serialize)]
struct SourceSnapshot {bundle:BTreeMap<String,SourceFile>,recovery:Option<SourceFile>,runtime_data:Value}
fn file_identity(path:&Path)->Result<SourceFile,String>{
    let metadata=std::fs::symlink_metadata(path).map_err(|e|format!("{}: {e}",path.display()))?;
    require(metadata.is_file(),format!("expected regular, non-symlink file: {}",path.display()))?;
    Ok(SourceFile{bytes:metadata.len(),sha256:checksum(path).map_err(|e|e.to_string())?})
}
fn bundle_files(path:&Path)->Result<BTreeMap<String,SourceFile>,String>{
    std::fs::read_dir(path).map_err(|e|e.to_string())?.map(|entry|{
        let entry=entry.map_err(|e|e.to_string())?;
        let name=entry.file_name().into_string().map_err(|_|"non-UTF8 bundle filename".to_owned())?;
        Ok((name,file_identity(&entry.path())?))
    }).collect()
}
fn runtime_data_identity(input:&Path)->Result<Value,String>{
    let resume=read_json(&input.join(super::super::production_checkpoint::RESUME_FILE))?;
    let loader:LoaderState=serde_json::from_value(resume["loader"].clone()).map_err(|e|e.to_string())?;
    for shard in &loader.shards {
        let metadata=std::fs::metadata(&shard.path).map_err(|e|format!("{}: {e}",shard.path.display()))?;
        require(metadata.is_file()&&metadata.len()==shard.bytes,format!("declared training shard byte identity changed: {}",shard.path.display()))?;
        require(checksum(&shard.path).map_err(|e|e.to_string())?==shard.sha256,
            format!("fresh training shard checksum differs from saved identity: {}",shard.path.display()))?;
    }
    let options:ProductionOptions=serde_json::from_value(resume["recorded_options"].clone()).map_err(|e|e.to_string())?;
    let negatives=options.checked_training_negatives.as_ref().map(|input|->Result<Value,String>{
        input.validate()?;let file=file_identity(&input.path)?;
        require(file.sha256==input.sha256,"checked-training-negative input SHA changed")?;
        let manifest=read_json(&input.path)?;
        Ok(json!({"path":input.path,"file":file,"declared_sha256":input.sha256,
            "source_model_sha256":manifest["source_model_sha256"],"input_records_sha256":manifest["input_records_sha256"],
            "selection_sha256":manifest["selection_sha256"],"verdicts_sha256":manifest["verdicts_sha256"]}))
    }).transpose()?;
    Ok(json!({"train_shards":loader.shards,"checked_training_negatives":negatives,
        "validation_identity":resume["validation_identity"],
        "training_hash_validation":"every source snapshot freshly hashes all declared shards and verifies saved SHA/bytes outside update timing; native Loader::restore independently verifies each replay"}))
}
fn source_snapshot(input:&Path)->Result<SourceSnapshot,String>{
    let journal=input.parent().ok_or("input lacks frozen run parent")?.join(JOURNAL_FILE);
    let recovery=match std::fs::symlink_metadata(&journal){
        Ok(_)=>Some(file_identity(&journal)?),
        Err(e) if e.kind()==std::io::ErrorKind::NotFound=>None,
        Err(e)=>return Err(e.to_string()),
    };
    Ok(SourceSnapshot{bundle:bundle_files(input)?,recovery,runtime_data:runtime_data_identity(input)?})
}
fn create_output(input:&Path)->Result<PathBuf,String>{
    let output=PathBuf::from(env_string("DRE_NATIVE_REPLAY_OUTPUT")?);
    require(output.is_absolute(),"DRE_NATIVE_REPLAY_OUTPUT must be absolute")?;
    let parent=output.parent().ok_or("diagnostic output lacks parent")?;
    let parent=std::fs::canonicalize(parent).map_err(|e|format!("output parent must exist: {e}"))?;
    let name=output.file_name().ok_or("diagnostic output lacks filename")?;
    require(parent.join(name)==output,"diagnostic output must have a canonical parent")?;
    let frozen_root=input.parent().ok_or("input lacks frozen run parent")?;
    require(!output.starts_with(frozen_root)&&!frozen_root.starts_with(&output),
        "diagnostic output must not overlap the immutable input run")?;
    std::fs::create_dir(&output).map_err(|e|format!("output must be a NEW directory: {e}"))?;
    Ok(output)
}
fn copy_seed(input:&Path,output:&Path,expected:&SourceSnapshot)->Result<f64,String>{
    let started=Instant::now();
    std::fs::create_dir(output).map_err(|e|e.to_string())?;
    let latest=output.join("latest");std::fs::create_dir(&latest).map_err(|e|e.to_string())?;
    for name in expected.bundle.keys(){
        let target=latest.join(name);
        // fs::copy, not hard links: native atomic replacement may never share writable source inodes.
        std::fs::copy(input.join(name),&target).map_err(|e|e.to_string())?;
        File::open(&target).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;
    }
    File::open(&latest).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;
    let copy_seconds=started.elapsed().as_secs_f64();
    require(bundle_files(&latest)?==expected.bundle,"fresh native seed is not byte-identical to immutable input")?;
    Ok(copy_seconds)
}

#[derive(Clone)]
struct ParameterIdentity {name:String,shape:Vec<usize>}
fn parameter_identities(bundle:&Path)->Result<BTreeMap<u64,ParameterIdentity>,String>{
    let tensors=Reader::from_file_exact(bundle.join(WEIGHTS_FILE)).and_then(Reader::into_tensors).map_err(|e|e.to_string())?;
    let mut result=BTreeMap::new();
    for tensor in tensors {
        if let Some(id)=tensor.param_id {
            require(result.insert(id,ParameterIdentity{name:tensor.name,shape:tensor.shape.to_vec()}).is_none(),"duplicate native parameter ID")?;
        }
    }
    Ok(result)
}

/// Header-free little-endian IEEE-f32 values; the JSON index defines every range,
/// including absent gradients (no fabricated zeros), names, IDs, shapes and dtype.
struct FloatArchive {file:BufWriter<File>,path:PathBuf,offset:u64,entries:Vec<Value>}
impl FloatArchive {
    fn new(path:PathBuf)->Result<Self,String>{
        let file=OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e|e.to_string())?;
        Ok(Self{file:BufWriter::new(file),path,offset:0,entries:Vec::new()})
    }
    fn tensor<const D:usize>(&mut self,mut identity:Value,tensor:Option<Tensor<D>>)->Result<(),String>{
        if let Some(tensor)=tensor {
            let shape=tensor.dims();
            let values=tensor.into_data().try_to_vec_as::<f32>().map_err(|e|format!("f32 capture: {e:?}"))?;
            let bytes=(values.len() as u64).checked_mul(4).ok_or("capture byte length overflow")?;
            identity["present"]=json!(true);identity["shape"]=json!(shape.as_slice());
            identity["dtype"]=json!("f32le");identity["byte_offset"]=json!(self.offset);identity["byte_length"]=json!(bytes);
            for value in values {self.file.write_all(&value.to_le_bytes()).map_err(|e|e.to_string())?;}
            self.offset=self.offset.checked_add(bytes).ok_or("capture offset overflow")?;
        }else{
            identity["present"]=json!(false);identity["byte_offset"]=Value::Null;identity["byte_length"]=json!(0);
        }
        self.entries.push(identity);Ok(())
    }
    fn finish(mut self)->Result<Value,String>{
        self.file.flush().and_then(|_|self.file.get_ref().sync_all()).map_err(|e|e.to_string())?;
        let index=json!({"format":"dre-native-update-f32le-1","archive":self.path.file_name().map(|name|name.to_string_lossy()),"bytes":self.offset,
            "sha256":checksum(&self.path).map_err(|e|e.to_string())?,"tensors":self.entries});
        let index_path=self.path.with_extension("json");json_file(&index_path,&index)?;
        Ok(json!({"archive":self.path,"index":index_path,"bytes":self.offset,"sha256":index["sha256"]}))
    }
}
struct GradientCapture<'a> {
    gradients:&'a GradientsParams,identities:&'a BTreeMap<u64,ParameterIdentity>,seen:BTreeSet<u64>,
    archive:FloatArchive,error:Option<String>,
}
impl ModuleVisitor for GradientCapture<'_>{
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
        if self.error.is_some(){return;}
        let result=(||->Result<(),String>{
            let id=param.id.val();
            // Shared parameters are indexed once, exactly as native BPK stores them.
            if !self.seen.insert(id){return Ok(());}
            let identity=self.identities.get(&id).ok_or_else(||format!("parameter {id} absent from native seed"))?;
            require(param.val().dims().as_slice()==identity.shape.as_slice(),format!("{} shape changed",identity.name))?;
            self.archive.tensor(json!({"name":identity.name,"parameter_id":id,"shape":identity.shape,
                "intrinsic_norm_contributor":is_intrinsic_parameter(&identity.name),"dtype":"f32le"}),self.gradients.get::<D>(param.id))
        })();
        if let Err(error)=result{self.error=Some(error);}
    }
}
fn capture_gradients(path:PathBuf,model:&RelationExtractor,gradients:&GradientsParams,
    identities:&BTreeMap<u64,ParameterIdentity>)->Result<Value,String>{
    let mut capture=GradientCapture{gradients,identities,seen:BTreeSet::new(),archive:FloatArchive::new(path)?,error:None};
    model.visit(&mut capture);
    if let Some(error)=capture.error{return Err(error);}
    require(capture.seen.len()==identities.len(),"module visitor did not capture every native parameter, including absent neural adjoints")?;
    capture.archive.finish()
}

struct VerificationObserver {
    output:PathBuf,identities:BTreeMap<u64,ParameterIdentity>,before_count:usize,after_count:usize,
}
thread_local! {static OBSERVER:RefCell<Option<VerificationObserver>>=const{RefCell::new(None)};}
struct ObserverScope;
impl ObserverScope {
    fn install(output:PathBuf,identities:BTreeMap<u64,ParameterIdentity>)->Result<Self,String>{
        OBSERVER.with(|slot|{
            let mut slot=slot.borrow_mut();require(slot.is_none(),"nested native replay observer")?;
            *slot=Some(VerificationObserver{output,identities,before_count:0,after_count:0});Ok(Self)
        })
    }
    fn counts(&self)->(usize,usize){OBSERVER.with(|slot|{
        let slot=slot.borrow();let observer=slot.as_ref().expect("installed observer");(observer.before_count,observer.after_count)
    })}
}
impl Drop for ObserverScope {fn drop(&mut self){OBSERVER.with(|slot|*slot.borrow_mut()=None);}}

pub(super) fn observe_before_clip(model:&RelationExtractor,gradients:&GradientsParams,flows:Option<&LogCircuitFlows>,
    step:usize,batch_hash:&str,examples:&[ProductionExample],plans:&[PlannedMicrobatch])->Result<(),String>{
    OBSERVER.with(|slot|{
        let mut slot=slot.borrow_mut();let Some(observer)=slot.as_mut() else{return Ok(());};
        observer.before_count+=1;
        require(observer.before_count==1,"verification must have exactly one logical accumulation, without numeric retries")?;
        let gradients=capture_gradients(observer.output.join("preclip-adjoints.f32le"),model,gradients,&observer.identities)?;
        let flows=flows.ok_or("native update did not produce intrinsic circuit logflow channels")?;
        let mut archive=FloatArchive::new(observer.output.join("accumulated-logflows.f32le"))?;
        archive.tensor(json!({"name":"initial_positive","domain":"log_nonnegative_mass"}),Some(flows.initial_positive.clone()))?;
        archive.tensor(json!({"name":"initial_negative","domain":"log_nonnegative_mass"}),Some(flows.initial_negative.clone()))?;
        archive.tensor(json!({"name":"transition_positive","domain":"log_nonnegative_mass"}),Some(flows.transition_positive.clone()))?;
        archive.tensor(json!({"name":"transition_negative","domain":"log_nonnegative_mass"}),Some(flows.transition_negative.clone()))?;
        let flows=archive.finish()?;
        let records=examples.iter().enumerate().map(|(index,example)|json!({"logical_index":index,
            "source":example.record.source,"id":example.record.id,"record_sha256":example.record.sha256(),
            "document_identity":document_identity(example),"tokens":example.tokenized.len(),"slots":triplet_slot_count(example)})).collect::<Vec<_>>();
        let plans=plans.iter().enumerate().map(|(microbatch,plan)|json!({"microbatch":microbatch,
            "placement":plan.placement,"tokens":plan.tokens,"slots_per_row":plan.slots_per_row,
            "oversized_document":plan.oversized_document})).collect::<Vec<_>>();
        json_file(&observer.output.join("before-clip.json"),&json!({"step":step,"batch_identity":batch_hash,
            "records":records,"plans":plans,"adjoints":gradients,"logflows":flows,
            "boundary":"actual logical accumulated adjoints and four independent logflow channels before norm or clipping"}))
    })
}
pub(super) fn observe_after_clip(model:&RelationExtractor,gradients:&GradientsParams,norm:f64,max_norm:f64)->Result<(),String>{
    OBSERVER.with(|slot|{
        let mut slot=slot.borrow_mut();let Some(observer)=slot.as_mut() else{return Ok(());};
        observer.after_count+=1;require(observer.after_count==1,"multiple verification clipping attempts")?;
        let gradients=capture_gradients(observer.output.join("clipped-adjoints.f32le"),model,gradients,&observer.identities)?;
        json_file(&observer.output.join("after-clip.json"),&json!({"gradient_norm":norm,"maximum_norm":max_norm,
            "neural_scale":if norm>max_norm {max_norm/norm}else{1.0},"adjoints":gradients,
            "intrinsic_adam_adjoints_removed":true,"intrinsic_logflow_channels_unclipped":true}))
    })
}

fn payload_inventory(bundle:&Path,file:&str,output:&Path)->Result<Value,String>{
    let pack=Reader::from_file_exact(bundle.join(file)).map_err(|e|e.to_string())?;
    let paths=pack.metadata().clone();
    let scalars=pack.scalars().iter().map(|(name,value)|usize::try_from(*value)
        .map(|value|(name.clone(),value)).map_err(|e|e.to_string())).collect::<Result<BTreeMap<_,_>,_>>()?;
    let tensors=pack.into_tensors().map_err(|e|e.to_string())?;
    let mut entries=Vec::with_capacity(tensors.len());
    for tensor in tensors {
        // Native BPK remains the complete payload. This index adds per-tensor f32
        // hashes for comparisons without duplicating model and Adam archives.
        let data=bridge::to_data(&tensor).map_err(|e|e.to_string())?;
        let mut digest=Sha256::new();let mut values=0u64;let mut finite=true;
        for value in data.iter::<f32>(){digest.update(value.to_le_bytes());values+=1;finite&=value.is_finite();}
        entries.push(json!({"name":tensor.name,"parameter_id":tensor.param_id,"shape":tensor.shape,
            "native_dtype":format!("{:?}",tensor.dtype),"f32le_sha256":dre_text::source::sha256_hex(&digest.finalize().into()),
            "elements":values,"all_finite":finite}));
    }
    let receipt=json!({"format":"dre-native-update-bpk-inventory-1","payload":bundle.join(file),
        "sha256":checksum(&bundle.join(file)).map_err(|e|e.to_string())?,"paths":paths,"scalars":scalars,"tensors":entries});
    json_file(output,&receipt)?;Ok(json!({"index":output,"payload":bundle.join(file),"sha256":receipt["sha256"]}))
}
fn phase_wall(records:&[Value],phase:&str)->f64{
    records.iter().filter(|row|row["kind"]=="phase_end"&&row["phase"]==phase)
        .filter_map(|row|row["wall_seconds"].as_f64()).sum()
}
fn phase_workload(records:&[Value])->Vec<Value>{
    records.iter().filter(|row|row["kind"]=="microbatch_objective_complete").map(|row|json!({
        "step":row["step"],"microbatch":row["microbatch"],"attempt":row["attempt"],"tokens":row["tokens"],
        "slots":row["slots"],"logical_documents":row["logical_documents"],"shape":row["shape"]})).collect()
}

fn replay(input:&Path,output:&Path,snapshot:&SourceSnapshot,original:&ResumeState,plain:&Device,
    verification:bool,label:&str)->Result<Value,String>{
    let copy_seconds=copy_seed(input,output,snapshot)?;
    let stop_at=original.next_step.checked_add(1).ok_or("next_step overflow")?;
    let mut options:ProductionOptions=serde_json::from_value(original.recorded_options.clone()).map_err(|e|e.to_string())?;
    options.output=output.to_owned();options.eval_interval=usize::MAX;options.profile_phase_sync=verification;
    require(same_experiment_options(&original.recorded_options,&options)?,"replay changed non-diagnostic native options")?;
    let observer=if verification {Some(ObserverScope::install(output.to_owned(),parameter_identities(input)?)?)}else{None};
    let unix_started=SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e|e.to_string())?.as_secs_f64();
    let started=Instant::now();
    let result=production_train_with_device(&options,Some(stop_at),||plain.clone());
    let invocation_seconds=started.elapsed().as_secs_f64();
    let observer_counts=observer.as_ref().map(ObserverScope::counts);drop(observer);
    // Preserve an error receipt even when the production call refuses or exits early.
    json_file(&output.join("invocation.json"),&json!({"label":label,"mode":if verification{"verification"}else{"timed"},
        "process_id":std::process::id(),"input_step":original.next_step,"stop_at_step":stop_at,
        "production_call_unix_start":unix_started,"production_call_unix_end":unix_started+invocation_seconds,
        "copy_seconds":copy_seconds,"invocation_seconds":invocation_seconds,"result":result.as_ref().err(),
        "phase_log":output.join("phases.jsonl"),"metrics_log":output.join("metrics.jsonl"),"options":options}))?;
    result?;
    if verification {require(observer_counts==Some((1,1)),"verification observer did not capture exactly one pre/post clipping boundary")?;}
    if let Some(expected)=&snapshot.recovery {
        require(file_identity(&output.join(JOURNAL_FILE))?==*expected,
            "native managed relocation did not preserve the frozen recovery journal byte-identically")?;
    }else{
        require(!output.join(JOURNAL_FILE).exists(),"native replay unexpectedly created a recovery journal")?;
    }
    let metrics=json_lines(&output.join("metrics.jsonl"))?;let phases=json_lines(&output.join("phases.jsonl"))?;
    require(!metrics.iter().any(|row|row["kind"]=="validation"||row["kind"]=="checked_diagnostics"),"replay unexpectedly performed quality evaluation")?;
    let updates=metrics.iter().filter(|row|row["kind"]=="step").collect::<Vec<_>>();
    require(updates.len()==1,"native replay must finish exactly one complete optimizer update")?;
    let update=updates[0];
    require(update["step"].as_u64()==Some(stop_at as u64)&&update["optimizer_step"]==true,"native update cursor/optimizer mismatch")?;
    let manifest=verified_bundle_manifest(&output.join("latest")).map_err(|e|e.to_string())?;
    let saved=verified_training_resume(&output.join("latest"),&manifest).map_err(|e|e.to_string())?;
    require(saved.next_step==stop_at,"native saved cursor does not contain the completed update")?;
    require(saved.nonfinite_gradient_retries==original.nonfinite_gradient_retries
        &&saved.nonfinite_gradient_failures==original.nonfinite_gradient_failures,"replay encountered a numerical retry/failure")?;
    require(saved.rng_seed==original.rng_seed&&saved.total_steps==original.total_steps,"native RNG/schedule changed")?;
    require(saved.consumed_tokens.checked_sub(original.consumed_tokens)==update["tokens"].as_u64(),"native token progress differs from metrics")?;
    let startup_seconds=metrics.iter().find(|row|row["kind"]=="start").and_then(|row|row["unix_time"].as_f64())
        .ok_or("native metrics lack start time")?-unix_started;
    let workload=phase_workload(&phases);
    require(workload.len()==update["physical_microbatches"].as_u64().ok_or("missing physical microbatch count")? as usize,
        "native phase workload does not cover every physical microbatch")?;
    let native_current_batch=read_json(&output.join(CURRENT_BATCH_FILE))?;
    require(native_current_batch["step"].as_u64()==Some(original.next_step as u64),
        "native current-batch receipt is not from the replayed update")?;
    let final_save_seconds=phase_wall(&phases,"replay.final_native_save");
    let periodic_save_seconds=phase_wall(&phases,"checkpoint.latest");
    let post_state=if verification {
        Some(json!({"parameters":payload_inventory(&output.join("latest"),WEIGHTS_FILE,&output.join("post-parameters.json"))?,
            "adam":payload_inventory(&output.join("latest"),OPTIMIZER_FILE,&output.join("post-adam.json"))?,
            "optimizer_inventory":output.join("latest").join(OPTIMIZER_INVENTORY_FILE),
            "optimizer_inventory_contents":read_json(&output.join("latest").join(OPTIMIZER_INVENTORY_FILE))?,
            "before_clip":output.join("before-clip.json"),"after_clip":output.join("after-clip.json")}))
    }else{None};
    let receipt=json!({"format":"dre-actual-native-update-replay-1","label":label,"measured":!verification&&label.starts_with("measured"),
        "mode":if verification{"verification"}else{"timed"},"process_id":std::process::id(),"output":output,
        "native_current_batch":native_current_batch,
        "input_step":original.next_step,"saved_step":saved.next_step,"input_consumed_tokens":original.consumed_tokens,
        "saved_consumed_tokens":saved.consumed_tokens,"rng_seed":saved.rng_seed,"copy_seconds":copy_seconds,
        "startup_seconds":startup_seconds,"production_call_seconds":invocation_seconds,
        "production_call_unix_start":unix_started,"production_call_unix_end":unix_started+invocation_seconds,
        "primary_update_seconds":if verification{Value::Null}else{update["seconds"].clone()},
        "verification_update_seconds_not_benchmark":if verification{update["seconds"].clone()}else{Value::Null},
        "final_native_save_seconds":final_save_seconds,"periodic_native_save_seconds":periodic_save_seconds,
        "remaining_call_seconds":invocation_seconds-startup_seconds-update["seconds"].as_f64().ok_or("missing native update wall")?-final_save_seconds-periodic_save_seconds,
        "timing_boundary":update["timing_boundary"],"metrics":update,"workload":workload,
        "phases":output.join("phases.jsonl"),"metrics_log":output.join("metrics.jsonl"),
        "native_saved_files":bundle_files(&output.join("latest"))?,"native_resume":saved,"verification":post_state});
    json_file(&output.join("receipt.json"),&receipt)?;Ok(receipt)
}

fn run_replays(input:&Path,output:&Path,snapshot:&SourceSnapshot,original:&ResumeState,verification:bool)->Result<Vec<Value>,String>{
    let device_started=Instant::now();let plain=gpu_device();let device_seconds=device_started.elapsed().as_secs_f64();
    json_file(&output.join("device.json"),&json!({"device_initialization_seconds":device_seconds,
        "process_id":std::process::id(),"same_device_for_every_replay":true,"backend":"native CUDA"}))?;
    let labels:&[&str]=if verification {&["verification"]}else{&["warmup-0","measured-1","measured-2","measured-3"]};
    let mut receipts=Vec::new();let mut expected_workload=None;
    for &label in labels {
        let receipt=replay(input,&output.join(label),snapshot,original,&plain,verification,label)?;
        let evidence=(receipt["workload"].clone(),receipt["native_current_batch"].clone());
        if let Some(expected)=&expected_workload {require(expected==&evidence,"warmed repeats produced different native batch hash or microbatch workload/order")?;}
        else {expected_workload=Some(evidence);}
        receipts.push(receipt);
    }
    Ok(receipts)
}

#[test]
#[ignore="Actual native-v11 CUDA production update replay; requires immutable input SHA, new output, build-source and mode env"]
fn actual_native_production_update_replay_cuda()->Result<(),String>{
    let input=absolute_existing("DRE_NATIVE_REPLAY_INPUT")?;
    require(input.is_dir(),"native replay input must be a bundle directory")?;
    let expected_manifest=env_string("DRE_NATIVE_REPLAY_INPUT_MANIFEST_SHA256")?;
    require(checksum(&input.join(MANIFEST_FILE)).map_err(|e|e.to_string())?==expected_manifest,"immutable input manifest SHA differs from explicit experiment input")?;
    let source=env_string("DRE_NATIVE_REPLAY_BUILD_SOURCE")?;
    require(source.len()==40&&source.bytes().all(|b|b.is_ascii_hexdigit()),"build-source must identify the 40-hex committed harness source")?;
    let mode=env_string("DRE_NATIVE_REPLAY_MODE")?;
    require(mode=="timed"||mode=="verification","mode must be timed or verification")?;
    let before=source_snapshot(&input)?;
    let manifest=verified_bundle_manifest(&input).map_err(|e|e.to_string())?;
    require(manifest.ablation_switches.get("model").map(String::as_str)==Some(crate::config::TRIPLET_MODEL),"replay requires CURRENT native-v11 input")?;
    let original=verified_training_resume(&input,&manifest).map_err(|e|e.to_string())?;
    let options:ProductionOptions=serde_json::from_value(original.recorded_options.clone()).map_err(|e|e.to_string())?;
    require(options.output==input.parent().ok_or("input lacks run parent")?,
        "freeze a diagnostic input with recorded_options.output normalized to its immutable parent; never read a live production journal")?;
    let loader:LoaderState=serde_json::from_value(original.loader.clone()).map_err(|e|e.to_string())?;
    require(loader.config.allocation_recovery==Some(options.output.join(JOURNAL_FILE)),"frozen native loader recovery path is not the managed immutable run identity")?;
    let stop_at=original.next_step.checked_add(1).ok_or("native step overflow")?;
    require(options.train_indefinitely||stop_at<original.total_steps,
        "input must admit one non-final update; native final-step quality evaluation cannot be disabled by changing training settings")?;
    let output=create_output(&input)?;
    let executable=std::env::current_exe().map_err(|e|e.to_string())?;
    json_file(&output.join("input.json"),&json!({"format":"dre-actual-native-update-input-1","test":TEST_NAME,
        "build_source_operator_identity":source,"executable":executable,"executable_sha256":checksum(&executable).map_err(|e|e.to_string())?,
        "input":input,"manifest_sha256":expected_manifest,"source_files":before,"native_resume":original,
        "mode":mode,"allowed_runtime_changes":["output","eval_interval","profile_phase_sync"],
        "managed_resume_relocation":["loader.config.tokenizer_config","loader.config.allocation_recovery"],
        "full_tensor_observer_active":mode=="verification","warmups":if mode=="timed"{1}else{0},
        "measured_repeats":if mode=="timed"{3}else{0},"verification_repeats":if mode=="verification"{1}else{0},
        "input_bundle_bytes":before.bundle.values().map(|file|file.bytes).sum::<u64>(),
        "timed_identity_limit":"existing telemetry captures ordered logical batch hash, ordered shapes and final microbatch placement; full record IDs/hashes and all placements are verification-only"}))?;
    let result=run_replays(&input,&output,&before,&original,mode=="verification");
    let after=source_snapshot(&input);
    let source_unchanged=after.as_ref().map(|after|after==&before).unwrap_or(false);
    let receipt=json!({"format":"dre-actual-native-update-session-1","test":TEST_NAME,"mode":mode,
        "process_id":std::process::id(),"build_source_operator_identity":source,"input":input,"output":output,
        "manifest_sha256":expected_manifest,"source_unchanged":source_unchanged,"source_before":before,
        "source_after":after.as_ref().ok(),"source_hash_error":after.as_ref().err(),
        "error":result.as_ref().err(),"replays":result.as_ref().ok()});
    json_file(&output.join("session.json"),&receipt)?;
    require(source_unchanged,"IMMUTABLE SOURCE CHANGED or could not be re-hashed; see session.json")?;
    result?;Ok(())
}

thread_local! {static ATTRIBUTION:RefCell<Option<String>>=const{RefCell::new(None)};}
/// Attribution replays keep the gradient of one named loss term and detach every other term
/// (values unchanged); without an active attribution every term keeps its gradient.
pub(crate) fn attribution_keeps(term:&str)->bool {ATTRIBUTION.with(|slot|slot.borrow().as_deref().map_or(true,|kept|kept==term))}
struct AttributionScope;
impl AttributionScope {fn install(term:Option<&str>)->Self {ATTRIBUTION.with(|slot|*slot.borrow_mut()=term.map(str::to_owned));Self}}
impl Drop for AttributionScope {fn drop(&mut self){ATTRIBUTION.with(|slot|*slot.borrow_mut()=None);}}

/// Which loss term carries an update's global gradient norm (H050). Same input contract as
/// `actual_native_production_update_replay_cuda`; DRE_NATIVE_REPLAY_ATTRIBUTION lists the terms
/// (comma separated). One untimed replay with every term, then one per term keeping only that
/// term's gradient; every replay starts from a fresh byte-identical copy of the input.
#[test]
#[ignore="Actual native-v11 CUDA loss-term attribution of one update; requires the replay env plus DRE_NATIVE_REPLAY_ATTRIBUTION"]
fn actual_native_production_update_attribution_cuda()->Result<(),String>{
    let input=absolute_existing("DRE_NATIVE_REPLAY_INPUT")?;
    let expected_manifest=env_string("DRE_NATIVE_REPLAY_INPUT_MANIFEST_SHA256")?;
    require(checksum(&input.join(MANIFEST_FILE)).map_err(|e|e.to_string())?==expected_manifest,"immutable input manifest SHA differs from explicit experiment input")?;
    let terms=env_string("DRE_NATIVE_REPLAY_ATTRIBUTION")?.split(',').map(str::to_owned).collect::<Vec<_>>();
    require(!terms.is_empty()&&terms.iter().all(|term|!term.is_empty()&&term!="all"),"attribution terms must be named")?;
    let before=source_snapshot(&input)?;
    let manifest=verified_bundle_manifest(&input).map_err(|e|e.to_string())?;
    let original=verified_training_resume(&input,&manifest).map_err(|e|e.to_string())?;
    let output=create_output(&input)?;
    let plain=gpu_device();
    let mut rows=Vec::new();
    for label in std::iter::once("all".to_owned()).chain(terms) {
        let _scope=AttributionScope::install((label!="all").then_some(label.as_str()));
        let receipt=replay(&input,&output.join(&label),&before,&original,&plain,false,&label)?;
        rows.push(json!({"term":label,"gradient_norm":receipt["metrics"]["gradient_norm"],"loss":receipt["metrics"]["loss"],
            "batch_hash":receipt["native_current_batch"]["batch_hash"]}));
        std::fs::remove_dir_all(output.join(&label).join("latest")).map_err(|e|e.to_string())?;
    }
    json_file(&output.join("attribution.json"),&json!({"format":"dre-update-term-attribution-1","input":input,
        "manifest_sha256":expected_manifest,"semantics":"gradient_norm of the update with only the named term attached (all: every term); other terms detached with values unchanged",
        "terms":rows}))?;
    require(source_snapshot(&input)?==before,"IMMUTABLE SOURCE CHANGED")?;
    Ok(())
}

/// CPU files only; never initializes a model, optimizer or device.
/// Set DRE_NATIVE_REPLAY_{BASELINE,CANDIDATE}_{VERIFICATION,TIMED} to the four
/// existing mode output directories and DRE_NATIVE_REPLAY_COMPARE_OUTPUT to a new
/// directory. Invoke the same executable with --ignored --exact
/// train::production_loop::production_update_replay_tests::compare_actual_native_production_update_replays_cpu_files
/// --nocapture --test-threads=1. Successful comparison deletes only each recorded
/// diagnostic repeat/latest after comparison.json has been durably written.
const COMPARE_TEST_NAME:&str="train::production_loop::production_update_replay_tests::compare_actual_native_production_update_replays_cpu_files";
const COMPONENT_ABSOLUTE_TOLERANCE:f64=2e-5;
const TENSOR_TOLERANCE:f64=5e-5;

#[derive(Default,Serialize)]
struct NumericComparison {
    compared_values:u64,violations:u64,max_absolute_error:f64,max_scaled_error:f64,
    worst_tensor:Option<Value>,worst_absolute_tensor:Option<Value>,first_nonfinite:Option<Value>,
}
impl NumericComparison {
    fn value(&mut self,reference:f64,candidate:f64,location:&str,index:u64,tolerance:f64,scaled:bool,log_zero:bool){
        self.compared_values+=1;
        if log_zero&&reference==f64::NEG_INFINITY&&candidate==f64::NEG_INFINITY{return;}
        if !reference.is_finite()||!candidate.is_finite(){
            self.violations+=1;
            if self.first_nonfinite.is_none(){self.first_nonfinite=Some(json!({"tensor":location,"index":index,
                "reference":reference.to_string(),"candidate":candidate.to_string()}));}
            return;
        }
        let absolute=(candidate-reference).abs();
        let denominator=if scaled{1.0+reference.abs()}else{1.0};
        let normalized=absolute/denominator;
        if absolute>self.max_absolute_error{
            self.max_absolute_error=absolute;self.worst_absolute_tensor=Some(json!({"tensor":location,"index":index,
                "reference":reference,"candidate":candidate,"absolute_error":absolute,"allowed_absolute_error":tolerance*denominator}));
        }
        if normalized>self.max_scaled_error{
            self.max_scaled_error=normalized;self.worst_tensor=Some(json!({"tensor":location,"index":index,
                "reference":reference,"candidate":candidate,"absolute_error":absolute,"scaled_error":normalized,
                "allowed_absolute_error":tolerance*denominator}));
        }
        if normalized>tolerance{self.violations+=1;}
    }
}
fn exact(reference:&Value,candidate:&Value,location:&str)->Result<(),String>{
    require(reference==candidate,format!("exact identity mismatch: {location}"))
}
fn compare_components(reference:&Value,candidate:&Value,location:&str,stats:&mut NumericComparison)->Result<(),String>{
    match (reference,candidate){
        (Value::Null,_)|(_,Value::Null)=>Err(format!("missing/nonfinite numerical component: {location}")),
        (Value::Number(a),Value::Number(b))=>{
            if a.is_u64()||a.is_i64()||b.is_u64()||b.is_i64(){return exact(reference,candidate,location);}
            stats.value(a.as_f64().ok_or("component number is not finite f64")?,
                b.as_f64().ok_or("component number is not finite f64")?,location,0,COMPONENT_ABSOLUTE_TOLERANCE,false,false);Ok(())
        },
        (Value::Array(a),Value::Array(b))=>{
            require(a.len()==b.len(),format!("component array length differs: {location}"))?;
            for (index,(a,b)) in a.iter().zip(b).enumerate(){compare_components(a,b,&format!("{location}[{index}]"),stats)?;}Ok(())
        },
        (Value::Object(a),Value::Object(b))=>{
            require(a.keys().eq(b.keys()),format!("component field inventory differs: {location}"))?;
            for (key,a) in a{compare_components(a,&b[key],&format!("{location}.{key}"),stats)?;}Ok(())
        },
        _=>exact(reference,candidate,location),
    }
}
fn normalized_resume(mut resume:Value,output:&Path)->Result<Value,String>{
    require(resume["recorded_options"]["output"]==json!(output),"receipt resume output is not its managed diagnostic run")?;
    require(resume["loader"]["config"]["tokenizer_config"]==json!(output.join("latest").join(TOKENIZER_CONFIG_FILE)),
        "receipt tokenizer path is not the managed diagnostic output identity")?;
    require(resume["loader"]["config"]["allocation_recovery"]==json!(output.join(JOURNAL_FILE)),
        "receipt recovery path is not the managed diagnostic output identity")?;
    resume["recorded_options"]["output"]=json!("<managed-diagnostic-output>");
    resume["loader"]["config"]["tokenizer_config"]=json!("<managed-diagnostic-output>/latest/tokenizer.json");
    resume["loader"]["config"]["allocation_recovery"]=json!("<managed-diagnostic-output>/allocation-recovery.json");
    let object=resume.as_object_mut().ok_or("resume receipt must be an object")?;
    // Elapsed time is the observed runtime, not an RNG/data/optimizer clock.
    object.remove("elapsed_seconds");
    object.get_mut("recorded_options").and_then(Value::as_object_mut).ok_or("missing recorded_options")?.remove("profile_phase_sync");
    Ok(resume)
}
fn normalized_optimizer_inventory(mut inventory:Value)->Result<Value,String>{
    inventory.as_object_mut().ok_or("missing optimizer inventory object")?.remove("optimizer_sha256");Ok(inventory)
}
fn archive_index(output:&Path,stem:&str)->Result<Value,String>{
    let index=read_json(&output.join(format!("{stem}.json")))?;
    require(index["format"]=="dre-native-update-f32le-1","unknown full-adjoint archive format")?;
    let file=output.join(format!("{stem}.f32le"));let identity=file_identity(&file)?;
    require(index["bytes"].as_u64()==Some(identity.bytes)&&index["sha256"]==identity.sha256,
        format!("archive byte/hash identity failed: {}",file.display()))?;
    require(index["archive"]==file.file_name().and_then(|name|name.to_str()).ok_or("invalid archive filename")?,
        "archive index names a different payload")?;
    let mut cursor=0u64;
    for tensor in index["tensors"].as_array().ok_or("archive lacks tensor inventory")? {
        let present=tensor["present"].as_bool().ok_or("archive tensor lacks explicit presence")?;
        let length=tensor["byte_length"].as_u64().ok_or("archive tensor lacks byte length")?;
        if present {
            let elements=tensor["shape"].as_array().ok_or("archive tensor lacks shape")?.iter().try_fold(1u64,|total,dimension|
                total.checked_mul(dimension.as_u64().ok_or("invalid archive dimension")?).ok_or("archive shape overflow"))?;
            require(tensor["byte_offset"].as_u64()==Some(cursor)&&Some(length)==elements.checked_mul(4),
                "archive ranges are not contiguous complete f32 tensors")?;
            cursor=cursor.checked_add(length).ok_or("archive cursor overflow")?;
        }else{require(tensor["byte_offset"].is_null()&&length==0,"absent adjoint must not contain fabricated values")?;}
    }
    require(cursor==identity.bytes,"archive has dropped or unindexed tensor bytes")?;Ok(index)
}
fn validate_adjoint_inventory(output:&Path)->Result<(),String>{
    let inventory=read_json(&output.join("latest").join(OPTIMIZER_INVENTORY_FILE))?;
    let parameters=inventory["parameters"].as_array().ok_or("native parameter inventory missing")?;
    let expected=parameters.iter().map(|parameter|{
        let id=parameter["parameter_id"].as_u64().ok_or("native parameter ID missing")?;Ok((id,parameter))
    }).collect::<Result<BTreeMap<_,_>,String>>()?;
    require(!expected.is_empty()&&expected.len()==parameters.len(),"native parameter inventory empty or duplicated")?;
    for stem in ["preclip-adjoints","clipped-adjoints"]{
        let index=archive_index(output,stem)?;let tensors=index["tensors"].as_array().ok_or("adjoint inventory missing")?;
        require(tensors.len()==expected.len(),"full adjoint capture dropped a native parameter")?;
        let mut seen=BTreeSet::new();
        for tensor in tensors{
            let id=tensor["parameter_id"].as_u64().ok_or("adjoint parameter ID missing")?;
            require(seen.insert(id),"duplicate adjoint parameter")?;
            let parameter=expected.get(&id).ok_or("adjoint parameter is not native")?;
            exact(&tensor["name"],&parameter["path"],"adjoint native parameter name")?;
            exact(&tensor["shape"],&parameter["shape"]["dims"],"adjoint native shape")?;
            let intrinsic=is_intrinsic_parameter(tensor["name"].as_str().ok_or("adjoint name missing")?);
            require(tensor["intrinsic_norm_contributor"]==intrinsic,"adjoint intrinsic/neural identity missing")?;
            if stem=="clipped-adjoints"&&intrinsic{require(tensor["present"]==false,"intrinsic parameter leaked into clipped neural Adam adjoints")?;}
        }
    }
    let flows=archive_index(output,"accumulated-logflows")?;
    for tensor in flows["tensors"].as_array().ok_or("logflow inventory missing")?{
        let channel=tensor["name"].as_str().ok_or("logflow channel name missing")?;
        let parameter=if channel.starts_with("initial_"){"denoiser.joint_circuit.initial_log_weights"}
            else if channel.starts_with("transition_"){"denoiser.joint_circuit.transition_log_weights"}else{return Err("unknown flow channel".into());};
        let parameter=parameters.iter().find(|entry|entry["path"]==parameter).ok_or("native intrinsic parameter missing")?;
        exact(&tensor["shape"],&parameter["shape"]["dims"],"complete accumulated logflow shape")?;
        require(tensor["present"]==true,"accumulated flow channel was omitted")?;
    }
    Ok(())
}
fn compare_archive(reference:&Path,candidate:&Path,stem:&str,stats:&mut NumericComparison)->Result<(),String>{
    use std::io::Read;
    let a=archive_index(reference,stem)?;let b=archive_index(candidate,stem)?;
    exact(&a["tensors"],&b["tensors"],&format!("{stem} name/ID/shape/presence/range inventory"))?;
    if stem=="accumulated-logflows"{
        let names=a["tensors"].as_array().ok_or("flow tensor inventory missing")?.iter()
            .map(|tensor|tensor["name"].as_str().ok_or("flow channel name missing")).collect::<Result<Vec<_>,_>>()?;
        require(names==["initial_positive","initial_negative","transition_positive","transition_negative"],"all four independent flow channels are required")?;
    }
    let mut a_file=BufReader::new(File::open(reference.join(format!("{stem}.f32le"))).map_err(|e|e.to_string())?);
    let mut b_file=BufReader::new(File::open(candidate.join(format!("{stem}.f32le"))).map_err(|e|e.to_string())?);
    for tensor in a["tensors"].as_array().ok_or("archive tensor inventory missing")?{
        let location=format!("{stem}.{}",tensor["name"].as_str().ok_or("archive tensor name missing")?);
        let count=tensor["byte_length"].as_u64().ok_or("archive byte length missing")?/4;
        for index in 0..count{
            let mut a=[0u8;4];let mut b=[0u8;4];
            a_file.read_exact(&mut a).map_err(|e|e.to_string())?;b_file.read_exact(&mut b).map_err(|e|e.to_string())?;
            stats.value(f64::from(f32::from_le_bytes(a)),f64::from(f32::from_le_bytes(b)),&location,index,
                TENSOR_TOLERANCE,true,stem=="accumulated-logflows");
        }
    }
    Ok(())
}
fn compare_pack(reference:&Path,candidate:&Path,file:&str,stats:&mut NumericComparison)->Result<(),String>{
    let a=Reader::from_file_exact(reference.join("latest").join(file)).map_err(|e|e.to_string())?;
    let b=Reader::from_file_exact(candidate.join("latest").join(file)).map_err(|e|e.to_string())?;
    require(a.metadata()==b.metadata(),format!("{file} native metadata/path inventory differs"))?;
    require(a.scalars()==b.scalars(),format!("{file} native scalar/local Adam clock inventory differs"))?;
    let mut a=a.into_tensors().map_err(|e|e.to_string())?;let mut b=b.into_tensors().map_err(|e|e.to_string())?;
    a.sort_by(|a,b|a.name.cmp(&b.name));b.sort_by(|a,b|a.name.cmp(&b.name));
    require(!a.is_empty()&&a.len()==b.len(),format!("{file} dropped tensor payload/inventory"))?;
    for (a,b) in a.iter().zip(&b){
        require(a.name==b.name&&a.param_id==b.param_id&&a.shape==b.shape&&a.dtype==b.dtype,
            format!("{file} tensor name/ID/shape/dtype differs: {}",a.name))?;
        if matches!(a.dtype,burn::tensor::DType::F32|burn::tensor::DType::F16|burn::tensor::DType::BF16){
            let a_data=bridge::to_data(a).map_err(|e|e.to_string())?;let b_data=bridge::to_data(b).map_err(|e|e.to_string())?;
            require(a_data.shape()==b_data.shape()&&a_data.shape()==&a.shape,format!("{file}.{} payload shape differs",a.name))?;
            let location=format!("{file}.{}",a.name);
            for (index,(a,b)) in a_data.iter::<f32>().zip(b_data.iter::<f32>()).enumerate(){
                stats.value(f64::from(a),f64::from(b),&location,index as u64,TENSOR_TOLERANCE,true,false);
            }
        }else{
            require(a.to_bytes().map_err(|e|e.to_string())?==b.to_bytes().map_err(|e|e.to_string())?,
                format!("{file} non-floating payload bytes differ: {}",a.name))?;
        }
    }
    Ok(())
}

struct ComparisonSession {root:PathBuf,input:Value,session:Value,receipts:Vec<Value>}
fn load_comparison_session(variable:&str,mode:&str)->Result<ComparisonSession,String>{
    let root=absolute_existing(variable)?;
    let input=read_json(&root.join("input.json"))?;let session=read_json(&root.join("session.json"))?;
    require(input["format"]=="dre-actual-native-update-input-1"&&session["format"]=="dre-actual-native-update-session-1",
        "comparison input is not an actual-native diagnostic session")?;
    require(input["mode"]==mode&&session["mode"]==mode&&session["source_unchanged"]==true&&session["error"].is_null(),
        "comparison requires completed, source-unchanged diagnostic sessions")?;
    require(input["source_files"]["runtime_data"]["train_shards"].as_array().is_some_and(|shards|!shards.is_empty()),
        "comparison session did not bind native training shard SHA/bytes")?;
    exact(&session["source_before"],&session["source_after"],"session source hash stability")?;
    exact(&input["source_files"],&session["source_before"],"session declared input bytes")?;
    exact(&input["build_source_operator_identity"],&session["build_source_operator_identity"],"session build source")?;
    let receipts=session["replays"].as_array().ok_or("comparison session lacks replay receipts")?.clone();
    let labels:&[&str]=if mode=="timed"{&["warmup-0","measured-1","measured-2","measured-3"]}else{&["verification"]};
    require(receipts.len()==labels.len(),"comparison session lost a required replay")?;
    for (receipt,label) in receipts.iter().zip(labels){
        require(receipt["label"]==*label&&receipt["output"]==json!(root.join(label)),"replay receipt path/label is not its managed diagnostic child")?;
        require(receipt["mode"]==mode&&receipt["format"]=="dre-actual-native-update-replay-1","unexpected replay receipt kind/mode")?;
        exact(receipt,&read_json(&root.join(label).join("receipt.json"))?,"persisted per-replay receipt")?;
        require(bundle_files(&root.join(label).join("latest"))?==serde_json::from_value::<BTreeMap<String,SourceFile>>(receipt["native_saved_files"].clone()).map_err(|e|e.to_string())?,
            "post-update native BPK/resume files changed after replay")?;
        let manifest=verified_bundle_manifest(&root.join(label).join("latest")).map_err(|e|e.to_string())?;
        verified_training_resume(&root.join(label).join("latest"),&manifest).map_err(|e|e.to_string())?;
    }
    Ok(ComparisonSession{root,input,session,receipts})
}
fn compare_replay_receipts(reference:&Value,candidate:&Value,stats:&mut NumericComparison)->Result<(),String>{
    let a=PathBuf::from(reference["output"].as_str().ok_or("reference output missing")?);
    let b=PathBuf::from(candidate["output"].as_str().ok_or("candidate output missing")?);
    for key in ["label","mode","input_step","saved_step","input_consumed_tokens","saved_consumed_tokens","rng_seed","workload"]{
        require(reference.get(key).is_some()&&candidate.get(key).is_some(),format!("required receipt field missing: {key}"))?;
        exact(&reference[key],&candidate[key],key)?;
    }
    let mut a_batch=reference["native_current_batch"].clone();let mut b_batch=candidate["native_current_batch"].clone();
    a_batch.as_object_mut().ok_or("native batch receipt missing")?.remove("process_id");
    b_batch.as_object_mut().ok_or("native batch receipt missing")?.remove("process_id");
    exact(&a_batch,&b_batch,"ordered native batch hash and final placement")?;
    exact(&normalized_resume(reference["native_resume"].clone(),&a)?,&normalized_resume(candidate["native_resume"].clone(),&b)?,
        "full saved loader/RNG/counter/schedule/selection continuation")?;
    for key in ["step","tokens","slots","consumed_tokens","logical_documents","physical_microbatches","optimizer_step","intrinsic_circuit_optimizer","timing_boundary"]{
        require(reference["metrics"].get(key).is_some()&&candidate["metrics"].get(key).is_some(),format!("required native metric missing: {key}"))?;
        exact(&reference["metrics"][key],&candidate["metrics"][key],&format!("metrics.{key}"))?;
    }
    for key in ["loss","gradient_norm","learning_rate","denoising"]{
        compare_components(&reference["metrics"][key],&candidate["metrics"][key],&format!("metrics.{key}"),stats)?;
    }
    let a_inventory=read_json(&a.join("latest").join(OPTIMIZER_INVENTORY_FILE))?;
    let b_inventory=read_json(&b.join("latest").join(OPTIMIZER_INVENTORY_FILE))?;
    exact(&normalized_optimizer_inventory(a_inventory)?,&normalized_optimizer_inventory(b_inventory)?,
        "complete mixed optimizer inventory and every Adam local clock")?;
    compare_pack(&a,&b,WEIGHTS_FILE,stats)?;compare_pack(&a,&b,OPTIMIZER_FILE,stats)?;
    if reference["mode"]=="verification"{
        let a_before=read_json(&a.join("before-clip.json"))?;let b_before=read_json(&b.join("before-clip.json"))?;
        for key in ["step","batch_identity","records","plans","boundary"]{exact(&a_before[key],&b_before[key],&format!("actual before-clip {key}"))?;}
        for (before,receipt) in [(&a_before,reference),(&b_before,candidate)]{
            require(before["records"].as_array().map(Vec::len).map(|n|n as u64)==receipt["metrics"]["logical_documents"].as_u64(),
                "verification dropped actual ordered record identities")?;
            require(before["plans"].as_array().map(Vec::len).map(|n|n as u64)==receipt["metrics"]["physical_microbatches"].as_u64(),
                "verification dropped actual microbatch placements")?;
        }
        validate_adjoint_inventory(&a)?;validate_adjoint_inventory(&b)?;
        compare_archive(&a,&b,"preclip-adjoints",stats)?;compare_archive(&a,&b,"clipped-adjoints",stats)?;
        compare_archive(&a,&b,"accumulated-logflows",stats)?;
        let a_after=read_json(&a.join("after-clip.json"))?;let b_after=read_json(&b.join("after-clip.json"))?;
        for key in ["gradient_norm","maximum_norm","neural_scale"]{compare_components(&a_after[key],&b_after[key],&format!("after-clip.{key}"),stats)?;}
        for key in ["intrinsic_adam_adjoints_removed","intrinsic_logflow_channels_unclipped"]{exact(&a_after[key],&b_after[key],key)?;}
    }
    // These native telemetry values retain actual document draw keys and field
    // identities; timing, process/session IDs and phase sequence IDs are unrelated.
    exact(&json!(native_draw_identity(&a)?),&json!(native_draw_identity(&b)?),"native document occurrence RNG draw order")?;
    Ok(())
}
fn native_draw_identity(output:&Path)->Result<Vec<Value>,String>{
    let rows=json_lines(&output.join("phases.jsonl"))?.into_iter()
        .filter(|row|row["kind"]=="phase_values"&&row["phase"]=="training_document_draw")
        .map(|row|json!({"step":row["step"],"microbatch":row["microbatch"],"denoising_pass":row["denoising_pass"],"values":row["values"]})).collect::<Vec<_>>();
    require(!rows.is_empty()&&rows.iter().all(|row|row["values"].as_array().is_some_and(|values|!values.is_empty())),
        "native RNG/document draw telemetry is missing")?;Ok(rows)
}
// Match decide.mjs randomGenerator, replacement-index sampling and interpolated
// percentiles (lines 154–168 and 186–204), using repeat order 1, 2, 3.
fn paired_log_percentile_bootstrap(values:[f64;3])->[f64;2]{
    let mut state=20261106u32;let mut draws=Vec::with_capacity(2000);
    for _ in 0..2000{
        let mut sum=0.0;
        for _ in 0..3{
            state=state.wrapping_add(0x6d2b79f5);
            let mut value=(state^(state>>15)).wrapping_mul(state|1);
            value^=value.wrapping_add((value^(value>>7)).wrapping_mul(value|61));
            let random=f64::from(value^(value>>14))/4294967296.0;
            sum+=values[(random*3.0).floor() as usize];
        }
        draws.push(sum/3.0);
    }
    draws.sort_by(f64::total_cmp);
    let percentile=|probability:f64|{
        let position=(draws.len()-1) as f64*probability;
        let lower=position.floor() as usize;let weight=position-lower as f64;
        draws[lower]+weight*(draws[position.ceil() as usize]-draws[lower])
    };
    [percentile(0.025),percentile(0.975)]
}
fn paired_three_timings(reference:&ComparisonSession,candidate:&ComparisonSession)->Result<Value,String>{
    let mut pairs=Vec::new();let mut logs=[0.0f64;3];let mut deltas=[0.0f64;3];
    let baseline_end=reference.receipts[3]["production_call_unix_end"].as_f64().ok_or("baseline final native call time missing")?;
    let candidate_start=candidate.receipts[0]["production_call_unix_start"].as_f64().ok_or("candidate warmup native call time missing")?;
    require(baseline_end.is_finite()&&candidate_start.is_finite()&&baseline_end<=candidate_start,
        "registered fixed order requires all baseline repeats before candidate warmup")?;
    for index in 0..3{
        let a=&reference.receipts[index+1];let b=&candidate.receipts[index+1];
        require(a["measured"]==true&&b["measured"]==true,"paired timing unexpectedly includes warmup")?;
        let a_seconds=a["primary_update_seconds"].as_f64().ok_or("reference native timing missing")?;
        let b_seconds=b["primary_update_seconds"].as_f64().ok_or("candidate native timing missing")?;
        require(a_seconds.is_finite()&&b_seconds.is_finite()&&a_seconds>0.0&&b_seconds>0.0,"invalid actual-native timing")?;
        logs[index]=(a_seconds/b_seconds).ln();deltas[index]=b_seconds-a_seconds;
        require(logs[index].is_finite(),"paired native log speedup is not finite")?;
        pairs.push(json!({"pair":index+1,"label":a["label"],"baseline_seconds":a_seconds,"candidate_seconds":b_seconds,
            "baseline_over_candidate":a_seconds/b_seconds,"log_baseline_over_candidate":logs[index],"candidate_minus_baseline_seconds":deltas[index]}));
    }
    let interval=|values:[f64;3]|{
        let mean=values.iter().sum::<f64>()/3.0;
        let sample_variance=values.iter().map(|value|(value-mean).powi(2)).sum::<f64>()/2.0;
        let standard_error=(sample_variance/3.0).sqrt();
        let half_width=4.302652729911275*standard_error;(mean,[mean-half_width,mean+half_width],standard_error)
    };
    let (mean_log,log_ci,log_se)=interval(logs);let (mean_delta,delta_ci,delta_se)=interval(deltas);
    let bootstrap_ci=paired_log_percentile_bootstrap(logs);
    let warmup_drift=|session:&ComparisonSession|->Result<Value,String>{
        let seconds=session.receipts.iter().map(|receipt|receipt["metrics"]["seconds"].as_f64()
            .filter(|seconds|seconds.is_finite()&&*seconds>0.0).ok_or("warmup/drift timing missing"))
            .collect::<Result<Vec<_>,_>>()?;
        Ok(json!({"warmup_seconds":seconds[0],"measured_seconds":&seconds[1..],
            "warmup_over_first_measured":seconds[0]/seconds[1],"last_over_first_measured":seconds[3]/seconds[1],
            "sequential_measured_log_changes":[(seconds[2]/seconds[1]).ln(),(seconds[3]/seconds[2]).ln()]}))
    };
    Ok(json!({"pairs":pairs,"n":3,"pairing":"measured repeat indices 1, 2, 3; warmup excluded",
        "arm_order":"baseline warmup+measured3, then candidate warmup+measured3",
        "baseline_final_call_unix_end":baseline_end,"candidate_warmup_call_unix_start":candidate_start,
        "primary_statistic":"mean(log(baseline_seconds/candidate_seconds))",
        "mean_log_baseline_over_candidate":mean_log,"paired_percentile_bootstrap_log_ci95":bootstrap_ci,
        "geometric_baseline_over_candidate_speedup":mean_log.exp(),
        "baseline_over_candidate_speedup_bootstrap_ci95":[bootstrap_ci[0].exp(),bootstrap_ci[1].exp()],
        "bootstrap":{"seed":20261106,"resamples":2000,"confidence":0.95,"unit":"paired_repeat","interval":"percentile",
            "prng":"experiments/tools/decide.mjs randomGenerator; same replacement sampling and interpolated percentiles"},
        "descriptive_student_t":{"degrees_of_freedom":2,"confidence_level":0.95,"critical":4.302652729911275,
            "log_baseline_over_candidate_standard_error":log_se,"log_baseline_over_candidate_ci95":log_ci,
            "mean_candidate_minus_baseline_seconds":mean_delta,"delta_standard_error":delta_se,"delta_ci95_seconds":delta_ci},
        "warmup_drift":{"baseline":warmup_drift(reference)?,"candidate":warmup_drift(candidate)?,
            "policy":"unresolved observed warmup or drift makes performance inconclusive; no extra repeats"},
        "warmup_excluded":true,"performance_verdict":Value::Null,
        "interpretation":"fixed-order paired bootstrap is descriptive and does not resolve temporal confounding; no quality or experiment-survival verdict"}))
}
fn compare_sessions(baseline_verification:&ComparisonSession,candidate_verification:&ComparisonSession,
    baseline_timed:&ComparisonSession,candidate_timed:&ComparisonSession,stats:&mut NumericComparison)->Result<Value,String>{
    let sessions=[baseline_verification,candidate_verification,baseline_timed,candidate_timed];
    for session in sessions{
        exact(&baseline_verification.input["source_files"],&session.input["source_files"],"all-arm immutable source/data/journal bytes")?;
        exact(&baseline_verification.input["input"],&session.input["input"],"one immutable input bundle path")?;
        exact(&baseline_verification.input["manifest_sha256"],&session.input["manifest_sha256"],"one immutable input manifest")?;
        exact(&baseline_verification.input["native_resume"],&session.input["native_resume"],"all-arm exact starting native state")?;
    }
    for (verification,timed) in [(baseline_verification,baseline_timed),(candidate_verification,candidate_timed)]{
        exact(&verification.input["build_source_operator_identity"],&timed.input["build_source_operator_identity"],"same arm source across modes")?;
        exact(&verification.input["executable_sha256"],&timed.input["executable_sha256"],"same test executable across modes")?;
        for timed_receipt in &timed.receipts{
            let verify=&verification.receipts[0];
            exact(&verify["workload"],&timed_receipt["workload"],"verification/timed native workload")?;
            let verify_resume=normalized_resume(verify["native_resume"].clone(),&verification.root.join("verification"))?;
            let timed_resume=normalized_resume(timed_receipt["native_resume"].clone(),
                &timed.root.join(timed_receipt["label"].as_str().ok_or("timed label missing")?))?;
            exact(&verify_resume,&timed_resume,"verification/timed actual continuation")?;
            exact(&verify["native_current_batch"]["batch_hash"],&timed_receipt["native_current_batch"]["batch_hash"],"verification/timed actual ordered batch hash")?;
            exact(&json!(native_draw_identity(&verification.root.join("verification"))?),
                &json!(native_draw_identity(&timed.root.join(timed_receipt["label"].as_str().ok_or("timed label missing")?))?),
                "verification/timed actual document occurrence RNG order")?;
        }
    }
    compare_replay_receipts(&baseline_verification.receipts[0],&candidate_verification.receipts[0],stats)?;
    for (reference,candidate) in baseline_timed.receipts.iter().zip(&candidate_timed.receipts){compare_replay_receipts(reference,candidate,stats)?;}
    paired_three_timings(baseline_timed,candidate_timed)
}
fn comparison_output(sessions:&[&ComparisonSession])->Result<PathBuf,String>{
    require(sessions.iter().map(|session|&session.root).collect::<BTreeSet<_>>().len()==4,
        "comparison requires four distinct source-specific mode outputs")?;
    let output=PathBuf::from(env_string("DRE_NATIVE_REPLAY_COMPARE_OUTPUT")?);
    require(output.is_absolute(),"comparison output must be absolute")?;
    let parent=std::fs::canonicalize(output.parent().ok_or("comparison output parent missing")?).map_err(|e|e.to_string())?;
    require(parent.join(output.file_name().ok_or("comparison output filename missing")?)==output,"comparison output parent must be canonical")?;
    for session in sessions{
        let input=Path::new(session.input["input"].as_str().ok_or("session input path missing")?).parent().ok_or("session frozen run missing")?;
        require(!output.starts_with(&session.root)&&!session.root.starts_with(&output)
            &&!output.starts_with(input)&&!input.starts_with(&output),"comparison output must not overlap diagnostic sessions or immutable input")?;
    }
    std::fs::create_dir(&output).map_err(|e|format!("comparison output must be new: {e}"))?;Ok(output)
}
fn cleanup_diagnostic_native_copies(sessions:&[&ComparisonSession])->Result<Vec<PathBuf>,String>{
    let mut removed=Vec::new();
    for session in sessions{
        for receipt in &session.receipts{
            let label=receipt["label"].as_str().ok_or("cleanup replay label missing")?;
            require(["verification","warmup-0","measured-1","measured-2","measured-3"].contains(&label),"cleanup label is not a managed replay")?;
            let replay=session.root.join(label);let latest=replay.join("latest");
            require(receipt["output"]==json!(replay)&&std::fs::canonicalize(&latest).map_err(|e|e.to_string())?==latest,
                "cleanup target is not its non-symlink managed diagnostic native copy")?;
            std::fs::remove_dir_all(&latest).map_err(|e|format!("{}: {e}",latest.display()))?;removed.push(latest);
        }
    }
    Ok(removed)
}
#[test]
#[ignore="CPU file-only H040 arm comparison; requires four completed replay outputs and new comparison output"]
fn compare_actual_native_production_update_replays_cpu_files()->Result<(),String>{
    let baseline_verification=load_comparison_session("DRE_NATIVE_REPLAY_BASELINE_VERIFICATION","verification")?;
    let candidate_verification=load_comparison_session("DRE_NATIVE_REPLAY_CANDIDATE_VERIFICATION","verification")?;
    let baseline_timed=load_comparison_session("DRE_NATIVE_REPLAY_BASELINE_TIMED","timed")?;
    let candidate_timed=load_comparison_session("DRE_NATIVE_REPLAY_CANDIDATE_TIMED","timed")?;
    let sessions=[&baseline_verification,&candidate_verification,&baseline_timed,&candidate_timed];
    let output=comparison_output(&sessions)?;let mut stats=NumericComparison::default();
    let result=compare_sessions(&baseline_verification,&candidate_verification,&baseline_timed,&candidate_timed,&mut stats);
    let equivalent=result.is_ok()&&stats.violations==0;
    let source_receipts=sessions.iter().map(|session|->Result<Value,String>{Ok(json!({"root":session.root,
        "source":session.input["build_source_operator_identity"],"executable_sha256":session.input["executable_sha256"],
        "manifest_sha256":session.input["manifest_sha256"],"mode":session.input["mode"],
        "input_receipt_sha256":checksum(&session.root.join("input.json")).map_err(|e|e.to_string())?,
        "session_receipt_sha256":checksum(&session.root.join("session.json")).map_err(|e|e.to_string())?,
        "source_unchanged":session.session["source_unchanged"]}))}).collect::<Result<Vec<_>,_>>()?;
    json_file(&output.join("comparison.json"),&json!({"format":"dre-actual-native-update-comparison-1","experiment":"H040",
        "test":COMPARE_TEST_NAME,"numeric_equivalence":equivalent,"structural_error":result.as_ref().err(),"numeric":stats,
        "loss_component_absolute_tolerance":COMPONENT_ABSOLUTE_TOLERANCE,"tensor_rule":"abs(candidate-reference)<=5e-5*(1+abs(reference)); matching -inf logflow zero masses equal; NaN fails",
        "sources":source_receipts,"paired_fixed_three_timings":result.as_ref().ok(),"quality_verdict":Value::Null,
        "cleanup_policy":"only diagnostic repeat/latest copies, only after successful equivalence evidence is durable"}))?;
    require(equivalent,format!("native replay equivalence FAILED; see {}",output.join("comparison.json").display()))?;
    let removed=cleanup_diagnostic_native_copies(&sessions)?;
    json_file(&output.join("cleanup.json"),&json!({"removed_diagnostic_native_copies":removed,
        "retained":"immutable input; f32 archives/indexes; timing, phase, per-tensor BPK indexes and comparison receipts"}))?;
    Ok(())
}
