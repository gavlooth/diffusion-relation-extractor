//! Preserved-copy conversion from fixed relation rows to supplied relation definitions.
//! Unchanged tensors and Adam states retain their exact payloads and parameter IDs.
use std::collections::{BTreeMap,BTreeSet};
use std::path::{Path,PathBuf};
use burn::store::ModuleSnapshot;
use burn::store::burn_pack::{Reader,Scalar,Tensor as PackedTensor,Writer};
use burn::tensor::{Bytes,DType,Device,Shape};
use serde_json::{Value,json};
use super::checkpoint_bundle::{BundleError,BundleManifest,FileChecksum,CONFIG_FILE,MANIFEST_FILE,WEIGHTS_FILE,
    ablation_switches,checksum,load_bundle_tokenizer,verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE,publish_new_bundle,read_resume};

pub const CONVERSION_FILE:&str="semantic_relation_conversion.json";
const SOURCE_MODEL:&str="multilingual_whole_triplet_diffusion_z16_v1";
const SOURCE_POLICY:&str="whole_triplet_ten_round_gpu_pool_final_scorer_v4";
const FORMAT:&str="dre-supplied-semantic-relations-1";
fn invalid(e:impl ToString)->BundleError{BundleError::Format(e.to_string())}
fn io(p:&Path,e:impl ToString)->BundleError{BundleError::Io(p.into(),e.to_string())}
fn read_json(p:&Path)->Result<Value,BundleError>{serde_json::from_slice(&std::fs::read(p).map_err(|e|io(p,e))?).map_err(invalid)}
fn write_json(p:&Path,value:&impl serde::Serialize)->Result<(),BundleError>{std::fs::write(p,serde_json::to_vec_pretty(value).map_err(invalid)?).map_err(|e|io(p,e))}
type Headers=BTreeMap<String,(Shape,DType,u64)>;
fn headers(tensors:&[PackedTensor])->Result<Headers,BundleError>{
    let mut names=BTreeMap::new();let mut ids=BTreeSet::new();
    for tensor in tensors{
        let id=tensor.param_id.ok_or_else(||invalid(format!("parameter lacks ID: {}",tensor.name)))?;
        if !ids.insert(id)||names.insert(tensor.name.clone(),(tensor.shape.clone(),tensor.dtype,id)).is_some(){return Err(invalid("duplicate parameter name/ID"));}
        let bytes=tensor.shape.iter().try_fold(tensor.dtype.size(),|n,&d|n.checked_mul(d)).ok_or_else(||invalid("parameter size overflows"))?;
        if bytes!=tensor.byte_len(){return Err(invalid(format!("parameter payload size differs: {}",tensor.name)));}
    }Ok(names)
}
fn verify_adam(metadata:&BTreeMap<String,String>,scalars:&BTreeMap<String,Scalar>,tensors:&[PackedTensor],model:&Headers)->Result<(),BundleError>{
    let by_id:BTreeMap<_,_>=model.iter().map(|(name,(shape,_,id))|(*id,(name,shape))).collect();
    let by_name:BTreeMap<_,_>=tensors.iter().map(|t|(t.name.as_str(),t)).collect();
    if by_name.len()!=tensors.len()||tensors.len()!=2*metadata.len()||scalars.len()!=2*metadata.len(){return Err(invalid("Adam requires two unique moments and rank/time scalars per state"));}
    for(key,name)in metadata{
        let id:u64=key.parse().map_err(|_|invalid("Adam parameter ID is not numeric"))?;
        let(actual_name,shape)=by_id.get(&id).ok_or_else(||invalid(format!("orphan Adam state: {key}")))?;
        let rank=scalars.get(&format!("{id}.__rank")).copied().and_then(|v|usize::try_from(v).ok());
        let time=scalars.get(&format!("{id}.momentum.time")).copied().and_then(|v|usize::try_from(v).ok());
        if id.to_string()!=*key||*actual_name!=name||rank!=Some(shape.len())||time.is_none_or(|t|t==0){return Err(invalid(format!("Adam name/rank/time differs for {id}")));}
        for field in["moment_1","moment_2"]{
            let name=format!("{id}.momentum.{field}");let t=by_name.get(name.as_str()).ok_or_else(||invalid(format!("missing Adam moment: {name}")))?;
            let bytes=shape.iter().try_fold(4usize,|n,&d|n.checked_mul(d)).ok_or_else(||invalid("Adam size overflows"))?;
            if t.shape!=**shape||t.param_id!=Some(id)||t.dtype!=DType::F32||t.byte_len()!=bytes{return Err(invalid(format!("Adam moment shape/dtype/ID differs: {name}")));}
        }
    }Ok(())
}
struct Pack{tensors:Vec<PackedTensor>,metadata:BTreeMap<String,String>,scalars:BTreeMap<String,Scalar>}
impl Pack{
    fn read(path:&Path)->Result<Self,BundleError>{let r=Reader::from_file_exact(path).map_err(invalid)?;let metadata=r.metadata().clone();let scalars=r.scalars().clone();Ok(Self{tensors:r.into_tensors().map_err(invalid)?,metadata,scalars})}
    fn write(self,path:&Path)->Result<(),BundleError>{let mut w=Writer::new(self.tensors);for(k,v)in self.metadata{w=w.with_metadata(&k,&v);}for(k,v)in self.scalars{w=w.with_scalar(&k,v);}w.write_to_file(path).map_err(invalid)}
    fn remove_state(&mut self,id:u64){self.tensors.retain(|t|t.param_id!=Some(id));self.metadata.remove(&id.to_string());self.scalars.remove(&format!("{id}.__rank"));self.scalars.remove(&format!("{id}.momentum.time"));}
}
struct TemporaryBundle(PathBuf);
impl Drop for TemporaryBundle{fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
impl TemporaryBundle{
    fn new(parent:&Path)->Result<Self,BundleError>{loop{let p=parent.join(format!(".semantic-relations-{}-{}.tmp",std::process::id(),burn::module::ParamId::new().val()));match std::fs::create_dir(&p){Ok(())=>return Ok(Self(p)),Err(e)if e.kind()==std::io::ErrorKind::AlreadyExists=>continue,Err(e)=>return Err(io(&p,e))}}}
    fn sync(&self)->Result<(),BundleError>{for entry in std::fs::read_dir(&self.0).map_err(|e|io(&self.0,e))?{let p=entry.map_err(|e|io(&self.0,e))?.path();std::fs::File::open(&p).and_then(|f|f.sync_all()).map_err(|e|io(&p,e))?;}std::fs::File::open(&self.0).and_then(|f|f.sync_all()).map_err(|e|io(&self.0,e))}
}
fn closed_bundle(dir:&Path)->Result<BundleManifest,BundleError>{
    if !dir.symlink_metadata().map_err(|e|io(dir,e))?.is_dir(){return Err(invalid("bundle must be a real directory, not a symlink"));}
    let mut members=BTreeSet::new();
    for entry in std::fs::read_dir(dir).map_err(|e|io(dir,e))?{let entry=entry.map_err(|e|io(dir,e))?;if !entry.file_type().map_err(|e|io(&entry.path(),e))?.is_file(){return Err(invalid("bundle contains a nonregular member"));}members.insert(entry.file_name());}
    if !members.remove(std::ffi::OsStr::new(MANIFEST_FILE)){return Err(invalid("bundle is missing its regular manifest"));}
    let manifest=verified_bundle_manifest(dir)?;
    for entry in &manifest.files{if Path::new(&entry.file).components().count()!=1||!members.remove(std::ffi::OsStr::new(entry.file.as_str())){return Err(invalid("bundle requires unique flat regular members"));}}
    for name in[OPTIMIZER_FILE,RESUME_FILE]{if !manifest.files.iter().any(|e|e.file==name){return Err(invalid(format!("bundle lacks checksummed {name}")));}}
    if !members.is_empty(){return Err(invalid("bundle contains an unchecksummed member"));}Ok(manifest)
}
fn fresh_weight(mut tensors:Vec<PackedTensor>,name:&str)->Result<PackedTensor,BundleError>{
    let index=tensors.iter().position(|t|t.name=="weight").ok_or_else(||invalid("fresh linear weight missing"))?;
    let mut t=tensors.remove(index);t.name=name.into();Ok(t)
}

/// Creates a new bundle; never replaces a live latest or resets the retained optimizer.
/// CUDA initializes only the new small projections; the encoder remains lazy here.
pub fn migrate_semantic_relations(source:&Path,target:&Path)->Result<BundleManifest,BundleError>{
    if std::env::var("BURN_DEVICE").as_deref()!=Ok("cuda"){return Err(invalid("semantic conversion requires BURN_DEVICE=cuda for new parameter initialization"));}
    if target.symlink_metadata().is_ok(){return Err(invalid("conversion output must be a new directory"));}
    let original=closed_bundle(source)?;let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let parent=target.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e|io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e|io(source,e))?){return Err(invalid("output must be outside the preserved source bundle"));}
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=SOURCE_MODEL||value["learned_output_policy"]!=SOURCE_POLICY||original.phase!=2||original.relation_prior!="uniform"
        ||original.ablation_switches.get("model").map(String::as_str)!=Some(SOURCE_MODEL)
        ||original.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(SOURCE_POLICY){return Err(invalid("expected native fixed-relation final-scorer source bundle"));}
    let old_label_names=value["ontology"]["labels"].as_array().ok_or_else(||invalid("missing source labels"))?.clone();
    let old_labels=old_label_names.len();
    crate::ontology::canonicalize_config_value(&mut value).map_err(invalid)?;
    let config=crate::config::RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    load_bundle_tokenizer(source,&config,&original)?;
    let state=read_resume(source)?;if state.next_step!=original.optimizer_steps||state.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder){return Err(invalid("source resume/manifest clock or freeze state differs"));}
    let mut resume=read_json(&source.join(RESUME_FILE))?;
    if !resume["loader"].is_null(){
        if resume["loader"]["labels"]!=Value::Array(old_label_names){return Err(invalid("saved loader relation labels differ from source ontology"));}
        resume["loader"]["labels"]=serde_json::to_value(&config.ontology.labels).map_err(invalid)?;
    }
    let mut model=Pack::read(&source.join(WEIGHTS_FILE))?;let mut adam=Pack::read(&source.join(OPTIMIZER_FILE))?;
    let before=headers(&model.tensors)?;verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&before)?;
    let device=Device::default();device.seed(state.rng_seed);
    let initialized=config.init(&device).map_err(invalid)?;
    let expected=dre_encoder::parameter_shapes(&initialized);
    let h=config.denoiser.hidden;let k=config.denoiser.circuit_states;
    let mut new_weights=vec![fresh_weight(initialized.denoiser.relation_head.collect(None,None,false),"denoiser.relation_head.weight")?,
        fresh_weight(initialized.denoiser.joint_circuit.relation_projection.collect(None,None,false),"denoiser.joint_circuit.relation_projection.weight")?,
        fresh_weight(initialized.duplicate_fact_detector.unary.collect(None,None,false),"duplicate_fact_detector.unary.weight")?];
    drop(initialized);
    let changes=[("denoiser.relation_labels",vec![old_labels,h]),("denoiser.relation_head.weight",vec![h,old_labels]),
        ("denoiser.relation_head.bias",vec![old_labels]),("denoiser.joint_circuit.relation_table",vec![old_labels,k]),
        ("duplicate_fact_detector.unary.weight",vec![3*h+old_labels,dre_relations::duplicate_fact::DUPLICATE_TUPLE_WIDTH])];
    let mut removed=Vec::new();
    for(name,shape)in changes{
        let index=model.tensors.iter().position(|t|t.name==name).ok_or_else(||invalid(format!("missing old parameter {name}")))?;
        let t=model.tensors.remove(index);if t.dtype!=DType::F32||t.shape.as_slice()!=shape.as_slice(){return Err(invalid(format!("unexpected old shape/dtype {name}")));}
        let id=t.param_id.ok_or_else(||invalid("old parameter lacks ID"))?;
        if name=="duplicate_fact_detector.unary.weight"{
            let fresh=new_weights.pop().expect("duplicate weight is last");let mut bytes=fresh.to_bytes().map_err(invalid)?.to_vec();
            let prefix=3*h*dre_relations::duplicate_fact::DUPLICATE_TUPLE_WIDTH*4;
            bytes[..prefix].copy_from_slice(&t.to_bytes().map_err(invalid)?[..prefix]);
            new_weights.push(PackedTensor::new(fresh.name,fresh.dtype,fresh.shape,fresh.param_id,Bytes::from_elems(bytes)));
        }
        removed.push(json!({"name":name,"parameter_id":id,"shape":shape,"had_adam":adam.metadata.contains_key(&id.to_string())}));adam.remove_state(id);
    }
    let added:Vec<_>=new_weights.iter().map(|t|json!({"name":t.name,"shape":t.shape,"parameter_id":t.param_id})).collect();
    model.tensors.extend(new_weights);let after=headers(&model.tensors)?;
    let expected:BTreeMap<_,_>=expected.into_iter().map(|s|(s.path,s.shape)).collect();
    if expected.len()!=after.len()||after.iter().any(|(name,(shape,dtype,_))|expected.get(name).is_none_or(|s|s.as_slice()!=shape.as_slice())||*dtype!=DType::F32){return Err(invalid("converted tensor inventory differs from current semantic model"));}
    verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&after)?;
    let temporary=TemporaryBundle::new(parent)?;
    for file in &original.files{if matches!(file.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE|RESUME_FILE){continue;}let to=temporary.0.join(&file.file);std::fs::copy(source.join(&file.file),&to).map_err(|e|io(&to,e))?;if checksum(&to)?!=file.sha256{return Err(invalid("source changed during copy"));}}
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;write_json(&temporary.0.join(RESUME_FILE),&resume)?;
    model.write(&temporary.0.join(WEIGHTS_FILE))?;adam.write(&temporary.0.join(OPTIMIZER_FILE))?;
    write_json(&temporary.0.join(CONVERSION_FILE),&json!({"format":FORMAT,"source_manifest_sha256":source_hash,"source_files":original.files,
        "optimizer_steps":original.optimizer_steps,"old_relation_classes":old_labels,"new_relation_classes":config.ontology.labels.len(),
        "removed_parameters":removed,"new_parameters":added,"preservation":"unchanged parameter payloads/IDs/Adam moments and clocks; tokenizer, resume RNG/cursors/data/schedule/freeze unchanged; only loader label inventory rewritten to canonical IDs; duplicate unary source/subject/object weight rows copied into fresh parameter with fresh moments; relation projection parameters newly initialized on CUDA; prior F1 is incomparable"}))?;
    let mut manifest=original.clone();manifest.ablation_switches.extend(ablation_switches(&config));manifest.ablation_switches.insert("semantic_relation_conversion".into(),FORMAT.into());
    for file in &mut manifest.files{if matches!(file.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE|RESUME_FILE){file.sha256=checksum(&temporary.0.join(&file.file))?;}}
    manifest.files.push(FileChecksum{file:CONVERSION_FILE.into(),sha256:checksum(&temporary.0.join(CONVERSION_FILE))?});
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    if closed_bundle(source)?!=original||checksum(&source.join(MANIFEST_FILE))?!=source_hash{return Err(invalid("source changed during semantic conversion"));}
    closed_bundle(&temporary.0)?;temporary.sync()?;publish_new_bundle(&temporary.0,target)?;Ok(manifest)
}
