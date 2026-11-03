//! CUDA-only function-preserving widening of the trained pair-context scorer.
//! Four resized parameters receive fresh IDs; every other payload, ID and Adam state is retained.
use std::collections::{BTreeMap,BTreeSet};
use std::path::{Path,PathBuf};
use burn::module::ParamId;
use burn::store::burn_pack::{Reader,Scalar,Tensor as PackedTensor,Writer};
use burn::tensor::{DType,Device,Int,Shape,Tensor,TensorData};
use serde_json::{Value,json};
use super::checkpoint_bundle::{BundleError,BundleManifest,FileChecksum,CONFIG_FILE,MANIFEST_FILE,WEIGHTS_FILE,
    ablation_switches,checksum,load_bundle_tokenizer,verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE,publish_new_bundle,read_resume};

pub const CONVERSION_FILE:&str="scorer_width_conversion.json";
const SOURCE_MODEL:&str="multilingual_semantic_relation_triplet_diffusion_z16_v4";
const SOURCE_POLICY:&str="text_conditioned_relation_pair_context_scorer_v7";
const FORMAT:&str="dre-scorer-width-1";
const INPUT_WEIGHT:&str="denoiser.tuple_input.weight";
const INPUT_BIAS:&str="denoiser.tuple_input.bias";
const HIDDEN_WEIGHT:&str="denoiser.tuple_hidden.weight";
const PAIR_CONTEXT_WEIGHT:&str="denoiser.pair_context_input.weight";
const RESIZED:[&str;4]=[INPUT_WEIGHT,INPUT_BIAS,HIDDEN_WEIGHT,PAIR_CONTEXT_WEIGHT];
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
}
struct TemporaryBundle(PathBuf);
impl Drop for TemporaryBundle{fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
impl TemporaryBundle{
    fn new(parent:&Path)->Result<Self,BundleError>{loop{let p=parent.join(format!(".scorer-width-{}-{}.tmp",std::process::id(),ParamId::new().val()));match std::fs::create_dir(&p){Ok(())=>return Ok(Self(p)),Err(e)if e.kind()==std::io::ErrorKind::AlreadyExists=>continue,Err(e)=>return Err(io(&p,e))}}}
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
fn copy_unchanged_files(source:&Path,target:&Path,manifest:&BundleManifest)->Result<(),BundleError>{
    for file in &manifest.files{
        if matches!(file.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE){continue;}
        let to=target.join(&file.file);std::fs::copy(source.join(&file.file),&to).map_err(|e|io(&to,e))?;
        if checksum(&to)?!=file.sha256{return Err(invalid("source changed during copy"));}
    }
    Ok(())
}
fn pack<const D:usize>(name:&str,tensor:Tensor<D>,ids:&mut BTreeSet<u64>)->PackedTensor{
    let id=loop{let id=ParamId::new().val();if ids.insert(id){break id;}};
    let shape=tensor.shape();let dtype=tensor.dtype();
    PackedTensor::new(name.into(),dtype,shape,Some(id),tensor.to_data().into_bytes())
}
fn unpack<const D:usize>(tensor:&PackedTensor,device:&Device)->Result<Tensor<D>,BundleError>{
    let data=TensorData::from_bytes(tensor.to_bytes().map_err(invalid)?,tensor.shape.clone(),tensor.dtype);
    Ok(Tensor::from_data(data,device))
}
fn widen_scorer(model:&mut Pack,adam:&mut Pack,before:&Headers,h:usize,device:&Device)->Result<Vec<Value>,BundleError>{
    verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,before)?;
    let mut ids=before.values().map(|(_,_,id)|*id).collect();
    let mut removed=BTreeSet::new();let mut replaced=Vec::new();
    for name in RESIZED{
        let parameter=model.tensors.iter_mut().find(|t|t.name==name).ok_or_else(||invalid(format!("missing {name}")))?;
        let old_id=parameter.param_id.ok_or_else(||invalid("resized parameter lacks ID"))?;
        let old_shape=parameter.shape.clone();
        let widened=match name{
            INPUT_BIAS=>{
                let b=unpack::<1>(parameter,device)?;
                if b.dims()!=[2*h]{return Err(invalid("source tuple input bias width differs"));}
                pack(name,Tensor::cat(vec![b.clone(),b],0),&mut ids)
            },
            HIDDEN_WEIGHT=>{
                let v=unpack::<2>(parameter,device)?;
                if v.dims()!=[2*h,h]{return Err(invalid("source tuple hidden shape differs"));}
                // Deterministic, varied CUDA direction; never consume the training RNG.
                // A tiny floor also breaks symmetry for a degenerate zero outgoing matrix.
                let direction=(Tensor::<1,Int>::arange(0..(2*h*h) as i64,device).float()*0.754877666).sin().reshape([2*h,h]);
                let rms=(v.clone()*v.clone()).mean().sqrt().clamp_min(1e-8);
                let norm=(direction.clone()*direction.clone()).mean().sqrt();
                let e=direction*(rms/norm*0.01).reshape([1,1]);
                let half=v*0.5;
                pack(name,Tensor::cat(vec![half.clone()+e.clone(),half-e],0),&mut ids)
            },
            _=>{
                let w=unpack::<2>(parameter,device)?;
                let rows=if name==INPUT_WEIGHT{5*h+9}else{3*h};
                if w.dims()!=[rows,2*h]{return Err(invalid(format!("source {name} shape differs")));}
                // This includes the learned pair projection, never a fresh zero projection.
                pack(name,Tensor::cat(vec![w.clone(),w],1),&mut ids)
            },
        };
        replaced.push(json!({"name":name,"source_shape":old_shape,"shape":widened.shape,
            "source_parameter_id":old_id,"parameter_id":widened.param_id,"has_adam":false}));
        removed.insert(old_id);*parameter=widened;
    }
    adam.metadata.retain(|id,_|id.parse::<u64>().is_ok_and(|id|!removed.contains(&id)));
    adam.scalars.retain(|key,_|key.split('.').next().and_then(|id|id.parse::<u64>().ok()).is_some_and(|id|!removed.contains(&id)));
    adam.tensors.retain(|t|t.param_id.is_some_and(|id|!removed.contains(&id)));
    verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&headers(&model.tensors)?)?;
    Ok(replaced)
}

/// Creates a new CUDA-widened bundle without mutating or replacing the source.
/// Only four resized parameters lose their Adam states; the entire resume file is copied verbatim.
pub fn migrate_scorer_width(source:&Path,target:&Path)->Result<BundleManifest,BundleError>{
    if !cfg!(feature="cuda")||std::env::var("BURN_DEVICE").as_deref()!=Ok("cuda"){return Err(invalid("scorer width conversion requires the cuda feature and BURN_DEVICE=cuda"));}
    if target.symlink_metadata().is_ok(){return Err(invalid("conversion output must be a new directory"));}
    let original=closed_bundle(source)?;let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let parent=target.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e|io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e|io(source,e))?){return Err(invalid("output must be outside the preserved source bundle"));}
    if original.files.iter().any(|file|file.file==CONVERSION_FILE)
        ||original.ablation_switches.contains_key("scorer_width_conversion"){
        return Err(invalid("source already contains a scorer width conversion"));
    }
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=SOURCE_MODEL||value["learned_output_policy"]!=SOURCE_POLICY
        ||original.phase!=2||original.relation_prior!="uniform"{
        return Err(invalid("expected native semantic v4 pair-context source bundle"));
    }
    value["model"]=crate::config::TRIPLET_MODEL.into();
    value["learned_output_policy"]=crate::config::LEARNED_OUTPUT_POLICY.into();
    let config=crate::config::RelationExtractorConfig::from_bundle_value(value.clone()).map_err(BundleError::Config)?;
    // Validate every source-native policy, not only the two changing identity fields.
    for(key,mut expected)in ablation_switches(&config){
        if key=="model"{expected=SOURCE_MODEL.into();}
        if key=="learned_output_policy"{expected=SOURCE_POLICY.into();}
        if original.ablation_switches.get(&key)!=Some(&expected){
            return Err(invalid(format!("source manifest/config policy differs: {key}")));
        }
    }
    load_bundle_tokenizer(source,&config,&original)?;
    let state=read_resume(source)?;
    if state.next_step!=original.optimizer_steps
        ||state.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder){
        return Err(invalid("source resume/manifest clock or freeze state differs"));
    }
    if !state.loader.is_null()&&state.loader["labels"]!=serde_json::to_value(&config.ontology.labels).map_err(invalid)?{
        return Err(invalid("saved loader relation labels differ from source ontology"));
    }
    let mut model=Pack::read(&source.join(WEIGHTS_FILE))?;let mut adam=Pack::read(&source.join(OPTIMIZER_FILE))?;
    let before=headers(&model.tensors)?;
    let device=dre_core::gpu_device();
    let initialized=config.init(&device).map_err(invalid)?;
    let expected:BTreeMap<_,_>=dre_encoder::parameter_shapes(&initialized).into_iter().map(|s|(s.path,s.shape)).collect();
    drop(initialized); // Shape collection leaves the unrelated encoder tensors lazy.
    let h=config.denoiser.hidden;
    let mut source_shapes=expected.clone();
    for(name,old,new)in[(INPUT_WEIGHT,vec![5*h+9,2*h],vec![5*h+9,4*h]),
        (INPUT_BIAS,vec![2*h],vec![4*h]),(HIDDEN_WEIGHT,vec![2*h,h],vec![4*h,h]),
        (PAIR_CONTEXT_WEIGHT,vec![3*h,2*h],vec![3*h,4*h])]{
        if source_shapes.insert(name.into(),old)!=Some(new){return Err(invalid("current model scorer shape differs"));}
    }
    let matches=|inventory:&Headers,shapes:&BTreeMap<String,Vec<usize>>|
        inventory.len()==shapes.len()&&inventory.iter().all(|(name,(shape,dtype,_))|
            shapes.get(name).is_some_and(|s|s.as_slice()==shape.as_slice())&&*dtype==DType::F32);
    if !matches(&before,&source_shapes){return Err(invalid("source tensor inventory differs from semantic v4 pair-context model"));}
    let source_parameters:usize=before.values().map(|(shape,_,_)|shape.iter().product::<usize>()).sum();
    let replaced=widen_scorer(&mut model,&mut adam,&before,h,&device)?;
    let after=headers(&model.tensors)?;
    let target_parameters:usize=after.values().map(|(shape,_,_)|shape.iter().product::<usize>()).sum();
    if !matches(&after,&expected){return Err(invalid("converted tensor inventory differs from selected cached-endpoint model"));}
    verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&after)?;
    let temporary=TemporaryBundle::new(parent)?;
    copy_unchanged_files(source,&temporary.0,&original)?;
    write_json(&temporary.0.join(CONFIG_FILE),&value)?;
    model.write(&temporary.0.join(WEIGHTS_FILE))?;
    adam.write(&temporary.0.join(OPTIMIZER_FILE))?;
    write_json(&temporary.0.join(CONVERSION_FILE),&json!({"format":FORMAT,
        "source_model":SOURCE_MODEL,"source_learned_output_policy":SOURCE_POLICY,
        "source_manifest_sha256":source_hash,"source_files":original.files,
        "optimizer_steps":original.optimizer_steps,"source_scorer_widths":[5*h+9,2*h,h,1],
        "scorer_widths":[5*h+9,4*h,h,1],"pair_context_shape":[3*h,4*h],
        "source_parameters":source_parameters,"target_parameters":target_parameters,
        "replaced_parameters":replaced,"new_parameters":[],
        "initialization":"CUDA duplicate trained input/bias/pair channels; outgoing [0.5V+E,0.5V-E], deterministic varied E at 1% old RMS (floor 1e-8); four fresh IDs without Adam",
        "preservation":"all unaffected parameter payloads/IDs and Adam moments/scalars/clocks retained; entire resume file copied byte-for-byte including RNG/cursors/data/schedule/freeze/options and best/latest F1; candidate selection policy unchanged"}))?;
    let mut manifest=original.clone();manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("scorer_width_conversion".into(),FORMAT.into());
    for file in &mut manifest.files{
        if matches!(file.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE){file.sha256=checksum(&temporary.0.join(&file.file))?;}
    }
    manifest.files.push(FileChecksum{file:CONVERSION_FILE.into(),sha256:checksum(&temporary.0.join(CONVERSION_FILE))?});
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    if closed_bundle(source)?!=original||checksum(&source.join(MANIFEST_FILE))?!=source_hash{return Err(invalid("source changed during scorer width conversion"));}
    closed_bundle(&temporary.0)?;temporary.sync()?;publish_new_bundle(&temporary.0,target)?;Ok(manifest)
}

#[cfg(test)]
mod tests{
    use super::*;
    use burn::tensor::Bytes;
    use super::super::checkpoint_bundle::{BUNDLE_FORMAT,TOKENIZER_CONFIG_FILE};

    fn snapshot(tensors:&[PackedTensor])->BTreeMap<String,(Shape,DType,Option<u64>,Vec<u8>)>{
        tensors.iter().map(|t|(t.name.clone(),(t.shape.clone(),t.dtype,t.param_id,
            t.to_bytes().unwrap().to_vec()))).collect()
    }
    fn with_adam(model:&Pack)->Pack{
        let mut adam=Pack{tensors:Vec::new(),metadata:BTreeMap::new(),scalars:BTreeMap::new()};
        for(index,t)in model.tensors.iter().enumerate(){
            let id=t.param_id.unwrap();
            adam.metadata.insert(id.to_string(),t.name.clone());
            adam.scalars.insert(format!("{id}.__rank"),Scalar::from(t.shape.len()));
            adam.scalars.insert(format!("{id}.momentum.time"),Scalar::from(900+index));
            for field in["moment_1","moment_2"]{
                adam.tensors.push(PackedTensor::new(format!("{id}.momentum.{field}"),t.dtype,
                    t.shape.clone(),Some(id),t.to_bytes().unwrap()));
            }
        }
        adam
    }
    fn parameter<'a>(model:&'a Pack,name:&str)->&'a PackedTensor{
        model.tensors.iter().find(|t|t.name==name).unwrap()
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Controlled CUDA H4/H512 width conversion, preservation and symmetry-breaking VJP; requires DRE_TEST_GPU=1"]
    fn scorer_width_preserves_function_source_gradients_and_retained_state_gpu(){
        use burn::tensor::activation::silu;
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        assert_eq!(std::env::var("BURN_DEVICE").as_deref(),Ok("cuda"));
        let device=dre_core::gpu_device();
        let close=|name:&str,a:Tensor<2>,b:Tensor<2>,tolerance:f32|{
            let error=((a-b.clone()).abs()/(b.abs()+1.0)).max().into_scalar::<f32>();
            assert!(error<=tolerance,"{name}: normalized error {error} > {tolerance}");
        };
        for h in[4,512]{
            let input=5*h+9;let mut ids=BTreeSet::new();
            let values=|rows,cols|Tensor::<1,Int>::arange(0..(rows*cols) as i64,&device)
                .float().sin().reshape([rows,cols])*0.02;
            let mut model=Pack{tensors:vec![
                pack(INPUT_WEIGHT,values(input,2*h),&mut ids),
                pack(INPUT_BIAS,Tensor::<1>::full([2*h],0.1,&device),&mut ids),
                pack(HIDDEN_WEIGHT,values(2*h,h),&mut ids),
                pack(PAIR_CONTEXT_WEIGHT,values(3*h,2*h)+0.003,&mut ids),
                pack("denoiser.tuple_hidden.bias",Tensor::<1>::full([h],-0.1,&device),&mut ids),
                pack("denoiser.scoring_output.weight",values(h,1)+0.01,&mut ids),
                pack("denoiser.scoring_output.bias",Tensor::<1>::full([1],0.17,&device),&mut ids),
                pack("denoiser.evidence_output.weight",values(h,h),&mut ids),
                pack("denoiser.evidence_output.bias",Tensor::<1>::full([h],-0.03,&device),&mut ids),
            ],metadata:BTreeMap::from([("retained_metadata".into(),"exact".into())]),
                scalars:BTreeMap::from([("retained_scalar".into(),Scalar::from(u64::MAX))])};
            let mut adam=with_adam(&model);
            let before=snapshot(&model.tensors);let mut expected_adam=snapshot(&adam.tensors);
            let mut expected_metadata=adam.metadata.clone();let mut expected_scalars=adam.scalars.clone();
            let autodiff=device.clone().autodiff();
            let old_w=unpack::<2>(parameter(&model,INPUT_WEIGHT),&autodiff).unwrap();
            let old_b=unpack::<1>(parameter(&model,INPUT_BIAS),&autodiff).unwrap();
            let old_v=unpack::<2>(parameter(&model,HIDDEN_WEIGHT),&autodiff).unwrap();
            let old_p=unpack::<2>(parameter(&model,PAIR_CONTEXT_WEIGHT),&autodiff).unwrap();
            assert!(old_p.clone().abs().max().into_scalar::<f32>()>0.0,"trained pair context is not zero");
            let before_headers=headers(&model.tensors).unwrap();
            let replaced=widen_scorer(&mut model,&mut adam,&before_headers,h,&device).unwrap();
            assert_eq!(replaced.len(),4);assert_eq!(model.tensors.len(),before.len());
            let after=snapshot(&model.tensors);
            for(name,expected)in &before{
                if !RESIZED.contains(&name.as_str()){assert_eq!(after.get(name),Some(expected),"retained payload/ID: {name}");continue;}
                let old_id=expected.2.unwrap();
                let new_id=parameter(&model,name).param_id.unwrap();
                assert!(!ids.contains(&new_id),"every resized tensor receives a fresh ID");
                assert!(!adam.metadata.contains_key(&new_id.to_string()));
                expected_metadata.remove(&old_id.to_string());
                for suffix in["__rank","momentum.time"]{expected_scalars.remove(&format!("{old_id}.{suffix}"));}
                for field in["moment_1","moment_2"]{expected_adam.remove(&format!("{old_id}.momentum.{field}"));}
            }
            assert_eq!(snapshot(&adam.tensors),expected_adam);
            assert_eq!(adam.metadata,expected_metadata);assert_eq!(adam.scalars,expected_scalars);
            assert_eq!(model.metadata["retained_metadata"],"exact");
            assert_eq!(model.scalars["retained_scalar"],Scalar::from(u64::MAX));
            let w=unpack::<2>(parameter(&model,INPUT_WEIGHT),&autodiff).unwrap().require_grad();
            let b=unpack::<1>(parameter(&model,INPUT_BIAS),&autodiff).unwrap().require_grad();
            let v=unpack::<2>(parameter(&model,HIDDEN_WEIGHT),&autodiff).unwrap().require_grad();
            let p=unpack::<2>(parameter(&model,PAIR_CONTEXT_WEIGHT),&autodiff).unwrap().require_grad();
            assert_eq!(w.dims(),[input,4*h]);assert_eq!(b.dims(),[4*h]);
            assert_eq!(v.dims(),[4*h,h]);assert_eq!(p.dims(),[3*h,4*h]);
            close("duplicated tuple bias",b.clone().slice([0..2*h]).reshape([1,2*h]),old_b.clone().reshape([1,2*h]),0.0);
            close("duplicated tuple bias second half",b.clone().slice([2*h..4*h]).reshape([1,2*h]),old_b.clone().reshape([1,2*h]),0.0);
            close("duplicated tuple input",w.clone().slice([0..input,0..2*h]),old_w.clone(),0.0);
            close("duplicated tuple input second half",w.clone().slice([0..input,2*h..4*h]),old_w.clone(),0.0);
            close("duplicated learned pair input",p.clone().slice([0..3*h,0..2*h]),old_p.clone(),0.0);
            close("duplicated learned pair second half",p.clone().slice([0..3*h,2*h..4*h]),old_p.clone(),0.0);
            close("balanced outgoing sum",v.clone().slice([0..2*h,0..h])+v.clone().slice([2*h..4*h,0..h]),old_v.clone(),1e-7);
            let e=v.clone().slice([0..2*h,0..h])-old_v.clone()*0.5;
            let ratio=((e.clone()*e).mean().sqrt()/((old_v.clone()*old_v.clone()).mean().sqrt())).into_scalar::<f32>();
            assert!((ratio-0.01).abs()<1e-5,"outgoing perturbation has one-percent RMS");
            let x=values(7,input).autodiff().require_grad();
            let local=values(7,3*h).autodiff().require_grad();
            let old_x=x.clone().detach().require_grad();let old_local=local.clone().detach().require_grad();
            let hidden_bias=unpack::<1>(parameter(&model,"denoiser.tuple_hidden.bias"),&autodiff).unwrap();
            let old=silu(silu(old_x.clone().matmul(old_w)+old_b.unsqueeze_dim::<2>(0)+old_local.clone().matmul(old_p))
                .matmul(old_v)+hidden_bias.clone().unsqueeze_dim::<2>(0));
            let new=silu(silu(x.clone().matmul(w.clone())+b.clone().unsqueeze_dim::<2>(0)+local.clone().matmul(p.clone()))
                .matmul(v.clone())+hidden_bias.unsqueeze_dim::<2>(0));
            close("H feature",new.clone(),old.clone(),3e-5);
            let output=|features:Tensor<2>,prefix:&str|{
                features.matmul(unpack::<2>(parameter(&model,&format!("{prefix}.weight")),&autodiff).unwrap())
                    +unpack::<1>(parameter(&model,&format!("{prefix}.bias")),&autodiff).unwrap().unsqueeze_dim::<2>(0)
            };
            let score=output(new.clone(),"denoiser.scoring_output");let old_score=output(old.clone(),"denoiser.scoring_output");
            let evidence=output(new,"denoiser.evidence_output");let old_evidence=output(old,"denoiser.evidence_output");
            assert!(score.clone().abs().max().into_scalar::<f32>()>0.01);
            assert!(evidence.clone().abs().max().into_scalar::<f32>()>0.001);
            close("nonzero score",score.clone(),old_score.clone(),3e-5);
            close("public H evidence",evidence.clone(),old_evidence.clone(),3e-5);
            let loss=|score:Tensor<2>,evidence:Tensor<2>|(score.clone()*score.clone()+score*0.7).sum()
                +(evidence.clone()*evidence.clone()+evidence*0.03).mean();
            let gradients=loss(score,evidence).backward();
            let old_gradients=loss(old_score,old_evidence).backward();
            for(name,actual,expected)in[
                ("tuple input/source VJP",x.grad(&gradients).unwrap(),old_x.grad(&old_gradients).unwrap()),
                ("pair source VJP",local.grad(&gradients).unwrap(),old_local.grad(&old_gradients).unwrap())]{
                close(name,actual,expected,5e-5);
            }
            for(name,gradient)in[(INPUT_WEIGHT,w.grad(&gradients).unwrap()),(HIDDEN_WEIGHT,v.grad(&gradients).unwrap()),
                (PAIR_CONTEXT_WEIGHT,p.grad(&gradients).unwrap()),(INPUT_BIAS,b.grad(&gradients).unwrap().reshape([1,4*h]))]{
                assert!(gradient.clone().abs().max().into_scalar::<f32>()>1e-12,"{name} learns");
                assert!(gradient.clone().is_finite().all().into_scalar::<bool>(),"{name} finite VJP");
                let [rows,cols]=gradient.dims();
                let halves=if name==HIDDEN_WEIGHT{
                    [gradient.clone().slice([0..2*h,0..cols]),gradient.clone().slice([2*h..4*h,0..cols])]
                }else{
                    [gradient.clone().slice([0..rows,0..2*h]),gradient.clone().slice([0..rows,2*h..4*h])]
                };
                for half in halves{assert!(half.abs().max().into_scalar::<f32>()>1e-12,"both widened halves of {name} learn");}
                if name==HIDDEN_WEIGHT{continue;}
                let rows=gradient.dims()[0];
                let difference=gradient.clone().slice([0..rows,0..2*h])-gradient.slice([0..rows,2*h..4*h]);
                assert!(difference.abs().max().into_scalar::<f32>()>1e-12,"{name} duplicate-channel gradients differ under the actual nontrivial loss");
            }
            let source=TemporaryBundle::new(&std::env::temp_dir()).unwrap();
            let target=TemporaryBundle::new(&std::env::temp_dir()).unwrap();
            let resume=b"{\"rng_seed\":18446744073709551557,\"loader\":{\"cursor\":9007199254740993},\"best_f1\":0.15351720074460268,\"latest_f1\":0.14932761589047627,\"schedule\":[922,200000],\"freeze_encoder\":false}\n";
            std::fs::write(source.0.join(RESUME_FILE),resume).unwrap();
            let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:922,
                relation_prior:"uniform".into(),ablation_switches:BTreeMap::new(),
                files:vec![FileChecksum{file:RESUME_FILE.into(),sha256:checksum(&source.0.join(RESUME_FILE)).unwrap()}]};
            copy_unchanged_files(&source.0,&target.0,&manifest).unwrap();
            assert_eq!(std::fs::read(target.0.join(RESUME_FILE)).unwrap(),resume);
            assert_eq!(std::fs::read(source.0.join(RESUME_FILE)).unwrap(),resume);
            let expected_model=snapshot(&model.tensors);
            model.write(&target.0.join(WEIGHTS_FILE)).unwrap();adam.write(&target.0.join(OPTIMIZER_FILE)).unwrap();
            assert_eq!(snapshot(&Pack::read(&target.0.join(WEIGHTS_FILE)).unwrap().tensors),expected_model);
            let restored=Pack::read(&target.0.join(OPTIMIZER_FILE)).unwrap();
            assert_eq!(snapshot(&restored.tensors),expected_adam);
            assert_eq!(restored.metadata,expected_metadata);assert_eq!(restored.scalars,expected_scalars);
        }
    }

    #[test]
    fn closed_conversion_bundle_rejects_untracked_corrupt_duplicate_and_symlink_members(){
        let temporary=TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let root=&temporary.0;
        let mut files=Vec::new();
        for name in[CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,RESUME_FILE,OPTIMIZER_FILE]{
            std::fs::write(root.join(name),name.as_bytes()).unwrap();
            files.push(FileChecksum{file:name.into(),sha256:checksum(&root.join(name)).unwrap()});
        }
        let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:7,
            relation_prior:"uniform".into(),ablation_switches:BTreeMap::new(),files};
        write_json(&root.join(MANIFEST_FILE),&manifest).unwrap();
        assert_eq!(closed_bundle(root).unwrap(),manifest);
        std::fs::write(root.join("untracked"),b"not checksummed").unwrap();
        assert!(closed_bundle(root).is_err());std::fs::remove_file(root.join("untracked")).unwrap();
        std::fs::write(root.join(RESUME_FILE),b"corrupt").unwrap();
        assert!(closed_bundle(root).is_err());std::fs::write(root.join(RESUME_FILE),RESUME_FILE.as_bytes()).unwrap();
        let mut duplicate=manifest.clone();duplicate.files.push(duplicate.files[0].clone());
        write_json(&root.join(MANIFEST_FILE),&duplicate).unwrap();assert!(closed_bundle(root).is_err());
        write_json(&root.join(MANIFEST_FILE),&manifest).unwrap();
        std::fs::remove_file(root.join(OPTIMIZER_FILE)).unwrap();
        std::os::unix::fs::symlink(root.join(WEIGHTS_FILE),root.join(OPTIMIZER_FILE)).unwrap();
        assert!(closed_bundle(root).is_err());
        let tensor=PackedTensor::new("bad".into(),DType::F32,[2],Some(1),Bytes::from_elems(vec![0u8;4]));
        assert!(headers(&[tensor]).is_err(),"tensor headers must match payload lengths");
    }
}
