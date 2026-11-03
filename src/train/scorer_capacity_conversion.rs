//! Preserved-copy widening/deepening of the semantic relation model's final scorer.
//! Only tuple_input changes and tuple_hidden is added; other tensor/Adam bytes retain their IDs.
use std::collections::{BTreeMap,BTreeSet};
use std::path::{Path,PathBuf};
use burn::module::ParamId;
use burn::store::burn_pack::{Reader,Scalar,Tensor as PackedTensor,Writer};
use burn::tensor::{DType,Device,Shape,Tensor,TensorData,Int,activation::silu};
use serde_json::{Value,json};
use super::checkpoint_bundle::{BundleError,BundleManifest,FileChecksum,CONFIG_FILE,MANIFEST_FILE,WEIGHTS_FILE,
    ablation_switches,checksum,load_bundle_tokenizer,verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE,publish_new_bundle,read_resume};

pub const CONVERSION_FILE:&str="scorer_capacity_conversion.json";
const SOURCE_MODEL:&str="multilingual_semantic_relation_triplet_diffusion_z16_v2";
const SOURCE_POLICY:&str="text_conditioned_relation_ten_round_gpu_pool_final_scorer_v5";
const FORMAT:&str="dre-wide-deep-scorer-capacity-1";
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
    fn new(parent:&Path)->Result<Self,BundleError>{loop{let p=parent.join(format!(".scorer-capacity-{}-{}.tmp",std::process::id(),ParamId::new().val()));match std::fs::create_dir(&p){Ok(())=>return Ok(Self(p)),Err(e)if e.kind()==std::io::ErrorKind::AlreadyExists=>continue,Err(e)=>return Err(io(&p,e))}}}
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
fn unpack<const D:usize>(tensor:&PackedTensor,device:&Device)->Result<Tensor<D>,BundleError>{
    if tensor.dtype!=DType::F32||tensor.shape.len()!=D{return Err(invalid(format!("unexpected scorer parameter dtype/rank: {}",tensor.name)));}
    Ok(Tensor::from_data(TensorData::from_bytes(tensor.to_bytes().map_err(invalid)?,
        tensor.shape.clone(),tensor.dtype),device))
}
fn pack<const D:usize>(name:&str,tensor:Tensor<D>,ids:&mut BTreeSet<u64>)->PackedTensor{
    let id=loop{let id=ParamId::new().val();if ids.insert(id){break id;}};
    let shape=tensor.shape();let dtype=tensor.dtype();
    PackedTensor::new(name.into(),dtype,shape,Some(id),tensor.to_data().into_bytes())
}
fn check_finite<const D:usize>(tensor:Tensor<D>)->Result<(),BundleError>{
    if !tensor.is_finite().all().into_scalar::<bool>(){return Err(invalid("scorer conversion produced a nonfinite tensor"));}
    Ok(())
}
fn check_close(actual:Tensor<2>,expected:Tensor<2>)->Result<(),BundleError>{
    let tolerance=(expected.clone().abs()+1.0)*2e-5;
    let valid=actual.clone().is_finite().bool_and(expected.clone().is_finite())
        .bool_and((actual-expected).abs().lower_equal(tolerance)).all().into_scalar::<bool>();
    if !valid{return Err(invalid("CUDA scorer capacity transform did not preserve the H-dimensional feature"));}
    Ok(())
}
fn widened_scorer(weight:&PackedTensor,bias:&PackedTensor,h:usize,device:&Device,ids:&mut BTreeSet<u64>)
    ->Result<Vec<PackedTensor>,BundleError>{
    let input=5*h+9;
    if weight.shape.as_slice()!=[input,h]||bias.shape.as_slice()!=[h]{
        return Err(invalid("source tuple_input shape differs from the semantic v2 scorer"));
    }
    let weight=unpack::<2>(weight,device)?;let bias=unpack::<1>(bias,device)?;
    check_finite(weight.clone())?;check_finite(bias.clone())?;
    let wide_weight=Tensor::cat(vec![weight.clone(),weight.clone().neg()],1);
    let wide_bias=Tensor::cat(vec![bias.clone(),bias.clone().neg()],0);
    let identity=Tensor::<2>::eye(h,device);
    let hidden_weight=Tensor::cat(vec![identity.clone(),identity.neg()],0);
    let hidden_bias=Tensor::<1>::zeros([h],device);
    // No host numerical transform/check: exercise both affine layers and SiLUs on CUDA.
    // Deterministic inputs do not consume the saved training proposal/random stream.
    let features=(Tensor::<1,Int>::arange(0..(4*input) as i64,device).float()
        .reshape([4,input])/(4*input) as f32-0.5)*2.0;
    let expected=silu(features.clone().matmul(weight)+bias.reshape([1,h]));
    let actual=silu(silu(features.matmul(wide_weight.clone())+wide_bias.clone().reshape([1,2*h]))
        .matmul(hidden_weight.clone())+hidden_bias.clone().reshape([1,h]));
    check_close(actual,expected)?;
    Ok(vec![pack("denoiser.tuple_input.weight",wide_weight,ids),
        pack("denoiser.tuple_input.bias",wide_bias,ids),
        pack("denoiser.tuple_hidden.weight",hidden_weight,ids),
        pack("denoiser.tuple_hidden.bias",hidden_bias,ids)])
}

fn replace_scorer(model:&mut Pack,adam:&mut Pack,before:&Headers,h:usize,device:&Device)->Result<(Vec<Value>,Vec<Value>),BundleError>{
    verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,before)?;
    let weight=model.tensors.iter().find(|t|t.name=="denoiser.tuple_input.weight").ok_or_else(||invalid("missing source tuple_input weight"))?;
    let bias=model.tensors.iter().find(|t|t.name=="denoiser.tuple_input.bias").ok_or_else(||invalid("missing source tuple_input bias"))?;
    let mut ids=before.values().map(|(_,_,id)|*id).collect();
    let new_weights=widened_scorer(weight,bias,h,device,&mut ids)?;
    let mut replaced=Vec::new();
    model.tensors.retain(|t|{
        if !matches!(t.name.as_str(),"denoiser.tuple_input.weight"|"denoiser.tuple_input.bias"){return true;}
        let id=t.param_id.expect("headers checked parameter IDs");
        replaced.push(json!({"name":t.name,"parameter_id":id,"shape":t.shape,
            "had_adam":adam.metadata.contains_key(&id.to_string())}));
        adam.remove_state(id);false
    });
    let added=new_weights.iter().map(|t|json!({"name":t.name,"shape":t.shape,"parameter_id":t.param_id})).collect();
    model.tensors.extend(new_weights);
    Ok((replaced,added))
}

/// Creates a new CUDA-transformed bundle without mutating or replacing the source.
/// Resume JSON is copied byte-for-byte, including options, RNG, cursors and selected F1.
pub fn migrate_scorer_capacity(source:&Path,target:&Path)->Result<BundleManifest,BundleError>{
    if std::env::var("BURN_DEVICE").as_deref()!=Ok("cuda"){return Err(invalid("scorer capacity conversion requires BURN_DEVICE=cuda"));}
    if target.symlink_metadata().is_ok(){return Err(invalid("conversion output must be a new directory"));}
    let original=closed_bundle(source)?;let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let parent=target.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e|io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e|io(source,e))?){return Err(invalid("output must be outside the preserved source bundle"));}
    if original.files.iter().any(|file|file.file==CONVERSION_FILE)
        ||original.ablation_switches.contains_key("scorer_capacity_conversion"){
        return Err(invalid("source already contains a scorer capacity conversion"));
    }
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=SOURCE_MODEL||value["learned_output_policy"]!=SOURCE_POLICY
        ||original.phase!=2||original.relation_prior!="uniform"{
        return Err(invalid("expected native semantic v2 final-scorer source bundle"));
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
    let device=Device::default();
    let initialized=config.init(&device).map_err(invalid)?;
    let expected:BTreeMap<_,_>=dre_encoder::parameter_shapes(&initialized).into_iter().map(|s|(s.path,s.shape)).collect();
    drop(initialized); // Shape collection leaves the unrelated encoder tensors lazy.
    let h=config.denoiser.hidden;
    let mut source_shapes=expected.clone();
    source_shapes.remove("denoiser.tuple_hidden.weight");source_shapes.remove("denoiser.tuple_hidden.bias");
    source_shapes.insert("denoiser.tuple_input.weight".into(),vec![5*h+9,h]);
    source_shapes.insert("denoiser.tuple_input.bias".into(),vec![h]);
    let matches=|inventory:&Headers,shapes:&BTreeMap<String,Vec<usize>>|
        inventory.len()==shapes.len()&&inventory.iter().all(|(name,(shape,dtype,_))|
            shapes.get(name).is_some_and(|s|s.as_slice()==shape.as_slice())&&*dtype==DType::F32);
    if !matches(&before,&source_shapes){return Err(invalid("source tensor inventory differs from semantic v2 model"));}
    let(replaced,added)=replace_scorer(&mut model,&mut adam,&before,h,&device)?;
    let after=headers(&model.tensors)?;
    if !matches(&after,&expected){return Err(invalid("converted tensor inventory differs from current wide/deep model"));}
    verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&after)?;
    let temporary=TemporaryBundle::new(parent)?;
    for file in &original.files{
        if matches!(file.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE){continue;}
        let to=temporary.0.join(&file.file);std::fs::copy(source.join(&file.file),&to).map_err(|e|io(&to,e))?;
        if checksum(&to)?!=file.sha256{return Err(invalid("source changed during copy"));}
    }
    write_json(&temporary.0.join(CONFIG_FILE),&value)?;
    model.write(&temporary.0.join(WEIGHTS_FILE))?;adam.write(&temporary.0.join(OPTIMIZER_FILE))?;
    write_json(&temporary.0.join(CONVERSION_FILE),&json!({"format":FORMAT,
        "source_model":SOURCE_MODEL,"source_learned_output_policy":SOURCE_POLICY,
        "source_manifest_sha256":source_hash,"source_files":original.files,
        "optimizer_steps":original.optimizer_steps,"scorer_widths":[5*h+9,2*h,h,1],
        "replaced_parameters":replaced,"new_parameters":added,
        "initialization":"CUDA [W,-W], [b,-b], [I;-I], zero hidden bias; SiLU(z)-SiLU(-z)=z",
        "preservation":"all other parameter payloads/IDs/Adam moments and clocks unchanged; resume JSON copied byte-for-byte including RNG/cursors/data/schedule/freeze/options and best/latest F1; candidate selection policy unchanged"}))?;
    let mut manifest=original.clone();manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("scorer_capacity_conversion".into(),FORMAT.into());
    for file in &mut manifest.files{
        if matches!(file.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE){file.sha256=checksum(&temporary.0.join(&file.file))?;}
    }
    manifest.files.push(FileChecksum{file:CONVERSION_FILE.into(),sha256:checksum(&temporary.0.join(CONVERSION_FILE))?});
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    if closed_bundle(source)?!=original||checksum(&source.join(MANIFEST_FILE))?!=source_hash{return Err(invalid("source changed during scorer capacity conversion"));}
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
        for t in &model.tensors{
            let id=t.param_id.unwrap();
            adam.metadata.insert(id.to_string(),t.name.clone());
            adam.scalars.insert(format!("{id}.__rank"),Scalar::from(t.shape.len()));
            adam.scalars.insert(format!("{id}.momentum.time"),Scalar::from(179_411usize));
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
    #[ignore="Controlled CUDA preserved-copy scorer conversion; requires DRE_TEST_GPU=1"]
    fn scorer_capacity_transform_preserves_features_outputs_ids_and_adam_gpu(){
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        assert_eq!(std::env::var("BURN_DEVICE").as_deref(),Ok("cuda"));
        let device=dre_core::gpu_device();
        for h in[4,512]{
            let input=5*h+9;let mut ids=BTreeSet::new();
            let values=|rows,cols|Tensor::<1,Int>::arange(0..(rows*cols) as i64,&device)
                .float().sin().reshape([rows,cols])*0.02;
            let mut model=Pack{tensors:vec![
                pack("denoiser.tuple_input.weight",values(input,h),&mut ids),
                pack("denoiser.tuple_input.bias",Tensor::<1,Int>::arange(0..h as i64,&device).float()/h as f32-0.5,&mut ids),
                pack("denoiser.scoring_output.weight",values(h,1),&mut ids),
                pack("denoiser.scoring_output.bias",Tensor::<1>::full([1],0.17,&device),&mut ids),
                pack("denoiser.evidence_output.weight",values(h,h),&mut ids),
                pack("denoiser.evidence_output.bias",Tensor::<1>::full([h],-0.03,&device),&mut ids),
            ],metadata:BTreeMap::from([("retained_metadata".into(),"exact".into())]),
                scalars:BTreeMap::from([("retained_scalar".into(),Scalar::from(u64::MAX))])};
            let mut adam=with_adam(&model);
            let before=snapshot(&model.tensors);let before_adam=snapshot(&adam.tensors);
            let before_metadata=adam.metadata.clone();let before_scalars=adam.scalars.clone();
            let old_weight=unpack::<2>(parameter(&model,"denoiser.tuple_input.weight"),&device).unwrap();
            let old_bias=unpack::<1>(parameter(&model,"denoiser.tuple_input.bias"),&device).unwrap();
            let before_headers=headers(&model.tensors).unwrap();
            let(replaced,added)=replace_scorer(&mut model,&mut adam,&before_headers,h,&device).unwrap();
            verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&headers(&model.tensors).unwrap()).unwrap();
            assert_eq!(replaced.len(),2);assert_eq!(added.len(),4);
            let after=snapshot(&model.tensors);
            for(name,expected)in &before{
                if name.starts_with("denoiser.tuple_input."){continue;}
                assert_eq!(after.get(name),Some(expected),"unchanged model bytes/IDs: {name}");
            }
            for(name,(_,_,id,_))in &after{
                if name.starts_with("denoiser.tuple_input.")||name.starts_with("denoiser.tuple_hidden."){
                    assert!(!ids.contains(&id.unwrap()),"changed/new parameters need fresh identities");
                    assert!(!adam.metadata.contains_key(&id.unwrap().to_string()),"fresh Adam state must start lazily");
                }
            }
            for t in &adam.tensors{assert_eq!(snapshot(std::slice::from_ref(t)).get(&t.name),before_adam.get(&t.name));}
            assert_eq!(adam.tensors.len(),before_adam.len()-4);
            for(id,name)in &adam.metadata{assert_eq!(Some(name),before_metadata.get(id));}
            for(key,value)in &adam.scalars{assert_eq!(Some(value),before_scalars.get(key));}
            assert_eq!(model.metadata["retained_metadata"],"exact");
            assert_eq!(model.scalars["retained_scalar"],Scalar::from(u64::MAX));
            let weight=unpack::<2>(parameter(&model,"denoiser.tuple_input.weight"),&device).unwrap();
            let bias=unpack::<1>(parameter(&model,"denoiser.tuple_input.bias"),&device).unwrap();
            let hidden=unpack::<2>(parameter(&model,"denoiser.tuple_hidden.weight"),&device).unwrap();
            let hidden_bias=unpack::<1>(parameter(&model,"denoiser.tuple_hidden.bias"),&device).unwrap();
            assert_eq!(weight.dims(),[input,2*h]);assert_eq!(hidden.dims(),[2*h,h]);
            assert!(weight.clone().slice([0..input,0..h]).equal(old_weight.clone()).all().into_scalar::<bool>());
            assert!(weight.clone().slice([0..input,h..2*h]).equal(old_weight.clone().neg()).all().into_scalar::<bool>());
            assert!(bias.clone().slice([0..h]).equal(old_bias.clone()).all().into_scalar::<bool>());
            assert!(bias.clone().slice([h..2*h]).equal(old_bias.clone().neg()).all().into_scalar::<bool>());
            let identity=Tensor::<2>::eye(h,&device);
            assert!(hidden.clone().slice([0..h,0..h]).equal(identity.clone()).all().into_scalar::<bool>());
            assert!(hidden.clone().slice([h..2*h,0..h]).equal(identity.neg()).all().into_scalar::<bool>());
            assert!(hidden_bias.clone().equal_elem(0.0).all().into_scalar::<bool>());
            let input_features=values(7,input)*30.0;
            let old=silu(input_features.clone().matmul(old_weight)+old_bias.reshape([1,h]));
            let new=silu(silu(input_features.matmul(weight)+bias.reshape([1,2*h])).matmul(hidden)+hidden_bias.reshape([1,h]));
            check_close(new.clone(),old.clone()).unwrap();
            for prefix in["denoiser.scoring_output","denoiser.evidence_output"]{
                let w=unpack::<2>(parameter(&model,&format!("{prefix}.weight")),&device).unwrap();
                let b=unpack::<1>(parameter(&model,&format!("{prefix}.bias")),&device).unwrap();
                let n=b.dims()[0];
                check_close(new.clone().matmul(w.clone())+b.clone().reshape([1,n]),
                    old.clone().matmul(w)+b.reshape([1,n])).unwrap();
            }
            // Repacking must preserve exact retained payloads, IDs and Adam rank/time scalars.
            let temporary=TemporaryBundle::new(&std::env::temp_dir()).unwrap();
            let model_path=temporary.0.join(WEIGHTS_FILE);let adam_path=temporary.0.join(OPTIMIZER_FILE);
            let expected_model=snapshot(&model.tensors);let expected_adam=snapshot(&adam.tensors);
            let expected_metadata=adam.metadata.clone();let expected_scalars=adam.scalars.clone();
            model.write(&model_path).unwrap();adam.write(&adam_path).unwrap();
            assert_eq!(snapshot(&Pack::read(&model_path).unwrap().tensors),expected_model);
            let restored=Pack::read(&adam_path).unwrap();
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
