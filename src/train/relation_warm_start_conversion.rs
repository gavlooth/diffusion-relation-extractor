//! Restore trained fixed-label relation functions in a current semantic checkpoint.
//! Only the five fitted tensors receive fresh IDs; unrelated training state stays exact.
use std::collections::{BTreeMap,BTreeSet};
use std::path::{Path,PathBuf};
use burn::module::ParamId;
use burn::store::{BurnpackStore,ModuleSnapshot};
use burn::store::burn_pack::{Reader,Scalar,Tensor as PackedTensor,Writer};
use burn::tensor::{DType,Shape,TensorData};
#[cfg(test)]
use burn::tensor::{Device,Int,Tensor};
use serde_json::{Value,json};
use super::checkpoint_bundle::{BundleError,BundleManifest,FileChecksum,CONFIG_FILE,MANIFEST_FILE,WEIGHTS_FILE,
    ablation_switches,checksum,load_bundle_tokenizer,verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE,publish_new_bundle,read_resume};

pub const CONVERSION_FILE:&str="relation_warm_start_conversion.json";
const SOURCE_MODEL:&str="multilingual_semantic_relation_triplet_diffusion_z16_v5";
const SOURCE_POLICY:&str="text_conditioned_relation_cached_endpoint_scorer_v8";
const FIXED_MODEL:&str="multilingual_whole_triplet_diffusion_z16_v1";
const FORMAT:&str="dre-relation-warm-start-1";
const PROJECTION:&str="relation_definition_projection.weight";
const HEAD_WEIGHT:&str="denoiser.relation_head.weight";
const HEAD_BIAS:&str="denoiser.relation_head.bias";
const CIRCUIT:&str="denoiser.joint_circuit.relation_projection.weight";
const UNARY:&str="duplicate_fact_detector.unary.weight";
const CHANGED:[&str;5]=[PROJECTION,HEAD_WEIGHT,HEAD_BIAS,CIRCUIT,UNARY];
// Ridge relative to the mean diagonal of AᵀA, so it does not depend on vector scale.
// 530 definitions in 512 channels are nearly square; similar definitions make AᵀA
// ill-conditioned, and an unregularized fit would amplify definition noise.
const RELATIVE_RIDGE:f64=1e-3;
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
    fn new(parent:&Path)->Result<Self,BundleError>{loop{let p=parent.join(format!(".relation-warm-start-{}-{}.tmp",std::process::id(),ParamId::new().val()));match std::fs::create_dir(&p){Ok(())=>return Ok(Self(p)),Err(e)if e.kind()==std::io::ErrorKind::AlreadyExists=>continue,Err(e)=>return Err(io(&p,e))}}}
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
#[cfg(test)]
fn pack<const D:usize>(name:&str,tensor:Tensor<D>,ids:&mut BTreeSet<u64>)->PackedTensor{
    let id=loop{let id=ParamId::new().val();if ids.insert(id){break id;}};
    let shape=tensor.shape();let dtype=tensor.dtype();
    PackedTensor::new(name.into(),dtype,shape,Some(id),tensor.to_data().into_bytes())
}
#[cfg(test)]
fn unpack<const D:usize>(tensor:&PackedTensor,device:&Device)->Result<Tensor<D>,BundleError>{
    let data=TensorData::from_bytes(tensor.to_bytes().map_err(invalid)?,tensor.shape.clone(),tensor.dtype);
    Ok(Tensor::from_data(data,device))
}

#[derive(Clone,Debug)]
struct Matrix{rows:usize,cols:usize,data:Vec<f64>}
impl Matrix{
    fn zeros(rows:usize,cols:usize)->Self{Self{rows,cols,data:vec![0.0;rows*cols]}}
    fn transpose(&self)->Self{
        let mut out=Self::zeros(self.cols,self.rows);
        for i in 0..self.rows{for j in 0..self.cols{out.data[j*self.rows+i]=self.data[i*self.cols+j];}}out
    }
    fn matmul(&self,b:&Self)->Self{
        assert_eq!(self.cols,b.rows);let mut out=Self::zeros(self.rows,b.cols);
        for i in 0..self.rows{for k in 0..self.cols{let a=self.data[i*self.cols+k];
            for j in 0..b.cols{out.data[i*b.cols+j]+=a*b.data[k*b.cols+j];}}}out
    }
    fn stored(mut self)->Result<Self,BundleError>{
        for x in &mut self.data{*x=(*x as f32) as f64;if !x.is_finite(){return Err(invalid("fit exceeds finite f32 storage"));}}Ok(self)
    }
    fn residual(&self,target:&Self)->f64{
        assert_eq!((self.rows,self.cols),(target.rows,target.cols));
        let error=self.data.iter().zip(&target.data).map(|(a,b)|(a-b).powi(2)).sum::<f64>().sqrt();
        let norm=target.data.iter().map(|v|v*v).sum::<f64>().sqrt();
        if norm==0.0{error}else{error/norm}
    }
}

/// Solve (AᵀA + λI)X = AᵀB + λ prior using one in-place Cholesky factor,
/// with λ = relative_ridge × mean diagonal of AᵀA.
/// The definition projection has prior I; all other fits have prior zero.
fn ridge_fit(a:&Matrix,b:&Matrix,relative_ridge:f64,identity_prior:bool)->Result<Matrix,BundleError>{
    if a.rows!=b.rows||a.cols==0||!relative_ridge.is_finite()||relative_ridge<=0.0
        ||identity_prior&&a.cols!=b.cols{return Err(invalid("invalid ridge fit dimensions or relative ridge"));}
    let n=a.cols;let outputs=b.cols;let mut gram=vec![0.0;n*n];let mut rhs=Matrix::zeros(n,outputs);
    for row in 0..a.rows{for i in 0..n{
        let x=a.data[row*n+i];
        for j in 0..=i{gram[i*n+j]+=x*a.data[row*n+j];}
        for j in 0..outputs{rhs.data[i*outputs+j]+=x*b.data[row*outputs+j];}
    }}
    let lambda=relative_ridge*(0..n).map(|i|gram[i*n+i]).sum::<f64>()/n as f64;
    if !lambda.is_finite()||lambda<=0.0{return Err(invalid("definition vectors are all zero"));}
    for i in 0..n{gram[i*n+i]+=lambda;if identity_prior{rhs.data[i*outputs+i]+=lambda;}}
    for i in 0..n{for j in 0..=i{
        let mut sum=gram[i*n+j];for k in 0..j{sum-=gram[i*n+k]*gram[j*n+k];}
        if i==j{
            if !sum.is_finite()||sum<=0.0{return Err(invalid("ridge normal matrix is not positive definite"));}
            gram[i*n+i]=sum.sqrt();
        }else{gram[i*n+j]=sum/gram[j*n+j];}
    }}
    for i in 0..n{for j in 0..outputs{
        let mut sum=rhs.data[i*outputs+j];for k in 0..i{sum-=gram[i*n+k]*rhs.data[k*outputs+j];}
        rhs.data[i*outputs+j]=sum/gram[i*n+i];
    }}
    for i in (0..n).rev(){for j in 0..outputs{
        let mut sum=rhs.data[i*outputs+j];for k in i+1..n{sum-=gram[k*n+i]*rhs.data[k*outputs+j];}
        rhs.data[i*outputs+j]=sum/gram[i*n+i];
    }}
    rhs.stored()
}
fn parameter<'a>(model:&'a Pack,name:&str)->Result<&'a PackedTensor,BundleError>{
    model.tensors.iter().find(|t|t.name==name).ok_or_else(||invalid(format!("missing {name}")))
}
fn host_matrix(model:&Pack,name:&str,rows:usize,cols:usize)->Result<Matrix,BundleError>{
    let t=parameter(model,name)?;
    let expected=if name==HEAD_BIAS{vec![rows]}else{vec![rows,cols]};
    if t.shape.as_slice()!=expected.as_slice()||t.dtype!=DType::F32{return Err(invalid(format!("fixed/source tensor shape or dtype differs: {name}")));}
    let data=TensorData::from_bytes(t.to_bytes().map_err(invalid)?,t.shape.clone(),t.dtype)
        .try_to_vec::<f32>().map_err(|e|invalid(format!("{e:?}")))?;
    if data.iter().any(|v|!v.is_finite()){return Err(invalid(format!("nonfinite fitting input: {name}")));}
    Ok(Matrix{rows,cols,data:data.into_iter().map(f64::from).collect()})
}
fn merge_rows(old:&Matrix,members:&[Vec<usize>])->Matrix{
    let mut out=Matrix::zeros(members.len(),old.cols);
    for (row,indices) in members.iter().enumerate(){for &index in indices{for j in 0..old.cols{
        out.data[row*old.cols+j]+=old.data[index*old.cols+j]/indices.len() as f64;
    }}}out
}
fn canonical_members(old:&[String],canonical:&[String])->Result<Vec<Vec<usize>>,BundleError>{
    let mapping=crate::ontology::native_relations().iter()
        .map(|r|(r.label.as_str(),r.canonical.as_str())).collect::<BTreeMap<_,_>>();
    let indices=canonical.iter().enumerate().map(|(i,id)|(id.as_str(),i)).collect::<BTreeMap<_,_>>();
    if indices.len()!=canonical.len()||old.iter().collect::<BTreeSet<_>>().len()!=old.len(){return Err(invalid("duplicate relation labels"));}
    let mut members=vec![Vec::new();canonical.len()];
    for (i,label) in old.iter().enumerate(){
        let id=if label==crate::config::NO_RELATION{label.as_str()}else{
            mapping.get(label.as_str()).copied().ok_or_else(||invalid(format!("old label lacks audited mapping: {label}")))?
        };
        let &row=indices.get(id).ok_or_else(||invalid(format!("mapped old label absent from current ontology: {id}")))?;
        members[row].push(i);
    }
    if let Some(i)=members.iter().position(Vec::is_empty){return Err(invalid(format!("canonical label has no fixed-relation member: {}",canonical[i])));}
    Ok(members)
}
fn replace_host(model:&mut Pack,name:&str,matrix:Matrix,ids:&mut BTreeSet<u64>)->Result<Value,BundleError>{
    let id=loop{let id=ParamId::new().val();if ids.insert(id){break id;}};
    let shape=if name==HEAD_BIAS{vec![matrix.rows]}else{vec![matrix.rows,matrix.cols]};
    let data=TensorData::new(matrix.data.into_iter().map(|v|v as f32).collect::<Vec<_>>(),shape.clone());
    let new=PackedTensor::new(name.into(),DType::F32,shape.clone(),Some(id),data.into_bytes());
    let (old_id,old_shape)=if let Some(old)=model.tensors.iter_mut().find(|t|t.name==name){
        let info=(old.param_id,Some(old.shape.clone()));*old=new;info
    }else{model.tensors.push(new);(None,None)};
    Ok(json!({"name":name,"source_shape":old_shape,"shape":shape,
        "source_parameter_id":old_id,"parameter_id":id,"has_adam":false}))
}

fn fit_relations(model:&mut Pack,adam:&mut Pack,fixed:&Pack,r:&Matrix,members:&[Vec<usize>],old_labels:usize,relative_ridge:f64)
    ->Result<(Vec<Value>,Value),BundleError>{
    let before=headers(&model.tensors)?;verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&before)?;
    let h=r.cols;
    if r.rows!=members.len()||members.iter().any(Vec::is_empty){return Err(invalid("relation fit inventory differs"));}
    let labels=merge_rows(&host_matrix(fixed,"denoiser.relation_labels",old_labels,h)?,members);
    let projection=ridge_fit(r,&labels,relative_ridge,true)?;
    let fitted=r.matmul(&projection);
    let mut old_head=merge_rows(&host_matrix(fixed,HEAD_WEIGHT,h,old_labels)?.transpose(),members);
    let old_bias=host_matrix(fixed,HEAD_BIAS,old_labels,1)?;
    let mut bias=Matrix::zeros(members.len(),1);
    for (row,indices) in members.iter().enumerate(){
        let max=indices.iter().map(|&i|old_bias.data[i]).fold(f64::NEG_INFINITY,f64::max);
        bias.data[row]=max+indices.iter().map(|&i|(old_bias.data[i]-max).exp()).sum::<f64>().ln();
    }
    let scale=(h as f64).sqrt();
    for x in &mut old_head.data{*x*=scale;}for x in &mut bias.data{*x*=scale;}
    let head_transposed=ridge_fit(&fitted,&old_head,relative_ridge,false)?;
    let head_bias=ridge_fit(&fitted,&bias,relative_ridge,false)?;
    let circuit_shape=&parameter(model,CIRCUIT)?.shape;
    if circuit_shape.len()!=2||circuit_shape[0]!=h{return Err(invalid("current circuit projection shape differs"));}
    let k=circuit_shape[1];
    let table=merge_rows(&host_matrix(fixed,"denoiser.joint_circuit.relation_table",old_labels,k)?,members);
    let circuit=ridge_fit(&fitted,&table,relative_ridge,false)?;
    let unary_shape=&parameter(model,UNARY)?.shape;
    if unary_shape.len()!=2||unary_shape[0]!=4*h{return Err(invalid("current duplicate unary shape differs"));}
    let d=unary_shape[1];
    let mut unary=host_matrix(model,UNARY,4*h,d)?;
    let old_unary=host_matrix(fixed,UNARY,3*h+old_labels,d)?;
    let old_rows=Matrix{rows:old_labels,cols:d,data:old_unary.data[3*h*d..].to_vec()};
    let unary_target=merge_rows(&old_rows,members);
    let unary_fit=ridge_fit(&fitted,&unary_target,relative_ridge,false)?;
    unary.data[3*h*d..].copy_from_slice(&unary_fit.data);
    let residuals=json!({
        (PROJECTION):fitted.residual(&labels),
        (HEAD_WEIGHT):fitted.matmul(&head_transposed).residual(&old_head),
        (HEAD_BIAS):fitted.matmul(&head_bias).residual(&bias),
        (CIRCUIT):fitted.matmul(&circuit).residual(&table),
        (UNARY):fitted.matmul(&unary_fit).residual(&unary_target)
    });
    let removed=CHANGED.iter().filter_map(|name|before.get(*name).map(|(_,_,id)|*id)).collect::<BTreeSet<_>>();
    let mut ids:BTreeSet<u64>=before.values().map(|(_,_,id)|*id).collect();
    // Exclude preserved fixed-checkpoint IDs too, so new identities cannot alias either input.
    ids.extend(headers(&fixed.tensors)?.values().map(|(_,_,id)|*id));
    let mut replacements=Vec::new();
    for (name,value) in [(PROJECTION,projection),(HEAD_WEIGHT,head_transposed.transpose()),
        (HEAD_BIAS,head_bias),(CIRCUIT,circuit),(UNARY,unary)]{
        replacements.push(replace_host(model,name,value,&mut ids)?);
    }
    adam.metadata.retain(|id,_|id.parse::<u64>().is_ok_and(|id|!removed.contains(&id)));
    adam.scalars.retain(|key,_|key.split('.').next().and_then(|id|id.parse::<u64>().ok()).is_some_and(|id|!removed.contains(&id)));
    adam.tensors.retain(|t|t.param_id.is_some_and(|id|!removed.contains(&id)));
    verify_adam(&adam.metadata,&adam.scalars,&adam.tensors,&headers(&model.tensors)?)?;
    Ok((replacements,residuals))
}

/// Fit preserved fixed-label relation functions onto the current encoder without changing
/// unrelated current weights or training state. Both input bundles remain immutable.
pub fn migrate_relation_warm_start(source:&Path,fixed_relations:&Path,target:&Path)->Result<BundleManifest,BundleError>{
    if !cfg!(feature="cuda")||std::env::var("BURN_DEVICE").as_deref()!=Ok("cuda"){
        return Err(invalid("relation warm start requires the cuda feature and BURN_DEVICE=cuda"));
    }
    if target.symlink_metadata().is_ok(){return Err(invalid("conversion output must be a new directory"));}
    let original=closed_bundle(source)?;let fixed_manifest=closed_bundle(fixed_relations)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let fixed_hash=checksum(&fixed_relations.join(MANIFEST_FILE))?;
    let parent=target.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let resolved_parent=std::fs::canonicalize(parent).map_err(|e|io(parent,e))?;
    for input in [source,fixed_relations]{
        if resolved_parent.starts_with(std::fs::canonicalize(input).map_err(|e|io(input,e))?){
            return Err(invalid("output must be outside both preserved input bundles"));
        }
    }
    if original.files.iter().any(|f|f.file==CONVERSION_FILE)||original.ablation_switches.contains_key("relation_warm_start_conversion"){
        return Err(invalid("source already contains a relation warm start conversion"));
    }
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=SOURCE_MODEL||value["learned_output_policy"]!=SOURCE_POLICY
        ||original.phase!=2||original.relation_prior!="uniform"{return Err(invalid("expected current semantic v5/v8 source bundle"));}
    let fixed_value=read_json(&fixed_relations.join(CONFIG_FILE))?;
    if fixed_value["model"]!=FIXED_MODEL||fixed_manifest.ablation_switches.get("model").map(String::as_str)!=Some(FIXED_MODEL){
        return Err(invalid("expected preserved fixed-relation v1 bundle"));
    }
    let old_labels:Vec<String>=serde_json::from_value(fixed_value["ontology"]["labels"].clone()).map_err(invalid)?;
    if old_labels.len()!=942{return Err(invalid("fixed-relation bundle must have 942 labels"));}
    value["model"]=crate::config::TRIPLET_MODEL.into();
    value["learned_output_policy"]=crate::config::LEARNED_OUTPUT_POLICY.into();
    let config=crate::config::RelationExtractorConfig::from_bundle_value(value.clone()).map_err(BundleError::Config)?;
    config.validate().map_err(invalid)?;
    if config.ontology.labels.len()!=530||config.denoiser.hidden!=512{return Err(invalid("expected 530 canonical labels and hidden width 512"));}
    for(key,mut expected)in ablation_switches(&config){
        if key=="model"{expected=SOURCE_MODEL.into();}if key=="learned_output_policy"{expected=SOURCE_POLICY.into();}
        if original.ablation_switches.get(&key)!=Some(&expected){return Err(invalid(format!("source manifest/config policy differs: {key}")));}
    }
    let (_,tokenizer)=load_bundle_tokenizer(source,&config,&original)?;
    let members=canonical_members(&old_labels,&config.ontology.labels)?;
    let state=read_resume(source)?;
    if state.next_step!=original.optimizer_steps||state.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder){
        return Err(invalid("source resume/manifest clock or freeze state differs"));
    }
    if !state.loader.is_null()&&state.loader["labels"]!=serde_json::to_value(&config.ontology.labels).map_err(invalid)?{
        return Err(invalid("saved loader relation labels differ from source ontology"));
    }
    let mut model=Pack::read(&source.join(WEIGHTS_FILE))?;let mut adam=Pack::read(&source.join(OPTIMIZER_FILE))?;
    let fixed=Pack::read(&fixed_relations.join(WEIGHTS_FILE))?;
    let before=headers(&model.tensors)?;headers(&fixed.tensors)?;
    let device=dre_core::gpu_device();let mut initialized=config.init(&device).map_err(invalid)?;
    let expected:BTreeMap<_,_>=dre_encoder::parameter_shapes(&initialized).into_iter().map(|s|(s.path,s.shape)).collect();
    let mut source_shapes=expected.clone();source_shapes.remove(PROJECTION);source_shapes.remove(HEAD_BIAS);
    let matches=|inventory:&Headers,shapes:&BTreeMap<String,Vec<usize>>|
        inventory.len()==shapes.len()&&inventory.iter().all(|(name,(shape,dtype,_))|
            shapes.get(name).is_some_and(|s|s.as_slice()==shape.as_slice())&&*dtype==DType::F32);
    if !matches(&before,&source_shapes){return Err(invalid("source tensor inventory differs from current semantic v5"));}
    let loaded=initialized.load_from(&mut BurnpackStore::from_file(source.join(WEIGHTS_FILE)).allow_partial(true))
        .map_err(|e|BundleError::Weights(format!("{e:?}")))?;
    let missing=loaded.missing.iter().map(|(name,_)|name.as_str()).collect::<BTreeSet<_>>();
    if !loaded.errors.is_empty()||!loaded.skipped.is_empty()||!loaded.unused.is_empty()
        ||missing!=BTreeSet::from([PROJECTION,HEAD_BIAS]){return Err(BundleError::Weights(format!("{loaded}")));}
    // Fresh model projection is identity, so this is the exact pre-projection definition
    // encoding from the current source encoder, with no separate encoder implementation.
    let encoded=initialized.encode_relations(&tokenizer,&config.ontology.relations,&device).map_err(invalid)?;
    let [rows,cols]=encoded.dims();
    let values=encoded.to_data().try_to_vec::<f32>().map_err(|e|invalid(format!("{e:?}")))?;
    if values.iter().any(|v|!v.is_finite()){return Err(invalid("nonfinite current definition encoding"));}
    let r=Matrix{rows,cols,data:values.into_iter().map(f64::from).collect()};
    drop(initialized);
    let source_parameters:usize=before.values().map(|(s,_,_)|s.iter().product::<usize>()).sum();
    let (replacements,residuals)=fit_relations(&mut model,&mut adam,&fixed,&r,&members,old_labels.len(),RELATIVE_RIDGE)?;
    let after=headers(&model.tensors)?;
    if !matches(&after,&expected){return Err(invalid("converted tensor inventory differs from semantic v6"));}
    let target_parameters:usize=after.values().map(|(s,_,_)|s.iter().product::<usize>()).sum();
    let temporary=TemporaryBundle::new(parent)?;
    copy_unchanged_files(source,&temporary.0,&original)?;
    write_json(&temporary.0.join(CONFIG_FILE),&value)?;
    model.write(&temporary.0.join(WEIGHTS_FILE))?;adam.write(&temporary.0.join(OPTIMIZER_FILE))?;
    let mapping=config.ontology.labels.iter().zip(&members).map(|(id,indices)|
        json!({"canonical":id,"members":indices.iter().map(|&i|&old_labels[i]).collect::<Vec<_>>()})).collect::<Vec<_>>();
    write_json(&temporary.0.join(CONVERSION_FILE),&json!({
        "format":FORMAT,"source_model":SOURCE_MODEL,"source_learned_output_policy":SOURCE_POLICY,
        "fixed_relations_model":FIXED_MODEL,"source_manifest_sha256":source_hash,
        "fixed_relations_manifest_sha256":fixed_hash,"source_files":original.files,"fixed_relations_files":fixed_manifest.files,
        "optimizer_steps":original.optimizer_steps,"relative_ridge":RELATIVE_RIDGE,"solver":"f64 normal equations with Cholesky; ridge = relative_ridge × mean diagonal of AᵀA; projection prior identity, other priors zero",
        "relative_residuals":residuals,"zero_target_residual":"absolute norm when target norm is zero",
        "mapping_source":"data/ontology_constraints/canonical_relations.json native_labels via ontology::native_relations; NO_RELATION maps to itself",
        "canonical_members":mapping,"source_parameters":source_parameters,"target_parameters":target_parameters,
        "replaced_parameters":replacements.iter().filter(|p|!p["source_parameter_id"].is_null()).collect::<Vec<_>>(),
        "new_parameters":replacements.iter().filter(|p|p["source_parameter_id"].is_null()).collect::<Vec<_>>(),
        "preservation":"unaffected current payloads/IDs, all retained Adam moments/scalars/local clocks exact; resume.json copied byte-for-byte; candidate selection policy unchanged"
    }))?;
    let mut manifest=original.clone();manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("relation_warm_start_conversion".into(),FORMAT.into());
    for file in &mut manifest.files{
        if matches!(file.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE){file.sha256=checksum(&temporary.0.join(&file.file))?;}
    }
    manifest.files.push(FileChecksum{file:CONVERSION_FILE.into(),sha256:checksum(&temporary.0.join(CONVERSION_FILE))?});
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    if closed_bundle(source)?!=original||checksum(&source.join(MANIFEST_FILE))?!=source_hash
        ||closed_bundle(fixed_relations)?!=fixed_manifest||checksum(&fixed_relations.join(MANIFEST_FILE))?!=fixed_hash{
        return Err(invalid("input bundle changed during relation warm start"));
    }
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

    #[test]
    fn audited_mapping_covers_every_fixed_label_and_rejects_missing_canonical_members(){
        let mut old=vec![crate::config::NO_RELATION.to_owned()];
        old.extend(crate::ontology::native_relations().iter().map(|r|r.label.clone()));
        let ontology=crate::ontology::from_native_labels(old.clone()).unwrap();
        let members=canonical_members(&old,&ontology.labels).unwrap();
        assert_eq!(old.len(),942);assert_eq!(members.len(),530);
        assert_eq!(members.iter().map(Vec::len).sum::<usize>(),942);
        assert!(members.iter().all(|m|!m.is_empty()));
        let mut missing=ontology.labels.clone();missing.push("unknown:canonical".into());
        assert!(canonical_members(&old,&missing).is_err());
        let mut unknown=old.clone();unknown[1]="unknown:native".into();
        assert!(canonical_members(&unknown,&ontology.labels).is_err());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Controlled CUDA relation fit and exact retained-state preservation; requires DRE_TEST_GPU=1"]
    fn relation_warm_start_reproduces_fixed_relation_function_and_retained_state_gpu(){
        use rand::{Rng,SeedableRng};
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        assert_eq!(std::env::var("BURN_DEVICE").as_deref(),Ok("cuda"));
        let device=dre_core::gpu_device();
        let (h,n,old_n,k,d)=(4,3,5,2,3);let mut ids=BTreeSet::new();
        let values=|rows:usize,cols:usize,offset:f64|->Tensor<2>{((Tensor::<1,Int>::arange(0..(rows*cols) as i64,&device)
            .float()+offset).sin()*0.3).reshape([rows,cols])};
        let mut model=Pack{tensors:vec![
            pack(HEAD_WEIGHT,values(h,h,0.1),&mut ids),
            pack(CIRCUIT,values(h,k,0.2),&mut ids),
            pack(UNARY,values(4*h,d,0.3),&mut ids),
            pack("encoder.retained.weight",values(h,h,0.4),&mut ids),
            pack("denoiser.retained.bias",Tensor::<1>::full([h],-0.2,&device),&mut ids),
        ],metadata:BTreeMap::from([("retained_metadata".into(),"exact".into())]),
            scalars:BTreeMap::from([("retained_scalar".into(),Scalar::from(u64::MAX))])};
        let fixed=Pack{tensors:vec![
            pack("denoiser.relation_labels",Tensor::<2>::from_data(TensorData::new(vec![
                0.3f32,0.01,0.0,0.02,
                0.0,0.4,0.01,0.03, 0.0,0.4,0.01,0.03,
                0.01,0.0,0.5,0.04, 0.01,0.0,0.5,0.04,
            ],[old_n,h]),&device),&mut ids),
            pack(HEAD_WEIGHT,values(h,old_n,0.6),&mut ids),
            pack(HEAD_BIAS,Tensor::<1,Int>::arange(0..old_n as i64,&device).float()*0.1-0.2,&mut ids),
            pack("denoiser.joint_circuit.relation_table",values(old_n,k,0.7),&mut ids),
            pack(UNARY,values(3*h+old_n,d,0.8),&mut ids),
        ],metadata:BTreeMap::new(),scalars:BTreeMap::new()};
        let fixed_before=snapshot(&fixed.tensors);
        let mut adam=with_adam(&model);let before=snapshot(&model.tensors);
        let mut expected_adam=snapshot(&adam.tensors);
        let mut expected_metadata=adam.metadata.clone();let mut expected_scalars=adam.scalars.clone();
        let r=Matrix{rows:n,cols:h,data:vec![0.2,0.0,0.0,0.03,0.0,0.2,0.0,-0.02,0.0,0.0,0.2,0.01]};
        let members=vec![vec![0],vec![1,2],vec![3,4]];
        // Near-zero ridge: the exact-fit fixture proves function reproduction, not the production regularization.
        let (replaced,residuals)=fit_relations(&mut model,&mut adam,&fixed,&r,&members,old_n,1e-12).unwrap();
        assert_eq!(replaced.len(),5);assert_eq!(model.tensors.len(),before.len()+2);
        for name in CHANGED{
            let new_id=parameter(&model,name).param_id.unwrap();
            assert!(!ids.contains(&new_id),"fresh ID for {name}");
            assert!(!adam.metadata.contains_key(&new_id.to_string()));
            assert!(residuals[name].as_f64().unwrap()<1e-5,"small residual for {name}");
            if let Some(old)=before.get(name){
                let old_id=old.2.unwrap();expected_metadata.remove(&old_id.to_string());
                for suffix in ["__rank","momentum.time"]{expected_scalars.remove(&format!("{old_id}.{suffix}"));}
                for field in ["moment_1","moment_2"]{expected_adam.remove(&format!("{old_id}.momentum.{field}"));}
            }
        }
        let after=snapshot(&model.tensors);
        for (name,old) in &before{
            if !CHANGED.contains(&name.as_str()){assert_eq!(after.get(name),Some(old),"retained tensor {name}");}
        }
        assert_eq!(&after[UNARY].3[..3*h*d*4],&before[UNARY].3[..3*h*d*4],"current nonrelation unary rows are byte exact");
        assert_eq!(model.metadata["retained_metadata"],"exact");
        assert_eq!(model.scalars["retained_scalar"],Scalar::from(u64::MAX));
        assert_eq!(snapshot(&adam.tensors),expected_adam);
        assert_eq!(adam.metadata,expected_metadata);assert_eq!(adam.scalars,expected_scalars);
        assert_eq!(snapshot(&fixed.tensors),fixed_before);
        let tensor=|m:Matrix|Tensor::<2>::from_data(TensorData::new(
            m.data.into_iter().map(|v|v as f32).collect::<Vec<_>>(),[m.rows,m.cols]),&device);
        let close=|name:&str,a:Tensor<2>,b:Tensor<2>|{
            let error=(a-b).abs().max().into_scalar::<f32>();
            assert!(error<2e-5,"{name}: maximum error {error}");
        };
        let projected=tensor(r).matmul(unpack::<2>(parameter(&model,PROJECTION),&device).unwrap());
        close("projected relation rows",projected.clone(),
            tensor(merge_rows(&host_matrix(&fixed,"denoiser.relation_labels",old_n,h).unwrap(),&members)));
        let mut rng=rand::rngs::StdRng::seed_from_u64(891);
        let context=Tensor::<2>::from_data(TensorData::new((0..7*h)
            .map(|_|rng.random_range(-1.0f32..1.0)).collect::<Vec<_>>(),[7,h]),&device);
        let old_head=merge_rows(&host_matrix(&fixed,HEAD_WEIGHT,h,old_n).unwrap().transpose(),&members).transpose();
        let old_bias=host_matrix(&fixed,HEAD_BIAS,old_n,1).unwrap();
        let biases=members.iter().map(|indices|{
            let max=indices.iter().map(|&i|old_bias.data[i]).fold(f64::NEG_INFINITY,f64::max);
            (max+indices.iter().map(|&i|(old_bias.data[i]-max).exp()).sum::<f64>().ln()) as f32
        }).collect::<Vec<_>>();
        let old_logits=context.clone().matmul(tensor(old_head))
            +Tensor::<2>::from_data(TensorData::new(biases,[1,n]),&device);
        let new_logits=(context.matmul(unpack::<2>(parameter(&model,HEAD_WEIGHT),&device).unwrap())
            +unpack::<1>(parameter(&model,HEAD_BIAS),&device).unwrap().unsqueeze_dim::<2>(0))
            .matmul(projected.clone().transpose())/(h as f32).sqrt();
        close("old merged relation logits",new_logits,old_logits);
        close("circuit relation log weights",projected.clone().matmul(unpack::<2>(parameter(&model,CIRCUIT),&device).unwrap()),
            tensor(merge_rows(&host_matrix(&fixed,"denoiser.joint_circuit.relation_table",old_n,k).unwrap(),&members)));
        let old_unary=host_matrix(&fixed,UNARY,3*h+old_n,d).unwrap();
        let target=merge_rows(&Matrix{rows:old_n,cols:d,data:old_unary.data[3*h*d..].to_vec()},&members);
        close("duplicate unary relation contribution",projected.matmul(
            unpack::<2>(parameter(&model,UNARY),&device).unwrap().slice([3*h..4*h,0..d])),tensor(target));
        let source=TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let target=TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let resume=b"{\"rng_seed\":18446744073709551557,\"loader\":{\"cursor\":9007199254740993},\"best_f1\":0.2008,\"latest_f1\":0.0281,\"schedule\":[999,200000],\"freeze_encoder\":false}\n";
        std::fs::write(source.0.join(RESUME_FILE),resume).unwrap();
        let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:999,
            relation_prior:"uniform".into(),ablation_switches:BTreeMap::new(),
            files:vec![FileChecksum{file:RESUME_FILE.into(),sha256:checksum(&source.0.join(RESUME_FILE)).unwrap()}]};
        copy_unchanged_files(&source.0,&target.0,&manifest).unwrap();
        assert_eq!(std::fs::read(target.0.join(RESUME_FILE)).unwrap(),resume);
        assert_eq!(std::fs::read(source.0.join(RESUME_FILE)).unwrap(),resume);
        let expected_model=snapshot(&model.tensors);
        model.write(&target.0.join(WEIGHTS_FILE)).unwrap();adam.write(&target.0.join(OPTIMIZER_FILE)).unwrap();
        let restored=Pack::read(&target.0.join(WEIGHTS_FILE)).unwrap();
        assert_eq!(snapshot(&restored.tensors),expected_model);
        assert_eq!(restored.metadata["retained_metadata"],"exact");
        assert_eq!(restored.scalars["retained_scalar"],Scalar::from(u64::MAX));
        let restored=Pack::read(&target.0.join(OPTIMIZER_FILE)).unwrap();
        assert_eq!(snapshot(&restored.tensors),expected_adam);
        assert_eq!(restored.metadata,expected_metadata);assert_eq!(restored.scalars,expected_scalars);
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
