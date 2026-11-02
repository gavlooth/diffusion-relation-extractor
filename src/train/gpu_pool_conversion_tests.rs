use super::*;
use serde_json::json;
use super::super::checkpoint_bundle::{BUNDLE_FORMAT, TOKENIZER_CONFIG_FILE, TokenizerFiles};
use super::super::production_checkpoint::{ResumeState, RESUME_FILE};
use super::super::production_packing::{MicrobatchLimits, PACKING_POLICY};
struct Root(std::path::PathBuf);
impl Root {
    fn new()->Self {
        let path=std::env::temp_dir().join(format!("dre-final-scorer-conversion-{}",burn::module::ParamId::new().val()));
        std::fs::create_dir(&path).unwrap();Self(path)
    }
}
impl Drop for Root {fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
fn snapshot(dir:&Path)->BTreeMap<String,Vec<u8>> {
    std::fs::read_dir(dir).unwrap().map(|entry|{let entry=entry.unwrap();(entry.file_name().into_string().unwrap(),std::fs::read(entry.path()).unwrap())}).collect()
}
fn tensor(name:&str,shape:Vec<usize>,id:u64,offset:f32)->PackedTensor {
    let size:usize=shape.iter().product();
    PackedTensor::new(name.into(),DType::F32,Shape::from(shape),Some(id),Bytes::from_elems((0..size).map(|index|offset+index as f32).collect::<Vec<_>>()))
}
fn refresh(dir:&Path,name:&str) {
    let mut manifest:BundleManifest=serde_json::from_value(read_value(&dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    manifest.files.iter_mut().find(|entry|entry.file==name).unwrap().sha256=checksum(&dir.join(name)).unwrap();
    write_json(&dir.join(MANIFEST_FILE),&manifest).unwrap();
}
// Real Burnpack records only. No model/device/backend is initialized or executed.
fn fixture(root:&Path)->std::path::PathBuf {
    let dir=root.join("latest");std::fs::create_dir(&dir).unwrap();
    let (tokenizer,_)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new(tokenizer.model_file_name(),tokenizer.config.model_sha256.clone(),tokenizer.config.vocab_size),crate::OntologyConfig::synthetic());
    config.train.freeze_encoder=false;
    let mut value=serde_json::to_value(&config).unwrap();value["learned_output_policy"]=SOURCE_OUTPUT_POLICY.into();
    value["train"]["joint_weighting_policy"]=SOURCE_OBJECTIVE_POLICY.into();
    write_json(&dir.join(CONFIG_FILE),&value).unwrap();
    let tokenizer_config=dre_text::TokenizerConfig{model_file:tokenizer.model_file_name(),..tokenizer.config.clone()};
    std::fs::write(dir.join(TOKENIZER_CONFIG_FILE),tokenizer_config.to_json()).unwrap();std::fs::write(dir.join(tokenizer.model_file_name()),&tokenizer.model_bytes).unwrap();
    let h=config.denoiser.hidden;let id=u64::MAX-7;
    let tensors=vec![
        tensor("denoiser.tuple_input.weight",vec![5*h+9,h],id,0.125),
        tensor("denoiser.tuple_input.bias",vec![h],id-1,0.25),
        tensor(RETIRED[0],vec![h,h],id-2,0.5),tensor(RETIRED[1],vec![h],id-3,0.75),tensor(RETIRED[2],vec![1],id-4,1.0),
        tensor(FEEDBACK_WEIGHT,vec![32,10],id-5,1.25),tensor(FEEDBACK_BIAS,vec![10],id-6,1.5),
    ];
    let mut moments=Vec::new();let mut metadata=BTreeMap::new();let mut scalars=BTreeMap::new();
    for parameter in &tensors {
        let id=parameter.param_id.unwrap();metadata.insert(id.to_string(),parameter.name.clone());
        scalars.insert(format!("{id}.__rank"),parameter.shape.len().into());scalars.insert(format!("{id}.momentum.time"),703usize.into());
        for (field,offset) in [("moment_1",10.0),("moment_2",20.0)] {
            moments.push(tensor(&format!("{id}.momentum.{field}"),parameter.shape.to_vec(),id,offset));
        }
    }
    write_pack(&dir.join(WEIGHTS_FILE),tensors,&BTreeMap::from([("fixture".into(),"kept".into())]),&BTreeMap::new()).unwrap();
    write_pack(&dir.join(OPTIMIZER_FILE),moments,&metadata,&scalars).unwrap();
    let state=ResumeState{version:1,next_step:703,total_steps:10000,elapsed_seconds:1234.1234567890124,
        consumed_tokens:9_007_199_254_740_997,rng_seed:u64::MAX-123,accumulation:1,batch_documents:1,batch_tokens:0,
        packing:MicrobatchLimits{row_tokens:256,row_slots:256,max_padded_tokens:256,max_padded_slots:256,length_bucket:32,max_document_tokens:512},packing_policy:PACKING_POLICY.into(),
        best_f1:Some(0.25),latest_f1:Some(0.125),loader:json!({"rng":u64::MAX-41,"next_sequence":9_007_199_254_740_997u64}),validation_identity:"native-fixed".into(),validation_per_shard:2,
        recorded_options:json!({"seed":u64::MAX-123,"freeze_encoder":false,"training_tokens":9_007_199_254_740_997u64}),tensor_transfer:Some(json!({"source_param_id":u64::MAX-1})),
        nonfinite_gradient_retries:1,nonfinite_gradient_failures:0,failed_batch:None};
    write_json(&dir.join(RESUME_FILE),&state).unwrap();
    let mut switches=ablation_switches(&config);switches.insert("learned_output_policy".into(),SOURCE_OUTPUT_POLICY.into());
    switches.insert("feedback_policy".into(),SOURCE_FEEDBACK_POLICY.into());switches.insert("joint_weighting_policy".into(),serde_json::to_string(SOURCE_OBJECTIVE_POLICY).unwrap());
    switches.insert("candidate_selection_policy".into(),SOURCE_SELECTION_POLICY.into());switches.insert("selection_local_attention_policy".into(),LOCAL_ATTENTION_POLICY.into());
    let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:703,relation_prior:"uniform".into(),ablation_switches:switches,
        files:std::fs::read_dir(&dir).unwrap().map(|entry|{let entry=entry.unwrap();FileChecksum{file:entry.file_name().into_string().unwrap(),sha256:checksum(&entry.path()).unwrap()}}).collect()};
    write_json(&dir.join(MANIFEST_FILE),&manifest).unwrap();dir
}
#[test]
fn final_scorer_conversion_preserves_ids_payloads_adam_clocks_and_resume_without_backend() {
    let root=Root::new();let source=fixture(&root.0);let before=snapshot(&source);let target=root.0.join("final-scorer");
    assert!(RelationExtractorConfig::from_bundle_value(read_value(&source.join(CONFIG_FILE)).unwrap()).is_err());
    let manifest=migrate_triplet_gpu_pool(&source,&target).unwrap();assert_eq!(snapshot(&source),before);
    for (name,bytes) in &before {if !matches!(name.as_str(),CONFIG_FILE|MANIFEST_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) {assert_eq!(std::fs::read(target.join(name)).unwrap(),*bytes,"{name}");}}
    let conversion:Conversion=serde_json::from_value(read_value(&target.join(CONVERSION_FILE)).unwrap()).unwrap();
    let hidden=converted_config(read_value(&source.join(CONFIG_FILE)).unwrap()).unwrap().denoiser.hidden;
    verify_conversion_packs(&source,&target,&conversion,hidden).unwrap();
    assert_eq!(conversion.removed_parameters.len(),3);assert_eq!(conversion.sliced_parameters.len(),2);
    assert!(conversion.removed_parameters.iter().all(|change|change.new_shape.is_empty()&&change.optimizer_moments.len()==2));
    assert!(conversion.sliced_parameters.iter().all(|change|change.optimizer_moments.len()==2));
    let model=Pack::read(&target.join(WEIGHTS_FILE)).unwrap();assert_eq!(model.tensors.len(),4);
    assert!(model.tensors.iter().all(|tensor|!RETIRED.contains(&tensor.name.as_str())));
    let weight=model.tensors.iter().find(|tensor|tensor.name==FEEDBACK_WEIGHT).unwrap();assert_eq!(weight.shape.as_slice(),[32,9]);
    let bytes=weight.to_bytes().unwrap();let values:Vec<_>=bytes.chunks_exact(4).map(|value|f32::from_ne_bytes(value.try_into().unwrap())).collect();
    for row in 0..32 {for column in 0..9 {assert_eq!(values[row*9+column],1.25+(row*10+column) as f32);}}
    let optimizer=Pack::read(&target.join(OPTIMIZER_FILE)).unwrap();assert_eq!(optimizer.metadata.len(),4);
    for change in &conversion.removed_parameters {assert!(!optimizer.metadata.contains_key(&change.parameter_id.to_string()));}
    for id in optimizer.metadata.keys() {assert_eq!(usize::try_from(optimizer.scalars[&format!("{id}.momentum.time")]).unwrap(),703);}
    let mut old=read_value(&source.join(CONFIG_FILE)).unwrap();old["learned_output_policy"]=LEARNED_OUTPUT_POLICY.into();old["train"]["joint_weighting_policy"]=JOINT_WEIGHTING_POLICY.into();
    assert_eq!(old,read_value(&target.join(CONFIG_FILE)).unwrap());assert_eq!(manifest.ablation_switches["feedback_policy"],FEEDBACK_POLICY);
    assert_eq!(manifest.ablation_switches["candidate_selection_policy"],SOURCE_SELECTION_POLICY);
    let state=read_resume(&target).unwrap();assert_eq!(state.rng_seed,u64::MAX-123);assert_eq!(state.loader["rng"].as_u64(),Some(u64::MAX-41));
    assert_eq!(state.best_f1,Some(0.25));assert_eq!(state.next_step,703);
    assert!(migrate_triplet_gpu_pool(&source,&target).is_err());assert!(migrate_triplet_gpu_pool(&target,&root.0.join("again")).is_err());
}
#[test]
fn final_scorer_config_conversion_is_closed_to_gpu_pool_v3_identity() {
    let root=Root::new();let source=fixture(&root.0);let value=read_value(&source.join(CONFIG_FILE)).unwrap();assert!(converted_config(value.clone()).is_ok());
    for (key,replacement) in [("model",json!("other")),("learned_output_policy",json!(LEARNED_OUTPUT_POLICY)),("local_attention_radius",json!(128))] {
        let mut bad=value.clone();bad[key]=replacement;assert!(converted_config(bad).is_err());
    }
    let mut bad=value.clone();bad["train"]["joint_weighting_policy"]=JOINT_WEIGHTING_POLICY.into();assert!(converted_config(bad).is_err());
    let mut bad=value;bad["sampling_mode"]=json!("legacy_exact");assert!(converted_config(bad).is_err());
}
#[test]
fn final_scorer_activation_requires_matching_independent_backup_and_retains_it() {
    let root=Root::new();let latest=fixture(&root.0);let before=snapshot(&latest);let backup=root.0.join("backup");std::fs::create_dir(&backup).unwrap();
    for (name,bytes) in &before {std::fs::write(backup.join(name),bytes).unwrap();}
    let target=root.0.join("converted");migrate_triplet_gpu_pool(&latest,&target).unwrap();assert!(activate_gpu_pool_bundle(&target,&latest,&latest).is_err());
    assert_eq!(snapshot(&latest),before);assert_eq!(snapshot(&backup),before);activate_gpu_pool_bundle(&target,&latest,&backup).unwrap();
    assert!(!target.exists());assert_eq!(snapshot(&backup),before);assert_eq!(read_value(&latest.join(CONFIG_FILE)).unwrap()["learned_output_policy"],LEARNED_OUTPUT_POLICY);
    assert_eq!(std::fs::read(latest.join(RESUME_FILE)).unwrap(),before[RESUME_FILE]);
}
#[test]
fn final_scorer_migration_rejects_untracked_symlink_corruption_and_policy_drift() {
    let root=Root::new();let source=fixture(&root.0);let target=root.0.join("rejected");
    std::fs::write(source.join("untracked"),b"x").unwrap();assert!(migrate_triplet_gpu_pool(&source,&target).is_err());std::fs::remove_file(source.join("untracked")).unwrap();
    std::os::unix::fs::symlink(source.join(CONFIG_FILE),source.join("link")).unwrap();assert!(migrate_triplet_gpu_pool(&source,&target).is_err());std::fs::remove_file(source.join("link")).unwrap();
    let mut manifest=verified_closed_bundle(&source).unwrap();manifest.ablation_switches.insert("feedback_policy".into(),"unknown".into());write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    assert!(migrate_triplet_gpu_pool(&source,&target).is_err());assert!(!target.exists());
    manifest.ablation_switches.insert("feedback_policy".into(),SOURCE_FEEDBACK_POLICY.into());write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    std::fs::write(source.join(OPTIMIZER_FILE),b"corrupt").unwrap();assert!(migrate_triplet_gpu_pool(&source,&target).is_err());assert!(!target.exists());
}
#[test]
fn final_scorer_migration_keeps_absent_adam_state_lazy() {
    let root=Root::new();let source=fixture(&root.0);let target=root.0.join("lazy");Writer::new(Vec::new()).write_to_file(source.join(OPTIMIZER_FILE)).unwrap();refresh(&source,OPTIMIZER_FILE);
    migrate_triplet_gpu_pool(&source,&target).unwrap();let conversion:Conversion=serde_json::from_value(read_value(&target.join(CONVERSION_FILE)).unwrap()).unwrap();
    assert!(conversion.removed_parameters.iter().chain(&conversion.sliced_parameters).all(|change|change.optimizer_moments.is_empty()));
    let optimizer=Pack::read(&target.join(OPTIMIZER_FILE)).unwrap();assert!(optimizer.metadata.is_empty()&&optimizer.scalars.is_empty()&&optimizer.tensors.is_empty());
}
#[test]
fn final_scorer_activation_rejects_modified_retained_coordinate_without_mutating_original() {
    let root=Root::new();let latest=fixture(&root.0);let original=snapshot(&latest);let backup=root.0.join("backup");std::fs::create_dir(&backup).unwrap();
    for (name,bytes) in &original {std::fs::write(backup.join(name),bytes).unwrap();}
    let converted=root.0.join("converted");migrate_triplet_gpu_pool(&latest,&converted).unwrap();let mut pack=Pack::read(&converted.join(WEIGHTS_FILE)).unwrap();
    let index=pack.tensors.iter().position(|tensor|tensor.name==FEEDBACK_WEIGHT).unwrap();let old=&pack.tensors[index];let mut bytes=old.to_bytes().unwrap().to_vec();bytes[..4].copy_from_slice(&(-1.0f32).to_ne_bytes());
    pack.tensors[index]=PackedTensor::new(old.name.clone(),old.dtype,old.shape.clone(),old.param_id,Bytes::from_elems(bytes));pack.write(&converted.join(WEIGHTS_FILE)).unwrap();refresh(&converted,WEIGHTS_FILE);
    assert!(activate_gpu_pool_bundle(&converted,&latest,&backup).is_err());assert_eq!(snapshot(&latest),original);assert_eq!(snapshot(&backup),original);
}
