use super::*;
use serde_json::json;
use super::super::checkpoint_bundle::{BUNDLE_FORMAT, WEIGHTS_FILE, TOKENIZER_CONFIG_FILE, TokenizerFiles};
use super::super::production_checkpoint::{ResumeState, OPTIMIZER_FILE, RESUME_FILE};
use super::super::production_packing::{MicrobatchLimits, PACKING_POLICY};
struct Root(std::path::PathBuf);
impl Root {
    fn new() -> Self {
        let path=std::env::temp_dir().join(format!("dre-gpu-pool-conversion-{}",burn::module::ParamId::new().val()));
        std::fs::create_dir(&path).unwrap();Self(path)
    }
}
impl Drop for Root { fn drop(&mut self) { let _=std::fs::remove_dir_all(&self.0); } }
fn write_manifest(dir:&Path,manifest:&BundleManifest) { write_json(&dir.join(MANIFEST_FILE),manifest).unwrap(); }
fn snapshot(dir:&Path)->std::collections::BTreeMap<String,Vec<u8>> {
    std::fs::read_dir(dir).unwrap().map(|entry| {
        let entry=entry.unwrap();(entry.file_name().into_string().unwrap(),std::fs::read(entry.path()).unwrap())
    }).collect()
}
// File-policy tests use actual Burnpack tensor/moment records without a backend.
// Model execution and gradients belong to the ignored real CUDA smoke, not here.
fn fixture(root:&Path)->std::path::PathBuf {
    let dir=root.join("latest");std::fs::create_dir(&dir).unwrap();
    let (tokenizer,_)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new(tokenizer.model_file_name(),
        tokenizer.config.model_sha256.clone(),tokenizer.config.vocab_size),crate::OntologyConfig::synthetic());
    config.train.freeze_encoder=false;
    let mut value=serde_json::to_value(&config).unwrap();value["learned_output_policy"]=SOURCE_OUTPUT_POLICY.into();
    write_json(&dir.join(CONFIG_FILE),&value).unwrap();
    let tokenizer_config=dre_text::TokenizerConfig{model_file:tokenizer.model_file_name(),..tokenizer.config.clone()};
    std::fs::write(dir.join(TOKENIZER_CONFIG_FILE),tokenizer_config.to_json()).unwrap();
    std::fs::write(dir.join(tokenizer.model_file_name()),&tokenizer.model_bytes).unwrap();
    let hidden=config.denoiser.hidden;let width=5*hidden+8;let id=u64::MAX-7;
    let weight=PackedTensor::new(TUPLE_WEIGHT.into(),DType::F32,Shape::new([width,hidden]),Some(id),Bytes::from_elems(vec![0.125f32;width*hidden]));
    let bias=PackedTensor::new("denoiser.tuple_input.bias".into(),DType::F32,Shape::new([hidden]),Some(id-1),Bytes::from_elems(vec![0.25f32;hidden]));
    Writer::new(vec![weight,bias]).with_metadata("fixture","kept").write_to_file(dir.join(WEIGHTS_FILE)).unwrap();
    let moments=["moment_1","moment_2"].into_iter().map(|field|PackedTensor::new(format!("{id}.momentum.{field}"),DType::F32,
        Shape::new([width,hidden]),Some(id),Bytes::from_elems(vec![0.375f32;width*hidden]))).collect();
    Writer::new(moments).with_metadata(&id.to_string(),TUPLE_WEIGHT).with_scalar(&format!("{id}.__rank"),2usize.into())
        .with_scalar(&format!("{id}.momentum.time"),693usize.into()).write_to_file(dir.join(OPTIMIZER_FILE)).unwrap();
    let state=ResumeState{version:1,next_step:693,total_steps:10000,elapsed_seconds:1234.1234567890124,
        consumed_tokens:9_007_199_254_740_997,rng_seed:u64::MAX-123,accumulation:1,batch_documents:1,batch_tokens:0,
        packing:MicrobatchLimits{row_tokens:256,row_slots:256,max_padded_tokens:256,max_padded_slots:256,length_bucket:32,max_document_tokens:512},
        packing_policy:PACKING_POLICY.into(),best_f1:Some(0.25),latest_f1:Some(0.125),
        loader:json!({"rng":u64::MAX-41,"next_sequence":9_007_199_254_740_997u64}),validation_identity:"native-fixed".into(),validation_per_shard:2,
        recorded_options:json!({"seed":u64::MAX-123,"freeze_encoder":false,"training_tokens":9_007_199_254_740_997u64}),
        tensor_transfer:Some(json!({"source_param_id":u64::MAX-1})),nonfinite_gradient_retries:1,nonfinite_gradient_failures:0,failed_batch:None};
    write_json(&dir.join(RESUME_FILE),&state).unwrap();
    let mut switches=ablation_switches(&config);
    switches.insert("learned_output_policy".into(),SOURCE_OUTPUT_POLICY.into());
    switches.insert("feedback_policy".into(),SOURCE_FEEDBACK_POLICY.into());
    switches.insert("candidate_selection_policy".into(),SOURCE_SELECTION_POLICY.into());
    switches.insert("selection_local_attention_policy".into(),LOCAL_ATTENTION_POLICY.into());
    let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:693,relation_prior:"uniform".into(),ablation_switches:switches,
        files:std::fs::read_dir(&dir).unwrap().map(|entry|{let entry=entry.unwrap();FileChecksum{file:entry.file_name().into_string().unwrap(),sha256:checksum(&entry.path()).unwrap()}}).collect()};
    write_manifest(&dir,&manifest);dir
}
#[test]
fn gpu_pool_logp_conversion_preserves_prefix_ids_clocks_and_unfrozen_resume_without_backend() {
    let root=Root::new();let source=fixture(&root.0);let before=snapshot(&source);let target=root.0.join("gpu-pool");
    assert!(RelationExtractorConfig::from_bundle_value(read_value(&source.join(CONFIG_FILE)).unwrap()).is_err());
    let manifest=migrate_triplet_gpu_pool(&source,&target).unwrap();
    assert_eq!(snapshot(&source),before,"migration never changes the original generation");
    for (name,bytes) in &before {
        if !matches!(name.as_str(),CONFIG_FILE|MANIFEST_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) {assert_eq!(std::fs::read(target.join(name)).unwrap(),*bytes,"{name}");}
    }
    let conversion:Conversion=serde_json::from_value(read_value(&target.join(CONVERSION_FILE)).unwrap()).unwrap();
    verify_pack_expansion(&source.join(WEIGHTS_FILE),&target.join(WEIGHTS_FILE),&[TUPLE_WEIGHT.into()],&conversion.tuple_input).unwrap();
    verify_pack_expansion(&source.join(OPTIMIZER_FILE),&target.join(OPTIMIZER_FILE),&conversion.tuple_input.optimizer_moments,&conversion.tuple_input).unwrap();
    assert_eq!(conversion.tuple_input.parameter_id,u64::MAX-7);assert_eq!(conversion.tuple_input.optimizer_moments.len(),2);
    assert_ne!(checksum(&source.join(WEIGHTS_FILE)).unwrap(),checksum(&target.join(WEIGHTS_FILE)).unwrap());
    let mut old=read_value(&source.join(CONFIG_FILE)).unwrap();old["learned_output_policy"]=LEARNED_OUTPUT_POLICY.into();
    assert_eq!(old,read_value(&target.join(CONFIG_FILE)).unwrap(),"only learned-output config identity changes");
    assert_eq!(manifest.ablation_switches["feedback_policy"],FEEDBACK_POLICY);
    assert_eq!(manifest.ablation_switches["candidate_selection_policy"],SOURCE_SELECTION_POLICY,"first resume must clear incomparable F1");
    let state=read_resume(&target).unwrap();assert!(!state.recorded_options["freeze_encoder"].as_bool().unwrap());
    assert_eq!(state.rng_seed,u64::MAX-123);assert_eq!(state.loader["rng"].as_u64(),Some(u64::MAX-41));
    assert_eq!(state.best_f1,Some(0.25));assert_eq!(state.next_step,693);
    assert!(migrate_triplet_gpu_pool(&source,&target).is_err());assert!(migrate_triplet_gpu_pool(&target,&root.0.join("again")).is_err());
}
#[test]
fn gpu_pool_config_conversion_is_closed_to_known_scorer_identity() {
    let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("fixture.model".into(),"0".repeat(64),32),crate::OntologyConfig::synthetic());
    let mut value=serde_json::to_value(config).unwrap();value["learned_output_policy"]=SOURCE_OUTPUT_POLICY.into();
    assert!(converted_config(value.clone()).is_ok());
    for (key,replacement) in [("model",json!("other")),("learned_output_policy",json!(LEARNED_OUTPUT_POLICY)),("local_attention_radius",json!(128))] {
        let mut bad=value.clone();bad[key]=replacement;assert!(converted_config(bad).is_err());
    }
    let mut bad=value;bad["sampling_mode"]=json!("legacy_exact");assert!(converted_config(bad).is_err());
}
#[test]
fn gpu_pool_activation_requires_matching_independent_backup_and_retains_it() {
    let root=Root::new();let latest=fixture(&root.0);let before=snapshot(&latest);
    let backup=root.0.join("backup");std::fs::create_dir(&backup).unwrap();
    for (name,bytes) in &before {std::fs::write(backup.join(name),bytes).unwrap();}
    let target=root.0.join("converted");migrate_triplet_gpu_pool(&latest,&target).unwrap();
    assert!(activate_gpu_pool_bundle(&target,&latest,&latest).is_err());
    assert_eq!(snapshot(&latest),before);assert_eq!(snapshot(&backup),before);
    activate_gpu_pool_bundle(&target,&latest,&backup).unwrap();
    assert!(!target.exists());assert_eq!(snapshot(&backup),before);
    assert_eq!(read_value(&latest.join(CONFIG_FILE)).unwrap()["learned_output_policy"],LEARNED_OUTPUT_POLICY);
    assert_eq!(std::fs::read(latest.join(RESUME_FILE)).unwrap(),before[RESUME_FILE]);
}
#[test]
fn gpu_pool_migration_rejects_untracked_symlink_corruption_and_policy_drift() {
    let root=Root::new();let source=fixture(&root.0);let target=root.0.join("rejected");
    std::fs::write(source.join("untracked"),b"x").unwrap();assert!(migrate_triplet_gpu_pool(&source,&target).is_err());std::fs::remove_file(source.join("untracked")).unwrap();
    std::os::unix::fs::symlink(source.join(CONFIG_FILE),source.join("link")).unwrap();assert!(migrate_triplet_gpu_pool(&source,&target).is_err());std::fs::remove_file(source.join("link")).unwrap();
    let mut manifest=verified_closed_bundle(&source).unwrap();manifest.ablation_switches.insert("feedback_policy".into(),"unrecognized".into());write_manifest(&source,&manifest);
    assert!(migrate_triplet_gpu_pool(&source,&target).is_err());assert!(!target.exists());
    manifest.ablation_switches.insert("feedback_policy".into(),SOURCE_FEEDBACK_POLICY.into());write_manifest(&source,&manifest);
    std::fs::write(source.join(OPTIMIZER_FILE),b"corrupt").unwrap();assert!(migrate_triplet_gpu_pool(&source,&target).is_err());assert!(!target.exists());
}

#[test]
fn gpu_pool_logp_migration_keeps_absent_tuple_adam_state_lazy() {
    let root=Root::new();let source=fixture(&root.0);let target=root.0.join("lazy");
    Writer::new(Vec::new()).write_to_file(source.join(OPTIMIZER_FILE)).unwrap();
    let mut original:BundleManifest=serde_json::from_value(read_value(&source.join(MANIFEST_FILE)).unwrap()).unwrap();
    original.files.iter_mut().find(|entry|entry.file==OPTIMIZER_FILE).unwrap().sha256=checksum(&source.join(OPTIMIZER_FILE)).unwrap();
    write_manifest(&source,&original);
    migrate_triplet_gpu_pool(&source,&target).unwrap();
    assert_eq!(std::fs::read(source.join(OPTIMIZER_FILE)).unwrap(),std::fs::read(target.join(OPTIMIZER_FILE)).unwrap());
    let conversion:Conversion=serde_json::from_value(read_value(&target.join(CONVERSION_FILE)).unwrap()).unwrap();
    assert!(conversion.tuple_input.optimizer_moments.is_empty());
}

#[test]
fn gpu_pool_activation_rejects_nonzero_appended_row_without_mutating_original() {
    let root=Root::new();let latest=fixture(&root.0);let original=snapshot(&latest);
    let backup=root.0.join("backup");std::fs::create_dir(&backup).unwrap();
    for (name,bytes) in &original {std::fs::write(backup.join(name),bytes).unwrap();}
    let converted=root.0.join("converted");migrate_triplet_gpu_pool(&latest,&converted).unwrap();
    let reader=Reader::from_file_exact(converted.join(WEIGHTS_FILE)).unwrap();let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
    let mut tensors=reader.into_tensors().unwrap();let index=tensors.iter().position(|tensor|tensor.name==TUPLE_WEIGHT).unwrap();
    let tensor=&tensors[index];let mut bytes=tensor.to_bytes().unwrap().to_vec();let last=bytes.len()-4;bytes[last..].copy_from_slice(&1.0f32.to_le_bytes());
    tensors[index]=PackedTensor::new(tensor.name.clone(),tensor.dtype,tensor.shape.clone(),tensor.param_id,Bytes::from_elems(bytes));
    write_pack(&converted.join(WEIGHTS_FILE),tensors,&metadata,&scalars).unwrap();
    let mut manifest:BundleManifest=serde_json::from_value(read_value(&converted.join(MANIFEST_FILE)).unwrap()).unwrap();
    manifest.files.iter_mut().find(|entry|entry.file==WEIGHTS_FILE).unwrap().sha256=checksum(&converted.join(WEIGHTS_FILE)).unwrap();
    write_manifest(&converted,&manifest);
    assert!(activate_gpu_pool_bundle(&converted,&latest,&backup).is_err());
    assert_eq!(snapshot(&latest),original);assert_eq!(snapshot(&backup),original);
}
