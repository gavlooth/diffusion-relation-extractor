use super::*;
use burn::store::ModuleSnapshot;
use burn::prelude::*;
use serde_json::json;
use crate::{OntologyConfig,TextConfig};
use super::super::checkpoint_bundle::{TokenizerFiles,WEIGHTS_FILE,load_bundle};
use super::super::production_checkpoint::{ResumeState,production_optimizer,save_production_bundle};
use super::super::production_packing::{MicrobatchLimits,PACKING_POLICY};

struct Root(PathBuf);
impl Root {
    fn new()->Self {
        let path=std::env::temp_dir().join(format!("dre-radius24-{}",burn::module::ParamId::new().val()));
        std::fs::create_dir(&path).unwrap();Self(path)
    }
}
impl Drop for Root {fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
fn historical_config(mut value:Value)->Value {
    value.as_object_mut().unwrap().remove("local_attention_radius");
    for key in ["local_attention","relay_attention"] {value["encoder"]["backbone"][key]["radius"]=128.into();}
    if let Some(blocks)=value["encoder"]["backbone"]["block_configs"].as_array_mut() {
        for block in blocks {for (kind,config) in block.as_object_mut().unwrap() {
            if matches!(kind.as_str(),"LocalAttention"|"LocalGlobalRelaySparse") {config["radius"]=128.into();}
        }}
    }
    value["span_prior"]["radius"]=128.into();value
}
fn write_manifest(dir:&Path,manifest:&BundleManifest) {
    std::fs::write(dir.join(MANIFEST_FILE),serde_json::to_vec_pretty(manifest).unwrap()).unwrap();
}
fn rewrite_source_config(dir:&Path,value:&Value) {
    let mut manifest=verified_bundle_manifest(dir).unwrap();
    std::fs::write(dir.join(CONFIG_FILE),serde_json::to_vec_pretty(value).unwrap()).unwrap();
    manifest.files.iter_mut().find(|entry|entry.file==CONFIG_FILE).unwrap().sha256=checksum(&dir.join(CONFIG_FILE)).unwrap();
    write_manifest(dir,&manifest);
}
fn state()->ResumeState {
    ResumeState {version:1,next_step:168,total_steps:10000,elapsed_seconds:1234.1234567890124,
        consumed_tokens:9_007_199_254_740_997,rng_seed:u64::MAX-123,accumulation:1,batch_documents:1,batch_tokens:0,
        packing:MicrobatchLimits {row_tokens:256,row_slots:256,max_padded_tokens:256,max_padded_slots:256,length_bucket:32,max_document_tokens:512},
        packing_policy:PACKING_POLICY.into(),best_f1:Some(0.25),latest_f1:Some(0.125),loader:json!({"rng":u64::MAX-41,"next_sequence":9007199254740997u64}),
        validation_identity:"fixed-native-54".into(),validation_per_shard:2,recorded_options:json!({"seed":u64::MAX-123,"eval_interval":6}),
        tensor_transfer:Some(json!({"source_param_id":u64::MAX-1})),nonfinite_gradient_retries:1,nonfinite_gradient_failures:0,failed_batch:None}
}
fn source_fixture(root:&Path)->(PathBuf,RelationExtractorConfig) {
    let (tokenizer,_) = TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(TextConfig::new(tokenizer.model_file_name(),
        tokenizer.config.model_sha256.clone(),tokenizer.config.vocab_size),OntologyConfig::synthetic());
    // Keep the real validated 512-wide architecture, but shrink non-contract table/FFN capacities.
    config.encoder.embedding.embedding_dim=4;
    config.encoder.backbone.lngram=config.encoder.backbone.lngram.clone().with_routes(1).with_bits_per_route(1).with_memory_dim(1).with_orders(vec![2]);
    config.encoder.backbone.swiglu.d_ff=8;
    config.denoiser.graph_hidden=8;config.denoiser.circuit_states=2;
    config.span_prior.scorer_width=8;config.span_prior.width_embedding=2;config.span_prior.feedforward_hidden=8;
    let device=Device::ndarray().autodiff();device.seed(17);
    let mut model=config.init(&device).unwrap();
    let mut optimizer=production_optimizer(&config.train.optimizer);
    let mut gradients=burn::optim::GradientsParams::new();
    gradients.register(model.denoiser.field_gates.id,Tensor::<1>::ones([9],&device));
    model=optimizer.step(0.01,model,gradients);
    save_production_bundle(root,"latest",&model,&config,&tokenizer,&optimizer,&state()).unwrap();
    let source=root.join("latest");
    let mut manifest=verified_bundle_manifest(&source).unwrap();
    for key in ["local_attention_policy","local_attention_radius","selection_local_attention_policy"] {manifest.ablation_switches.remove(key);}
    write_manifest(&source,&manifest);
    rewrite_source_config(&source,&historical_config(serde_json::to_value(&config).unwrap()));
    (source,config)
}

#[test]
fn radius24_conversion_preserves_payload_bytes_and_loads_native_model_cpu() {
    let root=Root::new();let (source,config)=source_fixture(&root.0);
    let original=verified_bundle_manifest(&source).unwrap();let source_manifest=std::fs::read(source.join(MANIFEST_FILE)).unwrap();
    assert!(load_bundle(&source,&Device::ndarray()).is_err(),"old128 must never silently load under24");
    let target=root.0.join("converted");let converted=migrate_triplet_radius24(&source,&target).unwrap();
    assert_eq!(std::fs::read(source.join(MANIFEST_FILE)).unwrap(),source_manifest);
    for entry in &original.files {
        if entry.file!=CONFIG_FILE {assert_eq!(std::fs::read(source.join(&entry.file)).unwrap(),std::fs::read(target.join(&entry.file)).unwrap(),"{} must be byte-identical",entry.file);}
    }
    assert_eq!(read_resume(&target).unwrap().rng_seed,u64::MAX-123);
    assert_eq!(read_resume(&target).unwrap().elapsed_seconds.to_bits(),state().elapsed_seconds.to_bits());
    assert_eq!(converted.optimizer_steps,168);
    assert_eq!(converted.ablation_switches["local_attention_radius"],"24");
    let loaded=load_bundle(&target,&Device::ndarray()).unwrap();
    assert_eq!(loaded.config.local_attention_radius,24);
    assert_eq!(loaded.config.posterior_policy_sha256(),config.posterior_policy_sha256());
    let restored=production_optimizer(&loaded.config.train.optimizer).load(target.join(OPTIMIZER_FILE)).unwrap();
    let moments=burn::store::burn_pack::Reader::from_bytes(restored.into_bytes().unwrap()).unwrap();
    let original_moments=burn::store::burn_pack::Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    assert_eq!(moments.metadata(),original_moments.metadata());assert_eq!(moments.scalars(),original_moments.scalars());
    let before=burn::store::burn_pack::Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let after=loaded.model.collect(None,None,false);
    assert_eq!(before.len(),after.len());
    for expected in before {let actual=after.iter().find(|actual|actual.name==expected.name).unwrap();assert_eq!(actual.param_id,expected.param_id);assert_eq!(actual.to_bytes().unwrap(),expected.to_bytes().unwrap());}
    assert!(migrate_triplet_radius24(&source,&target).is_err(),"existing outputs must not be overwritten");
    assert!(migrate_triplet_radius24(&target,&root.0.join("second")).is_err(),"conversion is one-way, not a radius knob");
    // Activation is guarded by an independently preserved source and uses native atomic exchange.
    let backup=root.0.join("preserved");std::fs::create_dir(&backup).unwrap();
    for entry in std::fs::read_dir(&source).unwrap(){let entry=entry.unwrap();std::fs::copy(entry.path(),backup.join(entry.file_name())).unwrap();}
    assert!(activate_radius24_bundle(&target,&source,&source).is_err());
    activate_radius24_bundle(&target,&source,&backup).unwrap();
    assert!(!target.exists());assert_eq!(std::fs::read(backup.join(MANIFEST_FILE)).unwrap(),source_manifest);
    assert_eq!(load_bundle(&source,&Device::ndarray()).unwrap().config.local_attention_radius,24);
    let current_manifest=std::fs::read(source.join(MANIFEST_FILE)).unwrap();
    let rollback_copy=root.0.join("preserved-radius24");
    restore_radius128_backup(&backup,&source,&rollback_copy).unwrap();
    assert_eq!(std::fs::read(source.join(MANIFEST_FILE)).unwrap(),source_manifest);
    assert_eq!(std::fs::read(rollback_copy.join(MANIFEST_FILE)).unwrap(),current_manifest);
    for entry in &original.files {
        assert_eq!(std::fs::read(source.join(&entry.file)).unwrap(),std::fs::read(backup.join(&entry.file)).unwrap());
    }
    assert!(load_bundle(&source,&Device::ndarray()).is_err(),"restored128 is for the old executable, never a current runtime mode");
    assert_eq!(load_bundle(&rollback_copy,&Device::ndarray()).unwrap().config.local_attention_radius,24);
}

#[test]
fn radius24_conversion_rejects_wrong_model_radius_and_undeclared_fields_without_allocating() {
    let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("fixture.model".into(),"0".repeat(64),32),OntologyConfig::synthetic());
    let mut a5=config.clone();a5.encoder=a5.encoder.grow_a4().unwrap();
    let valid_a5=historical_config(serde_json::to_value(a5).unwrap());
    assert!(converted_config(valid_a5.clone()).is_ok());
    let mut bad_a5=valid_a5;
    let block=bad_a5["encoder"]["backbone"]["block_configs"].as_array_mut().unwrap().iter_mut()
        .find_map(|block|block.get_mut("LocalGlobalRelaySparse")).unwrap();
    block["radius"]=64.into();assert!(converted_config(bad_a5).is_err());
    let valid=historical_config(serde_json::to_value(config).unwrap());
    assert!(converted_config(valid.clone()).is_ok());
    for pointer in ["/encoder/backbone/local_attention/radius","/encoder/backbone/relay_attention/radius","/span_prior/radius"] {
        let mut bad=valid.clone();*bad.pointer_mut(pointer).unwrap()=24.into();assert!(converted_config(bad).is_err());
    }
    let mut bad=valid.clone();bad["model"]="unexpected".into();assert!(converted_config(bad).is_err());
    let mut bad=valid.clone();bad["encoder"]["window_size"]=128.into();assert!(converted_config(bad).is_err());
    let mut bad=valid;bad["local_attention_radius"]=24.into();assert!(converted_config(bad).is_err());
}

#[test]
fn radius_conversion_keeps_pre_scorer_identity_until_explicit_tensor_migration(){
    let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("fixture.model".into(),"0".repeat(64),32),OntologyConfig::synthetic());
    let mut value=historical_config(serde_json::to_value(config).unwrap());
    value["learned_output_policy"]=super::super::scorer_conversion::SOURCE_OUTPUT_POLICY.into();
    let train=value["train"].as_object_mut().unwrap();
    train.insert("joint_weighting_policy".into(),super::super::scorer_conversion::SOURCE_OBJECTIVE_POLICY.into());
    let weight=train.remove("candidate_score_loss_weight").unwrap();train.insert("tuple_ranking_loss_weight".into(),weight.clone());
    let converted=converted_value(value).unwrap();
    assert_eq!(converted["learned_output_policy"],super::super::scorer_conversion::SOURCE_OUTPUT_POLICY);
    assert_eq!(converted["train"]["tuple_ranking_loss_weight"],weight);
    assert!(converted["train"].get("candidate_score_loss_weight").is_none());
    assert!(RelationExtractorConfig::from_bundle_value(converted.clone()).is_err());
    assert!(super::super::scorer_conversion::converted_config(converted).is_ok());
}

#[test]
fn radius24_conversion_rejects_malformed_hashes_and_unchecksummed_members_cpu() {
    let root=Root::new();let source=root.0.join("source");std::fs::create_dir(&source).unwrap();
    for name in [CONFIG_FILE,WEIGHTS_FILE,"tokenizer.json"] {std::fs::write(source.join(name),b"fixture").unwrap();}
    let mut manifest=BundleManifest {format:super::super::checkpoint_bundle::BUNDLE_FORMAT.into(),phase:2,optimizer_steps:168,
        relation_prior:"uniform".into(),ablation_switches:Default::default(),files:[CONFIG_FILE,WEIGHTS_FILE,"tokenizer.json"].into_iter()
            .map(|file|FileChecksum{file:file.into(),sha256:checksum(&source.join(file)).unwrap()}).collect()};
    manifest.files[0].sha256="xyz".into();write_manifest(&source,&manifest);
    let target=root.0.join("out");assert!(migrate_triplet_radius24(&source,&target).unwrap_err().to_string().contains("malformed sha256"));assert!(!target.exists());
    manifest.files[0].sha256=checksum(&source.join(CONFIG_FILE)).unwrap();
    for name in [OPTIMIZER_FILE,RESUME_FILE] {std::fs::write(source.join(name),b"fixture").unwrap();manifest.files.push(FileChecksum{file:name.into(),sha256:checksum(&source.join(name)).unwrap()});}
    write_manifest(&source,&manifest);std::fs::write(source.join("untracked.json"),b"{}").unwrap();
    assert!(migrate_triplet_radius24(&source,&target).unwrap_err().to_string().contains("unchecksummed"));assert!(!target.exists());
}

// Filesystem-boundary tests deliberately use opaque payload bytes: these operations
// must validate the complete envelope without constructing a backend or loading tensors.
fn boundary_fixture(root:&Path)->(PathBuf,PathBuf,PathBuf) {
    let latest=root.join("latest");let backup=root.join("backup");let converted=root.join("converted");
    std::fs::create_dir(&latest).unwrap();std::fs::create_dir(&backup).unwrap();
    let (tokenizer,_)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(TextConfig::new(tokenizer.model_file_name(),
        tokenizer.config.model_sha256.clone(),tokenizer.config.vocab_size),OntologyConfig::synthetic());
    let tokenizer_config=dre_text::TokenizerConfig {model_file:tokenizer.model_file_name(),..tokenizer.config.clone()};
    std::fs::write(latest.join(CONFIG_FILE),serde_json::to_vec(&historical_config(serde_json::to_value(&config).unwrap())).unwrap()).unwrap();
    std::fs::write(latest.join("tokenizer.json"),tokenizer_config.to_json()).unwrap();
    std::fs::write(latest.join(tokenizer.model_file_name()),&tokenizer.model_bytes).unwrap();
    std::fs::write(latest.join(WEIGHTS_FILE),b"opaque model payload").unwrap();
    std::fs::write(latest.join(OPTIMIZER_FILE),b"opaque optimizer payload").unwrap();
    std::fs::write(latest.join(RESUME_FILE),serde_json::to_vec(&state()).unwrap()).unwrap();
    let mut switches=ablation_switches(&config);
    switches.remove("local_attention_policy");switches.remove("local_attention_radius");
    let manifest=BundleManifest {format:super::super::checkpoint_bundle::BUNDLE_FORMAT.into(),phase:2,optimizer_steps:168,
        relation_prior:"uniform".into(),ablation_switches:switches,
        files:std::fs::read_dir(&latest).unwrap().map(|entry| {
            let entry=entry.unwrap();FileChecksum {file:entry.file_name().into_string().unwrap(),sha256:checksum(&entry.path()).unwrap()}
        }).collect()};
    write_manifest(&latest,&manifest);
    for entry in std::fs::read_dir(&latest).unwrap() {
        let entry=entry.unwrap();std::fs::copy(entry.path(),backup.join(entry.file_name())).unwrap();
    }
    migrate_triplet_radius24(&latest,&converted).unwrap();
    (latest,backup,converted)
}
fn boundary_snapshot(dir:&Path)->std::collections::BTreeMap<std::ffi::OsString,(u64,u64,u32,Option<PathBuf>,Vec<u8>)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::read_dir(dir).unwrap().map(|entry| {
        let entry=entry.unwrap();let metadata=std::fs::symlink_metadata(entry.path()).unwrap();
        let link=metadata.file_type().is_symlink().then(||std::fs::read_link(entry.path()).unwrap());
        (entry.file_name(),(metadata.dev(),metadata.ino(),metadata.mode(),link,std::fs::read(entry.path()).unwrap()))
    }).collect()
}
fn assert_boundary_rejection(bundles:&[&Path],operation:impl FnOnce()->Result<(),BundleError>) {
    let before:Vec<_>=bundles.iter().map(|dir|boundary_snapshot(dir)).collect();
    let result=operation();
    assert!(result.is_err(),"unsafe bundle boundary was accepted: {result:?}");
    for (dir,expected) in bundles.iter().zip(before) {
        assert_eq!(boundary_snapshot(dir),expected,"rejection must not mutate {}",dir.display());
    }
}

#[test]
fn radius24_boundary_activation_rejects_converted_payload_symlink_cpu() {
    let root=Root::new();let (latest,backup,converted)=boundary_fixture(&root.0);
    std::fs::remove_file(converted.join(WEIGHTS_FILE)).unwrap();
    std::os::unix::fs::symlink(latest.join(WEIGHTS_FILE),converted.join(WEIGHTS_FILE)).unwrap();
    assert_boundary_rejection(&[&latest,&backup,&converted],||activate_radius24_bundle(&converted,&latest,&backup));
}

#[test]
fn radius24_boundary_activation_rejects_converted_manifest_symlink_cpu() {
    let root=Root::new();let (latest,backup,converted)=boundary_fixture(&root.0);
    let external=root.0.join("external-converted-manifest.json");
    std::fs::rename(converted.join(MANIFEST_FILE),&external).unwrap();
    std::os::unix::fs::symlink(&external,converted.join(MANIFEST_FILE)).unwrap();
    assert_boundary_rejection(&[&latest,&backup,&converted],||activate_radius24_bundle(&converted,&latest,&backup));
}

#[test]
fn radius24_boundary_activation_preserves_unchecksummed_latest_member_cpu() {
    let root=Root::new();let (latest,backup,converted)=boundary_fixture(&root.0);
    std::fs::write(latest.join("unchecksummed-original.txt"),b"must not disappear during activation").unwrap();
    assert_boundary_rejection(&[&latest,&backup,&converted],||activate_radius24_bundle(&converted,&latest,&backup));
}

#[test]
fn radius24_boundary_activation_preserves_unchecksummed_backup_member_cpu() {
    let root=Root::new();let (latest,backup,converted)=boundary_fixture(&root.0);
    std::fs::write(backup.join("unchecksummed-backup.txt"),b"preserved original provenance").unwrap();
    assert_boundary_rejection(&[&latest,&backup,&converted],||activate_radius24_bundle(&converted,&latest,&backup));
}

#[test]
fn radius24_boundary_rollback_rejects_current_payload_symlink_cpu() {
    let root=Root::new();let (latest,backup,converted)=boundary_fixture(&root.0);
    activate_radius24_bundle(&converted,&latest,&backup).unwrap();
    std::fs::remove_file(latest.join(WEIGHTS_FILE)).unwrap();
    std::os::unix::fs::symlink(backup.join(WEIGHTS_FILE),latest.join(WEIGHTS_FILE)).unwrap();
    let preserve=root.0.join("preserve-current");
    assert_boundary_rejection(&[&latest,&backup],||restore_radius128_backup(&backup,&latest,&preserve));
    assert!(!preserve.exists());
}

#[test]
fn radius24_boundary_rollback_preserves_unchecksummed_current_member_cpu() {
    let root=Root::new();let (latest,backup,converted)=boundary_fixture(&root.0);
    activate_radius24_bundle(&converted,&latest,&backup).unwrap();
    std::fs::write(latest.join("unchecksummed-current.txt"),b"must reject incomplete preserved inventory").unwrap();
    let preserve=root.0.join("preserve-current");
    assert_boundary_rejection(&[&latest,&backup],||restore_radius128_backup(&backup,&latest,&preserve));
    assert!(!preserve.exists());
}

#[test]
fn radius24_boundary_rollback_preserves_unchecksummed_backup_member_cpu() {
    let root=Root::new();let (latest,backup,converted)=boundary_fixture(&root.0);
    activate_radius24_bundle(&converted,&latest,&backup).unwrap();
    std::fs::write(backup.join("unchecksummed-backup.txt"),b"must not silently omit preserved source data").unwrap();
    let preserve=root.0.join("preserve-current");
    assert_boundary_rejection(&[&latest,&backup],||restore_radius128_backup(&backup,&latest,&preserve));
    assert!(!preserve.exists());
}
