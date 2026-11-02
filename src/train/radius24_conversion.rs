//! Explicit radius128 -> fixed24 behavior change. No backend, model or optimizer is instantiated.
//! Every source payload other than config/manifest is copied byte-for-byte, never deserialized/re-saved.
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::config::{LOCAL_ATTENTION_POLICY, RelationExtractorConfig};
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE,
    ablation_switches, checksum, load_bundle_tokenizer, verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE, RESUME_FILE, read_resume};

pub const CONVERSION_FILE: &str = "radius24_conversion.json";
pub const CONVERSION_FORMAT: &str = "dre-triplet-radius128-to-fixed24-1";
pub const LEGACY_ATTENTION_POLICY: &str = "all_local_attention_radius128";
const SHARED_SCORER_V2: &str = "whole_triplet_ten_round_shared_candidate_mlp_v2";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Radius24Conversion {
    pub format: String,
    pub source_manifest_sha256: String,
    pub source_files: Vec<FileChecksum>,
    pub source_radius: usize,
    pub target_radius: usize,
    pub target_attention_policy: String,
    pub optimizer_steps: usize,
    pub semantics: String,
}
fn io(path: &Path, error: impl std::fmt::Display) -> BundleError {
    BundleError::Io(path.into(), error.to_string())
}
fn format(error: impl Into<String>) -> BundleError { BundleError::Format(error.into()) }

/// Removes only the three shared radius settings and per-block attention radii.
/// This is an import operation, not support for executing the legacy policy.
pub(crate) fn remove_radius128_encoder_fields(encoder: &mut Value) -> Result<(), String> {
    fn remove(object: &mut Value) -> Result<(), String> {
        let fields = object.as_object_mut().ok_or("legacy attention config must be an object")?;
        if fields.remove("radius").and_then(|value| value.as_u64()) != Some(128) {
            return Err("explicit conversion requires every source attention radius to be exactly 128".into());
        }
        Ok(())
    }
    let backbone = encoder.get_mut("backbone").ok_or("source encoder lacks backbone")?;
    for key in ["local_attention", "relay_attention"] {
        remove(backbone.get_mut(key).ok_or_else(||format!("source backbone lacks {key}"))?)?;
    }
    match backbone.get_mut("block_configs") {
        Some(Value::Array(blocks)) => for block in blocks {
            let fields = block.as_object_mut().ok_or("source block config must be an object")?;
            if fields.len() != 1 { return Err("source block config must contain one operator".into()); }
            for (kind, config) in fields {
                if matches!(kind.as_str(), "LocalAttention" | "LocalGlobalRelaySparse") { remove(config)?; }
            }
        },
        Some(Value::Null) => {},
        _ => return Err("source backbone lacks declared block_configs".into()),
    }
    Ok(())
}
fn converted_value(mut value: Value) -> Result<Value, BundleError> {
    if value.get("local_attention_radius").is_some() {
        return Err(format("source already declares a fixed attention policy; only original radius128 triplet bundles may convert"));
    }
    remove_radius128_encoder_fields(value.get_mut("encoder").ok_or_else(||format("source lacks encoder"))?)
        .map_err(BundleError::Config)?;
    let prior = value.get_mut("span_prior").and_then(Value::as_object_mut)
        .ok_or_else(||format("source lacks span_prior"))?;
    if prior.remove("radius").and_then(|value|value.as_u64()) != Some(128) {
        return Err(format("source span prior radius must be exactly 128"));
    }
    value["local_attention_radius"] = dre_attention::LOCAL_ATTENTION_RADIUS.into();
    Ok(value)
}
// Offline validation may inspect the pre-scorer identity, but must never write
// upgraded scorer metadata without the corresponding tensor migration.
fn config_for_validation(value:Value)->Result<RelationExtractorConfig,BundleError>{
    if value["learned_output_policy"]==super::scorer_conversion::SOURCE_OUTPUT_POLICY {
        super::scorer_conversion::converted_config(value)
    }else if value["learned_output_policy"]==super::gpu_pool_conversion::SOURCE_OUTPUT_POLICY {
        super::gpu_pool_conversion::converted_config(value)
    }else if value["learned_output_policy"]==SHARED_SCORER_V2 {
        let mut value=value;
        if value["train"]["joint_weighting_policy"]!=super::scorer_conversion::SOURCE_OBJECTIVE_POLICY {
            return Err(format("unsupported historical shared-scorer objective"));
        }
        value["learned_output_policy"]=crate::config::LEARNED_OUTPUT_POLICY.into();
        value["train"]["joint_weighting_policy"]=crate::config::JOINT_WEIGHTING_POLICY.into();
        RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)
    }else{RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)}
}
#[cfg(test)]
fn converted_config(value:Value)->Result<RelationExtractorConfig,BundleError>{
    config_for_validation(converted_value(value)?)
}
pub(crate) struct Staging(pub(crate) PathBuf);
impl Drop for Staging { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
impl Staging {
    pub(crate) fn new(parent:&Path)->Result<Self,BundleError> {
        loop {
            let path=parent.join(format!(".radius24-{}-{}.tmp",std::process::id(),burn::module::ParamId::new().val()));
            match std::fs::create_dir(&path) {
                Ok(())=>return Ok(Self(path)),
                Err(error) if error.kind()==std::io::ErrorKind::AlreadyExists=>continue,
                Err(error)=>return Err(io(&path,error)),
            }
        }
    }
    pub(crate) fn sync(&self)->Result<(),BundleError> {
        for entry in std::fs::read_dir(&self.0).map_err(|e|io(&self.0,e))? {
            let path=entry.map_err(|e|io(&self.0,e))?.path();
            OpenOptions::new().read(true).open(&path).and_then(|file|file.sync_all()).map_err(|e|io(&path,e))?;
        }
        File::open(&self.0).and_then(|file|file.sync_all()).map_err(|e|io(&self.0,e))
    }
}
fn validate_source_policies(original:&BundleManifest,config:&RelationExtractorConfig,output_policy:&str)->Result<(),BundleError> {
    if original.phase!=2||original.relation_prior!="uniform" {return Err(format("expected original phase2 triplet source"));}
    for (key,expected) in ablation_switches(config) {
        let expected=historical_policy_value(&key,expected,output_policy);
        if matches!(key.as_str(),"local_attention_policy"|"local_attention_radius") {
            if original.ablation_switches.contains_key(&key){return Err(format("unexpected source fixed attention identity"));}
        } else if original.ablation_switches.get(&key)!=Some(&expected) {
            return Err(format(format!("source triplet policy differs: {key}")));
        }
    }
    if original.ablation_switches.contains_key("selection_local_attention_policy")||original.ablation_switches.contains_key("radius_conversion") {
        return Err(format("unexpected source attention conversion or selection metadata"));
    }
    Ok(())
}
fn historical_policy_value(key:&str,expected:String,output_policy:&str)->String {
    if key=="learned_output_policy" { return output_policy.to_owned(); }
    if matches!(output_policy,super::scorer_conversion::SOURCE_OUTPUT_POLICY|SHARED_SCORER_V2) {
        if key=="feedback_policy" {return super::scorer_conversion::SOURCE_FEEDBACK_POLICY.to_owned();}
        if key=="joint_weighting_policy" {return serde_json::to_string(super::scorer_conversion::SOURCE_OBJECTIVE_POLICY).expect("policy serializes");}
    }
    if output_policy==super::gpu_pool_conversion::SOURCE_OUTPUT_POLICY {
        if key=="feedback_policy" {return super::gpu_pool_conversion::SOURCE_FEEDBACK_POLICY.to_owned();}
        if key=="joint_weighting_policy" {return serde_json::to_string(super::gpu_pool_conversion::SOURCE_OBJECTIVE_POLICY).expect("policy serializes");}
    }
    expected
}

/// Destructive cutover boundaries require a closed, self-contained training bundle.
/// Native readers may tolerate unrelated diagnostic sidecars; exchange/restore must not.
pub(crate) fn verified_closed_bundle(dir:&Path)->Result<BundleManifest,BundleError> {
    if !dir.symlink_metadata().map_err(|e|io(dir,e))?.is_dir() {
        return Err(format("bundle must be a real directory, not a symlink"));
    }
    // Preflight every entry before reading manifest/member contents: opening an
    // unwritten FIFO for checksum verification would otherwise block indefinitely.
    let mut members=BTreeSet::new();
    for entry in std::fs::read_dir(dir).map_err(|e|io(dir,e))? {
        let entry=entry.map_err(|e|io(dir,e))?;
        if !entry.file_type().map_err(|e|io(&entry.path(),e))?.is_file() {
            return Err(format("bundle contains a nonregular member (symlink, directory or special file)"));
        }
        members.insert(entry.file_name());
    }
    if !members.remove(std::ffi::OsStr::new(MANIFEST_FILE)){return Err(format("bundle is missing its regular manifest"));}
    let manifest=verified_bundle_manifest(dir)?;
    for entry in &manifest.files {
        if Path::new(&entry.file).components().count()!=1||!members.remove(std::ffi::OsStr::new(entry.file.as_str())) {
            return Err(format("bundle requires unique flat regular members"));
        }
    }
    for required in [OPTIMIZER_FILE,RESUME_FILE] {
        if !manifest.files.iter().any(|entry|entry.file==required){return Err(format(format!("bundle lacks checksummed {required}")));}
    }
    if !members.is_empty(){return Err(format("bundle contains an unchecksummed member"));}
    Ok(manifest)
}

/// Convert into a new, atomically published directory. Source must be a stopped/preserved native bundle.
/// Hash verification is repeated after copying so a moving source is rejected before publication.
pub fn migrate_triplet_radius24(source: &Path, target: &Path) -> Result<BundleManifest, BundleError> {
    if target.symlink_metadata().is_ok() { return Err(format("conversion output must be a new directory")); }
    let original=verified_closed_bundle(source)?;
    let source_dir=std::fs::canonicalize(source).map_err(|e|io(source,e))?;
    let target_parent=target.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    // Existing parent required so conversion never creates directories inside an immutable source.
    if std::fs::canonicalize(target_parent).map_err(|e|io(target_parent,e))?.starts_with(&source_dir) {
        return Err(format("conversion output must be outside the immutable source directory"));
    }
    let source_manifest_sha256 = checksum(&source.join(MANIFEST_FILE))?;
    if original.files.iter().any(|entry|entry.file==CONVERSION_FILE) {
        return Err(format("source was already radius-converted"));
    }
    let config_path=source.join(CONFIG_FILE);
    let value:Value=serde_json::from_slice(&std::fs::read(&config_path).map_err(|e|io(&config_path,e))?)
        .map_err(|e|BundleError::Json(config_path,e.to_string()))?;
    let value=converted_value(value)?;
    let output_policy=value["learned_output_policy"].as_str().ok_or_else(||format("source output policy must be declared"))?;
    let config=config_for_validation(value.clone())?;
    validate_source_policies(&original,&config,output_policy)?;
    load_bundle_tokenizer(source,&config,&original)?;
    let resume=read_resume(source)?;
    if resume.next_step!=original.optimizer_steps { return Err(format("source resume/manifest clocks differ")); }
    let parent=target.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let staging=Staging::new(parent)?;
    for entry in &original.files {
        if entry.file==CONFIG_FILE { continue; }
        let to=staging.0.join(&entry.file);
        std::fs::copy(source.join(&entry.file),&to).map_err(|e|io(&to,e))?;
        if checksum(&to)?!=entry.sha256 { return Err(format(format!("source changed while copying {}",entry.file))); }
    }
    let config_path=staging.0.join(CONFIG_FILE);
    std::fs::write(&config_path,serde_json::to_vec_pretty(&value).map_err(|e|format(e.to_string()))?)
        .map_err(|e|io(&config_path,e))?;
    let conversion=Radius24Conversion { format:CONVERSION_FORMAT.into(),source_manifest_sha256:source_manifest_sha256.clone(),
        source_files:original.files.clone(),source_radius:128,target_radius:dre_attention::LOCAL_ATTENTION_RADIUS,
        target_attention_policy:LOCAL_ATTENTION_POLICY.into(),optimizer_steps:original.optimizer_steps,
        semantics:"changed_encoder_and_span_prior_behavior; weights_optimizer_tokenizer_resume_byte_identical; no_training_or_schedule_reset; previous_selection_scores_incomparable".into() };
    let path=staging.0.join(CONVERSION_FILE);
    std::fs::write(&path,serde_json::to_vec_pretty(&conversion).map_err(|e|format(e.to_string()))?).map_err(|e|io(&path,e))?;
    let mut manifest=original.clone();
    manifest.ablation_switches.insert("local_attention_policy".into(),LOCAL_ATTENTION_POLICY.into());
    manifest.ablation_switches.insert("local_attention_radius".into(),dre_attention::LOCAL_ATTENTION_RADIUS.to_string());
    // Native resume clears only best/latest F1. Resume JSON itself is never rewritten here.
    manifest.ablation_switches.insert("selection_local_attention_policy".into(),LEGACY_ATTENTION_POLICY.into());
    manifest.ablation_switches.insert("radius_conversion".into(),CONVERSION_FORMAT.into());
    for entry in &mut manifest.files {
        if entry.file==CONFIG_FILE { entry.sha256=checksum(&config_path)?; }
    }
    manifest.files.push(FileChecksum {file:CONVERSION_FILE.into(),sha256:checksum(&path)?});
    let path=staging.0.join(MANIFEST_FILE);
    std::fs::write(&path,serde_json::to_vec_pretty(&manifest).map_err(|e|format(e.to_string()))?).map_err(|e|io(&path,e))?;
    if verified_closed_bundle(source)?!=original || checksum(&source.join(MANIFEST_FILE))?!=source_manifest_sha256 {
        return Err(format("source manifest changed during conversion"));
    }
    verified_closed_bundle(&staging.0)?;
    staging.sync()?;
    super::production_checkpoint::publish_new_bundle(&staging.0,target)?;
    Ok(manifest)
}

/// Atomically exchange a converted copy with stopped latest only after checking an independent backup.
/// The old latest is removed after exchange; the verified backup remains the rollback source.
pub fn activate_radius24_bundle(converted:&Path, latest:&Path, backup:&Path)->Result<(),BundleError> {
    let manifest=verified_closed_bundle(converted)?;
    let path=converted.join(CONFIG_FILE);
    let text=std::fs::read_to_string(&path).map_err(|e|io(&path,e))?;
    let value:Value=serde_json::from_str(&text).map_err(|e|io(&path,e))?;
    let output_policy=value["learned_output_policy"].as_str().ok_or_else(||format("converted output policy must be declared"))?;
    let config=config_for_validation(value.clone())?;
    for (key,expected) in ablation_switches(&config) {
        let expected=historical_policy_value(&key,expected,output_policy);
        if manifest.ablation_switches.get(&key)!=Some(&expected) { return Err(format("converted policy differs")); }
    }
    if !manifest.files.iter().any(|entry|entry.file==CONVERSION_FILE) {
        return Err(format("activation requires checksummed radius conversion provenance"));
    }
    let path=converted.join(CONVERSION_FILE);
    let conversion:Radius24Conversion=serde_json::from_slice(&std::fs::read(&path).map_err(|e|io(&path,e))?)
        .map_err(|e|BundleError::Json(path,e.to_string()))?;
    if conversion.format!=CONVERSION_FORMAT || conversion.source_radius!=128
        || conversion.target_radius!=dre_attention::LOCAL_ATTENTION_RADIUS
        || conversion.target_attention_policy!=LOCAL_ATTENTION_POLICY {
        return Err(format("unexpected conversion provenance"));
    }
    let canonical_latest=std::fs::canonicalize(latest).map_err(|e|io(latest,e))?;
    let canonical_backup=std::fs::canonicalize(backup).map_err(|e|io(backup,e))?;
    let canonical_converted=std::fs::canonicalize(converted).map_err(|e|io(converted,e))?;
    if canonical_backup.starts_with(&canonical_latest)||canonical_backup.starts_with(&canonical_converted) {
        return Err(format("activation requires an independent preserved backup outside exchanged directories"));
    }
    for source in [latest,backup] {
        let original=verified_closed_bundle(source)?;
        if checksum(&source.join(MANIFEST_FILE))?!=conversion.source_manifest_sha256
            || original.files!=conversion.source_files {
            return Err(format("latest or preserved backup differs from converted source"));
        }
    }
    for entry in &conversion.source_files {
        if entry.file==CONFIG_FILE { continue; }
        if !manifest.files.iter().any(|actual|actual==entry) {
            return Err(format("converted model/optimizer/tokenizer/resume bytes differ from preserved source"));
        }
    }
    super::production_checkpoint::commit(converted,latest)
}

/// Restore a verified radius128 backup for the old executable, preserving current24 in a new directory.
/// This is stopped-service artifact rollback, never a runtime legacy attention execution path.
pub fn restore_radius128_backup(backup:&Path,latest:&Path,preserve:&Path)->Result<(),BundleError> {
    if preserve.symlink_metadata().is_ok(){return Err(format("rollback preservation output must be new"));}
    let parent=preserve.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent_dir=std::fs::canonicalize(parent).map_err(|e|io(parent,e))?;
    for path in [backup,latest] {
        if parent_dir.starts_with(std::fs::canonicalize(path).map_err(|e|io(path,e))?) {
            return Err(format("rollback preservation must be outside both bundle directories"));
        }
    }
    let original=verified_closed_bundle(backup)?;
    let original_hash=checksum(&backup.join(MANIFEST_FILE))?;
    let path=backup.join(CONFIG_FILE);
    let source_config:Value=serde_json::from_slice(&std::fs::read(&path).map_err(|e|io(&path,e))?)
        .map_err(|e|BundleError::Json(path,e.to_string()))?;
    let converted=converted_value(source_config)?;
    let output_policy=converted["learned_output_policy"].as_str().ok_or_else(||format("backup output policy must be declared"))?;
    let target_config=config_for_validation(converted.clone())?;
    validate_source_policies(&original,&target_config,output_policy)?;
    load_bundle_tokenizer(backup,&target_config,&original)?;
    if read_resume(backup)?.next_step!=original.optimizer_steps{return Err(format("rollback backup clocks differ"));}
    let current=verified_closed_bundle(latest)?;
    let current_hash=checksum(&latest.join(MANIFEST_FILE))?;
    let path=latest.join(CONFIG_FILE);
    let value:Value=serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e|io(&path,e))?)
        .map_err(|e|io(&path,e))?;
    let output_policy=value["learned_output_policy"].as_str().ok_or_else(||format("current output policy must be declared"))?;
    let config=config_for_validation(value.clone())?;
    for (key,expected) in ablation_switches(&config) {
        let expected=historical_policy_value(&key,expected,output_policy);
        if current.ablation_switches.get(&key)!=Some(&expected){return Err(format("current rollback bundle is not fixed24"));}
    }
    let staging=Staging::new(parent)?;
    for name in original.files.iter().map(|entry|entry.file.as_str()).chain(std::iter::once(MANIFEST_FILE)) {
        let from=backup.join(name);let to=staging.0.join(name);
        std::fs::copy(&from,&to).map_err(|e|io(&to,e))?;
    }
    if verified_closed_bundle(&staging.0)?!=original||checksum(&staging.0.join(MANIFEST_FILE))?!=original_hash
        ||verified_closed_bundle(backup)?!=original||checksum(&backup.join(MANIFEST_FILE))?!=original_hash
        ||verified_closed_bundle(latest)?!=current||checksum(&latest.join(MANIFEST_FILE))?!=current_hash {
        return Err(format("rollback source or current generation changed while copying"));
    }
    staging.sync()?;
    super::production_checkpoint::publish_new_bundle(&staging.0,preserve)?;
    super::production_checkpoint::exchange_bundle_directories(preserve,latest)
}

#[cfg(test)]
#[path="radius24_conversion_tests.rs"]
mod tests;
