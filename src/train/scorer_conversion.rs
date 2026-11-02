//! Explicit pre-scorer triplet -> final-only scorer preserved-copy migration.
//! Retained IDs/values/clocks survive; old tuple feedback is explicitly removed.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use burn::module::ParamId;
use burn::store::burn_pack::{Reader, Tensor as PackedTensor};
use burn::tensor::Device;
use serde_json::{Value, json};
use crate::config::{RelationExtractorConfig, LEARNED_OUTPUT_POLICY, TRIPLET_MODEL};
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE,
    WEIGHTS_FILE, ablation_switches, checksum, load_bundle_tokenizer};
use super::production_checkpoint::{OPTIMIZER_FILE, publish_new_bundle, read_resume};
use super::radius24_conversion::{Staging, verified_closed_bundle};
use super::triplet_import::{headers, verify_adam};

pub const CONVERSION_FILE: &str = "shared_scorer_conversion.json";
pub const CONVERSION_FORMAT: &str = "dre-triplet-pre-scorer-to-final-scorer-conversion-3";
pub const SOURCE_OUTPUT_POLICY: &str = "whole_triplet_ten_round_continuous_m16_z16_v1";
const SOURCE_SELECTION_POLICY: &str = "terminal_valid_positive_branch_then_raw_map_v1";
pub(crate) const SOURCE_FEEDBACK_POLICY: &str = "continuous_joint_raw_event_evidence_v1";
pub(crate) const SOURCE_OBJECTIVE_POLICY: &str = "document_positive_joint_empty_conditional_complement_ten_rounds_v2";
const SCORE_NAMES: [&str; 2] = ["denoiser.scoring_output.weight", "denoiser.scoring_output.bias"];
fn invalid(message: impl ToString) -> BundleError { BundleError::Format(message.to_string()) }
fn io(path: &Path, error: impl ToString) -> BundleError { BundleError::Io(path.into(),error.to_string()) }

/// This is the only configuration upgrade; native deserialization never calls it.
pub(crate) fn converted_config(mut value: Value) -> Result<RelationExtractorConfig, BundleError> {
    if value["model"] != TRIPLET_MODEL || value["learned_output_policy"] != SOURCE_OUTPUT_POLICY {
        return Err(invalid("scorer migration requires the original pre-scorer whole-triplet identity"));
    }
    let train = value.get_mut("train").and_then(Value::as_object_mut).ok_or_else(||invalid("missing source train config"))?;
    if train.contains_key("candidate_score_loss_weight") { return Err(invalid("source already declares a scorer objective")); }
    let weight = train.remove("tuple_ranking_loss_weight").ok_or_else(||invalid("source lacks tuple_ranking_loss_weight"))?;
    train.insert("candidate_score_loss_weight".into(),weight);
    if train.get("joint_weighting_policy").and_then(Value::as_str) != Some(SOURCE_OBJECTIVE_POLICY) {
        return Err(invalid("unsupported pre-scorer objective policy"));
    }
    train.insert("joint_weighting_policy".into(),crate::config::JOINT_WEIGHTING_POLICY.into());
    value["learned_output_policy"] = LEARNED_OUTPUT_POLICY.into();
    RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)
}

fn extend_tensors(mut source: Vec<PackedTensor>, target: Vec<dre_encoder::ParameterShape>) -> Result<(Vec<PackedTensor>, Value), BundleError> {
    let mut before = headers(&source)?;
    let count=target.len();
    let expected:BTreeMap<_,_>=target.into_iter().map(|tensor|(tensor.path,tensor.shape)).collect();
    if expected.len()!=count{return Err(invalid("duplicate current schema tensor path"));}
    if let Some(new_shape)=expected.get("denoiser.tuple_input.weight") {
        if new_shape.len()!=2 || new_shape[0]!=5*new_shape[1]+9 {return Err(invalid("current tuple input lacks appended logP row"));}
        let old_shape=vec![new_shape[0]-1,new_shape[1]];
        let index=source.iter().position(|tensor|tensor.name=="denoiser.tuple_input.weight").ok_or_else(||invalid("source lacks tuple_input"))?;
        source[index]=append_zero_row(&source[index],&old_shape)?;
        before=headers(&source)?;
    }
    let source_ids: BTreeSet<_> = before.values().map(|(_,_,id)|*id).collect();
    if SCORE_NAMES.iter().any(|name|before.contains_key(*name)) || expected.len() != before.len()+2 {
        return Err(invalid("source must lack exactly the two new scorer tensors, with no dropped or extra tensors"));
    }
    for (name,(shape,dtype,_)) in &before {
        let Some(new_shape) = expected.get(name) else { return Err(invalid(format!("unexpected source tensor {name}"))); };
        if shape.as_slice() != new_shape.as_slice() || *dtype != burn::tensor::DType::F32 { return Err(invalid(format!("source shape/dtype differs: {name}"))); }
    }
    let mut new_ids = BTreeSet::new();
    let mut added = Vec::new();
    for name in SCORE_NAMES {
        let shape=expected.get(name).ok_or_else(||invalid(format!("missing target scorer tensor {name}")))?;
        let bytes=shape.iter().try_fold(4usize,|bytes,&dimension|bytes.checked_mul(dimension))
            .ok_or_else(||invalid("scorer tensor byte size overflows"))?;
        // Preserve every source identity; only the tiny new scalar output is materialized.
        let id = loop { let id=ParamId::new().val(); if !source_ids.contains(&id) && new_ids.insert(id) { break id; } };
        let tensor=PackedTensor::new(name.to_owned(),burn::tensor::DType::F32,burn::tensor::Shape::from(shape.clone()),Some(id),
            burn::tensor::Bytes::from_elems(vec![0.0f32;bytes/4]));
        added.push(json!({"name":name,"shape":tensor.shape.to_vec(),"dtype":"F32","param_id":id,
            "initialization":"zeros","optimizer":"fresh_lazy_Adam_no_state_until_first_gradient_then_time_1"}));
        source.push(tensor);
    }
    headers(&source)?;
    Ok((source,json!(added)))
}

fn append_zero_row(tensor: &PackedTensor, old_shape: &[usize]) -> Result<PackedTensor, BundleError> {
    use burn::tensor::{Bytes,DType,Shape};
    if tensor.dtype != DType::F32 || tensor.shape.as_slice() != old_shape || old_shape.len() != 2 {
        return Err(invalid(format!("expected old F32 tuple-input/moment shape: {}",tensor.name)));
    }
    let row_bytes=old_shape[1].checked_mul(4).ok_or_else(||invalid("tuple row size overflows"))?;
    let old=tensor.to_bytes().map_err(invalid)?;
    let mut bytes=Vec::with_capacity(old.len().checked_add(row_bytes).ok_or_else(||invalid("expanded tuple size overflows"))?);
    bytes.extend_from_slice(&old);bytes.resize(bytes.len()+row_bytes,0);
    Ok(PackedTensor::new(tensor.name.clone(),tensor.dtype,Shape::new([old_shape[0]+1,old_shape[1]]),tensor.param_id,Bytes::from_elems(bytes)))
}

/// Publish a new directory only. No GPU, optimizer step, source rewrite, or schedule restart.
pub fn migrate_triplet_scorer(source: &Path, target: &Path) -> Result<BundleManifest, BundleError> {
    if target.symlink_metadata().is_ok() { return Err(invalid("migration output must be a new directory")); }
    let original=verified_closed_bundle(source)?;
    let source_manifest_sha256=checksum(&source.join(MANIFEST_FILE))?;
    let parent=target.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e|io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e|io(source,e))?) {
        return Err(invalid("migration output must be outside the immutable source directory"));
    }
    if original.phase!=2 || original.relation_prior!="uniform"
        || original.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(SOURCE_OUTPUT_POLICY)
        || original.ablation_switches.get("terminal_decision_policy").map(String::as_str)!=Some(SOURCE_SELECTION_POLICY)
        || original.ablation_switches.contains_key("candidate_selection_policy")
        || original.files.iter().any(|entry|entry.file==CONVERSION_FILE) {
        return Err(invalid("migration requires an unmigrated native pre-scorer training bundle"));
    }
    let config_path=source.join(CONFIG_FILE);
    let value:Value=serde_json::from_slice(&std::fs::read(&config_path).map_err(|e|io(&config_path,e))?).map_err(|e|io(&config_path,e))?;
    let config=converted_config(value)?;
    for (key,expected) in ablation_switches(&config) {
        let expected=match key.as_str() {
            "learned_output_policy"=>SOURCE_OUTPUT_POLICY.to_owned(),
            "feedback_policy"=>SOURCE_FEEDBACK_POLICY.to_owned(),
            "joint_weighting_policy"=>serde_json::to_string(SOURCE_OBJECTIVE_POLICY).map_err(invalid)?,
            _=>expected,
        };
        if original.ablation_switches.get(&key)!=Some(&expected) { return Err(invalid(format!("source policy differs: {key}"))); }
    }
    load_bundle_tokenizer(source,&config,&original)?;
    if read_resume(source)?.next_step!=original.optimizer_steps { return Err(invalid("source resume/manifest clocks differ")); }
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(invalid)?;
    let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
    let tensors=reader.into_tensors().map_err(invalid)?;
    let before=headers(&tensors)?;
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(invalid)?;
    let optimizer_metadata=optimizer.metadata().clone();let optimizer_scalars=optimizer.scalars().clone();
    let mut optimizer_tensors=optimizer.into_tensors().map_err(invalid)?;
    verify_adam(&optimizer_metadata,&optimizer_scalars,&optimizer_tensors,&before)?;
    // Reuse the architecture's lazy shape visitor, not collect()/val(), so the
    // large encoder/head weights are not materialized merely to inspect metadata.
    // Explicit ndarray initialization keeps even eager constructor constants on CPU.
    let model=config.init(&Device::ndarray()).map_err(invalid)?;
    let mut schema=dre_encoder::parameter_shapes(&model);drop(model);
    // Validate the historical intermediate inventory before applying the same
    // native record cutover as trained GPU-pool checkpoints.
    for tensor in &mut schema {
        if tensor.path=="denoiser.feedback_context_output.weight" {tensor.shape=vec![32,10];}
        if tensor.path=="denoiser.feedback_context_output.bias" {tensor.shape=vec![10];}
    }
    for (path,shape) in [
        ("denoiser.tuple_output.weight",vec![config.denoiser.hidden,config.denoiser.hidden]),
        ("denoiser.tuple_output.bias",vec![config.denoiser.hidden]),
        ("denoiser.chosen_gate",vec![1]),
    ] {schema.push(dre_encoder::ParameterShape{path:path.into(),shape});}
    let (tensors,added)=extend_tensors(tensors,schema)?;
    let mut expanded_moments=Vec::new();
    let (old_shape,_,tuple_id)=before.get("denoiser.tuple_input.weight").ok_or_else(||invalid("source lacks tuple input"))?;
    if optimizer_metadata.contains_key(&tuple_id.to_string()) {
        for field in ["moment_1","moment_2"] {
            let name=format!("{tuple_id}.momentum.{field}");
            let index=optimizer_tensors.iter().position(|tensor|tensor.name==name).ok_or_else(||invalid("source tuple Adam moment missing"))?;
            optimizer_tensors[index]=append_zero_row(&optimizer_tensors[index],old_shape)?;
            expanded_moments.push(name);
        }
    }
    verify_adam(&optimizer_metadata,&optimizer_scalars,&optimizer_tensors,&headers(&tensors)?)?;
    let (model_pack,optimizer_pack,removed,sliced)=super::gpu_pool_conversion::cutover_final_scorer_packs(
        super::gpu_pool_conversion::Pack{tensors,metadata,scalars},
        super::gpu_pool_conversion::Pack{tensors:optimizer_tensors,metadata:optimizer_metadata,scalars:optimizer_scalars},
        config.denoiser.hidden)?;
    let staging=Staging::new(parent)?;
    for entry in &original.files {
        if matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE) {continue;}
        let path=staging.0.join(&entry.file);
        std::fs::copy(source.join(&entry.file),&path).map_err(|e|io(&path,e))?;
        if checksum(&path)?!=entry.sha256 { return Err(invalid(format!("source changed while copying {}",entry.file))); }
    }
    model_pack.write(&staging.0.join(WEIGHTS_FILE))?;
    optimizer_pack.write(&staging.0.join(OPTIMIZER_FILE))?;
    let path=staging.0.join(CONFIG_FILE);
    std::fs::write(&path,serde_json::to_vec_pretty(&config).map_err(invalid)?).map_err(|e|io(&path,e))?;
    let provenance=json!({"format":CONVERSION_FORMAT,"source_manifest_sha256":source_manifest_sha256,
        "source_files":original.files,"source_optimizer_steps":original.optimizer_steps,"added_tensors":added,
        "tuple_input_logp":{"parameter_id":tuple_id,"old_shape":old_shape,"new_shape":[5*config.denoiser.hidden+9,config.denoiser.hidden],"optimizer_moments":expanded_moments,"appended_row":"zero"},
        "removed_parameters":removed,"sliced_parameters":sliced,
        "preservation":"retained ParamIDs/payloads, exact old tuple-input prefix and zero logP row; retired tuple feedback and its Adam removed; nine contextual gate columns/moments under same IDs/clocks; resume RNG/loader/encoder freeze/schedule unchanged",
        "selection":"old best/latest F1 incomparable; cleared by native resume policy transition only"});
    let path=staging.0.join(CONVERSION_FILE);
    std::fs::write(&path,serde_json::to_vec_pretty(&provenance).map_err(invalid)?).map_err(|e|io(&path,e))?;
    let mut manifest=original.clone();
    manifest.ablation_switches.remove("terminal_decision_policy");
    manifest.ablation_switches.insert("learned_output_policy".into(),LEARNED_OUTPUT_POLICY.into());
    manifest.ablation_switches.insert("feedback_policy".into(),crate::config::FEEDBACK_POLICY.into());
    manifest.ablation_switches.insert("joint_weighting_policy".into(),serde_json::to_string(crate::config::JOINT_WEIGHTING_POLICY).map_err(invalid)?);
    manifest.ablation_switches.insert("scorer_conversion".into(),CONVERSION_FORMAT.into());
    // Deliberately no current candidate_selection_policy: first resume must reset old F1.
    for entry in &mut manifest.files {
        if matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) {entry.sha256=checksum(&staging.0.join(&entry.file))?;}
    }
    manifest.files.push(FileChecksum{file:CONVERSION_FILE.into(),sha256:checksum(&path)?});
    let path=staging.0.join(MANIFEST_FILE);
    std::fs::write(&path,serde_json::to_vec_pretty(&manifest).map_err(invalid)?).map_err(|e|io(&path,e))?;
    if verified_closed_bundle(source)?!=original || checksum(&source.join(MANIFEST_FILE))?!=source_manifest_sha256 {
        return Err(invalid("source changed during migration"));
    }
    verified_closed_bundle(&staging.0)?;staging.sync()?;
    publish_new_bundle(&staging.0,target)?;
    Ok(manifest)
}

#[cfg(test)]
#[path="scorer_conversion_tests.rs"]
mod tests;
