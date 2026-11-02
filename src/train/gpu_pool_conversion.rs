//! Explicit GPU-pool v3 -> circuit recurrence/final-only scorer policy cutover.
//! Burnpack payload surgery only: no backend or model is initialized. Retained
//! ParamIDs, Adam clocks, resume/RNG/loader bytes and unrelated tensors survive.
use std::collections::BTreeMap;
use std::path::Path;
use burn::store::burn_pack::{Reader, Scalar, Tensor as PackedTensor, Writer};
use burn::tensor::{Bytes, DType, Shape};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::config::{RelationExtractorConfig, CANDIDATE_SELECTION_POLICY, FEEDBACK_POLICY, JOINT_WEIGHTING_POLICY, LEARNED_OUTPUT_POLICY, LOCAL_ATTENTION_POLICY, TRIPLET_MODEL};
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, ablation_switches, checksum, load_bundle_tokenizer};
use super::production_checkpoint::{OPTIMIZER_FILE, commit, publish_new_bundle, read_resume};
use super::radius24_conversion::{Staging, verified_closed_bundle};
use super::triplet_import::{headers, verify_adam};

pub const SOURCE_OUTPUT_POLICY: &str = "whole_triplet_ten_round_gpu_sampled_pool_softfeedback_v3";
pub const SOURCE_SELECTION_POLICY: &str = "gpu_retained_tuple_pool_shared_mlp_v2";
pub const SOURCE_FEEDBACK_POLICY: &str = "gpu_softmax_complete_tuple_mixture_v2";
pub const SOURCE_OBJECTIVE_POLICY: &str = "document_positive_joint_empty_conditional_complement_ten_rounds_v2";
pub const CONVERSION_FILE: &str = "gpu_pool_conversion.json";
pub const CONVERSION_FORMAT: &str = "dre-triplet-circuit-recurrence-final-scorer-2";
const RETIRED: [&str; 3] = ["denoiser.tuple_output.weight", "denoiser.tuple_output.bias", "denoiser.chosen_gate"];
const FEEDBACK_WEIGHT: &str = "denoiser.feedback_context_output.weight";
const FEEDBACK_BIAS: &str = "denoiser.feedback_context_output.bias";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ParameterChange {
    name: String,
    parameter_id: u64,
    old_shape: Vec<usize>,
    new_shape: Vec<usize>,
    optimizer_moments: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Conversion {
    format: String,
    source_manifest_sha256: String,
    source_files: Vec<FileChecksum>,
    optimizer_steps: usize,
    source_output_policy: String,
    target_output_policy: String,
    source_selection_policy: String,
    target_selection_policy: String,
    source_feedback_policy: String,
    target_feedback_policy: String,
    source_objective_policy: String,
    target_objective_policy: String,
    freeze_encoder: bool,
    removed_parameters: Vec<ParameterChange>,
    sliced_parameters: Vec<ParameterChange>,
    preservation: String,
}
fn invalid(error: impl ToString) -> BundleError { BundleError::Format(error.to_string()) }
fn io(path: &Path, error: impl ToString) -> BundleError { BundleError::Io(path.into(), error.to_string()) }
fn read_value(path: &Path) -> Result<Value, BundleError> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e|io(path,e))?).map_err(|e|io(path,e))
}
fn write_json(path: &Path, value: &impl Serialize) -> Result<(), BundleError> {
    std::fs::write(path, serde_json::to_vec_pretty(value).map_err(invalid)?).map_err(|e|io(path,e))
}
pub(crate) fn converted_config(mut value: Value) -> Result<RelationExtractorConfig, BundleError> {
    if value["model"] != TRIPLET_MODEL || value["learned_output_policy"] != SOURCE_OUTPUT_POLICY
        || value["train"]["joint_weighting_policy"] != SOURCE_OBJECTIVE_POLICY {
        return Err(invalid("final scorer migration requires the exact native GPU-pool v3 config/objective"));
    }
    value["learned_output_policy"] = LEARNED_OUTPUT_POLICY.into();
    value["train"]["joint_weighting_policy"] = JOINT_WEIGHTING_POLICY.into();
    RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)
}
fn source_config(dir: &Path, manifest: &BundleManifest) -> Result<RelationExtractorConfig, BundleError> {
    if manifest.phase != 2 || manifest.relation_prior != "uniform"
        || manifest.ablation_switches.get("candidate_selection_policy").map(String::as_str) != Some(SOURCE_SELECTION_POLICY)
        || manifest.ablation_switches.get("selection_local_attention_policy").map(String::as_str) != Some(LOCAL_ATTENTION_POLICY)
        || manifest.ablation_switches.contains_key("gpu_pool_conversion")
        || manifest.files.iter().any(|entry|entry.file == CONVERSION_FILE) {
        return Err(invalid("final scorer migration requires an unmigrated native fixed24 GPU-pool v3 training bundle"));
    }
    let config = converted_config(read_value(&dir.join(CONFIG_FILE))?)?;
    for (key, expected) in ablation_switches(&config) {
        let expected = match key.as_str() {
            "learned_output_policy" => SOURCE_OUTPUT_POLICY.to_owned(),
            "feedback_policy" => SOURCE_FEEDBACK_POLICY.to_owned(),
            "joint_weighting_policy" => serde_json::to_string(SOURCE_OBJECTIVE_POLICY).map_err(invalid)?,
            _ => expected,
        };
        if manifest.ablation_switches.get(&key) != Some(&expected) {
            return Err(invalid(format!("source policy differs: {key}")));
        }
    }
    load_bundle_tokenizer(dir, &config, manifest)?;
    let state = read_resume(dir)?;
    if state.next_step != manifest.optimizer_steps
        || state.recorded_options["freeze_encoder"].as_bool() != Some(config.train.freeze_encoder) {
        return Err(invalid("source resume/manifest clocks or encoder freeze state differ"));
    }
    Ok(config)
}
pub(crate) fn write_pack(path: &Path, tensors: Vec<PackedTensor>, metadata: &BTreeMap<String,String>,
    scalars: &BTreeMap<String,Scalar>) -> Result<(),BundleError> {
    let mut writer=Writer::new(tensors);
    for (key,value) in metadata {writer=writer.with_metadata(key,value);}
    for (key,&value) in scalars {writer=writer.with_scalar(key,value);}
    writer.write_to_file(path).map_err(invalid)
}
pub(crate) struct Pack {
    pub(crate) tensors: Vec<PackedTensor>,
    pub(crate) metadata: BTreeMap<String,String>,
    pub(crate) scalars: BTreeMap<String,Scalar>,
}
impl Pack {
    fn read(file: &Path) -> Result<Self,BundleError> {
        let reader=Reader::from_file_exact(file).map_err(invalid)?;
        let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
        Ok(Self{tensors:reader.into_tensors().map_err(invalid)?,metadata,scalars})
    }
    pub(crate) fn write(self,file:&Path)->Result<(),BundleError> {write_pack(file,self.tensors,&self.metadata,&self.scalars)}
}
/// Remove the obsolete tenth feedback coordinate without numeric conversion.
/// Weight rows are strided, so a flat prefix would retain the wrong coordinates.
fn slice_feedback(tensor: &PackedTensor, old_shape: &[usize]) -> Result<PackedTensor,BundleError> {
    if tensor.dtype!=DType::F32 || tensor.shape.as_slice()!=old_shape || !matches!(old_shape,[32,10]|[10]) {
        return Err(invalid(format!("expected exact F32 feedback shape: {}",tensor.name)));
    }
    let old=tensor.to_bytes().map_err(invalid)?;
    let rows=if old_shape.len()==2 {32}else{1};
    if old.len()!=rows*40 {return Err(invalid("feedback payload size differs"));}
    let mut bytes=Vec::with_capacity(rows*36);
    for row in old.chunks_exact(40) {bytes.extend_from_slice(&row[..36]);}
    let shape=if old_shape.len()==2 {vec![32,9]}else{vec![9]};
    Ok(PackedTensor::new(tensor.name.clone(),tensor.dtype,Shape::from(shape),tensor.param_id,Bytes::from_elems(bytes)))
}
fn final_scorer_packs(source:&Path,hidden:usize)->Result<(Pack,Pack,Vec<ParameterChange>,Vec<ParameterChange>),BundleError> {
    cutover_final_scorer_packs(Pack::read(&source.join(WEIGHTS_FILE))?,Pack::read(&source.join(OPTIMIZER_FILE))?,hidden)
}
/// Shared exact structural cutover for explicit historical importers that have
/// already supplied the current tuple-input logP row and scalar scoring head.
pub(crate) fn cutover_final_scorer_packs(mut model:Pack,mut optimizer:Pack,hidden:usize)->Result<(Pack,Pack,Vec<ParameterChange>,Vec<ParameterChange>),BundleError> {
    let before=headers(&model.tensors)?;
    let tuple=before.get("denoiser.tuple_input.weight").ok_or_else(||invalid("source lacks tuple input"))?;
    if tuple.0.as_slice()!=[5*hidden+9,hidden] || tuple.1!=DType::F32 {return Err(invalid("source tuple input is not GPU-pool v3"));}
    verify_adam(&optimizer.metadata,&optimizer.scalars,&optimizer.tensors,&before)?;
    let mut removed=Vec::new();let mut sliced=Vec::new();
    for (name,shape,drop) in [
        (RETIRED[0],vec![hidden,hidden],true),(RETIRED[1],vec![hidden],true),(RETIRED[2],vec![1],true),
        (FEEDBACK_WEIGHT,vec![32,10],false),(FEEDBACK_BIAS,vec![10],false),
    ] {
        let index=model.tensors.iter().position(|tensor|tensor.name==name).ok_or_else(||invalid(format!("source lacks {name}")))?;
        let tensor=&model.tensors[index];
        if tensor.shape.as_slice()!=shape.as_slice() || tensor.dtype!=DType::F32 {return Err(invalid(format!("source shape/dtype differs: {name}")));}
        let id=tensor.param_id.ok_or_else(||invalid("missing parameter ID"))?;
        let moment_names=if optimizer.metadata.contains_key(&id.to_string()) {
            ["moment_1","moment_2"].into_iter().map(|field|format!("{id}.momentum.{field}")).collect::<Vec<_>>()
        }else{Vec::new()};
        let new_shape=if drop {Vec::new()}else if shape.len()==2 {vec![32,9]}else{vec![9]};
        if drop {
            model.tensors.remove(index);
            optimizer.tensors.retain(|tensor|tensor.param_id!=Some(id));
            optimizer.metadata.remove(&id.to_string());
            optimizer.scalars.remove(&format!("{id}.__rank"));optimizer.scalars.remove(&format!("{id}.momentum.time"));
        }else{
            model.tensors[index]=slice_feedback(&model.tensors[index],&shape)?;
            for name in &moment_names {
                let index=optimizer.tensors.iter().position(|tensor|tensor.name==*name).ok_or_else(||invalid("feedback Adam moment missing"))?;
                optimizer.tensors[index]=slice_feedback(&optimizer.tensors[index],&shape)?;
            }
        }
        let change=ParameterChange{name:name.into(),parameter_id:id,old_shape:shape,new_shape,optimizer_moments:moment_names};
        if drop {removed.push(change);}else{sliced.push(change);}
    }
    verify_adam(&optimizer.metadata,&optimizer.scalars,&optimizer.tensors,&headers(&model.tensors)?)?;
    Ok((model,optimizer,removed,sliced))
}
fn verify_exact_pack(expected:Pack,actual:Pack)->Result<(),BundleError> {
    if expected.metadata!=actual.metadata || expected.scalars!=actual.scalars || expected.tensors.len()!=actual.tensors.len() {
        return Err(invalid("converted packed inventory/metadata/Adam clocks differ"));
    }
    let by_name:BTreeMap<_,_>=actual.tensors.iter().map(|tensor|(tensor.name.as_str(),tensor)).collect();
    if by_name.len()!=actual.tensors.len() {return Err(invalid("duplicate converted tensor name"));}
    for old in expected.tensors {
        let new=by_name.get(old.name.as_str()).ok_or_else(||invalid(format!("converted tensor missing: {}",old.name)))?;
        if old.param_id!=new.param_id || old.dtype!=new.dtype || old.shape!=new.shape || old.to_bytes().map_err(invalid)?!=new.to_bytes().map_err(invalid)? {
            return Err(invalid(format!("converted tensor differs from exact drop/slice: {}",old.name)));
        }
    }
    Ok(())
}
fn verify_conversion_packs(source:&Path,target:&Path,conversion:&Conversion,hidden:usize)->Result<(),BundleError> {
    let (model,optimizer,removed,sliced)=final_scorer_packs(source,hidden)?;
    if conversion.removed_parameters!=removed || conversion.sliced_parameters!=sliced {return Err(invalid("conversion parameter/Adam provenance differs"));}
    verify_exact_pack(model,Pack::read(&target.join(WEIGHTS_FILE))?)?;
    verify_exact_pack(optimizer,Pack::read(&target.join(OPTIMIZER_FILE))?)
}

/// Publish an independent preserved copy. Old F1 remains byte-identical until
/// native resume clears only the incomparable candidate-selection fields.
pub fn migrate_triplet_gpu_pool(source:&Path,target:&Path)->Result<BundleManifest,BundleError> {
    if target.symlink_metadata().is_ok() {return Err(invalid("migration output must be a new directory"));}
    let original=verified_closed_bundle(source)?;let source_manifest_sha256=checksum(&source.join(MANIFEST_FILE))?;
    let parent=target.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e|io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e|io(source,e))?) {
        return Err(invalid("migration output must be outside the immutable source directory"));
    }
    let config=source_config(source,&original)?;let staging=Staging::new(parent)?;
    for entry in &original.files {
        if matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) {continue;}
        let to=staging.0.join(&entry.file);std::fs::copy(source.join(&entry.file),&to).map_err(|e|io(&to,e))?;
        if checksum(&to)?!=entry.sha256 {return Err(invalid(format!("source changed while copying {}",entry.file)));}
    }
    write_json(&staging.0.join(CONFIG_FILE),&config)?;
    let (model,optimizer,removed_parameters,sliced_parameters)=final_scorer_packs(source,config.denoiser.hidden)?;
    model.write(&staging.0.join(WEIGHTS_FILE))?;optimizer.write(&staging.0.join(OPTIMIZER_FILE))?;
    let conversion=Conversion{
        format:CONVERSION_FORMAT.into(),source_manifest_sha256:source_manifest_sha256.clone(),source_files:original.files.clone(),optimizer_steps:original.optimizer_steps,
        source_output_policy:SOURCE_OUTPUT_POLICY.into(),target_output_policy:LEARNED_OUTPUT_POLICY.into(),
        source_selection_policy:SOURCE_SELECTION_POLICY.into(),target_selection_policy:CANDIDATE_SELECTION_POLICY.into(),
        source_feedback_policy:SOURCE_FEEDBACK_POLICY.into(),target_feedback_policy:FEEDBACK_POLICY.into(),
        source_objective_policy:SOURCE_OBJECTIVE_POLICY.into(),target_objective_policy:JOINT_WEIGHTING_POLICY.into(),
        freeze_encoder:config.train.freeze_encoder,removed_parameters,sliced_parameters,
        preservation:"only retired tuple_output/chosen_gate parameters and their Adam records removed; feedback output/moments retain exact first nine coordinates; retained ParamIDs/Adam clocks, all other payloads, tokenizer, transfer and resume/RNG/loader/schedule/freeze unchanged; only incomparable F1 resets on native resume".into(),
    };
    write_json(&staging.0.join(CONVERSION_FILE),&conversion)?;
    let mut manifest=original.clone();
    manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("gpu_pool_conversion".into(),CONVERSION_FORMAT.into());
    // SOURCE_SELECTION_POLICY deliberately survives until the native F1 reset.
    for entry in &mut manifest.files {
        if matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) {entry.sha256=checksum(&staging.0.join(&entry.file))?;}
    }
    manifest.files.push(FileChecksum{file:CONVERSION_FILE.into(),sha256:checksum(&staging.0.join(CONVERSION_FILE))?});
    write_json(&staging.0.join(MANIFEST_FILE),&manifest)?;
    if verified_closed_bundle(source)?!=original || checksum(&source.join(MANIFEST_FILE))?!=source_manifest_sha256 {return Err(invalid("source changed during final scorer migration"));}
    verified_closed_bundle(&staging.0)?;staging.sync()?;publish_new_bundle(&staging.0,target)?;Ok(manifest)
}

/// Stopped-service atomic activation after exact source/backup and tensor checks.
pub fn activate_gpu_pool_bundle(converted:&Path,latest:&Path,backup:&Path)->Result<(),BundleError> {
    let manifest=verified_closed_bundle(converted)?;
    let config=RelationExtractorConfig::from_bundle_value(read_value(&converted.join(CONFIG_FILE))?).map_err(BundleError::Config)?;
    for (key,expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key)!=Some(&expected) {return Err(invalid(format!("converted policy differs: {key}")));}
    }
    if manifest.ablation_switches.get("gpu_pool_conversion").map(String::as_str)!=Some(CONVERSION_FORMAT)
        || manifest.ablation_switches.get("candidate_selection_policy").map(String::as_str)!=Some(SOURCE_SELECTION_POLICY)
        || !manifest.files.iter().any(|entry|entry.file==CONVERSION_FILE) {return Err(invalid("activation requires checksummed final scorer conversion and pending selection reset"));}
    let conversion:Conversion=serde_json::from_value(read_value(&converted.join(CONVERSION_FILE))?).map_err(invalid)?;
    if conversion.format!=CONVERSION_FORMAT || conversion.source_output_policy!=SOURCE_OUTPUT_POLICY || conversion.target_output_policy!=LEARNED_OUTPUT_POLICY
        || conversion.source_selection_policy!=SOURCE_SELECTION_POLICY || conversion.target_selection_policy!=CANDIDATE_SELECTION_POLICY
        || conversion.source_feedback_policy!=SOURCE_FEEDBACK_POLICY || conversion.target_feedback_policy!=FEEDBACK_POLICY
        || conversion.source_objective_policy!=SOURCE_OBJECTIVE_POLICY || conversion.target_objective_policy!=JOINT_WEIGHTING_POLICY
        || conversion.freeze_encoder!=config.train.freeze_encoder || conversion.optimizer_steps!=manifest.optimizer_steps {return Err(invalid("unexpected final scorer conversion provenance"));}
    let canonical:Vec<_>=[converted,latest,backup].into_iter().map(|path|std::fs::canonicalize(path).map_err(|e|io(path,e))).collect::<Result<_,_>>()?;
    for i in 0..canonical.len() {for j in 0..i {
        if canonical[i].starts_with(&canonical[j]) || canonical[j].starts_with(&canonical[i]) {return Err(invalid("activation requires three independent nonnested bundles"));}
    }}
    for source in [latest,backup] {
        let original=verified_closed_bundle(source)?;let original_config=source_config(source,&original)?;
        if checksum(&source.join(MANIFEST_FILE))?!=conversion.source_manifest_sha256 || original.files!=conversion.source_files
            || serde_json::to_value(original_config).map_err(invalid)?!=serde_json::to_value(&config).map_err(invalid)? {return Err(invalid("latest or independent backup differs from exact converted source"));}
    }
    if manifest.files.len()!=conversion.source_files.len()+1 {return Err(invalid("converted bundle inventory differs"));}
    for entry in &conversion.source_files {
        if !matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) && !manifest.files.iter().any(|actual|actual==entry) {return Err(invalid("converted tokenizer/transfer/resume differs from source"));}
    }
    verify_conversion_packs(backup,converted,&conversion,config.denoiser.hidden)?;
    load_bundle_tokenizer(converted,&config,&manifest)?;
    if read_resume(converted)?.next_step!=manifest.optimizer_steps {return Err(invalid("converted resume clocks differ"));}
    commit(converted,latest)
}

/// Read-only saved-update evidence with native full-width counters; no GPU/model.
pub fn observe_saved_gpu_pool_update(latest:&Path,baseline:&Path,options_path:&Path)->Result<Value,BundleError> {
    let original=verified_closed_bundle(baseline)?;let old=read_resume(baseline)?;
    if original.phase!=2 || original.relation_prior!="uniform" || original.optimizer_steps!=old.next_step
        || original.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(LEARNED_OUTPUT_POLICY)
        || original.ablation_switches.get("selection_local_attention_policy").map(String::as_str)!=Some(LOCAL_ATTENTION_POLICY) {
        return Err(invalid("observer baseline requires an already migrated final scorer training bundle"));
    }
    let selection=original.ablation_switches.get("candidate_selection_policy").map(String::as_str);
    if selection!=Some(CANDIDATE_SELECTION_POLICY) && !(selection==Some(SOURCE_SELECTION_POLICY)
        && original.ablation_switches.get("gpu_pool_conversion").map(String::as_str)==Some(CONVERSION_FORMAT)
        && original.files.iter().any(|entry|entry.file==CONVERSION_FILE)) {
        return Err(invalid("observer baseline selection identity differs"));
    }
    let expected_config=RelationExtractorConfig::from_bundle_value(read_value(&baseline.join(CONFIG_FILE))?).map_err(BundleError::Config)?;
    if old.recorded_options["freeze_encoder"].as_bool()!=Some(expected_config.train.freeze_encoder) {
        return Err(invalid("observer baseline freeze identity differs"));
    }
    for (key,expected) in ablation_switches(&expected_config) {
        if original.ablation_switches.get(&key)!=Some(&expected) {return Err(invalid(format!("observer baseline policy differs: {key}")));}
    }
    load_bundle_tokenizer(baseline,&expected_config,&original)?;
    let manifest=verified_closed_bundle(latest)?;let manifest_hash=checksum(&latest.join(MANIFEST_FILE))?;
    let config=RelationExtractorConfig::from_bundle_value(read_value(&latest.join(CONFIG_FILE))?).map_err(BundleError::Config)?;
    for (key,expected) in ablation_switches(&config) {if manifest.ablation_switches.get(&key)!=Some(&expected) {return Err(invalid(format!("saved policy differs: {key}")));}}
    let options:super::production_loop::ProductionOptions=serde_json::from_value(read_value(options_path)?).map_err(invalid)?;
    let state=read_resume(latest)?;
    if manifest.ablation_switches.get("candidate_selection_policy").map(String::as_str)!=Some(CANDIDATE_SELECTION_POLICY)
        || config.train.freeze_encoder || options.freeze_encoder || options.output.join("latest")!=latest
        || serde_json::to_value(&expected_config).map_err(invalid)?!=serde_json::to_value(&config).map_err(invalid)?
        || state.recorded_options!=old.recorded_options || state.recorded_options!=serde_json::to_value(&options).map_err(invalid)?
        || state.rng_seed!=old.rng_seed || state.total_steps!=old.total_steps || state.next_step<=old.next_step || state.next_step!=manifest.optimizer_steps
        || state.consumed_tokens<=old.consumed_tokens || state.elapsed_seconds<=old.elapsed_seconds || state.loader.is_null() || state.loader.get("config")!=old.loader.get("config") {
        return Err(invalid("saved update must preserve inherited options/output/freeze=false/schedule/loader and advance native clocks"));
    }
    let model_before=checksum(&baseline.join(WEIGHTS_FILE))?;let model_after=checksum(&latest.join(WEIGHTS_FILE))?;
    let optimizer_before=checksum(&baseline.join(OPTIMIZER_FILE))?;let optimizer_after=checksum(&latest.join(OPTIMIZER_FILE))?;
    if model_before==model_after || optimizer_before==optimizer_after {return Err(invalid("real saved update must change model and optimizer payload hashes"));}
    let model=Pack::read(&latest.join(WEIGHTS_FILE))?;let optimizer=Pack::read(&latest.join(OPTIMIZER_FILE))?;
    let current_headers=headers(&model.tensors)?;
    verify_adam(&optimizer.metadata,&optimizer.scalars,&optimizer.tensors,&current_headers)?;
    let baseline_model=Pack::read(&baseline.join(WEIGHTS_FILE))?;let baseline_headers=headers(&baseline_model.tensors)?;
    if baseline_headers!=current_headers || RETIRED.iter().any(|name|baseline_headers.contains_key(*name))
        || baseline_headers.get(FEEDBACK_WEIGHT).map(|entry|entry.0.as_slice())!=Some([32,9].as_slice())
        || baseline_headers.get(FEEDBACK_BIAS).map(|entry|entry.0.as_slice())!=Some([9].as_slice()) {
        return Err(invalid("observer requires identical retained final scorer ParamIDs/shapes and no retired tensors"));
    }
    let before=Pack::read(&baseline.join(OPTIMIZER_FILE))?;
    verify_adam(&before.metadata,&before.scalars,&before.tensors,&baseline_headers)?;
    let mut advanced=0usize;
    for id in optimizer.metadata.keys() {
        let key=format!("{id}.momentum.time");
        let now=optimizer.scalars.get(&key).copied().and_then(|value|usize::try_from(value).ok()).ok_or_else(||invalid("invalid Adam clock"))?;
        let was=before.scalars.get(&key).copied().and_then(|value|usize::try_from(value).ok()).unwrap_or(0);
        if now<was {return Err(invalid("retained Adam clock moved backwards"));}
        if now>was {advanced+=1;}
    }
    if advanced==0 {return Err(invalid("no retained/new Adam clock advanced"));}
    if checksum(&latest.join(MANIFEST_FILE))?!=manifest_hash || verified_closed_bundle(latest)?!=manifest {return Err(invalid("latest changed while observing saved update; no mixed-generation evidence"));}
    let elapsed=state.elapsed_seconds-old.elapsed_seconds;let updates=state.next_step-old.next_step;
    Ok(serde_json::json!({"passed":true,"latest":latest,"baseline":baseline,"next_step_before":old.next_step,"next_step_after":state.next_step,
        "consumed_tokens_before":old.consumed_tokens,"consumed_tokens_after":state.consumed_tokens,"freeze_encoder":false,"inherited_options_unchanged":true,
        "model_sha256_before":model_before,"model_sha256_after":model_after,"optimizer_sha256_before":optimizer_before,"optimizer_sha256_after":optimizer_after,
        "advanced_adam_parameters":advanced,"elapsed_seconds":elapsed,"saved_updates_per_hour":3600.0*updates as f64/elapsed,
        "manifest_sha256":manifest_hash,"selection_policy":CANDIDATE_SELECTION_POLICY,
        "scope":"read-only real saved-update/Adam advancement and native elapsed rate; not extraction quality or peak memory"}))
}

#[cfg(test)]
#[path="gpu_pool_conversion_tests.rs"]
mod tests;
