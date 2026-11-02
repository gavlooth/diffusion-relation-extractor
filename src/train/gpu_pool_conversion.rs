//! Explicit current-scorer -> GPU sampled-pool/soft-feedback policy cutover.
//! No backend is initialized. Append only one zero tuple-input row and matching
//! existing Adam moment rows; every ParamID, old tensor prefix and clock survives.
use std::path::Path;
use burn::store::burn_pack::{Reader, Tensor as PackedTensor, Writer};
use burn::tensor::{Bytes, DType, Shape};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::config::{RelationExtractorConfig, CANDIDATE_SELECTION_POLICY, FEEDBACK_POLICY, LEARNED_OUTPUT_POLICY, LOCAL_ATTENTION_POLICY, TRIPLET_MODEL};
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, ablation_switches, checksum, load_bundle_tokenizer};
use super::production_checkpoint::{OPTIMIZER_FILE, commit, publish_new_bundle, read_resume};
use super::radius24_conversion::{Staging, verified_closed_bundle};
use super::triplet_import::{headers, verify_adam};

pub const SOURCE_OUTPUT_POLICY: &str = "whole_triplet_ten_round_shared_candidate_mlp_v2";
pub const SOURCE_SELECTION_POLICY: &str = "shared_mlp_triplet_candidate_projection_v1";
pub const SOURCE_FEEDBACK_POLICY: &str = "continuous_joint_raw_event_evidence_v1";
pub const CONVERSION_FILE: &str = "gpu_pool_conversion.json";
pub const CONVERSION_FORMAT: &str = "dre-triplet-gpu-sampled-pool-logp-softfeedback-1";
const TUPLE_WEIGHT: &str = "denoiser.tuple_input.weight";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct ExpandedTupleInput {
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
    freeze_encoder: bool,
    tuple_input: ExpandedTupleInput,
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
    if value["model"] != TRIPLET_MODEL || value["learned_output_policy"] != SOURCE_OUTPUT_POLICY {
        return Err(invalid("GPU pool migration requires the exact current shared-scorer v2 identity"));
    }
    value["learned_output_policy"] = LEARNED_OUTPUT_POLICY.into();
    RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)
}
fn source_config(dir: &Path, manifest: &BundleManifest) -> Result<RelationExtractorConfig, BundleError> {
    if manifest.phase != 2 || manifest.relation_prior != "uniform"
        || manifest.ablation_switches.get("candidate_selection_policy").map(String::as_str) != Some(SOURCE_SELECTION_POLICY)
        || manifest.ablation_switches.get("selection_local_attention_policy").map(String::as_str) != Some(LOCAL_ATTENTION_POLICY)
        || manifest.files.iter().any(|entry|entry.file == CONVERSION_FILE)
        || manifest.ablation_switches.contains_key("gpu_pool_conversion") {
        return Err(invalid("GPU pool migration requires an unmigrated native fixed24 shared-scorer training bundle"));
    }
    let config = converted_config(read_value(&dir.join(CONFIG_FILE))?)?;
    for (key, expected) in ablation_switches(&config) {
        let expected = match key.as_str() {
            "learned_output_policy" => SOURCE_OUTPUT_POLICY.to_owned(),
            "feedback_policy" => SOURCE_FEEDBACK_POLICY.to_owned(),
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
pub(crate) fn append_zero_row(tensor: &PackedTensor, old_shape: &[usize]) -> Result<PackedTensor, BundleError> {
    if tensor.dtype != DType::F32 || tensor.shape.as_slice() != old_shape || old_shape.len() != 2 {
        return Err(invalid(format!("expected old F32 tuple-input/moment shape: {}",tensor.name)));
    }
    let row_bytes = old_shape[1].checked_mul(4).ok_or_else(||invalid("tuple row size overflows"))?;
    let old = tensor.to_bytes().map_err(invalid)?;
    let mut bytes = Vec::with_capacity(old.len().checked_add(row_bytes).ok_or_else(||invalid("expanded tuple size overflows"))?);
    bytes.extend_from_slice(&old);
    bytes.resize(bytes.len()+row_bytes,0);
    Ok(PackedTensor::new(tensor.name.clone(),tensor.dtype,Shape::new([old_shape[0]+1,old_shape[1]]),tensor.param_id,Bytes::from_elems(bytes)))
}
pub(crate) fn write_pack(path: &Path, tensors: Vec<PackedTensor>, metadata: &std::collections::BTreeMap<String,String>,
    scalars: &std::collections::BTreeMap<String,burn::store::burn_pack::Scalar>) -> Result<(),BundleError> {
    let mut writer=Writer::new(tensors);
    for (key,value) in metadata {writer=writer.with_metadata(key,value);}
    for (key,&value) in scalars {writer=writer.with_scalar(key,value);}
    writer.write_to_file(path).map_err(invalid)
}
fn migrate_tuple_feature(source: &Path, target: &Path, hidden: usize) -> Result<ExpandedTupleInput,BundleError> {
    let old_width=hidden.checked_mul(5).and_then(|value|value.checked_add(8)).ok_or_else(||invalid("tuple width overflows"))?;
    let old_shape=vec![old_width,hidden];
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(invalid)?;
    let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
    let mut tensors=reader.into_tensors().map_err(invalid)?;
    let before=headers(&tensors)?;
    let index=tensors.iter().position(|tensor|tensor.name==TUPLE_WEIGHT).ok_or_else(||invalid("source lacks tuple_input.weight"))?;
    let parameter_id=tensors[index].param_id.ok_or_else(||invalid("tuple input lacks ParamID"))?;
    tensors[index]=append_zero_row(&tensors[index],&old_shape)?;
    let after=headers(&tensors)?;
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(invalid)?;
    let optimizer_metadata=optimizer.metadata().clone();let optimizer_scalars=optimizer.scalars().clone();
    let mut moments=optimizer.into_tensors().map_err(invalid)?;
    verify_adam(&optimizer_metadata,&optimizer_scalars,&moments,&before)?;
    let mut expanded=Vec::new();
    if optimizer_metadata.contains_key(&parameter_id.to_string()) {
        for field in ["moment_1","moment_2"] {
            let name=format!("{parameter_id}.momentum.{field}");
            let index=moments.iter().position(|tensor|tensor.name==name).ok_or_else(||invalid("tuple input Adam moment missing"))?;
            moments[index]=append_zero_row(&moments[index],&old_shape)?;
            expanded.push(name);
        }
    }
    verify_adam(&optimizer_metadata,&optimizer_scalars,&moments,&after)?;
    write_pack(&target.join(WEIGHTS_FILE),tensors,&metadata,&scalars)?;
    if expanded.is_empty() {
        std::fs::copy(source.join(OPTIMIZER_FILE),target.join(OPTIMIZER_FILE)).map_err(|e|io(&target.join(OPTIMIZER_FILE),e))?;
    } else { write_pack(&target.join(OPTIMIZER_FILE),moments,&optimizer_metadata,&optimizer_scalars)?; }
    Ok(ExpandedTupleInput{parameter_id,old_shape,new_shape:vec![old_width+1,hidden],optimizer_moments:expanded})
}
fn verify_pack_expansion(source: &Path, target: &Path, expanded_names: &[String], expansion: &ExpandedTupleInput) -> Result<(),BundleError> {
    let before=Reader::from_file_exact(source).map_err(invalid)?;
    let after=Reader::from_file_exact(target).map_err(invalid)?;
    if before.metadata()!=after.metadata() || before.scalars()!=after.scalars() {return Err(invalid("packed metadata/scalars/local clocks changed"));}
    let before=before.into_tensors().map_err(invalid)?;let after=after.into_tensors().map_err(invalid)?;
    let by_name:std::collections::BTreeMap<_,_>=after.iter().map(|tensor|(tensor.name.as_str(),tensor)).collect();
    if before.len()!=after.len() || by_name.len()!=after.len() {return Err(invalid("expanded tensor inventory differs"));}
    if expanded_names.iter().any(|name|!before.iter().any(|tensor|&tensor.name==name)) {
        return Err(invalid("declared expanded tensor is absent"));
    }
    for old in &before {
        let new=by_name.get(old.name.as_str()).ok_or_else(||invalid("expanded tensor name missing"))?;
        if new.param_id!=old.param_id || new.dtype!=old.dtype {return Err(invalid("expanded tensor ParamID/dtype differs"));}
        let old_bytes=old.to_bytes().map_err(invalid)?;let new_bytes=new.to_bytes().map_err(invalid)?;
        if expanded_names.contains(&old.name) {
            if old.param_id!=Some(expansion.parameter_id) || old.shape.as_slice()!=expansion.old_shape.as_slice()
                || new.shape.as_slice()!=expansion.new_shape.as_slice() || old.dtype!=DType::F32
                || new_bytes.len()!=old_bytes.len()+4*expansion.old_shape[1]
                || new_bytes[..old_bytes.len()]!=old_bytes[..] || new_bytes[old_bytes.len()..].iter().any(|&byte|byte!=0) {
                return Err(invalid("tuple/moment expansion must retain exact old prefix and append one zero row"));
            }
        } else if new.shape!=old.shape || new_bytes!=old_bytes {return Err(invalid(format!("unrelated tensor changed: {}",old.name)));}
    }
    Ok(())
}

/// Publish a preserved copy outside the immutable source. Resume bytes retain old
/// F1 until the first native resume resets only those incomparable selection fields.
pub fn migrate_triplet_gpu_pool(source: &Path, target: &Path) -> Result<BundleManifest, BundleError> {
    if target.symlink_metadata().is_ok() { return Err(invalid("migration output must be a new directory")); }
    let original = verified_closed_bundle(source)?;
    let source_manifest_sha256 = checksum(&source.join(MANIFEST_FILE))?;
    let parent = target.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e|io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e|io(source,e))?) {
        return Err(invalid("migration output must be outside the immutable source directory"));
    }
    let config = source_config(source, &original)?;
    let staging = Staging::new(parent)?;
    for entry in &original.files {
        if matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) { continue; }
        let to = staging.0.join(&entry.file);
        std::fs::copy(source.join(&entry.file), &to).map_err(|e|io(&to,e))?;
        if checksum(&to)? != entry.sha256 { return Err(invalid(format!("source changed while copying {}",entry.file))); }
    }
    write_json(&staging.0.join(CONFIG_FILE), &config)?;
    let tuple_input=migrate_tuple_feature(source,&staging.0,config.denoiser.hidden)?;
    let conversion = Conversion {
        format: CONVERSION_FORMAT.into(), source_manifest_sha256: source_manifest_sha256.clone(), source_files: original.files.clone(),
        optimizer_steps: original.optimizer_steps, source_output_policy: SOURCE_OUTPUT_POLICY.into(), target_output_policy: LEARNED_OUTPUT_POLICY.into(),
        source_selection_policy: SOURCE_SELECTION_POLICY.into(), target_selection_policy: CANDIDATE_SELECTION_POLICY.into(),
        source_feedback_policy: SOURCE_FEEDBACK_POLICY.into(), target_feedback_policy: FEEDBACK_POLICY.into(), freeze_encoder: config.train.freeze_encoder,
        tuple_input,
        preservation: "all ParamIDs, old tuple_input prefix, bias and unrelated tensor payloads unchanged; appended logP row and matching existing Adam moment rows are zero; optimizer clocks, tokenizer, transfer and resume bytes/RNG/loader/schedule/freeze unchanged; only incomparable F1 resets".into(),
    };
    write_json(&staging.0.join(CONVERSION_FILE), &conversion)?;
    let mut manifest = original.clone();
    manifest.ablation_switches.insert("learned_output_policy".into(), LEARNED_OUTPUT_POLICY.into());
    manifest.ablation_switches.insert("feedback_policy".into(), FEEDBACK_POLICY.into());
    manifest.ablation_switches.insert("gpu_pool_conversion".into(), CONVERSION_FORMAT.into());
    // Keep SOURCE_SELECTION_POLICY until resume: otherwise old best/latest F1
    // would be silently considered comparable under the new pool semantics.
    for entry in &mut manifest.files {
        if matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) { entry.sha256 = checksum(&staging.0.join(&entry.file))?; }
    }
    manifest.files.push(FileChecksum { file: CONVERSION_FILE.into(), sha256: checksum(&staging.0.join(CONVERSION_FILE))? });
    write_json(&staging.0.join(MANIFEST_FILE), &manifest)?;
    if verified_closed_bundle(source)? != original || checksum(&source.join(MANIFEST_FILE))? != source_manifest_sha256 {
        return Err(invalid("source changed during GPU pool migration"));
    }
    verified_closed_bundle(&staging.0)?;
    staging.sync()?;
    publish_new_bundle(&staging.0, target)?;
    Ok(manifest)
}

/// Stopped-service activation only. Latest and the independent preserved backup
/// must still match the exact original generation recorded by the conversion.
pub fn activate_gpu_pool_bundle(converted: &Path, latest: &Path, backup: &Path) -> Result<(), BundleError> {
    let manifest = verified_closed_bundle(converted)?;
    let config = RelationExtractorConfig::from_bundle_value(read_value(&converted.join(CONFIG_FILE))?).map_err(BundleError::Config)?;
    for (key, expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) { return Err(invalid(format!("converted policy differs: {key}"))); }
    }
    if manifest.ablation_switches.get("gpu_pool_conversion").map(String::as_str) != Some(CONVERSION_FORMAT)
        || manifest.ablation_switches.get("candidate_selection_policy").map(String::as_str) != Some(SOURCE_SELECTION_POLICY)
        || !manifest.files.iter().any(|entry|entry.file == CONVERSION_FILE) {
        return Err(invalid("activation requires checksummed GPU pool conversion provenance and pending selection reset"));
    }
    let path = converted.join(CONVERSION_FILE);
    let conversion: Conversion = serde_json::from_value(read_value(&path)?).map_err(invalid)?;
    if conversion.format != CONVERSION_FORMAT || conversion.source_output_policy != SOURCE_OUTPUT_POLICY
        || conversion.target_output_policy != LEARNED_OUTPUT_POLICY || conversion.source_selection_policy != SOURCE_SELECTION_POLICY
        || conversion.target_selection_policy != CANDIDATE_SELECTION_POLICY || conversion.source_feedback_policy != SOURCE_FEEDBACK_POLICY
        || conversion.target_feedback_policy != FEEDBACK_POLICY || conversion.freeze_encoder != config.train.freeze_encoder
        || conversion.optimizer_steps != manifest.optimizer_steps {
        return Err(invalid("unexpected GPU pool conversion provenance"));
    }
    let canonical: Vec<_> = [converted,latest,backup].into_iter().map(|path|std::fs::canonicalize(path).map_err(|e|io(path,e))).collect::<Result<_,_>>()?;
    for i in 0..canonical.len() {
        for j in 0..i {
            if canonical[i].starts_with(&canonical[j]) || canonical[j].starts_with(&canonical[i]) {
                return Err(invalid("activation requires three independent nonnested bundle directories"));
            }
        }
    }
    for source in [latest,backup] {
        let original = verified_closed_bundle(source)?;
        let original_config = source_config(source, &original)?;
        if checksum(&source.join(MANIFEST_FILE))? != conversion.source_manifest_sha256 || original.files != conversion.source_files
            || serde_json::to_value(original_config).map_err(invalid)? != serde_json::to_value(&config).map_err(invalid)? {
            return Err(invalid("latest or independent backup differs from the exact converted source"));
        }
    }
    if manifest.files.len() != conversion.source_files.len()+1 { return Err(invalid("converted bundle inventory differs")); }
    for entry in &conversion.source_files {
        if !matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE) && !manifest.files.iter().any(|actual|actual == entry) {
            return Err(invalid("converted tokenizer/transfer/resume payload differs from the source"));
        }
    }
    let hidden=config.denoiser.hidden;
    if conversion.tuple_input.old_shape!=vec![5*hidden+8,hidden] || conversion.tuple_input.new_shape!=vec![5*hidden+9,hidden] {
        return Err(invalid("unexpected tuple log-probability feature dimensions"));
    }
    verify_pack_expansion(&backup.join(WEIGHTS_FILE),&converted.join(WEIGHTS_FILE),&[TUPLE_WEIGHT.into()],&conversion.tuple_input)?;
    verify_pack_expansion(&backup.join(OPTIMIZER_FILE),&converted.join(OPTIMIZER_FILE),&conversion.tuple_input.optimizer_moments,&conversion.tuple_input)?;
    let model=Reader::from_file_exact(converted.join(WEIGHTS_FILE)).map_err(invalid)?.into_tensors().map_err(invalid)?;
    let optimizer=Reader::from_file_exact(converted.join(OPTIMIZER_FILE)).map_err(invalid)?;
    let metadata=optimizer.metadata().clone();let scalars=optimizer.scalars().clone();
    let expected_moments=if metadata.contains_key(&conversion.tuple_input.parameter_id.to_string()) {
        ["moment_1","moment_2"].into_iter().map(|field|format!("{}.momentum.{field}",conversion.tuple_input.parameter_id)).collect::<Vec<_>>()
    }else{Vec::new()};
    if conversion.tuple_input.optimizer_moments!=expected_moments {return Err(invalid("tuple Adam expansion inventory differs"));}
    verify_adam(&metadata,&scalars,&optimizer.into_tensors().map_err(invalid)?,&headers(&model)?)?;
    load_bundle_tokenizer(converted, &config, &manifest)?;
    if read_resume(converted)?.next_step != manifest.optimizer_steps { return Err(invalid("converted resume clocks differ")); }
    commit(converted,latest)
}

/// Read-only saved-update evidence with native full-width counters. This never
/// opens a GPU or starts evaluation/training; call after the parent observes a save.
pub fn observe_saved_gpu_pool_update(latest: &Path, baseline: &Path, options_path: &Path) -> Result<Value, BundleError> {
    use super::checkpoint_bundle::WEIGHTS_FILE;
    use super::production_checkpoint::OPTIMIZER_FILE;
    let original = verified_closed_bundle(baseline)?;
    let old = read_resume(baseline)?;
    let expected_config = match original.ablation_switches.get("learned_output_policy").map(String::as_str) {
        Some(LEARNED_OUTPUT_POLICY) => {
            let config=RelationExtractorConfig::from_bundle_value(read_value(&baseline.join(CONFIG_FILE))?).map_err(BundleError::Config)?;
            if original.phase!=2 || original.relation_prior!="uniform" || original.optimizer_steps!=old.next_step
                || original.ablation_switches.get("candidate_selection_policy").map(String::as_str)!=Some(CANDIDATE_SELECTION_POLICY)
                || original.ablation_switches.get("selection_local_attention_policy").map(String::as_str)!=Some(LOCAL_ATTENTION_POLICY)
                || old.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder) {
                return Err(invalid("current GPU observer baseline requires matching native training/selection/clocks/freeze identity"));
            }
            for (key,expected) in ablation_switches(&config) {
                if original.ablation_switches.get(&key)!=Some(&expected) {
                    return Err(invalid(format!("current GPU observer baseline policy differs: {key}")));
                }
            }
            load_bundle_tokenizer(baseline,&config,&original)?;
            config
        },
        Some(SOURCE_OUTPUT_POLICY) => source_config(baseline,&original)?,
        _ => return Err(invalid("observer baseline requires exactly the current GPU policy or original shared-scorer v2 policy")),
    };
    let manifest = verified_closed_bundle(latest)?;
    let manifest_hash = checksum(&latest.join(MANIFEST_FILE))?;
    let config = RelationExtractorConfig::from_bundle_value(read_value(&latest.join(CONFIG_FILE))?).map_err(BundleError::Config)?;
    for (key, expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) { return Err(invalid(format!("saved policy differs: {key}"))); }
    }
    let options: super::production_loop::ProductionOptions = serde_json::from_value(read_value(options_path)?).map_err(invalid)?;
    let state = read_resume(latest)?;
    if manifest.ablation_switches.get("candidate_selection_policy").map(String::as_str) != Some(CANDIDATE_SELECTION_POLICY)
        || config.train.freeze_encoder || options.freeze_encoder || options.output.join("latest") != latest
        || serde_json::to_value(&expected_config).map_err(invalid)? != serde_json::to_value(&config).map_err(invalid)?
        || state.recorded_options != old.recorded_options || state.recorded_options != serde_json::to_value(&options).map_err(invalid)?
        || state.rng_seed != old.rng_seed || state.total_steps != old.total_steps
        || state.next_step <= old.next_step || state.next_step != manifest.optimizer_steps
        || state.consumed_tokens <= old.consumed_tokens || state.elapsed_seconds < old.elapsed_seconds
        || state.loader.is_null() || state.loader.get("config") != old.loader.get("config") {
        return Err(invalid("saved update must preserve inherited options/output/freeze=false/schedule/loader identity and advance native clocks"));
    }
    let model_before = checksum(&baseline.join(WEIGHTS_FILE))?;
    let model_after = checksum(&latest.join(WEIGHTS_FILE))?;
    let optimizer_before = checksum(&baseline.join(OPTIMIZER_FILE))?;
    let optimizer_after = checksum(&latest.join(OPTIMIZER_FILE))?;
    if model_before == model_after || optimizer_before == optimizer_after {
        return Err(invalid("a real saved update must change both model and optimizer payload hashes"));
    }
    if checksum(&latest.join(MANIFEST_FILE))? != manifest_hash || verified_closed_bundle(latest)? != manifest {
        return Err(invalid("latest changed while observing the saved update; no mixed-generation evidence is emitted"));
    }
    Ok(serde_json::json!({"passed":true,"latest":latest,"baseline":baseline,"next_step_before":old.next_step,"next_step_after":state.next_step,
        "consumed_tokens_before":old.consumed_tokens,"consumed_tokens_after":state.consumed_tokens,"freeze_encoder":false,"inherited_options_unchanged":true,
        "model_sha256_before":model_before,"model_sha256_after":model_after,"optimizer_sha256_before":optimizer_before,"optimizer_sha256_after":optimizer_after,
        "manifest_sha256":manifest_hash,"selection_policy":CANDIDATE_SELECTION_POLICY,
        "scope":"read-only real saved-update evidence; not extraction quality, throughput or peak memory"}))
}

#[cfg(test)]
#[path="gpu_pool_conversion_tests.rs"]
mod tests;
