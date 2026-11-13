//! Offline, immutable-source checkpoint conversion and fresh-optimizer weight averaging.
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};
use burn::{module::ParamId, store::{bridge, burn_pack::{Reader, Scalar, Tensor, Writer}}, tensor::{Bytes, DType, TensorData}};
use serde_json::{Value, json};
use crate::config::RelationExtractorConfig;
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, ablation_switches, checksum};
use super::dataset_label_conversion::{TemporaryBundle, closed_bundle, invalid, io, read_json, write_json};
use super::production_checkpoint::{OPTIMIZER_FILE, RESUME_FILE, production_optimizer, publish_new_bundle, read_resume};
mod capacity;
pub use capacity::CAPACITY_FILE;

pub const MIGRATION_FILE: &str = "soft_diffusion_migration.json";
pub const AVERAGE_FILE: &str = "weight_average.json";
pub const EMPTY_DEPTH_FILE: &str = "empty_depth_migration.json";
const PREVIOUS_MODEL: &str = "multilingual_semantic_relation_soft_diffusion_z16_v7";
const EMPTY_DEPTH: &str = "denoiser.empty_depth_bias";
const MIGRATION_FORMAT: &str = "dre-soft-diffusion-migration-1";
const AVERAGE_FORMAT: &str = "dre-weight-average-1";
const OLD_MODEL: &str = "multilingual_semantic_relation_triplet_diffusion_z16_v6";
const OLD_OBJECTIVE: &str = "document_joint_all_rounds_final_relative_scorer_v3";
const OLD_RNG: &str = "document_occurrence_round_logical_slot_sample_channel_v1";
const OLD_FEEDBACK: &str = "circuit_signed_field_evidence_only_v3";
const OLD_SELECTION: &str = "gpu_retained_tuple_pool_semantic_relation_final_mlp_v4";
const STEP: &str = "denoiser.step_embedding.weight";
const BIAS: &str = "denoiser.step_bias";

/// The caller must declare provenance: legacy means carry no reliable machine-readable marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind { RawResume, AveragedInitialization, EmptyDepthBias, CapacityGrowth }
impl SourceKind {
    fn optimizer_treatment(self) -> &'static str { match self {
        Self::RawResume => "retained_compatible_adam_with_row0_step_bias",
        Self::AveragedInitialization => "fresh_optimizer_initialization",
        Self::EmptyDepthBias => "retained_adam_with_zero_new_depth_moments",
        Self::CapacityGrowth => "retained_ids_clocks_mapped_covector_moments_zero_added_coordinates",
    }}
}
fn weights_error(e: impl ToString) -> BundleError { BundleError::Weights(e.to_string()) }
fn new_output(source: &Path, target: &Path) -> Result<TemporaryBundle, BundleError> {
    if target.symlink_metadata().is_ok() { return Err(invalid("output must be a new directory")); }
    let parent = target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e| io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e| io(source,e))?) {
        return Err(invalid("output must be outside the preserved source bundle"));
    }
    TemporaryBundle::new(parent)
}
fn unchanged(source: &Path, manifest: &BundleManifest, hash: &str) -> Result<(), BundleError> {
    if closed_bundle(source)? != *manifest || checksum(&source.join(MANIFEST_FILE))? != hash {
        return Err(invalid("source changed during checkpoint conversion"));
    }
    Ok(())
}
fn copy_members(source: &Path, target: &Path, manifest: &BundleManifest, skip: &[&str]) -> Result<(), BundleError> {
    for file in &manifest.files {
        if skip.contains(&file.file.as_str()) { continue; }
        let to = target.join(&file.file);
        std::fs::copy(source.join(&file.file), &to).map_err(|e| io(&to,e))?;
        if checksum(&to)? != file.sha256 { return Err(invalid("source changed during copy")); }
    }
    Ok(())
}
fn update_files(dir: &Path, manifest: &mut BundleManifest, names: &[&str]) -> Result<(), BundleError> {
    for name in names {
        let hash = checksum(&dir.join(name))?;
        if let Some(file) = manifest.files.iter_mut().find(|f| f.file == *name) { file.sha256 = hash; }
        else { manifest.files.push(FileChecksum {file: (*name).into(), sha256: hash}); }
    }
    Ok(())
}
fn write_pack(path: &Path, tensors: Vec<Tensor>, metadata: BTreeMap<String,String>, scalars: BTreeMap<String,Scalar>) -> Result<(), BundleError> {
    let mut writer = Writer::new(tensors);
    for (key,value) in metadata { writer = writer.with_metadata(&key,&value); }
    for (key,value) in scalars { writer = writer.with_scalar(&key,value); }
    writer.write_to_file(path).map_err(weights_error)
}
fn shape_is(tensor: &Tensor, shape: &[usize]) -> bool { tensor.shape.iter().copied().eq(shape.iter().copied()) }
fn float_dtype(dtype: DType) -> bool { matches!(dtype, DType::F32 | DType::F16 | DType::BF16) }
fn parameter_map(tensors: &[Tensor]) -> Result<BTreeMap<u64, &Tensor>, BundleError> {
    let mut names = BTreeSet::new();
    let mut ids = BTreeMap::new();
    for tensor in tensors {
        if !names.insert(&tensor.name) { return Err(invalid("duplicate model tensor name")); }
        if let Some(id) = tensor.param_id {
            if !float_dtype(tensor.dtype) || ids.insert(id,tensor).is_some() { return Err(invalid("unsupported parameter dtype or duplicate parameter ID")); }
        }
    }
    if !tensors.iter().any(|t| t.name.starts_with("encoder.") && t.param_id.is_some()) { return Err(invalid("model lacks encoder parameters")); }
    Ok(ids)
}
fn removed_shapes(hidden: usize) -> BTreeMap<String, Vec<usize>> {
    let mut result = BTreeMap::from([
        (STEP.into(), vec![10,hidden]), ("denoiser.field_gates".into(), vec![9]),
        ("denoiser.feedback_context_input.weight".into(), vec![hidden+40,32]),
        ("denoiser.feedback_context_input.bias".into(), vec![32]),
        ("denoiser.feedback_context_output.weight".into(), vec![32,9]),
        ("denoiser.feedback_context_output.bias".into(), vec![9]),
        ("denoiser.scoring_output.weight".into(), vec![hidden,1]),
        ("denoiser.scoring_output.bias".into(), vec![1]),
    ]);
    for family in ["relation", "token", "byte"] {
        for (suffix,shape) in [("input.weight",vec![hidden+8,32]),("input.bias",vec![32]),("output.weight",vec![32,1]),("output.bias",vec![1])] {
            result.insert(format!("denoiser.{family}_strength.{suffix}"),shape);
        }
    }
    result
}
fn row_zero(tensor: &Tensor, name: String) -> Result<Tensor, BundleError> {
    let hidden = tensor.shape[1];
    let row_bytes = tensor.byte_len()/tensor.shape[0];
    let bytes = tensor.to_bytes().map_err(weights_error)?;
    Ok(Tensor::new(name,tensor.dtype,vec![hidden],tensor.param_id,Bytes::from_bytes_vec(bytes[..row_bytes].to_vec())))
}
fn migrate_model(tensors: Vec<Tensor>, hidden: usize) -> Result<(Vec<Tensor>, BTreeSet<u64>, u64, Vec<String>), BundleError> {
    parameter_map(&tensors)?;
    let removed = removed_shapes(hidden);
    for tensor in &tensors {
        let obsolete = ["denoiser.step_embedding.", "denoiser.field_gates", "denoiser.feedback_context_input.",
            "denoiser.feedback_context_output.", "denoiser.relation_strength.", "denoiser.token_strength.",
            "denoiser.byte_strength.", "denoiser.scoring_output."].iter().any(|prefix| tensor.name.starts_with(prefix));
        if obsolete && !removed.contains_key(&tensor.name) {
            return Err(invalid(format!("unknown old head tensor {}",tensor.name)));
        }
    }
    for (name,shape) in &removed {
        let tensor = tensors.iter().find(|t| t.name == *name).ok_or_else(|| invalid(format!("missing old model tensor {name}")))?;
        if tensor.param_id.is_none() || !shape_is(tensor,shape) { return Err(invalid(format!("incompatible old tensor {name}"))); }
    }
    if tensors.iter().any(|t| t.name == BIAS || t.name.starts_with("denoiser.soft_fields.") || t.name == "denoiser.graph_interaction") {
        return Err(invalid("source mixes old and new diffusion tensors"));
    }
    let step = tensors.iter().find(|t| t.name == STEP).unwrap();
    let step_id = step.param_id.unwrap();
    let dtype = step.dtype;
    let mut output = vec![row_zero(step,BIAS.into())?];
    let mut removed_ids = BTreeSet::new();
    for tensor in tensors {
        if removed.contains_key(&tensor.name) {
            if tensor.name != STEP { removed_ids.insert(tensor.param_id.unwrap()); }
        } else { output.push(tensor); }
    }
    let mut ids: BTreeSet<_> = output.iter().filter_map(|t| t.param_id).collect();
    let mut initialized = Vec::new();
    for (name,value,size) in [("scale",9.0_f64.ln() as f32,3),("slope",8.0_f64.exp_m1().ln() as f32,3),("threshold",0.5,3),("strength",0.5_f64.ln() as f32,3),("graph_interaction",0.1,1),("empty_depth_bias",0.0,dre_relations::triplet_head::TRIPLET_STEPS)] {
        let name = if matches!(name,"graph_interaction"|"empty_depth_bias") { format!("denoiser.{name}") } else { format!("denoiser.soft_fields.{name}") };
        let id = loop { let id = ParamId::new().val(); if !removed_ids.contains(&id) && ids.insert(id) { break id; } };
        output.push(bridge::from_data(TensorData::new(vec![value;size], [size]).convert_dtype(dtype),name.clone(),Some(id)));
        initialized.push(name);
    }
    Ok((output,removed_ids,step_id,initialized))
}

// Work on the named serialized state, never load moments through a backend that might silently
// discard malformed state. Unchanged IDs, bytes and local Adam clocks stay exact.
fn migrate_optimizer(source: &Path, target: &Path, model: &[Tensor], removed: &BTreeSet<u64>, step_id: u64, initialized:Option<&Tensor>) -> Result<(), BundleError> {
    let params = parameter_map(model)?;
    let reader = Reader::from_file_exact(source).map_err(weights_error)?;
    let metadata = reader.metadata().clone();
    let scalars = reader.scalars().clone();
    let tensors = reader.into_tensors().map_err(weights_error)?;
    let mut states = BTreeMap::<u64, BTreeSet<String>>::new();
    for tensor in &tensors {
        let id = tensor.param_id.ok_or_else(|| invalid("Adam tensor lacks parameter ID"))?;
        let param = params.get(&id).ok_or_else(|| invalid("Adam state references an unknown parameter"))?;
        let prefix = format!("{id}.");
        let field = tensor.name.strip_prefix(&prefix).ok_or_else(|| invalid("Adam name/ID mismatch"))?;
        if !matches!(field,"momentum.moment_1"|"momentum.moment_2"|"momentum.max_moment_2")
            || tensor.dtype != param.dtype || tensor.shape != param.shape
            || !states.entry(id).or_default().insert(field.into()) {
            return Err(invalid("incompatible or duplicate Adam moment"));
        }
    }
    for (key,value) in &scalars {
        let (id,field) = key.split_once('.').ok_or_else(|| invalid("invalid Adam scalar key"))?;
        let id: u64 = id.parse().map_err(invalid)?;
        let param = params.get(&id).ok_or_else(|| invalid("Adam scalar references an unknown parameter"))?;
        match field {
            "__rank" if usize::try_from(*value).ok() == Some(param.shape.len()) => {},
            "momentum.time" if usize::try_from(*value).is_ok_and(|t| t>0) => {},
            _ => return Err(invalid("incompatible Adam scalar")),
        }
        states.entry(id).or_default();
    }
    for (id,fields) in &states {
        if !fields.contains("momentum.moment_1") || !fields.contains("momentum.moment_2")
            || !scalars.contains_key(&format!("{id}.__rank")) || !scalars.contains_key(&format!("{id}.momentum.time")) {
            return Err(invalid("incomplete Adam state would silently reset on resume"));
        }
    }
    for (key,path) in &metadata {
        let id: u64 = key.parse().map_err(invalid)?;
        if params.get(&id).map(|t| t.name.as_str()) != Some(path.as_str()) || !states.contains_key(&id) {
            return Err(invalid("Adam parameter path differs from model"));
        }
    }
    let mut output = Vec::new();
    for tensor in tensors {
        let id = tensor.param_id.unwrap();
        if removed.contains(&id) { continue; }
        output.push(if id == step_id { row_zero(&tensor,tensor.name.clone())? } else { tensor });
    }
    let mut metadata:BTreeMap<String,String> = metadata.into_iter().filter_map(|(key,path)| {
        let id = key.parse::<u64>().unwrap();
        (!removed.contains(&id)).then(|| (key,if id == step_id { BIAS.into() } else { path }))
    }).collect();
    let mut scalars:BTreeMap<String,Scalar> = scalars.into_iter().filter_map(|(key,value)| {
        let (prefix,field) = key.split_once('.').unwrap();
        let id = prefix.parse::<u64>().unwrap();
        if removed.contains(&id) { return None; }
        let value = if id == step_id && field == "__rank" { Scalar::from(1usize) } else { value };
        Some((key,value))
    }).collect();
    if let Some(parameter)=initialized{
        let id=parameter.param_id.ok_or_else(||invalid("new depth bias has no parameter ID"))?;
        metadata.insert(id.to_string(),parameter.name.clone());
        scalars.insert(format!("{id}.__rank"),Scalar::from(1usize));
        scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
        for field in ["momentum.moment_1","momentum.moment_2"]{
            output.push(bridge::from_data(TensorData::new(vec![0.0_f32;dre_relations::triplet_head::TRIPLET_STEPS],
                [dre_relations::triplet_head::TRIPLET_STEPS]).convert_dtype(parameter.dtype),format!("{id}.{field}"),Some(id)));
        }
    }
    write_pack(target,output,metadata,scalars)
}

fn migrate_resume(mut value: Value) -> Result<(Value, Vec<&'static str>), BundleError> {
    let options=value.get_mut("recorded_options").and_then(Value::as_object_mut)
        .ok_or_else(|| invalid("resume lacks recorded runtime options"))?;
    let mut changed=Vec::new();
    if let Some(draws)=options.remove("draws_per_round") {
        if draws!=json!(16) { return Err(invalid("obsolete source draws_per_round must be exactly 16")); }
        changed.push("recorded_options.draws_per_round");
    }
    serde_json::from_value::<super::production_loop::ProductionOptions>(value["recorded_options"].clone())
        .map_err(|e| invalid(format!("migrated recorded runtime options: {e}")))?;
    Ok((value,changed))
}
/// Add the one normalized depth unary without resetting any learned Adam clock or loader state.
fn add_empty_depth_bias(source:&Path,target:&Path)->Result<BundleManifest,BundleError>{
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=PREVIOUS_MODEL || original.phase!=2 || original.relation_prior!="uniform"
        ||original.files.iter().any(|f|f.file==EMPTY_DEPTH_FILE){
        return Err(invalid("expected immutable native v7 source for EMPTY depth migration"));
    }
    value["model"]=json!(crate::config::TRIPLET_MODEL);
    let config=RelationExtractorConfig::from_bundle_value(value.clone()).map_err(BundleError::Config)?;
    let mut expected=ablation_switches(&config);
    expected.insert("model".into(),PREVIOUS_MODEL.into());
    for (key,expected) in expected{
        if original.ablation_switches.get(&key)!=Some(&expected){
            return Err(invalid(format!("source manifest/config identity differs: {key}")));
        }
    }
    let resume=read_resume(source)?;
    if resume.next_step!=original.optimizer_steps
        ||resume.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder){
        return Err(invalid("resume/manifest clock or freeze state differs"));
    }
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
    let mut tensors=reader.into_tensors().map_err(weights_error)?;
    let params=parameter_map(&tensors)?;
    if tensors.iter().any(|tensor|tensor.name==EMPTY_DEPTH){return Err(invalid("source already has EMPTY depth parameter"));}
    let dtype=params.values().next().ok_or_else(||invalid("source has no parameters"))?.dtype;
    let id=loop{let id=ParamId::new().val();if !params.contains_key(&id){break id;}};
    let initialized=bridge::from_data(TensorData::new(vec![0.0_f32;dre_relations::triplet_head::TRIPLET_STEPS],
        [dre_relations::triplet_head::TRIPLET_STEPS]).convert_dtype(dtype),EMPTY_DEPTH.into(),Some(id));
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE])?;
    migrate_optimizer(&source.join(OPTIMIZER_FILE),&temporary.0.join(OPTIMIZER_FILE),&tensors,&BTreeSet::new(),u64::MAX,Some(&initialized))?;
    tensors.push(initialized);
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    write_json(&temporary.0.join(CONFIG_FILE),&value)?;
    write_json(&temporary.0.join(EMPTY_DEPTH_FILE),&json!({
        "format":"dre-empty-depth-migration-1","source_manifest_sha256":source_hash,
        "source_files":original.files,"source_model":PREVIOUS_MODEL,"target_model":crate::config::TRIPLET_MODEL,
        "optimizer_treatment":SourceKind::EmptyDepthBias.optimizer_treatment(),
        "retained":"every old parameter ID/shape/dtype/payload, Adam moment and local clock; complete resume bytes",
        "initialized_parameter":EMPTY_DEPTH,"initialized_parameter_id":id,"initial_value":0,
        "new_adam_moments":0,"new_adam_local_time":0,
        "resume_changed_fields":[],"config_changed_fields":["model"],"zero_init_output_parity_expectation":"mathematical identity; execution-device parity not measured by conversion"
    }))?;
    let mut manifest=original.clone();
    manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("empty_depth_migration".into(),"dre-empty-depth-migration-1".into());
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,EMPTY_DEPTH_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;
    closed_bundle(&temporary.0)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(manifest)
}


/// Convert only the declared v6 raw/averaged source into the one native soft-diffusion schema.
/// Cursor, RNG, schedule and counter values are preserved. Only the obsolete recorded
/// draws_per_round=16 option is removed; averaged sources start fresh Adam, not exact continuation.
pub fn migrate_soft_diffusion(source: &Path, target: &Path, kind: SourceKind) -> Result<BundleManifest, BundleError> {
    if kind==SourceKind::CapacityGrowth{return capacity::migrate(source,target);}
    if kind==SourceKind::EmptyDepthBias{return add_empty_depth_bias(source,target);}
    let original = closed_bundle(source)?;
    let source_hash = checksum(&source.join(MANIFEST_FILE))?;
    if original.files.iter().any(|f| f.file == MIGRATION_FILE) { return Err(invalid("source already migrated")); }
    if kind == SourceKind::RawResume && (original.ablation_switches.contains_key("weight_average")
        || original.ablation_switches.get("optimizer_treatment").is_some_and(|v| v.contains("fresh"))) {
        return Err(invalid("averaged initialization cannot be declared a raw resume"));
    }
    let mut value = read_json(&source.join(CONFIG_FILE))?;
    if value["model"] != OLD_MODEL || value["learned_output_policy"] != crate::config::LEARNED_OUTPUT_POLICY
        || value["train"]["joint_weighting_policy"] != OLD_OBJECTIVE || value["train"]["proposal_rng_policy"] != OLD_RNG
        || original.phase != 2 || original.relation_prior != "uniform" {
        return Err(invalid("expected the explicit v6/v9 model with v3 objective and v1 proposal RNG"));
    }
    let old_denoiser=value["denoiser"].clone();
    let mut config_changed_fields=vec!["model","train.joint_weighting_policy","train.proposal_rng_policy","train.candidate_score_loss_weight"];
    if let Some(draws)=value["denoiser"].as_object_mut().ok_or_else(|| invalid("missing denoiser configuration"))?.remove("draws_per_round") {
        if draws!=json!(16) { return Err(invalid("obsolete source denoiser.draws_per_round must be exactly 16")); }
        config_changed_fields.push("denoiser.draws_per_round");
    }
    value["model"] = json!(crate::config::TRIPLET_MODEL);
    value["train"]["joint_weighting_policy"] = json!(crate::config::JOINT_WEIGHTING_POLICY);
    value["train"]["proposal_rng_policy"] = json!(crate::config::PROPOSAL_RNG_POLICY);
    let score_weight = value["train"].as_object_mut().ok_or_else(|| invalid("missing train configuration"))?
        .remove("candidate_score_loss_weight").ok_or_else(|| invalid("source lacks old scorer loss configuration"))?;
    if !score_weight.as_f64().is_some_and(|v| v.is_finite() && v>=0.0) { return Err(invalid("invalid source scorer loss weight")); }
    let config = RelationExtractorConfig::from_bundle_value(value.clone()).map_err(BundleError::Config)?;
    let mut expected = ablation_switches(&config);
    expected.remove("refinement_steps");
    for (key,value) in [("model",OLD_MODEL),("joint_weighting_policy",OLD_OBJECTIVE),("proposal_rng_policy",OLD_RNG),
        ("feedback_policy",OLD_FEEDBACK),("candidate_selection_policy",OLD_SELECTION),("refinement_rounds","10"),("joint_samples","16")] {
        expected.insert(key.into(), if matches!(key,"joint_weighting_policy"|"proposal_rng_policy") { json!(value).to_string() } else { value.into() });
    }
    for (key,value) in expected {
        let matches=if key=="triplet_denoiser" {
            original.ablation_switches.get(&key).and_then(|s| serde_json::from_str::<Value>(s).ok()).as_ref()==Some(&old_denoiser)
        } else { original.ablation_switches.get(&key)==Some(&value) };
        if !matches { return Err(invalid(format!("source manifest/config identity differs: {key}"))); }
    }
    if original.ablation_switches.get("candidate_selection_policy").map(String::as_str) != Some(OLD_SELECTION) {
        return Err(invalid("source lacks the explicit old candidate selection policy"));
    }
    let resume = read_resume(source)?;
    if resume.next_step != original.optimizer_steps || resume.recorded_options["freeze_encoder"].as_bool() != Some(config.train.freeze_encoder) {
        return Err(invalid("resume/manifest clock or freeze state differs"));
    }
    let (resume_value,resume_changed_fields)=migrate_resume(read_json(&source.join(RESUME_FILE))?)?;
    let reader = Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let metadata = reader.metadata().clone();
    let scalars = reader.scalars().clone();
    let old_tensors = reader.into_tensors().map_err(weights_error)?;
    let (tensors,removed,step_id,initialized) = migrate_model(old_tensors.clone(),config.denoiser.hidden)?;
    let temporary = new_output(source,target)?;
    copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE])?;
    if resume_changed_fields.is_empty() {
        let to=temporary.0.join(RESUME_FILE);
        std::fs::copy(source.join(RESUME_FILE),&to).map_err(|e| io(&to,e))?;
    } else {
        write_json(&temporary.0.join(RESUME_FILE),&resume_value)?;
    }
    write_json(&temporary.0.join(CONFIG_FILE),&value)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    if kind==SourceKind::AveragedInitialization{
        production_optimizer(&config.train.optimizer).save(temporary.0.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    }else{
        migrate_optimizer(&source.join(OPTIMIZER_FILE),&temporary.0.join(OPTIMIZER_FILE),&old_tensors,&removed,step_id,None)?;
    }
    write_json(&temporary.0.join(MIGRATION_FILE),&json!({
        "format":MIGRATION_FORMAT,"source_manifest_sha256":source_hash,"source_files":original.files,
        "source_model":OLD_MODEL,"target_model":crate::config::TRIPLET_MODEL,
        "source_kind":if kind==SourceKind::RawResume {"raw_resume"} else {"averaged_initialization"},
        "optimizer_treatment":kind.optimizer_treatment(),"optimizer_steps":original.optimizer_steps,
        "source_objective":OLD_OBJECTIVE,"target_objective":crate::config::JOINT_WEIGHTING_POLICY,
        "source_rng_policy":OLD_RNG,"target_rng_policy":crate::config::PROPOSAL_RNG_POLICY,
        "removed_parameters":removed_shapes(config.denoiser.hidden).keys().collect::<Vec<_>>(),
        "initialized_parameters":initialized,"step_bias":"row 0 of step embedding; same parameter ID; row 0 moments and local clock retained for raw resume",
        "retained_parameters":"same IDs, shapes, dtypes and payload bytes","resume_changed_fields":resume_changed_fields,
        "config_changed_fields":config_changed_fields,
        "graph_interaction_initialization":0.1,
        "numerical_output_equivalence":"intentionally different: active cross-slot communication; retained tensors and moments remain exact"
    }))?;
    let mut manifest = original.clone();
    manifest.ablation_switches.remove("refinement_rounds");
    manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("candidate_selection_policy".into(),crate::config::CANDIDATE_SELECTION_POLICY.into());
    manifest.ablation_switches.insert("soft_diffusion_migration".into(),MIGRATION_FORMAT.into());
    manifest.ablation_switches.insert("optimizer_treatment".into(),kind.optimizer_treatment().into());
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE,MIGRATION_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;
    closed_bundle(&temporary.0)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(manifest)
}

/// Average native weights without attaching any source checkpoint's stale Adam state.
/// The newest cursor/schedule is retained explicitly as a warm initialization policy.
pub fn average_weights(output: &Path, inputs: &[PathBuf]) -> Result<Value, BundleError> {
    if inputs.len()<2 { return Err(invalid("at least two inputs required")); }
    let manifests = inputs.iter().map(|p| closed_bundle(p)).collect::<Result<Vec<_>,_>>()?;
    let hashes = inputs.iter().map(|p| checksum(&p.join(MANIFEST_FILE))).collect::<Result<Vec<_>,_>>()?;
    let newest = (0..inputs.len()).max_by_key(|&i| manifests[i].optimizer_steps).unwrap();
    let configs = inputs.iter().map(|p| RelationExtractorConfig::from_bundle_value(read_json(&p.join(CONFIG_FILE))?).map_err(BundleError::Config)).collect::<Result<Vec<_>,_>>()?;
    for ((config,manifest),path) in configs.iter().zip(&manifests).zip(inputs) {
        let resume=read_resume(path)?;
        serde_json::from_value::<super::production_loop::ProductionOptions>(resume.recorded_options.clone())
            .map_err(|e| invalid(format!("native average recorded runtime options: {e}")))?;
        if resume.next_step!=manifest.optimizer_steps || resume.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder) {
            return Err(invalid("average input resume/manifest clock or freeze state differs"));
        }
        if serde_json::to_value(config).map_err(invalid)? != serde_json::to_value(&configs[newest]).map_err(invalid)? { return Err(invalid("checkpoint configurations differ")); }
        for (key,value) in ablation_switches(config) {
            if manifest.ablation_switches.get(&key) != Some(&value) { return Err(invalid(format!("native checkpoint policy differs: {key}"))); }
        }
    }
    let mut tables = Vec::new();
    let mut metadata = BTreeMap::new();
    let mut scalars = BTreeMap::new();
    for (i,path) in inputs.iter().enumerate() {
        let reader = Reader::from_file_exact(path.join(WEIGHTS_FILE)).map_err(weights_error)?;
        if i==newest { metadata=reader.metadata().clone(); scalars=reader.scalars().clone(); }
        let table=reader.into_tensors().map_err(weights_error)?;
        parameter_map(&table)?;
        tables.push(table);
    }
    let reference=&tables[newest];
    for table in &tables {
        if table.len()!=reference.len() { return Err(invalid("tensor counts differ")); }
        for (a,b) in table.iter().zip(reference) {
            if a.name!=b.name || a.dtype!=b.dtype || a.shape!=b.shape || a.param_id.is_some()!=b.param_id.is_some() { return Err(invalid(format!("tensor metadata differs for {}",b.name))); }
        }
    }
    let mut tensors=Vec::with_capacity(reference.len());
    let mut float_parameters=0;
    let mut float_elements=0;
    for (index,tensor) in reference.iter().enumerate() {
        if tensor.param_id.is_none() { tensors.push(tensor.clone()); continue; }
        float_parameters+=1;
        float_elements+=tensor.shape.iter().product::<usize>();
        let sources:Vec<_>=tables.iter().map(|t| t[index].clone()).collect();
        let dtype=tensor.dtype;
        let shape=tensor.shape.clone();
        tensors.push(Tensor::deferred(tensor.name.clone(),dtype,shape.clone(),tensor.param_id,tensor.byte_len(),move || {
            let mut values=bridge::to_data(&sources[0])?.iter::<f64>().collect::<Vec<_>>();
            for source in &sources[1..] {
                for (sum,value) in values.iter_mut().zip(bridge::to_data(source)?.iter::<f64>()) { *sum+=value; }
            }
            for value in &mut values {
                *value/=sources.len() as f64;
                if !value.is_finite() { return Err(burn::store::burn_pack::Error::ValidationError("nonfinite mean".into())); }
            }
            Ok(TensorData::new(values,shape.clone()).convert_dtype(dtype).into_bytes())
        }));
    }
    let parent=output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|e| io(parent,e))?;
    for input in inputs {
        if parent.starts_with(std::fs::canonicalize(input).map_err(|e| io(input,e))?) {
            return Err(invalid("average output must be outside every source bundle"));
        }
    }
    let temporary=new_output(&inputs[newest],output)?;
    // Do not inherit any previous average's provenance under the new average's name.
    copy_members(&inputs[newest],&temporary.0,&manifests[newest],&[WEIGHTS_FILE,OPTIMIZER_FILE,AVERAGE_FILE])?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    production_optimizer(&configs[newest].train.optimizer).save(temporary.0.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let report=json!({"format":AVERAGE_FORMAT,"inputs":inputs,"source_manifest_sha256":hashes,
        "source_files":manifests.iter().map(|m| &m.files).collect::<Vec<_>>(),
        "output":output,"newest":inputs[newest],"steps":manifests.iter().map(|m| m.optimizer_steps).collect::<Vec<_>>(),
        "tensors":reference.len(),"float_parameters":float_parameters,"float_elements":float_elements,
        "accumulation":"f64; rounded to source dtype","optimizer_treatment":"fresh_optimizer_initialization",
        "cursor_rng_schedule":"copied unchanged from newest as initialization policy, not exact Adam resume","resume_changed_fields":[]});
    write_json(&temporary.0.join(AVERAGE_FILE),&report)?;
    let mut manifest=manifests[newest].clone();
    manifest.ablation_switches.insert("weight_average".into(),AVERAGE_FORMAT.into());
    manifest.ablation_switches.insert("optimizer_treatment".into(),"fresh_optimizer_initialization".into());
    update_files(&temporary.0,&mut manifest,&[WEIGHTS_FILE,OPTIMIZER_FILE,AVERAGE_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    for ((path,original),hash) in inputs.iter().zip(&manifests).zip(&hashes) { unchanged(path,original,hash)?; }
    closed_bundle(&temporary.0)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,output)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::checkpoint_bundle::{BUNDLE_FORMAT, TOKENIZER_CONFIG_FILE};

    struct Root(PathBuf);
    impl Root {
        fn new() -> Self {
            let path=std::env::temp_dir().join(format!("dre-checkpoint-conversion-{}",ParamId::new().val()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Root { fn drop(&mut self) { let _=std::fs::remove_dir_all(&self.0); } }
    fn config() -> RelationExtractorConfig {
        RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("tokenizer.model".into(),"0".repeat(64),32),
            crate::config::OntologyConfig::synthetic())
    }
    fn resume(step: usize) -> Value {
        json!({"version":1,"next_step":step,"total_steps":200000,"elapsed_seconds":12.25,
            "consumed_tokens":9007199254740993u64,"rng_seed":18446744073709551557u64,
            "accumulation":2,"batch_documents":1,"batch_tokens":8192,
            "packing":{"row_tokens":512,"row_slots":256,"max_padded_tokens":2048,
                "max_padded_slots":1024,"length_bucket":32,"max_document_tokens":4096},
            "packing_policy":super::super::production_packing::PACKING_POLICY,
            "best_f1":0.3,"latest_f1":0.2,"loader":{"next_sequence":9007199254740993u64},
            "validation_identity":"unchanged","validation_per_shard":2,
            "recorded_options":{"freeze_encoder":true},"tensor_transfer":null,
            "nonfinite_gradient_retries":0,"nonfinite_gradient_failures":0,"failed_batch":null})
    }
    fn old_switches(config: &RelationExtractorConfig) -> BTreeMap<String,String> {
        let mut switches=ablation_switches(config);
        switches.remove("refinement_steps");
        let mut denoiser=serde_json::to_value(&config.denoiser).unwrap();
        denoiser["draws_per_round"]=json!(16);
        switches.insert("triplet_denoiser".into(),denoiser.to_string());
        for (key,value) in [("model",OLD_MODEL),("joint_weighting_policy",OLD_OBJECTIVE),
            ("proposal_rng_policy",OLD_RNG),("feedback_policy",OLD_FEEDBACK),
            ("candidate_selection_policy",OLD_SELECTION),("refinement_rounds","10"),("joint_samples","16")] {
            switches.insert(key.into(),if matches!(key,"joint_weighting_policy"|"proposal_rng_policy") {json!(value).to_string()} else {value.into()});
        }
        switches
    }
    fn fixture(path: &Path, old: bool, step: usize, offset: f32) -> BundleManifest {
        std::fs::create_dir(path).unwrap();
        let config=config();
        let mut value=serde_json::to_value(&config).unwrap();
        if old {
            value["model"]=json!(OLD_MODEL);
            value["train"]["joint_weighting_policy"]=json!(OLD_OBJECTIVE);
            value["train"]["proposal_rng_policy"]=json!(OLD_RNG);
            value["train"]["candidate_score_loss_weight"]=json!(1.0);
            value["denoiser"]["draws_per_round"]=json!(16);
        }
        write_json(&path.join(CONFIG_FILE),&value).unwrap();
        let mut state=resume(step);
        if old { state["recorded_options"]["draws_per_round"]=json!(16); }
        write_json(&path.join(RESUME_FILE),&state).unwrap();
        std::fs::write(path.join(TOKENIZER_CONFIG_FILE),b"{}").unwrap();
        let mut tensors=vec![bridge::from_data(TensorData::new(vec![offset+1.0,offset+3.0],[2]),"encoder.weight".into(),Some(1))];
        if old {
            for (index,(name,shape)) in removed_shapes(config.denoiser.hidden).into_iter().enumerate() {
                let values=(0..shape.iter().product::<usize>()).map(|i| i as f32+0.25).collect::<Vec<_>>();
                tensors.push(bridge::from_data(TensorData::new(values,shape),name,Some(index as u64+2)));
            }
        } else {
            tensors.push(bridge::from_data(TensorData::new(vec![step as i32],[1]),"saved_step".into(),None));
            tensors.push(bridge::from_data(TensorData::new(vec![0.0001844_f32],[1]),"denoiser.graph_interaction".into(),Some(2)));
        }
        let state_parameters:Vec<_>=tensors.iter().filter(|t| t.param_id.is_some()).cloned().collect();
        write_pack(&path.join(WEIGHTS_FILE),tensors,BTreeMap::from([("fixture".into(),"retained".into())]),BTreeMap::new()).unwrap();
        let mut moments=Vec::new();
        let mut metadata=BTreeMap::new();
        let mut scalars=BTreeMap::new();
        for tensor in state_parameters {
            let id=tensor.param_id.unwrap();
            metadata.insert(id.to_string(),tensor.name.clone());
            scalars.insert(format!("{id}.__rank"),Scalar::from(tensor.shape.len()));
            scalars.insert(format!("{id}.momentum.time"),Scalar::from(step));
            for field in ["momentum.moment_1","momentum.moment_2"] {
                let mut moment=tensor.clone();
                moment.name=format!("{id}.{field}");
                moments.push(moment);
            }
        }
        write_pack(&path.join(OPTIMIZER_FILE),moments,metadata,scalars).unwrap();
        let mut manifest=BundleManifest {format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:step,
            relation_prior:"uniform".into(),ablation_switches:if old {old_switches(&config)} else {ablation_switches(&config)},files:Vec::new()};
        update_files(path,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,OPTIMIZER_FILE,RESUME_FILE]).unwrap();
        write_json(&path.join(MANIFEST_FILE),&manifest).unwrap();
        manifest
    }
    fn table(path: &Path) -> BTreeMap<String,Tensor> {
        Reader::from_file_exact(path).unwrap().into_tensors().unwrap().into_iter().map(|t| (t.name.clone(),t)).collect()
    }
    fn same_tensor(a: &Tensor, b: &Tensor) {
        assert_eq!(a.param_id,b.param_id);
        assert_eq!(a.dtype,b.dtype);
        assert_eq!(a.shape,b.shape);
        assert_eq!(&a.to_bytes().unwrap()[..],&b.to_bytes().unwrap()[..]);
    }

    #[test]
    fn raw_migration_preserves_kept_payloads_cursor_rng_and_compatible_adam() {
        let root=Root::new();
        let source=root.0.join("raw");
        let original=fixture(&source,true,3,0.0);
        let source_manifest=std::fs::read(source.join(MANIFEST_FILE)).unwrap();
        let target=root.0.join("native");
        let manifest=migrate_soft_diffusion(&source,&target,SourceKind::RawResume).unwrap();
        assert_eq!(manifest.optimizer_steps,3);
        assert_eq!(std::fs::read(source.join(MANIFEST_FILE)).unwrap(),source_manifest);
        assert_eq!(closed_bundle(&source).unwrap(),original);
        let mut expected_resume=read_json(&source.join(RESUME_FILE)).unwrap();
        expected_resume["recorded_options"].as_object_mut().unwrap().remove("draws_per_round");
        assert_eq!(read_json(&target.join(RESUME_FILE)).unwrap(),expected_resume);
        let provenance=read_json(&target.join(MIGRATION_FILE)).unwrap();
        assert_eq!(provenance["resume_changed_fields"],json!(["recorded_options.draws_per_round"]));
        assert!(provenance["config_changed_fields"].as_array().unwrap().contains(&json!("denoiser.draws_per_round")));
        assert!(read_json(&target.join(CONFIG_FILE)).unwrap()["denoiser"].get("draws_per_round").is_none());
        let old=table(&source.join(WEIGHTS_FILE));
        let new=table(&target.join(WEIGHTS_FILE));
        same_tensor(&old["encoder.weight"],&new["encoder.weight"]);
        assert!(removed_shapes(config().denoiser.hidden).keys().all(|name| !new.contains_key(name)));
        let bias=row_zero(&old[STEP],BIAS.into()).unwrap();
        same_tensor(&bias,&new[BIAS]);
        for (name,value) in [("scale",9.0_f64.ln() as f32),("slope",8.0_f64.exp_m1().ln() as f32),("threshold",0.5),("strength",0.5_f64.ln() as f32)] {
            let tensor=&new[&format!("denoiser.soft_fields.{name}")];
            assert_eq!(bridge::to_data(tensor).unwrap().iter::<f32>().collect::<Vec<_>>(),vec![value;3]);
        }
        assert_eq!(bridge::to_data(&new["denoiser.graph_interaction"]).unwrap().iter::<f32>().collect::<Vec<_>>(),[0.1]);
        let old_adam=table(&source.join(OPTIMIZER_FILE));
        let new_adam=table(&target.join(OPTIMIZER_FILE));
        let step_id=bias.param_id.unwrap();
        assert_eq!(new_adam.len(),4);
        for field in ["momentum.moment_1","momentum.moment_2"] {
            same_tensor(&old_adam[&format!("1.{field}")],&new_adam[&format!("1.{field}")]);
            let key=format!("{step_id}.{field}");
            same_tensor(&row_zero(&old_adam[&key],key.clone()).unwrap(),&new_adam[&key]);
        }
        let reader=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
        assert_eq!(reader.metadata()[&step_id.to_string()],BIAS);
        assert_eq!(usize::try_from(reader.scalars()[&format!("{step_id}.__rank")]).unwrap(),1);
        assert_eq!(usize::try_from(reader.scalars()[&format!("{step_id}.momentum.time")]).unwrap(),3);
        assert!(migrate_soft_diffusion(&source,&target,SourceKind::RawResume).is_err());
        assert!(migrate_soft_diffusion(&target,&root.0.join("again"),SourceKind::RawResume).is_err());
    }

    #[test]
    fn empty_depth_migration_preserves_existing_parameters_adam_and_complete_resume(){
        let root=Root::new();let source=root.0.join("previous-native");
        let mut manifest=fixture(&source,false,3,0.0);
        let mut value=read_json(&source.join(CONFIG_FILE)).unwrap();
        value["model"]=json!(PREVIOUS_MODEL);
        manifest.ablation_switches.insert("model".into(),PREVIOUS_MODEL.into());
        write_json(&source.join(CONFIG_FILE),&value).unwrap();
        update_files(&source,&mut manifest,&[CONFIG_FILE]).unwrap();
        write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
        let original_manifest=std::fs::read(source.join(MANIFEST_FILE)).unwrap();
        let target=root.0.join("depth-native");
        migrate_soft_diffusion(&source,&target,SourceKind::EmptyDepthBias).unwrap();
        assert_eq!(std::fs::read(source.join(RESUME_FILE)).unwrap(),std::fs::read(target.join(RESUME_FILE)).unwrap());
        for name in [WEIGHTS_FILE,OPTIMIZER_FILE]{
            let before=table(&source.join(name));let after=table(&target.join(name));
            for (name,tensor) in before{same_tensor(&tensor,&after[&name]);}
        }
        let new=table(&target.join(WEIGHTS_FILE));let bias=&new[EMPTY_DEPTH];
        assert_eq!(bridge::to_data(bias).unwrap().iter::<f32>().collect::<Vec<_>>(),vec![0.0;4]);
        let id=bias.param_id.unwrap();let adam=table(&target.join(OPTIMIZER_FILE));
        for field in ["momentum.moment_1","momentum.moment_2"]{
            assert_eq!(bridge::to_data(&adam[&format!("{id}.{field}")]).unwrap().iter::<f32>().collect::<Vec<_>>(),vec![0.0;4]);
        }
        let reader=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
        assert_eq!(usize::try_from(reader.scalars()[&format!("{id}.momentum.time")]).unwrap(),0);
        assert_eq!(std::fs::read(source.join(MANIFEST_FILE)).unwrap(),original_manifest);
        assert!(migrate_soft_diffusion(&target,&root.0.join("again"),SourceKind::EmptyDepthBias).is_err());
        assert!(migrate_soft_diffusion(&source,&source.join("inside"),SourceKind::EmptyDepthBias).is_err());
    }

    #[test]
    fn averages_are_fresh_initialization_and_sources_are_immutable() {
        let root=Root::new();
        let inputs=[root.0.join("first"),root.0.join("last")];
        let originals=[fixture(&inputs[0],false,2,0.0),fixture(&inputs[1],false,3,4.0)];
        let output=root.0.join("mean");
        average_weights(&output,&inputs).unwrap();
        let manifest=closed_bundle(&output).unwrap();
        assert_eq!(manifest.optimizer_steps,3);
        assert_eq!(manifest.ablation_switches["optimizer_treatment"],"fresh_optimizer_initialization");
        assert!(Reader::from_file_exact(output.join(OPTIMIZER_FILE)).unwrap().into_tensors().unwrap().is_empty());
        assert_eq!(std::fs::read(output.join(RESUME_FILE)).unwrap(),std::fs::read(inputs[1].join(RESUME_FILE)).unwrap());
        let tensors=table(&output.join(WEIGHTS_FILE));
        assert_eq!(bridge::to_data(&tensors["encoder.weight"]).unwrap().iter::<f32>().collect::<Vec<_>>(),[3.0,5.0]);
        assert_eq!(bridge::to_data(&tensors["saved_step"]).unwrap().iter::<i32>().collect::<Vec<_>>(),[3]);
        for (input,original) in inputs.iter().zip(originals) { assert_eq!(closed_bundle(input).unwrap(),original); }
        assert!(average_weights(&inputs[0].join("illegal"),&inputs).is_err());
        assert!(average_weights(&output,&inputs).is_err());
    }

    #[test]
    fn declared_legacy_average_discards_all_stale_moments() {
        let root=Root::new();
        let source=root.0.join("legacy-mean");
        let mut manifest=fixture(&source,true,3,0.0);
        manifest.ablation_switches.insert("weight_average".into(),AVERAGE_FORMAT.into());
        write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
        assert!(migrate_soft_diffusion(&source,&root.0.join("wrong"),SourceKind::RawResume).is_err());
        let target=root.0.join("initialized");
        let manifest=migrate_soft_diffusion(&source,&target,SourceKind::AveragedInitialization).unwrap();
        assert_eq!(manifest.ablation_switches["optimizer_treatment"],"fresh_optimizer_initialization");
        let reader=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
        assert!(reader.metadata().is_empty());
        assert!(reader.scalars().is_empty());
        assert!(reader.into_tensors().unwrap().is_empty());
    }

    #[test]
    fn rejects_identity_checksum_shape_and_truncated_adam_without_publishing() {
        let root=Root::new();
        let source=root.0.join("bad");
        let mut manifest=fixture(&source,true,3,0.0);
        let target=root.0.join("target");
        manifest.ablation_switches.insert("proposal_rng_policy".into(),"wrong".into());
        write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
        assert!(migrate_soft_diffusion(&source,&target,SourceKind::RawResume).is_err());
        assert!(!target.exists());
        manifest.ablation_switches=old_switches(&config());
        let mut tensors=table(&source.join(WEIGHTS_FILE)).into_values().collect::<Vec<_>>();
        let step=tensors.iter_mut().find(|t| t.name==STEP).unwrap();
        step.shape=vec![5,config().denoiser.hidden*2].into();
        write_pack(&source.join(WEIGHTS_FILE),tensors,BTreeMap::new(),BTreeMap::new()).unwrap();
        update_files(&source,&mut manifest,&[WEIGHTS_FILE]).unwrap();
        write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
        assert!(migrate_soft_diffusion(&source,&target,SourceKind::RawResume).is_err());
        assert!(!target.exists());
        let raw=root.0.join("truncated");
        let mut manifest=fixture(&raw,true,3,0.0);
        let reader=Reader::from_file_exact(raw.join(OPTIMIZER_FILE)).unwrap();
        let metadata=reader.metadata().clone();
        let scalars=reader.scalars().clone();
        let mut tensors=reader.into_tensors().unwrap();
        tensors.remove(0);
        write_pack(&raw.join(OPTIMIZER_FILE),tensors,metadata,scalars).unwrap();
        update_files(&raw,&mut manifest,&[OPTIMIZER_FILE]).unwrap();
        write_json(&raw.join(MANIFEST_FILE),&manifest).unwrap();
        assert!(migrate_soft_diffusion(&raw,&target,SourceKind::RawResume).is_err());
        assert!(!target.exists());
        std::fs::write(raw.join(OPTIMIZER_FILE),b"tampered").unwrap();
        assert!(migrate_soft_diffusion(&raw,&target,SourceKind::AveragedInitialization).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn averages_read_only_bundles_without_mutating_sources() {
        use std::os::unix::fs::PermissionsExt;
        struct Writable(Vec<PathBuf>);
        impl Drop for Writable {
            fn drop(&mut self) {
                for path in &self.0 { std::fs::set_permissions(path,std::fs::Permissions::from_mode(0o755)).unwrap(); }
            }
        }
        let root=Root::new();
        let inputs=[root.0.join("first"),root.0.join("last")];
        let originals=[fixture(&inputs[0],false,2,0.0),fixture(&inputs[1],false,3,4.0)];
        for input in &inputs {
            for entry in std::fs::read_dir(input).unwrap() {
                std::fs::set_permissions(entry.unwrap().path(),std::fs::Permissions::from_mode(0o444)).unwrap();
            }
            std::fs::set_permissions(input,std::fs::Permissions::from_mode(0o555)).unwrap();
        }
        let _restore=Writable(inputs.to_vec());
        let output=root.0.join("mean");
        average_weights(&output,&inputs).unwrap();
        assert!(!std::fs::metadata(output.join(MANIFEST_FILE)).unwrap().permissions().readonly());
        for (path,original) in inputs.iter().zip(originals) {
            assert!(std::fs::metadata(path).unwrap().permissions().readonly());
            assert_eq!(closed_bundle(path).unwrap(),original);
        }
    }

    #[test]
    fn legacy_runtime_option_removal_preserves_every_other_value_and_is_strict() {
        let original=resume(2074);
        let (unchanged,fields)=migrate_resume(original.clone()).unwrap();
        assert_eq!(unchanged,original);
        assert!(fields.is_empty());
        let mut old=original.clone();
        old["recorded_options"]["draws_per_round"]=json!(16);
        let (converted,fields)=migrate_resume(old.clone()).unwrap();
        assert_eq!(converted,original);
        assert_eq!(fields,["recorded_options.draws_per_round"]);
        old["recorded_options"]["draws_per_round"]=json!(8);
        assert!(migrate_resume(old).is_err());
        let mut foreign=original;
        foreign["recorded_options"]["foreign_runtime_option"]=json!(true);
        assert!(migrate_resume(foreign).is_err());
    }

    #[test]
    fn rejects_non_sixteen_legacy_denoiser_option_without_publishing() {
        let root=Root::new();
        let source=root.0.join("bad-draws");
        let mut manifest=fixture(&source,true,3,0.0);
        let mut value=read_json(&source.join(CONFIG_FILE)).unwrap();
        value["denoiser"]["draws_per_round"]=json!(8);
        write_json(&source.join(CONFIG_FILE),&value).unwrap();
        manifest.ablation_switches.insert("triplet_denoiser".into(),value["denoiser"].to_string());
        update_files(&source,&mut manifest,&[CONFIG_FILE]).unwrap();
        write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
        let target=root.0.join("target");
        assert!(migrate_soft_diffusion(&source,&target,SourceKind::RawResume).is_err());
        assert!(!target.exists());
    }

    #[test]
    fn row_copy_is_byte_exact_for_all_supported_weight_dtypes() {
        for dtype in [DType::F32,DType::F16,DType::BF16] {
            let tensor=bridge::from_data(TensorData::new(vec![0.25,1.5,2.75,3.5],[2,2]).convert_dtype(dtype),STEP.into(),Some(11));
            let row=row_zero(&tensor,BIAS.into()).unwrap();
            assert_eq!(row.dtype,dtype);
            assert!(shape_is(&row,&[2]));
            let source=tensor.to_bytes().unwrap();
            assert_eq!(&row.to_bytes().unwrap()[..],&source[..source.len()/2]);
        }
    }
}
