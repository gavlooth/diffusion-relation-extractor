//! Explicit, checksum-verified architecture imports; ordinary native bundle loading stays strict.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

use burn::lr_scheduler::module_lr_scheduler::{ModuleLearningRate, ModuleLrScheduler};
use burn::module::{Module, ParamGroup};
use burn::optim::{AdamWConfig, ModuleOptimizer};
use burn::prelude::Device;
use burn::tensor::{Bytes, DType, Shape};
use burn::store::burn_pack::{Reader, Tensor as PackedTensor, Writer};
use burn::store::ModuleSnapshot;
use serde::Serialize;
use serde_json::Value;

use crate::config::{OptimizerConfig, RelationExtractorConfig};
use super::checkpoint_bundle::{Bundle, BundleError, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE,
    load_bundle_tokenizer, verified_bundle_manifest, verified_legacy_bundle_manifest};
use super::production_checkpoint::{NonfiniteGradientBatch, ResumeState, OPTIMIZER_FILE, RESUME_FILE, read_resume, save_production_bundle};

pub const EXP004_MODEL: &str = "multilingual_diffusion_relation_extractor_exp004";
pub const EXP004_SOURCE_STEP: usize = 5250;
pub const V2_LEARNED_OUTPUT_POLICY: &str = "learned_output_heads_v2";
pub const V3_LEARNED_OUTPUT_POLICY: &str = "learned_output_heads_v3";
const V3_REMASK_FEATURES: usize = 112;
const DECIDER_FIRST_WEIGHT: &str = "refinement_decider.mlp.first.weight";

#[derive(Debug, Serialize)]
pub struct ImportedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub param_id: Option<u64>,
    pub elements: usize,
}

#[derive(Debug, Serialize)]
pub struct ImportEvent {
    pub source_model: String,
    pub model: &'static str,
    pub learned_output_policy: &'static str,
    pub retained_names: Vec<String>,
    pub missing_names: Vec<String>,
    pub unused_names: Vec<String>,
    pub retained_param_ids: BTreeMap<String, u64>,
    pub initialized_param_ids: BTreeMap<String, u64>,
    pub retained_parameter_count: usize,
    pub unused_parameter_count: usize,
    pub source_unused_tensors: Vec<ImportedTensor>,
    pub calibration_reused: bool,
    pub removed_legacy_config_self_conditioning: Option<Value>,
    pub removed_legacy_manifest_self_conditioning_converged_at: Option<Value>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub resume_migration: Option<ResumeMigrationEvent>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub parameter_inventory: Option<crate::model::ParameterInventory>,
}

#[derive(Debug,Serialize)]
pub struct ResumeMigrationEvent {
    pub source_version: u32,
    pub version: u32,
    pub source_selection_mode: Option<String>,
    pub removed_self_conditioning: Option<Value>,
    pub source_packing_policy: String,
    pub packing_policy: &'static str,
}

#[derive(Debug, Serialize)]
pub struct OptimizerImportEvent {
    pub retained_param_ids: Vec<u64>,
    pub removed_param_ids: Vec<u64>,
    pub retained_state_tensors: usize,
    pub retained_state_scalars: usize,
    pub newly_initialized_states: usize,
}

fn new_parameter(name: &str) -> bool {
    ["boundary_pair_scorer.","fact_output_decider.","duplicate_fact_detector.","same_entity_linker.","refinement_decider.","denoiser.joint_circuit."]
        .iter().any(|prefix|name.starts_with(prefix)) || name=="denoiser.retained_markers" || matches!(name,
        "denoiser.source_query" | "denoiser.source_query_position.weight" |
        "denoiser.pointer_head.masks" |
        "denoiser.pointer_head.subject_start_query.weight" |
        "denoiser.pointer_head.subject_end_query.weight" |
        "denoiser.pointer_head.object_start_query.weight" |
        "denoiser.pointer_head.object_end_query.weight" |
        "denoiser.pointer_head.subject_start_byte_query.weight" |
        "denoiser.pointer_head.subject_end_byte_query.weight" |
        "denoiser.pointer_head.object_start_byte_query.weight" |
        "denoiser.pointer_head.object_end_byte_query.weight")
}

fn removed_parameter(name: &str) -> bool {
    name.starts_with("span_proposer.") || name.starts_with("remask_decider.") || matches!(name,
        "denoiser.pointer_head.subject_query.weight" |
        "denoiser.pointer_head.object_query.weight" |
        "denoiser.pointer_head.subject_mask" |
        "denoiser.pointer_head.object_mask")
}

fn migrate_config(mut value: Value) -> Result<(RelationExtractorConfig,String),BundleError> {
    let object = value.as_object_mut().ok_or_else(||BundleError::Config("legacy config is not an object".into()))?;
    let source_model = object.get("model").and_then(Value::as_str)
        .filter(|name|!name.is_empty()).ok_or_else(||BundleError::Config("legacy config has no model identifier".into()))?.to_owned();
    if source_model == EXP004_MODEL {
        return Err(BundleError::Config("current EXP-004 bundles must use strict load_bundle, not legacy import".into()));
    }
    object.insert("model".into(),Value::String(EXP004_MODEL.into()));
    object.insert("learned_output_policy".into(),Value::String(crate::config::LEARNED_OUTPUT_POLICY.into()));
    object.remove("span_proposer");
    insert_circuit_defaults(object)?;
    let guidance=object.get_mut("guidance").and_then(Value::as_object_mut)
        .ok_or_else(||BundleError::Config("legacy config has no guidance object".into()))?;
    guidance.remove("constraints_enabled");
    let denoiser=object.get_mut("denoiser").and_then(Value::as_object_mut)
        .ok_or_else(||BundleError::Config("legacy config has no denoiser object".into()))?;
    denoiser.insert("source_queries".into(),serde_json::json!({"minimum":64,"density_numerator":10,"density_denominator":29}));
    denoiser.insert("refinement_steps".into(),Value::from(8));
    denoiser.insert("max_refinement_steps".into(),Value::from(8));
    let train=object.get_mut("train").and_then(Value::as_object_mut)
        .ok_or_else(||BundleError::Config("legacy config has no train object".into()))?;
    train.remove("masked_pointer_training");
    train.remove("span_loss_weight");
    train.entry("mention_boundary_loss_weight").or_insert(Value::from(1.0));
    insert_exploration_defaults(train);
    train.remove("self_conditioning");
    train.remove("adaptive_refinement");
    let denoiser=train.get_mut("denoiser").and_then(Value::as_object_mut)
        .ok_or_else(||BundleError::Config("legacy config has no train.denoiser object".into()))?;
    for field in ["corruption","self_condition_temperature","self_condition_from_prior",
        "unroll_refinement","randomize_chain_length","refinement_chain_steps"] {
        denoiser.remove(field);
    }
    let config: RelationExtractorConfig = serde_json::from_value(value)
        .map_err(|error|BundleError::Config(error.to_string()))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    Ok((config,source_model))
}

fn tensor_info(tensor: &PackedTensor) -> Result<ImportedTensor,BundleError> {
    let elements = tensor.shape.iter().try_fold(1usize,|size,&dimension|size.checked_mul(dimension))
        .ok_or_else(||BundleError::Weights(format!("tensor shape overflows: {}",tensor.name)))?;
    Ok(ImportedTensor {name:tensor.name.clone(),shape:tensor.shape.to_vec(),param_id:tensor.param_id,elements})
}

fn apply_imported_weights<M: Module>(model: &mut M, tensors: Vec<PackedTensor>, source_model: String)
    -> Result<ImportEvent,BundleError> {
    let mut source = BTreeMap::new();
    for tensor in &tensors {
        let info = tensor_info(tensor)?;
        if source.insert(tensor.name.clone(),info).is_some() {
            return Err(BundleError::Weights(format!("duplicate source tensor {}",tensor.name)));
        }
    }
    let result = model.apply(tensors,None,None,false);
    if !result.errors.is_empty() || !result.skipped.is_empty()
        || result.missing.iter().any(|(name,_)|!new_parameter(name))
        || result.unused.iter().any(|name|!removed_parameter(name)) {
        return Err(BundleError::Weights(format!("EXP-004 import rejected parameter differences: {result}")));
    }
    if result.applied.is_empty() {
        return Err(BundleError::Weights("EXP-004 import retained no parameters".into()));
    }
    let destination: BTreeMap<_,_> = model.collect(None,None,false).into_iter()
        .map(|tensor|(tensor.name,tensor.param_id)).collect();
    let source_ids:BTreeSet<_>=source.values().filter_map(|tensor|tensor.param_id).collect();
    let mut unique_ids=BTreeMap::new();
    for (name,id) in &destination {
        if let Some(id)=id
            && let Some(previous)=unique_ids.insert(*id,name) {
            return Err(BundleError::Weights(format!("parameter ID {id} is shared by {previous} and {name}")));
        }
    }
    let mut initialized_param_ids=BTreeMap::new();
    for (name,_) in &result.missing {
        let id=destination.get(name).copied().flatten()
            .ok_or_else(||BundleError::Weights(format!("new parameter {name} has no identity")))?;
        if source_ids.contains(&id) {
            return Err(BundleError::Weights(format!("new parameter {name} reuses source parameter ID {id}")));
        }
        initialized_param_ids.insert(name.clone(),id);
    }
    let mut retained_param_ids = BTreeMap::new();
    let mut retained_parameter_count = 0;
    for name in &result.applied {
        let info = source.get(name).ok_or_else(||BundleError::Weights(format!("missing applied source tensor {name}")))?;
        if destination.get(name) != Some(&info.param_id) {
            return Err(BundleError::Weights(format!("retained parameter ID changed for {name}")));
        }
        if let Some(id) = info.param_id { retained_param_ids.insert(name.clone(),id); }
        retained_parameter_count += info.elements;
    }
    let mut source_unused_tensors = Vec::with_capacity(result.unused.len());
    for name in &result.unused {
        source_unused_tensors.push(source.remove(name).ok_or_else(||BundleError::Weights(format!("missing unused source tensor {name}")))?);
    }
    let unused_parameter_count = source_unused_tensors.iter().map(|tensor|tensor.elements).sum();
    Ok(ImportEvent {source_model,model:EXP004_MODEL,learned_output_policy:crate::config::LEARNED_OUTPUT_POLICY,retained_names:result.applied,
        missing_names:result.missing.into_iter().map(|(name,_)|name).collect(),unused_names:result.unused,retained_param_ids,initialized_param_ids,retained_parameter_count,
        unused_parameter_count,source_unused_tensors,calibration_reused:false,
        removed_legacy_config_self_conditioning:None,removed_legacy_manifest_self_conditioning_converged_at:None,
        resume_migration:None,parameter_inventory:None})
}

fn migrate_resume(mut value: Value) -> Result<(ResumeState,ResumeMigrationEvent),BundleError> {
    let object=value.as_object_mut().ok_or_else(||BundleError::Format("source resume is not an object".into()))?;
    if object.get("version").and_then(Value::as_u64) != Some(4) {
        return Err(BundleError::Format("explicit legacy EXP-004 import requires resume version4".into()));
    }
    if object.get("next_step").and_then(Value::as_u64) != Some(EXP004_SOURCE_STEP as u64) {
        return Err(BundleError::Format("learned-output experiment import requires the immutable step5250 source".into()));
    }
    let source_packing_policy=object.get("packing_policy").and_then(Value::as_str)
        .ok_or_else(||BundleError::Format("legacy resume has no packing policy".into()))?.to_owned();
    let packing_policy=super::production_packing::PACKING_POLICY;
    object.insert("packing_policy".into(),Value::String(packing_policy.into()));
    let source_selection_mode=object.get("selection_mode").and_then(Value::as_str).map(str::to_owned);
    if source_selection_mode.as_deref()==Some("masked_pointer") {
        object.insert("selection_mode".into(),Value::String("proposed_entities".into()));
    }
    let removed_self_conditioning=object.remove("self_conditioning");
    object.insert("version".into(),Value::from(5));
    let state=serde_json::from_value(value).map_err(|error|BundleError::Format(format!("legacy resume migration: {error}")))?;
    Ok((state,ResumeMigrationEvent {source_version:4,version:5,source_selection_mode,removed_self_conditioning,source_packing_policy,packing_policy}))
}

/// Only the explicit experiment-start route may change the architecture of a saved source.
/// Every source member is checked first; source calibration is never attached to the new model.
pub fn import_exp004_bundle(dir: &Path, device: &Device) -> Result<(Bundle,ResumeState,ImportEvent),BundleError> {
    let (manifest,removed_manifest_self_conditioning)=verified_legacy_bundle_manifest(dir)?;
    let members: BTreeSet<_> = manifest.files.iter().map(|entry|entry.file.as_str()).collect();
    for entry in std::fs::read_dir(dir).map_err(|error|BundleError::Io(dir.to_owned(),error.to_string()))? {
        let entry = entry.map_err(|error|BundleError::Io(dir.to_owned(),error.to_string()))?;
        let name = entry.file_name();
        let name = name.to_str().ok_or_else(||BundleError::Format("non-UTF-8 bundle member".into()))?;
        if name != MANIFEST_FILE && !members.contains(name) {
            return Err(BundleError::Format(format!("source member {name} has no checksum")));
        }
    }
    if !members.contains("optimizer.bpk") || !members.contains("resume.json") {
        return Err(BundleError::Format("experiment source must include checksummed optimizer and resume records".into()));
    }
    let config_path = dir.join(CONFIG_FILE);
    let value: Value = serde_json::from_reader(std::fs::File::open(&config_path)
        .map_err(|error|BundleError::Io(config_path.clone(),error.to_string()))?)
        .map_err(|error|BundleError::Json(config_path,error.to_string()))?;
    let removed_config_self_conditioning=value.get("train").and_then(|train|train.get("self_conditioning")).cloned();
    let (config,source_model) = migrate_config(value)?;
    let resume_path=dir.join("resume.json");
    let resume_value=serde_json::from_reader(std::fs::File::open(&resume_path)
        .map_err(|error|BundleError::Io(resume_path.clone(),error.to_string()))?)
        .map_err(|error|BundleError::Json(resume_path,error.to_string()))?;
    let (resume,resume_migration)=migrate_resume(resume_value)?;
    if manifest.optimizer_steps!=resume.next_step {
        return Err(BundleError::Format("source manifest and resume optimizer positions differ".into()));
    }
    let (tokenizer_files,tokenizer) = load_bundle_tokenizer(dir,&config,&manifest)?;
    let tensors = Reader::from_file_exact(dir.join(WEIGHTS_FILE))
        .and_then(Reader::into_tensors).map_err(|error|BundleError::Weights(error.to_string()))?;
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1));
    let mut model = config.init(device).map_err(|error|BundleError::Config(error.to_string()))?;
    let mut event = apply_imported_weights(&mut model,tensors,source_model)?;
    event.removed_legacy_config_self_conditioning=removed_config_self_conditioning;
    event.removed_legacy_manifest_self_conditioning_converged_at=removed_manifest_self_conditioning;
    event.resume_migration=Some(resume_migration);
    event.parameter_inventory=Some(model.parameter_inventory());
    Ok((Bundle {dir:dir.to_owned(),config,model,tokenizer,tokenizer_files,manifest},resume,event))
}

fn insert_exploration_defaults(train:&mut serde_json::Map<String,Value>) {
    let defaults=crate::config::TrainConfig::new();
    train.entry("refinement_exploration_probability").or_insert(Value::from(defaults.refinement_exploration_probability));
    train.entry("refinement_exploration_seed").or_insert(Value::from(defaults.refinement_exploration_seed));
    train.entry("refinement_exploration_seed_contract").or_insert(Value::String(defaults.refinement_exploration_seed_contract));
}

fn insert_circuit_defaults(object:&mut serde_json::Map<String,Value>)->Result<(),BundleError> {
    let denoiser=object.get_mut("denoiser").and_then(Value::as_object_mut)
        .ok_or_else(||BundleError::Config("source config has no denoiser object".into()))?;
    denoiser.entry("circuit_states").or_insert(Value::from(32));
    denoiser.entry("circuit_leaf_bound").or_insert(Value::from(8.0));
    let train=object.get_mut("train").and_then(Value::as_object_mut)
        .ok_or_else(||BundleError::Config("source config has no train object".into()))?;
    train.entry("coupling_loss_weight").or_insert(Value::from(1.0));
    Ok(())
}

fn migrate_v2_config(mut value:Value)->Result<RelationExtractorConfig,BundleError> {
    if value.get("model").and_then(Value::as_str)!=Some(EXP004_MODEL)
        || value.get("learned_output_policy").and_then(Value::as_str)!=Some(V2_LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Config("explicit v2 import requires an EXP-004 learned_output_heads_v2 source".into()));
    }
    value["learned_output_policy"]=Value::String(crate::config::LEARNED_OUTPUT_POLICY.into());
    insert_circuit_defaults(value.as_object_mut().expect("checked source config object"))?;
    let train=value.get_mut("train").and_then(Value::as_object_mut)
        .ok_or_else(||BundleError::Config("v2 source has no train object".into()))?;
    insert_exploration_defaults(train);
    let config:RelationExtractorConfig=serde_json::from_value(value).map_err(|error|BundleError::Config(error.to_string()))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    Ok(config)
}

fn apply_v2_weights<M:Module>(model:&mut M,tensors:Vec<PackedTensor>)->Result<ImportEvent,BundleError> {
    let compatible=|name:&str|!name.starts_with("refinement_decider.")&&name!="denoiser.retained_markers"
        &&!name.starts_with("denoiser.joint_circuit.");
    let expected:BTreeMap<_,_>=model.collect(None,None,false).into_iter()
        .filter(|tensor|compatible(&tensor.name)).map(|tensor|(tensor.name,tensor.shape)).collect();
    let mut actual=BTreeMap::new();
    let mut retired=0;
    for tensor in &tensors {
        if tensor.name.starts_with("remask_decider.") {retired+=1;continue;}
        if !compatible(&tensor.name) || actual.insert(tensor.name.clone(),tensor.shape.clone()).is_some() {
            return Err(BundleError::Weights(format!("unexpected or duplicate v2 source parameter {}",tensor.name)));
        }
    }
    if retired==0 || actual!=expected {
        return Err(BundleError::Weights("v2 import requires every compatible parameter with its exact shape and the retired remasking module".into()));
    }
    apply_imported_weights(model,tensors,EXP004_MODEL.into())
}

#[derive(Debug,Serialize)]
pub struct RefinementImportReport {
    pub source:PathBuf,
    pub output:PathBuf,
    pub source_learned_output_policy:&'static str,
    pub source_manifest_sha256:String,
    pub model:ImportEvent,
    pub optimizer:OptimizerImportEvent,
    pub next_step:usize,
    pub consumed_tokens:u64,
    pub learning_rate:f64,
    pub loader_preserved:bool,
    pub schedule_preserved:bool,
    /// The v2 run's unfinished non-finite-gradient record, if any. It described attempts by the
    /// retired architecture, so it is moved here instead of blocking the imported model. The loader is unchanged:
    /// its first update recomputes the same logical batch with its own first attempt and retry.
    /// Cumulative retry/failure counters stay in the resume state.
    pub source_pending_nonfinite_gradient:Option<NonfiniteGradientBatch>,
}

/// Import into a newly created run directory without starting training or changing the source.
/// The compatible native tensors keep their identities and Adam state; refinement, retained markers
/// and the circuit are initialized. Loader, LR history and cumulative counters are unchanged;
/// only a pending v2 non-finite-gradient record moves from the resume state to the import report.
pub fn import_v2_bundle(source:&Path,output:&Path,device:&Device)->Result<RefinementImportReport,BundleError> {
    let source=std::fs::canonicalize(source).map_err(|error|BundleError::Io(source.to_owned(),error.to_string()))?;
    let parent=output.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|error|BundleError::Io(parent.to_owned(),error.to_string()))?;
    let name=output.file_name().ok_or_else(||BundleError::Format("v2 import needs a new output directory name".into()))?;
    let output=parent.join(name);
    if output.exists() || output.starts_with(&source) {
        return Err(BundleError::Format("v2 import requires a new output directory outside the immutable source bundle".into()));
    }
    let manifest=verified_bundle_manifest(&source)?;
    if manifest.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(V2_LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Format("explicit v2 import requires a learned_output_heads_v2 manifest".into()));
    }
    let members:BTreeSet<_>=manifest.files.iter().map(|entry|entry.file.as_str()).collect();
    for entry in std::fs::read_dir(&source).map_err(|error|BundleError::Io(source.clone(),error.to_string()))? {
        let entry=entry.map_err(|error|BundleError::Io(source.clone(),error.to_string()))?;
        let name=entry.file_name();
        let name=name.to_str().ok_or_else(||BundleError::Format("non-UTF-8 source member".into()))?;
        if name!=MANIFEST_FILE&&!members.contains(name) {
            return Err(BundleError::Format(format!("source member {name} has no checksum")));
        }
    }
    if !members.contains(OPTIMIZER_FILE)||!members.contains(RESUME_FILE) {
        return Err(BundleError::Format("v2 import requires checksummed optimizer and resume records".into()));
    }
    let config_path=source.join(CONFIG_FILE);
    let value:Value=serde_json::from_reader(std::fs::File::open(&config_path)
        .map_err(|error|BundleError::Io(config_path.clone(),error.to_string()))?)
        .map_err(|error|BundleError::Json(config_path,error.to_string()))?;
    let config=migrate_v2_config(value)?;
    let mut resume=read_resume(&source)?;
    if manifest.optimizer_steps!=resume.next_step || manifest.phase!=resume.phase() {
        return Err(BundleError::Format("v2 manifest and resume training positions differ".into()));
    }
    let (tokenizer_files,_)=load_bundle_tokenizer(&source,&config,&manifest)?;
    let tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).and_then(Reader::into_tensors)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1));
    let mut model=config.init(device).map_err(|error|BundleError::Config(error.to_string()))?;
    let mut model_event=apply_v2_weights(&mut model,tensors)?;
    model_event.parameter_inventory=Some(model.parameter_inventory());
    let source_manifest_sha256=super::checkpoint_bundle::checksum(&source.join(MANIFEST_FILE))?;
    std::fs::create_dir(&output).map_err(|error|BundleError::Io(output.clone(),error.to_string()))?;
    let result=(|| {
        let (optimizer,optimizer_event)=load_optimizer_in(&source.join(OPTIMIZER_FILE),&model,&config.train.optimizer,&output)
            .map_err(BundleError::Weights)?;
        let retired_ids:BTreeSet<_>=model_event.source_unused_tensors.iter().filter_map(|tensor|tensor.param_id).collect();
        if optimizer_event.removed_param_ids.iter().any(|id|!retired_ids.contains(id))
            || model_event.initialized_param_ids.values().any(|id|optimizer_event.retained_param_ids.contains(id)) {
            return Err(BundleError::Weights("v2 optimizer contains state outside the verified compatible and retired parameter inventories".into()));
        }
        let source_pending_nonfinite_gradient=resume.nonfinite_gradient_batch.take();
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let report=RefinementImportReport {source,output:output.clone(),source_learned_output_policy:V2_LEARNED_OUTPUT_POLICY,
            source_manifest_sha256,model:model_event,optimizer:optimizer_event,next_step:resume.next_step,
            consumed_tokens:resume.consumed_tokens,learning_rate:resume.learning_rate(&config.train.optimizer,resume.next_step),
            loader_preserved:true,schedule_preserved:true,source_pending_nonfinite_gradient};
        let path=output.join("refinement_import.json");
        let bytes=serde_json::to_vec_pretty(&report).map_err(|error|BundleError::Json(path.clone(),error.to_string()))?;
        std::fs::write(&path,bytes).map_err(|error|BundleError::Io(path,error.to_string()))?;
        Ok(report)
    })();
    if result.is_err() {let _=std::fs::remove_dir_all(&output);}
    result
}

#[derive(Debug,Serialize)]
pub struct WidenedParameter {
    pub name:String,
    pub param_id:u64,
    pub source_shape:Vec<usize>,
    pub shape:Vec<usize>,
    pub input_insertion:usize,
    pub added_inputs:usize,
}

#[derive(Debug,Serialize)]
pub struct ExtendedEmbedding {
    pub name:String,
    pub param_id:u64,
    pub source_shape:Vec<usize>,
    pub shape:Vec<usize>,
    pub copied_row:usize,
}

/// Preserve the eight imported rows byte-for-byte; new weight rows copy row seven,
/// while their Adam moments are positive zero and retain the tensor's original Adam time.
fn extend_embedding_tensor(tensor:PackedTensor,extension:&ExtendedEmbedding,copy_row:bool)->Result<PackedTensor,String> {
    if extension.source_shape.len()!=2||extension.shape.len()!=2
        ||extension.source_shape[0]!=8||extension.shape[0]!=10
        ||extension.source_shape[1]!=extension.shape[1]||extension.copied_row!=7
        ||tensor.shape.as_slice()!=extension.source_shape.as_slice()
        ||tensor.param_id!=Some(extension.param_id)
        ||!matches!(tensor.dtype,DType::F16|DType::BF16|DType::F32|DType::Flex32|DType::F64) {
        return Err(format!("invalid source tensor for embedding extension: {}",tensor.name));
    }
    let (name,dtype,_,param_id,bytes)=tensor.into_parts().map_err(|error|error.to_string())?;
    let row_bytes=extension.source_shape[1].checked_mul(dtype.size()).ok_or("embedding row size overflows")?;
    let expected=8usize.checked_mul(row_bytes).ok_or("embedding source size overflows")?;
    let capacity=10usize.checked_mul(row_bytes).ok_or("embedding destination size overflows")?;
    if bytes.len()!=expected {return Err(format!("invalid embedding bytes: {name}"));}
    let mut extended=Vec::with_capacity(capacity);
    extended.extend_from_slice(&bytes);
    if copy_row {
        let row=&bytes[7*row_bytes..];
        extended.extend_from_slice(row);
        extended.extend_from_slice(row);
    } else {extended.resize(capacity,0);}
    Ok(PackedTensor::new(name,dtype,extension.shape.clone(),param_id,Bytes::from_bytes_vec(extended)))
}

#[derive(Debug,Serialize)]
pub struct CircuitImportReport {
    pub source:PathBuf,
    pub output:PathBuf,
    pub source_learned_output_policy:&'static str,
    pub source_manifest_sha256:String,
    pub model:ImportEvent,
    pub optimizer:OptimizerImportEvent,
    pub widened_parameter:WidenedParameter,
    pub next_step:usize,
    pub consumed_tokens:u64,
    pub learning_rate:f64,
    pub loader_preserved:bool,
    pub schedule_preserved:bool,
    pub resume_preserved:bool,
}

fn migrate_v3_config(mut value:Value)->Result<RelationExtractorConfig,BundleError> {
    if value.get("model").and_then(Value::as_str)!=Some(EXP004_MODEL)
        ||value.get("learned_output_policy").and_then(Value::as_str)!=Some(V3_LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Config("explicit v3 import requires an EXP-004 learned_output_heads_v3 source".into()));
    }
    value["learned_output_policy"]=Value::String(crate::config::LEARNED_OUTPUT_POLICY.into());
    insert_circuit_defaults(value.as_object_mut().expect("checked source config object"))?;
    let config:RelationExtractorConfig=serde_json::from_value(value).map_err(|error|BundleError::Config(error.to_string()))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    Ok(config)
}

/// Burn linear weights are [input, output]. Insert the six features before the unchanged round embedding.
/// Copy raw bytes rather than converting floats, preserving every existing value and its dtype exactly.
fn widen_decider_tensor(tensor:PackedTensor,widening:&WidenedParameter)->Result<PackedTensor,String> {
    if tensor.shape.as_slice()!=widening.source_shape.as_slice()
        ||tensor.param_id!=Some(widening.param_id)
        ||!matches!(tensor.dtype,DType::F16|DType::BF16|DType::F32|DType::Flex32|DType::F64) {
        return Err(format!("invalid source tensor for decider widening: {}",tensor.name));
    }
    let (name,dtype,_,param_id,bytes)=tensor.into_parts().map_err(|error|error.to_string())?;
    let row_bytes=widening.source_shape[1].checked_mul(dtype.size()).ok_or("decider row size overflows")?;
    let split=widening.input_insertion.checked_mul(row_bytes).ok_or("decider insertion overflows")?;
    let added=widening.added_inputs.checked_mul(row_bytes).ok_or("decider extension overflows")?;
    let expected=widening.source_shape[0].checked_mul(row_bytes).ok_or("decider source size overflows")?;
    if bytes.len()!=expected||split>expected {return Err(format!("invalid decider bytes: {name}"));}
    let mut widened=Vec::with_capacity(expected.checked_add(added).ok_or("decider size overflows")?);
    widened.extend_from_slice(&bytes[..split]);
    widened.resize(split+added,0);
    widened.extend_from_slice(&bytes[split..]);
    Ok(PackedTensor::new(name,dtype,widening.shape.clone(),param_id,Bytes::from_bytes_vec(widened)))
}

fn apply_v3_weights<M:Module>(model:&mut M,mut tensors:Vec<PackedTensor>,hidden:usize)
    ->Result<(ImportEvent,WidenedParameter),BundleError> {
    let mut expected:BTreeMap<_,_>=model.collect(None,None,false).into_iter()
        .filter(|tensor|!tensor.name.starts_with("denoiser.joint_circuit."))
        .map(|tensor|(tensor.name,(tensor.shape,tensor.dtype))).collect();
    let (shape,_)=expected.get_mut(DECIDER_FIRST_WEIGHT)
        .ok_or_else(||BundleError::Weights("destination has no refinement first layer".into()))?;
    let added_inputs=dre_relations::joint_circuit::CIRCUIT_FEATURES;
    let input_insertion=hidden+V3_REMASK_FEATURES;
    if shape.len()!=2||shape[0]!=input_insertion+added_inputs+512||shape[1]!=512 {
        return Err(BundleError::Weights("destination refinement first-layer shape differs from the v4 input layout".into()));
    }
    shape[0]-=added_inputs;
    let mut actual=BTreeMap::new();
    for tensor in &tensors {
        if actual.insert(tensor.name.clone(),(tensor.shape.clone(),tensor.dtype)).is_some() {
            return Err(BundleError::Weights(format!("duplicate v3 source parameter {}",tensor.name)));
        }
    }
    if actual!=expected {
        return Err(BundleError::Weights("v3 import requires every existing parameter with its exact source shape and dtype; only the circuit may be absent".into()));
    }
    let first=tensors.iter_mut().find(|tensor|tensor.name==DECIDER_FIRST_WEIGHT).expect("verified first layer");
    let widening=WidenedParameter {name:first.name.clone(),
        param_id:first.param_id.ok_or_else(||BundleError::Weights("v3 decider first layer has no parameter ID".into()))?,
        source_shape:first.shape.to_vec(),shape:vec![first.shape[0]+added_inputs,first.shape[1]],input_insertion,added_inputs};
    *first=widen_decider_tensor(first.clone(),&widening).map_err(BundleError::Weights)?;
    let mut event=apply_imported_weights(model,tensors,EXP004_MODEL.into())?;
    if event.missing_names.is_empty()||event.missing_names.iter().any(|name|!name.starts_with("denoiser.joint_circuit."))
        ||!event.unused_names.is_empty() {
        return Err(BundleError::Weights("v3 import changed parameters outside the circuit and widened decider".into()));
    }
    event.retained_parameter_count-=added_inputs*widening.shape[1];
    Ok((event,widening))
}

/// Explicit v3-to-v4 import preserves resume bytes semantically and every existing parameter/Adam entry.
/// A pending non-finite batch belongs to its exact architecture and cannot be moved or retried by this import.
pub fn import_v3_bundle(source:&Path,output:&Path,device:&Device)->Result<CircuitImportReport,BundleError> {
    let source=std::fs::canonicalize(source).map_err(|error|BundleError::Io(source.to_owned(),error.to_string()))?;
    let parent=output.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|error|BundleError::Io(parent.to_owned(),error.to_string()))?;
    let name=output.file_name().ok_or_else(||BundleError::Format("v3 import needs a new output directory name".into()))?;
    let output=parent.join(name);
    if output.exists()||output.starts_with(&source) {
        return Err(BundleError::Format("v3 import requires a new output directory outside the immutable source bundle".into()));
    }
    let manifest=verified_bundle_manifest(&source)?;
    if manifest.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(V3_LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Format("explicit v3 import requires a learned_output_heads_v3 manifest".into()));
    }
    let members:BTreeSet<_>=manifest.files.iter().map(|entry|entry.file.as_str()).collect();
    for entry in std::fs::read_dir(&source).map_err(|error|BundleError::Io(source.clone(),error.to_string()))? {
        let entry=entry.map_err(|error|BundleError::Io(source.clone(),error.to_string()))?;
        let name=entry.file_name();
        let name=name.to_str().ok_or_else(||BundleError::Format("non-UTF-8 source member".into()))?;
        if name!=MANIFEST_FILE&&!members.contains(name) {
            return Err(BundleError::Format(format!("source member {name} has no checksum")));
        }
    }
    if !members.contains(OPTIMIZER_FILE)||!members.contains(RESUME_FILE) {
        return Err(BundleError::Format("v3 import requires checksummed optimizer and resume records".into()));
    }
    let config_path=source.join(CONFIG_FILE);
    let value:Value=serde_json::from_reader(std::fs::File::open(&config_path)
        .map_err(|error|BundleError::Io(config_path.clone(),error.to_string()))?)
        .map_err(|error|BundleError::Json(config_path,error.to_string()))?;
    let config=migrate_v3_config(value)?;
    for (key,expected) in [
        ("refinement_exploration_probability",config.train.refinement_exploration_probability.to_string()),
        ("refinement_exploration_seed",config.train.refinement_exploration_seed.to_string()),
        ("refinement_exploration_seed_contract",config.train.refinement_exploration_seed_contract.clone()),
    ] {
        if manifest.ablation_switches.get(key)!=Some(&expected) {
            return Err(BundleError::Format(format!("v3 source refinement replay contract differs: {key}")));
        }
    }
    let resume=read_resume(&source)?;
    if resume.nonfinite_gradient_batch.is_some() {
        return Err(BundleError::Format("v3 import refuses a source with a pending non-finite-gradient record".into()));
    }
    if manifest.optimizer_steps!=resume.next_step||manifest.phase!=resume.phase() {
        return Err(BundleError::Format("v3 manifest and resume training positions differ".into()));
    }
    let (tokenizer_files,_)=load_bundle_tokenizer(&source,&config,&manifest)?;
    let tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).and_then(Reader::into_tensors)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1));
    let mut model=config.init(device).map_err(|error|BundleError::Config(error.to_string()))?;
    let (mut model_event,widened_parameter)=apply_v3_weights(&mut model,tensors,config.denoiser.hidden)?;
    model_event.parameter_inventory=Some(model.parameter_inventory());
    let source_manifest_sha256=super::checkpoint_bundle::checksum(&source.join(MANIFEST_FILE))?;
    std::fs::create_dir(&output).map_err(|error|BundleError::Io(output.clone(),error.to_string()))?;
    let result=(|| {
        let (optimizer,optimizer_event)=load_optimizer_with_widening(&source.join(OPTIMIZER_FILE),&model,
            &config.train.optimizer,&output,Some(&widened_parameter)).map_err(BundleError::Weights)?;
        if !optimizer_event.removed_param_ids.is_empty()
            ||model_event.initialized_param_ids.values().any(|id|optimizer_event.retained_param_ids.contains(id)) {
            return Err(BundleError::Weights("v3 optimizer contains state outside the verified source parameter inventory".into()));
        }
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let report=CircuitImportReport {source,output:output.clone(),source_learned_output_policy:V3_LEARNED_OUTPUT_POLICY,
            source_manifest_sha256,model:model_event,optimizer:optimizer_event,widened_parameter,
            next_step:resume.next_step,consumed_tokens:resume.consumed_tokens,
            learning_rate:resume.learning_rate(&config.train.optimizer,resume.next_step),
            loader_preserved:true,schedule_preserved:true,resume_preserved:true};
        let path=output.join("circuit_import.json");
        let bytes=serde_json::to_vec_pretty(&report).map_err(|error|BundleError::Json(path.clone(),error.to_string()))?;
        std::fs::write(&path,bytes).map_err(|error|BundleError::Io(path,error.to_string()))?;
        Ok(report)
    })();
    if result.is_err() {let _=std::fs::remove_dir_all(&output);}
    result
}

#[derive(Debug,Serialize)]
pub struct RemappedParameter {
    pub source_name:String,
    pub name:String,
    pub param_id:u64,
}

#[derive(Debug,Serialize)]
pub struct InitializedParameter {
    pub tensor:ImportedTensor,
    pub initialization:String,
    pub copied_from:Vec<String>,
}

#[derive(Debug,Serialize)]
pub struct MentionImportReport {
    pub source:PathBuf,
    pub output:PathBuf,
    pub source_learned_output_policy:&'static str,
    pub source_manifest_sha256:String,
    pub model:ImportEvent,
    pub optimizer:OptimizerImportEvent,
    pub remapped_parameters:Vec<RemappedParameter>,
    pub extended_embeddings:Vec<ExtendedEmbedding>,
    pub initialized_parameters:Vec<InitializedParameter>,
    pub mention_inventory:Value,
    pub next_step:usize,
    pub consumed_tokens:u64,
    pub learning_rate:f64,
    pub loader_preserved:bool,
    /// Every original A4 schedule entry is unchanged; the declared A5 segment is appended separately.
    pub schedule_preserved:bool,
    /// Original loader, counters and resume fields are unchanged apart from the declared schedule append.
    pub resume_preserved:bool,
    pub appended_learning_rate_schedule:super::production_checkpoint::ScheduleChange,
}

/// Measure the immutable training shards recorded by the A4 loader using its phase-2 eligibility.
/// A missing corpus is an import error, not a reason to guess a span width or proposal density.
fn a5_mention_inventory(resume:&ResumeState,tokenizer:&dre_text::SentencePieceTokenizer,source_config:&RelationExtractorConfig)
    ->Result<(dre_relations::mention_head::MentionHeadConfig,Value),BundleError> {
    use std::io::{BufRead,BufReader};
    use dre_relations::mention_head::{MentionHeadConfig,MentionInventoryBuilder};
    let saved=resume.loader.get("shards").ok_or_else(||BundleError::Format(
        "v4 import requires the source loader's checksummed prepared training shards for mention inventory".into()))?;
    let shards:Vec<super::production_data::Shard>=serde_json::from_value(saved.clone())
        .map_err(|error|BundleError::Format(format!("invalid source training shard inventory: {error}")))?;
    if shards.is_empty() {return Err(BundleError::Format("v4 import has no prepared training shards".into()));}
    let shard_bytes=serde_json::to_vec(&shards).map_err(|error|BundleError::Format(error.to_string()))?;
    let data_identity=dre_text::source::sha256_hex(&dre_text::source::sha256(&shard_bytes));
    let mut inventory=MentionInventoryBuilder::new(&tokenizer.model_sha256_hex(),&data_identity)
        .map_err(BundleError::Format)?;
    let mut paths=BTreeSet::new();
    let labels=source_config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    let recovery:super::production_recovery::RecoveryJournal=resume.loader.get("allocation_recovery")
        .map(|value|serde_json::from_value(value.clone())).transpose()
        .map_err(|error|BundleError::Format(format!("invalid source allocation recovery: {error}")))?
        .unwrap_or_default();
    let mut skipped=BTreeMap::from([
        ("over_encoder_max_tokens",0u64),
        ("no_annotated_candidates_unknown_not_negative",0),
        ("allocator_refusal_single_document",0),
    ]);
    for shard in &shards {
        let path=std::fs::canonicalize(&shard.path).map_err(|error|BundleError::Io(shard.path.clone(),error.to_string()))?;
        if !paths.insert(path.clone()) {
            return Err(BundleError::Format(format!("duplicate prepared training shard: {}",shard.path.display())));
        }
        let actual=super::checkpoint_bundle::checksum(&path)?;
        if actual!=shard.sha256 {
            return Err(BundleError::Checksum {file:path.display().to_string(),expected:shard.sha256.clone(),actual});
        }
        let file=std::fs::File::open(&path).map_err(|error|BundleError::Io(path.clone(),error.to_string()))?;
        if file.metadata().map_err(|error|BundleError::Io(path.clone(),error.to_string()))?.len()!=shard.bytes {
            return Err(BundleError::Format(format!("prepared training shard size differs: {}",path.display())));
        }
        let mut records=0u64;
        for line in BufReader::new(file).lines() {
            let line=line.map_err(|error|BundleError::Io(path.clone(),error.to_string()))?;
            let record:crate::data::Record=serde_json::from_str(&line)
                .map_err(|error|BundleError::Json(path.clone(),error.to_string()))?;
            if record.split!="train"||record.source!=shard.source||record.language!=shard.language {
                return Err(BundleError::Format(format!("prepared training record source/language/split differs: {}",record.id)));
            }
            records+=1;
            let Some(example)=super::production_data::prepare_example(record,tokenizer,&labels,source_config.encoder.max_tokens)
                .map_err(BundleError::Format)? else {
                *skipped.get_mut("over_encoder_max_tokens").expect("known skip reason")+=1;
                continue;
            };
            if example.candidate_pairs.is_empty()&&example.record.source!="redocred" {
                *skipped.get_mut("no_annotated_candidates_unknown_not_negative").expect("known skip reason")+=1;
                continue;
            }
            if !recovery.skipped_documents.is_empty()&&recovery.skipped_documents.contains_key(
                &super::production_recovery::document_identity(&example)) {
                *skipped.get_mut("allocator_refusal_single_document").expect("known skip reason")+=1;
                continue;
            }
            let record=&example.record;
            let tokenized=&example.tokenized;
            let offsets:Vec<_>=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
            let spans:Vec<_>=record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|span|(span.start,span.end))).collect();
            inventory.observe(&record.source,&record.language,&record.split,&record.text,&offsets,&spans)
                .map_err(BundleError::Format)?;
        }
        if records!=shard.records {
            return Err(BundleError::Format(format!("prepared training shard record count differs: {}",path.display())));
        }
    }
    let inventory=inventory.finish();
    let width=inventory.recommended_max_width.ok_or_else(||BundleError::Format(
        "training mention inventory cannot satisfy the required width coverage".into()))?;
    let rho=inventory.recommended_rho.ok_or_else(||BundleError::Format(
        "training mention inventory has no usable mention-density measurement".into()))?;
    let config=MentionHeadConfig::new(width).with_rho(rho);
    let value=serde_json::json!({"training_shards":shards,"measurement":inventory,
        "eligibility":{"phase":2,"encoder_max_tokens":source_config.encoder.max_tokens,
            "candidate_rule":"annotated candidates or Re-DocRED","allocation_rule":"saved loader excluded documents"},
        "skipped":skipped,
        "width_rule":"smallest covering 99.9% pooled and 99.5% per source/language; all mentions for strata below 1000",
        "density_rule":"1.5 times training p99.9 unique mentions per token",
        "quantile_rule":"nearest rank ceil(p*n) in ascending order, including ties; empty distributions unavailable",
        "top_k_rule":"threshold then min(valid candidates,max(32,ceil(rho*tokens))); deterministic raw start/end and token-representation ties"});
    Ok((config,value))
}

/// Explicit A4-to-A5 conversion. Native loading still checks the architecture saved in each bundle.
/// Every old ID, Adam step and resume counter survives; only new parameters use lazy zero Adam state.
pub fn import_v4_bundle(source:&Path,output:&Path,device:&Device)->Result<MentionImportReport,BundleError> {
    let source=std::fs::canonicalize(source).map_err(|error|BundleError::Io(source.to_owned(),error.to_string()))?;
    let parent=output.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|error|BundleError::Io(parent.to_owned(),error.to_string()))?;
    let name=output.file_name().ok_or_else(||BundleError::Format("v4 import needs a new output directory name".into()))?;
    let output=parent.join(name);
    if output.exists()||output.starts_with(&source) {
        return Err(BundleError::Format("v4 import requires a new output directory outside the immutable source bundle".into()));
    }
    let manifest=verified_bundle_manifest(&source)?;
    if manifest.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(crate::config::LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Format("explicit v4 import requires a learned_output_heads_v4 A4 source".into()));
    }
    let members:BTreeSet<_>=manifest.files.iter().map(|entry|entry.file.as_str()).collect();
    for entry in std::fs::read_dir(&source).map_err(|error|BundleError::Io(source.clone(),error.to_string()))? {
        let entry=entry.map_err(|error|BundleError::Io(source.clone(),error.to_string()))?;
        let file_type=entry.file_type().map_err(|error|BundleError::Io(entry.path(),error.to_string()))?;
        let name=entry.file_name();
        let name=name.to_str().ok_or_else(||BundleError::Format("non-UTF-8 source member".into()))?;
        if !file_type.is_file()||(name!=MANIFEST_FILE&&!members.contains(name)) {
            return Err(BundleError::Format(format!("source member {name} is not a checksummed regular file")));
        }
    }
    if !members.contains(OPTIMIZER_FILE)||!members.contains(RESUME_FILE) {
        return Err(BundleError::Format("v4 import requires checksummed optimizer and resume records".into()));
    }
    let mut resume=read_resume(&source)?;
    if resume.nonfinite_gradient_batch.is_some() {
        return Err(BundleError::Format("v4 import refuses a source with a pending non-finite-gradient record".into()));
    }
    if manifest.optimizer_steps!=resume.next_step||manifest.phase!=resume.phase() {
        return Err(BundleError::Format("v4 manifest and resume training positions differ".into()));
    }
    if resume.phase()!=2||resume.phase1_finished_at.is_none() {
        return Err(BundleError::Format("v4 import requires phase 2 with a recorded actual phase-1 finish".into()));
    }
    let Bundle {config:source_config,mut model,tokenizer,tokenizer_files,..}=
        super::checkpoint_bundle::load_bundle(&source,device)?;
    if source_config.model!=EXP004_MODEL||source_config.learned_output_policy!=crate::config::LEARNED_OUTPUT_POLICY {
        return Err(BundleError::Config("v4 import requires the strict A4 architecture".into()));
    }
    let (mention_config,mention_inventory)=a5_mention_inventory(&resume,&tokenizer,&source_config)?;
    let mut config=source_config.grow_a4(mention_config,resume.consumed_tokens)
        .map_err(|error|BundleError::Config(error.to_string()))?;
    config.mentions_first.inventory=Some(mention_inventory.clone());
    resume.start_a5_learning_rate(&config,&source).map_err(BundleError::Config)?;
    let source_tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).and_then(Reader::into_tensors)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    let mut source_info=BTreeMap::new();
    let mut source_ids=BTreeSet::new();
    let loaded_headers:BTreeMap<_,_>=model.collect(None,None,false).into_iter()
        .map(|tensor|(tensor.name,(tensor.shape,tensor.dtype,tensor.param_id))).collect();
    if loaded_headers.len()!=source_tensors.len()||source_tensors.iter().any(|tensor|
        loaded_headers.get(&tensor.name)!=Some(&(tensor.shape.clone(),tensor.dtype,tensor.param_id))) {
        return Err(BundleError::Weights("A4 source parameters differ from the strict source model's shapes, dtypes or IDs".into()));
    }
    for tensor in &source_tensors {
        let id=tensor.param_id.ok_or_else(||BundleError::Weights(format!("A4 parameter has no ID: {}",tensor.name)))?;
        if !source_ids.insert(id)||source_info.insert(tensor.name.clone(),tensor_info(tensor)?).is_some() {
            return Err(BundleError::Weights(format!("duplicate A4 parameter name or ID: {}",tensor.name)));
        }
    }
    let mut extended_embeddings=Vec::new();
    for name in ["denoiser.step_embedding.weight","refinement_decider.round_embedding.weight"] {
        let tensor=source_info.get(name).ok_or_else(||BundleError::Weights(format!("A4 source lacks {name}")))?;
        if tensor.shape!=[8,512] {return Err(BundleError::Weights(format!("invalid A4 round embedding shape: {name}")));}
        extended_embeddings.push(ExtendedEmbedding {name:name.into(),param_id:tensor.param_id.expect("checked ID"),
            source_shape:tensor.shape.clone(),shape:vec![10,512],copied_row:7});
    }
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1));
    let (encoder,growth)=model.encoder.grow_a4(&source_config.encoder,device)
        .map_err(|error|BundleError::Config(error.to_string()))?;
    model.encoder=encoder;
    model.denoiser=model.denoiser.grow_a4_rounds();
    model.refinement_decider=model.refinement_decider.grow_a4_rounds();
    let mut head=config.mention_head.as_ref().expect("A5 config has a mention head").init(device);
    head.initialize_byte_queries(&model.denoiser.pointer_head);
    model.mention_head=Some(head);
    let mut renamed=BTreeMap::new();
    let mut remapped_parameters=Vec::new();
    for retained in &growth.retained {
        let source_name=format!("encoder.{}",retained.old_path);
        let name=format!("encoder.{}",retained.new_path);
        if source_name!=name {
            renamed.insert(retained.id.val(),(source_name.clone(),name.clone()));
            remapped_parameters.push(RemappedParameter {source_name,name,param_id:retained.id.val()});
        }
    }
    let copied:BTreeMap<_,_>=growth.initialized.iter().map(|parameter|
        (format!("encoder.{}",parameter.path),parameter.copied_from.as_ref().map(|path|format!("encoder.{path}")))).collect();
    let destination=model.collect(None,None,false);
    let mut destination_ids=BTreeSet::new();
    let mut retained_param_ids=BTreeMap::new();
    let mut initialized_param_ids=BTreeMap::new();
    let mut initialized_parameters=Vec::new();
    for tensor in &destination {
        let id=tensor.param_id.ok_or_else(||BundleError::Weights(format!("A5 parameter has no ID: {}",tensor.name)))?;
        if !destination_ids.insert(id) {return Err(BundleError::Weights(format!("duplicate A5 parameter ID: {id}")));}
        if source_ids.contains(&id) {
            let old=renamed.get(&id).map_or(tensor.name.as_str(),|(old,_)|old.as_str());
            let info=source_info.get(old).ok_or_else(||BundleError::Weights(format!("retained parameter changed name: {}",tensor.name)))?;
            let shape=extended_embeddings.iter().find(|extension|extension.param_id==id)
                .map_or(info.shape.as_slice(),|extension|extension.shape.as_slice());
            if info.param_id!=Some(id)||tensor.shape.as_slice()!=shape {
                return Err(BundleError::Weights(format!("retained A4 shape or ID changed: {}",tensor.name)));
            }
            retained_param_ids.insert(tensor.name.clone(),id);
        } else {
            if !tensor.name.starts_with("mention_head.")&&!copied.contains_key(&tensor.name) {
                return Err(BundleError::Weights(format!("undeclared new A5 parameter: {}",tensor.name)));
            }
            let mut copied_from:Vec<_>=copied.get(&tensor.name).and_then(Option::as_ref).cloned().into_iter().collect();
            let initialization=match tensor.name.as_str() {
                "mention_head.start_byte_query.weight"=>{
                    copied_from=vec!["denoiser.pointer_head.subject_start_byte_query.weight".into(),
                        "denoiser.pointer_head.object_start_byte_query.weight".into()];
                    "mean_of_start_byte_projections"
                },
                "mention_head.end_byte_query.weight"=>{
                    copied_from=vec!["denoiser.pointer_head.subject_end_byte_query.weight".into(),
                        "denoiser.pointer_head.object_end_byte_query.weight".into()];
                    "mean_of_end_byte_projections"
                },
                _ if !copied_from.is_empty()=>"copied_values_fresh_id",
                _ if tensor.name.contains(".ohc.")=>"identity_oHC_write_scale_zero_mixer_columns_8_to_16_zero_mix_bias_zero_mix_scale_0.01",
                _ if tensor.name.starts_with("mention_head.")=>"mention_head_initializer",
                _=>"encoder_growth_initializer",
            };
            initialized_parameters.push(InitializedParameter {tensor:tensor_info(tensor)?,
                initialization:initialization.into(),copied_from});
            initialized_param_ids.insert(tensor.name.clone(),id);
        }
    }
    if retained_param_ids.len()!=source_info.len() {
        return Err(BundleError::Weights("A5 import did not retain every A4 parameter".into()));
    }
    let model_event=ImportEvent {source_model:source_config.model,model:crate::config::A5_MODEL,
        learned_output_policy:crate::config::A5_LEARNED_OUTPUT_POLICY,retained_names:retained_param_ids.keys().cloned().collect(),
        missing_names:initialized_param_ids.keys().cloned().collect(),unused_names:Vec::new(),retained_param_ids,initialized_param_ids,
        retained_parameter_count:source_info.values().map(|info|info.elements).sum(),unused_parameter_count:0,
        source_unused_tensors:Vec::new(),calibration_reused:false,removed_legacy_config_self_conditioning:None,
        removed_legacy_manifest_self_conditioning_converged_at:None,resume_migration:None,parameter_inventory:Some(model.parameter_inventory())};
    let source_manifest_sha256=super::checkpoint_bundle::checksum(&source.join(MANIFEST_FILE))?;
    std::fs::create_dir(&output).map_err(|error|BundleError::Io(output.clone(),error.to_string()))?;
    let result=(|| {
        let (optimizer,optimizer_event)=load_optimizer_with_changes(&source.join(OPTIMIZER_FILE),&model,
            &config.train.optimizer,&output,None,&extended_embeddings,&renamed).map_err(BundleError::Weights)?;
        if !optimizer_event.removed_param_ids.is_empty()
            ||optimizer_event.retained_param_ids.iter().any(|id|!source_ids.contains(id)) {
            return Err(BundleError::Weights("v4 optimizer contains state outside the verified A4 parameter inventory".into()));
        }
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let report=MentionImportReport {source,output:output.clone(),source_learned_output_policy:crate::config::LEARNED_OUTPUT_POLICY,
            source_manifest_sha256,model:model_event,optimizer:optimizer_event,remapped_parameters,extended_embeddings,
            initialized_parameters,mention_inventory,next_step:resume.next_step,consumed_tokens:resume.consumed_tokens,
            learning_rate:resume.learning_rate(&config.train.optimizer,resume.next_step),
            loader_preserved:true,schedule_preserved:true,resume_preserved:true,
            appended_learning_rate_schedule:resume.schedule_changes.last().expect("A5 schedule appended").clone()};
        let path=output.join("mentions_first_import.json");
        let bytes=serde_json::to_vec_pretty(&report).map_err(|error|BundleError::Json(path.clone(),error.to_string()))?;
        std::fs::write(&path,bytes).map_err(|error|BundleError::Io(path,error.to_string()))?;
        Ok(report)
    })();
    if result.is_err() {let _=std::fs::remove_dir_all(&output);}
    result
}

/// Native module learning-rate rules do not replace any optimizer group or its moments.
pub fn module_learning_rate(head_lr: f64, encoder_peak: f64, head_peak: f64) -> ModuleLearningRate {
    assert!(head_lr.is_finite() && head_lr >= 0.0 && encoder_peak.is_finite() && encoder_peak >= 0.0
        && head_peak.is_finite() && head_peak > 0.0,"invalid EXP-004 learning-rate ratio");
    static ENCODER_GROUP: LazyLock<ParamGroup> = LazyLock::new(||ParamGroup::from_regex(r"^encoder\.").expect("constant encoder path pattern"));
    ModuleLrScheduler::new(head_lr)
        .with_group((*ENCODER_GROUP).clone(),head_lr * (encoder_peak / head_peak)).step()
}

fn adamw(config: &OptimizerConfig) -> ModuleOptimizer {
    AdamWConfig::new().with_beta_1(config.beta_1 as f32).with_beta_2(config.beta_2 as f32)
        .with_epsilon(config.epsilon as f32).with_weight_decay(config.weight_decay as f32).init()
}

fn record_id(name: &str) -> Result<u64,String> {
    name.split('.').next().unwrap_or("").parse().map_err(|_|format!("optimizer entry has no numeric parameter ID: {name}"))
}

struct ImportScratch(PathBuf);
impl Drop for ImportScratch {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

fn verify_adam_headers(metadata: &BTreeMap<String,String>, scalars: &BTreeMap<String,burn::store::burn_pack::Scalar>,
    tensors: &[PackedTensor], model: &BTreeMap<u64,(String,Shape)>) -> Result<(),String> {
    let headers:BTreeMap<_,_>=tensors.iter().map(|tensor|(tensor.name.as_str(),tensor)).collect();
    for id in metadata.keys() {
        let numeric: u64 = id.parse().map_err(|_|format!("invalid optimizer parameter ID {id}"))?;
        let (_,shape) = model.get(&numeric).ok_or_else(||format!("orphan optimizer parameter {id} survived filtering"))?;
        let rank = scalars.get(&format!("{id}.__rank")).copied().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||format!("missing optimizer rank for {id}"))?;
        let time = scalars.get(&format!("{id}.momentum.time")).copied().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||format!("missing Adam time for {id}"))?;
        if rank != shape.len() || time == 0 { return Err(format!("invalid Adam rank/time for {id}")); }
        for field in ["moment_1","moment_2"] {
            let name = format!("{id}.momentum.{field}");
            let tensor = headers.get(name.as_str()).ok_or_else(||format!("missing Adam tensor {name}"))?;
            if tensor.shape != *shape || tensor.param_id != Some(numeric) {
                return Err(format!("Adam tensor shape/ID differs from model: {name}"));
            }
        }
    }
    Ok(())
}

fn verify_loaded_state(expected: Reader, actual: Reader) -> Result<(),String> {
    if expected.metadata() != actual.metadata() || expected.scalars() != actual.scalars() {
        return Err("native optimizer reconstruction changed retained state entries".into());
    }
    let expected=expected.into_tensors().map_err(|error|error.to_string())?;
    let actual=actual.into_tensors().map_err(|error|error.to_string())?;
    if expected.len()!=actual.len() {return Err("native optimizer reconstruction changed moment count".into());}
    for (left,right) in expected.iter().zip(&actual) {
        if left.name!=right.name || left.shape!=right.shape || left.dtype!=right.dtype || left.param_id!=right.param_id {
            return Err(format!("native optimizer reconstruction changed {}",left.name));
        }
        let left_bytes=left.to_bytes().map_err(|error|error.to_string())?;
        let right_bytes=right.to_bytes().map_err(|error|error.to_string())?;
        if left_bytes!=right_bytes {
            return Err(format!("native optimizer reconstruction changed moment bytes for {}",left.name));
        }
    }
    Ok(())
}

fn load_optimizer_in<M: Module>(path: &Path, model: &M, config: &OptimizerConfig, scratch_root: &Path)
    -> Result<(ModuleOptimizer,OptimizerImportEvent),String> {
    load_optimizer_with_widening(path,model,config,scratch_root,None)
}

fn load_optimizer_with_widening<M:Module>(path:&Path,model:&M,config:&OptimizerConfig,scratch_root:&Path,
    widening:Option<&WidenedParameter>)->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
    load_optimizer_with_changes(path,model,config,scratch_root,widening,&[],&BTreeMap::new())
}

fn load_optimizer_with_changes<M:Module>(path:&Path,model:&M,config:&OptimizerConfig,scratch_root:&Path,
    widening:Option<&WidenedParameter>,extensions:&[ExtendedEmbedding],
    renamed:&BTreeMap<u64,(String,String)>)->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
    let mut current=BTreeMap::new();
    for tensor in model.collect(None,None,false) {
        if let Some(id)=tensor.param_id
            && current.insert(id,(tensor.name,tensor.shape)).is_some() {
            return Err(format!("model contains duplicate parameter ID {id}"));
        }
    }
    let model=current;
    let source = Reader::from_file_exact(path).map_err(|error|error.to_string())?;
    let mut retained = BTreeSet::new();
    let mut removed = BTreeSet::new();
    let mut metadata = BTreeMap::new();
    for (key,value) in source.metadata() {
        let id = record_id(key)?;
        if let Some((name,_))=model.get(&id) {
            let source_name=renamed.get(&id).map_or(name.as_str(),|(old,new)| {
                debug_assert_eq!(new,name);
                old.as_str()
            });
            if !value.is_empty() && value!=source_name {return Err(format!("optimizer parameter {id} belongs to {value}, not {source_name}"));}
            retained.insert(id);metadata.insert(key.clone(),if value.is_empty() {value.clone()} else {name.clone()});
        }
        else { removed.insert(id); }
    }
    let mut scalars = BTreeMap::new();
    for (key,&value) in source.scalars() {
        let id = record_id(key)?;
        if model.contains_key(&id) {
            if !retained.contains(&id) { return Err(format!("optimizer scalar has no state record: {key}")); }
            scalars.insert(key.clone(),value);
        } else { removed.insert(id); }
    }
    let mut tensors = Vec::new();
    for tensor in source.into_tensors().map_err(|error|error.to_string())? {
        let id = record_id(&tensor.name)?;
        if model.contains_key(&id) {
            if !retained.contains(&id) || tensor.param_id != Some(id) {
                return Err(format!("optimizer tensor has inconsistent parameter identity: {}",tensor.name));
            }
            let tensor=if let Some(widening)=widening.filter(|widening|widening.param_id==id) {
                if tensor.name!=format!("{id}.momentum.moment_1")&&tensor.name!=format!("{id}.momentum.moment_2") {
                    return Err(format!("unexpected widened Adam tensor {}",tensor.name));
                }
                widen_decider_tensor(tensor,widening)?
            } else if let Some(extension)=extensions.iter().find(|extension|extension.param_id==id) {
                if tensor.name!=format!("{id}.momentum.moment_1")&&tensor.name!=format!("{id}.momentum.moment_2") {
                    return Err(format!("unexpected extended Adam tensor {}",tensor.name));
                }
                extend_embedding_tensor(tensor,extension,false)?
            } else {tensor};
            tensors.push(tensor);
        } else { removed.insert(id); }
    }
    let event = OptimizerImportEvent {retained_param_ids:retained.into_iter().collect(),removed_param_ids:removed.into_iter().collect(),
        retained_state_tensors:tensors.len(),retained_state_scalars:scalars.len(),newly_initialized_states:0};
    verify_adam_headers(&metadata,&scalars,&tensors,&model)?;
    std::fs::create_dir_all(scratch_root).map_err(|error|error.to_string())?;
    static NEXT_IMPORT: AtomicU64 = AtomicU64::new(0);
    let path = scratch_root.join(format!(".exp004-optimizer-import-{}-{}",std::process::id(),NEXT_IMPORT.fetch_add(1,Ordering::Relaxed)));
    std::fs::create_dir(&path).map_err(|error|error.to_string())?;
    let scratch = ImportScratch(path);
    let filtered = scratch.0.join("retained.bpk");
    let mut writer=Writer::new(tensors);
    for (key,value) in &metadata {writer=writer.with_metadata(key,value);}
    for (key,&value) in &scalars {writer=writer.with_scalar(key,value);}
    writer.write_to_file(&filtered).map_err(|error|error.to_string())?;
    let expected = Reader::from_file_exact(&filtered).map_err(|error|error.to_string())?;
    let optimizer = adamw(config).load(&filtered).map_err(|error|error.to_string())?;
    // Burn file-backed bytes reopen their path lazily. Complete native state materialization before
    // removing the scratch files, and reject native reconstruction that silently omits any moment.
    let materialized = scratch.0.join("materialized.bpk");
    optimizer.to_record().save(&materialized).map_err(|error|error.to_string())?;
    let actual = Reader::from_file_exact(&materialized).map_err(|error|error.to_string())?;
    verify_loaded_state(expected,actual)?;
    Ok((optimizer,event))
}

/// Retain source Adam state by current model ParamId, dropping only state with no current parameter.
/// No new state is created until that parameter receives a gradient in an optimizer step.
/// The caller must first verify the immutable source through `import_exp004_bundle`.
pub fn load_exp004_optimizer<M: Module>(path: &Path, model: &M, config: &OptimizerConfig)
    -> Result<(ModuleOptimizer,OptimizerImportEvent),String> {
    let root = std::env::current_dir().map_err(|error|error.to_string())?.join("runs/exp");
    load_optimizer_in(path,model,config,&root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Param;
    use burn::nn::{Initializer,Linear,LinearConfig};
    use burn::optim::GradientsParams;
    use burn::prelude::*;
    use burn::tensor::TensorData;
    use crate::config::{OntologyConfig,TextConfig};

    #[derive(Module,Debug)]
    struct LegacyPointer {subject_query:Linear,object_query:Linear,subject_mask:Param<Tensor<1>>,object_mask:Param<Tensor<1>>,none:Param<Tensor<1>>}
    #[derive(Module,Debug)]
    struct LegacyDenoiser {relation_head:Linear,pointer_head:LegacyPointer}
    #[derive(Module,Debug)]
    struct Legacy {encoder:Linear,denoiser:LegacyDenoiser,span_proposer:Linear}
    #[derive(Module,Debug)]
    struct CurrentPointer {subject_start_query:Linear,none:Param<Tensor<1>>}
    #[derive(Module,Debug)]
    struct CurrentDenoiser {relation_head:Linear,pointer_head:CurrentPointer,source_query:Param<Tensor<1>>,source_query_position:Linear}
    #[derive(Module,Debug)]
    struct Current {encoder:Linear,denoiser:CurrentDenoiser}
    #[derive(Module,Debug)]
    struct PairFreezeProbe {encoder:Linear,pairs:Linear,head:Linear}
    #[derive(Module,Debug)]
    struct EncoderOnlyProbe {encoder:Linear}
    #[derive(Module,Debug)]
    struct LearnedHeadsProbe {
        encoder:Linear,
        boundary_pair_scorer:dre_relations::BoundaryPairScorer,
        fact_output_decider:dre_relations::FactOutputDecider,
        duplicate_fact_detector:dre_relations::DuplicateFactDetector,
        same_entity_linker:dre_relations::SameEntityLinker,
        refinement_decider:dre_relations::remask::RefinementDecider,
    }

    fn learned_heads_probe(device:&Device)->LearnedHeadsProbe {
        LearnedHeadsProbe {encoder:linear(device),boundary_pair_scorer:dre_relations::BoundaryPairScorer::new(2,device),
            fact_output_decider:dre_relations::FactOutputDecider::new(2,3,device),
            duplicate_fact_detector:dre_relations::DuplicateFactDetector::new(2,3,device),
            same_entity_linker:dre_relations::SameEntityLinkerConfig::new().with_source_hidden(2).init(device),
            refinement_decider:dre_relations::remask::RefinementDecider::new(2,8,device)}
    }
    fn head_outputs(model:&LearnedHeadsProbe)->[Vec<f32>;7] {
        [values(model.boundary_pair_scorer.score_projection.weight.val()),values(model.fact_output_decider.output.weight.val()),
            values(model.duplicate_fact_detector.output.weight.val()),values(model.same_entity_linker.output.weight.val()),
            values(model.refinement_decider.acceptance_output.weight.val()),values(model.refinement_decider.outcome_output.weight.val()),
            values(model.refinement_decider.round_embedding.weight.val())]
    }


    fn linear(device:&Device)->Linear {LinearConfig::new(2,2).with_bias(false).init(device)}
    fn vector(device:&Device)->Param<Tensor<1>> {Param::from_tensor(Tensor::from_data(TensorData::from([1.0f32,2.0]),device))}
    fn legacy(device:&Device)->Legacy {Legacy {encoder:linear(device),span_proposer:linear(device),denoiser:LegacyDenoiser {
        relation_head:linear(device),pointer_head:LegacyPointer {subject_query:linear(device),object_query:linear(device),
            subject_mask:vector(device),object_mask:vector(device),none:vector(device)}}}}
    fn current(device:&Device)->Current {Current {encoder:linear(device),denoiser:CurrentDenoiser {relation_head:linear(device),
        pointer_head:CurrentPointer {subject_start_query:linear(device),none:vector(device)},source_query:vector(device),source_query_position:linear(device)}}}
    fn loss<M:Module>(model:&M)->Tensor<1> {
        struct Sum(Option<Tensor<1>>);
        impl burn::module::ModuleVisitor for Sum {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                let value=param.val().sum();
                self.0=Some(match self.0.take() {Some(sum)=>sum+value,None=>value});
            }
        }
        let mut sum=Sum(None);model.visit(&mut sum);sum.0.unwrap()
    }
    fn values<const D:usize>(value:Tensor<D>)->Vec<f32> {value.to_data().try_to_vec_as::<f32>().unwrap()}

    #[test]
    fn exp004_verifies_even_retired_calibration_before_parsing_legacy_configuration() {
        use super::super::checkpoint_bundle::{BUNDLE_FORMAT,checksum};
        let root=std::env::temp_dir().join(format!("dre-exp004-checksum-test-{}-{}",std::process::id(),burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let cleanup=ImportScratch(root.clone());
        let mut files=Vec::new();
        for name in ["config.json","model.bpk","tokenizer.json","tokenizer.model","optimizer.bpk","resume.json","calibration.json","calibration_report.json"] {
            let path=root.join(name);
            std::fs::write(&path,b"unparsed checksum test member").unwrap();
            files.push(serde_json::json!({"file":name,"sha256":checksum(&path).unwrap()}));
        }
        let manifest=serde_json::json!({"format":BUNDLE_FORMAT,"phase":2,"optimizer_steps":5250,
            "self_conditioning_converged_at":null,"relation_prior":"uniform","ablation_switches":{},"files":files});
        std::fs::write(root.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
        let source_manifest_checksum=checksum(&root.join(MANIFEST_FILE)).unwrap();
        let (imported_manifest,removed)=verified_legacy_bundle_manifest(&root).unwrap();
        assert_eq!(imported_manifest.optimizer_steps,5250);
        assert_eq!(removed,Some(Value::Null));
        assert_eq!(checksum(&root.join(MANIFEST_FILE)).unwrap(),source_manifest_checksum,
            "legacy manifest migration must not modify the immutable source");
        assert!(super::super::checkpoint_bundle::verified_bundle_manifest(&root).is_err(),
            "native manifest loading must not accept retired state");
        std::fs::write(root.join("calibration.json"),b"changed old calibration").unwrap();
        match import_exp004_bundle(&root,&Device::ndarray()) {
            Err(BundleError::Checksum {file,..})=>assert_eq!(file,"calibration.json"),
            other=>panic!("all source checksums must precede config/tensor parsing: {other:?}"),
        }
        drop(cleanup);
    }

    #[test]
    fn exp004_resume_import_accepts_only_legacy_four_and_keeps_schedule_history() {
        let source=serde_json::json!({
            "version":4,"next_step":5250,"total_steps":6000,"phase1_steps":1489,"phase1_finished_at":1489,
            "elapsed_seconds":100000.0,"consumed_tokens":50000000,"rng_seed":20261015,
            "accumulation":1,"batch_documents":128,
            "packing":{"row_tokens":512,"row_slots":2048,"max_padded_tokens":8192,"max_padded_slots":8192,
                       "length_bucket":32,"max_document_tokens":4096},
            "packing_policy":"token_candidate_rows_v2",
            "best_f1":0.4,"baseline_best_f1":0.1,"selection_phase":2,"selection_mode":"masked_pointer",
            "latest_f1":0.3,"loader":{"source_position":"unchanged"},
            "self_conditioning":{"converged_at":4000,"last_loss":1.0},
            "validation_identity":"source-fixed-subset","validation_per_shard":8,"token_budget_schedule":true,
            "batch_tokens":8192,"schedule_changes":[],
            "recorded_options":{"masked_pointer_training":true,"historical":"preserved"}
        });
        let (state,event)=migrate_resume(source.clone()).unwrap();
        assert_eq!(state.version,5);
        assert_eq!(state.next_step,5250);
        assert_eq!(state.rng_seed,20261015);
        assert_eq!(state.packing_policy,super::super::production_packing::PACKING_POLICY);
        assert_eq!(event.source_packing_policy,"token_candidate_rows_v2");
        assert_eq!(event.packing_policy,super::super::production_packing::PACKING_POLICY);
        assert_eq!(source["packing_policy"],"token_candidate_rows_v2");
        assert_eq!(state.selection_mode,crate::extract::ExtractionMode::ProposedEntities);
        assert_eq!(state.loader,source["loader"]);
        assert_eq!(state.recorded_options,source["recorded_options"]);
        assert_eq!(event.source_selection_mode.as_deref(),Some("masked_pointer"));
        assert_eq!(event.removed_self_conditioning,Some(source["self_conditioning"].clone()));
        assert!(serde_json::to_value(state).unwrap().get("self_conditioning").is_none());
        for version in [3,5] {
            let mut invalid=source.clone();invalid["version"]=Value::from(version);
            assert!(migrate_resume(invalid).is_err());
        }
        for step in [5249,5251] {
            let mut invalid=source.clone();invalid["next_step"]=Value::from(step);
            assert!(migrate_resume(invalid).is_err(),"only the immutable step5250 source may start this architecture");
        }
        let mut invalid=source.clone();invalid["unexpected_resume_field"]=Value::Bool(true);
        assert!(migrate_resume(invalid).is_err(),"new strict resumes must not silently discard other fields");
        assert_eq!(source["version"],4);
    }

    #[test]
    fn exp004_config_migration_is_explicit_and_removes_only_replaced_fields() {
        let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        let mut value=serde_json::to_value(&config).unwrap();
        assert!(migrate_config(value.clone()).is_err());
        value["model"]=Value::String("multilingual_diffusion_relation_extractor_v1_1_agent_locked".into());
        value["span_proposer"]=serde_json::json!({"hidden":512});
        value["train"]["masked_pointer_training"]=Value::Bool(true);
        value["train"]["span_loss_weight"]=serde_json::json!(1.0);
        value["guidance"]["constraints_enabled"]=Value::Bool(false);
        value["train"]["self_conditioning"]=serde_json::json!({"final_fraction":0.5,"window":25,"ramp_steps":100});
        value["train"]["adaptive_refinement"]=Value::Bool(true);
        value["denoiser"]["refinement_steps"]=Value::from(4);
        value["denoiser"]["max_refinement_steps"]=Value::from(8);
        value["train"]["denoiser"]["refinement_chain_steps"]=Value::from(4);
        value["train"]["denoiser"]["corruption"]=serde_json::json!({"prior_probability":0.2});
        value["train"]["denoiser"]["self_condition_temperature"]=serde_json::json!(1.0);
        value["train"]["denoiser"]["self_condition_from_prior"]=Value::Bool(false);
        value["train"]["denoiser"]["unroll_refinement"]=Value::Bool(true);
        value["train"]["denoiser"]["randomize_chain_length"]=Value::Bool(false);
        value.as_object_mut().unwrap().remove("learned_output_policy");
        assert!(value.get("learned_output_policy").is_none());
        value["denoiser"].as_object_mut().unwrap().remove("source_queries");
        value["train"].as_object_mut().unwrap().remove("mention_boundary_loss_weight");
        assert!(value["denoiser"].get("source_queries").is_none());
        assert!(value["train"].get("mention_boundary_loss_weight").is_none());
        assert!(value["train"].get("encoder_learning_rate").is_none());
        let legacy=value.clone();
        let (imported,source)=migrate_config(value).unwrap();
        let serialized=serde_json::to_value(&imported).unwrap();
        assert_eq!(source,"multilingual_diffusion_relation_extractor_v1_1_agent_locked");
        assert_eq!(imported.learned_output_policy,crate::config::LEARNED_OUTPUT_POLICY);
        assert_eq!(imported.model,EXP004_MODEL);
        assert!(serialized.get("span_proposer").is_none());
        assert!(serialized["train"].get("masked_pointer_training").is_none());
        assert!(serialized["train"].get("span_loss_weight").is_none());
        assert!(serialized["train"].get("self_conditioning").is_none());
        assert!(serialized["train"].get("adaptive_refinement").is_none());
        assert_eq!(legacy["train"]["adaptive_refinement"],true);
        assert_eq!(legacy["denoiser"]["refinement_steps"],4);
        assert_eq!(imported.denoiser.refinement_steps,8);
        assert_eq!(imported.denoiser.max_refinement_steps,8);
        assert!(serialized["train"]["denoiser"].get("refinement_chain_steps").is_none());
        assert_eq!(legacy["train"]["denoiser"]["refinement_chain_steps"],4);
        assert_eq!(legacy["train"]["self_conditioning"]["final_fraction"],0.5);
        assert_eq!(imported.train.mention_boundary_loss_weight,1.0);
        for field in ["text","ontology","encoder","pairs","baseline","energy"] {
            assert_eq!(serialized[field],legacy[field],"retained configuration field {field}");
        }
        let mut expected_guidance=legacy["guidance"].clone();
        expected_guidance.as_object_mut().unwrap().remove("constraints_enabled");
        assert_eq!(serialized["guidance"],expected_guidance);
        assert_eq!(legacy["guidance"]["constraints_enabled"],false,"source configuration remains unchanged");
        let mut enabled_legacy=legacy.clone();
        enabled_legacy["guidance"]["constraints_enabled"]=Value::Bool(true);
        let (enabled_import,_)=migrate_config(enabled_legacy).unwrap();
        assert_eq!(serde_json::to_value(enabled_import.guidance).unwrap(),expected_guidance);
        assert_eq!(serialized["train"]["optimizer"],legacy["train"]["optimizer"]);
        let mut expected_denoiser=legacy["train"]["denoiser"].clone();
        for field in ["corruption","self_condition_temperature","self_condition_from_prior",
            "unroll_refinement","randomize_chain_length","refinement_chain_steps"] {
            assert!(legacy["train"]["denoiser"].get(field).is_some(),"legacy source retains {field}");
            expected_denoiser.as_object_mut().unwrap().remove(field);
            assert!(serialized["train"]["denoiser"].get(field).is_none(),"retired field {field}");
        }
        assert_eq!(serialized["train"]["denoiser"],expected_denoiser);
    }

    #[test]
    fn exp004_import_preserves_ids_weights_adam_and_uses_native_differential_rates() {
        if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
            stringify!(exp004_import_preserves_ids_weights_adam_and_uses_native_differential_rates))) { return; }
        assert_eq!(Device::default(),Device::ndarray(),"native optimizer restore must select the CPU backend");
        let device=Device::ndarray().autodiff();
        let config=OptimizerConfig::new().with_beta_1(0.0).with_beta_2(0.0).with_epsilon(0.0).with_weight_decay(0.0);
        let mut old=legacy(&device);
        let mut optimizer=adamw(&config);
        let grads=GradientsParams::from_grads(loss(&old).backward(),&old);
        old=optimizer.step(0.01,old,grads);
        let old_encoder=values(old.encoder.weight.val());
        let old_head=values(old.denoiser.relation_head.weight.val());
        let old_encoder_id=old.encoder.weight.id;
        let old_head_id=old.denoiser.relation_head.weight.id;
        let old_none_id=old.denoiser.pointer_head.none.id;
        let removed_id=old.span_proposer.weight.id.val();
        let mut imported=current(&device);
        let event=apply_imported_weights(&mut imported,old.collect(None,None,false),"legacy".into()).unwrap();
        assert_eq!(imported.encoder.weight.id,old_encoder_id);
        assert_eq!(imported.denoiser.relation_head.weight.id,old_head_id);
        assert_eq!(imported.denoiser.pointer_head.none.id,old_none_id);
        assert_eq!(values(imported.encoder.weight.val()),old_encoder);
        assert_eq!(values(imported.denoiser.relation_head.weight.val()),old_head);
        assert!(!event.calibration_reused);
        let old_ids:BTreeSet<_>=old.collect(None,None,false).iter().filter_map(|tensor|tensor.param_id).collect();
        assert!(event.initialized_param_ids.values().all(|id|!old_ids.contains(id)));
        assert!(event.unused_names.contains(&"span_proposer.weight".into()));
        let root=std::env::temp_dir().join(format!("dre-exp004-import-test-{}-{}",std::process::id(),old_encoder_id.val()));
        std::fs::create_dir(&root).unwrap();
        let cleanup=ImportScratch(root.clone());
        let source=root.join("source.bpk");optimizer.to_record().save(&source).unwrap();
        let original_hash=super::super::checkpoint_bundle::checksum(&source).unwrap();
        let (mut imported_optimizer,optimizer_event)=load_optimizer_in(&source,&imported,&config,&root).unwrap();
        assert_eq!(optimizer_event.retained_param_ids.len(),3);
        assert!(optimizer_event.removed_param_ids.contains(&removed_id));
        assert_eq!(optimizer_event.newly_initialized_states,0);
        let restored=root.join("restored.bpk");imported_optimizer.to_record().save(&restored).unwrap();
        let old_record=Reader::from_file_exact(&source).unwrap();
        let restored_record=Reader::from_file_exact(&restored).unwrap();
        for name in restored_record.tensor_names() {
            let left=old_record.tensor_data(name).unwrap();
            let right=restored_record.tensor_data(name).unwrap();
            assert_eq!(left,right,"retained Adam tensor {name}");
        }
        for (name,value) in restored_record.scalars() {assert_eq!(old_record.scalars().get(name),Some(value));}
        let new_id=imported.denoiser.source_query.id.val();
        assert!(!restored_record.metadata().contains_key(&new_id.to_string()));
        let rates=module_learning_rate(0.02,0.01,0.1);
        let grads=GradientsParams::from_grads(loss(&imported).backward(),&imported);
        imported=imported_optimizer.step(rates,imported,grads);
        for (before,after) in old_encoder.iter().zip(values(imported.encoder.weight.val())) {assert!((before-after-0.002).abs()<2e-7);}
        for (before,after) in old_head.iter().zip(values(imported.denoiser.relation_head.weight.val())) {assert!((before-after-0.02).abs()<2e-7);}
        let updated=root.join("updated.bpk");imported_optimizer.to_record().save(&updated).unwrap();
        let updated=Reader::from_file_exact(&updated).unwrap();
        assert_eq!(usize::try_from(updated.scalars()[&format!("{}.momentum.time",old_encoder_id.val())]).unwrap(),2);
        assert_eq!(usize::try_from(updated.scalars()[&format!("{new_id}.momentum.time")]).unwrap(),1);
        assert_eq!(super::super::checkpoint_bundle::checksum(&source).unwrap(),original_hash);
        assert_eq!(std::fs::read_dir(&root).unwrap().filter_map(Result::ok).filter(|entry|entry.file_type().unwrap().is_dir()).count(),0);
        drop(cleanup);
    }

    #[test]
    fn exp004_learned_heads_import_and_resume_preserve_source_adam_and_head_rates() {
        if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
            stringify!(exp004_learned_heads_import_and_resume_preserve_source_adam_and_head_rates))) { return; }
        assert_eq!(Device::default(),Device::ndarray());
        let device=Device::ndarray().autodiff();
        let config=OptimizerConfig::new().with_beta_1(0.0).with_beta_2(0.0).with_epsilon(0.0).with_weight_decay(0.0);
        let mut source=EncoderOnlyProbe {encoder:linear(&device)};
        let mut source_optimizer=adamw(&config);
        let gradients=GradientsParams::from_grads(loss(&source).backward(),&source);
        source=source_optimizer.step(0.01,source,gradients);
        let source_id=source.encoder.weight.id;
        let original_values=values(source.encoder.weight.val());
        let root=std::env::temp_dir().join(format!("dre-exp004-learned-import-{}-{}",std::process::id(),source_id.val()));
        std::fs::create_dir(&root).unwrap();
        let cleanup=ImportScratch(root.clone());
        let source_path=root.join("source.bpk");source_optimizer.to_record().save(&source_path).unwrap();
        let source_hash=super::super::checkpoint_bundle::checksum(&source_path).unwrap();
        let source_weights=root.join("source-weights.bpk");
        source.save_into(&mut burn::store::BurnpackStore::from_file(&source_weights)).unwrap();
        {
            let mut strict=learned_heads_probe(&device);
            let result=strict.load_from(&mut burn::store::BurnpackStore::from_file(&source_weights).allow_partial(false));
            assert!(match result {Err(_)=>true,Ok(result)=>!result.is_success() || !result.missing.is_empty() || !result.unused.is_empty()},
                "ordinary native weights must not initialize absent learned heads");
        }
        let mut model=learned_heads_probe(&device);
        let event=apply_imported_weights(&mut model,source.collect(None,None,false),"source5250".into()).unwrap();
        assert_eq!(model.encoder.weight.id,source_id);
        assert_eq!(values(model.encoder.weight.val()),original_values);
        assert_eq!(event.learned_output_policy,crate::config::LEARNED_OUTPUT_POLICY);
        assert!(!event.initialized_param_ids.is_empty());
        for prefix in ["boundary_pair_scorer.","fact_output_decider.","duplicate_fact_detector.","same_entity_linker.","refinement_decider."] {
            assert!(event.missing_names.iter().any(|name|name.starts_with(prefix)));
        }
        let (mut optimizer,optimizer_event)=load_optimizer_in(&source_path,&model,&config,&root).unwrap();
        assert_eq!(optimizer_event.retained_param_ids,vec![source_id.val()]);
        assert_eq!(optimizer_event.newly_initialized_states,0);
        let loaded_path=root.join("loaded.bpk");optimizer.to_record().save(&loaded_path).unwrap();
        let loaded=Reader::from_file_exact(&loaded_path).unwrap();
        for id in event.initialized_param_ids.values() {
            assert!(!loaded.metadata().contains_key(&id.to_string()),"new head must start without an Adam record");
        }
        let before=head_outputs(&model);
        let gradients=GradientsParams::from_grads(loss(&model).backward(),&model);
        struct RequireGradients<'a>(&'a GradientsParams);
        impl burn::module::ModuleVisitor for RequireGradients<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                assert!(self.0.get::<D>(param.id).is_some(),"new learned parameter has no gradient: {:?}",param.id);
            }
        }
        model.boundary_pair_scorer.visit(&mut RequireGradients(&gradients));
        model.fact_output_decider.visit(&mut RequireGradients(&gradients));
        model.duplicate_fact_detector.visit(&mut RequireGradients(&gradients));
        model.same_entity_linker.visit(&mut RequireGradients(&gradients));
        model.refinement_decider.visit(&mut RequireGradients(&gradients));
        model=optimizer.step(module_learning_rate(0.02,0.01,0.1),model,gradients);
        for (old,new) in before.iter().zip(head_outputs(&model)) {
            for (&old,new) in old.iter().zip(new) {assert!((old-new-0.02).abs()<2e-7,"learned head must use the denoiser rate");}
        }
        for (&old,new) in original_values.iter().zip(values(model.encoder.weight.val())) {
            assert!((old-new-0.002).abs()<2e-7,"encoder retains its smaller native rate");
        }
        let weights=root.join("heads.bpk");
        let mut store=burn::store::BurnpackStore::from_file(&weights);
        model.save_into(&mut store).unwrap();
        let mut restored=learned_heads_probe(&device);
        let result=restored.load_from(&mut burn::store::BurnpackStore::from_file(&weights)).unwrap();
        assert!(result.is_success() && result.missing.is_empty() && result.unused.is_empty());
        assert_eq!(head_outputs(&restored),head_outputs(&model));
        let saved_optimizer=root.join("optimizer.bpk");optimizer.to_record().save(&saved_optimizer).unwrap();
        let mut restored_optimizer=adamw(&config).load(&saved_optimizer).unwrap();
        let gradients=GradientsParams::from_grads(loss(&model).backward(),&model);
        model=optimizer.step(module_learning_rate(0.02,0.01,0.1),model,gradients);
        let gradients=GradientsParams::from_grads(loss(&restored).backward(),&restored);
        restored=restored_optimizer.step(module_learning_rate(0.02,0.01,0.1),restored,gradients);
        assert_eq!(head_outputs(&restored),head_outputs(&model));
        assert_eq!(values(restored.encoder.weight.val()),values(model.encoder.weight.val()));
        let resumed=root.join("resumed.bpk");restored_optimizer.to_record().save(&resumed).unwrap();
        let resumed=Reader::from_file_exact(&resumed).unwrap();
        let head_id=restored.fact_output_decider.output.weight.id.val();
        assert_eq!(usize::try_from(resumed.scalars()[&format!("{head_id}.momentum.time")]).unwrap(),2);
        for id in [restored.refinement_decider.acceptance_output.weight.id.val(),restored.refinement_decider.outcome_output.weight.id.val(),
            restored.refinement_decider.round_embedding.weight.id.val()] {
            assert_eq!(usize::try_from(resumed.scalars()[&format!("{id}.momentum.time")]).unwrap(),2);
        }
        assert_eq!(usize::try_from(resumed.scalars()[&format!("{}.momentum.time",source_id.val())]).unwrap(),3);
        assert_eq!(super::super::checkpoint_bundle::checksum(&source_path).unwrap(),source_hash);
        drop(cleanup);
    }

    #[test]
    fn exp004_frozen_pair_adam_stays_unchanged_and_snapshot_uses_target_grad_flags() {
        if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
            stringify!(exp004_frozen_pair_adam_stays_unchanged_and_snapshot_uses_target_grad_flags))) { return; }
        assert_eq!(Device::default(),Device::ndarray());
        let device=Device::ndarray().autodiff();
        let make_linear=||LinearConfig::new(2,2).with_bias(false).with_initializer(Initializer::Constant {value:0.25}).init(&device);
        let make_model=||PairFreezeProbe {encoder:make_linear(),pairs:make_linear(),head:make_linear()};
        let mut model=make_model();
        let config=OptimizerConfig::new();
        let mut optimizer=adamw(&config);
        let gradients=GradientsParams::from_grads(loss(&model).backward(),&model);
        model=optimizer.step(0.01,model,gradients);
        let pair_id=model.pairs.weight.id;
        let pair_values=values(model.pairs.weight.val());
        let encoder_values=values(model.encoder.weight.val());
        let head_values=values(model.head.weight.val());
        let root=std::env::temp_dir().join(format!("dre-exp004-pair-freeze-{}-{}",std::process::id(),pair_id.val()));
        std::fs::create_dir(&root).unwrap();
        let cleanup=ImportScratch(root.clone());
        let before=root.join("before.bpk");optimizer.to_record().save(&before).unwrap();
        model.pairs=model.pairs.no_grad();
        assert!(!model.pairs.weight.is_require_grad());
        let input=Tensor::<2>::ones([1,2],&device);
        let output=model.head.forward(model.pairs.forward(model.encoder.forward(input)));
        let gradients=GradientsParams::from_grads(output.sum().backward(),&model);
        assert!(gradients.get::<2>(pair_id).is_none(),"frozen pairs must have no gradient entry, not a zero gradient");
        assert!(gradients.get::<2>(model.encoder.weight.id).is_some(),"pair computation must retain the encoder gradient path");
        assert!(gradients.get::<2>(model.head.weight.id).is_some());
        model=optimizer.step(module_learning_rate(0.01,0.001,0.01),model,gradients);
        assert_eq!(values(model.pairs.weight.val()),pair_values);
        assert!(!model.pairs.weight.is_require_grad());
        assert_ne!(values(model.encoder.weight.val()),encoder_values);
        assert_ne!(values(model.head.weight.val()),head_values);
        let after=root.join("after.bpk");optimizer.to_record().save(&after).unwrap();
        let before_record=Reader::from_file_exact(&before).unwrap();
        let after_record=Reader::from_file_exact(&after).unwrap();
        let prefix=format!("{}.",pair_id.val());
        for name in before_record.tensor_names().into_iter().filter(|name|name.starts_with(&prefix)) {
            assert_eq!(before_record.tensor_data(name).unwrap(),after_record.tensor_data(name).unwrap(),"frozen Adam tensor {name}");
        }
        for (name,value) in before_record.scalars().iter().filter(|(name,_)|name.starts_with(&prefix)) {
            assert_eq!(after_record.scalars().get(name),Some(value),"frozen Adam scalar {name}");
        }
        assert_eq!(usize::try_from(after_record.scalars()[&format!("{}.momentum.time",pair_id.val())]).unwrap(),1);
        let mut restored=make_model();
        let result=restored.apply(model.collect(None,None,false),None,None,false);
        assert!(result.is_success() && result.missing.is_empty() && result.unused.is_empty());
        assert_eq!(restored.pairs.weight.id,pair_id);
        assert!(restored.pairs.weight.is_require_grad(),"snapshot loading preserves the target activity, not the saved source activity");
        restored.pairs=restored.pairs.no_grad();
        let mut restored_optimizer=adamw(&config).load(&after).unwrap();
        let input=Tensor::<2>::ones([1,2],&device);
        let output=restored.head.forward(restored.pairs.forward(restored.encoder.forward(input)));
        let gradients=GradientsParams::from_grads(output.sum().backward(),&restored);
        assert!(gradients.get::<2>(pair_id).is_none());
        restored=restored_optimizer.step(module_learning_rate(0.01,0.001,0.01),restored,gradients);
        assert_eq!(values(restored.pairs.weight.val()),pair_values);
        let resumed=root.join("resumed.bpk");restored_optimizer.to_record().save(&resumed).unwrap();
        let resumed=Reader::from_file_exact(&resumed).unwrap();
        for name in before_record.tensor_names().into_iter().filter(|name|name.starts_with(&prefix)) {
            assert_eq!(before_record.tensor_data(name).unwrap(),resumed.tensor_data(name).unwrap());
        }
        for (name,value) in before_record.scalars().iter().filter(|(name,_)|name.starts_with(&prefix)) {
            assert_eq!(resumed.scalars().get(name),Some(value));
        }
        drop(cleanup);
    }

    #[test]
    fn exp004_import_rejects_new_head_ids_reusing_old_ids_and_duplicate_live_ids() {
        let device=Device::ndarray().autodiff();
        let old=legacy(&device);
        for id in [old.span_proposer.weight.id,old.encoder.weight.id] {
            let mut imported=current(&device);
            let value=imported.denoiser.source_query.val();
            imported.denoiser.source_query=Param::initialized(id,value);
            assert!(apply_imported_weights(&mut imported,old.collect(None,None,false),"legacy".into()).is_err());
        }
    }

    #[test]
    fn exp004_import_rejects_missing_retained_and_unexpected_source_parameters() {
        let device=Device::ndarray().autodiff();
        let old=legacy(&device);
        let tensors=old.collect(None,None,false).into_iter().filter(|tensor|tensor.name!="encoder.weight").collect();
        assert!(apply_imported_weights(&mut current(&device),tensors,"legacy".into()).is_err());
        let mut tensors=old.collect(None,None,false);
        let mut unexpected=tensors[0].clone();unexpected.name="unexpected.weight".into();tensors.push(unexpected);
        assert!(apply_imported_weights(&mut current(&device),tensors,"legacy".into()).is_err());
    }
}

#[cfg(test)]
#[path="production_refinement_import_tests.rs"]
mod refinement_import_tests;

#[cfg(test)]
#[path="production_mentions_import_tests.rs"]
mod mention_import_tests;
