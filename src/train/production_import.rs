//! Explicit immutable architecture imports and native Adam retention; native v8 resume is unsupported.
use std::collections::{BTreeMap,BTreeSet};
use std::path::{Path,PathBuf};
use std::sync::atomic::{AtomicU64,Ordering};
use std::sync::LazyLock;
use burn::lr_scheduler::module_lr_scheduler::{ModuleLearningRate,ModuleLrScheduler};
use burn::module::{Module,ParamGroup};
use burn::optim::{AdamWConfig,ModuleOptimizer};
use burn::prelude::Device;
use burn::tensor::{Bytes,DType,Shape};
use burn::store::burn_pack::{Reader,Tensor as PackedTensor,Writer};
use burn::store::ModuleSnapshot;
use serde::Serialize;
use serde_json::Value;
use crate::config::{OptimizerConfig,RelationExtractorConfig};
use super::checkpoint_bundle::{BundleError,CONFIG_FILE,MANIFEST_FILE,WEIGHTS_FILE,
    load_bundle_tokenizer,verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE,read_resume,save_production_bundle};

const V6_MODEL:&str="multilingual_diffusion_relation_extractor_exp004_a5_codpula";
const V6_POLICY:&str="learned_output_heads_v6";

#[derive(Debug,Clone,Serialize)]
pub struct ImportedTensor {
    pub name:String,pub shape:Vec<usize>,pub param_id:Option<u64>,pub elements:usize,
}
#[derive(Debug,Serialize)]
pub struct OptimizerImportEvent {
    pub retained_param_ids:Vec<u64>,pub removed_param_ids:Vec<u64>,
    pub retained_state_tensors:usize,pub retained_state_scalars:usize,pub newly_initialized_states:usize,
}
#[derive(Debug,Clone,Serialize)]
pub struct ExpandedInput {
    pub name:String,pub param_id:u64,pub old_shape:Vec<usize>,pub new_shape:Vec<usize>,
    pub zero_initialized_elements:usize,
}
#[derive(Debug,Serialize)]
pub struct SelectionImportReport {
    pub source:PathBuf,pub output:PathBuf,pub source_manifest_sha256:String,
    pub source_policy:&'static str,pub policy:&'static str,
    pub retained_parameters:Vec<ImportedTensor>,pub initialized_parameters:Vec<ImportedTensor>,
    pub expanded_inputs:Vec<ExpandedInput>,
    pub optimizer:OptimizerImportEvent,pub next_step:usize,pub consumed_tokens:u64,
    pub calibration_reused:bool,pub previous_validation_reused:bool,
    pub posterior_policy_sha256:String,pub parameter_inventory:crate::model::ParameterInventory,
}
fn tensor_info(tensor:&PackedTensor)->Result<ImportedTensor,BundleError> {
    let elements=tensor.shape.iter().try_fold(1usize,|size,&dimension|size.checked_mul(dimension))
        .ok_or_else(||BundleError::Weights(format!("parameter size overflows: {}",tensor.name)))?;
    Ok(ImportedTensor {name:tensor.name.clone(),shape:tensor.shape.to_vec(),param_id:tensor.param_id,elements})
}
fn new_selection_parameter(name:&str)->bool {
    ["mention_selection.","output_selection.","denoiser.refinement_actions."].iter().any(|prefix|name.starts_with(prefix))
}

fn expand_input_tensor(tensor:PackedTensor,new_shape:&Shape)->Result<PackedTensor,String> {
    if tensor.shape.len()!=2||new_shape.len()!=2||tensor.shape[1]!=new_shape[1]
        ||tensor.shape[0]>=new_shape[0]||tensor.dtype!=DType::F32 {
        return Err(format!("invalid input-column expansion for {}",tensor.name));
    }
    let bytes=tensor.to_bytes().map_err(|error|error.to_string())?;
    let length=new_shape.num_elements().checked_mul(tensor.dtype.size()).ok_or("expanded tensor byte size overflows")?;
    if bytes.len()!=tensor.shape.num_elements()*tensor.dtype.size(){return Err(format!("invalid source payload for {}",tensor.name));}
    let mut expanded=Vec::with_capacity(length);expanded.extend_from_slice(&bytes);expanded.resize(length,0);
    Ok(PackedTensor::new(tensor.name,tensor.dtype,new_shape.clone(),tensor.param_id,Bytes::from_bytes_vec(expanded)))
}
fn v6_import_config(mut value:Value,manifest:&super::checkpoint_bundle::BundleManifest)
    ->Result<RelationExtractorConfig,BundleError> {
    if value["model"]!=V6_MODEL||value["learned_output_policy"]!=V6_POLICY
        ||value["denoiser"]["refinement_steps"]!=10||value["denoiser"]["max_refinement_steps"]!=10
        ||value["denoiser"]["circuit_states"]!=64||value["mention_head"].is_null()
        ||value["mentions_first"]["max_predicted_entities"]!=32 {
        return Err(BundleError::Config("explicit v6 import requires the saved A5/K64/ten-call mention-bank architecture".into()));
    }
    let mention_policy=value["mentions_first"].as_object_mut()
        .ok_or_else(||BundleError::Config("v6 source mention policy is not an object".into()))?;
    for key in ["prior_on","schedule_on","entity_bank_on"] {
        if mention_policy.remove(key)!=Some(Value::Bool(true)) {
            return Err(BundleError::Config(format!("v6 source mention policy differs: {key}")));
        }
    }
    for (key,expected) in [
        ("commitment_policy","codpula_absolute_dependence_commit_v1"),
        ("proposal_rng_policy","codpula_joint_sample_document_query_round_field_v1"),
        ("proposal_seed_policy","document_query_global_round_field_resume_rng_update_occurrence_v1"),
        ("inference_proposal_seed_policy","sampling_seed_source_document_query_global_round_field_v1")] {
        if value["train"][key]!=expected||manifest.ablation_switches.get(key).map(String::as_str)!=Some(expected) {
            return Err(BundleError::Config(format!("v6 source policy differs: {key}")));
        }
    }
    if value["train"]["commitment_threshold"]!=0.05||manifest.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(V6_POLICY) {
        return Err(BundleError::Config("v6 source commitment or output policy differs".into()));
    }
    value["model"]=crate::config::A5_MODEL.into();
    value["learned_output_policy"]=crate::config::LEARNED_OUTPUT_POLICY.into();
    value["schema_policy"]=crate::schema_domain::SCHEMA_POLICY.into();
    let ontology:crate::config::OntologyConfig=serde_json::from_value(value["ontology"].clone())
        .map_err(|error|BundleError::Config(error.to_string()))?;
    let (schemas,default)=crate::schema_domain::schemas_for_ontology(&ontology).map_err(BundleError::Config)?;
    value["output_schemas"]=serde_json::to_value(schemas).map_err(|error|BundleError::Config(error.to_string()))?;
    value["default_output_schema"]=serde_json::to_value(default).map_err(|error|BundleError::Config(error.to_string()))?;
    let defaults=serde_json::to_value(crate::config::TrainConfig::new()).expect("training configuration serializes");
    let train=value["train"].as_object_mut().ok_or_else(||BundleError::Config("v6 source training configuration is not an object".into()))?;
    train.remove("commitment_threshold");
    for key in ["commitment_policy","proposal_rng_policy","proposal_seed_policy","inference_proposal_seed_policy",
        "refinement_compute_weight","refinement_action_loss_weight","refinement_baseline_loss_weight"] {
        train.insert(key.into(),defaults[key].clone());
    }
    let config:RelationExtractorConfig=serde_json::from_value(value).map_err(|error|BundleError::Config(error.to_string()))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    Ok(config)
}

/// Copies compatible values and IDs without running the historical decoder or mutating its bundle.
pub fn import_v6_bundle(source:&Path,output:&Path,device:&Device)->Result<SelectionImportReport,BundleError> {
    let source=std::fs::canonicalize(source).map_err(|error|BundleError::Io(source.to_owned(),error.to_string()))?;
    let parent=output.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|error|BundleError::Io(parent.to_owned(),error.to_string()))?;
    let output=parent.join(output.file_name().ok_or_else(||BundleError::Format("v6 import needs a new output directory name".into()))?);
    if output.exists()||output.starts_with(&source) {return Err(BundleError::Format("v6 import needs a new directory outside its immutable source".into()));}
    let manifest=verified_bundle_manifest(&source)?;
    let members:BTreeSet<_>=manifest.files.iter().map(|entry|entry.file.as_str()).collect();
    if !members.contains(OPTIMIZER_FILE)||!members.contains(RESUME_FILE) {
        return Err(BundleError::Format("v6 import requires checksummed optimizer and resume records".into()));
    }
    for entry in std::fs::read_dir(&source).map_err(|error|BundleError::Io(source.clone(),error.to_string()))? {
        let entry=entry.map_err(|error|BundleError::Io(source.clone(),error.to_string()))?;
        let name=entry.file_name();
        let name=name.to_str().ok_or_else(||BundleError::Format("non-UTF8 source member".into()))?;
        if !entry.file_type().map_err(|error|BundleError::Io(entry.path(),error.to_string()))?.is_file()
            ||(name!=MANIFEST_FILE&&!members.contains(name)) {
            return Err(BundleError::Format(format!("source member is not a checksummed regular file: {name}")));
        }
    }
    let mut resume=read_resume(&source)?;
    if resume.nonfinite_gradient_batch.is_some() {return Err(BundleError::Format("v6 import refuses pending nonfinite recovery".into()));}
    if manifest.phase!=2||resume.phase()!=2||manifest.optimizer_steps!=resume.next_step {
        return Err(BundleError::Format("v6 import requires consistent phase-2 optimizer/resume counters".into()));
    }
    let path=source.join(CONFIG_FILE);
    let value:Value=serde_json::from_slice(&std::fs::read(&path).map_err(|error|BundleError::Io(path.clone(),error.to_string()))?)
        .map_err(|error|BundleError::Json(path,error.to_string()))?;
    let config=v6_import_config(value,&manifest)?;
    resume.validate_a5_learning_rate(&config).map_err(BundleError::Config)?;
    let (tokenizer_files,_)=load_bundle_tokenizer(&source,&config,&manifest)?;
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1));
    let mut model=config.init(device).map_err(|error|BundleError::Config(error.to_string()))?;
    let destination:BTreeMap<_,_>=model.collect(None,None,false).into_iter()
        .map(|tensor|(tensor.name.clone(),(tensor.shape.to_vec(),tensor.dtype))).collect();
    let tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).and_then(Reader::into_tensors)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    let mut source_parameters=BTreeMap::new();let mut source_headers=BTreeMap::new();
    let mut ids=BTreeSet::new();let mut retained_parameters=Vec::new();let mut expanded_inputs=Vec::new();
    let mut expanded_shapes=BTreeMap::new();
    for tensor in &tensors {
        let id=tensor.param_id.ok_or_else(||BundleError::Weights(format!("source parameter lacks ID: {}",tensor.name)))?;
        let header=destination.get(&tensor.name);
        let expanded=tensor.name=="fact_output_decider.mlp.first.weight"
            &&tensor.shape.iter().copied().eq([dre_relations::fact_output::fact_output_v6_feature_width(config.denoiser.hidden,config.ontology.labels.len()),512])
            &&header.is_some_and(|(shape,dtype)|shape.as_slice()==[dre_relations::fact_output::fact_output_feature_width(config.denoiser.hidden,config.ontology.labels.len()),512]&&*dtype==tensor.dtype);
        if new_selection_parameter(&tensor.name)||!ids.insert(id)||source_parameters.insert(tensor.name.clone(),id).is_some()
            ||(header!=Some(&(tensor.shape.to_vec(),tensor.dtype))&&!expanded) {
            return Err(BundleError::Weights(format!("unexpected v6 parameter name, ID, shape or dtype: {}",tensor.name)));
        }
        source_headers.insert(id,(tensor.name.clone(),tensor.shape.clone()));
        retained_parameters.push(tensor_info(tensor)?);
        if expanded {
            let shape=Shape::from(header.expect("validated destination").0.clone());
            expanded_inputs.push(ExpandedInput {name:tensor.name.clone(),param_id:id,old_shape:tensor.shape.to_vec(),
                new_shape:shape.to_vec(),zero_initialized_elements:shape.num_elements()-tensor.shape.num_elements()});
            expanded_shapes.insert(id,shape);
        }
    }
    let missing:Vec<_>=destination.keys().filter(|name|!new_selection_parameter(name)&&!source_parameters.contains_key(*name)).collect();
    if !missing.is_empty() {return Err(BundleError::Weights(format!("v6 source parameters are missing: {missing:?}")));}
    let tensors=tensors.into_iter().map(|tensor|match tensor.param_id.and_then(|id|expanded_shapes.get(&id)) {
        Some(shape)=>expand_input_tensor(tensor,shape).map_err(BundleError::Weights),None=>Ok(tensor),
    }).collect::<Result<Vec<_>,_>>()?;
    let applied=model.apply(tensors,None,None,false);
    if !applied.errors.is_empty()||!applied.skipped.is_empty()||!applied.unused.is_empty()
        ||applied.missing.iter().any(|(name,_)|!new_selection_parameter(name)) {
        return Err(BundleError::Weights(format!("compatible v6 parameter import failed: {applied}")));
    }
    let parameters=model.collect(None,None,false);
    let mut initialized_parameters=Vec::new();let mut destination_ids=BTreeSet::new();
    for tensor in &parameters {
        let id=tensor.param_id.expect("module parameters have IDs");
        if !destination_ids.insert(id) {return Err(BundleError::Weights("import produced duplicate parameter IDs".into()));}
        if let Some(&expected)=source_parameters.get(&tensor.name) {
            if id!=expected {return Err(BundleError::Weights(format!("import changed retained ID: {}",tensor.name)));}
        } else if new_selection_parameter(&tensor.name)&&!ids.contains(&id) {
            initialized_parameters.push(tensor_info(tensor)?);
        } else {return Err(BundleError::Weights(format!("undeclared new parameter: {}",tensor.name)));}
    }
    let adam=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(|error|BundleError::Weights(error.to_string()))?;
    let metadata=adam.metadata().clone();let scalars=adam.scalars().clone();
    let moments=adam.into_tensors().map_err(|error|BundleError::Weights(error.to_string()))?;
    verify_adam_headers(&metadata,&scalars,&moments,&source_headers).map_err(BundleError::Weights)?;
    resume.best_f1=None;resume.latest_f1=None;resume.baseline_best_f1=None;resume.selection_phase=None;
    let source_manifest_sha256=super::checkpoint_bundle::checksum(&source.join(MANIFEST_FILE))?;
    std::fs::create_dir(&output).map_err(|error|BundleError::Io(output.clone(),error.to_string()))?;
    let result=(|| {
        let (optimizer,event)=load_optimizer_in(&source.join(OPTIMIZER_FILE),&model,&config.train.optimizer,&output,Some(&expanded_shapes))
            .map_err(BundleError::Weights)?;
        if !event.removed_param_ids.is_empty() {return Err(BundleError::Weights("v6 import unexpectedly removed Adam state".into()));}
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let report=SelectionImportReport {source,output:output.clone(),source_manifest_sha256,source_policy:V6_POLICY,
            policy:crate::config::LEARNED_OUTPUT_POLICY,retained_parameters,initialized_parameters,expanded_inputs,optimizer:event,
            next_step:resume.next_step,consumed_tokens:resume.consumed_tokens,calibration_reused:false,previous_validation_reused:false,
            posterior_policy_sha256:crate::eval::calibration::posterior_policy_sha256(&config),parameter_inventory:model.parameter_inventory()};
        let path=output.join("selection_import.json");
        std::fs::write(&path,serde_json::to_vec_pretty(&report).map_err(|error|BundleError::Json(path.clone(),error.to_string()))?)
            .map_err(|error|BundleError::Io(path,error.to_string()))?;
        Ok(report)
    })();
    if result.is_err() {let _=std::fs::remove_dir_all(&output);}
    result
}

/// A pure axis-0 selection: no reordering, dtype/rank conversion, padding, or averaging.
#[derive(Debug,Clone,Serialize)]
pub struct ArchitectureRetainedRows {
    pub name:String,pub source_shape:Vec<usize>,pub target_shape:Vec<usize>,pub kept_rows:Vec<usize>,
}

/// Closed declarations supplied by the architecture owner in addition to mixer subtrees.
/// Same-name replacement requires BOTH a source drop and a fresh target declaration.
#[derive(Debug,Default)]
pub struct ArchitectureParameterChanges {
    pub removed_source_names:Vec<String>,pub fresh_target_names:Vec<String>,
    pub retained_rows:Vec<ArchitectureRetainedRows>,
}

/// The replacement contract is supplied by the architecture owner, never inferred from shape.
/// Fresh parameters have no Adam record until their first gradient (time 1, zero moments).
#[derive(Debug,Serialize)]
pub struct ArchitectureImport {
    pub old_mixer_prefixes:Vec<String>,pub new_mixer_prefixes:Vec<String>,
    pub retained_parameters:Vec<ImportedTensor>,pub removed_parameters:Vec<ImportedTensor>,
    pub initialized_parameters:Vec<ImportedTensor>,
    pub row_subset_parameters:Vec<ImportedTensor>,pub retained_rows:Vec<ArchitectureRetainedRows>,
    pub removed_source_names:Vec<String>,pub fresh_target_names:Vec<String>,
    pub fresh_optimizer_state_policy:&'static str,
    #[serde(skip)]
    source_headers:BTreeMap<u64,(String,Shape)>,
    #[serde(skip)]
    target_headers:BTreeMap<String,(Shape,DType,u64)>,
    #[serde(skip)]
    rows_by_id:BTreeMap<u64,ArchitectureRetainedRows>,
}

/// A validated, unapplied replacement. Planning neither seeds RNG nor touches resume clocks.
pub struct ArchitectureImportPlan {
    retained:Vec<PackedTensor>,
    destination:Vec<PackedTensor>,
    import:ArchitectureImport,
}

fn architecture_headers(tensors:&[PackedTensor])->Result<BTreeMap<String,(Shape,DType,u64)>,String> {
    let mut headers=BTreeMap::new();let mut ids=BTreeSet::new();
    for tensor in tensors {
        let id=tensor.param_id.ok_or_else(||format!("architecture parameter lacks ID: {}",tensor.name))?;
        if !ids.insert(id)||headers.insert(tensor.name.clone(),(tensor.shape.clone(),tensor.dtype,id)).is_some() {
            return Err(format!("duplicate architecture parameter name or ID: {}",tensor.name));
        }
    }
    Ok(headers)
}

fn validate_mixer_prefixes(prefixes:&[&str],tensors:&[PackedTensor])->Result<(),String> {
    if prefixes.is_empty() {return Err("changed-mixer prefix list must not be empty".into());}
    for (index,&prefix) in prefixes.iter().enumerate() {
        if !prefix.ends_with('.')||prefix.split_terminator('.').any(|part|part.is_empty()
            ||!part.chars().all(|character|character.is_ascii_alphanumeric()||character=='_'))
            ||!tensors.iter().any(|tensor|tensor.name.starts_with(prefix)) {
            return Err(format!("invalid or unmatched changed-mixer subtree: {prefix:?}"));
        }
        if prefixes[..index].iter().any(|other|prefix.starts_with(other)||other.starts_with(prefix)) {
            return Err(format!("duplicate or overlapping changed-mixer subtree: {prefix}"));
        }
    }
    Ok(())
}

fn slice_architecture_rows(tensor:PackedTensor,rows:&ArchitectureRetainedRows)->Result<PackedTensor,String> {
    if tensor.dtype!=DType::F32||tensor.shape.as_slice()!=rows.source_shape.as_slice()
        ||rows.source_shape.is_empty()||rows.target_shape.len()!=rows.source_shape.len()
        ||rows.source_shape[1..]!=rows.target_shape[1..]||rows.kept_rows.is_empty()
        ||rows.kept_rows.len()!=rows.target_shape[0]||rows.target_shape[0]>=rows.source_shape[0]
        ||rows.kept_rows.iter().any(|&row|row>=rows.source_shape[0])
        ||rows.kept_rows.windows(2).any(|pair|pair[0]>=pair[1]) {
        return Err(format!("invalid ordered F32 axis-0 row subset: {}",rows.name));
    }
    let row_bytes=rows.source_shape[1..].iter().try_fold(DType::F32.size(),|size,&dimension|size.checked_mul(dimension))
        .ok_or_else(||format!("row subset byte size overflows: {}",rows.name))?;
    let source_bytes=row_bytes.checked_mul(rows.source_shape[0]).ok_or("source row subset size overflows")?;
    let target_bytes=row_bytes.checked_mul(rows.kept_rows.len()).ok_or("target row subset size overflows")?;
    let bytes=tensor.to_bytes().map_err(|error|error.to_string())?;
    if bytes.len()!=source_bytes {return Err(format!("invalid row subset source payload: {}",rows.name));}
    let mut selected=Vec::with_capacity(target_bytes);
    for &row in &rows.kept_rows {selected.extend_from_slice(&bytes[row*row_bytes..(row+1)*row_bytes]);}
    Ok(PackedTensor::new(tensor.name,tensor.dtype,Shape::from(rows.target_shape.clone()),tensor.param_id,
        Bytes::from_bytes_vec(selected)))
}

/// Plan four exclusive classes: exact retained copy, declared source drop, declared axis-0
/// row subset, or fresh target. Prefixes are nonempty dot-terminated mixer module paths.
/// Every declaration must match, with no overlapping classification on either inventory.
/// All old-mixer tensors are discarded, including same-name/same-shape tensors.
/// The caller verifies source checksums/config identity and initializes the actual new model;
/// this helper intentionally has no config conversion, RNG seeding, or resume-state access.
pub fn plan_architecture_import(source:Vec<PackedTensor>,destination:&[PackedTensor],
    old_mixer_prefixes:&[&str],new_mixer_prefixes:&[&str],changes:&ArchitectureParameterChanges)
    ->Result<ArchitectureImportPlan,String> {
    validate_mixer_prefixes(old_mixer_prefixes,&source)?;
    validate_mixer_prefixes(new_mixer_prefixes,destination)?;
    let source_inventory=architecture_headers(&source)?;
    let target_headers=architecture_headers(destination)?;
    let source_ids:BTreeSet<_>=source_inventory.values().map(|(_,_,id)|*id).collect();
    let old_mixer=|name:&str|old_mixer_prefixes.iter().any(|prefix|name.starts_with(prefix));
    let new_mixer=|name:&str|new_mixer_prefixes.iter().any(|prefix|name.starts_with(prefix));
    let mut dropped=BTreeSet::new();let mut fresh=BTreeSet::new();let mut row_names=BTreeSet::new();
    for name in &changes.removed_source_names {
        if !source_inventory.contains_key(name)||old_mixer(name)||!dropped.insert(name.as_str()) {
            return Err(format!("unmatched or overlapping source drop: {name}"));
        }
    }
    for name in &changes.fresh_target_names {
        if !target_headers.contains_key(name)||new_mixer(name)||!fresh.insert(name.as_str()) {
            return Err(format!("unmatched or overlapping fresh target: {name}"));
        }
    }
    let mut rows_by_id=BTreeMap::new();
    for rows in &changes.retained_rows {
        let Some((source_shape,source_dtype,id))=source_inventory.get(&rows.name) else {
            return Err(format!("unmatched row subset source: {}",rows.name));
        };
        let Some((target_shape,target_dtype,_))=target_headers.get(&rows.name) else {
            return Err(format!("unmatched row subset target: {}",rows.name));
        };
        if old_mixer(&rows.name)||new_mixer(&rows.name)||dropped.contains(rows.name.as_str())
            ||fresh.contains(rows.name.as_str())||!row_names.insert(rows.name.as_str())
            ||source_shape.as_slice()!=rows.source_shape.as_slice()||target_shape.as_slice()!=rows.target_shape.as_slice()
            ||*source_dtype!=DType::F32||*target_dtype!=DType::F32 {
            return Err(format!("overlapping or incompatible row subset declaration: {}",rows.name));
        }
        rows_by_id.insert(*id,rows.clone());
    }
    let mut import=ArchitectureImport {
        old_mixer_prefixes:old_mixer_prefixes.iter().map(|prefix|(*prefix).into()).collect(),
        new_mixer_prefixes:new_mixer_prefixes.iter().map(|prefix|(*prefix).into()).collect(),
        retained_parameters:Vec::new(),removed_parameters:Vec::new(),initialized_parameters:Vec::new(),
        row_subset_parameters:Vec::new(),retained_rows:changes.retained_rows.clone(),
        removed_source_names:changes.removed_source_names.clone(),fresh_target_names:changes.fresh_target_names.clone(),
        fresh_optimizer_state_policy:"native_lazy_no_state_until_first_gradient_time_1_zero_moments",
        source_headers:BTreeMap::new(),target_headers,rows_by_id,
    };
    let mut retained=Vec::new();
    for tensor in source {
        let id=tensor.param_id.expect("validated source ID");
        import.source_headers.insert(id,(tensor.name.clone(),tensor.shape.clone()));
        if old_mixer(&tensor.name)||dropped.contains(tensor.name.as_str()) {
            import.removed_parameters.push(tensor_info(&tensor).map_err(|error|error.to_string())?);
        } else if let Some(rows)=import.rows_by_id.get(&id) {
            let tensor=slice_architecture_rows(tensor,rows)?;
            import.row_subset_parameters.push(tensor_info(&tensor).map_err(|error|error.to_string())?);
            retained.push(tensor);
        } else {
            let target=import.target_headers.get(&tensor.name);
            if new_mixer(&tensor.name)||fresh.contains(tensor.name.as_str())
                ||!target.is_some_and(|(shape,dtype,_)|*shape==tensor.shape&&*dtype==tensor.dtype) {
                return Err(format!("undeclared source parameter or incompatible retained shape/dtype: {}",tensor.name));
            }
            import.retained_parameters.push(tensor_info(&tensor).map_err(|error|error.to_string())?);retained.push(tensor);
        }
    }
    for tensor in destination {
        if new_mixer(&tensor.name)||fresh.contains(tensor.name.as_str()) {
            if source_ids.contains(&tensor.param_id.expect("validated target ID")) {
                return Err(format!("fresh parameter reuses a source ID: {}",tensor.name));
            }
            import.initialized_parameters.push(tensor_info(tensor).map_err(|error|error.to_string())?);
        } else if old_mixer(&tensor.name)||dropped.contains(tensor.name.as_str())||!source_inventory.contains_key(&tensor.name) {
            return Err(format!("missing retained target or undeclared new parameter: {}",tensor.name));
        }
    }
    Ok(ArchitectureImportPlan {retained,destination:destination.to_vec(),import})
}

impl ArchitectureImportPlan {
    /// Apply only retained parameters and verify exact bytes/IDs, leaving new mixer values native.
    /// On error discard the candidate model; the immutable source is never modified.
    pub fn apply<M:Module>(mut self,model:&mut M)->Result<ArchitectureImport,String> {
        if architecture_headers(&model.collect(None,None,false))?!=self.import.target_headers {
            return Err("architecture destination changed after planning".into());
        }
        let applied=model.apply(self.retained.clone(),None,None,false);
        let fresh:BTreeSet<_>=self.import.initialized_parameters.iter().map(|tensor|tensor.name.as_str()).collect();
        let missing:BTreeSet<_>=applied.missing.iter().map(|(name,_)|name.as_str()).collect();
        if !applied.errors.is_empty()||!applied.skipped.is_empty()||!applied.unused.is_empty()||missing!=fresh {
            return Err(format!("architecture retained parameter import failed: {applied}"));
        }
        let actual=model.collect(None,None,false);
        let headers=architecture_headers(&actual)?;
        let mut expected:BTreeMap<_,_>=self.destination.into_iter().map(|tensor|(tensor.name.clone(),tensor)).collect();
        for tensor in self.retained {expected.insert(tensor.name.clone(),tensor);}
        if actual.len()!=expected.len() {return Err("architecture import changed parameter count".into());}
        for tensor in &actual {
            let before=expected.get(&tensor.name).ok_or_else(||format!("undeclared imported parameter: {}",tensor.name))?;
            if tensor.shape!=before.shape||tensor.dtype!=before.dtype||tensor.param_id!=before.param_id
                ||tensor.to_bytes().map_err(|error|error.to_string())?!=before.to_bytes().map_err(|error|error.to_string())? {
                return Err(format!("architecture import changed parameter bytes/header: {}",tensor.name));
            }
        }
        self.import.target_headers=headers;
        Ok(self.import)
    }
}

/// Verify ALL source Adam headers before dropping only declared source state, then apply the
/// identical declared row subsets to both moments, retaining ParamId/rank/time.
/// Missing state is legitimate native lazy Adam, not fabricated zero state.
/// Caller preserves the resume record (including clocks, loader and RNG) independently.
pub fn load_architecture_optimizer<M:Module>(path:&Path,model:&M,config:&OptimizerConfig,
    scratch_root:&Path,import:&ArchitectureImport)->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
    if architecture_headers(&model.collect(None,None,false))?!=import.target_headers {
        return Err("architecture optimizer target differs from applied import".into());
    }
    let source=Reader::from_file_exact(path).map_err(|error|error.to_string())?;
    let metadata=source.metadata().clone();let scalars=source.scalars().clone();
    let tensors=source.into_tensors().map_err(|error|error.to_string())?;
    verify_adam_headers(&metadata,&scalars,&tensors,&import.source_headers)?;
    let model_headers:BTreeMap<_,_>=import.target_headers.iter().map(|(name,(shape,_,id))|(*id,(name.clone(),shape.clone()))).collect();
    let removed:BTreeSet<_>=import.removed_parameters.iter().filter_map(|tensor|tensor.param_id).collect();
    let mut retained_ids=Vec::new();let mut removed_ids=Vec::new();let mut retained_metadata=BTreeMap::new();
    for (key,value) in metadata {
        let id=record_id(&key)?;
        if removed.contains(&id) {removed_ids.push(id);}
        else if model_headers.contains_key(&id) {retained_ids.push(id);retained_metadata.insert(key,value);}
        else {return Err(format!("architecture optimizer would discard undeclared state: {id}"));}
    }
    let retained_scalars:BTreeMap<_,_>=scalars.into_iter().filter(|(key,_)|
        !removed.contains(&record_id(key).expect("verified source scalar ID"))).collect();
    let mut retained_tensors=Vec::new();
    for tensor in tensors {
        let id=tensor.param_id.expect("verified source moment ID");
        if removed.contains(&id) {continue;}
        retained_tensors.push(match import.rows_by_id.get(&id) {
            Some(rows)=>slice_architecture_rows(tensor,rows)?,None=>tensor,
        });
    }
    retained_ids.sort_unstable();removed_ids.sort_unstable();
    let event=OptimizerImportEvent {retained_param_ids:retained_ids,removed_param_ids:removed_ids,
        retained_state_tensors:retained_tensors.len(),retained_state_scalars:retained_scalars.len(),newly_initialized_states:0};
    verify_adam_headers(&retained_metadata,&retained_scalars,&retained_tensors,&model_headers)?;
    let optimizer=materialize_imported_optimizer(retained_tensors,retained_metadata,retained_scalars,config,scratch_root)?;
    Ok((optimizer,event))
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
    if headers.len()!=tensors.len()||headers.len()!=2*metadata.len()||scalars.len()!=2*metadata.len() {
        return Err("optimizer requires exactly two unique moments and rank/time scalars per state".into());
    }
    for id in metadata.keys() {
        let numeric: u64 = id.parse().map_err(|_|format!("invalid optimizer parameter ID {id}"))?;
        if numeric.to_string()!=*id {return Err(format!("noncanonical optimizer parameter ID {id}"));}
        let (parameter_name,shape) = model.get(&numeric).ok_or_else(||format!("orphan optimizer parameter {id}"))?;
        if metadata[id]!=""&&metadata[id]!=*parameter_name {return Err(format!("optimizer parameter name differs for {id}"));}
        let rank = scalars.get(&format!("{id}.__rank")).copied().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||format!("missing optimizer rank for {id}"))?;
        let time = scalars.get(&format!("{id}.momentum.time")).copied().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||format!("missing Adam time for {id}"))?;
        if rank != shape.len() || time == 0 { return Err(format!("invalid Adam rank/time for {id}")); }
        for field in ["moment_1","moment_2"] {
            let name = format!("{id}.momentum.{field}");
            let tensor = headers.get(name.as_str()).ok_or_else(||format!("missing Adam tensor {name}"))?;
            let bytes=shape.iter().try_fold(DType::F32.size(),|size,&dimension|size.checked_mul(dimension))
                .ok_or_else(||format!("Adam tensor byte size overflows: {name}"))?;
            if tensor.shape != *shape || tensor.param_id != Some(numeric)||tensor.dtype!=DType::F32||tensor.byte_len()!=bytes {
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

fn load_optimizer_in<M: Module>(path:&Path,model:&M,config:&OptimizerConfig,scratch_root:&Path,
    expanded_shapes:Option<&BTreeMap<u64,Shape>>)->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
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
            if !value.is_empty() && value!=name {return Err(format!("optimizer parameter {id} belongs to {value}, not {name}"));}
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
            let tensor=match expanded_shapes.and_then(|shapes|shapes.get(&id)) {
                Some(shape)=>expand_input_tensor(tensor,shape)?,None=>tensor,
            };
            tensors.push(tensor);
        } else { removed.insert(id); }
    }
    let event = OptimizerImportEvent {retained_param_ids:retained.into_iter().collect(),removed_param_ids:removed.into_iter().collect(),
        retained_state_tensors:tensors.len(),retained_state_scalars:scalars.len(),newly_initialized_states:0};
    verify_adam_headers(&metadata,&scalars,&tensors,&model)?;
    let optimizer=materialize_imported_optimizer(tensors,metadata,scalars,config,scratch_root)?;
    Ok((optimizer,event))
}

fn materialize_imported_optimizer(tensors:Vec<PackedTensor>,metadata:BTreeMap<String,String>,
    scalars:BTreeMap<String,burn::store::burn_pack::Scalar>,config:&OptimizerConfig,scratch_root:&Path)
    ->Result<ModuleOptimizer,String> {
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
    Ok(optimizer)
}

/// Retain source Adam state by current model ParamId, dropping only state with no current parameter.
/// No new state is created until that parameter receives a gradient in an optimizer step.
/// The caller must first checksum-verify the native bundle; architecture imports additionally validate their source inventory.
pub fn load_exp004_optimizer<M: Module>(path: &Path, model: &M, config: &OptimizerConfig)
    -> Result<(ModuleOptimizer,OptimizerImportEvent),String> {
    let root = std::env::current_dir().map_err(|error|error.to_string())?.join("runs/exp");
    load_optimizer_in(path,model,config,&root,None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Param;
    use burn::nn::{Initializer,Linear,LinearConfig};
    use burn::optim::GradientsParams;
    use burn::prelude::*;

    #[derive(Module,Debug)]
    struct PairFreezeProbe {encoder:Linear,pairs:Linear,head:Linear}
    fn values<const D:usize>(value:Tensor<D>)->Vec<f32> {value.to_data().try_to_vec_as::<f32>().unwrap()}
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

    #[test]
    fn selected_label_input_import_preserves_weights_adam_and_next_update_cpu() {
        if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
            stringify!(selected_label_input_import_preserves_weights_adam_and_next_update_cpu))) {return;}
        let device=Device::ndarray().autodiff();
        let mut model=LinearConfig::new(2,2).with_bias(false)
            .with_initializer(Initializer::Constant {value:0.25}).init(&device);
        let config=OptimizerConfig::new();let mut optimizer=adamw(&config);
        let gradients=GradientsParams::from_grads(model.forward(Tensor::<2>::ones([1,2],&device)).sum().backward(),&model);
        model=optimizer.step(0.01,model,gradients);
        let id=model.weight.id;
        let root=std::env::temp_dir().join(format!("dre-input-import-{}-{}",std::process::id(),id.val()));
        std::fs::create_dir(&root).unwrap();let _cleanup=ImportScratch(root.clone());
        let source=root.join("source.bpk");optimizer.to_record().save(&source).unwrap();
        let mut expanded=model.clone();
        expanded.weight=expanded.weight.map(|tensor|
            Tensor::cat(vec![tensor,Tensor::zeros([2,2],&device)],0).inner().autodiff());
        let shape=Shape::from([4,2]);
        let packed=model.collect(None,None,false).pop().unwrap();
        let padded=expand_input_tensor(packed,&shape).unwrap();
        let loaded=expanded.apply(vec![padded],None,None,false);assert!(loaded.is_success());
        assert_eq!(expanded.weight.id,id);
        assert_eq!(values(expanded.forward(Tensor::<2>::ones([1,4],&device))),values(model.forward(Tensor::<2>::ones([1,2],&device))));
        let shapes=BTreeMap::from([(id.val(),shape)]);
        let (mut imported,event)=load_optimizer_in(&source,&expanded,&config,&root,Some(&shapes)).unwrap();
        assert!(event.removed_param_ids.is_empty());
        let target=root.join("expanded.bpk");imported.to_record().save(&target).unwrap();
        let before=Reader::from_file_exact(&source).unwrap();let after=Reader::from_file_exact(&target).unwrap();
        assert_eq!(before.metadata(),after.metadata());assert_eq!(before.scalars(),after.scalars());
        for (old,new) in before.into_tensors().unwrap().iter().zip(after.into_tensors().unwrap()) {
            let old_bytes=old.to_bytes().unwrap();let new_bytes=new.to_bytes().unwrap();
            assert_eq!(&new_bytes[..old_bytes.len()],&old_bytes[..]);
            assert!(new_bytes[old_bytes.len()..].iter().all(|&value|value==0));
        }
        let old_grad=GradientsParams::from_grads(model.forward(Tensor::<2>::ones([1,2],&device)).sum().backward(),&model);
        model=optimizer.step(0.01,model,old_grad);
        let new_grad=GradientsParams::from_grads(expanded.forward(Tensor::<2>::ones([1,4],&device)).sum().backward(),&expanded);
        expanded=imported.step(0.01,expanded,new_grad);
        let weights=values(expanded.weight.val());
        assert_eq!(&weights[..4],values(model.weight.val()).as_slice());
        assert!(weights[4..].iter().any(|&value|value!=0.0));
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

}

#[cfg(test)]
#[path="production_selection_import_tests.rs"]
mod selection_import_tests;

#[cfg(all(test,feature="cuda"))]
#[test]
#[ignore = "explicit immutable v6 import and current bundle load on CUDA; requires DRE_TEST_GPU=1"]
fn selection_policy_import_cuda() {
    use super::checkpoint_bundle::{checksum,load_bundle};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let source=PathBuf::from(std::env::var_os("DRE_POLICY_IMPORT_SOURCE").expect("DRE_POLICY_IMPORT_SOURCE"));
    let output=PathBuf::from(std::env::var_os("DRE_POLICY_IMPORT_OUTPUT").expect("DRE_POLICY_IMPORT_OUTPUT"));
    assert!(output.starts_with("runs/exp"),"candidate import must use a new ignored experiment directory");
    assert!(!output.exists(),"never replace a previous candidate");
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    let before=verified_bundle_manifest(&source).unwrap();
    let resume=read_resume(&source).unwrap();
    let plain=dre_core::gpu_device();let device=plain.clone().autodiff();
    let report=import_v6_bundle(&source,&output,&device).unwrap();
    assert_eq!(report.next_step,resume.next_step);assert_eq!(report.consumed_tokens,resume.consumed_tokens);
    assert!(!report.calibration_reused&&!report.previous_validation_reused);
    let bundle=load_bundle(&output.join("latest"),&plain).unwrap();
    assert_eq!(bundle.config.learned_output_policy,crate::config::LEARNED_OUTPUT_POLICY);
    assert_eq!(report.source_policy,V6_POLICY);assert_eq!(report.policy,"learned_output_heads_v9");
    assert_eq!(bundle.config.model,"multilingual_diffusion_relation_extractor_exp004_a5_learned_selection_v9");
    assert_eq!(bundle.config.train.commitment_policy,
        "learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3");
    assert_eq!(report.posterior_policy_sha256,crate::eval::calibration::posterior_policy_sha256(&bundle.config));
    assert_eq!(bundle.manifest.ablation_switches["posterior_policy_sha256"],report.posterior_policy_sha256);
    let imported=read_resume(&output.join("latest")).unwrap();
    assert_eq!(imported.loader,resume.loader);assert_eq!(imported.validation_identity,resume.validation_identity);
    assert!(imported.best_f1.is_none()&&imported.latest_f1.is_none());
    for member in &before.files {assert_eq!(checksum(&source.join(&member.file)).unwrap(),member.sha256);}
    eprintln!("{}",serde_json::to_string(&report).unwrap());
}
