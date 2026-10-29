//! Explicit v6-to-v9 and v9-to-state-circuit parameter/optimizer imports; ordinary loading accepts only current policies.
use std::collections::{BTreeMap,BTreeSet};
use std::path::{Path,PathBuf};
use std::sync::atomic::{AtomicU64,Ordering};
use std::sync::LazyLock;
use burn::lr_scheduler::module_lr_scheduler::{ModuleLearningRate,ModuleLrScheduler};
use burn::module::{Module,ParamGroup};
use burn::optim::ModuleOptimizer;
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
pub struct RemappedParameter {
    pub name:String,pub param_id:u64,pub old_shape:Vec<usize>,pub new_shape:Vec<usize>,
    pub source_rows:Vec<Option<usize>>,pub zero_initialized_elements:usize,
}
#[derive(Debug,Serialize)]
pub struct SelectionImportReport {
    pub source:PathBuf,pub output:PathBuf,pub source_manifest_sha256:String,
    pub source_policy:&'static str,pub policy:&'static str,
    pub retained_parameters:Vec<ImportedTensor>,pub initialized_parameters:Vec<ImportedTensor>,
    pub remapped_parameters:Vec<RemappedParameter>,
    pub discarded_source_parameters:Vec<ImportedTensor>,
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

#[derive(Debug,Clone)]
struct ParameterRemap {
    shape:Shape,
    source_rows:Vec<Option<usize>>,
}

fn remap_input_tensor(tensor:PackedTensor,remap:&ParameterRemap)->Result<PackedTensor,String> {
    if tensor.shape.is_empty()||tensor.shape[0]==0||tensor.shape.len()!=remap.shape.len()
        ||tensor.shape[1..]!=remap.shape[1..]||remap.source_rows.len()!=remap.shape[0]
        ||remap.source_rows.iter().flatten().any(|&row|row>=tensor.shape[0])||tensor.dtype!=DType::F32 {
        return Err(format!("invalid parameter row migration for {}",tensor.name));
    }
    let row_bytes=(tensor.shape.num_elements()/tensor.shape[0]).checked_mul(tensor.dtype.size())
        .ok_or("parameter row byte size overflows")?;
    let bytes=tensor.to_bytes().map_err(|error|error.to_string())?;
    if bytes.len()!=tensor.shape.num_elements()*tensor.dtype.size() {
        return Err(format!("invalid source payload for {}",tensor.name));
    }
    let length=remap.shape.num_elements().checked_mul(tensor.dtype.size()).ok_or("parameter byte size overflows")?;
    let mut mapped=vec![0u8;length];
    for (destination,source) in remap.source_rows.iter().enumerate() {
        if let Some(source)=source {
            mapped[destination*row_bytes..(destination+1)*row_bytes]
                .copy_from_slice(&bytes[source*row_bytes..(source+1)*row_bytes]);
        }
    }
    Ok(PackedTensor::new(tensor.name,tensor.dtype,remap.shape.clone(),tensor.param_id,Bytes::from_bytes_vec(mapped)))
}

fn replacement_circuit_parameter(name:&str)->bool {
    name=="denoiser.joint_circuit.transition_logits"||name.starts_with("denoiser.joint_circuit.gates.1.")
}

fn initialized_v9_parameter(name:&str)->bool {
    new_selection_parameter(name)||replacement_circuit_parameter(name)
}

fn obsolete_v6_parameter(name:&str)->bool {
    ["denoiser.joint_circuit.gates.2.","denoiser.joint_circuit.gates.3.","denoiser.joint_circuit.gates.4.",
        "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_query.",
        "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_output."]
        .iter().any(|prefix|name.starts_with(prefix))
        ||(name.starts_with("denoiser.joint_circuit.endpoints.")&&name.ends_with(".bias"))
}

fn v6_parameter_remap(tensor:&PackedTensor,shape:&[usize],hidden:usize,relations:usize)
    ->Result<Option<ParameterRemap>,String> {
    let source_rows=if tensor.name=="fact_output_decider.mlp.first.weight" {
        let old_inputs=hidden+2*relations+27;
        if tensor.shape.to_vec()!=[old_inputs,dre_relations::learned_output::LEARNED_OUTPUT_WIDTH]
            ||shape!=[dre_relations::fact_output::fact_output_feature_width(hidden,relations),
                dre_relations::learned_output::LEARNED_OUTPUT_WIDTH] {
            return Err("v6 Fact input layout differs from its declared schema".into());
        }
        let removed_type=hidden+2*relations+20;
        (0..old_inputs).filter(|&row|row!=removed_type).map(Some)
            .chain(std::iter::repeat_n(None,relations+1)).collect()
    }else if tensor.name=="energy.rule_weights" {
        if tensor.shape.to_vec()!=[4]||shape!=[3] {
            return Err("v6 energy rule layout differs from its declared schema".into());
        }
        vec![Some(1),Some(2),Some(3)]
    }else{return Ok(None);};
    Ok(Some(ParameterRemap {shape:Shape::from(shape.to_vec()),source_rows}))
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
    value["train"]["optimizer"]["lngram_tables_reference_rule"]=true.into();
    value["denoiser"].as_object_mut().expect("validated v6 denoiser").remove("circuit_leaf_bound");
    value["guidance"].as_object_mut().ok_or_else(||BundleError::Config("v6 guidance is not an object".into()))?
        .remove("energy_rerank_candidates");
    let config:RelationExtractorConfig=serde_json::from_value(value).map_err(|error|BundleError::Config(error.to_string()))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    Ok(config)
}

type ImportSource=(PathBuf,PathBuf,super::checkpoint_bundle::BundleManifest,super::production_checkpoint::ResumeState);

/// A checksummed phase-2 source with optimizer and resume records, and a new output outside it.
fn verified_import_source(source:&Path,output:&Path,label:&str)->Result<ImportSource,BundleError> {
    let source=std::fs::canonicalize(source).map_err(|error|BundleError::Io(source.to_owned(),error.to_string()))?;
    let parent=output.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|error|BundleError::Io(parent.to_owned(),error.to_string()))?;
    let output=parent.join(output.file_name().ok_or_else(||BundleError::Format(format!("{label} import needs a new output directory name")))?);
    if output.exists()||output.starts_with(&source) {return Err(BundleError::Format(format!("{label} import needs a new directory outside its immutable source")));}
    let manifest=verified_bundle_manifest(&source)?;
    let members:BTreeSet<_>=manifest.files.iter().map(|entry|entry.file.as_str()).collect();
    if !members.contains(OPTIMIZER_FILE)||!members.contains(RESUME_FILE) {
        return Err(BundleError::Format(format!("{label} import requires checksummed optimizer and resume records")));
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
    let resume=read_resume(&source)?;
    if resume.nonfinite_gradient_batch.is_some() {return Err(BundleError::Format(format!("{label} import refuses pending nonfinite recovery")));}
    if manifest.phase!=2||resume.phase()!=2||manifest.optimizer_steps!=resume.next_step {
        return Err(BundleError::Format(format!("{label} import requires consistent phase-2 optimizer/resume counters")));
    }
    Ok((source,output,manifest,resume))
}

/// Copies compatible values and IDs without running the historical decoder or mutating its bundle.
pub fn import_v6_bundle(source:&Path,output:&Path,device:&Device)->Result<SelectionImportReport,BundleError> {
    let (source,output,manifest,mut resume)=verified_import_source(source,output,"v6")?;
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
    let mut ids=BTreeSet::new();let mut retained_parameters=Vec::new();let mut remapped_parameters=Vec::new();
    let mut discarded_source_parameters=Vec::new();let mut discarded_ids=BTreeSet::new();let mut remaps=BTreeMap::new();
    for tensor in &tensors {
        let id=tensor.param_id.ok_or_else(||BundleError::Weights(format!("source parameter lacks ID: {}",tensor.name)))?;
        if new_selection_parameter(&tensor.name)||!ids.insert(id)
            ||source_headers.insert(id,(tensor.name.clone(),tensor.shape.clone())).is_some() {
            return Err(BundleError::Weights(format!("unexpected v6 parameter name or ID: {}",tensor.name)));
        }
        if replacement_circuit_parameter(&tensor.name)||obsolete_v6_parameter(&tensor.name) {
            discarded_ids.insert(id);discarded_source_parameters.push(tensor_info(tensor)?);
            continue;
        }
        let (shape,dtype)=destination.get(&tensor.name)
            .ok_or_else(||BundleError::Weights(format!("unexpected v6 parameter: {}",tensor.name)))?;
        let remap=v6_parameter_remap(tensor,shape,config.denoiser.hidden,config.ontology.labels.len())
            .map_err(BundleError::Weights)?;
        if *dtype!=tensor.dtype||(remap.is_none()&&*shape!=tensor.shape.to_vec())
            ||source_parameters.insert(tensor.name.clone(),id).is_some() {
            return Err(BundleError::Weights(format!("unexpected v6 parameter shape or dtype: {}",tensor.name)));
        }
        retained_parameters.push(tensor_info(tensor)?);
        if let Some(remap)=remap {
            let row_elements=remap.shape.num_elements()/remap.shape[0];
            remapped_parameters.push(RemappedParameter {name:tensor.name.clone(),param_id:id,old_shape:tensor.shape.to_vec(),
                new_shape:remap.shape.to_vec(),source_rows:remap.source_rows.clone(),
                zero_initialized_elements:remap.source_rows.iter().filter(|row|row.is_none()).count()*row_elements});
            remaps.insert(id,remap);
        }
    }
    let missing:Vec<_>=destination.keys().filter(|name|!initialized_v9_parameter(name)&&!source_parameters.contains_key(*name)).collect();
    if !missing.is_empty() {return Err(BundleError::Weights(format!("v6 source parameters are missing: {missing:?}")));}
    let tensors=tensors.into_iter().filter(|tensor|!tensor.param_id.is_some_and(|id|discarded_ids.contains(&id)))
        .map(|tensor|match tensor.param_id.and_then(|id|remaps.get(&id)) {
            Some(remap)=>remap_input_tensor(tensor,remap).map_err(BundleError::Weights),None=>Ok(tensor),
        }).collect::<Result<Vec<_>,_>>()?;
    let applied=model.apply(tensors,None,None,false);
    if !applied.errors.is_empty()||!applied.skipped.is_empty()||!applied.unused.is_empty()
        ||applied.missing.iter().any(|(name,_)|!initialized_v9_parameter(name)) {
        return Err(BundleError::Weights(format!("compatible v6 parameter import failed: {applied}")));
    }
    let parameters=model.collect(None,None,false);
    let mut initialized_parameters=Vec::new();let mut destination_ids=BTreeSet::new();
    for tensor in &parameters {
        let id=tensor.param_id.expect("module parameters have IDs");
        if !destination_ids.insert(id) {return Err(BundleError::Weights("import produced duplicate parameter IDs".into()));}
        if let Some(&expected)=source_parameters.get(&tensor.name) {
            if id!=expected {return Err(BundleError::Weights(format!("import changed retained ID: {}",tensor.name)));}
        } else if initialized_v9_parameter(&tensor.name)&&!ids.contains(&id) {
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
        let (optimizer,event)=load_optimizer_in(&source.join(OPTIMIZER_FILE),&model,&config.train.optimizer,&output,Some(&remaps))
            .map_err(BundleError::Weights)?;
        if event.removed_param_ids.iter().any(|id|!discarded_ids.contains(id)) {
            return Err(BundleError::Weights("v6 import removed undeclared Adam state".into()));
        }
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let report=SelectionImportReport {source,output:output.clone(),source_manifest_sha256,source_policy:V6_POLICY,
            policy:crate::config::LEARNED_OUTPUT_POLICY,retained_parameters,initialized_parameters,remapped_parameters,
            discarded_source_parameters,optimizer:event,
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

fn state_circuit_parameter(name:&str)->bool {
    name.starts_with("denoiser.state_circuit.")
}

/// Adds the state circuit (PLAN §0.7) to a native v9 bundle: every v9 value, ID and Adam moment is kept;
/// only the state circuit and its controller are new. Validation scores are cleared because the policy changed.
pub fn import_state_circuit(source:&Path,output:&Path,device:&Device)->Result<SelectionImportReport,BundleError> {
    use crate::config::{LEARNED_OUTPUT_POLICY,STATE_CIRCUIT_POLICY,STATE_CIRCUIT_STATES,STATE_CIRCUIT_TUPLES};
    let (source,output,manifest,mut resume)=verified_import_source(source,output,"state circuit")?;
    let path=source.join(CONFIG_FILE);
    let text=std::fs::read_to_string(&path).map_err(|error|BundleError::Io(path.clone(),error.to_string()))?;
    let mut config=RelationExtractorConfig::from_bundle_json(&text).map_err(|error|BundleError::Json(path.clone(),error))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    if !config.is_a5()||config.learned_output_policy!=LEARNED_OUTPUT_POLICY
        ||manifest.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Config("state circuit import requires a native A5 v9 source".into()));
    }
    for (key,expected) in super::checkpoint_bundle::ablation_switches(&config) {
        if manifest.ablation_switches.get(&key)!=Some(&expected) {
            return Err(BundleError::Format(format!("state circuit import source policy differs: {key}")));
        }
    }
    config.denoiser.state_circuit_states=Some(STATE_CIRCUIT_STATES);
    config.denoiser.state_circuit_tuples=Some(STATE_CIRCUIT_TUPLES);
    config.learned_output_policy=STATE_CIRCUIT_POLICY.into();
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    resume.validate_a5_learning_rate(&config).map_err(BundleError::Config)?;
    let (tokenizer_files,_)=load_bundle_tokenizer(&source,&config,&manifest)?;
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-2));
    let mut model=config.init(device).map_err(|error|BundleError::Config(error.to_string()))?;
    let tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).and_then(Reader::into_tensors)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    let mut source_parameters=BTreeMap::new();let mut source_headers=BTreeMap::new();let mut retained_parameters=Vec::new();
    for tensor in &tensors {
        let id=tensor.param_id.ok_or_else(||BundleError::Weights(format!("source parameter lacks ID: {}",tensor.name)))?;
        if state_circuit_parameter(&tensor.name)||source_headers.insert(id,(tensor.name.clone(),tensor.shape.clone())).is_some()
            ||source_parameters.insert(tensor.name.clone(),id).is_some() {
            return Err(BundleError::Weights(format!("unexpected v9 parameter name or ID: {}",tensor.name)));
        }
        retained_parameters.push(tensor_info(tensor)?);
    }
    let applied=model.apply(tensors,None,None,false);
    if !applied.errors.is_empty()||!applied.skipped.is_empty()||!applied.unused.is_empty()
        ||applied.missing.iter().any(|(name,_)|!state_circuit_parameter(name)) {
        return Err(BundleError::Weights(format!("v9 parameter import failed: {applied}")));
    }
    let mut initialized_parameters=Vec::new();let mut destination_ids=BTreeSet::new();
    for tensor in &model.collect(None,None,false) {
        let id=tensor.param_id.expect("module parameters have IDs");
        if !destination_ids.insert(id) {return Err(BundleError::Weights("import produced duplicate parameter IDs".into()));}
        match source_parameters.get(&tensor.name) {
            Some(&expected) if expected==id && tensor.shape==source_headers[&id].1 =>{}
            None if state_circuit_parameter(&tensor.name)&&!source_headers.contains_key(&id)=>initialized_parameters.push(tensor_info(tensor)?),
            _=>return Err(BundleError::Weights(format!("import changed a retained parameter or added an undeclared one: {}",tensor.name))),
        }
    }
    if initialized_parameters.is_empty() {return Err(BundleError::Weights("state circuit import initialized no parameters".into()));}
    let adam=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(|error|BundleError::Weights(error.to_string()))?;
    let metadata=adam.metadata().clone();let scalars=adam.scalars().clone();
    let moments=adam.into_tensors().map_err(|error|BundleError::Weights(error.to_string()))?;
    verify_adam_headers(&metadata,&scalars,&moments,&source_headers).map_err(BundleError::Weights)?;
    resume.best_f1=None;resume.latest_f1=None;resume.baseline_best_f1=None;resume.selection_phase=None;
    let source_manifest_sha256=super::checkpoint_bundle::checksum(&source.join(MANIFEST_FILE))?;
    std::fs::create_dir(&output).map_err(|error|BundleError::Io(output.clone(),error.to_string()))?;
    let result=(|| {
        let (optimizer,event)=load_optimizer_in(&source.join(OPTIMIZER_FILE),&model,&config.train.optimizer,&output,None)
            .map_err(BundleError::Weights)?;
        if !event.removed_param_ids.is_empty() {return Err(BundleError::Weights("state circuit import removed v9 Adam state".into()));}
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let report=SelectionImportReport {source,output:output.clone(),source_manifest_sha256,source_policy:LEARNED_OUTPUT_POLICY,
            policy:STATE_CIRCUIT_POLICY,retained_parameters,initialized_parameters,remapped_parameters:Vec::new(),
            discarded_source_parameters:Vec::new(),optimizer:event,
            next_step:resume.next_step,consumed_tokens:resume.consumed_tokens,calibration_reused:false,previous_validation_reused:false,
            posterior_policy_sha256:crate::eval::calibration::posterior_policy_sha256(&config),parameter_inventory:model.parameter_inventory()};
        let path=output.join("state_circuit_import.json");
        std::fs::write(&path,serde_json::to_vec_pretty(&report).map_err(|error|BundleError::Json(path.clone(),error.to_string()))?)
            .map_err(|error|BundleError::Io(path,error.to_string()))?;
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

fn adamw(config:&OptimizerConfig)->ModuleOptimizer {
    super::production_checkpoint::production_optimizer(config)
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
        let (parameter_name,shape) = model.get(&numeric).ok_or_else(||format!("orphan optimizer parameter {id}"))?;
        if metadata[id]!=*parameter_name {return Err(format!("optimizer parameter name differs for {id}"));}
        let rank = scalars.get(&format!("{id}.__rank")).copied().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||format!("missing optimizer rank for {id}"))?;
        let time = scalars.get(&format!("{id}.momentum.time")).copied().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||format!("missing Adam time for {id}"))?;
        if rank != shape.len() || time == 0 { return Err(format!("invalid Adam rank/time for {id}")); }
        for field in ["moment_1","moment_2"] {
            let name = format!("{id}.momentum.{field}");
            let tensor = headers.get(name.as_str()).ok_or_else(||format!("missing Adam tensor {name}"))?;
            if tensor.shape != *shape || tensor.param_id != Some(numeric)||tensor.dtype!=DType::F32 {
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
    remaps:Option<&BTreeMap<u64,ParameterRemap>>)->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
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
            if value!=name {return Err(format!("optimizer parameter {id} belongs to {value}, not {name}"));}
            retained.insert(id);metadata.insert(key.clone(),name.clone());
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
            let tensor=match remaps.and_then(|remaps|remaps.get(&id)) {
                Some(remap)=>remap_input_tensor(tensor,remap)?,None=>tensor,
            };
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
    fn input_row_import_preserves_retained_adam_and_next_update_cpu() {
        if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
            stringify!(input_row_import_preserves_retained_adam_and_next_update_cpu))) {return;}
        let device=Device::ndarray().autodiff();
        let mut model=LinearConfig::new(3,2).with_bias(false)
            .with_initializer(Initializer::Constant {value:0.25}).init(&device);
        let config=OptimizerConfig::new();let mut optimizer=adamw(&config);
        let gradients=GradientsParams::from_grads(model.forward(Tensor::<2>::ones([1,3],&device)).sum().backward(),&model);
        model=optimizer.step(0.01,model,gradients);
        let id=model.weight.id;
        let root=std::env::temp_dir().join(format!("dre-input-import-{}-{}",std::process::id(),id.val()));
        std::fs::create_dir(&root).unwrap();let _cleanup=ImportScratch(root.clone());
        let source=root.join("source.bpk");optimizer.to_record().save(&source).unwrap();
        let mut mapped=model.clone();
        mapped.weight=mapped.weight.map(|tensor|Tensor::cat(vec![
            tensor.clone().slice([0..1,0..2]),tensor.slice([2..3,0..2]),Tensor::zeros([2,2],&device)],0)
            .inner().autodiff());
        let remap=ParameterRemap {shape:Shape::from([4,2]),source_rows:vec![Some(0),Some(2),None,None]};
        let packed=model.collect(None,None,false).pop().unwrap();
        let loaded=mapped.apply(vec![remap_input_tensor(packed,&remap).unwrap()],None,None,false);
        assert!(loaded.is_success());
        assert_eq!(mapped.weight.id,id);
        let old_input=Tensor::<2>::from_data([[1.0,0.0,2.0]],&device);
        let new_input=Tensor::<2>::from_data([[1.0,2.0,0.0,0.0]],&device);
        assert_eq!(values(mapped.forward(new_input.clone())),values(model.forward(old_input.clone())));
        let remaps=BTreeMap::from([(id.val(),remap)]);
        let (mut imported,event)=load_optimizer_in(&source,&mapped,&config,&root,Some(&remaps)).unwrap();
        assert!(event.removed_param_ids.is_empty());
        let target=root.join("mapped.bpk");imported.to_record().save(&target).unwrap();
        let before=Reader::from_file_exact(&source).unwrap();let after=Reader::from_file_exact(&target).unwrap();
        assert_eq!(before.metadata(),after.metadata());assert_eq!(before.scalars(),after.scalars());
        for (old,new) in before.into_tensors().unwrap().iter().zip(after.into_tensors().unwrap()) {
            let old_bytes=old.to_bytes().unwrap();let new_bytes=new.to_bytes().unwrap();
            assert_eq!(&new_bytes[..8],&old_bytes[..8]);
            assert_eq!(&new_bytes[8..16],&old_bytes[16..24]);
            assert!(new_bytes[16..].iter().all(|&value|value==0));
        }
        let old_grad=GradientsParams::from_grads(model.forward(old_input.clone()).sum().backward(),&model);
        model=optimizer.step(0.01,model,old_grad);
        let new_grad=GradientsParams::from_grads(mapped.forward(new_input.clone()).sum().backward(),&mapped);
        mapped=imported.step(0.01,mapped,new_grad);
        assert_eq!(values(mapped.forward(new_input)),values(model.forward(old_input)));
        let old=values(model.weight.val());let current=values(mapped.weight.val());
        assert_eq!(&current[..2],&old[..2]);assert_eq!(&current[2..4],&old[4..6]);
        assert!(current[4..].iter().all(|&value|value==0.0));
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
    let imported=read_resume(&output.join("latest")).unwrap();
    assert_eq!(imported.loader,resume.loader);assert_eq!(imported.validation_identity,resume.validation_identity);
    assert!(imported.best_f1.is_none()&&imported.latest_f1.is_none());
    for member in &before.files {assert_eq!(checksum(&source.join(&member.file)).unwrap(),member.sha256);}
    eprintln!("{}",serde_json::to_string(&report).unwrap());
}

#[cfg(test)]
#[path="production_state_import_tests.rs"]
mod state_import_tests;
