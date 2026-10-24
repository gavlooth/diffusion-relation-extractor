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
    load_bundle_tokenizer, verified_bundle_manifest};
use super::production_checkpoint::{ResumeState, OPTIMIZER_FILE, RESUME_FILE, read_resume, save_production_bundle};

pub const EXP004_MODEL: &str = "multilingual_diffusion_relation_extractor_exp004";
pub const A4_SOURCE_STEP: usize = 8700;
pub const A4_LEARNED_OUTPUT_POLICY: &str = "learned_output_heads_v4";

#[derive(Debug, Clone, Serialize)]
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
    #[serde(skip_serializing_if="Option::is_none")]
    pub parameter_inventory: Option<crate::model::ParameterInventory>,
}

#[derive(Debug, Serialize)]
pub struct OptimizerImportEvent {
    pub retained_param_ids: Vec<u64>,
    pub removed_param_ids: Vec<u64>,
    pub retained_state_tensors: usize,
    pub retained_state_scalars: usize,
    pub newly_initialized_states: usize,
}

/// Earlier conversions cannot describe the v6 module and are deliberately unsupported.
pub fn import_exp004_bundle(_dir:&Path,_device:&Device)->Result<(Bundle,ResumeState,ImportEvent),BundleError> {
    Err(BundleError::Format("unsupported historical source; Codpula requires explicit --import-v4 of immutable A4 step 8700 into a new directory".into()))
}

pub fn import_v2_bundle(_source:&Path,_output:&Path,_device:&Device)->Result<Value,BundleError> {
    Err(BundleError::Format("unsupported learned_output_heads_v2 source; use verified A4 learned_output_heads_v4 step 8700 with --import-v4".into()))
}

pub fn import_v3_bundle(_source:&Path,_output:&Path,_device:&Device)->Result<Value,BundleError> {
    Err(BundleError::Format("unsupported learned_output_heads_v3 source; use verified A4 learned_output_heads_v4 step 8700 with --import-v4".into()))
}

fn tensor_info(tensor: &PackedTensor) -> Result<ImportedTensor,BundleError> {
    let elements = tensor.shape.iter().try_fold(1usize,|size,&dimension|size.checked_mul(dimension))
        .ok_or_else(||BundleError::Weights(format!("tensor shape overflows: {}",tensor.name)))?;
    Ok(ImportedTensor {name:tensor.name.clone(),shape:tensor.shape.to_vec(),param_id:tensor.param_id,elements})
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
    pub removed_parameters:Vec<ImportedTensor>,
    pub reinitialized_circuit_parameters:Vec<ImportedTensor>,
    pub source_circuit_states:usize,
    pub circuit_states:usize,
    pub joint_objective:&'static str,
    pub joint_weighting_policy:&'static str,
    pub commitment_policy:&'static str,
    pub proposal_rng_policy:&'static str,
    pub proposal_seed_policy:&'static str,
    pub inference_proposal_seed_policy:&'static str,
    pub posterior_policy_sha256:String,
    pub commitment_threshold:f64,
    pub neural_potential_temperature:f64,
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

/// The legacy schema exists only here; no legacy controller or legacy inference is instantiated.
fn a4_source_config(mut value:Value,manifest:&super::checkpoint_bundle::BundleManifest)
    ->Result<RelationExtractorConfig,BundleError> {
    if value["model"]!=EXP004_MODEL||value["learned_output_policy"]!=A4_LEARNED_OUTPUT_POLICY
        ||value["denoiser"]["circuit_states"]!=32||value["denoiser"]["circuit_leaf_bound"]!=8.0
        ||value["denoiser"]["refinement_steps"]!=8||value["denoiser"]["max_refinement_steps"]!=8
        ||value["denoiser"]["hidden"]!=512
        ||!value["encoder"]["backbone"]["block_configs"].is_null()
        ||!value["mention_head"].is_null() {
        return Err(BundleError::Config("import-only A4 schema requires original v4/K32/512-wide fifteen-block eight-call architecture".into()));
    }
    if ["prior_on","schedule_on","entity_bank_on"].into_iter().any(|key|value["mentions_first"][key].as_bool()==Some(true))
        ||!value["mentions_first"]["max_predicted_entities"].is_null()
        ||!value["mentions_first"]["inventory"].is_null()
        ||value["mentions_first"]["continuation_start_tokens"].as_u64().is_some_and(|tokens|tokens!=0) {
        return Err(BundleError::Config("A4 source must not contain active mentions-first settings".into()));
    }
    let exploration=value["train"]["refinement_exploration_probability"].as_f64()
        .ok_or_else(||BundleError::Config("A4 source exploration probability must be numeric".into()))?;
    let historical_weight=value["train"]["coupling_loss_weight"].as_f64()
        .ok_or_else(||BundleError::Config("A4 source objective weight must be numeric".into()))?;
    if !exploration.is_finite()||!(0.0..=0.5).contains(&exploration)
        ||!historical_weight.is_finite()||historical_weight<0.0
        ||value["train"]["refinement_exploration_seed"].as_u64().is_none()
        ||value["train"]["refinement_exploration_seed_contract"]!="update_example_document_slot_round_field_v1" {
        return Err(BundleError::Config("A4 source policy differs from the original v4 schema".into()));
    }
    for (section,key) in [("train","refinement_exploration_probability"),("train","refinement_exploration_seed"),
        ("train","refinement_exploration_seed_contract"),("train","coupling_loss_weight"),
        ("denoiser","circuit_states"),("denoiser","circuit_leaf_bound")] {
        let saved=value[section].get(key).ok_or_else(||BundleError::Config(format!("A4 source lacks {section}.{key}")))?;
        let expected=if let Some(text)=saved.as_str() {text.to_owned()}
            else if let Some(integer)=saved.as_u64() {integer.to_string()}
            else {saved.as_f64().ok_or_else(||BundleError::Config(format!("invalid A4 policy {key}")))?.to_string()};
        if manifest.ablation_switches.get(key)!=Some(&expected) {
            return Err(BundleError::Format(format!("A4 source policy metadata differs: {key}")));
        }
    }
    let packing=if value["train"]["pack_documents"]==true {
        format!("packed rows of {} tokens",value["train"]["packed_row_tokens"].as_u64()
            .ok_or_else(||BundleError::Config("A4 source packing capacity must be an integer".into()))?)
    }else{"one document per row".into()};
    for (key,expected) in [
        ("entity_mode","provided_entities/proposed_source_pointers".to_owned()),
        ("pointer_candidates","any_source_byte_boundary".into()),
        ("energy_guidance",(if value["guidance"]["energy_enabled"]==true {"trained_rank_and_inference"}else{"disabled"}).into()),
        ("exact_constraints","embedded_ontology_definitions".into()),
        ("graph_neighbor_limit","none (PLAN M9: waits for a coverage measurement)".into()),
        ("refinement_updates","eight_joint_calls_retained_accept_replace_and_taken_arm_outcomes".into()),
        ("learned_output_policy",A4_LEARNED_OUTPUT_POLICY.into()),("packing",packing)] {
        if manifest.ablation_switches.get(key)!=Some(&expected) {
            return Err(BundleError::Format(format!("A4 source policy metadata differs: {key}")));
        }
    }
    value["model"]=crate::config::DIAGNOSTIC_MODEL.into();
    value["learned_output_policy"]=crate::config::LEARNED_OUTPUT_POLICY.into();
    value["denoiser"]["circuit_states"]=64.into();
    value["denoiser"]["temperature"]=1.0.into();
    let defaults=serde_json::to_value(crate::config::TrainConfig::new()).expect("config serializes");
    let train=value["train"].as_object_mut().ok_or_else(||BundleError::Config("A4 train must be an object".into()))?;
    for key in ["coupling_loss_weight","refinement_exploration_probability","refinement_exploration_seed","refinement_exploration_seed_contract"] {
        train.remove(key);
    }
    for key in ["joint_weighting_policy","commitment_policy","commitment_threshold","proposal_rng_policy",
        "proposal_seed_policy","inference_proposal_seed_policy","mention_head_loss_weight"] {
        train.insert(key.into(),defaults[key].clone());
    }
    let object=value.as_object_mut().expect("validated config object");
    object.insert("mention_head".into(),Value::Null);
    object.insert("mentions_first".into(),serde_json::to_value(crate::config::MentionFirstConfig::new()).expect("config serializes"));
    let config:RelationExtractorConfig=serde_json::from_value(value).map_err(|error|BundleError::Config(error.to_string()))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    Ok(config)
}

fn removed_a4_parameter(name:&str)->bool {
    name.starts_with("refinement_decider.")||name=="denoiser.retained_markers"
}

fn reinitialized_a4_parameter(name:&str)->bool {name.starts_with("denoiser.joint_circuit.")}

/// Compatible modules supply their recorded shape schema; historical-only tensors are enumerated exactly.
fn a4_source_headers(model:&crate::RelationExtractor,hidden:usize,labels:usize)->BTreeMap<String,(Vec<usize>,DType)> {
    let mut expected:BTreeMap<_,_>=model.collect(None,None,false).into_iter()
        .filter(|tensor|!reinitialized_a4_parameter(&tensor.name))
        .map(|tensor|(tensor.name,(tensor.shape.to_vec(),tensor.dtype))).collect();
    let mut add=|name:String,shape:Vec<usize>| {assert!(expected.insert(name,(shape,DType::F32)).is_none());};
    add("denoiser.retained_markers".into(),vec![4,hidden]);
    for (name,shape) in [
        ("mlp.first.weight",vec![hidden+118+512,512]),("mlp.first.bias",vec![512]),
        ("mlp.first_norm.gamma",vec![512]),("mlp.first_norm.beta",vec![512]),
        ("mlp.second.weight",vec![512,512]),("mlp.second.bias",vec![512]),
        ("mlp.second_norm.gamma",vec![512]),("mlp.second_norm.beta",vec![512]),
        ("acceptance_output.weight",vec![512,8]),("acceptance_output.bias",vec![8]),
        ("outcome_output.weight",vec![512,12]),("outcome_output.bias",vec![12]),
        ("round_embedding.weight",vec![8,512])] {
        add(format!("refinement_decider.{name}"),shape);
    }
    add("denoiser.joint_circuit.relation_table".into(),vec![labels,32]);
    add("denoiser.joint_circuit.initial_logits".into(),vec![32]);
    add("denoiser.joint_circuit.transition_logits".into(),vec![4,32,32]);
    for (family,count) in [("endpoints",4),("gates",5)] {
        for index in 0..count {
            add(format!("denoiser.joint_circuit.{family}.{index}.weight"),vec![hidden,32]);
            add(format!("denoiser.joint_circuit.{family}.{index}.bias"),vec![32]);
        }
    }
    expected
}

fn validate_a4_tensors(tensors:&[PackedTensor],expected:&BTreeMap<String,(Vec<usize>,DType)>)
    ->Result<BTreeMap<String,ImportedTensor>,BundleError> {
    let mut info=BTreeMap::new();let mut ids=BTreeSet::new();
    for tensor in tensors {
        let id=tensor.param_id.ok_or_else(||BundleError::Weights(format!("A4 parameter has no ID: {}",tensor.name)))?;
        if !ids.insert(id)||info.insert(tensor.name.clone(),tensor_info(tensor)?).is_some() {
            return Err(BundleError::Weights(format!("duplicate A4 parameter name or ID: {}",tensor.name)));
        }
        if expected.get(&tensor.name)!=Some(&(tensor.shape.to_vec(),tensor.dtype)) {
            return Err(BundleError::Weights(format!("unexpected A4 parameter shape/dtype: {}",tensor.name)));
        }
    }
    if info.len()!=expected.len() {
        let missing:Vec<_>=expected.keys().filter(|name|!info.contains_key(*name)).collect();
        return Err(BundleError::Weights(format!("missing A4 source parameters: {missing:?}")));
    }
    Ok(info)
}

/// Fresh A4 step-8700 to A5 v6/K64 import. Only declared compatible tensors and Adam states survive.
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
    if manifest.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(A4_LEARNED_OUTPUT_POLICY) {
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
    if manifest.optimizer_steps!=A4_SOURCE_STEP||resume.next_step!=A4_SOURCE_STEP||manifest.phase!=resume.phase() {
        return Err(BundleError::Format("A4 import requires manifest.optimizer_steps == resume.next_step == 8700".into()));
    }
    if resume.phase()!=2||resume.phase1_finished_at.is_none() {
        return Err(BundleError::Format("v4 import requires phase 2 with a recorded actual phase-1 finish".into()));
    }
    let path=source.join(CONFIG_FILE);
    let value:Value=serde_json::from_slice(&std::fs::read(&path).map_err(|error|BundleError::Io(path.clone(),error.to_string()))?)
        .map_err(|error|BundleError::Json(path,error.to_string()))?;
    let source_config=a4_source_config(value,&manifest)?;
    let (tokenizer_files,tokenizer)=load_bundle_tokenizer(&source,&source_config,&manifest)?;
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1));
    let mut model=source_config.init(device).map_err(|error|BundleError::Config(error.to_string()))?;
    let (mention_config,mention_inventory)=a5_mention_inventory(&resume,&tokenizer,&source_config)?;
    let mut config=source_config.grow_a4(mention_config,resume.consumed_tokens)
        .map_err(|error|BundleError::Config(error.to_string()))?;
    config.mentions_first.inventory=Some(mention_inventory.clone());
    resume.start_a5_learning_rate(&config,&source).map_err(BundleError::Config)?;
    let source_tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).and_then(Reader::into_tensors)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    let expected=a4_source_headers(&model,source_config.denoiser.hidden,source_config.denoiser.labels);
    let source_info=validate_a4_tensors(&source_tensors,&expected)?;
    let source_ids:BTreeSet<_>=source_info.values().filter_map(|tensor|tensor.param_id).collect();
    let source_parameters:BTreeMap<_,_>=source_info.values().map(|tensor|
        (tensor.param_id.expect("validated ID"),(tensor.name.clone(),Shape::from(tensor.shape.clone())))).collect();
    let source_adam=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(|error|BundleError::Weights(error.to_string()))?;
    let source_metadata=source_adam.metadata().clone();let source_scalars=source_adam.scalars().clone();
    let source_moments=source_adam.into_tensors().map_err(|error|BundleError::Weights(error.to_string()))?;
    verify_adam_headers(&source_metadata,&source_scalars,&source_moments,&source_parameters).map_err(BundleError::Weights)?;
    let removed_parameters:Vec<_>=source_info.values().filter(|tensor|removed_a4_parameter(&tensor.name)).cloned().collect();
    let reinitialized_circuit_parameters:Vec<_>=source_info.values().filter(|tensor|reinitialized_a4_parameter(&tensor.name)).cloned().collect();
    let removed_ids:BTreeSet<_>=removed_parameters.iter().chain(&reinitialized_circuit_parameters)
        .filter_map(|tensor|tensor.param_id).collect();
    let compatible:Vec<_>=source_tensors.into_iter().filter(|tensor|
        !removed_a4_parameter(&tensor.name)&&!reinitialized_a4_parameter(&tensor.name)).collect();
    let applied=model.apply(compatible,None,None,false);
    if !applied.errors.is_empty()||!applied.skipped.is_empty()||!applied.unused.is_empty()
        ||applied.missing.iter().any(|(name,_)|!reinitialized_a4_parameter(name)) {
        return Err(BundleError::Weights(format!("A4 compatible tensor mapping failed: {applied}")));
    }
    let embedding=source_info.get("denoiser.step_embedding.weight").expect("validated schema");
    let extended_embeddings=vec![ExtendedEmbedding {name:embedding.name.clone(),param_id:embedding.param_id.expect("validated ID"),
        source_shape:embedding.shape.clone(),shape:vec![10,512],copied_row:7}];
    device.seed(super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1));
    let (encoder,growth)=model.encoder.grow_a4(&source_config.encoder,device)
        .map_err(|error|BundleError::Config(error.to_string()))?;
    model.encoder=encoder;
    model.denoiser=model.denoiser.grow_a4_rounds();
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
            if !tensor.name.starts_with("mention_head.")&&!copied.contains_key(&tensor.name)&&!reinitialized_a4_parameter(&tensor.name) {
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
                _ if reinitialized_a4_parameter(&tensor.name)=>"fresh_K64_joint_circuit_initializer",
                _ if tensor.name.starts_with("mention_head.")=>"mention_head_initializer",
                _=>"encoder_growth_initializer",
            };
            initialized_parameters.push(InitializedParameter {tensor:tensor_info(tensor)?,
                initialization:initialization.into(),copied_from});
            initialized_param_ids.insert(tensor.name.clone(),id);
        }
    }
    if retained_param_ids.len()+removed_ids.len()!=source_info.len()
        ||destination_ids.iter().any(|id|removed_ids.contains(id)) {
        return Err(BundleError::Weights("A5 import differs from the exact retained/removed/reinitialized A4 inventories".into()));
    }
    let source_unused_tensors:Vec<_>=source_info.into_values().filter(|tensor|removed_ids.contains(&tensor.param_id.expect("validated ID"))).collect();
    let unused_parameter_count=source_unused_tensors.iter().map(|tensor|tensor.elements).sum();
    let retained_parameter_count=destination.iter().filter(|tensor|source_ids.contains(&tensor.param_id.expect("validated ID")))
        .map(|tensor|tensor.shape.iter().product::<usize>()).sum::<usize>()-1024;
    let model_event=ImportEvent {source_model:EXP004_MODEL.into(),model:crate::config::A5_MODEL,
        learned_output_policy:crate::config::LEARNED_OUTPUT_POLICY,retained_names:retained_param_ids.keys().cloned().collect(),
        missing_names:initialized_param_ids.keys().cloned().collect(),unused_names:source_unused_tensors.iter().map(|tensor|tensor.name.clone()).collect(),
        retained_param_ids,initialized_param_ids,retained_parameter_count,unused_parameter_count,
        source_unused_tensors,calibration_reused:false,parameter_inventory:Some(model.parameter_inventory())};
    let source_manifest_sha256=super::checkpoint_bundle::checksum(&source.join(MANIFEST_FILE))?;
    std::fs::create_dir(&output).map_err(|error|BundleError::Io(output.clone(),error.to_string()))?;
    let result=(|| {
        let (optimizer,optimizer_event)=load_optimizer_with_changes(&source.join(OPTIMIZER_FILE),&model,
            &config.train.optimizer,&output,&extended_embeddings,&renamed).map_err(BundleError::Weights)?;
        if optimizer_event.removed_param_ids.iter().any(|id|!removed_ids.contains(id))
            ||optimizer_event.retained_param_ids.iter().any(|id|!source_ids.contains(id)||removed_ids.contains(id)) {
            return Err(BundleError::Weights("v4 optimizer contains state outside the verified A4 parameter inventory".into()));
        }
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let report=MentionImportReport {source,output:output.clone(),source_learned_output_policy:A4_LEARNED_OUTPUT_POLICY,
            source_manifest_sha256,model:model_event,optimizer:optimizer_event,remapped_parameters,extended_embeddings,
            initialized_parameters,removed_parameters,reinitialized_circuit_parameters,source_circuit_states:32,circuit_states:64,
            joint_objective:"conditional_partial_event_joint_nll",joint_weighting_policy:crate::config::JOINT_WEIGHTING_POLICY,
            commitment_policy:crate::config::COMMITMENT_POLICY,proposal_rng_policy:crate::config::PROPOSAL_RNG_POLICY,
            proposal_seed_policy:crate::config::PROPOSAL_SEED_POLICY,inference_proposal_seed_policy:crate::config::INFERENCE_PROPOSAL_SEED_POLICY,
            posterior_policy_sha256:crate::eval::calibration::posterior_policy_sha256(&config),
            commitment_threshold:config.train.commitment_threshold,neural_potential_temperature:config.denoiser.temperature,
            mention_inventory,next_step:resume.next_step,consumed_tokens:resume.consumed_tokens,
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
    if headers.len()!=tensors.len()||headers.len()!=2*metadata.len()||scalars.len()!=2*metadata.len() {
        return Err("optimizer requires exactly two unique moments and rank/time scalars per state".into());
    }
    for id in metadata.keys() {
        let numeric: u64 = id.parse().map_err(|_|format!("invalid optimizer parameter ID {id}"))?;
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

fn load_optimizer_in<M: Module>(path:&Path,model:&M,config:&OptimizerConfig,scratch_root:&Path)
    ->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
    load_optimizer_with_changes(path,model,config,scratch_root,&[],&BTreeMap::new())
}

fn load_optimizer_with_changes<M:Module>(path:&Path,model:&M,config:&OptimizerConfig,scratch_root:&Path,
    extensions:&[ExtendedEmbedding],renamed:&BTreeMap<u64,(String,String)>)
    ->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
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
            let tensor=if let Some(extension)=extensions.iter().find(|extension|extension.param_id==id) {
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
/// The caller must first checksum-verify the native bundle; architecture imports additionally validate their source inventory.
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
#[path="production_refinement_import_tests.rs"]
mod refinement_import_tests;

#[cfg(test)]
#[path="production_mentions_import_tests.rs"]
mod mention_import_tests;
