//! Explicit immutable v9-to-v10 import with declared tensor and Adam coordinate changes.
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

#[derive(Debug,Clone,Serialize)]
pub struct ImportedTensor {
    pub name:String,pub shape:Vec<usize>,pub param_id:Option<u64>,pub elements:usize,
}
#[derive(Debug,Serialize)]
pub struct OptimizerImportEvent {
    pub retained_param_ids:Vec<u64>,pub removed_param_ids:Vec<u64>,
    pub retained_state_tensors:usize,pub retained_state_scalars:usize,pub newly_initialized_states:usize,
}
fn tensor_info(tensor:&PackedTensor)->Result<ImportedTensor,BundleError> {
    let elements=tensor.shape.iter().try_fold(1usize,|size,&dimension|size.checked_mul(dimension))
        .ok_or_else(||BundleError::Weights(format!("parameter size overflows: {}",tensor.name)))?;
    Ok(ImportedTensor {name:tensor.name.clone(),shape:tensor.shape.to_vec(),param_id:tensor.param_id,elements})
}

const V9_MODEL:&str="multilingual_diffusion_relation_extractor_exp004_a5_learned_selection_v9";
const V9_POLICY:&str="learned_output_heads_v9";
const LIVE_ACTION_POLICY:&str="learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3";
const SOURCE_CONTRACT_REVISION:&str="ba30ca3e337f28f8a5f2ad5eefebafffa434d240";
const PAPER_SOURCE_REVISION:&str="6231ba0ae9be3320fbe84b7888eed3b6fed6bc44";
const MIXER_INDICES:[usize;5]=[3,8,10,15,17];
const CIRCUIT_FRESH:[&str;3]=[
    "denoiser.joint_circuit.transition_logits",
    "denoiser.joint_circuit.gates.1.weight",
    "denoiser.joint_circuit.gates.1.bias",
];
const EXACT_DROPS:[&str;14]=[
    "denoiser.joint_circuit.gates.2.weight","denoiser.joint_circuit.gates.2.bias",
    "denoiser.joint_circuit.gates.3.weight","denoiser.joint_circuit.gates.3.bias",
    "denoiser.joint_circuit.gates.4.weight","denoiser.joint_circuit.gates.4.bias",
    "denoiser.joint_circuit.endpoints.0.bias","denoiser.joint_circuit.endpoints.1.bias",
    "denoiser.joint_circuit.endpoints.2.bias","denoiser.joint_circuit.endpoints.3.bias",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_query.weight",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_query.bias",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_output.weight",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_output.bias",
];

/// Explicit v9-to-v10 migration evidence, not numerical equivalence or quality certification.
#[derive(Debug,Serialize)]
pub struct KronImportReport {
    pub source:PathBuf,pub output:PathBuf,pub source_manifest_sha256:String,
    pub source_model:&'static str,pub source_policy:&'static str,
    pub model:&'static str,pub policy:&'static str,pub mixer_policy:&'static str,pub action_policy:&'static str,
    /// Reference contract, not a claim that an unrecorded source executable revision was recovered.
    pub source_contract_revision:&'static str,pub paper_source_revision:&'static str,
    pub paper_source_is_tensor_donor:bool,pub numerical_equivalence_claimed:bool,pub quality_status:&'static str,
    pub initializer_seed:u64,pub initializer_seed_policy:&'static str,
    pub parameters:ArchitectureImport,pub optimizer:OptimizerImportEvent,pub optimizer_profile:OptimizerConfig,
    pub row_subset_state_policy:&'static str,
    pub run_paths:ImportedRunPaths,pub startup_options:PathBuf,
    pub next_step:usize,pub consumed_tokens:u64,pub rng_seed:u64,
    pub calibration_reused:bool,pub previous_validation_reused:bool,
    pub posterior_policy_sha256:String,pub parameter_inventory:crate::model::ParameterInventory,
}

fn verify_v9_source_identity(value:&Value,manifest:&super::checkpoint_bundle::BundleManifest)->Result<(),String> {
    if value["model"]!=V9_MODEL||value["learned_output_policy"]!=V9_POLICY
        ||value["train"]["commitment_policy"]!=LIVE_ACTION_POLICY
        ||manifest.ablation_switches.get("learned_output_policy").map(String::as_str)!=Some(V9_POLICY)
        ||manifest.ablation_switches.get("commitment_policy").map(String::as_str)!=Some(LIVE_ACTION_POLICY) {
        return Err("import requires native v9 and the live ba30 detached full-policy-sum/document-baseline objective; measured-cost or horizon*993 scaling is incompatible".into());
    }
    for key in ["joint_weighting_policy","proposal_rng_policy","proposal_seed_policy","inference_proposal_seed_policy"] {
        if value["train"][key].as_str()!=manifest.ablation_switches.get(key).map(String::as_str)
            ||value["train"][key].as_str().is_none() {
            return Err(format!("v9 source config/manifest policy differs: {key}"));
        }
    }
    Ok(())
}

/// The closed paper contract: five entirely fresh mixers, three fresh circuit parameters,
/// fourteen exact drops, and two pure row subsets. Shapes derive from the actual target
/// block configs and H/R, never from a v6 layout or an inferred projection compatibility.
fn v9_parameter_changes(config:&RelationExtractorConfig,source:&[PackedTensor],destination:&[PackedTensor],
    pairs:&[(String,String)])->Result<ArchitectureParameterChanges,String> {
    let expected_pairs:Vec<_>=MIXER_INDICES.iter().map(|index|(
        format!("encoder.backbone.stages.{index}.operator.Gdn2."),
        format!("encoder.backbone.stages.{index}.operator.KronHolaBidir."))).collect();
    if pairs!=expected_pairs.as_slice() {return Err("target replacement prefixes differ from the closed v10 contract".into());}
    let source_headers=architecture_headers(source)?;let target_headers=architecture_headers(destination)?;
    let blocks=config.encoder.backbone.block_configs.as_ref().ok_or("target must declare every encoder block")?;
    for (&index,(_,prefix)) in MIXER_INDICES.iter().zip(pairs) {
        let Some(dre_encoder::BlockOperatorConfig::KronHolaBidir(block))=blocks.get(index) else {
            return Err(format!("target block {index} is not the declared bidirectional Kron-HOLA mixer"));
        };
        let hidden=block.d_model;let heads=block.heads;let key=block.key_dim;let value=block.value_dim;
        let mut expected=BTreeMap::new();
        for direction in ["forward","reverse"] {
            for (leaf,shape) in [
                ("q.weight",vec![hidden,heads*key]),("k.weight",vec![hidden,heads*key]),
                ("v.weight",vec![hidden,heads*value]),("decay.weight",vec![hidden,heads*key]),
                ("erase.weight",vec![hidden,heads]),("erase.bias",vec![heads]),
                ("write.weight",vec![hidden,heads]),("write.bias",vec![heads]),
                ("output_gate.weight",vec![hidden,heads*value]),("output_gate.bias",vec![heads*value]),
                ("q_conv",vec![block.conv_width,heads*key]),("k_conv",vec![block.conv_width,heads*key]),
                ("v_conv",vec![block.conv_width,heads*value]),("decay_scale",vec![heads]),
                ("decay_bias",vec![heads*key]),("norm.gamma",vec![value]),
                ("cache.q_norm.gamma",vec![key]),("cache.k_norm.gamma",vec![key]),
                ("cache.gate",vec![heads]),("cache.sink",vec![heads]),
            ] {expected.insert(format!("{prefix}{direction}.{leaf}"),(shape,DType::F32));}
        }
        expected.insert(format!("{prefix}output.weight"),(vec![2*heads*value,hidden],DType::F32));
        let actual:BTreeMap<_,_>=target_headers.iter().filter(|(name,_)|name.starts_with(prefix))
            .map(|(name,(shape,dtype,_))|(name.clone(),(shape.to_vec(),*dtype))).collect();
        if actual!=expected {return Err(format!("target mixer leaf names/shapes/dtypes differ from the 41-leaf contract: {prefix}"));}
    }
    let hidden=config.denoiser.hidden;let states=config.denoiser.circuit_states;
    for (name,old_shape,new_shape) in [
        (CIRCUIT_FRESH[0],vec![4,states,states],vec![states,states]),
        (CIRCUIT_FRESH[1],vec![hidden,states],vec![hidden,1024]),
        (CIRCUIT_FRESH[2],vec![states],vec![1024]),
    ] {
        for (headers,shape) in [(&source_headers,old_shape),(&target_headers,new_shape)] {
            if !headers.get(name).is_some_and(|(actual,dtype,_)|actual.as_slice()==shape.as_slice()&&*dtype==DType::F32) {
                return Err(format!("declared source/target circuit layout differs: {name}"));
            }
        }
    }
    let relations=config.ontology.labels.len();
    let old_width=relations.checked_mul(3).and_then(|width|width.checked_add(hidden)).and_then(|width|width.checked_add(28))
        .ok_or("Fact v9 width overflows")?;
    let removed_row=relations.checked_mul(2).and_then(|width|width.checked_add(hidden)).and_then(|width|width.checked_add(20))
        .ok_or("Fact v9 removed coordinate overflows")?;
    let output_width=dre_relations::learned_output::LEARNED_OUTPUT_WIDTH;
    Ok(ArchitectureParameterChanges {
        removed_source_names:EXACT_DROPS.iter().chain(CIRCUIT_FRESH.iter()).map(|name|(*name).into()).collect(),
        fresh_target_names:CIRCUIT_FRESH.iter().map(|name|(*name).into()).collect(),
        retained_rows:vec![
            ArchitectureRetainedRows {name:"energy.rule_weights".into(),source_shape:vec![4],target_shape:vec![3],kept_rows:vec![1,2,3]},
            ArchitectureRetainedRows {name:"fact_output_decider.mlp.first.weight".into(),source_shape:vec![old_width,output_width],
                target_shape:vec![old_width-1,output_width],kept_rows:(0..old_width).filter(|&row|row!=removed_row).collect()},
        ],
    })
}
#[derive(Debug,Serialize)]
pub struct ImportedRunPaths {
    pub previous_output:PathBuf,pub output:PathBuf,
    pub previous_tokenizer:PathBuf,pub tokenizer:PathBuf,
    pub previous_loader_tokenizer:PathBuf,pub previous_recovery:Option<PathBuf>,
    pub recovery:PathBuf,pub removed_energy_rerank_candidates:bool,
}

/// Move only active run paths and the deleted reranking option; schedule and stream history stay exact.
pub(crate) fn relocate_v10_resume(resume:&mut super::production_checkpoint::ResumeState,
    config:&RelationExtractorConfig,output:&Path)->Result<ImportedRunPaths,String> {
    use super::production_data::LoaderState;
    use super::production_loop::ProductionOptions;
    let mut options=resume.recorded_options.clone();
    let object=options.as_object_mut().ok_or("v9 import requires recorded production options")?;
    let path=|value:&Value,name:&str|serde_json::from_value::<PathBuf>(value.clone())
        .map_err(|error|format!("invalid recorded {name}: {error}"));
    let previous_output=path(object.get("output").ok_or("recorded output is missing")?,"output")?;
    let previous_tokenizer=path(object.get("tokenizer").ok_or("recorded tokenizer is missing")?,"tokenizer")?;
    let guidance=object.get_mut("guidance").and_then(Value::as_object_mut).ok_or("recorded guidance is missing")?;
    let removed_energy_rerank_candidates=guidance.remove("energy_rerank_candidates").is_some();
    if serde_json::to_value(&*guidance).map_err(|error|error.to_string())?
        !=serde_json::to_value(&config.guidance).map_err(|error|error.to_string())? {
        return Err("retained recorded guidance differs from the converted v10 configuration".into());
    }
    let tokenizer=output.join("latest").join(super::checkpoint_bundle::TOKENIZER_CONFIG_FILE);
    let recovery=output.join(super::production_recovery::JOURNAL_FILE);
    object.insert("output".into(),serde_json::to_value(output).map_err(|error|error.to_string())?);
    object.insert("tokenizer".into(),serde_json::to_value(&tokenizer).map_err(|error|error.to_string())?);
    let current:ProductionOptions=serde_json::from_value(options.clone()).map_err(|error|error.to_string())?;
    if serde_json::to_value(current).map_err(|error|error.to_string())?!=options {
        return Err("recorded production options need an undeclared schema conversion".into());
    }
    let saved:LoaderState=serde_json::from_value(resume.loader.clone()).map_err(|error|error.to_string())?;
    let mut loader=resume.loader.clone();
    let loader_config=loader.get_mut("config").and_then(Value::as_object_mut).ok_or("saved loader config is missing")?;
    loader_config.insert("tokenizer_config".into(),serde_json::to_value(&tokenizer).map_err(|error|error.to_string())?);
    loader_config.insert("allocation_recovery".into(),serde_json::to_value(&recovery).map_err(|error|error.to_string())?);
    resume.recorded_options=options;
    resume.loader=loader;
    Ok(ImportedRunPaths {previous_output,output:output.to_owned(),previous_tokenizer,tokenizer,
        previous_loader_tokenizer:saved.config.tokenizer_config,previous_recovery:saved.config.allocation_recovery,
        recovery,removed_energy_rerank_candidates})
}


/// Import only an immutable, checksummed native-v9 live-objective bundle into a NEW v10
/// candidate directory. No source file is written and no live trainer is touched. Retained
/// training/data/optimizer settings and resume history/clocks/RNG are preserved; only obsolete
/// calibration and quality-selection scores are cleared. Initialization is deterministic and
/// recorded, not a claim that changing the architecture preserves outputs or relation F1.
pub fn import_v9_bundle(source:&Path,output:&Path,device:&Device)->Result<KronImportReport,BundleError> {
    let source=std::fs::canonicalize(source).map_err(|error|BundleError::Io(source.to_owned(),error.to_string()))?;
    let parent=output.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|error|BundleError::Io(parent.to_owned(),error.to_string()))?;
    let output=parent.join(output.file_name().ok_or_else(||BundleError::Format("v9 import needs a new output directory name".into()))?);
    if output.exists()||output.starts_with(&source) {return Err(BundleError::Format("v9 import needs a new directory outside its immutable source".into()));}
    let manifest=verified_bundle_manifest(&source)?;
    let members:BTreeSet<_>=manifest.files.iter().map(|entry|entry.file.as_str()).collect();
    if !members.contains(OPTIMIZER_FILE)||!members.contains(RESUME_FILE) {
        return Err(BundleError::Format("v9 import requires checksummed optimizer and resume records".into()));
    }
    for entry in std::fs::read_dir(&source).map_err(|error|BundleError::Io(source.clone(),error.to_string()))? {
        let entry=entry.map_err(|error|BundleError::Io(source.clone(),error.to_string()))?;
        let name=entry.file_name();let name=name.to_str().ok_or_else(||BundleError::Format("non-UTF8 source member".into()))?;
        if !entry.file_type().map_err(|error|BundleError::Io(entry.path(),error.to_string()))?.is_file()
            ||(name!=MANIFEST_FILE&&!members.contains(name)) {
            return Err(BundleError::Format(format!("source member is not a checksummed regular file: {name}")));
        }
    }
    let mut resume=read_resume(&source)?;
    if resume.nonfinite_gradient_batch.is_some() {return Err(BundleError::Format("v9 import refuses pending nonfinite recovery".into()));}
    if manifest.phase!=2||resume.phase()!=2||manifest.optimizer_steps!=resume.next_step {
        return Err(BundleError::Format("v9 import requires consistent phase-2 optimizer/resume counters".into()));
    }
    let path=source.join(CONFIG_FILE);
    let value:Value=serde_json::from_slice(&std::fs::read(&path).map_err(|error|BundleError::Io(path.clone(),error.to_string()))?)
        .map_err(|error|BundleError::Json(path,error.to_string()))?;
    verify_v9_source_identity(&value,&manifest).map_err(BundleError::Config)?;
    let saved_train=value["train"].clone();
    let config=crate::config::convert_v9_config(value).map_err(BundleError::Config)?;
    if serde_json::to_value(&config.train).map_err(|error|BundleError::Config(error.to_string()))?!=saved_train {
        return Err(BundleError::Config("v9 conversion changed retained training/optimizer settings".into()));
    }
    if config.model!=crate::config::A5_MODEL||config.learned_output_policy!=crate::config::LEARNED_OUTPUT_POLICY
        ||config.mixer_policy!=crate::config::MIXER_POLICY||config.train.commitment_policy!=LIVE_ACTION_POLICY {
        return Err(BundleError::Config("v9 conversion did not produce the declared v10/live-objective identity".into()));
    }
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    resume.validate_a5_learning_rate(&config).map_err(BundleError::Config)?;
    resume.validate_indefinite_learning_rate(&config).map_err(BundleError::Config)?;
    let run_paths=relocate_v10_resume(&mut resume,&config,&output).map_err(BundleError::Config)?;
    let (tokenizer_files,_)=load_bundle_tokenizer(&source,&config,&manifest)?;
    let initializer_seed=super::production_loop::seed(resume.rng_seed,resume.next_step,usize::MAX-1);
    device.seed(initializer_seed);
    let mut model=config.init(device).map_err(|error|BundleError::Config(error.to_string()))?;
    let destination=model.collect(None,None,false);
    let tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).and_then(Reader::into_tensors)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    let pairs=config.mixer_replacement_prefixes();
    let changes=v9_parameter_changes(&config,&tensors,&destination,&pairs).map_err(BundleError::Weights)?;
    let old:Vec<_>=pairs.iter().map(|(old,_)|old.as_str()).collect();
    let new:Vec<_>=pairs.iter().map(|(_,new)|new.as_str()).collect();
    let parameters=plan_architecture_import(tensors,&destination,&old,&new,&changes).and_then(|plan|plan.apply(&mut model))
        .map_err(BundleError::Weights)?;
    resume.best_f1=None;resume.latest_f1=None;resume.baseline_best_f1=None;resume.selection_phase=None;
    let source_manifest_sha256=super::checkpoint_bundle::checksum(&source.join(MANIFEST_FILE))?;
    std::fs::create_dir(&output).map_err(|error|BundleError::Io(output.clone(),error.to_string()))?;
    let result=(|| {
        let (optimizer,event)=load_architecture_optimizer(&source.join(OPTIMIZER_FILE),&model,&config.train.optimizer,&output,&parameters)
            .map_err(BundleError::Weights)?;
        save_production_bundle(&output,"latest",&model,&config,&tokenizer_files,&optimizer,&resume,None)?;
        let startup_options=output.join("start_options.json");
        std::fs::write(&startup_options,serde_json::to_vec_pretty(&resume.recorded_options)
            .map_err(|error|BundleError::Json(startup_options.clone(),error.to_string()))?)
            .map_err(|error|BundleError::Io(startup_options.clone(),error.to_string()))?;
        let report=KronImportReport {source,output:output.clone(),source_manifest_sha256,source_model:V9_MODEL,source_policy:V9_POLICY,
            model:crate::config::A5_MODEL,policy:crate::config::LEARNED_OUTPUT_POLICY,mixer_policy:crate::config::MIXER_POLICY,
            action_policy:LIVE_ACTION_POLICY,source_contract_revision:SOURCE_CONTRACT_REVISION,paper_source_revision:PAPER_SOURCE_REVISION,
            paper_source_is_tensor_donor:false,numerical_equivalence_claimed:false,quality_status:"unmeasured_after_architecture_change",
            initializer_seed,initializer_seed_policy:"production_step_seed_rng_seed_next_step_usize_max_minus_one_v1",
            parameters,optimizer:event,optimizer_profile:config.train.optimizer.clone(),
            row_subset_state_policy:"identical_axis0_rows_for_weights_and_both_Adam_moments_preserve_ParamId_rank_time",
            run_paths,startup_options,
            next_step:resume.next_step,consumed_tokens:resume.consumed_tokens,rng_seed:resume.rng_seed,
            calibration_reused:false,previous_validation_reused:false,
            posterior_policy_sha256:crate::eval::calibration::posterior_policy_sha256(&config),parameter_inventory:model.parameter_inventory()};
        let path=output.join("kron_import.json");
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
    /// Apply only retained parameters and verify exact bytes/IDs, leaving all declared fresh values native.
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
        if numeric.to_string()!=*id {return Err(format!("noncanonical optimizer parameter ID {id}"));}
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

fn load_optimizer_in<M: Module>(path:&Path,model:&M,config:&OptimizerConfig,scratch_root:&Path)->Result<(ModuleOptimizer,OptimizerImportEvent),String> {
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
#[path="production_selection_import_tests.rs"]
mod selection_import_tests;

#[cfg(all(test,feature="cuda"))]
#[test]
#[ignore = "explicit immutable v9 import/current v10 reload on CUDA; requires DRE_TEST_GPU=1"]
fn kron_policy_import_cuda() {
    use super::checkpoint_bundle::{checksum,load_bundle};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let source=PathBuf::from(std::env::var_os("DRE_POLICY_IMPORT_SOURCE").expect("DRE_POLICY_IMPORT_SOURCE"));
    let output=PathBuf::from(std::env::var_os("DRE_POLICY_IMPORT_OUTPUT").expect("DRE_POLICY_IMPORT_OUTPUT"));
    assert!(output.starts_with("runs/exp"),"candidate import must use a new ignored experiment directory");
    assert!(!output.exists(),"never replace a previous candidate");
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    let before=verified_bundle_manifest(&source).unwrap();let resume=read_resume(&source).unwrap();
    let source_config:Value=serde_json::from_slice(&std::fs::read(source.join(CONFIG_FILE)).unwrap()).unwrap();
    let plain=dre_core::gpu_device();let device=plain.clone().autodiff();
    let report=import_v9_bundle(&source,&output,&device).unwrap();
    assert_eq!(report.source_model,V9_MODEL);assert_eq!(report.source_policy,V9_POLICY);
    assert_eq!(report.model,crate::config::A5_MODEL);assert_eq!(report.policy,crate::config::LEARNED_OUTPUT_POLICY);
    assert_eq!(report.mixer_policy,crate::config::MIXER_POLICY);assert_eq!(report.action_policy,LIVE_ACTION_POLICY);
    assert_eq!(report.next_step,resume.next_step);assert_eq!(report.consumed_tokens,resume.consumed_tokens);
    assert_eq!(report.rng_seed,resume.rng_seed);assert!(!report.calibration_reused&&!report.previous_validation_reused);
    assert!(!report.numerical_equivalence_claimed&&!report.paper_source_is_tensor_donor);
    assert_eq!(report.parameters.initialized_parameters.len(),5*41+3);
    assert_eq!(report.parameters.row_subset_parameters.len(),2);
    assert_eq!(report.parameters.removed_source_names.len(),14+3);
    assert_eq!(report.optimizer.newly_initialized_states,0);
    let bundle=load_bundle(&output.join("latest"),&plain).unwrap();
    assert_eq!(serde_json::to_value(&bundle.config.train).unwrap(),source_config["train"]);
    assert_eq!(bundle.config.train.commitment_policy,LIVE_ACTION_POLICY);
    assert_eq!(report.posterior_policy_sha256,crate::eval::calibration::posterior_policy_sha256(&bundle.config));
    let imported=read_resume(&output.join("latest")).unwrap();
    let mut expected=serde_json::to_value(&resume).unwrap();
    for key in ["best_f1","latest_f1","baseline_best_f1","selection_phase"] {expected[key]=Value::Null;}
    expected["recorded_options"]["output"]=serde_json::to_value(&report.output).unwrap();
    expected["recorded_options"]["tokenizer"]=serde_json::to_value(report.output.join("latest/tokenizer.json")).unwrap();
    expected["recorded_options"]["guidance"].as_object_mut().unwrap().remove("energy_rerank_candidates");
    expected["loader"]["config"]["tokenizer_config"]=expected["recorded_options"]["tokenizer"].clone();
    expected["loader"]["config"]["allocation_recovery"]=serde_json::to_value(report.output.join(super::production_recovery::JOURNAL_FILE)).unwrap();
    assert_eq!(serde_json::to_value(&imported).unwrap(),expected,"only declared quality fields and active run metadata may change");
    let startup:super::production_loop::ProductionOptions=serde_json::from_slice(&std::fs::read(&report.startup_options).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(startup).unwrap(),imported.recorded_options);
    for member in &before.files {assert_eq!(checksum(&source.join(&member.file)).unwrap(),member.sha256);}
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),report.source_manifest_sha256);
    eprintln!("{}",serde_json::to_string(&report).unwrap());
}

