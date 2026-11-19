//! Offline, immutable-source checkpoint conversion and fresh-optimizer weight averaging.
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};
use burn::{module::ParamId, store::{ModuleSnapshot, bridge, burn_pack::{Reader, Scalar, Tensor, Writer}}, tensor::{Bytes, DType, TensorData}};
use serde_json::{Value, json};
use crate::config::RelationExtractorConfig;
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, ablation_switches, checksum};
use super::dataset_label_conversion::{TemporaryBundle, closed_bundle, invalid, io, read_json, write_json};
use super::production_checkpoint::{OPTIMIZER_FILE, RESUME_FILE, production_optimizer, publish_new_bundle, read_resume};
mod capacity;
pub use capacity::CAPACITY_FILE;

pub const MIGRATION_FILE: &str = "gaussian_diffusion_migration.json";
pub const SOURCE_INVENTORY_FILE: &str = "gaussian_diffusion_source_inventory.json";
pub const TARGET_INVENTORY_FILE: &str = "gaussian_diffusion_target_inventory.json";
pub const SOURCE_COMMIT: &str = "e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d";
pub const AVERAGE_FILE: &str = "weight_average.json";
const SOURCE_MODEL: &str = "multilingual_semantic_relation_soft_diffusion_z16_v9";
const SOURCE_OBJECTIVE: &str = "document_corrupted_gold_detached_prefix_denoising_v5";
const SOURCE_RNG: &str = "document_occurrence_step_slot_sample_corruption_depth_v3";
const SOURCE_STATE: &str = "revisable_legal_pair_centered_soft_fields_v4";
const SOURCE_SELECTION: &str = "gpu_circuit_final_event_empty_log_odds_v5";
const EMPTY_DEPTH: &str = "denoiser.empty_depth_bias";
const BIAS: &str = "denoiser.step_bias";
/// Parameters the current model no longer has: the learned evidence strength (replaced by the
/// exact Gaussian factor) and the learned confidence gate (replaced by the known noise level).
pub(crate) const RETIRED: [&str;4] = ["denoiser.soft_fields.strength","denoiser.soft_fields.scale",
    "denoiser.soft_fields.slope","denoiser.soft_fields.threshold"];
/// Self-conditioning projections the current model adds, zero-initialised (design §7).
pub(crate) const SELF_CONDITIONING: [&str;3] = ["denoiser.previous_relation.weight",
    "denoiser.previous_subject.weight","denoiser.previous_object.weight"];
const MIGRATION_FORMAT: &str = "dre-gaussian-soft-diffusion-migration-2";
const AVERAGE_FORMAT: &str = "dre-weight-average-1";
const OPTIMIZER_TREATMENT: &str = "retained_neural_ids_payloads_clocks_zero_fresh_time_adam_removed_intrinsic_adam";
const INTRINSIC_PATHS: [(&str,&str);2] = [
    ("denoiser.joint_circuit.initial_logits","denoiser.joint_circuit.initial_log_weights"),
    ("denoiser.joint_circuit.transition_logits","denoiser.joint_circuit.transition_log_weights"),
];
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

/// The old coordinates are logits, not log probabilities. Preserve their normalized
/// law and ParamId deliberately; their serialized PC payload is not byte-identical.
fn intrinsic_log_weights(tensor:&Tensor,name:&str)->Result<Tensor,BundleError> {
    let mut values=bridge::to_data(tensor).map_err(weights_error)?.iter::<f64>().collect::<Vec<_>>();
    let width=*tensor.shape.last().ok_or_else(||invalid("intrinsic tensor lacks a probability row"))?;
    if width==0 || values.is_empty() || !values.len().is_multiple_of(width) || values.iter().any(|value|!value.is_finite()) {
        return Err(invalid(format!("invalid intrinsic logits: {}",tensor.name)));
    }
    for row in values.chunks_mut(width) {
        let maximum=row.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        let log_sum=row.iter().map(|value|(*value-maximum).exp()).sum::<f64>().ln();
        for value in row { *value=(*value-maximum)-log_sum; }
    }
    Ok(bridge::from_data(TensorData::new(values,tensor.shape.to_vec()).convert_dtype(tensor.dtype),
        name.into(),tensor.param_id))
}

struct ConvertedModel {
    tensors: Vec<Tensor>,
    removed: BTreeSet<u64>,
    intrinsic: BTreeSet<u64>,
    initialized: Vec<Tensor>,
}
fn migrate_model(tensors: &[Tensor], hidden: usize, expected:&[Tensor]) -> Result<ConvertedModel, BundleError> {
    let parameters=parameter_map(tensors)?;
    let depth=tensors.iter().find(|tensor|tensor.name==EMPTY_DEPTH)
        .ok_or_else(||invalid("native v9 source lacks EMPTY-depth parameter"))?;
    if !shape_is(depth,&[4]) || depth.param_id.is_none() { return Err(invalid("invalid native v9 EMPTY-depth parameter")); }
    let bias=tensors.iter().find(|tensor|tensor.name==BIAS)
        .ok_or_else(||invalid("native v9 source lacks constant query bias"))?;
    if !shape_is(bias,&[hidden]) || bias.param_id.is_none() { return Err(invalid("invalid native v9 constant query bias")); }
    if tensors.iter().any(|tensor|tensor.name.starts_with("denoiser.time_input.")
        || tensor.name.starts_with("denoiser.time_output.") || tensor.name=="denoiser.inactive_endpoint") {
        return Err(invalid("source already contains Gaussian time or inactive-endpoint parameters"));
    }
    // The learned evidence strength and confidence gate are replaced by the exact Gaussian factor
    // and the known noise level (design §7).
    let mut removed=BTreeSet::from([depth.param_id.unwrap()]);
    for name in RETIRED {
        let tensor=tensors.iter().find(|tensor|tensor.name==name)
            .ok_or_else(||invalid(format!("native v9 source lacks family tensor {name}")))?;
        if !shape_is(tensor,&[3]) || tensor.param_id.is_none() { return Err(invalid(format!("invalid native v9 family tensor {name}"))); }
        removed.insert(tensor.param_id.unwrap());
    }
    let mut intrinsic=BTreeSet::new();
    for (old,new) in INTRINSIC_PATHS {
        let parameter=tensors.iter().find(|tensor|tensor.name==old)
            .ok_or_else(||invalid(format!("native model inventory lacks intrinsic parameter {old}")))?;
        let native=expected.iter().find(|tensor|tensor.name==new)
            .ok_or_else(||invalid(format!("native model inventory lacks expected intrinsic parameter {new}")))?;
        if parameter.param_id.is_none() || parameter.shape!=native.shape || parameter.dtype!=native.dtype {
            return Err(invalid(format!("native model inventory differs for intrinsic parameter {old}")));
        }
        intrinsic.insert(parameter.param_id.unwrap());
    }
    let mut output=Vec::with_capacity(tensors.len()+4);
    for tensor in tensors {
        if tensor.param_id.is_some_and(|id|removed.contains(&id)) { continue; }
        output.push(if let Some((_,name))=INTRINSIC_PATHS.iter().find(|(old,_)|*old==tensor.name) {
            intrinsic_log_weights(tensor,name)?
        } else { tensor.clone() });
    }
    // Use the same ordinary LinearConfig initializer as the denoiser, on the offline
    // conversion device. All production diffusion operations remain device operations.
    let device=burn::prelude::Device::ndarray();
    let mut used: BTreeSet<_>=parameters.keys().copied().collect();
    let mut initialized=Vec::with_capacity(8);
    for (name,input,output) in [("time_input",15,64),("time_output",64,2*hidden)] {
        let layer=burn::nn::LinearConfig::new(input,output).init(&device);
        let mut add=|suffix:&str,data:TensorData| {
            let id=loop { let id=ParamId::new().val(); if used.insert(id) { break id; } };
            initialized.push(bridge::from_data(data.convert_dtype(bias.dtype),
                format!("denoiser.{name}.{suffix}"),Some(id)));
        };
        add("weight",layer.weight.val().into_data());
        add("bias",layer.bias.expect("default linear bias").val().into_data());
    }
    let inactive=burn::nn::Initializer::Normal {mean:0.0,std:0.02}.init::<2,_>([4,hidden],&device);
    let id=loop {let id=ParamId::new().val();if used.insert(id) {break id;}};
    initialized.push(bridge::from_data(inactive.val().into_data().convert_dtype(bias.dtype),
        "denoiser.inactive_endpoint".into(),Some(id)));
    for name in SELF_CONDITIONING {
        let id=loop {let id=ParamId::new().val();if used.insert(id) {break id;}};
        initialized.push(bridge::from_data(TensorData::new(vec![0.0_f32;hidden*hidden],[hidden,hidden]).convert_dtype(bias.dtype),
            name.into(),Some(id)));
    }
    output.extend(initialized.iter().cloned());
    let actual:BTreeMap<_,_>=output.iter().map(|tensor|(tensor.name.as_str(),tensor)).collect();
    if actual.len()!=expected.len() {
        return Err(invalid(format!("native model inventory has {} tensors, expected {}",actual.len(),expected.len())));
    }
    for native in expected {
        let tensor=actual.get(native.name.as_str()).ok_or_else(||invalid(format!("native model inventory is missing {}",native.name)))?;
        if tensor.shape!=native.shape || tensor.dtype!=native.dtype || tensor.param_id.is_some()!=native.param_id.is_some() {
            return Err(invalid(format!("native model inventory differs for {}: expected {:?} {:?} parameter={}, found {:?} {:?} parameter={}",
                native.name,native.shape,native.dtype,native.param_id.is_some(),tensor.shape,tensor.dtype,tensor.param_id.is_some())));
        }
    }
    Ok(ConvertedModel {tensors:output,removed,intrinsic,initialized})
}

// Never round-trip old moments through a live optimizer: unused/partial inventories
// must be distinguished before a backend can silently discard malformed state.
fn migrate_optimizer(source:&Path,target:&Path,old:&[Tensor],converted:&ConvertedModel) -> Result<(),BundleError> {
    let reader=Reader::from_file_exact(source).map_err(weights_error)?;
    let metadata=reader.metadata().clone();
    let scalars=reader.scalars().clone();
    let tensors=reader.into_tensors().map_err(weights_error)?;
    super::checkpoint_bundle::validate_optimizer_inventory(old,&tensors,&metadata,&scalars)?;
    let maximum_ids:BTreeSet<_>=tensors.iter()
        .filter(|tensor|tensor.name.ends_with(".momentum.max_moment_2"))
        .map(|tensor|tensor.param_id.expect("validated moment ID")).collect();
    let maximum=!maximum_ids.is_empty();
    if maximum {
        for parameter in old {
            let Some(id)=parameter.param_id else {continue;};
            if metadata.contains_key(&id.to_string()) && !maximum_ids.contains(&id) {
                return Err(invalid(format!("incomplete maximum Adam moment for {} ({id})",parameter.name)));
            }
        }
    }
    // A migration is not allowed to turn missing trained state into a fresh optimizer.
    // Never-trained parameters must already have explicit, checksummed zero moments/time.
    let mut zero_clocks=BTreeSet::new();
    for parameter in old {
        let Some(id)=parameter.param_id else {continue;};
        if converted.removed.contains(&id) || converted.intrinsic.contains(&id) {continue;}
        if !metadata.contains_key(&id.to_string()) {
            return Err(invalid(format!("migration requires complete serialized Adam state for {} ({id}); missing state needs an explicit proved-zero source amendment, never an inferred default",parameter.name)));
        }
        if usize::try_from(scalars[&format!("{id}.momentum.time")]).map_err(invalid)?==0 {
            zero_clocks.insert(id);
        }
    }
    for moment in &tensors {
        let id=moment.param_id.expect("validated moment ID");
        if zero_clocks.contains(&id) && bridge::to_data(moment).map_err(weights_error)?.iter::<f64>().any(|value|value!=0.0) {
            return Err(invalid(format!("zero-clock Adam state has nonzero moments for {}",metadata[&id.to_string()])));
        }
    }
    let mut output=Vec::with_capacity(tensors.len()+converted.initialized.len()*if maximum {3} else {2});
    for tensor in tensors {
        let id=tensor.param_id.expect("validated moment ID");
        if converted.removed.contains(&id) || converted.intrinsic.contains(&id) { continue; }
        output.push(tensor);
    }
    let mut metadata:BTreeMap<_,_>=metadata.into_iter().filter(|(key,_)|
        !key.parse::<u64>().map(|id|converted.removed.contains(&id)||converted.intrinsic.contains(&id)).expect("validated path ID")).collect();
    let mut scalars:BTreeMap<_,_>=scalars.into_iter().filter(|(key,_)|
        !key.split_once('.').expect("validated scalar").0.parse::<u64>()
            .map(|id|converted.removed.contains(&id)||converted.intrinsic.contains(&id)).expect("validated scalar ID")).collect();
    for parameter in &converted.initialized {
        let id=parameter.param_id.expect("new parameter ID");
        metadata.insert(id.to_string(),parameter.name.clone());
        scalars.insert(format!("{id}.__rank"),Scalar::from(parameter.shape.len()));
        scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
        for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
            if field=="momentum.max_moment_2" && !maximum { continue; }
            let shape=parameter.shape.to_vec();
            output.push(bridge::from_data(TensorData::new(vec![0.0_f32;shape.iter().product()],shape)
                .convert_dtype(parameter.dtype),format!("{id}.{field}"),Some(id)));
        }
    }
    super::checkpoint_bundle::validate_native_optimizer_inventory(&converted.tensors,&output,&metadata,&scalars)?;
    write_pack(target,output,metadata,scalars)
}

fn source_config(mut value:Value,manifest:&BundleManifest) -> Result<RelationExtractorConfig,BundleError> {
    if value["model"]!=SOURCE_MODEL || value["learned_output_policy"]!=crate::config::LEARNED_OUTPUT_POLICY
        || value["train"]["joint_weighting_policy"]!=SOURCE_OBJECTIVE
        || value["train"]["proposal_rng_policy"]!=SOURCE_RNG
        || value["train"].get("circuit_optimizer_policy").is_some()
        || manifest.phase!=2 || manifest.relation_prior!="uniform" {
        return Err(invalid("Gaussian migration requires pinned native v9 with unchanged encoder geometry; native v8 needs a separate explicit capacity conversion"));
    }
    let mut expected:BTreeMap<String,String>=BTreeMap::from([
        ("model".into(),SOURCE_MODEL.into()),
        ("learned_output_policy".into(),crate::config::LEARNED_OUTPUT_POLICY.into()),
        ("circuit_policy".into(),crate::config::CIRCUIT_POLICY.into()),
        ("local_attention_policy".into(),crate::config::LOCAL_ATTENTION_POLICY.into()),
        ("local_attention_radius".into(),dre_attention::LOCAL_ATTENTION_RADIUS.to_string()),
        ("triplet_denoiser".into(),value["denoiser"].to_string()),
        ("query_policy".into(),"max_256_ceil_tokens_over_2_next_power_of_two_v1".into()),
        ("refinement_steps".into(),"4".into()),("feedback_policy".into(),SOURCE_STATE.into()),
        ("candidate_selection_policy".into(),SOURCE_SELECTION.into()),
        ("joint_samples".into(),"40".into()),("document_states".into(),"16".into()),
    ]);
    for key in ["schema_policy","output_schemas","default_output_schema"] { expected.insert(key.into(),value[key].to_string()); }
    for key in ["sampling_seed","joint_weighting_policy","proposal_rng_policy"] { expected.insert(key.into(),value["train"][key].to_string()); }
    for (key,expected) in expected {
        let matches=if key=="triplet_denoiser" {
            manifest.ablation_switches.get(&key).and_then(|text|serde_json::from_str::<Value>(text).ok()).as_ref()==Some(&value["denoiser"])
        } else { manifest.ablation_switches.get(&key)==Some(&expected) };
        if !matches { return Err(invalid(format!("source manifest/config identity differs: {key}"))); }
    }
    value["model"]=json!(crate::config::TRIPLET_MODEL);
    value["train"]["joint_weighting_policy"]=json!(crate::config::JOINT_WEIGHTING_POLICY);
    value["train"]["proposal_rng_policy"]=json!(crate::config::PROPOSAL_RNG_POLICY);
    value["train"]["circuit_optimizer_policy"]=json!(crate::config::CIRCUIT_OPTIMIZER_POLICY);
    for key in ["pointer_loss_weight","empty_loss_weight"] {
        if let Some(weight)=value["train"].as_object_mut().expect("validated training config").remove(key) {
            if weight.as_f64()!=Some(1.0) {return Err(invalid(format!("cannot retire non-unit {key}")));}
        }
    }
    for (key,policy) in [("state_policy",crate::config::STATE_POLICY),("forward_policy",crate::config::FORWARD_POLICY),
        ("reverse_policy",crate::config::REVERSE_POLICY),("time_policy",crate::config::TIME_POLICY),
        ("completion_policy",crate::config::COMPLETION_POLICY),("candidate_selection_policy",crate::config::CANDIDATE_SELECTION_POLICY),
        ("report_policy",crate::config::REPORT_POLICY)] {
        if value.get(key).is_some() { return Err(invalid(format!("native v9 source already declares {key}"))); }
        value[key]=json!(policy);
    }
    RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)
}

fn migrate_resume(mut value:Value) -> Result<Value,BundleError> {
    serde_json::from_value::<super::production_loop::ProductionOptions>(value["recorded_options"].clone())
        .map_err(|error|invalid(format!("recorded runtime options: {error}")))?;
    if value["selection_score_identity"]!=json!(crate::config::SELECTION_POLICY) {
        value["best_f1"]=Value::Null;
        value["latest_f1"]=Value::Null;
        value["selection_score_identity"]=json!(crate::config::SELECTION_POLICY);
    }
    serde_json::from_value::<super::production_checkpoint::ResumeState>(value.clone())
        .map_err(invalid)?.validate().map_err(invalid)?;
    Ok(value)
}

fn tensor_inventory(tensors:&[Tensor]) -> Result<Vec<Value>,BundleError> {
    tensors.iter().map(|tensor| {
        let bytes=tensor.to_bytes().map_err(weights_error)?;
        Ok(json!({"name":tensor.name,"parameter_id":tensor.param_id,"dtype":format!("{:?}",tensor.dtype),
            "shape":tensor.shape,"payload_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes))}))
    }).collect()
}
fn optimizer_inventory(path:&Path) -> Result<Value,BundleError> {
    let reader=Reader::from_file_exact(path).map_err(weights_error)?;
    let paths=reader.metadata().clone();
    let scalars=reader.scalars().iter().map(|(key,value)|
        Ok((key.clone(),usize::try_from(*value).map_err(invalid)?))).collect::<Result<BTreeMap<_,_>,BundleError>>()?;
    let tensors=reader.into_tensors().map_err(weights_error)?;
    Ok(json!({"paths":paths,"scalars":scalars,"tensors":tensor_inventory(&tensors)?}))
}

/// Warm-start the new process from one explicitly pinned, immutable complete native bundle.
/// No old diffusion execution path, averaged-source exception, or implicit conversion exists.
pub fn migrate_soft_diffusion(source:&Path,target:&Path,source_commit:&str) -> Result<BundleManifest,BundleError> {
    if source_commit!=SOURCE_COMMIT { return Err(invalid("source commit must be the complete e5afc725 native v9 pin")); }
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    if original.files.iter().any(|file|[MIGRATION_FILE,SOURCE_INVENTORY_FILE,TARGET_INVENTORY_FILE].contains(&file.file.as_str())) {
        return Err(invalid("source already contains a Gaussian migration"));
    }
    let config=source_config(read_json(&source.join(CONFIG_FILE))?,&original)?;
    super::checkpoint_bundle::load_bundle_tokenizer(source,&config,&original)?;
    let resume=super::checkpoint_bundle::verified_training_resume(source,&original)?;
    if resume.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder) {
        return Err(invalid("source runtime/model encoder-freeze configuration differs"));
    }
    let source_resume=read_json(&source.join(RESUME_FILE))?;
    let next_resume=migrate_resume(source_resume.clone())?;
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
    let old=reader.into_tensors().map_err(weights_error)?;
    let converted={
        let expected=config.init(&burn::prelude::Device::ndarray()).map_err(|error|BundleError::Config(error.to_string()))?
            .collect(None,None,false);
        migrate_model(&old,config.denoiser.hidden,&expected)?
    };
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE])?;
    migrate_optimizer(&source.join(OPTIMIZER_FILE),&temporary.0.join(OPTIMIZER_FILE),&old,&converted)?;
    let target_model_inventory=tensor_inventory(&converted.tensors)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),converted.tensors,metadata,scalars)?;
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;
    write_json(&temporary.0.join(RESUME_FILE),&next_resume)?;
    super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    write_json(&temporary.0.join(SOURCE_INVENTORY_FILE),&json!({
        "caller_attested_source_commit":source_commit,"manifest_sha256":source_hash,"files":original.files,
        "model":tensor_inventory(&old)?,"optimizer":optimizer_inventory(&source.join(OPTIMIZER_FILE))?,
        "resume":source_resume
    }))?;
    write_json(&temporary.0.join(TARGET_INVENTORY_FILE),&json!({
        "model":target_model_inventory,
        "optimizer":optimizer_inventory(&temporary.0.join(OPTIMIZER_FILE))?,"resume":next_resume
    }))?;
    write_json(&temporary.0.join(MIGRATION_FILE),&json!({
        "format":MIGRATION_FORMAT,"caller_attested_source_commit":source_commit,"source_manifest_sha256":source_hash,
        "source_code_provenance":"caller attestation; converter verifies bundle hashes and native inventory, not source-code origin",
        "source_files":original.files,"source_model":SOURCE_MODEL,"target_model":crate::config::TRIPLET_MODEL,
        "source_inventory":SOURCE_INVENTORY_FILE,"target_inventory":TARGET_INVENTORY_FILE,
        "optimizer_treatment":OPTIMIZER_TREATMENT,"optimizer_steps":original.optimizer_steps,
        "intrinsic_optimizer":crate::config::CIRCUIT_OPTIMIZER_POLICY,
        "intrinsic_transform":{"paths":INTRINSIC_PATHS,"operation":"f64 stable row log-softmax, rounded to source dtype",
            "parameter_ids":"retained","represented_intrinsic_law":"preserved within source dtype rounding",
            "pc_payload_byte_identity":false,"adam_state":"all moments, maximum moments, ranks, paths and local clocks removed",
            "fresh_momentum_state":false},
        "retained_parameters":old.iter().filter(|tensor|tensor.param_id.is_none_or(|id|!converted.removed.contains(&id)&&!converted.intrinsic.contains(&id)))
            .map(|tensor|tensor.name.as_str()).collect::<Vec<_>>(),
        "removed_parameters":old.iter().filter(|tensor|tensor.param_id.is_some_and(|id|converted.removed.contains(&id)))
            .map(|tensor|json!({"name":tensor.name,"parameter_id":tensor.param_id})).collect::<Vec<_>>(),
        "removed_reason":"the learned evidence strength is replaced by the exact Gaussian observation factor and the learned confidence gate by the known noise level (K-j)/K",
        "functional_parity":"not asserted; Gaussian process, time/endpoint inputs, state evidence and query gate intentionally differ",
        "initialized_parameters":tensor_inventory(&converted.initialized)?,
        "new_initialization":"ordinary burn LinearConfig initializer for time MLP; inactive_endpoint[4,H] Normal(0,0.02); self-conditioning projections zero",
        "new_adam_moments":0,"new_adam_local_time":0,
        "resume_changed_fields":(["best_f1","latest_f1","selection_score_identity"].into_iter()
            .filter(|key|source_resume[*key]!=next_resume[*key]).collect::<Vec<_>>()),
        "previous_selection":{"best_f1":source_resume["best_f1"],"latest_f1":source_resume["latest_f1"],
            "selection_score_identity":source_resume["selection_score_identity"]},
        "config_changed_fields":["model","state_policy","forward_policy","reverse_policy","time_policy",
            "completion_policy","candidate_selection_policy","report_policy","train.joint_weighting_policy","train.proposal_rng_policy","train.circuit_optimizer_policy"],
        "target_mechanism":ablation_switches(&config),
        "continuation":"warm start under new objective, not bitwise old-objective continuation; new best selection",
        "preserved_progress":"all loader/packing/recovery/RNG/consumed-token/elapsed/LR schedule/indefinite-run values"
    }))?;
    let mut manifest=original.clone();
    for key in ["feedback_policy","refinement_steps","joint_samples"] { manifest.ablation_switches.remove(key); }
    manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("selection_metric".into(),crate::config::SELECTION_POLICY.into());
    manifest.ablation_switches.insert("gaussian_diffusion_migration".into(),MIGRATION_FORMAT.into());
    manifest.ablation_switches.insert("optimizer_treatment".into(),OPTIMIZER_TREATMENT.into());
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE,
        MIGRATION_FILE,SOURCE_INVENTORY_FILE,TARGET_INVENTORY_FILE,super::production_checkpoint::OPTIMIZER_INVENTORY_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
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
        let resume=super::checkpoint_bundle::verified_training_resume(path,manifest)?;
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
        let intrinsic=super::checkpoint_bundle::is_intrinsic_parameter(&tensor.name);
        tensors.push(Tensor::deferred(tensor.name.clone(),dtype,shape.clone(),tensor.param_id,tensor.byte_len(),move || {
            let mut values=bridge::to_data(&sources[0])?.iter::<f64>().collect::<Vec<_>>();
            for source in &sources[1..] {
                for (sum,value) in values.iter_mut().zip(bridge::to_data(source)?.iter::<f64>()) {
                    if intrinsic {
                        let maximum=(*sum).max(value);
                        *sum=maximum+((*sum-maximum).exp()+(value-maximum).exp()).ln();
                    } else { *sum+=value; }
                }
            }
            let divisor=if intrinsic {(sources.len() as f64).ln()}else{sources.len() as f64};
            for value in &mut values {
                if intrinsic { *value-=divisor; } else { *value/=divisor; }
                if !value.is_finite() { return Err(burn::store::burn_pack::Error::ValidationError("nonfinite mean".into())); }
            }
            if intrinsic {
                let width=*shape.last().expect("validated intrinsic probability rows");
                for row in values.chunks_mut(width) {
                    let maximum=row.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                    let normalizer=row.iter().map(|value|(*value-maximum).exp()).sum::<f64>().ln();
                    for value in row { *value=(*value-maximum)-normalizer; }
                }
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
    copy_members(&inputs[newest],&temporary.0,&manifests[newest],&[WEIGHTS_FILE,OPTIMIZER_FILE,AVERAGE_FILE,
        super::production_checkpoint::OPTIMIZER_INVENTORY_FILE])?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    production_optimizer(&configs[newest].train.optimizer).save(temporary.0.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report=json!({"format":AVERAGE_FORMAT,"inputs":inputs,"source_manifest_sha256":hashes,
        "source_files":manifests.iter().map(|m| &m.files).collect::<Vec<_>>(),
        "output":output,"newest":inputs[newest],"steps":manifests.iter().map(|m| m.optimizer_steps).collect::<Vec<_>>(),
        "tensors":reference.len(),"float_parameters":float_parameters,"float_elements":float_elements,
        "accumulation":"f64; neural coordinate mean, intrinsic probability mean stored as normalized log weights; rounded to source dtype",
        "intrinsic_circuit_optimizer":crate::config::CIRCUIT_OPTIMIZER_POLICY,"optimizer_treatment":"fresh_optimizer_initialization",
        "cursor_rng_schedule":"copied unchanged from newest as initialization policy, not exact Adam resume","resume_changed_fields":[]});
    write_json(&temporary.0.join(AVERAGE_FILE),&report)?;
    let mut manifest=manifests[newest].clone();
    manifest.ablation_switches.insert("weight_average".into(),AVERAGE_FORMAT.into());
    manifest.ablation_switches.insert("optimizer_treatment".into(),"fresh_optimizer_initialization".into());
    update_files(&temporary.0,&mut manifest,&[WEIGHTS_FILE,OPTIMIZER_FILE,AVERAGE_FILE,
        super::production_checkpoint::OPTIMIZER_INVENTORY_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    for ((path,original),hash) in inputs.iter().zip(&manifests).zip(&hashes) { unchanged(path,original,hash)?; }
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,output)?;
    Ok(report)
}

pub const EXACT_SELF_CONDITIONING_FILE: &str = "exact_self_conditioning_conversion.json";
const EXACT_SELF_CONDITIONING_FORMAT: &str = "dre-exact-evidence-known-gate-self-conditioning-1";

/// Copy a stopped native bundle in its stored pre-count form (as H043 start-7992: no count network,
/// learned evidence strength and confidence gate, the half direct/own objective and the slot
/// log-odds selection) to a new directory in the current model, the one conversion path: add the
/// count network at H047's feature-free count law (design §23; hidden weights keyed by the resume
/// RNG seed), drop the learned evidence strength and the learned confidence gate with their Adam
/// state (the exact Gaussian observation factor and the known noise level replace them, §7), add
/// the zero-initialised self-conditioning projections with zero Adam state and a zero local clock,
/// and set the objective and readout identities with the readout's threshold and trajectory count
/// (§24.3). Every other weight, moment, local clock, resume value and member is copied
/// byte-for-byte; the source is unchanged. The output must load strictly.
pub fn convert_to_current(source:&Path,target:&Path)->Result<Value,BundleError> {
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    for member in [EXACT_SELF_CONDITIONING_FILE,super::count_network::COUNT_NETWORK_FILE,"completion_prior.json"] {
        if original.files.iter().any(|file|file.file==member) { return Err(invalid(format!("source is not in the stored pre-count form: it has {member}"))); }
    }
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=crate::config::PREVIOUS_TRIPLET_MODEL { return Err(invalid(format!("source model is not {}",crate::config::PREVIOUS_TRIPLET_MODEL))); }
    let source_objective=value["train"]["joint_weighting_policy"].clone();
    let source_selection=value["candidate_selection_policy"].as_str().map(str::to_owned);
    value["model"]=json!(crate::config::TRIPLET_MODEL);
    value["train"]["joint_weighting_policy"]=json!(crate::config::JOINT_WEIGHTING_POLICY);
    value["candidate_selection_policy"]=json!(crate::config::CANDIDATE_SELECTION_POLICY);
    let readout=crate::config::GuidanceConfig::new();
    let guidance=value["guidance"].as_object_mut().ok_or_else(||invalid("source config has no guidance section"))?;
    let removed_offset=guidance.remove("emit_log_odds_offset");
    for key in ["inclusion_threshold","readout_trajectories"] {
        if guidance.contains_key(key) { return Err(invalid(format!("source config already declares guidance.{key}"))); }
    }
    guidance.insert("inclusion_threshold".into(),json!(readout.inclusion_threshold));
    guidance.insert("readout_trajectories".into(),json!(readout.readout_trajectories));
    let config=RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    for (key,expected) in ablation_switches(&config) {
        let expected=match key.as_str() {
            "model"=>crate::config::PREVIOUS_TRIPLET_MODEL.into(),
            "joint_weighting_policy"=>source_objective.to_string(),
            "candidate_selection_policy"=>source_selection.clone().ok_or_else(||invalid("source config has no candidate selection policy"))?,
            _=>expected,
        };
        if original.ablation_switches.get(&key)!=Some(&expected) { return Err(invalid(format!("source manifest/config policy differs: {key}"))); }
    }
    let resume=super::checkpoint_bundle::verified_training_resume(source,&original)?;
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let old=reader.into_tensors().map_err(weights_error)?;
    let parameters=parameter_map(&old)?;
    let mut removed=BTreeMap::new();
    for name in RETIRED {
        let tensor=old.iter().find(|tensor|tensor.name==name).ok_or_else(||invalid(format!("source has no {name}")))?;
        let id=tensor.param_id.filter(|_|shape_is(tensor,&[2])).ok_or_else(||invalid(format!("invalid family {name}")))?;
        removed.insert(id,(name,bridge::to_data(tensor).map_err(weights_error)?.iter::<f64>().collect::<Vec<_>>()));
    }
    let expected=config.init(&burn::prelude::Device::ndarray()).map_err(|error|BundleError::Config(error.to_string()))?
        .collect(None,None,false);
    let mut tensors=old.iter().filter(|tensor|!RETIRED.contains(&tensor.name.as_str())).cloned().collect::<Vec<_>>();
    if tensors.iter().any(|tensor|SELF_CONDITIONING.contains(&tensor.name.as_str())) { return Err(invalid("source already has self-conditioning projections")); }
    let mut used:BTreeSet<_>=parameters.keys().copied().collect();
    let mut added=Vec::with_capacity(SELF_CONDITIONING.len());
    for name in SELF_CONDITIONING {
        let native=expected.iter().find(|tensor|tensor.name==name).ok_or_else(||invalid(format!("current model lacks {name}")))?;
        let id=loop {let id=ParamId::new().val();if used.insert(id) {break id;}};
        let zero=TensorData::new(vec![0.0_f32;native.shape.iter().product()],native.shape.to_vec()).convert_dtype(native.dtype);
        added.push(bridge::from_data(zero,name.into(),Some(id)));
    }
    tensors.extend(added.iter().cloned());
    if tensors.len()!=expected.len() { return Err(invalid(format!("converted inventory has {} tensors, the current model {}",tensors.len(),expected.len()))); }
    for native in &expected {
        let tensor=tensors.iter().find(|tensor|tensor.name==native.name).ok_or_else(||invalid(format!("converted inventory lacks {}",native.name)))?;
        if tensor.shape!=native.shape || tensor.dtype!=native.dtype || tensor.param_id.is_some()!=native.param_id.is_some() {
            return Err(invalid(format!("converted inventory differs from the current model for {}",native.name)));
        }
    }
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (paths,moment_scalars)=(optimizer.metadata().clone(),optimizer.scalars().clone());
    let moments=optimizer.into_tensors().map_err(weights_error)?;
    super::checkpoint_bundle::validate_optimizer_inventory(&old,&moments,&paths,&moment_scalars)?;
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    let retired=|id:u64|removed.contains_key(&id);
    let clocks=removed.keys().map(|id|moment_scalars.get(&format!("{id}.momentum.time")).map(|value|usize::try_from(*value).map_err(invalid)).transpose())
        .collect::<Result<Vec<_>,_>>()?;
    let mut moments=moments.into_iter().filter(|moment|!moment.param_id.is_some_and(retired)).collect::<Vec<_>>();
    let mut paths=paths.into_iter().filter(|(path,_)|!path.parse::<u64>().is_ok_and(retired)).collect::<BTreeMap<_,_>>();
    let mut moment_scalars=moment_scalars.into_iter().filter(|(name,_)|!name.split_once('.').is_some_and(|(prefix,_)|prefix.parse::<u64>().is_ok_and(retired)))
        .collect::<BTreeMap<_,_>>();
    for parameter in &added {
        let id=parameter.param_id.expect("new parameter ID");
        paths.insert(id.to_string(),parameter.name.clone());
        moment_scalars.insert(format!("{id}.__rank"),Scalar::from(parameter.shape.len()));
        moment_scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
        for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
            if field=="momentum.max_moment_2" && !maximum { continue; }
            let shape=parameter.shape.to_vec();
            moments.push(bridge::from_data(TensorData::new(vec![0.0_f32;shape.iter().product()],shape)
                .convert_dtype(parameter.dtype),format!("{id}.{field}"),Some(id)));
        }
    }
    super::checkpoint_bundle::validate_native_optimizer_inventory(&tensors,&moments,&paths,&moment_scalars)?;
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,super::production_checkpoint::OPTIMIZER_INVENTORY_FILE])?;
    let mut network=super::count_network::CountNetwork::initial(super::count_network::feature_width(&config),
        dre_relations::triplet_head::DOCUMENT_STATES,resume.rng_seed);
    network.provenance=json!({"initialization":network.provenance,"source_manifest_sha256":source_hash,"source_optimizer_steps":original.optimizer_steps});
    network.validate().map_err(invalid)?;network.write(&temporary.0).map_err(invalid)?;
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    write_pack(&temporary.0.join(OPTIMIZER_FILE),moments,paths,moment_scalars)?;
    super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report=json!({"format":EXACT_SELF_CONDITIONING_FORMAT,"source_manifest_sha256":source_hash,"source_files":original.files,
        "optimizer_steps":original.optimizer_steps,"resume_next_step":resume.next_step,
        "removed_parameters":removed.iter().zip(&clocks).map(|((id,(name,raw)),clock)|
            json!({"name":name,"parameter_id":id,"raw_relation_endpoint":raw,"adam_local_time":clock})).collect::<Vec<_>>(),
        "added_parameters":tensor_inventory(&added)?,"added_adam":"zero moments, zero local clock",
        "count_network":{"initialization":network.provenance,"input_width":network.input_width,"roots":network.roots},
        "objective":{"source":source_objective,"target":crate::config::JOINT_WEIGHTING_POLICY},
        "candidate_selection":{"source":source_selection,"target":crate::config::CANDIDATE_SELECTION_POLICY,"removed_emit_log_odds_offset":removed_offset,
            "inclusion_threshold":readout.inclusion_threshold,"readout_trajectories":readout.readout_trajectories,
            "readout_values_source":"current config defaults (design §24.3): 0.5 is the Bayes decision for per-fact 0/1 loss, 4 trajectories chosen from cost; neither is a measured optimum"},
        "replacement":"state evidence: exact Gaussian factor, relation log Z_R - max log Z_R, positive-branch endpoints log Z_f(v) - log Z_f(inactive); query gate: (K-j)/K; previous call's marginals through zero-initialised projections; readout: inclusion probability averaged over reverse trajectories",
        "preservation":"every other weight, Adam moment, local clock, resume value and bundle member copied unchanged; source unchanged",
        "functional_parity":"not asserted: the circuit evidence changes from a learned tilt of a few tenths of a nat to the exact likelihood and the query gate from a learned confidence gate to the noise level"});
    write_json(&temporary.0.join(EXACT_SELF_CONDITIONING_FILE),&report)?;
    let mut manifest=original.clone();
    manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("exact_self_conditioning_conversion".into(),EXACT_SELF_CONDITIONING_FORMAT.into());
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,super::production_checkpoint::OPTIMIZER_INVENTORY_FILE,
        super::count_network::COUNT_NETWORK_FILE,EXACT_SELF_CONDITIONING_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(report)
}

#[cfg(test)]
#[path = "checkpoint_conversion_tests.rs"]
pub(crate) mod tests;
