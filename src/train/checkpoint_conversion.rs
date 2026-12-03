//! Offline, immutable-source checkpoint conversion and fresh-optimizer weight averaging.
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};
use burn::{module::ParamId, store::{ModuleSnapshot, bridge, burn_pack::{Reader, Scalar, Tensor, Writer}}, tensor::{DType, TensorData}};
use serde_json::{Value, json};
use crate::config::RelationExtractorConfig;
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, ablation_switches, checksum};
use super::dataset_label_conversion::{TemporaryBundle, closed_bundle, invalid, io, read_json, write_json};
use super::production_checkpoint::{OPTIMIZER_FILE, publish_new_bundle, read_resume};
use super::production_loop::production_optimizer;

pub const AVERAGE_FILE: &str = "weight_average.json";
/// Model id of the stored form `convert_to_faithful` reads: the soft-masked head with 16
/// document roots, the count node and the count network (soft-mask-b, model v13).
pub(crate) const STORED_MODEL: &str = "multilingual_semantic_relation_soft_masked_diffusion_z16_v13";
/// The stored form's count network member; it goes with the count node.
pub(crate) const STORED_COUNT_NETWORK_FILE: &str = "count_network.json";
/// State width of a gate group of the stored grid (64 states, 32×32 grid).
pub(crate) const STORED_GATE_GROUP_WIDTH: usize = 2;
/// Stored families without a place in the chain head (plan §A5, §B4): the document roots, the
/// per-state initial gate (no exact map onto group gates), the evidence-span head with its span,
/// tuple and pair inputs (decision 11), and the duplicate detector (adjacency lives in the chain).
pub(crate) const DROPPED_FAMILIES: [&str;10] = ["denoiser.root_input.","denoiser.root_output.","denoiser.root_prior.",
    "denoiser.joint_circuit.gates.0.","denoiser.evidence_","denoiser.span_input.","denoiser.tuple_input.",
    "denoiser.tuple_hidden.","denoiser.pair_context_input.","duplicate_fact_detector."];
/// The stored gate grid is the transition grid of the gate head: same width, and after the state
/// split each group of the new grid holds the copies of one old group (plan §B4), so it is kept
/// with its parameter ID and Adam state.
pub(crate) const MOVED_PARAMETERS: [(&str,&str);2] = [
    ("denoiser.joint_circuit.gates.1.weight","denoiser.gate_head.transition.weight"),
    ("denoiser.joint_circuit.gates.1.bias","denoiser.gate_head.transition.bias")];
/// How a stored circuit tensor becomes its chain tensor by state copying (plan §B4).
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) enum Split {Initial,Transition,Projection}
pub(crate) const SPLIT_PARAMETERS: [(&str,&str,Split);7] = [
    ("denoiser.joint_circuit.initial_log_weights","denoiser.chain_circuit.initial",Split::Initial),
    ("denoiser.joint_circuit.transition_log_weights","denoiser.chain_circuit.transition",Split::Transition),
    ("denoiser.joint_circuit.relation_projection.weight","denoiser.chain_circuit.relation_projection.weight",Split::Projection),
    ("denoiser.joint_circuit.endpoints.0.weight","denoiser.chain_circuit.endpoint_projection.0.weight",Split::Projection),
    ("denoiser.joint_circuit.endpoints.1.weight","denoiser.chain_circuit.endpoint_projection.1.weight",Split::Projection),
    ("denoiser.joint_circuit.endpoints.2.weight","denoiser.chain_circuit.endpoint_projection.2.weight",Split::Projection),
    ("denoiser.joint_circuit.endpoints.3.weight","denoiser.chain_circuit.endpoint_projection.3.weight",Split::Projection)];
/// Historical parameters reset by the v13-to-chain migration, under fresh IDs and Adam state.
/// New model-only parameters (including the H070 residual) are discovered from its inventory.
pub(crate) const FRESH_PARAMETERS: [&str;5] = ["denoiser.gate_head.initial.weight",
    "denoiser.gate_head.initial.bias","denoiser.soft_evidence","denoiser.soft_mask_relation.0","denoiser.soft_mask_endpoint.0"];
/// Config sections whose keys follow the current defaults: keys the current model lacks go, keys
/// the stored form lacks come at their defaults.
const CONFIG_SECTIONS: [&str;4] = ["train","train.optimizer","guidance","denoiser"];
const AVERAGE_FORMAT: &str = "dre-weight-average-1";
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

fn tensor_inventory(tensors:&[Tensor]) -> Result<Vec<Value>,BundleError> {
    tensors.iter().map(|tensor| {
        let bytes=tensor.to_bytes().map_err(weights_error)?;
        Ok(json!({"name":tensor.name,"parameter_id":tensor.param_id,"dtype":format!("{:?}",tensor.dtype),
            "shape":tensor.shape,"payload_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes))}))
    }).collect()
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

mod state_copy;
mod faithful;
mod count_inputs;
mod count_baseline;
mod objective;
pub use objective::convert_objective;
mod schedule;
pub use schedule::{SCHEDULE_CONVERSION_FILE,convert_schedule};
pub(crate) use objective::{H120_PLACEMENT_POLICY, HELD_COMPETITION_REVERSE_POLICY, KILLED_H123_REVERSE_POLICY, KILLED_H124_REVERSE_POLICY, MATCHED_PLACEMENT_POLICY, upgrade_objective};
pub use faithful::{FAITHFUL_CONVERSION_FILE,convert_to_faithful};
pub use count_inputs::{COUNT_INPUTS_CONVERSION_FILE,COUNT_INPUTS_SOURCE_MODEL,convert_count_inputs};
pub use count_baseline::{COUNT_BASELINE_CONVERSION_FILE,COUNT_BASELINE_SOURCE_MODEL,convert_count_baseline};
#[cfg(test)]
#[path = "checkpoint_conversion_tests.rs"]
pub(crate) mod tests;
