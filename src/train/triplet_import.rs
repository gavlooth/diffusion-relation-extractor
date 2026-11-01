//! One-way, closed-inventory v10 import. This never invokes a historical model or resumes its run.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::store::ModuleSnapshot;
use burn::store::burn_pack::{Reader, Scalar, Tensor as PackedTensor, Writer};
use burn::tensor::{DType, Shape};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::OptimizerConfig;
use super::checkpoint_bundle::{BundleError, BundleManifest, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE,
    checksum, verified_bundle_manifest_for_format};
use super::production_checkpoint::{OPTIMIZER_FILE, RESUME_FILE, production_optimizer};

pub const V10_BUNDLE_FORMAT: &str = "dre-checkpoint-bundle-1";
pub const V10_MODEL: &str = "multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10";
pub const V10_POLICY: &str = "learned_output_heads_v10";
pub const TRANSFER_MANIFEST_FILE: &str = "tensor_transfer.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorDisposition { TransferredExactly, NewlyInitialized, Dropped }

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorTransfer {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub disposition: TensorDisposition,
    pub source_param_id: Option<u64>,
    pub target_param_id: Option<u64>,
    /// Exact copies preserve IDs, Adam moments and local time; fresh tensors have no Adam state.
    pub optimizer: String,
    pub initialization: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorTransferManifest {
    pub format: String,
    pub source_model: String,
    pub source_manifest_sha256: String,
    pub source_weights_sha256: String,
    pub source_optimizer_sha256: String,
    pub tensors: Vec<TensorTransfer>,
    pub retained_state_ids: Vec<u64>,
    pub dropped_state_ids: Vec<u64>,
    /// Historical run progress is provenance, never the new experiment's training clock.
    pub source_optimizer_steps: usize,
}

pub struct TripletImport {
    pub optimizer: ModuleOptimizer,
    pub manifest: TensorTransferManifest,
    pub source_config: Value,
    pub source_resume: Value,
}

#[derive(Debug, Deserialize)]
struct SourceInventory { model: String, policy: String, tensors: Vec<SourceTensor> }
#[derive(Debug, Deserialize)]
struct SourceTensor {
    name: String, shape: Vec<usize>, dtype: String, disposition: TensorDisposition,
}

fn inventory() -> SourceInventory {
    serde_json::from_str(include_str!("v10_tensor_inventory.json")).expect("checked-in v10 inventory")
}
fn weights(error: impl ToString) -> BundleError { BundleError::Weights(error.to_string()) }
fn read_json(path: &Path) -> Result<Value, BundleError> {
    let bytes = std::fs::read(path).map_err(|error| BundleError::Io(path.into(), error.to_string()))?;
    serde_json::from_slice(&bytes).map_err(|error| BundleError::Json(path.into(), error.to_string()))
}

/// Strict source identity check before any source tensor is applied to a target.
fn source_identity(config: &Value, manifest: &BundleManifest, resume: &Value) -> Result<(), BundleError> {
    const POLICIES: [(&str, &str); 5] = [
        ("commitment_policy", "learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3"),
        ("joint_weighting_policy", "a5_uniform_round_joint_nll_v1"),
        ("proposal_rng_policy", "codpula_joint_sample_logical_pair_round_field_v2"),
        ("proposal_seed_policy", "document_schema_span_or_logical_pair_global_call_field_episode_v2"),
        ("inference_proposal_seed_policy", "sampling_seed_source_schema_span_or_logical_pair_call_field_v2"),
    ];
    if manifest.format != V10_BUNDLE_FORMAT || manifest.phase != 2 || config["model"] != V10_MODEL
        || config["learned_output_policy"] != V10_POLICY
        || config["mixer_policy"] != "kron_hola_bidirectional_clean_source_v1"
        || manifest.ablation_switches.get("learned_output_policy").map(String::as_str) != Some(V10_POLICY)
        || manifest.ablation_switches.get("circuit_policy").map(String::as_str)
            != Some("shared_hmm_group_width2_unrestricted_leaf_odds_v2") {
        return Err(BundleError::Format("triplet import requires the native production v10 Kron-HOLA source, not another model/policy or a converted bundle".into()));
    }
    for (key, expected) in POLICIES {
        if config["train"][key].as_str() != Some(expected)
            || manifest.ablation_switches.get(key).map(String::as_str) != Some(expected) {
            return Err(BundleError::Format(format!("v10 source config/manifest policy differs: {key}")));
        }
    }
    if resume["version"].as_u64() != Some(5)
        || resume["next_step"].as_u64() != Some(manifest.optimizer_steps as u64) {
        return Err(BundleError::Format("v10 source optimizer/resume clocks differ".into()));
    }
    Ok(())
}

pub(crate) type Headers = BTreeMap<String, (Shape, DType, u64)>;
pub(crate) fn headers(tensors: &[PackedTensor]) -> Result<Headers, BundleError> {
    let mut names = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for tensor in tensors {
        let id = tensor.param_id.ok_or_else(|| weights(format!("parameter lacks ID: {}", tensor.name)))?;
        if !ids.insert(id) || names.insert(tensor.name.clone(), (tensor.shape.clone(), tensor.dtype, id)).is_some() {
            return Err(weights(format!("duplicate parameter name/ID: {}", tensor.name)));
        }
        let bytes = tensor.shape.iter().try_fold(tensor.dtype.size(), |size, &dimension| size.checked_mul(dimension))
            .ok_or_else(|| weights(format!("parameter size overflows: {}", tensor.name)))?;
        if bytes != tensor.byte_len() { return Err(weights(format!("parameter payload size differs: {}", tensor.name))); }
    }
    Ok(names)
}

fn verify_source_inventory(source: &[PackedTensor]) -> Result<(), BundleError> {
    let actual = headers(source)?;
    let expected = inventory();
    if expected.model != V10_MODEL || expected.policy != V10_POLICY || actual.len() != expected.tensors.len() {
        return Err(weights("v10 source tensor inventory differs from the closed production contract"));
    }
    for tensor in expected.tensors {
        let Some((shape, dtype, _)) = actual.get(&tensor.name) else {
            return Err(weights(format!("v10 source tensor is missing: {}", tensor.name)));
        };
        if shape.as_slice() != tensor.shape || format!("{dtype:?}") != tensor.dtype {
            return Err(weights(format!("v10 source shape/dtype differs: {}", tensor.name)));
        }
    }
    Ok(())
}

/// Shapes agreed with TripletHead. Codes are fixed generated features, not trainable tensors.
fn fresh_parameters(hidden: usize, states: usize, relations: usize) -> BTreeMap<String, (Vec<usize>, bool)> {
    let mut fields = BTreeMap::new();
    for (field, input, output, zero) in [
        ("tuple_input", 5 * hidden + 8, hidden, false),
        ("tuple_output", hidden, hidden, true),
        ("evidence_output", hidden, hidden, true),
        ("scoring_output", hidden, 1, true),
        ("root_input", 2 * hidden + 16, hidden, false),
        ("root_output", hidden, states, true),
        ("root_prior", hidden, 16, true),
        ("span_input", 3 * hidden + 8, hidden, false),
        ("feedback_context_input", hidden + 40, 32, false),
        ("feedback_context_output", 32, 10, true),
    ] {
        fields.insert(format!("denoiser.{field}.weight"), (vec![input, output], zero));
        fields.insert(format!("denoiser.{field}.bias"), (vec![output], zero));
    }
    for (name, shape, zero) in [
        ("denoiser.field_gates", vec![9], true),
        ("denoiser.chosen_gate", vec![1], false),
        ("mention_head.object_start_prior_strength", vec![1], false),
        ("mention_head.object_end_prior_strength", vec![1], false),
    ] {
        fields.insert(name.into(), (shape, zero));
    }
    for family in ["relation_strength", "token_strength", "byte_strength"] {
        for (layer,input,output,zero) in [("input",hidden+8,32,false),("output",32,1,true)] {
            fields.insert(format!("denoiser.{family}.{layer}.weight"),(vec![input,output],zero));
            fields.insert(format!("denoiser.{family}.{layer}.bias"),(vec![output],zero));
        }
    }
    // The tuple feature contract changed. No old duplicate detector weight or moment survives.
    for (name, shape, zero) in [
        ("unary.weight", vec![3 * hidden + relations, 64], false),
        ("unary.bias", vec![64], false),
        ("pair.weight", vec![3 * 64 + 5, 128], false),
        ("pair.bias", vec![128], false),
        ("output.weight", vec![128, 1], true),
        ("output.bias", vec![1], true),
    ] {
        fields.insert(format!("duplicate_fact_detector.{name}"), (shape, zero));
    }
    fields
}

fn source_value_initializer(name: &str) -> Option<&'static str> {
    match name {
        "mention_head.object_start_prior_strength" => Some("mention_head.start_prior_strength"),
        "mention_head.object_end_prior_strength" => Some("mention_head.end_prior_strength"),
        _ => None,
    }
}

struct TransferPlan {
    retained: Vec<PackedTensor>,
    initialized: Vec<PackedTensor>,
    target: Vec<PackedTensor>,
    entries: Vec<TensorTransfer>,
    source_headers: Headers,
}

fn plan(source: Vec<PackedTensor>, target: Vec<PackedTensor>, contract: &[SourceTensor],
    fresh: &BTreeMap<String, (Vec<usize>, bool)>) -> Result<TransferPlan, BundleError> {
    let source_headers = headers(&source)?;
    let target_headers = headers(&target)?;
    let mut declarations = BTreeMap::new();
    for tensor in contract {
        if declarations.insert(tensor.name.as_str(), tensor).is_some() {
            return Err(weights("duplicate source transfer declaration"));
        }
    }
    if declarations.len() != source.len() { return Err(weights("every source tensor must have exactly one declaration")); }
    let source_ids: BTreeSet<_> = source_headers.values().map(|(_, _, id)| *id).collect();
    let mut entries = Vec::new();
    let mut retained = Vec::new();
    let mut initialized = Vec::new();
    let mut initial_values = BTreeMap::new();
    for name in fresh.keys() {
        if let Some(source_name) = source_value_initializer(name) {
            let tensor = source.iter().find(|tensor| tensor.name == source_name)
                .ok_or_else(|| weights(format!("source-derived initializer is missing: {source_name}")))?;
            initial_values.insert(name.clone(), tensor.clone());
        }
    }
    let mut expected_target = BTreeSet::new();
    for tensor in source {
        let declaration = declarations.get(tensor.name.as_str())
            .ok_or_else(|| weights(format!("unaccounted source tensor: {}", tensor.name)))?;
        if tensor.shape.as_slice() != declaration.shape || format!("{:?}", tensor.dtype) != declaration.dtype {
            return Err(weights(format!("source declaration shape/dtype differs: {}", tensor.name)));
        }
        let copied = declaration.disposition == TensorDisposition::TransferredExactly;
        if copied {
            let (shape, dtype, _) = target_headers.get(&tensor.name)
                .ok_or_else(|| weights(format!("transferred target is missing: {}", tensor.name)))?;
            if shape != &tensor.shape || dtype != &tensor.dtype || fresh.contains_key(&tensor.name) {
                return Err(weights(format!("exact transfer shape/dtype/meaning differs: {}", tensor.name)));
            }
            expected_target.insert(tensor.name.clone());
        } else if declaration.disposition != TensorDisposition::Dropped
            || (target_headers.contains_key(&tensor.name) && !fresh.contains_key(&tensor.name)) {
            return Err(weights(format!("invalid/overlapping source drop: {}", tensor.name)));
        }
        // A changed feature contract may reuse a module path, but not its source weights or IDs.
        // Its source-drop and target-initialization are separate manifest entries.
        entries.push(TensorTransfer {
            name: tensor.name.clone(), shape: tensor.shape.to_vec(), dtype: format!("{:?}", tensor.dtype),
            disposition: declaration.disposition, source_param_id: tensor.param_id,
            target_param_id: if copied { tensor.param_id } else { None },
            optimizer: if copied { "preserve_param_id_both_moments_rank_and_local_time" } else { "drop_all_state" }.into(),
            initialization: None,
        });
        if copied { retained.push(tensor); }
    }
    for (name, (shape, zero)) in fresh {
        let (actual_shape, dtype, id) = target_headers.get(name)
            .ok_or_else(|| weights(format!("new triplet parameter is missing: {name}")))?;
        if actual_shape.as_slice() != shape || *dtype != DType::F32 || source_ids.contains(id)
            || !expected_target.insert(name.clone()) {
            return Err(weights(format!("new parameter shape/dtype/ID differs: {name}")));
        }
        if *zero {
            let tensor = target.iter().find(|tensor| &tensor.name == name).expect("validated target");
            if tensor.to_bytes().map_err(weights)?.iter().any(|&byte| byte != 0) {
                return Err(weights(format!("residual output must be zero initialized: {name}")));
            }
        }
        let initialization = if let Some(source) = initial_values.get(name) {
            if source.shape != *actual_shape || source.dtype != *dtype || *zero {
                return Err(weights(format!("source-derived initializer shape/dtype differs: {name}")));
            }
            initialized.push(PackedTensor::new(name.clone(), *dtype, actual_shape.clone(), Some(*id),
                source.to_bytes().map_err(weights)?));
            format!("byte_exact_value_from_{};fresh_param_id_and_Adam", source.name)
        } else if *zero {
            "zero_initializer".into()
        } else {
            "current_model_initializer".into()
        };
        entries.push(TensorTransfer {
            name: name.clone(), shape: shape.clone(), dtype: "F32".into(),
            disposition: TensorDisposition::NewlyInitialized, source_param_id: None, target_param_id: Some(*id),
            optimizer: "fresh_lazy_Adam_no_state_until_first_gradient_then_time_1".into(),
            initialization: Some(initialization),
        });
    }
    if expected_target != target_headers.keys().cloned().collect() {
        return Err(weights("target contains an undeclared triplet tensor"));
    }
    entries.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(TransferPlan { retained, initialized, target, entries, source_headers })
}

impl TransferPlan {
    fn apply<M: Module>(&self, model: &mut M) -> Result<(), BundleError> {
        let mut applied = self.retained.clone();
        applied.extend(self.initialized.iter().cloned());
        let result = model.apply(applied, None, None, false);
        let initialized: BTreeSet<_> = self.initialized.iter().map(|tensor| tensor.name.as_str()).collect();
        let fresh: BTreeSet<_> = self.entries.iter()
            .filter(|entry| entry.disposition == TensorDisposition::NewlyInitialized
                && !initialized.contains(entry.name.as_str()))
            .map(|entry| entry.name.as_str()).collect();
        let missing: BTreeSet<_> = result.missing.iter().map(|(name, _)| name.as_str()).collect();
        if !result.errors.is_empty() || !result.skipped.is_empty() || !result.unused.is_empty() || missing != fresh {
            return Err(weights(format!("triplet tensor transfer failed: {result}")));
        }
        let mut expected: BTreeMap<_, _> = self.target.iter().map(|tensor| (tensor.name.as_str(), tensor)).collect();
        for tensor in self.retained.iter().chain(&self.initialized) { expected.insert(&tensor.name, tensor); }
        let actual = model.collect(None, None, false);
        if actual.len() != expected.len() { return Err(weights("triplet transfer changed tensor count")); }
        for tensor in actual {
            let before = expected.get(tensor.name.as_str()).ok_or_else(|| weights("unexpected target tensor"))?;
            if tensor.shape != before.shape || tensor.dtype != before.dtype || tensor.param_id != before.param_id
                || tensor.to_bytes().map_err(weights)? != before.to_bytes().map_err(weights)? {
                return Err(weights(format!("transfer changed tensor bytes/header: {}", tensor.name)));
            }
        }
        Ok(())
    }
}

pub(crate) fn verify_adam(metadata: &BTreeMap<String, String>, scalars: &BTreeMap<String, Scalar>,
    tensors: &[PackedTensor], model: &Headers) -> Result<(), BundleError> {
    let by_id: BTreeMap<_, _> = model.iter().map(|(name, (shape, _, id))| (*id, (name, shape))).collect();
    let by_name: BTreeMap<_, _> = tensors.iter().map(|tensor| (tensor.name.as_str(), tensor)).collect();
    if by_name.len() != tensors.len() || tensors.len() != 2 * metadata.len() || scalars.len() != 2 * metadata.len() {
        return Err(weights("Adam requires exactly two unique moments and rank/time scalars per state"));
    }
    for (key, name) in metadata {
        let id: u64 = key.parse().map_err(|_| weights("Adam parameter ID is not numeric"))?;
        let (actual_name, shape) = by_id.get(&id).ok_or_else(|| weights(format!("orphan Adam state: {key}")))?;
        let rank = scalars.get(&format!("{id}.__rank")).copied().and_then(|value| usize::try_from(value).ok());
        let time = scalars.get(&format!("{id}.momentum.time")).copied().and_then(|value| usize::try_from(value).ok());
        if id.to_string() != *key || *actual_name != name || rank != Some(shape.len()) || time.is_none_or(|time| time == 0) {
            return Err(weights(format!("Adam name/rank/time differs for {id}")));
        }
        for field in ["moment_1", "moment_2"] {
            let name = format!("{id}.momentum.{field}");
            let tensor = by_name.get(name.as_str()).ok_or_else(|| weights(format!("missing Adam moment: {name}")))?;
            let size = shape.iter().try_fold(4usize, |size, &dimension| size.checked_mul(dimension))
                .ok_or_else(|| weights("Adam shape size overflows"))?;
            if tensor.shape != **shape || tensor.param_id != Some(id) || tensor.dtype != DType::F32 || tensor.byte_len() != size {
                return Err(weights(format!("Adam moment shape/dtype/ID differs: {name}")));
            }
        }
    }
    Ok(())
}

struct Scratch(PathBuf);
impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
fn optimizer_import(path: &Path, config: &OptimizerConfig, scratch_root: &Path,
    transfer: &TransferPlan) -> Result<(ModuleOptimizer, Vec<u64>, Vec<u64>), BundleError> {
    let source = Reader::from_file_exact(path).map_err(weights)?;
    let metadata = source.metadata().clone();
    let scalars = source.scalars().clone();
    let tensors = source.into_tensors().map_err(weights)?;
    // Validate even the state about to be dropped: no malformed records may hide in old branches.
    verify_adam(&metadata, &scalars, &tensors, &transfer.source_headers)?;
    let dropped: BTreeSet<_> = transfer.entries.iter().filter(|entry| entry.disposition == TensorDisposition::Dropped)
        .filter_map(|entry| entry.source_param_id).collect();
    let mut retained_ids = Vec::new();
    let mut dropped_ids = Vec::new();
    let mut writer = Writer::new(tensors.into_iter().filter(|tensor| !dropped.contains(&tensor.param_id.expect("validated Adam ID"))).collect());
    for (key, value) in &metadata {
        let id: u64 = key.parse().expect("validated Adam ID");
        if dropped.contains(&id) { dropped_ids.push(id); }
        else { retained_ids.push(id); writer = writer.with_metadata(key, value); }
    }
    for (key, &value) in &scalars {
        let id: u64 = key.split('.').next().expect("validated scalar").parse().map_err(weights)?;
        if !dropped.contains(&id) { writer = writer.with_scalar(key, value); }
    }
    retained_ids.sort_unstable();
    dropped_ids.sort_unstable();
    std::fs::create_dir_all(scratch_root).map_err(weights)?;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let scratch = Scratch(scratch_root.join(format!(".triplet-import-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))));
    std::fs::create_dir(&scratch.0).map_err(weights)?;
    let filtered = scratch.0.join("retained.bpk");
    writer.write_to_file(&filtered).map_err(weights)?;
    let optimizer = production_optimizer(config).load(&filtered).map_err(weights)?;
    // Burn loads lazily. Materialize and check bytes before deleting temporary backing files.
    let native = scratch.0.join("native.bpk");
    optimizer.to_record().save(&native).map_err(weights)?;
    let expected = Reader::from_file_exact(&filtered).map_err(weights)?;
    let actual = Reader::from_file_exact(&native).map_err(weights)?;
    if expected.metadata() != actual.metadata() || expected.scalars() != actual.scalars() {
        return Err(weights("native Adam reconstruction changed retained records/clocks"));
    }
    let left = expected.into_tensors().map_err(weights)?;
    let right = actual.into_tensors().map_err(weights)?;
    if left.len() != right.len() { return Err(weights("native Adam reconstruction changed moment count")); }
    for (before, after) in left.iter().zip(&right) {
        if before.name != after.name || before.shape != after.shape || before.dtype != after.dtype
            || before.param_id != after.param_id || before.to_bytes().map_err(weights)? != after.to_bytes().map_err(weights)? {
            return Err(weights(format!("native Adam reconstruction changed moment: {}", before.name)));
        }
    }
    Ok((optimizer, retained_ids, dropped_ids))
}

/// Import only the expected production v10 bundle into an already-initialized current model.
///
/// `target` must have the agreed triplet tensor inventory and zero residual outputs. The caller
/// writes a NEW experiment (new global counters/validation identity); source_resume is provenance
/// only. Exact tensor IDs and Adam local times survive. No old model/config loader is linked.
/// Source files are opened read-only; scratch is removed on success and error.
pub fn import_v10<M: Module>(source: &Path, target: &mut M, optimizer_config: &OptimizerConfig,
    scratch: &Path) -> Result<TripletImport, BundleError> {
    let manifest = verified_bundle_manifest_for_format(source, V10_BUNDLE_FORMAT)?;
    for required in [OPTIMIZER_FILE, RESUME_FILE] {
        if !manifest.files.iter().any(|entry| entry.file == required) {
            return Err(BundleError::Format(format!("v10 import requires checksummed {required}")));
        }
    }
    let source_config = read_json(&source.join(CONFIG_FILE))?;
    let source_resume = read_json(&source.join(RESUME_FILE))?;
    source_identity(&source_config, &manifest, &source_resume)?;
    let saved_optimizer: OptimizerConfig = serde_json::from_value(source_config["train"]["optimizer"].clone())
        .map_err(|error| BundleError::Config(error.to_string()))?;
    if serde_json::to_value(&saved_optimizer).map_err(weights)? != serde_json::to_value(optimizer_config).map_err(weights)? {
        return Err(BundleError::Config("v10 import must retain the saved Adam hyperparameters/group rules".into()));
    }
    let source_tensors = Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights)?.into_tensors().map_err(weights)?;
    verify_source_inventory(&source_tensors)?;
    let contract = inventory();
    let transfer = plan(source_tensors, target.collect(None, None, false), &contract.tensors, &fresh_parameters(512, 64, 942))?;
    // Validate/materialize all optimizer state before mutating target weights.
    let (optimizer, retained_state_ids, dropped_state_ids) = optimizer_import(&source.join(OPTIMIZER_FILE), optimizer_config, scratch, &transfer)?;
    transfer.apply(target)?;
    let checksum_for = |name: &str| manifest.files.iter().find(|entry| entry.file == name).expect("verified member").sha256.clone();
    let report = TensorTransferManifest {
        format: "dre-v10-to-triplet-tensor-transfer-1".into(), source_model: V10_MODEL.into(),
        source_manifest_sha256: checksum(&source.join(MANIFEST_FILE))?,
        source_weights_sha256: checksum_for(WEIGHTS_FILE), source_optimizer_sha256: checksum_for(OPTIMIZER_FILE),
        tensors: transfer.entries, retained_state_ids, dropped_state_ids, source_optimizer_steps: manifest.optimizer_steps,
    };
    Ok(TripletImport { optimizer, manifest: report, source_config, source_resume })
}

#[cfg(test)]
#[path = "triplet_import_tests.rs"]
mod tests;
