//! Generic schema-aware checkpoint migration (`convert_bundle migrate`).
//!
//! Copies every target parameter that exists in the source bundle with matching `(name, shape, dtype)`
//! byte-for-byte along with its `ParamId` and AdamW moments/clock; initializes any newly added,
//! reshaped, or explicitly `--reset` parameter from a fresh target model with a non-colliding
//! `ParamId` and omitted Adam state; drops obsolete source parameters and their optimizer entries;
//! lifts the H159 bridge and definition-pool tensors with their Adam state; optionally clears
//! unfinished `pending.*` Eq. (9) circuit flows while preserving completed circuit momentum;
//! updates policy metadata to the current binary; and validates strictly via `load_bundle`.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use burn::module::Module;
use burn::store::{BurnpackStore, ModuleSnapshot, burn_pack::{Reader, Tensor}};
use serde_json::{Value, json};

use crate::model::RELATION_DEFINITION_HEADS;
use super::*;
use super::super::checkpoint_bundle::{validate_native_circuit_momentum, verified_training_resume};
use super::super::production_checkpoint::{OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, RESUME_FILE};
use super::super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE as MOMENTUM;

pub const MIGRATION_REPORT_FILE: &str = "migration_report.json";

const SHARED_BANK: &str = "encoder_bank_projection.weight";
const BANK_WEIGHTS: [&str; 2] = [
    "encoder_bank_projection.early.weight",
    "encoder_bank_projection.final_bank.weight",
];
const DEFINITION_SCORES: [&str; 2] = [
    "relation_definition_pool.weight",
    "relation_definition_pool.bias",
];
const TERMINAL_RELAY: [&str; 4] = [
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_query.weight",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_query.bias",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_output.weight",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_output.bias",
];

#[derive(Clone, Copy)]
enum TensorTransfer {
    Copy,
    RepeatDefinitionHeads,
}

impl TensorTransfer {
    fn check(self, source: &Tensor, target: &Tensor) -> Result<(), BundleError> {
        let shape_ok = match self {
            Self::Copy => source.shape == target.shape,
            Self::RepeatDefinitionHeads => {
                let mut shape = target.shape.to_vec();
                if shape.last() != Some(&RELATION_DEFINITION_HEADS) {
                    return Err(invalid(format!("{} must have four definition heads", target.name)));
                }
                *shape.last_mut().unwrap() = 1;
                source.shape.as_slice() == shape.as_slice()
            }
        };
        if !shape_ok || source.dtype != target.dtype || source.param_id.is_none() || target.param_id.is_none() {
            return Err(invalid(format!("incompatible H159 transfer from {} to {}", source.name, target.name)));
        }
        Ok(())
    }

    fn bytes(self, source: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
        let bytes = source.to_bytes().map_err(weights_error)?;
        match self {
            Self::Copy => Ok(bytes),
            Self::RepeatDefinitionHeads => {
                let mut expanded = Vec::with_capacity(bytes.len() * RELATION_DEFINITION_HEADS);
                for element in bytes.chunks_exact(source.dtype.size()) {
                    for _ in 0..RELATION_DEFINITION_HEADS {
                        expanded.extend_from_slice(element);
                    }
                }
                Ok(burn::tensor::Bytes::from_bytes_vec(expanded))
            }
        }
    }
}

struct H159Plan<'a> {
    lifts: BTreeMap<&'static str, (&'a Tensor, TensorTransfer)>,
    add_terminal_relay: bool,
}

impl<'a> H159Plan<'a> {
    fn new(source: &'a BTreeMap<String, Tensor>, target: &[Tensor], native: bool) -> Result<Self, BundleError> {
        let target = |name| {
            target.iter().find(|t| t.name == name)
                .ok_or_else(|| invalid(format!("target schema lacks H159 parameter {name}")))
        };
        let old_bank = source.get(SHARED_BANK);
        let count = |names: &[&str]| names.iter().filter(|&&name| source.contains_key(name)).count();
        let banks = count(&BANK_WEIGHTS);
        if source.contains_key("encoder_bank_projection.bias")
            || (old_bank.is_some() && banks != 0)
            || banks == 1
            || (native && old_bank.is_none() && banks == 0)
        {
            return Err(invalid("source has an inconsistent H159 encoder bank schema"));
        }
        let mut lifts = BTreeMap::new();
        for name in BANK_WEIGHTS {
            let fresh = target(name)?;
            if let Some(old) = old_bank {
                TensorTransfer::Copy.check(old, fresh)?;
                lifts.insert(name, (old, TensorTransfer::Copy));
            } else if let Some(current) = source.get(name) {
                TensorTransfer::Copy.check(current, fresh)?;
            }
        }
        let scores = count(&DEFINITION_SCORES);
        let scalar_pool = source.get(DEFINITION_SCORES[0]).is_some_and(|t| t.shape.last() == Some(&1));
        if scores == 1 || (native && scores == 0) {
            return Err(invalid("source definition scores lack a weight or bias"));
        }
        for name in DEFINITION_SCORES {
            let fresh = target(name)?;
            if let Some(old) = source.get(name) {
                let lift = if scalar_pool { TensorTransfer::RepeatDefinitionHeads } else { TensorTransfer::Copy };
                lift.check(old, fresh)?;
                if scalar_pool {
                    lifts.insert(name, (old, lift));
                }
            }
        }
        let relay = count(&TERMINAL_RELAY);
        if relay != 0 && relay != TERMINAL_RELAY.len() {
            return Err(invalid("source contains an incomplete final hybrid relay update"));
        }
        for name in TERMINAL_RELAY {
            let fresh = target(name)?;
            if let Some(current) = source.get(name) {
                TensorTransfer::Copy.check(current, fresh)?;
            }
        }
        Ok(Self { lifts, add_terminal_relay: relay == 0 })
    }
}

struct LiftedParameter<'a> {
    source: &'a Tensor,
    target_name: String,
    target_id: u64,
    target_shape: Vec<usize>,
    transfer: TensorTransfer,
}

impl<'a> LiftedParameter<'a> {
    fn tensor(&self) -> Result<Tensor, BundleError> {
        Ok(Tensor::new(
            self.target_name.clone(),
            self.source.dtype,
            self.target_shape.clone(),
            Some(self.target_id),
            self.transfer.bytes(self.source)?,
        ))
    }
}

fn initial_bytes(fresh: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
    if TERMINAL_RELAY[2..].contains(&fresh.name.as_str()) {
        return Ok(burn::tensor::Bytes::from_bytes_vec(vec![0; fresh.byte_len()]));
    }
    fresh.to_bytes().map_err(weights_error)
}

#[derive(Default)]
struct AdamState {
    paths: BTreeMap<String, String>,
    scalars: BTreeMap<String, Scalar>,
    moments: Vec<Tensor>,
}

impl AdamState {
    fn copy_lifted(&mut self, parameter: &LiftedParameter<'_>, source: &Self) -> Result<bool, BundleError> {
        let old = parameter.source.param_id.expect("validated H159 source parameter");
        let old_key = old.to_string();
        let prefix = format!("{old}.");
        let scalars = source.scalars.iter().filter(|(key, _)| key.starts_with(&prefix));
        let moments = source.moments.iter().filter(|moment| moment.param_id == Some(old));
        let Some(old_path) = source.paths.get(&old_key) else {
            if scalars.count() != 0 || moments.count() != 0 {
                return Err(invalid(format!("incomplete Adam state for {}", parameter.source.name)));
            }
            return Ok(false);
        };
        // Check the entire source entry before lifting it, including optional AMSGrad state.
        let paths = BTreeMap::from([(old_key, old_path.clone())]);
        let scalars: BTreeMap<_, _> = scalars.map(|(key, value)| (key.clone(), *value)).collect();
        let moments = moments.cloned().collect::<Vec<_>>();
        super::super::checkpoint_bundle::validate_optimizer_inventory(
            std::slice::from_ref(parameter.source), &moments, &paths, &scalars,
        )?;
        let new_id = parameter.target_id;
        self.paths.insert(new_id.to_string(), parameter.target_name.clone());
        for (key, value) in scalars {
            self.scalars.insert(format!("{new_id}.{}", &key[prefix.len()..]), value);
        }
        for moment in moments {
            self.moments.push(Tensor::new(
                format!("{new_id}.{}", &moment.name[prefix.len()..]),
                moment.dtype,
                parameter.target_shape.clone(),
                Some(new_id),
                parameter.transfer.bytes(&moment)?,
            ));
        }
        Ok(true)
    }
}

#[derive(Debug, Clone, Default)]
pub struct MigrateOptions {
    /// Parameter names to initialize fresh from the target model instead of copying from source.
    pub reset: Vec<String>,
    /// Optional JSON object recursively merged into source `config.json` before parsing.
    pub config_patch: Option<Value>,
    /// Clear unfinished `pending.*` Eq. (9) circuit flows while keeping completed momentum.
    pub clear_pending: bool,
}

fn merge_json(target: &mut Value, patch: &Value) {
    match (target, patch) {
        (Value::Object(t), Value::Object(p)) => {
            for (k, v) in p {
                merge_json(t.entry(k.clone()).or_insert(Value::Null), v);
            }
        }
        (t, p) => *t = p.clone(),
    }
}

fn clear_pending(tensors: &mut [Tensor]) {
    for tensor in tensors.iter_mut().filter(|t| t.name.starts_with("pending.")) {
        *tensor = Tensor::new(
            tensor.name.clone(),
            tensor.dtype,
            tensor.shape.to_vec(),
            tensor.param_id,
            burn::tensor::Bytes::from_bytes_vec(vec![0; tensor.byte_len()]),
        );
    }
}

fn copy_circuit_momentum(source: &Path, target: &Path, states: usize, clear: bool, device: &burn::prelude::Device) -> Result<bool, BundleError> {
    use super::super::production_circuit_optimizer::CircuitMomentum;

    let source_path = source.join(MOMENTUM);
    match std::fs::symlink_metadata(&source_path) {
        Ok(_) => {
            CircuitMomentum::load(source, states, device)
                .map_err(|error| weights_error(format!("{}: {error}", source_path.display())))?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            CircuitMomentum::zeros(states, device).save(target).map_err(weights_error)?;
            return Ok(true);
        }
        Err(error) => return Err(io(&source_path, error)),
    }
    let target_path = target.join(MOMENTUM);
    let reader = Reader::from_file_exact(&source_path).map_err(weights_error)?;
    let (meta, scalars) = (reader.metadata().clone(), reader.scalars().clone());
    let mut tensors = reader.into_tensors().map_err(weights_error)?;
    validate_native_circuit_momentum(&tensors, states)?;
    let had_pending = tensors
        .iter()
        .filter(|t| t.name.starts_with("pending."))
        .map(|t| Ok(t.to_bytes().map_err(weights_error)?.iter().any(|&b| b != 0)))
        .collect::<Result<Vec<_>, BundleError>>()?
        .into_iter()
        .any(|nonzero| nonzero);
    if clear && had_pending {
        clear_pending(&mut tensors);
        write_pack(&target_path, tensors, meta, scalars)?;
        return Ok(true);
    }
    std::fs::copy(&source_path, &target_path).map_err(|e| io(&target_path, e))?;
    Ok(false)
}

fn refresh_current_policies(config: &mut Value) {
    config["model"] = json!(crate::config::TRIPLET_MODEL);
    config["learned_output_policy"] = json!(crate::config::LEARNED_OUTPUT_POLICY);
    config["reverse_policy"] = json!(crate::config::REVERSE_POLICY);
    config["completion_policy"] = json!(crate::config::COMPLETION_POLICY);
    config["report_policy"] = json!(crate::config::REPORT_POLICY);
    if let Some(train) = config.get_mut("train").and_then(Value::as_object_mut) {
        train.insert("joint_weighting_policy".into(), json!(crate::config::JOINT_WEIGHTING_POLICY));
    }
}

pub fn convert_migrate(
    source: &Path,
    target: &Path,
    expected_manifest_sha256: &str,
    options: &MigrateOptions,
) -> Result<Value, BundleError> {
    let hash = checksum(&source.join(MANIFEST_FILE))?;
    if hash != expected_manifest_sha256 {
        return Err(invalid("source manifest differs from the pinned conversion input"));
    }
    let original = closed_bundle(source)?;
    let has_resume = original.files.iter().any(|entry| {
        matches!(entry.file.as_str(), OPTIMIZER_FILE | RESUME_FILE)
    });
    if has_resume {
        let resume = super::super::production_checkpoint::read_resume(source)?;
        if resume.next_step != original.optimizer_steps {
            return Err(invalid("source resume cursor differs from manifest"));
        }
    }

    let mut config_value = read_json(&source.join(CONFIG_FILE))?;
    if let Some(patch) = &options.config_patch {
        merge_json(&mut config_value, patch);
    }
    refresh_current_policies(&mut config_value);
    let config = RelationExtractorConfig::from_bundle_value(config_value).map_err(BundleError::Config)?;
    config.validate().map_err(|e| BundleError::Config(e.to_string()))?;

    let mut manifest = original.clone();
    let mut policy_changed = false;
    for (key, expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) {
            policy_changed = true;
            manifest.ablation_switches.insert(key, expected);
        }
    }

    let temporary = new_output(source, target)?;
    let mut skip = vec![CONFIG_FILE, WEIGHTS_FILE, MIGRATION_REPORT_FILE];
    if has_resume {
        skip.extend([OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, MOMENTUM]);
    }
    copy_members(source, &temporary.0, &original, &skip)?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;

    // Materialize target model schema via the exact same BurnpackStore path used by save_bundle.
    let device = burn::prelude::Device::ndarray();
    let fresh_model = config.init(&device).map_err(|e| BundleError::Config(e.to_string()))?;
    let fresh_pack = temporary.0.join(".fresh_schema.bpk");
    let mut store = BurnpackStore::from_file(&fresh_pack).overwrite(true);
    fresh_model.valid().save_into(&mut store).map_err(|e| weights_error(format!("{e:?}")))?;
    let fresh_reader = Reader::from_file_exact(&fresh_pack).map_err(weights_error)?;
    let (fresh_meta, fresh_scalars) = (fresh_reader.metadata().clone(), fresh_reader.scalars().clone());
    let fresh_tensors = fresh_reader.into_tensors().map_err(weights_error)?;

    let source_reader = Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let source_tensors = source_reader.into_tensors().map_err(weights_error)?;
    parameter_map(&source_tensors)?;
    let mut next_id = source_tensors
        .iter()
        .chain(&fresh_tensors)
        .filter_map(|t| t.param_id)
        .max()
        .unwrap_or(0)
        + 1;
    let source_by_name: BTreeMap<String, Tensor> = source_tensors
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
    let native = original.ablation_switches.get("model").map(String::as_str)
        == Some(crate::config::TRIPLET_MODEL);
    let h159 = H159Plan::new(&source_by_name, &fresh_tensors, native)?;
    let reset_set: BTreeSet<&str> = options.reset.iter().map(String::as_str).collect();
    let target_names: BTreeSet<String> = fresh_tensors.iter().map(|t| t.name.clone()).collect();
    for unknown in reset_set.iter().filter(|name| !target_names.contains(**name)) {
        return Err(invalid(format!("reset parameter does not exist in target model: {unknown}")));
    }

    let mut merged_tensors = Vec::with_capacity(fresh_tensors.len());
    let mut kept_param_ids: BTreeSet<u64> = BTreeSet::new();
    let mut copied_names = Vec::new();
    let mut reset_names = Vec::new();
    let mut added_names = Vec::new();
    let mut reshaped_names = Vec::new();
    let mut lifted = Vec::new();

    for fresh in fresh_tensors {
        let name = fresh.name.clone();
        if reset_set.contains(name.as_str()) {
            let id = fresh.param_id.map(|_| {
                let id = next_id;
                next_id += 1;
                id
            });
            let bytes = initial_bytes(&fresh)?;
            reset_names.push(name);
            merged_tensors.push(Tensor::new(fresh.name, fresh.dtype, fresh.shape.to_vec(), id, bytes));
            continue;
        }
        if let Some(&(source, transfer)) = h159.lifts.get(name.as_str()) {
            let parameter = LiftedParameter {
                source,
                target_name: name,
                target_id: next_id,
                target_shape: fresh.shape.to_vec(),
                transfer,
            };
            next_id += 1;
            merged_tensors.push(parameter.tensor()?);
            lifted.push(parameter);
            continue;
        }
        match source_by_name.get(&name) {
            Some(src) if src.shape == fresh.shape && src.dtype == fresh.dtype && src.param_id.is_some() == fresh.param_id.is_some() => {
                if let Some(id) = src.param_id {
                    kept_param_ids.insert(id);
                }
                let bytes = src.to_bytes().map_err(weights_error)?;
                copied_names.push(name);
                merged_tensors.push(Tensor::new(src.name.clone(), src.dtype, src.shape.to_vec(), src.param_id, bytes));
            }
            Some(_) => {
                let id = fresh.param_id.map(|_| {
                    let id = next_id;
                    next_id += 1;
                    id
                });
                let bytes = initial_bytes(&fresh)?;
                reshaped_names.push(name);
                merged_tensors.push(Tensor::new(fresh.name, fresh.dtype, fresh.shape.to_vec(), id, bytes));
            }
            None => {
                let id = fresh.param_id.map(|_| {
                    let id = next_id;
                    next_id += 1;
                    id
                });
                let bytes = initial_bytes(&fresh)?;
                added_names.push(name);
                merged_tensors.push(Tensor::new(fresh.name, fresh.dtype, fresh.shape.to_vec(), id, bytes));
            }
        }
    }
    let dropped_names: Vec<String> = source_by_name
        .keys()
        .filter(|name| !target_names.contains(name.as_str()))
        .cloned()
        .collect();

    write_pack(&temporary.0.join(WEIGHTS_FILE), merged_tensors, fresh_meta, fresh_scalars)?;
    let _ = std::fs::remove_file(&fresh_pack);

    let mut updated_files = vec![CONFIG_FILE, WEIGHTS_FILE, MIGRATION_REPORT_FILE];
    let mut optimizer_kept_ids = 0usize;
    let mut optimizer_dropped_ids = 0usize;
    let mut pending_cleared = false;
    let mut lifted_adam = BTreeSet::new();

    if has_resume {
        let opt_reader = Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
        let source_adam = AdamState {
            paths: opt_reader.metadata().clone(),
            scalars: opt_reader.scalars().clone(),
            moments: opt_reader.into_tensors().map_err(weights_error)?,
        };

        let mut adam = AdamState::default();
        for (key, value) in &source_adam.paths {
            match key.parse::<u64>() {
                Ok(id) if kept_param_ids.contains(&id) => {
                    optimizer_kept_ids += 1;
                    adam.paths.insert(key.clone(), value.clone());
                }
                Ok(_) => {
                    optimizer_dropped_ids += 1;
                }
                Err(_) => {
                    adam.paths.insert(key.clone(), value.clone());
                }
            }
        }
        for (key, value) in &source_adam.scalars {
            let keep = key
                .split_once('.')
                .and_then(|(prefix, _)| prefix.parse::<u64>().ok())
                .map_or(true, |id| kept_param_ids.contains(&id));
            if keep {
                adam.scalars.insert(key.clone(), *value);
            }
        }
        for moment in &source_adam.moments {
            if moment.param_id.map_or(true, |id| kept_param_ids.contains(&id)) {
                let bytes = moment.to_bytes().map_err(weights_error)?;
                adam.moments.push(Tensor::new(moment.name.clone(), moment.dtype, moment.shape.to_vec(), moment.param_id, bytes));
            }
        }
        for parameter in &lifted {
            if adam.copy_lifted(parameter, &source_adam)? {
                lifted_adam.insert(parameter.target_id);
            }
        }
        write_pack(&temporary.0.join(OPTIMIZER_FILE), adam.moments, adam.paths, adam.scalars)?;
        super::super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
        let mut resume_value = read_json(&temporary.0.join(RESUME_FILE))?;
        if resume_value["packing_policy"].as_str() != Some(crate::train::production_packing::PACKING_POLICY) {
            resume_value["packing_policy"] = json!(crate::train::production_packing::PACKING_POLICY);
            write_json(&temporary.0.join(RESUME_FILE), &resume_value)?;
            updated_files.push(RESUME_FILE);
        }
        pending_cleared = copy_circuit_momentum(
            source,
            &temporary.0,
            config.denoiser.circuit_states,
            options.clear_pending || policy_changed,
            &device,
        )?;
        updated_files.extend([OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, MOMENTUM]);
    }

    let h159_mapped = lifted.iter().map(|parameter| json!({
        "source": parameter.source.name,
        "source_param_id": parameter.source.param_id,
        "target": parameter.target_name,
        "target_param_id": parameter.target_id,
        "adam_state_transferred": lifted_adam.contains(&parameter.target_id),
    })).collect::<Vec<_>>();
    if !h159_mapped.is_empty() || h159.add_terminal_relay {
        manifest.ablation_switches.insert("encoder_bridge_upgrade".into(), "h159_untied_banks_four_definition_heads_final_relay".into());
    }
    let report = json!({
        "source_manifest_sha256": hash,
        "optimizer_steps": manifest.optimizer_steps,
        "copied_tensors": copied_names.len(),
        "reset_tensors": reset_names,
        "added_tensors": added_names,
        "reshaped_tensors": reshaped_names,
        "dropped_tensors": dropped_names,
        "optimizer_kept_param_ids": optimizer_kept_ids,
        "optimizer_dropped_param_ids": optimizer_dropped_ids,
        "policy_changed": policy_changed,
        "pending_circuit_cleared": pending_cleared,
        "h159_mapped_tensors": h159_mapped,
        "h159_new_terminal_relay_tensors": if h159.add_terminal_relay { &TERMINAL_RELAY[..] } else { &[] },
    });
    write_json(&temporary.0.join(MIGRATION_REPORT_FILE), &report)?;
    update_files(&temporary.0, &mut manifest, &updated_files)?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
    unchanged(source, &original, &hash)?;
    closed_bundle(&temporary.0)?;
    if has_resume {
        verified_training_resume(&temporary.0, &manifest)?;
    }
    super::super::checkpoint_bundle::load_bundle(&temporary.0, &device)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0, target)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::production_circuit_optimizer::CircuitMomentum;

    fn tensor(name: &str, id: u64, shape: &[usize], values: &[f32]) -> Tensor {
        bridge::from_data(TensorData::new(values.to_vec(), shape.to_vec()), name.into(), Some(id))
    }

    fn values(tensor: &Tensor) -> Vec<f32> {
        bridge::to_data(tensor).unwrap().to_vec::<f32>().unwrap()
    }

    #[test]
    fn h159_migrate_preserves_bridge_weights_and_adam_clocks_cpu() {
        let source = [
            tensor(SHARED_BANK, 1, &[1, 2], &[-0.0, 0.75]),
            tensor(DEFINITION_SCORES[0], 2, &[2, 1], &[-0.5, 1.0]),
            tensor(DEFINITION_SCORES[1], 3, &[1], &[0.25]),
        ].into_iter().map(|t| (t.name.clone(), t)).collect::<BTreeMap<_, _>>();
        let target = [
            tensor(BANK_WEIGHTS[0], 11, &[1, 2], &[0.0; 2]),
            tensor(BANK_WEIGHTS[1], 12, &[1, 2], &[0.0; 2]),
            tensor(DEFINITION_SCORES[0], 13, &[2, 4], &[0.0; 8]),
            tensor(DEFINITION_SCORES[1], 14, &[4], &[0.0; 4]),
            tensor(TERMINAL_RELAY[0], 15, &[2, 2], &[0.125; 4]),
            tensor(TERMINAL_RELAY[1], 16, &[2], &[0.5; 2]),
            tensor(TERMINAL_RELAY[2], 17, &[2, 2], &[0.5; 4]),
            tensor(TERMINAL_RELAY[3], 18, &[2], &[0.5; 2]),
        ];
        let plan = H159Plan::new(&source, &target, true).unwrap();
        assert!(plan.add_terminal_relay);
        assert_eq!(plan.lifts.len(), 4);
        let mut source_adam = AdamState::default();
        for name in [SHARED_BANK, DEFINITION_SCORES[0]] {
            let weight = &source[name];
            let id = weight.param_id.unwrap();
            source_adam.paths.insert(id.to_string(), name.into());
            source_adam.scalars.insert(format!("{id}.__rank"), Scalar::from(weight.shape.len()));
            source_adam.scalars.insert(format!("{id}.momentum.time"), Scalar::from(id as usize + 8));
            for (field, values) in [
                ("momentum.moment_1", [0.125, -0.5]),
                ("momentum.moment_2", [0.25, 0.75]),
                ("momentum.max_moment_2", [0.5, 1.0]),
            ] {
                source_adam.moments.push(tensor(&format!("{id}.{field}"), id, &weight.shape, &values));
            }
        }

        let mut model = Vec::new();
        let mut adam = AdamState::default();
        for fresh in &target {
            let id = fresh.param_id.unwrap();
            if let Some(&(source, transfer)) = plan.lifts.get(fresh.name.as_str()) {
                let parameter = LiftedParameter {
                    source,
                    target_name: fresh.name.clone(),
                    target_id: id,
                    target_shape: fresh.shape.to_vec(),
                    transfer,
                };
                model.push(parameter.tensor().unwrap());
                assert_eq!(
                    adam.copy_lifted(&parameter, &source_adam).unwrap(),
                    fresh.name != DEFINITION_SCORES[1],
                );
            } else {
                model.push(Tensor::new(fresh.name.clone(), fresh.dtype, fresh.shape.to_vec(), Some(id),
                    initial_bytes(fresh).unwrap()));
            }
        }
        let bundle = TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let path = bundle.0.join(OPTIMIZER_FILE);
        write_pack(&path, adam.moments, adam.paths, adam.scalars).unwrap();
        let reader = Reader::from_file_exact(&path).unwrap();
        let (paths, scalars) = (reader.metadata().clone(), reader.scalars().clone());
        let moments = reader.into_tensors().unwrap();
        super::super::super::checkpoint_bundle::validate_optimizer_inventory(
            &model, &moments, &paths, &scalars,
        ).unwrap();
        assert_eq!(paths.keys().cloned().collect::<Vec<_>>(), ["11", "12", "13"]);
        for (id, clock) in [(11, 9), (12, 9), (13, 10)] {
            assert_eq!(usize::try_from(scalars[&format!("{id}.momentum.time")]).unwrap(), clock);
        }
        let moment = |id, role| values(moments.iter().find(|t| t.name == format!("{id}.{role}")).unwrap());
        assert_eq!(moment(11, "momentum.moment_1"), [0.125, -0.5]);
        assert_eq!(moment(12, "momentum.moment_2"), [0.25, 0.75]);
        assert_eq!(moment(13, "momentum.max_moment_2"), [vec![0.5; 4], vec![1.0; 4]].concat());
        for map in &model[..2] {
            assert_eq!(&map.to_bytes().unwrap()[..], &source[SHARED_BANK].to_bytes().unwrap()[..]);
        }
        assert_eq!(values(&model[2]), [vec![-0.5; 4], vec![1.0; 4]].concat());
        assert_eq!(values(&model[3]), [0.25; 4]);
        for index in 4..6 {
            assert_eq!(values(&model[index]), values(&target[index]));
        }
        for output in &model[6..] {
            assert!(output.to_bytes().unwrap().iter().all(|&byte| byte == 0));
        }
        let migrated = model.into_iter().map(|t| (t.name.clone(), t)).collect();
        let second = H159Plan::new(&migrated, &target, true).unwrap();
        assert!(second.lifts.is_empty() && !second.add_terminal_relay);
    }

    #[test]
    fn h159_migrate_rejects_partial_native_tensor_groups_cpu() {
        let mut target = vec![
            tensor(BANK_WEIGHTS[0], 11, &[1, 2], &[0.0; 2]),
            tensor(BANK_WEIGHTS[1], 12, &[1, 2], &[0.0; 2]),
            tensor(DEFINITION_SCORES[0], 13, &[2, 4], &[0.0; 8]),
            tensor(DEFINITION_SCORES[1], 14, &[4], &[0.0; 4]),
        ];
        target.extend(TERMINAL_RELAY.iter().enumerate().map(|(index, name)| {
            tensor(name, index as u64 + 15, &[2], &[0.0; 2])
        }));
        let mut source = target.iter().map(|t| (t.name.clone(), t.clone())).collect::<BTreeMap<_, _>>();
        for name in [BANK_WEIGHTS[0], DEFINITION_SCORES[1], TERMINAL_RELAY[0]] {
            let removed = source.remove(name).unwrap();
            assert!(H159Plan::new(&source, &target, true).is_err(), "accepted missing {name}");
            source.insert(name.into(), removed);
        }
    }

    #[test]
    fn circuit_momentum_migration_initializes_only_an_absent_file_cpu() {
        let parent = std::env::temp_dir();
        let source = TemporaryBundle::new(&parent).unwrap();
        let target = TemporaryBundle::new(&parent).unwrap();
        let device = burn::prelude::Device::ndarray();

        assert!(copy_circuit_momentum(&source.0, &target.0, 2, false, &device).unwrap());
        assert!(CircuitMomentum::load(&target.0, 2, &device).is_ok());

        let corrupt = source.0.join(MOMENTUM);
        std::fs::write(&corrupt, b"invalid momentum pack").unwrap();
        let rejected = TemporaryBundle::new(&parent).unwrap();
        let error = copy_circuit_momentum(&source.0, &rejected.0, 2, false, &device).unwrap_err();
        assert!(error.to_string().contains("circuit momentum load"), "{error}");
        assert!(!rejected.0.join(MOMENTUM).exists());
        assert_eq!(std::fs::read(corrupt).unwrap().as_slice(), b"invalid momentum pack");
    }
}
