//! Generic schema-aware checkpoint migration (`convert_bundle migrate`).
//!
//! Copies every target parameter that exists in the source bundle with matching `(name, shape, dtype)`
//! byte-for-byte along with its `ParamId` and AdamW moments/clock; initializes any newly added,
//! reshaped, or explicitly `--reset` parameter from a fresh target model with a non-colliding
//! `ParamId` and omitted Adam state; drops obsolete source parameters and their optimizer entries;
//! optionally clears unfinished `pending.*` Eq. (9) circuit flows while preserving completed circuit
//! momentum; updates policy metadata to the current binary; and validates strictly via `load_bundle`.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use burn::module::Module;
use burn::store::{BurnpackStore, ModuleSnapshot, burn_pack::{Reader, Tensor}};
use serde_json::{Value, json};

use super::*;
use super::super::checkpoint_bundle::{validate_native_circuit_momentum, verified_training_resume};
use super::super::production_checkpoint::{OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, RESUME_FILE};
use super::super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE as MOMENTUM;

pub const MIGRATION_REPORT_FILE: &str = "migration_report.json";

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

    for fresh in fresh_tensors {
        let name = fresh.name.clone();
        if reset_set.contains(name.as_str()) {
            let id = fresh.param_id.map(|_| {
                let id = next_id;
                next_id += 1;
                id
            });
            let bytes = fresh.to_bytes().map_err(weights_error)?;
            reset_names.push(name);
            merged_tensors.push(Tensor::new(fresh.name, fresh.dtype, fresh.shape.to_vec(), id, bytes));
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
                let bytes = fresh.to_bytes().map_err(weights_error)?;
                reshaped_names.push(name);
                merged_tensors.push(Tensor::new(fresh.name, fresh.dtype, fresh.shape.to_vec(), id, bytes));
            }
            None => {
                let id = fresh.param_id.map(|_| {
                    let id = next_id;
                    next_id += 1;
                    id
                });
                let bytes = fresh.to_bytes().map_err(weights_error)?;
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

    if has_resume {
        let opt_reader = Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
        let source_paths = opt_reader.metadata().clone();
        let source_scalars = opt_reader.scalars().clone();
        let source_moments = opt_reader.into_tensors().map_err(weights_error)?;

        let mut kept_paths = BTreeMap::new();
        for (key, value) in source_paths {
            match key.parse::<u64>() {
                Ok(id) if kept_param_ids.contains(&id) => {
                    optimizer_kept_ids += 1;
                    kept_paths.insert(key, value);
                }
                Ok(_) => {
                    optimizer_dropped_ids += 1;
                }
                Err(_) => {
                    kept_paths.insert(key, value);
                }
            }
        }
        let mut kept_scalars = BTreeMap::new();
        for (key, value) in source_scalars {
            let keep = key
                .split_once('.')
                .and_then(|(prefix, _)| prefix.parse::<u64>().ok())
                .map_or(true, |id| kept_param_ids.contains(&id));
            if keep {
                kept_scalars.insert(key, value);
            }
        }
        let mut kept_moments = Vec::new();
        for moment in source_moments {
            if moment.param_id.map_or(true, |id| kept_param_ids.contains(&id)) {
                let bytes = moment.to_bytes().map_err(weights_error)?;
                kept_moments.push(Tensor::new(moment.name, moment.dtype, moment.shape.to_vec(), moment.param_id, bytes));
            }
        }
        write_pack(&temporary.0.join(OPTIMIZER_FILE), kept_moments, kept_paths, kept_scalars)?;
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
