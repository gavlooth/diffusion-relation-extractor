//! The T09 change leaves parameter shapes and completed optimizer steps alone. An unfinished
//! Eq. (9) batch contains weighted statistics from the old loss, not optimizer history.
use super::*;
use super::super::checkpoint_bundle::{validate_native_circuit_momentum, verified_training_resume};
pub(super) use super::super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE as MOMENTUM;

pub(crate) const WHOLE_ROW_POLICY: &str = "eq7_document_clean_joint_trusted_preopening_count_inverse_t_two_pass_own_trajectory_v12";

pub(crate) fn upgrade_weighting(config: &mut Value, manifest: &mut BundleManifest) -> Result<(), BundleError> {
    let policy = &mut config["train"]["joint_weighting_policy"];
    if policy.as_str() != Some(WHOLE_ROW_POLICY) || manifest.ablation_switches.get("joint_weighting_policy") != Some(&policy.to_string()) {
        return Err(invalid("source must record the whole-row inverse-time policy in config and manifest"));
    }
    *policy = json!(crate::config::JOINT_WEIGHTING_POLICY);
    manifest.ablation_switches.insert("joint_weighting_policy".into(), policy.to_string());
    Ok(())
}

pub(super) fn clear_pending(tensors: &mut [Tensor]) {
    for tensor in tensors.iter_mut().filter(|t| t.name.starts_with("pending.")) {
        *tensor = Tensor::new(tensor.name.clone(), tensor.dtype, tensor.shape.to_vec(), tensor.param_id,
            burn::tensor::Bytes::from_bytes_vec(vec![0; tensor.byte_len()]));
    }
}

pub(super) fn copy_completed_flows(source: &Path, target: &Path, states: usize) -> Result<(), BundleError> {
    let reader = Reader::from_file_exact(source.join(MOMENTUM)).map_err(weights_error)?;
    let (meta, scalars) = (reader.metadata().clone(), reader.scalars().clone());
    let mut tensors = reader.into_tensors().map_err(weights_error)?;
    validate_native_circuit_momentum(&tensors, states)?;
    for tensor in tensors.iter().filter(|t| t.name.starts_with("pending.")) {
        if tensor.to_bytes().map_err(weights_error)?.iter().any(|&byte| byte != 0) {
            clear_pending(&mut tensors);
            return write_pack(&target.join(MOMENTUM), tensors, meta, scalars);
        }
    }
    std::fs::copy(source.join(MOMENTUM), target.join(MOMENTUM)).map_err(|e| io(&target.join(MOMENTUM), e))?;
    Ok(())
}

pub fn convert_objective(source: &Path, target: &Path, expected_manifest_sha256: &str) -> Result<Value, BundleError> {
    const REPORT: &str = "objective_conversion.json";
    let hash = checksum(&source.join(MANIFEST_FILE))?;
    if hash != expected_manifest_sha256 { return Err(invalid("source manifest differs from the pinned conversion input")); }
    let original = closed_bundle(source)?;
    let mut manifest = original.clone();
    let mut value = read_json(&source.join(CONFIG_FILE))?;
    upgrade_weighting(&mut value, &mut manifest)?;
    let config = RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    for (key, expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) { return Err(invalid(format!("source policy differs: {key}"))); }
    }
    verified_training_resume(source, &original)?;
    let temporary = new_output(source, target)?;
    copy_members(source, &temporary.0, &original, &[CONFIG_FILE, MOMENTUM])?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;
    copy_completed_flows(source, &temporary.0, config.denoiser.circuit_states)?;
    let report = json!({"source_manifest_sha256": hash, "old_policy": WHOLE_ROW_POLICY,
        "new_policy": crate::config::JOINT_WEIGHTING_POLICY, "optimizer_steps": manifest.optimizer_steps,
        "pending_circuit_batch": "cleared", "completed_momentum": "preserved"});
    write_json(&temporary.0.join(REPORT), &report)?;
    update_files(&temporary.0, &mut manifest, &[CONFIG_FILE, MOMENTUM, REPORT])?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
    unchanged(source, &original, &hash)?;
    closed_bundle(&temporary.0)?;
    super::super::checkpoint_bundle::load_bundle(&temporary.0, &burn::prelude::Device::ndarray())?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0, target)?;
    Ok(report)
}
