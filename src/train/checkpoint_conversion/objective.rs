//! A change of the objective's identity (the T09 weighting, then H120's placement by the forward
//! draw) leaves parameter shapes and completed optimizer steps alone. An unfinished Eq. (9) batch
//! holds statistics of the source objective, not optimizer history.
use super::*;
use super::super::checkpoint_bundle::{validate_native_circuit_momentum, verified_training_resume};
pub(super) use super::super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE as MOMENTUM;

/// The inverse-time weight on every target of a forward row (before T09).
pub(crate) const WHOLE_ROW_POLICY: &str = "eq7_document_clean_joint_trusted_preopening_count_inverse_t_two_pass_own_trajectory_v12";
/// Facts placed on opened slots by cost matching under the model's detached marginals (before H120).
pub(crate) const MATCHED_PLACEMENT_POLICY: &str = "slot_born_one_to_one_alias_matching_after_opening_v1";
/// The D9 report whose fixed and re-matched slots came from that cost matching (before H120).
const MATCHED_REPORT_POLICY: &str = "slot_born_first_settled_terminal_readouts_fixed_and_rematched_gold_log_p_v1";

/// Rewrite a stored objective identity as the current one, in config and manifest. A source
/// records placement by cost matching and the report that followed it, with either joint
/// weighting such a bundle was saved under: the whole-row one or the current one. Returns the
/// source's joint weighting.
pub(crate) fn upgrade_objective(config: &mut Value, manifest: &mut BundleManifest) -> Result<String, BundleError> {
    let weighting = config["train"]["joint_weighting_policy"].clone();
    if ![Some(WHOLE_ROW_POLICY), Some(crate::config::JOINT_WEIGHTING_POLICY)].contains(&weighting.as_str())
        || manifest.ablation_switches.get("joint_weighting_policy") != Some(&weighting.to_string()) {
        return Err(invalid("source must record the whole-row or the current joint weighting policy in config and manifest"));
    }
    if config["completion_policy"].as_str() != Some(MATCHED_PLACEMENT_POLICY)
        || manifest.ablation_switches.get("completion_policy").map(String::as_str) != Some(MATCHED_PLACEMENT_POLICY) {
        return Err(invalid("source must record placement by cost matching in config and manifest"));
    }
    if config["report_policy"].as_str() != Some(MATCHED_REPORT_POLICY)
        || manifest.ablation_switches.get("report_policy").map(String::as_str) != Some(MATCHED_REPORT_POLICY) {
        return Err(invalid("source must record the cost-matched report policy in config and manifest"));
    }
    config["train"]["joint_weighting_policy"] = json!(crate::config::JOINT_WEIGHTING_POLICY);
    config["completion_policy"] = json!(crate::config::COMPLETION_POLICY);
    config["report_policy"] = json!(crate::config::REPORT_POLICY);
    manifest.ablation_switches.insert("joint_weighting_policy".into(), json!(crate::config::JOINT_WEIGHTING_POLICY).to_string());
    manifest.ablation_switches.insert("completion_policy".into(), crate::config::COMPLETION_POLICY.into());
    manifest.ablation_switches.insert("report_policy".into(), crate::config::REPORT_POLICY.into());
    Ok(weighting.as_str().unwrap_or_default().to_owned())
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
    let source_weighting = upgrade_objective(&mut value, &mut manifest)?;
    let config = RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    for (key, expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) { return Err(invalid(format!("source policy differs: {key}"))); }
    }
    verified_training_resume(source, &original)?;
    let temporary = new_output(source, target)?;
    copy_members(source, &temporary.0, &original, &[CONFIG_FILE, MOMENTUM])?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;
    copy_completed_flows(source, &temporary.0, config.denoiser.circuit_states)?;
    let report = json!({"source_manifest_sha256": hash,
        "source": {"joint_weighting_policy": source_weighting, "completion_policy": MATCHED_PLACEMENT_POLICY, "report_policy": MATCHED_REPORT_POLICY},
        "target": {"joint_weighting_policy": crate::config::JOINT_WEIGHTING_POLICY, "completion_policy": crate::config::COMPLETION_POLICY,
            "report_policy": crate::config::REPORT_POLICY},
        "optimizer_steps": manifest.optimizer_steps, "pending_circuit_batch": "cleared", "completed_momentum": "preserved"});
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
