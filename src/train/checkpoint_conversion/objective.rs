//! A change of the objective identity (T09 weighting, H120 random-draw placement, then H125
//! source-ordered prefix diffusion + non-negative softplus soft_evidence, keeping REVERSE_POLICY
//! unchanged) leaves parameter shapes and completed optimizer steps alone. On H125 migration,
//! denoiser.soft_evidence is unconditionally reset to [0.0, 0.0] (effective softplus(0) = ln 2)
//! with its Adam moments and step clock zeroed so inverted negative values cannot persist; every
//! other weight and Adam moment stays byte-identical, completed circuit momentum stays, and
//! unfinished pending Eq. (9) flows clear.
use super::*;
use super::super::checkpoint_bundle::{validate_native_circuit_momentum, verified_training_resume};
use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
pub(super) use super::super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE as MOMENTUM;

/// The inverse-time weight on every target of a forward row (before T09).
pub(crate) const WHOLE_ROW_POLICY: &str = "eq7_document_clean_joint_trusted_preopening_count_inverse_t_two_pass_own_trajectory_v12";
/// Active H110 held-vs-selected place-competition reverse policy (preserved unchanged in H125).
pub(crate) const HELD_COMPETITION_REVERSE_POLICY: &str = crate::config::REVERSE_POLICY;
/// Killed H123 temperature-0.1 Bayes LOO reverse policy (explicitly refused by `load_bundle()`).
pub(crate) const KILLED_H123_REVERSE_POLICY: &str = "slot_born_count_law_openings_local_empty_joint_draw_bayes_loo_revision_v2";
/// Killed H124 sorted-births reverse policy (explicitly refused by `load_bundle()`).
pub(crate) const KILLED_H124_REVERSE_POLICY: &str = "slot_born_count_law_openings_local_empty_joint_draw_ordered_births_v2";
/// Facts placed on opened slots by cost matching under the model's detached marginals (before H120).
pub(crate) const MATCHED_PLACEMENT_POLICY: &str = "slot_born_one_to_one_alias_matching_after_opening_v1";
/// Facts placed on opened slots by random lifetime order (H120, killed; conversion source for H123).
pub(crate) const H120_PLACEMENT_POLICY: &str = "slot_born_forward_draw_placement_agreeing_slots_keep_their_fact_v2";
/// The D9 report whose fixed and re-matched slots came from cost matching (before H120).
const MATCHED_REPORT_POLICY: &str = "slot_born_first_settled_terminal_readouts_fixed_and_rematched_gold_log_p_v1";
/// The D9 report whose fixed and re-matched slots came from H120 random-lifetime placement.
const H120_REPORT_POLICY: &str = "slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_training_placement_cost_matched_beside_v2";
const SOFT_EVIDENCE_PARAMETER: &str = "denoiser.soft_evidence";

/// Rewrite stored objective/reverse identities as the current ones, in config and manifest, for the
/// v15 and v17 conversions (`count_inputs`, `count_baseline` and its reader): their sources record
/// placement by cost matching, the held-competition reverse rule, the cost-matched report and the
/// whole-row weighting.
pub(crate) fn upgrade_objective(config: &mut Value, manifest: &mut BundleManifest) -> Result<String, BundleError> {
    let upgraded = upgrade(
        config,
        manifest,
        &[WHOLE_ROW_POLICY],
        "the whole-row joint weighting policy",
        &[MATCHED_PLACEMENT_POLICY],
        &[MATCHED_REPORT_POLICY],
    )?;
    Ok(upgraded.0)
}

/// The rewrite for a source under one of the accepted source policy sets.
fn upgrade(
    config: &mut Value,
    manifest: &mut BundleManifest,
    weightings: &[&str],
    named_weighting: &str,
    completions: &[&str],
    reports: &[&str],
) -> Result<(String, String, String, String), BundleError> {
    let weighting = config["train"]["joint_weighting_policy"].clone();
    if !weighting.as_str().is_some_and(|source| weightings.contains(&source))
        || manifest.ablation_switches.get("joint_weighting_policy") != Some(&weighting.to_string()) {
        return Err(invalid(format!("source must record {named_weighting} in config and manifest")));
    }
    let reverse = config["reverse_policy"].as_str().unwrap_or_default().to_owned();
    if reverse != HELD_COMPETITION_REVERSE_POLICY
        || manifest.ablation_switches.get("reverse_policy").map(String::as_str) != Some(HELD_COMPETITION_REVERSE_POLICY) {
        return Err(invalid("source must record the pre-H123 reverse policy in config and manifest"));
    }
    let completion = config["completion_policy"].as_str().unwrap_or_default().to_owned();
    if !completions.contains(&completion.as_str())
        || manifest.ablation_switches.get("completion_policy").map(String::as_str) != Some(completion.as_str()) {
        return Err(invalid("source must record an accepted pre-H123 completion policy in config and manifest"));
    }
    let report = config["report_policy"].as_str().unwrap_or_default().to_owned();
    if !reports.contains(&report.as_str())
        || manifest.ablation_switches.get("report_policy").map(String::as_str) != Some(report.as_str()) {
        return Err(invalid("source must record an accepted pre-H123 report policy in config and manifest"));
    }
    config["train"]["joint_weighting_policy"] = json!(crate::config::JOINT_WEIGHTING_POLICY);
    config["reverse_policy"] = json!(crate::config::REVERSE_POLICY);
    config["completion_policy"] = json!(crate::config::COMPLETION_POLICY);
    config["report_policy"] = json!(crate::config::REPORT_POLICY);
    manifest.ablation_switches.insert("joint_weighting_policy".into(), json!(crate::config::JOINT_WEIGHTING_POLICY).to_string());
    manifest.ablation_switches.insert("reverse_policy".into(), crate::config::REVERSE_POLICY.into());
    manifest.ablation_switches.insert("completion_policy".into(), crate::config::COMPLETION_POLICY.into());
    manifest.ablation_switches.insert("report_policy".into(), crate::config::REPORT_POLICY.into());
    Ok((weighting.as_str().unwrap_or_default().to_owned(), reverse, completion, report))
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

/// Reset `denoiser.soft_evidence` to [0.0, 0.0] (effective softplus(0) = ln 2) while keeping every
/// other tensor byte-identical, and zero its Adam moments and local step clock.
fn reset_soft_evidence(source: &Path, target: &Path) -> Result<(usize, u64, Vec<String>, Option<usize>), BundleError> {
    let reader = Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata, scalars) = (reader.metadata().clone(), reader.scalars().clone());
    let mut tensors = Vec::new();
    let mut identical = 0usize;
    let mut soft_evidence_id = None;
    for tensor in reader.into_tensors().map_err(weights_error)? {
        if tensor.name == SOFT_EVIDENCE_PARAMETER {
            let id = tensor.param_id.ok_or_else(|| invalid("denoiser.soft_evidence lacks a parameter ID"))?;
            let byte_len = tensor.byte_len();
            soft_evidence_id = Some(id);
            tensors.push(Tensor::new(
                tensor.name,
                tensor.dtype,
                tensor.shape.to_vec(),
                tensor.param_id,
                burn::tensor::Bytes::from_bytes_vec(vec![0; byte_len]),
            ));
        } else {
            identical += 1;
            tensors.push(tensor);
        }
    }
    let soft_evidence_id = soft_evidence_id.ok_or_else(|| invalid("source model.bpk lacks denoiser.soft_evidence"))?;
    write_pack(&target.join(WEIGHTS_FILE), tensors, metadata, scalars)?;

    let optimizer = Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (paths, mut clocks) = (optimizer.metadata().clone(), optimizer.scalars().clone());
    let (mut moments, mut zeroed) = (Vec::new(), Vec::new());
    for moment in optimizer.into_tensors().map_err(weights_error)? {
        if moment.param_id != Some(soft_evidence_id) {
            moments.push(moment);
            continue;
        }
        let length = moment.byte_len();
        zeroed.push(moment.name.clone());
        moments.push(Tensor::new(
            moment.name,
            moment.dtype,
            moment.shape.to_vec(),
            moment.param_id,
            burn::tensor::Bytes::from_bytes_vec(vec![0; length]),
        ));
    }
    let clock_key = format!("{soft_evidence_id}.momentum.time");
    let previous_clock = if let Some(clock) = clocks.get_mut(&clock_key) {
        let prev = usize::try_from(*clock).map_err(invalid)?;
        *clock = Scalar::from(0usize);
        Some(prev)
    } else {
        None
    };
    write_pack(&target.join(OPTIMIZER_FILE), moments, paths, clocks)?;
    super::super::production_checkpoint::write_optimizer_inventory(target)?;
    Ok((identical, soft_evidence_id, zeroed, previous_clock))
}

pub fn convert_objective(source: &Path, target: &Path, expected_manifest_sha256: &str) -> Result<Value, BundleError> {
    const REPORT: &str = "objective_conversion.json";
    let hash = checksum(&source.join(MANIFEST_FILE))?;
    if hash != expected_manifest_sha256 { return Err(invalid("source manifest differs from the pinned conversion input")); }
    let original = closed_bundle(source)?;
    let mut manifest = original.clone();
    let mut value = read_json(&source.join(CONFIG_FILE))?;
    let (source_weighting, source_reverse, source_completion, source_report) = upgrade(
        &mut value,
        &mut manifest,
        &[WHOLE_ROW_POLICY, crate::config::JOINT_WEIGHTING_POLICY],
        "the whole-row or the current joint weighting policy",
        &[MATCHED_PLACEMENT_POLICY, H120_PLACEMENT_POLICY],
        &[MATCHED_REPORT_POLICY, H120_REPORT_POLICY],
    )?;
    let config = RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    for (key, expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) { return Err(invalid(format!("source policy differs: {key}"))); }
    }
    verified_training_resume(source, &original)?;
    let temporary = new_output(source, target)?;
    copy_members(source, &temporary.0, &original, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, MOMENTUM])?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;
    let (identical_tensors, soft_evidence_id, zeroed_moments, previous_clock) = reset_soft_evidence(source, &temporary.0)?;
    copy_completed_flows(source, &temporary.0, config.denoiser.circuit_states)?;
    let report = json!({
        "source_manifest_sha256": hash,
        "source": {
            "joint_weighting_policy": source_weighting,
            "reverse_policy": source_reverse,
            "completion_policy": source_completion,
            "report_policy": source_report
        },
        "target": {
            "joint_weighting_policy": crate::config::JOINT_WEIGHTING_POLICY,
            "reverse_policy": crate::config::REVERSE_POLICY,
            "completion_policy": crate::config::COMPLETION_POLICY,
            "report_policy": crate::config::REPORT_POLICY
        },
        "optimizer_steps": manifest.optimizer_steps,
        "identical_model_tensors": identical_tensors,
        "reset_soft_evidence": {
            "parameter": SOFT_EVIDENCE_PARAMETER,
            "param_id": soft_evidence_id,
            "raw_value": [0.0, 0.0],
            "effective_softplus_value": [2.0f64.ln(), 2.0f64.ln()],
            "zeroed_adam_moments": zeroed_moments,
            "previous_adam_clock": previous_clock
        },
        "pending_circuit_batch": "cleared",
        "completed_momentum": "preserved"
    });
    write_json(&temporary.0.join(REPORT), &report)?;
    update_files(&temporary.0, &mut manifest, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, MOMENTUM, REPORT])?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
    unchanged(source, &original, &hash)?;
    closed_bundle(&temporary.0)?;
    verified_training_resume(&temporary.0, &manifest)?;
    super::super::checkpoint_bundle::load_bundle(&temporary.0, &burn::prelude::Device::ndarray())?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0, target)?;
    Ok(report)
}
