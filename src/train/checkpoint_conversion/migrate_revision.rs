use super::{
    AdamState, BTreeMap, BTreeSet, BundleError, CONFIG_FILE, MOMENTUM, OPTIMIZER_FILE, Path,
    RESUME_FILE, Reader, Tensor, Value, WEIGHTS_FILE, checksum, invalid, json, parameter_map,
    read_json, weights_error,
};

pub(super) const CIRCUIT_REVISION_MODEL: &str =
    "multilingual_semantic_relation_soft_masked_slots_born_s1024_v23";
pub(super) const BANDIT_MODEL: &str =
    "multilingual_semantic_relation_soft_masked_slots_born_s1024_v22";
pub(super) const FIELDWISE_MODEL: &str =
    "multilingual_semantic_relation_soft_masked_slots_born_s1024_v21";
/// The memory-less keep network of H165 (v24): the identity whose bundles hold `MEMORYLESS_KEEP_PARAMETERS`.
pub(super) const MEMORYLESS_KEEP_MODEL: &str =
    "multilingual_semantic_relation_soft_masked_slots_born_s1024_v24";
const MEMORYLESS_KEEP_PARAMETERS: [&str; 6] = [
    "denoiser.keep_network.first.weight",
    "denoiser.keep_network.first.bias",
    "denoiser.keep_network.second.weight",
    "denoiser.keep_network.second.bias",
    "denoiser.keep_network.output.weight",
    "denoiser.keep_network.output.bias",
];
/// The keep network with a recurrent state per slot and its scalars under one normalisation (H168,
/// v25): the identity whose bundles hold `RECURRENT_KEEP_PARAMETERS`.
pub(super) const RECURRENT_KEEP_MODEL: &str =
    "multilingual_semantic_relation_soft_masked_slots_born_s1024_v25";
const RECURRENT_KEEP_PARAMETERS: [&str; 32] = [
    "denoiser.keep_network.slot_norm.gamma",
    "denoiser.keep_network.relation_norm.gamma",
    "denoiser.keep_network.subject_norm.gamma",
    "denoiser.keep_network.object_norm.gamma",
    "denoiser.keep_network.product_norm.gamma",
    "denoiser.keep_network.difference_norm.gamma",
    "denoiser.keep_network.scalar_norm.gamma",
    "denoiser.keep_network.scalar_widen.weight",
    "denoiser.keep_network.scalar_widen.bias",
    "denoiser.keep_network.digest_first.weight",
    "denoiser.keep_network.digest_first.bias",
    "denoiser.keep_network.digest_second.weight",
    "denoiser.keep_network.digest_second.bias",
    "denoiser.keep_network.memory.update_gate.input_transform.weight",
    "denoiser.keep_network.memory.update_gate.input_transform.bias",
    "denoiser.keep_network.memory.update_gate.hidden_transform.weight",
    "denoiser.keep_network.memory.update_gate.hidden_transform.bias",
    "denoiser.keep_network.memory.reset_gate.input_transform.weight",
    "denoiser.keep_network.memory.reset_gate.input_transform.bias",
    "denoiser.keep_network.memory.reset_gate.hidden_transform.weight",
    "denoiser.keep_network.memory.reset_gate.hidden_transform.bias",
    "denoiser.keep_network.memory.new_gate.input_transform.weight",
    "denoiser.keep_network.memory.new_gate.input_transform.bias",
    "denoiser.keep_network.memory.new_gate.hidden_transform.weight",
    "denoiser.keep_network.memory.new_gate.hidden_transform.bias",
    "denoiser.keep_network.initial",
    "denoiser.keep_network.decision_first.weight",
    "denoiser.keep_network.decision_first.bias",
    "denoiser.keep_network.decision_second.weight",
    "denoiser.keep_network.decision_second.bias",
    "denoiser.keep_network.decision_output.weight",
    "denoiser.keep_network.decision_output.bias",
];
/// The v26 keep network (H170), whose scalar inputs are widened by kind.
pub(super) const SCALED_KEEP_MODEL: &str =
    "multilingual_semantic_relation_soft_masked_slots_born_s1024_v26";
const SCALED_KEEP_PARAMETERS: &[&str] = &[
    "denoiser.keep_network.slot_norm.gamma",
    "denoiser.keep_network.relation_norm.gamma",
    "denoiser.keep_network.subject_norm.gamma",
    "denoiser.keep_network.object_norm.gamma",
    "denoiser.keep_network.widen_first.0.weight",
    "denoiser.keep_network.widen_first.0.bias",
    "denoiser.keep_network.widen_first.1.weight",
    "denoiser.keep_network.widen_first.1.bias",
    "denoiser.keep_network.widen_first.2.weight",
    "denoiser.keep_network.widen_first.2.bias",
    "denoiser.keep_network.widen_first.3.weight",
    "denoiser.keep_network.widen_first.3.bias",
    "denoiser.keep_network.widen_first.4.weight",
    "denoiser.keep_network.widen_first.4.bias",
    "denoiser.keep_network.widen_second.0.weight",
    "denoiser.keep_network.widen_second.0.bias",
    "denoiser.keep_network.widen_second.1.weight",
    "denoiser.keep_network.widen_second.1.bias",
    "denoiser.keep_network.widen_second.2.weight",
    "denoiser.keep_network.widen_second.2.bias",
    "denoiser.keep_network.widen_second.3.weight",
    "denoiser.keep_network.widen_second.3.bias",
    "denoiser.keep_network.widen_second.4.weight",
    "denoiser.keep_network.widen_second.4.bias",
    "denoiser.keep_network.digest_first.weight",
    "denoiser.keep_network.digest_first.bias",
    "denoiser.keep_network.digest_second.weight",
    "denoiser.keep_network.digest_second.bias",
    "denoiser.keep_network.memory.update_gate.input_transform.weight",
    "denoiser.keep_network.memory.update_gate.input_transform.bias",
    "denoiser.keep_network.memory.update_gate.hidden_transform.weight",
    "denoiser.keep_network.memory.update_gate.hidden_transform.bias",
    "denoiser.keep_network.memory.reset_gate.input_transform.weight",
    "denoiser.keep_network.memory.reset_gate.input_transform.bias",
    "denoiser.keep_network.memory.reset_gate.hidden_transform.weight",
    "denoiser.keep_network.memory.reset_gate.hidden_transform.bias",
    "denoiser.keep_network.memory.new_gate.input_transform.weight",
    "denoiser.keep_network.memory.new_gate.input_transform.bias",
    "denoiser.keep_network.memory.new_gate.hidden_transform.weight",
    "denoiser.keep_network.memory.new_gate.hidden_transform.bias",
    "denoiser.keep_network.initial",
    "denoiser.keep_network.decision_first.weight",
    "denoiser.keep_network.decision_first.bias",
    "denoiser.keep_network.decision_second.weight",
    "denoiser.keep_network.decision_second.bias",
    "denoiser.keep_network.decision_output.weight",
    "denoiser.keep_network.decision_output.bias",
];

const SET_CHECK_PARAMETERS: &[&str] = &[
    "denoiser.keep_network.set_check_first.weight",
    "denoiser.keep_network.set_check_first.bias",
    "denoiser.keep_network.set_check_second.weight",
    "denoiser.keep_network.set_check_second.bias",
    "denoiser.keep_network.set_check_output.weight",
    "denoiser.keep_network.set_check_output.bias",
];

/// The reopen output of H172 (v28), zero in a fresh network so that it reopens nothing.
const REOPEN_PARAMETERS: &[&str] = &["denoiser.keep_network.reopen_output.weight", "denoiser.keep_network.reopen_output.bias"];

/// The keep network with the set check (H171) and the learned count prior (v27). A warm start from
/// it keeps its keep network and adds the reopen output, and the count prior's terms if the source
/// lacks them; its soft-evidence strength is already softplus.
pub(super) const SET_CHECK_MODEL: &str =
    "multilingual_semantic_relation_soft_masked_slots_born_s1024_v27";

/// Every keep tensor is fresh after a warm start from v26 or earlier, including those whose names the source shares.
pub(super) fn keep_parameters() -> impl Iterator<Item = &'static str> {
    SCALED_KEEP_PARAMETERS.iter().chain(SET_CHECK_PARAMETERS).chain(REOPEN_PARAMETERS).copied()
}

pub(super) fn is_keep_parameter(name: &str) -> bool {
    keep_parameters().any(|keep| keep == name)
}

/// The output layers are zero in a fresh keep network.
pub(super) const KEEP_OUTPUT: &[&str] = &[
    "denoiser.keep_network.decision_output.weight",
    "denoiser.keep_network.decision_output.bias",
    "denoiser.keep_network.set_check_output.weight",
    "denoiser.keep_network.set_check_output.bias",
    "denoiser.keep_network.reopen_output.weight",
    "denoiser.keep_network.reopen_output.bias",
];

/// The learned document count prior's terms (v27). A warm start adds them at the frozen H070
/// values (`slot_born::H070_*`), the values the source model computed its prior from.
const COUNT_PRIOR_PARAMETERS: &[&str] = &[
    "denoiser.count_prior_sources", "denoiser.count_prior_languages", "denoiser.count_prior_length",
];

/// The tensors a warm start from `model` adds fresh: from v27, the reopen output and the count
/// prior's terms the source lacks; from earlier models, the whole keep network and the count prior.
pub(super) fn fresh_parameters(model: Option<&str>, before: &BTreeMap<String, Tensor>) -> Vec<&'static str> {
    if model == Some(SET_CHECK_MODEL) {
        REOPEN_PARAMETERS.iter().chain(COUNT_PRIOR_PARAMETERS).copied().filter(|name| !before.contains_key(*name)).collect()
    } else {
        keep_parameters().chain(COUNT_PRIOR_PARAMETERS.iter().copied()).collect()
    }
}

/// The raw soft-evidence strengths per family (relation, endpoint). Up to v26 the strength was
/// κ = 9σ(raw − ln(9/ln 2 − 1)); since v27 it is κ = softplus(raw). A warm start from v26 or
/// earlier rewrites each saved raw value so that its strength is unchanged.
pub(super) const SOFT_EVIDENCE: &str = "denoiser.soft_evidence";

/// The v27 raw value, ln(exp(κ) − 1), of the strength κ that the raw value `raw` gave up to v26.
pub(super) fn softplus_evidence_raw(raw: f64) -> f64 {
    let offset = (9.0 / std::f64::consts::LN_2 - 1.0).ln();
    let strength = 9.0 / (1.0 + (offset - raw).exp());
    strength.exp_m1().ln()
}

/// The parameters an earlier model's warm start drops; `None` for any other source.
pub(super) fn retired_parameters(model: Option<&str>) -> Option<&'static [&'static str]> {
    match model {
        Some(SET_CHECK_MODEL) => Some(&[]),
        Some(SCALED_KEEP_MODEL) => Some(SCALED_KEEP_PARAMETERS),
        Some(RECURRENT_KEEP_MODEL) => Some(&RECURRENT_KEEP_PARAMETERS),
        Some(MEMORYLESS_KEEP_MODEL) => Some(&MEMORYLESS_KEEP_PARAMETERS),
        Some(CIRCUIT_REVISION_MODEL) => Some(&[]),
        Some(BANDIT_MODEL) => Some(&[
            "denoiser.revision_in.weight",
            "denoiser.revision_in.bias",
            "denoiser.revision_hidden.weight",
            "denoiser.revision_hidden.bias",
            "denoiser.revision_out.weight",
            "denoiser.revision_out.bias",
        ]),
        Some(FIELDWISE_MODEL) => Some(&[
            "denoiser.remask_in.weight",
            "denoiser.remask_in.bias",
            "denoiser.remask_hidden.weight",
            "denoiser.remask_hidden.bias",
            "denoiser.remask_out.weight",
            "denoiser.remask_out.bias",
        ]),
        _ => None,
    }
}

fn require_same_tensor(before: &Tensor, after: &Tensor) -> Result<(), BundleError> {
    if before.name != after.name
        || before.shape != after.shape
        || before.dtype != after.dtype
        || before.param_id != after.param_id
        || before.to_bytes().map_err(weights_error)?[..]
            != after.to_bytes().map_err(weights_error)?[..]
    {
        return Err(invalid(format!(
            "revision retirement changed payload for {}",
            before.name
        )));
    }
    Ok(())
}

/// The source's tensors that the target no longer holds must be exactly the retired ones it does not
/// reuse by name; unless the source is v27 (`SET_CHECK_MODEL`), every keep network tensor the source
/// holds must be retired (a keep network is replaced whole, its same-name tensors included); every
/// target tensor the source lacks must be one of `fresh`.
pub(super) fn verify_schema(
    before: &BTreeMap<String, Tensor>,
    target_names: &BTreeSet<String>,
    retired_names: &[&str],
    fresh: &[&str],
    keeps_keep_network: bool,
) -> Result<(), BundleError> {
    let removed = before
        .keys()
        .filter(|name| !target_names.contains(*name))
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let retired_gone = retired_names.iter().copied().filter(|name| !target_names.contains(*name)).collect::<BTreeSet<_>>();
    if removed != retired_gone {
        return Err(invalid(format!(
            "revision retirement found unexpected removed tensors: {removed:?}"
        )));
    }
    if let Some(name) = before.keys().find(|name| !keeps_keep_network && name.starts_with("denoiser.keep_network.") && !retired_names.contains(&name.as_str())) {
        return Err(invalid(format!("warm start keeps the earlier keep network tensor {name}")));
    }
    if let Some(name) = target_names
        .iter()
        .find(|name| !before.contains_key(*name) && !fresh.contains(&name.as_str()))
    {
        return Err(invalid(format!(
            "revision retirement source lacks shared tensor {name}"
        )));
    }
    if let Some(name) = fresh.iter().copied()
        .find(|name| (before.contains_key(*name) && !retired_names.contains(name)) || !target_names.contains(*name))
    {
        return Err(invalid(format!(
            "warm start does not add fresh tensor {name}"
        )));
    }
    Ok(())
}

fn verify_adam(
    source: &Path,
    target: &Path,
    retired_ids: &BTreeSet<u64>,
) -> Result<Vec<u64>, BundleError> {
    let before = AdamState::read(&source.join(OPTIMIZER_FILE))?;
    let after = AdamState::read(&target.join(OPTIMIZER_FILE))?;
    let keep_id = |key: &str| {
        key.parse::<u64>()
            .map_or(true, |id| !retired_ids.contains(&id))
    };
    if before
        .paths
        .iter()
        .filter(|(key, _)| keep_id(key))
        .ne(after.paths.iter())
        || before
            .scalars
            .iter()
            .filter(|(key, _)| keep_id(key.split('.').next().unwrap()))
            .ne(after.scalars.iter())
    {
        return Err(invalid(
            "revision retirement changed shared Adam paths or clocks",
        ));
    }
    let moments = after
        .moments
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect::<BTreeMap<_, _>>();
    let mut shared_moments = 0;
    for tensor in &before.moments {
        if tensor.param_id.is_some_and(|id| retired_ids.contains(&id)) {
            continue;
        }
        let same = moments
            .get(tensor.name.as_str())
            .ok_or_else(|| invalid(format!("missing shared Adam moment {}", tensor.name)))?;
        require_same_tensor(tensor, same)?;
        shared_moments += 1;
    }
    if after.moments.len() != shared_moments {
        return Err(invalid(
            "revision retirement changed the shared Adam moment inventory",
        ));
    }
    for file in [RESUME_FILE, MOMENTUM] {
        if checksum(&source.join(file))? != checksum(&target.join(file))? {
            return Err(invalid(format!("revision retirement changed {file}")));
        }
    }
    Ok(retired_ids
        .iter()
        .copied()
        .filter(|id| before.paths.contains_key(&id.to_string()))
        .collect())
}

/// Check the shared model and optimizer payloads before publishing the new native bundle.
pub(super) fn verify_transfer(
    source: &Path,
    target: &Path,
    before: &BTreeMap<String, Tensor>,
    retired_names: &[&str],
    fresh: &[&str],
    rewrites_soft_evidence: bool,
    has_resume: bool,
) -> Result<Value, BundleError> {
    let tensors = Reader::from_file_exact(target.join(WEIGHTS_FILE))
        .and_then(Reader::into_tensors)
        .map_err(weights_error)?;
    parameter_map(&tensors)?;
    let after = tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect::<BTreeMap<_, _>>();
    // The shared tensors and the target's fresh ones: a retired name the target reuses is one of the latter.
    if before.len() + fresh.len() != after.len() + retired_names.len() {
        return Err(invalid(
            "revision retirement changed the shared tensor inventory",
        ));
    }
    let source_ids = before
        .values()
        .filter_map(|tensor| tensor.param_id)
        .collect::<BTreeSet<_>>();
    let mut added = BTreeMap::new();
    for &name in fresh {
        let id = after
            .get(name)
            .and_then(|tensor| tensor.param_id)
            .filter(|id| !source_ids.contains(id))
            .ok_or_else(|| invalid(format!("tensor {name} lacks a fresh ID")))?;
        added.insert(name, id);
    }
    // A fresh keep network keeps nothing and reopens nothing until fitted.
    for &name in KEEP_OUTPUT.iter().filter(|name| fresh.contains(name)) {
        let tensor = after.get(name).ok_or_else(|| invalid(format!("missing keep network tensor {name}")))?;
        if tensor.to_bytes().map_err(weights_error)?.iter().any(|&byte| byte != 0) {
            return Err(invalid(format!("fresh tensor {name} is not zero")));
        }
    }
    let mut retired = BTreeMap::new();
    for (name, tensor) in before {
        if retired_names.contains(&name.as_str()) {
            // A retired name the target reuses holds the fresh tensor checked above.
            if after.contains_key(name.as_str()) && !fresh.contains(&name.as_str()) {
                return Err(invalid(format!("retired tensor {name} is still present")));
            }
            retired.insert(
                name.as_str(),
                tensor
                    .param_id
                    .ok_or_else(|| invalid("retired revision tensor has no ID"))?,
            );
        } else {
            let same = after
                .get(name.as_str())
                .ok_or_else(|| invalid(format!("missing shared tensor {name}")))?;
            if name == SOFT_EVIDENCE && rewrites_soft_evidence {
                require_same_tensor(&super::softplus_evidence(tensor)?, same)?;
            } else {
                require_same_tensor(tensor, same)?;
            }
        }
    }
    let mut before_config = read_json(&source.join(CONFIG_FILE))?;
    let after_config = read_json(&target.join(CONFIG_FILE))?;
    if let Some(optimizer)=before_config.pointer_mut("/train/optimizer").and_then(Value::as_object_mut) {
        optimizer.entry("schedule_continuation").or_insert(Value::Null);
    }
    for path in ["/train/optimizer", "/train/sampling_seed"] {
        let value = before_config.pointer(path);
        if value.is_none() || value != after_config.pointer(path) {
            return Err(invalid(format!(
                "revision retirement changed serialized configuration {path}"
            )));
        }
    }
    let mut report = json!({
        "preserved_shared_weights_verified": true,
        "soft_evidence_strengths_preserved_verified": true,
        "retired_revision_param_ids": retired,
        "added_count_prior_param_ids": added.iter().filter(|(name,_)| COUNT_PRIOR_PARAMETERS.contains(name)).collect::<BTreeMap<_,_>>(),
        "added_keep_network_param_ids": added.iter().filter(|(name,_)| is_keep_parameter(name)).collect::<BTreeMap<_,_>>(),
    });
    if has_resume {
        let retired_ids = retired.values().copied().collect();
        report["retired_revision_adam_param_ids"] =
            json!(verify_adam(source, target, &retired_ids)?);
        report["preserved_weights_adam_moments_and_clocks_verified"] = json!(true);
        report["loader_seed_and_schedule_verified"] = json!(true);
        report["preserved_circuit_momentum_verified"] = json!(true);
        // The shared Adam inventory is unchanged, so neither fresh part has state there.
        report["fresh_keep_network_ids_and_empty_adam_verified"] = json!(true);
        report["fresh_count_prior_ids_and_empty_adam_verified"] = json!(true);
    }
    Ok(report)
}
