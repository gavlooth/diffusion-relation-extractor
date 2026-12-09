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
/// The keep network with a recurrent state per slot (H168): no earlier model holds it, so every
/// warm start adds it fresh, with new parameter IDs and no Adam state.
pub(super) const KEEP_PARAMETERS: [&str; 32] = [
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

/// The parameters an earlier model's warm start drops; `None` for any other source.
pub(super) fn retired_parameters(model: Option<&str>) -> Option<&'static [&'static str]> {
    match model {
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

pub(super) fn verify_schema(
    before: &BTreeMap<String, Tensor>,
    target_names: &BTreeSet<String>,
    retired_names: &[&str],
) -> Result<(), BundleError> {
    let removed = before
        .keys()
        .filter(|name| !target_names.contains(*name))
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if removed != retired_names.iter().copied().collect::<BTreeSet<_>>() {
        return Err(invalid(format!(
            "revision retirement found unexpected removed tensors: {removed:?}"
        )));
    }
    if let Some(name) = target_names
        .iter()
        .find(|name| !before.contains_key(*name) && !KEEP_PARAMETERS.contains(&name.as_str()))
    {
        return Err(invalid(format!(
            "revision retirement source lacks shared tensor {name}"
        )));
    }
    if let Some(name) = KEEP_PARAMETERS
        .iter()
        .find(|name| before.contains_key(**name) || !target_names.contains(**name))
    {
        return Err(invalid(format!(
            "warm start does not add a fresh keep network tensor {name}"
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
    if before.len() + KEEP_PARAMETERS.len() != after.len() + retired_names.len() {
        return Err(invalid(
            "revision retirement changed the shared tensor inventory",
        ));
    }
    let source_ids = before
        .values()
        .filter_map(|tensor| tensor.param_id)
        .collect::<BTreeSet<_>>();
    let mut added = BTreeMap::new();
    for name in KEEP_PARAMETERS {
        let id = after
            .get(name)
            .and_then(|tensor| tensor.param_id)
            .filter(|id| !source_ids.contains(id))
            .ok_or_else(|| invalid(format!("keep network tensor {name} lacks a fresh ID")))?;
        added.insert(name, id);
    }
    let mut retired = BTreeMap::new();
    for (name, tensor) in before {
        if retired_names.contains(&name.as_str()) {
            if after.contains_key(name.as_str()) {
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
            require_same_tensor(tensor, same)?;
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
        "retired_revision_param_ids": retired,
        "added_keep_network_param_ids": added,
    });
    if has_resume {
        let retired_ids = retired.values().copied().collect();
        report["retired_revision_adam_param_ids"] =
            json!(verify_adam(source, target, &retired_ids)?);
        report["preserved_weights_adam_moments_and_clocks_verified"] = json!(true);
        report["loader_seed_and_schedule_verified"] = json!(true);
        report["preserved_circuit_momentum_verified"] = json!(true);
        // The shared Adam inventory is unchanged, so the fresh keep network has no state there.
        report["fresh_keep_network_ids_and_empty_adam_verified"] = json!(true);
    }
    Ok(report)
}
