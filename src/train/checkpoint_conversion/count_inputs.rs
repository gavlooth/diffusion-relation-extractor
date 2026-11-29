//! H095/H096: a v15 bundle, whose count network reads the pooled states, ln(1 + n̂) and ln(1 + m)
//! (`count_first` [2h + 2, 512], `count_second`, `count_output`), into the current form, whose count
//! network reads each pooled state through a narrow zero-started projection (`count_document`,
//! `count_slot`), ln(1 + n̂) and the state scalars of `count_features` behind one gate per input group
//! (`count_first` [2·32 + 1 + 21, 512], `count_output` [512, 7], `count_gates` [6]) and scores every m
//! against a fixed basis. The v15 count tensors, their Adam moments and clocks go; the new count
//! network is the current model's initial one under the conversion's seed (zero output layer, so the
//! converted law is the prior; 8094's v15 residual was
//! within 0.0006 nats of it), with fresh parameter IDs and no Adam state. Every other tensor, ID,
//! moment, clock, cursor and member is kept byte for byte. A v15 bundle given to `load_bundle` is
//! refused by its model identity and named for this conversion. The new count network is the one
//! `count_fit reset` gives (zero residual, no stale Adam state), so the output is valid under the
//! level-conditioned count baseline and carries the current identity (H112).
use super::*;

pub const COUNT_INPUTS_CONVERSION_FILE: &str = "count_inputs_conversion.json";
const COUNT_INPUTS_CONVERSION_FORMAT: &str = "dre-count-inputs-conversion-2";
/// The form before H095's count inputs.
pub const COUNT_INPUTS_SOURCE_MODEL: &str = "multilingual_semantic_relation_soft_masked_slots_born_s1024_v15";
/// The v15 count network's tensors.
const V15_COUNT_PARAMETERS: [&str; 6] = ["denoiser.count_first.weight", "denoiser.count_first.bias",
    "denoiser.count_second.weight", "denoiser.count_second.bias", "denoiser.count_output.weight", "denoiser.count_output.bias"];

/// Convert the pinned v15 bundle `source` into a new bundle `target` of the current form.
pub fn convert_count_inputs(source: &Path, target: &Path, expected_manifest_sha256: &str, seed: u64) -> Result<Value, BundleError> {
    use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    let source_hash = checksum(&source.join(MANIFEST_FILE))?;
    if source_hash != expected_manifest_sha256 { return Err(invalid("source manifest differs from the pinned conversion input")); }
    let original = closed_bundle(source)?;
    if original.ablation_switches.get("model").map(String::as_str) != Some(COUNT_INPUTS_SOURCE_MODEL) {
        return Err(invalid("the count-input conversion reads only the v15 form"));
    }
    for name in [CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE] {
        if !original.files.iter().any(|entry| entry.file == name) { return Err(invalid(format!("source lacks checksum for {name}"))); }
    }
    let mut config_value = read_json(&source.join(CONFIG_FILE))?;
    if config_value["model"] != json!(COUNT_INPUTS_SOURCE_MODEL) { return Err(invalid("source config identity differs from its manifest")); }
    config_value["model"] = json!(crate::config::TRIPLET_MODEL);
    let mut manifest = original.clone();
    upgrade_objective(&mut config_value, &mut manifest)?;
    let config = RelationExtractorConfig::from_bundle_value(config_value.clone()).map_err(BundleError::Config)?;
    let reader = Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata, scalars) = (reader.metadata().clone(), reader.scalars().clone());
    let old = reader.into_tensors().map_err(weights_error)?;
    let parameters = parameter_map(&old)?;
    let mut gone = BTreeSet::new();
    for name in V15_COUNT_PARAMETERS {
        let tensor = old.iter().find(|tensor| tensor.name == name).ok_or_else(|| invalid(format!("source lacks {name}")))?;
        gone.insert(tensor.param_id.ok_or_else(|| invalid(format!("{name} lacks a parameter ID")))?);
    }
    let rows = 2 * config.denoiser.hidden + 2;
    if old.iter().find(|tensor| tensor.name == V15_COUNT_PARAMETERS[0]).is_some_and(|tensor| tensor.shape.as_slice() != [rows, 512]) {
        return Err(invalid("source count_first shape differs from the v15 form"));
    }
    let device = burn::prelude::Device::ndarray();
    device.seed(seed);
    let expected = config.init(&device).map_err(|error| invalid(error.to_string()))?.collect(None, None, false);
    let mut tensors = old.iter().filter(|tensor| !V15_COUNT_PARAMETERS.contains(&tensor.name.as_str())).cloned().collect::<Vec<_>>();
    let mut ids = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(seed);
    let mut used = parameters.keys().copied().collect::<BTreeSet<_>>();
    let mut added = Vec::new();
    for current in expected.iter().filter(|current| current.name.starts_with("denoiser.count_")) {
        if tensors.iter().any(|tensor| tensor.name == current.name) { return Err(invalid(format!("source already has {}", current.name))); }
        let id = loop { let id = rand::Rng::random::<u64>(&mut ids); if used.insert(id) { break id; } };
        let tensor = bridge::from_data(bridge::to_data(current).map_err(weights_error)?, current.name.clone(), Some(id));
        added.push(tensor.clone());
        tensors.push(tensor);
    }
    // The converted inventory is the current model's: same names and shapes.
    let shapes = |tensors: &[Tensor]| tensors.iter().map(|tensor| (tensor.name.clone(), tensor.shape.to_vec())).collect::<BTreeMap<_, _>>();
    if shapes(&tensors) != shapes(&expected) { return Err(invalid("converted tensors differ from the current model's inventory")); }
    let optimizer = Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (mut paths, mut clocks) = (optimizer.metadata().clone(), optimizer.scalars().clone());
    let moments = optimizer.into_tensors().map_err(weights_error)?.into_iter()
        .filter(|moment| !moment.param_id.is_some_and(|id| gone.contains(&id))).collect::<Vec<_>>();
    paths.retain(|key, _| !key.parse::<u64>().is_ok_and(|id| gone.contains(&id)));
    clocks.retain(|key, _| !key.split_once('.').is_some_and(|(id, _)| id.parse::<u64>().is_ok_and(|id| gone.contains(&id))));
    super::super::checkpoint_bundle::validate_native_optimizer_inventory(&tensors, &moments, &paths, &clocks)?;
    let temporary = new_output(source, target)?;
    copy_members(source, &temporary.0, &original, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, objective::MOMENTUM])?;
    objective::copy_completed_flows(source, &temporary.0, config.denoiser.circuit_states)?;
    write_json(&temporary.0.join(CONFIG_FILE), &config_value)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE), tensors, metadata, scalars)?;
    write_pack(&temporary.0.join(OPTIMIZER_FILE), moments, paths, clocks)?;
    super::super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report = json!({"format": COUNT_INPUTS_CONVERSION_FORMAT, "source_model": COUNT_INPUTS_SOURCE_MODEL, "model": crate::config::TRIPLET_MODEL,
        "source_manifest_sha256": source_hash, "optimizer_steps": original.optimizer_steps, "new_parameter_seed": seed,
        "removed_parameters": V15_COUNT_PARAMETERS, "initialized_parameters": tensor_inventory(&added)?,
        "preservation": "non-count model and Adam state, completed circuit momentum, cursor, RNG and schedule retained; count network starts at the prior and no pending whole-row flows enter the new objective"});
    write_json(&temporary.0.join(COUNT_INPUTS_CONVERSION_FILE), &report)?;
    manifest.ablation_switches.insert("model".into(), crate::config::TRIPLET_MODEL.into());
    manifest.ablation_switches.insert("count_inputs_conversion".into(), COUNT_INPUTS_CONVERSION_FORMAT.into());
    update_files(&temporary.0, &mut manifest, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, objective::MOMENTUM, COUNT_INPUTS_CONVERSION_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
    unchanged(source, &original, &source_hash)?;
    closed_bundle(&temporary.0)?;
    super::super::checkpoint_bundle::verified_training_resume(&temporary.0, &manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0, target)?;
    Ok(report)
}
