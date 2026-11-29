//! H112: a v17 bundle, whose count residual was fitted under the level-blind baseline
//! p_H062(C = n̂ + m), into the current form, whose count law's baseline is the level-conditioned
//! NegBin(k + n, t·q). The old residual corrects a law the decoder no longer uses, so the count network
//! returns to its initial values under the conversion's seed (`reset_count_network`: zero pooled
//! projections, output layer and gates, so the residual is exactly zero) keeping its parameter IDs,
//! and its Adam moments and local clocks are zeroed. Every other tensor, ID, moment, clock, cursor and
//! member is kept byte for byte; config and manifest name the current identity. This is the one
//! conversion from v17 (`count_fit reset`); `load_bundle` refuses a v17 bundle and names it.
use super::*;

pub const COUNT_BASELINE_CONVERSION_FILE: &str = "count_baseline_conversion.json";
const COUNT_BASELINE_CONVERSION_FORMAT: &str = "dre-count-baseline-conversion-1";
/// The form whose count residual belongs to the level-blind baseline.
pub const COUNT_BASELINE_SOURCE_MODEL: &str = "multilingual_semantic_relation_soft_masked_slots_born_s1024_v17";
const COUNT_NETWORK: &str = "denoiser.count_";
/// The count network's layers that are zero after the reset, which makes the residual exactly zero.
const ZERO_AFTER_RESET: [&str; 4] = ["denoiser.count_document.", "denoiser.count_slot.", "denoiser.count_output.", "denoiser.count_gates"];

/// Convert the v17 bundle `source` into a new bundle `target` of the current form.
pub fn convert_count_baseline(source: &Path, target: &Path, seed: u64) -> Result<Value, BundleError> {
    use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    let source_hash = checksum(&source.join(MANIFEST_FILE))?;
    let original = closed_bundle(source)?;
    let temporary = new_output(source, target)?;
    // The CPU backend's one random stream draws the reset's first and second layers under the seed.
    let device = burn::prelude::Device::ndarray().autodiff();
    let mut model = super::super::checkpoint_bundle::load_count_baseline_source(source, &device)?.model;
    device.seed(seed);
    model.denoiser.reset_count_network(&device);
    copy_members(source, &temporary.0, &original, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, objective::MOMENTUM])?;
    let mut config = read_json(&source.join(CONFIG_FILE))?;
    config["model"] = json!(crate::config::TRIPLET_MODEL);
    let mut manifest = original.clone();
    upgrade_objective(&mut config, &mut manifest)?;
    objective::copy_completed_flows(source, &temporary.0, model.denoiser.chain_circuit.states())?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;
    super::super::checkpoint_bundle::write_same_inventory(&model, &source.join(WEIGHTS_FILE), &temporary.0.join(WEIGHTS_FILE))?;
    let tensors = |path: &Path| Reader::from_file_exact(path).and_then(Reader::into_tensors).map_err(weights_error);
    let old = tensors(&source.join(WEIGHTS_FILE))?;
    let old = old.iter().map(|tensor| (tensor.name.as_str(), tensor)).collect::<BTreeMap<_, _>>();
    let (mut identical, mut reset, mut count_ids) = (0usize, Vec::new(), BTreeSet::new());
    for tensor in tensors(&temporary.0.join(WEIGHTS_FILE))? {
        let bytes = tensor.to_bytes().map_err(weights_error)?;
        if tensor.name.starts_with(COUNT_NETWORK) {
            if ZERO_AFTER_RESET.iter().any(|prefix| tensor.name.starts_with(prefix)) && bytes.iter().any(|&byte| byte != 0) {
                return Err(invalid(format!("{} is not zero after the reset", tensor.name)));
            }
            count_ids.extend(tensor.param_id);
            reset.push(tensor);
        } else {
            let before = old.get(tensor.name.as_str()).ok_or_else(|| invalid(format!("the source lacks {}", tensor.name)))?.to_bytes().map_err(weights_error)?;
            if bytes[..] != before[..] { return Err(invalid(format!("{} differs from the source", tensor.name))); }
            identical += 1;
        }
    }
    // The count network's Adam state restarts: zero moments and a zero local clock.
    let optimizer = Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (paths, mut clocks) = (optimizer.metadata().clone(), optimizer.scalars().clone());
    let (mut moments, mut zeroed) = (Vec::new(), Vec::new());
    for moment in optimizer.into_tensors().map_err(weights_error)? {
        if !moment.param_id.is_some_and(|id| count_ids.contains(&id)) { moments.push(moment); continue; }
        let length = moment.byte_len();
        zeroed.push(moment.name.clone());
        moments.push(Tensor::new(moment.name.clone(), moment.dtype, moment.shape.to_vec(), moment.param_id,
            burn::tensor::Bytes::from_bytes_vec(vec![0; length])));
    }
    let mut clocks_reset = BTreeMap::new();
    for id in &count_ids {
        if let Some(clock) = clocks.get_mut(&format!("{id}.momentum.time")) {
            clocks_reset.insert(id.to_string(), usize::try_from(*clock).map_err(invalid)?);
            *clock = Scalar::from(0usize);
        }
    }
    write_pack(&temporary.0.join(OPTIMIZER_FILE), moments, paths, clocks)?;
    super::super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report = json!({"format": COUNT_BASELINE_CONVERSION_FORMAT, "source_model": COUNT_BASELINE_SOURCE_MODEL, "model": crate::config::TRIPLET_MODEL,
        "source_manifest_sha256": source_hash, "optimizer_steps": original.optimizer_steps, "reset_seed": seed,
        "identical_tensors": identical, "reset_parameters": tensor_inventory(&reset)?,
        "zeroed_adam_moments": zeroed, "zeroed_adam_clocks": clocks_reset,
        "preservation": "non-count model and Adam state, completed circuit momentum, cursor, RNG and schedule retained; count network reset and no pending whole-row flows enter the new objective"});
    write_json(&temporary.0.join(COUNT_BASELINE_CONVERSION_FILE), &report)?;
    manifest.ablation_switches.insert("model".into(), crate::config::TRIPLET_MODEL.into());
    manifest.ablation_switches.insert("count_baseline_conversion".into(), COUNT_BASELINE_CONVERSION_FORMAT.into());
    update_files(&temporary.0, &mut manifest, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, objective::MOMENTUM, COUNT_BASELINE_CONVERSION_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
    unchanged(source, &original, &source_hash)?;
    closed_bundle(&temporary.0)?;
    super::super::checkpoint_bundle::verified_training_resume(&temporary.0, &manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0, target)?;
    Ok(report)
}
