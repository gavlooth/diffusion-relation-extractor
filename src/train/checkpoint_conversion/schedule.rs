//! The learning-rate schedule moved along the steps: a run restarts its schedule from the rate it had
//! at an earlier step, with the same warm-up, cosine decay and length. `schedule_start` (bundle config)
//! and the schedule's end (`total_steps` in the resume file and its recorded `steps` option) both move
//! by `shift`, so the step `s` of the moved schedule reads the rate the old one gave at `s - shift`;
//! the Eq. (9) step size follows the same schedule. Weights, Adam state, cursor, RNG, loader, circuit
//! momentum and every other recorded option stay byte for byte.
use super::*;
use super::super::checkpoint_bundle::verified_training_resume;
use super::super::production_checkpoint::RESUME_FILE;

pub const SCHEDULE_CONVERSION_FILE: &str = "schedule_conversion.json";

/// Moves the schedule of the training bundle `source` (manifest SHA256 `expected_manifest_sha256`)
/// later by `shift` steps into the new bundle `target`.
pub fn convert_schedule(source: &Path, target: &Path, expected_manifest_sha256: &str, shift: usize) -> Result<Value, BundleError> {
    let hash = checksum(&source.join(MANIFEST_FILE))?;
    if hash != expected_manifest_sha256 { return Err(invalid("source manifest differs from the pinned conversion input")); }
    if shift == 0 { return Err(invalid("a schedule shift of zero changes nothing")); }
    let original = closed_bundle(source)?;
    let resume_state = verified_training_resume(source, &original)?;
    let mut config = read_json(&source.join(CONFIG_FILE))?;
    let start = config["train"]["optimizer"]["schedule_start"].as_u64().ok_or_else(|| invalid("config lacks train.optimizer.schedule_start"))? as usize;
    let mut resume = read_json(&source.join(RESUME_FILE))?;
    let total = resume["total_steps"].as_u64().ok_or_else(|| invalid("resume lacks total_steps"))? as usize;
    if resume["recorded_options"]["steps"].as_u64() != Some(total as u64) { return Err(invalid("recorded steps differ from the resume's total steps")); }
    config["train"]["optimizer"]["schedule_start"] = json!(start + shift);
    resume["total_steps"] = json!(total + shift);
    resume["recorded_options"]["steps"] = json!(total + shift);
    RelationExtractorConfig::from_bundle_value(config.clone()).map_err(BundleError::Config)?;
    let temporary = new_output(source, target)?;
    copy_members(source, &temporary.0, &original, &[CONFIG_FILE, RESUME_FILE])?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;
    write_json(&temporary.0.join(RESUME_FILE), &resume)?;
    let report = json!({"source_manifest_sha256": hash, "shift": shift, "next_step": resume_state.next_step,
        "schedule_start": [start, start + shift], "total_steps": [total, total + shift],
        "unchanged": "weights, Adam state, cursor, RNG, loader, circuit momentum and the other recorded options"});
    write_json(&temporary.0.join(SCHEDULE_CONVERSION_FILE), &report)?;
    let mut manifest = original.clone();
    update_files(&temporary.0, &mut manifest, &[CONFIG_FILE, RESUME_FILE, SCHEDULE_CONVERSION_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
    unchanged(source, &original, &hash)?;
    closed_bundle(&temporary.0)?;
    verified_training_resume(&temporary.0, &manifest)?;
    super::super::checkpoint_bundle::load_bundle(&temporary.0, &burn::prelude::Device::ndarray())?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0, target)?;
    Ok(report)
}
