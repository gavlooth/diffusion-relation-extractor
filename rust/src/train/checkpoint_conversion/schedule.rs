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
    convert(source,target,expected_manifest_sha256,ScheduleChange::Shift(shift))
}

/// Stretch the remaining cosine from the checkpoint cursor to a later final update.
pub fn extend_schedule(source: &Path, target: &Path, expected_manifest_sha256: &str, end: usize) -> Result<Value, BundleError> {
    convert(source,target,expected_manifest_sha256,ScheduleChange::Extend(end))
}

#[derive(Clone,Copy)]
enum ScheduleChange { Shift(usize), Extend(usize) }

fn convert(source: &Path,target: &Path,expected_manifest_sha256: &str,change: ScheduleChange) -> Result<Value,BundleError> {
    let hash = checksum(&source.join(MANIFEST_FILE))?;
    if hash != expected_manifest_sha256 { return Err(invalid("source manifest differs from the pinned conversion input")); }
    let original = closed_bundle(source)?;
    let resume_state = verified_training_resume(source, &original)?;
    let mut config = read_json(&source.join(CONFIG_FILE))?;
    let start = config["train"]["optimizer"]["schedule_start"].as_u64().ok_or_else(|| invalid("config lacks train.optimizer.schedule_start"))? as usize;
    let mut resume = read_json(&source.join(RESUME_FILE))?;
    let total = resume["total_steps"].as_u64().ok_or_else(|| invalid("resume lacks total_steps"))? as usize;
    if resume["recorded_options"]["steps"].as_u64() != Some(total as u64) { return Err(invalid("recorded steps differ from the resume's total steps")); }
    let optimizer=&mut config["train"]["optimizer"];
    if optimizer.get("schedule_continuation").is_some_and(|value| !value.is_null()) {
        return Err(invalid("the schedule already has a continued cosine"));
    }
    let at=resume_state.next_step;
    let (new_start,new_end,method)=match change {
        ScheduleChange::Shift(shift) if shift>0 => {
            let shifted=|value:usize| value.checked_add(shift).ok_or_else(||invalid("schedule shift overflows"));
            (shifted(start)?,shifted(total)?,"shift")
        }
        ScheduleChange::Shift(_) => return Err(invalid("a schedule shift of zero changes nothing")),
        ScheduleChange::Extend(end) if end>total => {
            optimizer["schedule_continuation"]=json!([at,total]);
            (start,end,"continue")
        }
        ScheduleChange::Extend(_) => return Err(invalid("the new schedule end must be later than the former end")),
    };
    optimizer["schedule_start"] = json!(new_start);
    resume["total_steps"] = json!(new_end);
    resume["recorded_options"]["steps"] = json!(new_end);
    RelationExtractorConfig::from_bundle_value(config.clone()).map_err(BundleError::Config)?;
    let temporary = new_output(source, target)?;
    copy_members(source, &temporary.0, &original, &[CONFIG_FILE, RESUME_FILE])?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;
    write_json(&temporary.0.join(RESUME_FILE), &resume)?;
    let mut report = json!({"source_manifest_sha256": hash, "method":method, "next_step": at,
        "schedule_start": [start, new_start], "total_steps": [total, new_end],
        "unchanged": "weights, Adam state, cursor, RNG, loader, circuit momentum and the other recorded options"});
    if let ScheduleChange::Shift(shift)=change { report["shift"]=json!(shift); }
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
