//! Resumable production bundles. Linux rename-exchange keeps the previous bundle visible until commit.
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use burn::optim::ModuleOptimizer;
use serde::{Deserialize, Serialize};

use crate::{RelationExtractor, RelationExtractorConfig};
use super::checkpoint_bundle::{BundleError, BundleState, FileChecksum, TokenizerFiles, MANIFEST_FILE, checksum, save_bundle};

pub const RESUME_FILE: &str = "resume.json";
pub const OPTIMIZER_FILE: &str = "optimizer.bpk";

/// The RNG stream is indexed by (seed, optimizer step, microbatch), not by process lifetime.
/// Reseeding both host and device before each microbatch makes the saved next-step index sufficient.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResumeState {
    pub version: u32,
    pub next_step: usize,
    pub total_steps: usize,
    pub phase1_steps: usize,
    /// Actual token-budget phase boundary; estimates do not freeze the encoder early.
    pub phase1_finished_at: Option<usize>,
    pub elapsed_seconds: f64,
    pub consumed_tokens: u64,
    pub rng_seed: u64,
    pub accumulation: usize,
    pub batch_documents: usize,
    pub packing: super::production_packing::MicrobatchLimits,
    pub packing_policy: String,
    /// Only extraction-path phase-2 evaluations compete for deployable best.
    pub best_f1: Option<f64>,
    pub baseline_best_f1: Option<f64>,
    pub selection_phase: Option<u8>,
    pub selection_mode: crate::extract::ExtractionMode,
    pub latest_f1: Option<f64>,
    pub loader: serde_json::Value,
    pub self_conditioning: dre_relations::SelfConditioningSchedule,
    pub validation_identity: String,
    pub validation_per_shard: usize,
    pub token_budget_schedule: bool,
}

impl ResumeState {
    pub fn phase(&self) -> u8 {
        let end = self.phase1_finished_at.unwrap_or(if self.token_budget_schedule {usize::MAX} else {self.phase1_steps});
        if self.next_step <= end {1} else {2}
    }

    pub fn record_selection(&mut self, phase: u8, f1: f64) -> bool {
        self.latest_f1 = Some(f1);
        if phase == 1 {
            if self.baseline_best_f1.is_none_or(|best| f1 > best) {
                self.baseline_best_f1 = Some(f1);
            }
            return false;
        }
        if phase != 2 || self.best_f1.is_some_and(|best| f1 <= best) { return false; }
        self.best_f1 = Some(f1);
        self.selection_phase = Some(2);
        true
    }
}


fn error(path: &Path, error: impl std::fmt::Display) -> BundleError {
    BundleError::Io(path.to_owned(), error.to_string())
}

/// Discard only this writer's uncommitted/retired temporary directories after an interrupted commit.
pub fn cleanup_incomplete_bundles(root: &Path) -> Result<(), BundleError> {
    for name in [".latest.tmp", ".best.tmp"] {
        let path = root.join(name);
        if path.exists() { std::fs::remove_dir_all(&path).map_err(|e| error(&path, e))?; }
    }
    Ok(())
}

pub fn read_resume(dir: &Path) -> Result<ResumeState, BundleError> {
    let path = dir.join(RESUME_FILE);
    let state: ResumeState = serde_json::from_slice(&std::fs::read(&path).map_err(|e| error(&path, e))?)
        .map_err(|e| BundleError::Json(path, e.to_string()))?;
    if state.version != 4 { return Err(BundleError::Format(format!("resume version {} (expected 4: extraction-path selection and shared conditioning state)", state.version))); }
    Ok(state)
}

unsafe extern "C" {
    fn renameat2(old_dir: i32, old: *const std::ffi::c_char, new_dir: i32, new: *const std::ffi::c_char, flags: u32) -> i32;
}

/// Rename a complete new bundle into place without a missing-latest interval.
fn commit(temp: &Path, target: &Path) -> Result<(), BundleError> {
    if target.exists() {
        let old = CString::new(temp.as_os_str().as_bytes()).map_err(|e| error(temp, e))?;
        let new = CString::new(target.as_os_str().as_bytes()).map_err(|e| error(target, e))?;
        // AT_FDCWD, RENAME_EXCHANGE. Both paths are siblings on the same filesystem.
        let result = unsafe { renameat2(-100, old.as_ptr(), -100, new.as_ptr(), 2) };
        if result != 0 { return Err(error(target, std::io::Error::last_os_error())); }
    } else {
        std::fs::rename(temp, target).map_err(|e| error(target, e))?;
    }
    let parent = target.parent().unwrap_or(Path::new("."));
    File::open(parent).and_then(|f| f.sync_all()).map_err(|e| error(parent, e))?;
    if temp.exists() { std::fs::remove_dir_all(temp).map_err(|e| error(temp, e))?; }
    Ok(())
}

pub fn save_production_bundle(
    root: &Path,
    name: &str,
    model: &RelationExtractor,
    config: &RelationExtractorConfig,
    tokenizer: &TokenizerFiles,
    optimizer: &ModuleOptimizer,
    resume: &ResumeState,
    calibration_rows: Option<&[crate::eval::calibration::CalibrationExample]>,
) -> Result<(), BundleError> {
    assert!(matches!(name, "latest" | "best"));
    if name=="best" && (resume.phase()!=2 || resume.selection_phase!=Some(2) || resume.best_f1.is_none()) {
        return Err(BundleError::Format("deployable best requires a phase-2 extraction-path selection".into()));
    }
    std::fs::create_dir_all(root).map_err(|e| error(root, e))?;
    let temp = root.join(format!(".{name}.tmp"));
    // A failed earlier write never replaced the committed bundle.
    if temp.exists() { std::fs::remove_dir_all(&temp).map_err(|e| error(&temp, e))?; }
    let phase = resume.phase();
    let mut manifest = save_bundle(&temp, model, config, tokenizer, BundleState {
        phase, optimizer_steps: resume.next_step,
        self_conditioning_converged_at: resume.self_conditioning.converged_at(),
    })?;
    let optimizer_path = temp.join(OPTIMIZER_FILE);
    optimizer.save(&optimizer_path).map_err(|e| BundleError::Weights(format!("optimizer: {e:?}")))?;
    let resume_path = temp.join(RESUME_FILE);
    let bytes = serde_json::to_vec_pretty(resume).map_err(|e| BundleError::Json(resume_path.clone(), e.to_string()))?;
    let mut file = File::create(&resume_path).map_err(|e| error(&resume_path, e))?;
    file.write_all(&bytes).map_err(|e| error(&resume_path, e))?;
    manifest.ablation_switches.extend(BTreeMap::from([
        ("rng_stream".into(), "per_optimizer_step_microbatch_host_and_device_seed_v1".into()),
        ("production_data".into(), "prepared_native_ontologies_with_source_specific_negative_semantics".into()),
    ]));
    manifest.ablation_switches.insert("selection_phase".into(),
        resume.selection_phase.map_or_else(||"none".into(),|phase|phase.to_string()));
    manifest.ablation_switches.insert("selection_mode".into(),
        serde_json::to_value(resume.selection_mode).expect("mode serializes").as_str().expect("mode string").into());
    manifest.ablation_switches.insert("selection_metric".into(),"native_validation_extraction_rated_pair_f1".into());
    for name in [OPTIMIZER_FILE, RESUME_FILE] {
        let path = temp.join(name);
        manifest.files.push(FileChecksum { file: name.into(), sha256: checksum(&path)? });
    }
    let path = temp.join(MANIFEST_FILE);
    std::fs::write(&path, serde_json::to_vec_pretty(&manifest).expect("manifest serializes")).map_err(|e| error(&path, e))?;
    if let Some(rows) = calibration_rows {
        use crate::eval::calibration::{Calibration, CalibrationConfig, write_bundle};
        if phase != 2 { return Err(BundleError::Format("calibration requires phase 2 weights".into())); }
        let hash = manifest.files.iter().find(|file| file.file == super::checkpoint_bundle::WEIGHTS_FILE)
            .expect("weight checksum in bundle").sha256.clone();
        let fitted = Calibration::fit(rows, hash, crate::eval::calibration::posterior_policy_sha256(config), CalibrationConfig::default()).map_err(BundleError::Format)?;
        let report = fitted.report(rows).map_err(BundleError::Format)?;
        write_bundle(&temp, &fitted, &report).map_err(BundleError::Format)?;
    }
    for entry in std::fs::read_dir(&temp).map_err(|e| error(&temp, e))? {
        let path = entry.map_err(|e| error(&temp, e))?.path();
        OpenOptions::new().read(true).open(&path).and_then(|f| f.sync_all()).map_err(|e| error(&path, e))?;
    }
    File::open(&temp).and_then(|f| f.sync_all()).map_err(|e| error(&temp, e))?;
    commit(&temp, &root.join(name))
}
