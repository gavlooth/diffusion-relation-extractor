//! Fit post-hoc temperatures using only a production bundle's native validation shards.
use std::path::PathBuf;
use std::process::ExitCode;
use burn::module::Module;
use dre_core::gpu_device;
use diffusion_relation_extractor::eval::calibration::{Calibration, CalibrationConfig, model_sha256, write_bundle};
use diffusion_relation_extractor::train::checkpoint_bundle::{BundleManifest, MANIFEST_FILE, TOKENIZER_CONFIG_FILE, load_bundle};
use diffusion_relation_extractor::train::production_checkpoint::read_resume;
use diffusion_relation_extractor::train::production_data::{LoaderState, fixed_native_validation};
use diffusion_relation_extractor::eval::production_validation::calibration_examples;

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut bundle = None;
    let mut per_shard = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--per-shard" => per_shard = Some(value.parse::<usize>().map_err(|_| "--per-shard needs a positive integer")?),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    let dir = bundle.ok_or("--bundle is required")?;
    let manifest_path=dir.join(MANIFEST_FILE);
    let manifest:BundleManifest=serde_json::from_slice(&std::fs::read(&manifest_path).map_err(|e|format!("{}: {e}",manifest_path.display()))?)
        .map_err(|e|format!("{}: {e}",manifest_path.display()))?;
    if manifest.phase < 2 {
        return Err("calibration requires a phase-2 bundle: the phase-1 denoiser is untrained".into());
    }
    let resume = read_resume(&dir).map_err(|e| format!("bundle requires production native-validation metadata: {e}"))?;
    let per_shard = per_shard.unwrap_or(resume.validation_per_shard);
    if per_shard == 0 { return Err("--per-shard must be positive".into()); }
    let device = gpu_device();
    let bundle = load_bundle(&dir, &device).map_err(|e| e.to_string())?;
    let snapshot: LoaderState = serde_json::from_value(resume.loader).map_err(|e| format!("bundle validation metadata: {e}"))?;
    let mut loader = snapshot.config;
    loader.tokenizer_config = dir.join(TOKENIZER_CONFIG_FILE);
    loader.max_tokens = bundle.config.encoder.max_tokens;
    let validation = fixed_native_validation(&loader, &bundle.config.ontology, per_shard)?;
    let pad = bundle.tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad> token")?;
    let examples = calibration_examples(&bundle.model.valid(), &bundle.config, &validation.examples, bundle.tokenizer,
        bundle.manifest.phase, &resume.packing, pad, &device)?;
    if examples.is_empty() {
        return Err("the native validation sample has no rated decision to calibrate; no calibration was written".into());
    }
    let hash = model_sha256(&dir)?;
    let calibration = Calibration::fit(&examples, hash, diffusion_relation_extractor::eval::calibration::posterior_policy_sha256(&bundle.config), CalibrationConfig::default())?;
    let report = calibration.report(&examples)?;
    write_bundle(&dir, &calibration, &report)?;
    println!("{}", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("calibration failed: {error}\nusage: calibrate --bundle DIR [--per-shard N]");
            ExitCode::FAILURE
        }
    }
}
