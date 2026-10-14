//! Compare fixed-four and confidence-adaptive refinement on native production validation records.
use std::path::PathBuf;
use std::process::ExitCode;
use burn::module::Module;
use dre_core::gpu_device;
use diffusion_relation_extractor::eval::refinement::compare;
use diffusion_relation_extractor::train::checkpoint_bundle::{TOKENIZER_CONFIG_FILE, load_bundle};
use diffusion_relation_extractor::train::production_checkpoint::read_resume;
use diffusion_relation_extractor::train::production_data::{LoaderState, fixed_native_validation};

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut bundle = None;
    let mut output = None;
    let mut per_shard = 1usize;
    let mut maximum_documents = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--per-shard" => per_shard = value.parse().map_err(|_| "invalid --per-shard")?,
            "--max-documents" => maximum_documents = Some(value.parse::<usize>().map_err(|_| "invalid --max-documents")?),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    let dir = bundle.ok_or("--bundle is required")?;
    if per_shard == 0 || maximum_documents == Some(0) { return Err("validation counts must be positive".into()); }
    let device = gpu_device();
    let bundle = load_bundle(&dir, &device).map_err(|e| e.to_string())?;
    if bundle.manifest.phase != 2 { return Err("A8 comparison requires a phase-2 trained bundle".into()); }
    let resume = read_resume(&dir).map_err(|e| e.to_string())?;
    let snapshot: LoaderState = serde_json::from_value(resume.loader).map_err(|e| format!("bundle loader metadata: {e}"))?;
    let mut loader = snapshot.config;
    loader.tokenizer_config = dir.join(TOKENIZER_CONFIG_FILE);
    loader.max_tokens = bundle.config.encoder.max_tokens;
    let mut validation = fixed_native_validation(&loader, &bundle.config.ontology, per_shard)?;
    let selected_before_limit = validation.examples.len();
    if let Some(maximum) = maximum_documents { validation.examples.truncate(maximum); }
    let pad = bundle.tokenizer.special_id("<pad>").unwrap_or(0);
    let comparison = compare(&bundle.model.valid(), &bundle.config, &validation.examples, pad, &device)?;
    let report = serde_json::json!({
        "bundle": dir, "phase": bundle.manifest.phase, "optimizer_steps": bundle.manifest.optimizer_steps,
        "per_shard": per_shard, "max_documents": maximum_documents,
        "selected_before_document_limit": selected_before_limit, "skipped": validation.skipped,
        "comparison": comparison,
    });
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(path) = output { std::fs::write(&path, &json).map_err(|e| format!("{}: {e}", path.display()))?; }
    println!("{json}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("refinement evaluation failed: {error}\nusage: eval_refinement --bundle DIR [--per-shard N] [--max-documents N] [--output JSON]");
            ExitCode::FAILURE
        }
    }
}
