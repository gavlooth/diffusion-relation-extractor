//! Copy a stopped native bundle without the learned circuit evidence strength, which the exact
//! Gaussian state likelihood replaces (docs/true_soft_diffusion_design.md §7). The source bundle
//! is unchanged; the output is a new directory.
use std::{path::Path, process::ExitCode};
use diffusion_relation_extractor::train::checkpoint_conversion::retire_evidence_strength;

fn run(args: &[String]) -> Result<(), String> {
    let [source, target] = args else { return Err("usage: retire_evidence_strength STOPPED_BUNDLE NEW_DIR".into()); };
    let report = retire_evidence_strength(Path::new(source), Path::new(target)).map_err(|error| error.to_string())?;
    println!("{}", serde_json::json!({"source": source, "output": target, "source_modified": false, "report": report}));
    Ok(())
}

fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => { eprintln!("{error}"); ExitCode::FAILURE }
    }
}
