//! Convert an immutable v6 bundle into the native soft-diffusion checkpoint schema.
use std::{path::Path, process::ExitCode};
use diffusion_relation_extractor::train::checkpoint_conversion::{MIGRATION_FILE, SourceKind, migrate_soft_diffusion};
fn run(args: &[String]) -> Result<(), String> {
    if args.len()!=6 || args[0]!="--source" || args[2]!="--output" || args[4]!="--source-kind" {
        return Err("usage: migrate_soft_diffusion --source V6_BUNDLE --output NEW_DIR --source-kind raw-resume|averaged-initialization".into());
    }
    let kind=match args[5].as_str() {
        "raw-resume" => SourceKind::RawResume,
        "averaged-initialization" => SourceKind::AveragedInitialization,
        _ => return Err("source kind must be raw-resume or averaged-initialization".into()),
    };
    let manifest=migrate_soft_diffusion(Path::new(&args[1]),Path::new(&args[3]),kind).map_err(|e| e.to_string())?;
    let provenance:serde_json::Value=serde_json::from_slice(
        &std::fs::read(Path::new(&args[3]).join(MIGRATION_FILE)).map_err(|e| e.to_string())?
    ).map_err(|e| e.to_string())?;
    println!("{}",serde_json::json!({"source":args[1],"output":args[3],"source_modified":false,
        "optimizer_steps":manifest.optimizer_steps,"optimizer_treatment":manifest.ablation_switches["optimizer_treatment"],
        "conversion":MIGRATION_FILE,"resume_changed_fields":provenance["resume_changed_fields"],
        "config_changed_fields":provenance["config_changed_fields"]}));
    Ok(())
}
fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => { eprintln!("{error}"); ExitCode::FAILURE }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn requires_explicit_source_provenance() {
        assert!(run(&[]).is_err());
        assert!(run(&["--source","missing","--output","new","--source-kind","automatic"].map(String::from)).is_err());
    }
}
