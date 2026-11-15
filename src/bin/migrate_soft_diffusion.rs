//! Convert an explicitly declared immutable historical checkpoint into the current model.
use std::{path::Path, process::ExitCode};
use diffusion_relation_extractor::train::checkpoint_conversion::{
    MIGRATION_FILE, SOURCE_COMMIT, SOURCE_INVENTORY_FILE, TARGET_INVENTORY_FILE, migrate_soft_diffusion,
};
fn run(args: &[String]) -> Result<(), String> {
    if args.len()!=6 || args[0]!="--source" || args[2]!="--output" || args[4]!="--source-commit" {
        return Err(format!("usage: migrate_soft_diffusion --source IMMUTABLE_NATIVE_V9_BUNDLE --output NEW_DIR --source-commit {SOURCE_COMMIT}"));
    }
    let manifest=migrate_soft_diffusion(Path::new(&args[1]),Path::new(&args[3]),&args[5]).map_err(|error|error.to_string())?;
    let provenance:serde_json::Value=serde_json::from_slice(
        &std::fs::read(Path::new(&args[3]).join(MIGRATION_FILE)).map_err(|error|error.to_string())?
    ).map_err(|error|error.to_string())?;
    println!("{}",serde_json::json!({"source":args[1],"output":args[3],"source_modified":false,
        "caller_attested_source_commit":args[5],"optimizer_steps":manifest.optimizer_steps,
        "optimizer_treatment":provenance["optimizer_treatment"],"conversion":MIGRATION_FILE,
        "source_inventory":SOURCE_INVENTORY_FILE,"target_inventory":TARGET_INVENTORY_FILE,
        "resume_changed_fields":provenance["resume_changed_fields"],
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
        assert!(run(&["--source","missing","--output","new","--source-commit","automatic"].map(String::from)).is_err());
    }
}
