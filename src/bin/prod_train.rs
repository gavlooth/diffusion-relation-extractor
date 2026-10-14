//! Real production training, configured by a JSON file, resuming output/latest automatically.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::train::production_loop::{ProductionOptions, prepare_production_data, production_train};

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 || (args[0] != "--config" && args[0] != "--prepare-data") {
        eprintln!("usage: prod_train --config OPTIONS.json | --prepare-data OPTIONS.json");
        return ExitCode::from(2);
    }
    let path = PathBuf::from(&args[1]);
    let options = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| serde_json::from_slice::<ProductionOptions>(&bytes).map_err(|e| e.to_string()));
    let options = match options {
        Ok(options) => options,
        Err(error) => { eprintln!("{}: {error}", path.display()); return ExitCode::from(2); }
    };
    if args[0] == "--prepare-data" {
        return match prepare_production_data(&options) {
            Ok(report) => { println!("{report}"); ExitCode::SUCCESS }
            Err(error) => { eprintln!("data inventory failed: {error}"); ExitCode::FAILURE }
        };
    }
    match production_train(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => { eprintln!("production training failed: {error}"); ExitCode::FAILURE }
    }
}
