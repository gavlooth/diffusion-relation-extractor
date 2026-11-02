//! Backend-free GPU-pool v3 -> final-only scorer migration and atomic activation.
use std::path::Path;
use std::process::ExitCode;
use diffusion_relation_extractor::train::gpu_pool_conversion::{activate_gpu_pool_bundle, migrate_triplet_gpu_pool, observe_saved_gpu_pool_update};
fn run(args: &[String]) -> Result<(), String> {
    if args.len() == 4 && args[0] == "--source" && args[2] == "--output" {
        let manifest = migrate_triplet_gpu_pool(Path::new(&args[1]), Path::new(&args[3])).map_err(|e|e.to_string())?;
        println!("{}", serde_json::json!({"source":args[1],"output":args[3],"optimizer_steps":manifest.optimizer_steps,
            "backend":"none_burnpack_exact_drop_slice","new_tensors":0,"removed_model_parameters":3,"sliced_model_parameters":2,
            "preservation":"retained ParamIDs and Adam clocks; exact first nine feedback output/moment coordinates; unrelated payloads and resume RNG/loader/freeze/schedule unchanged",
            "selection":"only incomparable best/latest F1 reset on first native resume"}));
        return Ok(());
    }
    if args.len() == 6 && args[0] == "--activate" && args[2] == "--replace" && args[4] == "--backup" {
        activate_gpu_pool_bundle(Path::new(&args[1]), Path::new(&args[3]), Path::new(&args[5])).map_err(|e|e.to_string())?;
        println!("{}", serde_json::json!({"activated":args[3],"preserved_backup":args[5],"atomic_exchange":true}));
        return Ok(());
    }
    if args.len() == 6 && args[0] == "--observe-update" && args[2] == "--baseline" && args[4] == "--options" {
        let report = observe_saved_gpu_pool_update(Path::new(&args[1]), Path::new(&args[3]), Path::new(&args[5])).map_err(|e|e.to_string())?;
        println!("{}",serde_json::to_string_pretty(&report).map_err(|e|e.to_string())?);
        return Ok(());
    }
    Err("usage: migrate_triplet_gpu_pool --source IMMUTABLE_GPU_POOL_V3_BUNDLE --output NEW_FINAL_SCORER_BUNDLE\n       migrate_triplet_gpu_pool --activate CONVERTED_COPY --replace STOPPED_LATEST --backup PRESERVED_ORIGINAL\n       migrate_triplet_gpu_pool --observe-update CURRENT_LATEST --baseline PRESERVED_ORIGINAL --options EXISTING_OPTIONS.json".into())
}
fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => { eprintln!("Final scorer migration failed: {error}"); ExitCode::FAILURE }
    }
}
