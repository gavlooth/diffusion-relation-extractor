//! Explicit, backend-free native checkpoint metadata conversion and guarded atomic activation.
use std::path::Path;
use std::process::ExitCode;
use diffusion_relation_extractor::train::radius24_conversion::{activate_radius24_bundle,migrate_triplet_radius24,restore_radius128_backup};

fn run(args:&[String])->Result<(),String> {
    if args.len()==4 && args[0]=="--source" && args[2]=="--output" {
        let manifest=migrate_triplet_radius24(Path::new(&args[1]),Path::new(&args[3])).map_err(|e|e.to_string())?;
        println!("{}",serde_json::json!({"source":args[1],"output":args[3],"optimizer_steps":manifest.optimizer_steps,
            "local_attention_radius":dre_attention::LOCAL_ATTENTION_RADIUS,"backend":"none_cpu_file_conversion",
            "preservation":"all model optimizer tokenizer resume payload bytes unchanged"}));
        return Ok(());
    }
    if args.len()==6 && args[0]=="--activate" && args[2]=="--replace" && args[4]=="--backup" {
        activate_radius24_bundle(Path::new(&args[1]),Path::new(&args[3]),Path::new(&args[5])).map_err(|e|e.to_string())?;
        println!("{}",serde_json::json!({"activated":args[3],"preserved_backup":args[5],"atomic_exchange":true}));
        return Ok(());
    }
    if args.len()==6 && args[0]=="--restore-backup" && args[2]=="--replace" && args[4]=="--preserve" {
        restore_radius128_backup(Path::new(&args[1]),Path::new(&args[3]),Path::new(&args[5])).map_err(|e|e.to_string())?;
        println!("{}",serde_json::json!({"restored_original":args[3],"preserved_radius24_generation":args[5],"atomic_exchange":true}));
        return Ok(());
    }
    Err("usage: migrate_triplet_radius24 --source IMMUTABLE_RADIUS128_BUNDLE --output NEW_RADIUS24_BUNDLE\n       migrate_triplet_radius24 --activate CONVERTED_COPY --replace STOPPED_LATEST --backup PRESERVED_ORIGINAL\n       migrate_triplet_radius24 --restore-backup PRESERVED_ORIGINAL --replace STOPPED_RADIUS24_LATEST --preserve NEW_RADIUS24_SNAPSHOT".into())
}
fn main()->ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(())=>ExitCode::SUCCESS,
        Err(error)=>{eprintln!("radius24 conversion failed: {error}");ExitCode::FAILURE}
    }
}
