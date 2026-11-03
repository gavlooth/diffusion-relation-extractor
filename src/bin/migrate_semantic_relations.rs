//! Convert a preserved fixed-label checkpoint into the supplied-ontology model.
use std::path::Path;
use std::process::ExitCode;
use std::io::Write;
fn run(args:&[String])->Result<(),String>{
    if args.len()==6&&args[0]=="--write-resume-options"&&args[2]=="--output-root"&&args[4]=="--options"{
        let bundle=Path::new(&args[1]);
        diffusion_relation_extractor::train::checkpoint_bundle::verified_bundle_manifest(bundle).map_err(|e|e.to_string())?;
        let state=diffusion_relation_extractor::train::production_checkpoint::read_resume(bundle).map_err(|e|e.to_string())?;
        let mut options:diffusion_relation_extractor::train::production_loop::ProductionOptions=
            serde_json::from_value(state.recorded_options).map_err(|e|e.to_string())?;
        options.output=(&args[3]).into();
        let bytes=serde_json::to_vec_pretty(&options).map_err(|e|e.to_string())?;
        let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&args[5]).map_err(|e|e.to_string())?;
        file.write_all(&bytes).and_then(|_|file.sync_all()).map_err(|e|e.to_string())?;
        println!("{}",serde_json::json!({"options":args[5],"output":args[3],"other_options_unchanged":true}));return Ok(());
    }
    if args.len()!=4||args[0]!="--source"||args[2]!="--output"{
        return Err("usage: BURN_DEVICE=cuda migrate_semantic_relations --source PRESERVED_FIXED_RELATION_BUNDLE --output NEW_SEMANTIC_BUNDLE\n       migrate_semantic_relations --write-resume-options BUNDLE --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json".into());
    }
    let manifest=diffusion_relation_extractor::train::semantic_conversion::migrate_semantic_relations(Path::new(&args[1]),Path::new(&args[3])).map_err(|e|e.to_string())?;
    println!("{}",serde_json::json!({"source":args[1],"output":args[3],"optimizer_steps":manifest.optimizer_steps,
        "initialization":"CUDA, new shared projections only","source_modified":false,
        "quality":"new relation representation requires training; prior F1 is not comparable"}));Ok(())
}
fn main()->ExitCode{match run(&std::env::args().skip(1).collect::<Vec<_>>()){Ok(())=>ExitCode::SUCCESS,Err(e)=>{eprintln!("{e}");ExitCode::FAILURE}}}
