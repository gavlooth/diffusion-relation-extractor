//! Explicit preserved-copy shared-scorer migration; never opens a GPU or rewrites the source.
use std::path::Path;
use std::process::ExitCode;
use diffusion_relation_extractor::train::scorer_conversion::migrate_triplet_scorer;
fn resume_options(bundle:&Path,output_root:&Path)->Result<Vec<u8>,String>{
    use diffusion_relation_extractor::train::{production_checkpoint::read_resume,
        production_loop::ProductionOptions,checkpoint_bundle::verified_bundle_manifest};
    verified_bundle_manifest(bundle).map_err(|e|e.to_string())?;
    let mut options=read_resume(bundle).map_err(|e|e.to_string())?.recorded_options;
    if !options.is_object(){return Err("saved experiment options must be an object".into());}
    options["output"]=serde_json::to_value(output_root).map_err(|e|e.to_string())?;
    let _:ProductionOptions=serde_json::from_value(options.clone()).map_err(|e|e.to_string())?;
    serde_json::to_vec_pretty(&options).map_err(|e|e.to_string())
}
fn run(args:&[String])->Result<(),String> {
    if args.len()==6 && args[0]=="--write-resume-options" && args[2]=="--output-root" && args[4]=="--options" {
        use std::io::Write;
        let bytes=resume_options(Path::new(&args[1]),Path::new(&args[3]))?;
        let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&args[5]).map_err(|e|e.to_string())?;
        file.write_all(&bytes).and_then(|_|file.sync_all()).map_err(|e|e.to_string())?;
        println!("{}",serde_json::json!({"options":args[5],"output_root":args[3],"preservation":"native serde u64; only output location changed"}));
        return Ok(());
    }
    if args.len()!=4 || args[0]!="--source" || args[2]!="--output" {
        return Err("usage: migrate_triplet_scorer --source IMMUTABLE_PRE_SCORER_BUNDLE --output NEW_SHARED_SCORER_BUNDLE\n       migrate_triplet_scorer --write-resume-options BUNDLE --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json".into());
    }
    let manifest=migrate_triplet_scorer(Path::new(&args[1]),Path::new(&args[3])).map_err(|e|e.to_string())?;
    println!("{}",serde_json::json!({"source":args[1],"output":args[3],"optimizer_steps":manifest.optimizer_steps,
        "backend":"cpu_schema_and_file_conversion","new_tensors":"zero scoring_output weight and bias; fresh ParamIds and lazy Adam",
        "preservation":"retained ParamIDs/values; appended zero logP input/moment rows; retired tuple feedback/Adam removed; contextual gates/moments sliced to nine outputs under original IDs/clocks; unchanged resume/tokenizer, encoder freeze and schedule",
        "selection":"best/latest F1 reset on first native resume"}));
    Ok(())
}
fn main()->ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(())=>ExitCode::SUCCESS,
        Err(error)=>{eprintln!("shared scorer migration failed: {error}");ExitCode::FAILURE}
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use diffusion_relation_extractor::train::{checkpoint_bundle::{BundleManifest,FileChecksum,BUNDLE_FORMAT,CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,MANIFEST_FILE},
        production_checkpoint::{ResumeState,RESUME_FILE},production_loop::ProductionOptions,production_packing::{MicrobatchLimits,PACKING_POLICY}};
    #[test]
    fn options_export_changes_only_output_and_keeps_full_width_u64_cpu(){
        let root=std::env::temp_dir().join(format!("dre-options-export-{}",burn::module::ParamId::new().val()));std::fs::create_dir(&root).unwrap();
        let mut options=ProductionOptions::default();options.seed=u64::MAX-123;options.freeze_encoder=false;options.training_tokens=9_007_199_254_740_997;
        let recorded=serde_json::to_value(&options).unwrap();
        let state=ResumeState {version:1,next_step:579,total_steps:10000,elapsed_seconds:3.5,consumed_tokens:u64::MAX-41,rng_seed:u64::MAX-123,
            accumulation:1,batch_documents:1,batch_tokens:0,packing:MicrobatchLimits{row_tokens:256,row_slots:256,max_padded_tokens:256,max_padded_slots:256,length_bucket:32,max_document_tokens:512},
            packing_policy:PACKING_POLICY.into(),best_f1:Some(0.3),latest_f1:Some(0.2),loader:serde_json::json!({"rng":u64::MAX}),
            validation_identity:"native".into(),validation_per_shard:2,recorded_options:recorded.clone(),tensor_transfer:None,nonfinite_gradient_retries:0,nonfinite_gradient_failures:0,failed_batch:None};
        for file in [CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE]{std::fs::write(root.join(file),b"fixture").unwrap();}
        std::fs::write(root.join(RESUME_FILE),serde_json::to_vec(&state).unwrap()).unwrap();
        let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:579,relation_prior:"uniform".into(),ablation_switches:Default::default(),
            files:[CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,RESUME_FILE].into_iter().map(|file|FileChecksum{file:file.into(),
                sha256:dre_text::source::sha256_hex(&dre_text::source::sha256(&std::fs::read(root.join(file)).unwrap()))}).collect()};
        std::fs::write(root.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
        let mut exported:serde_json::Value=serde_json::from_slice(&resume_options(&root,Path::new("runs/relocated")).unwrap()).unwrap();
        assert_eq!(exported["seed"].as_u64(),Some(u64::MAX-123));assert_eq!(exported["training_tokens"].as_u64(),Some(9_007_199_254_740_997));assert_eq!(exported["freeze_encoder"],false);
        assert_eq!(exported["output"],"runs/relocated");exported["output"]=recorded["output"].clone();assert_eq!(exported,recorded);
        std::fs::remove_dir_all(root).unwrap();
    }
}
