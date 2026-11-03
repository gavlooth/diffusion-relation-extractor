//! Fit preserved fixed-label relation functions into a current CUDA checkpoint.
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
    if args.len()!=6||args[0]!="--source"||args[2]!="--fixed-relations"||args[4]!="--output"{
        return Err("usage: BURN_DEVICE=cuda migrate_relation_warm_start --source CURRENT_V5_BUNDLE --fixed-relations PRESERVED_FIXED_LABEL_BUNDLE --output NEW_DIR\n       migrate_relation_warm_start --write-resume-options BUNDLE --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json".into());
    }
    let manifest=diffusion_relation_extractor::train::relation_warm_start_conversion::migrate_relation_warm_start(
        Path::new(&args[1]),Path::new(&args[3]),Path::new(&args[5])).map_err(|e|e.to_string())?;
    println!("{}",serde_json::json!({"source":args[1],"fixed_relations":args[3],"output":args[5],
        "optimizer_steps":manifest.optimizer_steps,"conversion":"relation_warm_start_conversion.json",
        "source_modified":false,"fixed_relations_modified":false,
        "candidate_selection_policy_unchanged":true,"resume_bytes_unchanged":true}));Ok(())
}
fn main()->ExitCode{match run(&std::env::args().skip(1).collect::<Vec<_>>()){Ok(())=>ExitCode::SUCCESS,Err(e)=>{eprintln!("{e}");ExitCode::FAILURE}}}

#[cfg(test)]
mod tests{
    use super::*;
    use diffusion_relation_extractor::train::checkpoint_bundle::{
        BUNDLE_FORMAT,BundleManifest,CONFIG_FILE,MANIFEST_FILE,TOKENIZER_CONFIG_FILE,WEIGHTS_FILE};
    use diffusion_relation_extractor::train::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE};
    use diffusion_relation_extractor::train::production_loop::ProductionOptions;
    use serde_json::{Value,json};
    use std::collections::BTreeMap;

    #[test]
    fn native_resume_option_export_changes_only_output_and_never_overwrites(){
        let root=std::env::temp_dir().join(format!("dre-relation-warm-start-options-{}",burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let bundle=root.join("bundle");std::fs::create_dir(&bundle).unwrap();
        let options=ProductionOptions{output:"preserved-run".into(),freeze_encoder:false,
            train_indefinitely:true,learning_rate:0.000_019_999_999_999_999_997,
            seed:18_446_744_073_709_551_557,training_tokens:9_007_199_254_740_993,
            ..ProductionOptions::default()};
        let saved_options=serde_json::to_value(&options).unwrap();
        let resume=json!({"version":1,"next_step":179411,"total_steps":200000,
            "elapsed_seconds":12345.678901234567,"consumed_tokens":9007199254740993u64,
            "rng_seed":18446744073709551557u64,"accumulation":options.accumulation,
            "batch_documents":options.batch_documents,"batch_tokens":options.batch_tokens,
            "packing":{"row_tokens":512,"row_slots":256,"max_padded_tokens":2048,"max_padded_slots":1024,
                "length_bucket":32,"max_document_tokens":4096},
            "packing_policy":diffusion_relation_extractor::train::production_packing::PACKING_POLICY,
            "best_f1":0.15351720074460268,"latest_f1":0.14932761589047627,
            "loader":{"labels":["NO_RELATION"],"next_sequence":9007199254740993u64},
            "validation_identity":"native-selection-unchanged","validation_per_shard":2,
            "recorded_options":saved_options,"tensor_transfer":null,"nonfinite_gradient_retries":0,
            "nonfinite_gradient_failures":0,"failed_batch":null});
        let resume_bytes=serde_json::to_vec_pretty(&resume).unwrap();
        std::fs::write(bundle.join(RESUME_FILE),&resume_bytes).unwrap();
        for name in[CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,OPTIMIZER_FILE]{
            std::fs::write(bundle.join(name),name.as_bytes()).unwrap();
        }
        let files=[CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,OPTIMIZER_FILE,RESUME_FILE].into_iter()
            .map(|name|diffusion_relation_extractor::train::checkpoint_bundle::FileChecksum{
                file:name.into(),sha256:dre_text::source::sha256_hex(&dre_text::source::sha256(
                    &std::fs::read(bundle.join(name)).unwrap()))}).collect();
        let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:179411,
            relation_prior:"uniform".into(),ablation_switches:BTreeMap::new(),files};
        std::fs::write(bundle.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
        let output=root.join("new-run");let exported=root.join("options.json");
        let args=vec!["--write-resume-options".into(),bundle.display().to_string(),
            "--output-root".into(),output.display().to_string(),"--options".into(),exported.display().to_string()];
        run(&args).unwrap();
        let mut expected=saved_options;
        expected["output"]=serde_json::to_value(&output).unwrap();
        let actual:Value=serde_json::from_slice(&std::fs::read(&exported).unwrap()).unwrap();
        assert_eq!(actual,expected,"native options export changes only the managed output root");
        assert_eq!(std::fs::read(bundle.join(RESUME_FILE)).unwrap(),resume_bytes,
            "the export helper must preserve source resume precision and selection history");
        assert!(run(&args).is_err(),"existing options are never overwritten");
        assert_eq!(serde_json::from_slice::<Value>(&std::fs::read(&exported).unwrap()).unwrap(),expected);
        std::fs::remove_dir_all(root).unwrap();
    }
}
