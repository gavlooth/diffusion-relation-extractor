//! Native validation by default; native test requires the explicit frozen test action.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::eval::modes::{Options, write_report};

const USAGE: &str = "eval_modes --bundle DIR (--output REPORT.json | --settings-report) --max-slots N --max-calls N [--deadlines RECORD_HASH_TO_MILLISECONDS.json] [--trusted-inventory MANIFEST.json --trusted-inventory-sha256 HASH] [--split validation|test] [--documents N --cohort MANIFEST.json] [--modes all|proposed] [--prepared-root DIR] [--bootstrap N] [--bootstrap-seed N] [--threads N] [--max-padded-tokens N] [--gold-likelihood on|off]";
fn parse() -> Result<(Options, PathBuf, bool, bool), String> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let mut options = Options {bundle:PathBuf::new(), prepared_root:home.join("data/dre/relations/prepared"),
        documents:216, bootstrap_samples:2000, bootstrap_seed:20261124, threads:4,proposed_only:false,cohort_manifest:None,
        max_slots:0,max_calls:0,deadlines:None,trusted_inventory:None,trusted_inventory_sha256:None,max_padded_tokens:2048,gold_likelihood:true};
    let mut output = None;
    let mut test = false;
    let mut documents_explicit = false;
    let mut settings=false;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag=="--settings-report"{settings=true;continue;}
        let value = args.next().ok_or_else(||format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => options.bundle = value.into(),
            "--output" => output = Some(PathBuf::from(value)),
            "--prepared-root" => options.prepared_root = value.into(),
            "--cohort" => options.cohort_manifest=Some(value.into()),
            "--max-slots" => options.max_slots=value.parse().map_err(|_|"invalid --max-slots")?,
            "--max-calls" => options.max_calls=value.parse().map_err(|_|"invalid --max-calls")?,
            "--deadlines" => options.deadlines=Some(value.into()),
            "--trusted-inventory" => options.trusted_inventory=Some(value.into()),
            "--trusted-inventory-sha256" => options.trusted_inventory_sha256=Some(value),
            "--documents" => {options.documents=value.parse().map_err(|_|"invalid document count")?; documents_explicit=true;},
            "--modes" => options.proposed_only = match value.as_str() {"all"=>false,"proposed"=>true,_=>return Err("--modes must be all or proposed".into())},
            "--split" => test = match value.as_str() {"validation"=>false,"test"=>true,_=>return Err("split must be validation or test".into())},
            "--bootstrap" => options.bootstrap_samples=value.parse().map_err(|_|"invalid bootstrap count")?,
            "--bootstrap-seed" => options.bootstrap_seed=value.parse().map_err(|_|"invalid bootstrap seed")?,
            "--threads" => options.threads=value.parse().map_err(|_|"invalid thread count")?,
            "--max-padded-tokens" => options.max_padded_tokens=value.parse().map_err(|_|"invalid --max-padded-tokens")?,
            "--gold-likelihood" => options.gold_likelihood = match value.as_str() {"on"=>true,"off"=>false,_=>return Err("--gold-likelihood must be on or off".into())},
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if options.bundle.as_os_str().is_empty() {return Err("--bundle is required".into());}
    if !settings&&(options.max_calls==0||options.max_slots==0){return Err("--max-slots and --max-calls must specify positive operational limits".into());}
    if options.trusted_inventory.is_some()!=options.trusted_inventory_sha256.is_some(){return Err("trusted inventory path and SHA-256 must be supplied together".into());}
    if test && documents_explicit {return Err("test split uses its frozen per-shard sample".into());}
    if test&&options.cohort_manifest.is_some(){return Err("frozen diagnostic cohorts cannot open the test split".into());}
    if test&&!options.gold_likelihood{return Err("the test split always measures the gold likelihood".into());}
    Ok((options, output.or_else(||settings.then(PathBuf::new)).ok_or("--output is required")?, test,settings))
}
fn main() -> ExitCode {
    let (options, path, test,settings) = match parse() {Ok(value)=>value,Err(error)=>{eprintln!("{error}\n{USAGE}");return ExitCode::from(2);}};
    if settings{
        return match diffusion_relation_extractor::settings::report(&options.bundle){
            Ok(report)=>{println!("{report}");ExitCode::SUCCESS},
            Err(error)=>{eprintln!("{error}");ExitCode::FAILURE},
        };
    }
    let result=if test {
        diffusion_relation_extractor::eval::final_test::evaluate(&options)
            .and_then(|report|write_report(&path,&report))
    } else {
        diffusion_relation_extractor::eval::modes::evaluate(&options)
            .and_then(|evaluation|diffusion_relation_extractor::eval::modes::write_evaluation(&path,&evaluation))
    };
    match result {
        Ok(())=>{println!("{}",path.display());ExitCode::SUCCESS},
        Err(error)=>{eprintln!("evaluation failed: {error}");ExitCode::FAILURE},
    }
}
