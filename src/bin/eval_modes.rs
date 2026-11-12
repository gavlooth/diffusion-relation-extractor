//! Native validation by default; native test requires the explicit frozen test action.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::eval::modes::{Options, write_report};

const USAGE: &str = "eval_modes --bundle DIR (--output REPORT.json | --settings-report) [--split validation|test] [--documents 54|216|1000|N --cohort MANIFEST.json] [--modes all|proposed] [--prepared-root DIR] [--bootstrap 2000] [--bootstrap-seed 20261016] [--threads 4] [--soft-evidence full|relation-only|none --first-step-reference REPORT.json] [--oracle-gold-proposals true --trajectory-reference REPORT.json]";
fn parse() -> Result<(Options, PathBuf, bool, bool), String> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let mut options = Options {bundle:PathBuf::new(), prepared_root:home.join("data/dre/relations/prepared"),
        documents:216, bootstrap_samples:2000, bootstrap_seed:20261016, threads:4,proposed_only:false,cohort_manifest:None,
        soft_evidence:"full".into(),first_step_reference:None,oracle_gold_proposals:false,trajectory_reference:None};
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
            "--soft-evidence" => options.soft_evidence=match value.as_str(){
                "full"|"relation-only"|"none"=>value,_=>return Err("--soft-evidence must be full, relation-only or none".into())},
            "--first-step-reference" => options.first_step_reference=Some(value.into()),
            "--oracle-gold-proposals" => options.oracle_gold_proposals=match value.as_str(){"true"=>true,"false"=>false,_=>return Err("--oracle-gold-proposals must be true or false".into())},
            "--trajectory-reference" => options.trajectory_reference=Some(value.into()),
            "--documents" => {options.documents=value.parse().map_err(|_|"invalid document count")?; documents_explicit=true;},
            "--modes" => options.proposed_only = match value.as_str() {"all"=>false,"proposed"=>true,_=>return Err("--modes must be all or proposed".into())},
            "--split" => test = match value.as_str() {"validation"=>false,"test"=>true,_=>return Err("split must be validation or test".into())},
            "--bootstrap" => options.bootstrap_samples=value.parse().map_err(|_|"invalid bootstrap count")?,
            "--bootstrap-seed" => options.bootstrap_seed=value.parse().map_err(|_|"invalid bootstrap seed")?,
            "--threads" => options.threads=value.parse().map_err(|_|"invalid thread count")?,
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if options.bundle.as_os_str().is_empty() {return Err("--bundle is required".into());}
    if test && documents_explicit {return Err("test split uses its frozen per-shard sample".into());}
    if test&&options.cohort_manifest.is_some(){return Err("frozen diagnostic cohorts cannot open the test split".into());}
    if test&&(options.soft_evidence!="full"||options.first_step_reference.is_some()||options.oracle_gold_proposals||options.trajectory_reference.is_some()){
        return Err("inference attribution cannot open the test split".into());
    }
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
