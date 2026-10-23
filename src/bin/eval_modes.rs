//! Native validation by default; native test requires the explicit frozen test action.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::eval::modes::{Options, write_report};
use diffusion_relation_extractor::eval::prechecks::{Check,PrecheckOptions};

const USAGE: &str = "eval_modes --bundle DIR --output REPORT.json [--split validation|test] [--documents 216|1000] [--prepared-root DIR] [--bootstrap 2000] [--bootstrap-seed 20261016] [--threads 4] [--provided-steps 8] [--precheck coverage|proposer|thresholds --training-state resume.json --revision REVISION --seeds 1|3 --correlated-drop true|false]";
fn parse() -> Result<(Options, PathBuf, bool, Option<PrecheckOptions>, Option<usize>), String> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let mut options = Options {bundle:PathBuf::new(), prepared_root:home.join("data/dre/relations/prepared"),
        documents:216, bootstrap_samples:2000, bootstrap_seed:20261016, threads:4};
    let mut output = None;
    let mut test = false;
    let mut documents_explicit = false;
    let mut check=None;let mut training_state=None;let mut revision=None;let mut seeds=3;let mut correlated_drop=false;
    let mut provided_steps=None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(||format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => options.bundle = value.into(),
            "--output" => output = Some(PathBuf::from(value)),
            "--prepared-root" => options.prepared_root = value.into(),
            "--documents" => {options.documents=value.parse().map_err(|_|"invalid document count")?; documents_explicit=true;},
            "--split" => test = match value.as_str() {"validation"=>false,"test"=>true,_=>return Err("split must be validation or test".into())},
            "--bootstrap" => options.bootstrap_samples=value.parse().map_err(|_|"invalid bootstrap count")?,
            "--bootstrap-seed" => options.bootstrap_seed=value.parse().map_err(|_|"invalid bootstrap seed")?,
            "--threads" => options.threads=value.parse().map_err(|_|"invalid thread count")?,
            "--provided-steps" => provided_steps=Some(value.parse().map_err(|_|"invalid provided step count")?),
            "--precheck" => check=Some(match value.as_str(){"coverage"=>Check::Coverage,"proposer"=>Check::Proposer,"thresholds"=>Check::Thresholds,
                _=>return Err("precheck must be coverage, proposer or thresholds".into())}),
            "--training-state" => training_state=Some(PathBuf::from(value)),
            "--revision" => revision=Some(value),
            "--seeds" => seeds=value.parse().map_err(|_|"invalid proposer seed count")?,
            "--correlated-drop" => correlated_drop=value.parse().map_err(|_|"correlated-drop must be true or false")?,
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if options.bundle.as_os_str().is_empty() {return Err("--bundle is required".into());}
    if test && documents_explicit {return Err("test split uses its frozen per-shard sample".into());}
    if test&&check.is_some(){return Err("prechecks use validation only; native test cannot fit diagnostic settings".into());}
    if provided_steps.is_some_and(|steps|steps!=8){return Err("--provided-steps accepts only8 for the labelled A5 diagnostic".into());}
    if provided_steps.is_some()&&(test||check.is_some()){return Err("provided-step diagnostic uses standard validation only, not test or final-A4 prechecks".into());}
    if check==Some(Check::Thresholds)&&!documents_explicit{options.documents=1000;}
    let precheck=check.map(|check|Ok::<_,String>(PrecheckOptions{check,
        training_state:training_state.clone().ok_or("prechecks require --training-state from the final A4 checkpoint")?,
        revision:revision.clone().ok_or("prechecks require --revision")?,seeds,correlated_drop})).transpose()?;
    if precheck.is_none()&&(training_state.is_some()||revision.is_some()||seeds!=3||correlated_drop){
        return Err("precheck options require --precheck".into());
    }
    Ok((options, output.ok_or("--output is required")?, test, precheck, provided_steps))
}
fn main() -> ExitCode {
    let (options, path, test, precheck, provided_steps) = match parse() {Ok(value)=>value,Err(error)=>{eprintln!("{error}\n{USAGE}");return ExitCode::from(2);}};
    let report = if let Some(precheck)=precheck {diffusion_relation_extractor::eval::prechecks::evaluate(&options,&precheck)}
        else if test {diffusion_relation_extractor::eval::final_test::evaluate(&options)}
        else {diffusion_relation_extractor::eval::modes::evaluate_with_provided_steps(&options,provided_steps)};
    match report.and_then(|report|write_report(&path,&report)) {
        Ok(())=>{println!("{}",path.display());ExitCode::SUCCESS},
        Err(error)=>{eprintln!("evaluation failed: {error}");ExitCode::FAILURE},
    }
}
