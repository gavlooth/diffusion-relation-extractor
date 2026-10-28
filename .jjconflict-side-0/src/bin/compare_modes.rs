//! CPU-only paired referee for strict proposed-mode eval_modes reports.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::eval::{comparison,modes::write_report};

const USAGE:&str="compare_modes --control REPORT.json --treatment REPORT.json --output COMPARISON.json [--bootstrap 2000] [--seed 20261016]";
struct Options {control:PathBuf,treatment:PathBuf,output:PathBuf,samples:usize,seed:u64}
fn parse()->Result<Option<Options>,String> {
    let mut control=None;let mut treatment=None;let mut output=None;let mut samples=2000;let mut seed=20261016;
    let mut args=std::env::args().skip(1);
    while let Some(flag)=args.next() {
        if flag=="--help"||flag=="-h" {println!("{USAGE}");return Ok(None);}
        let value=args.next().ok_or_else(||format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--control"=>control=Some(PathBuf::from(value)),
            "--treatment"=>treatment=Some(PathBuf::from(value)),
            "--output"=>output=Some(PathBuf::from(value)),
            "--bootstrap"=>samples=value.parse().map_err(|_|"invalid bootstrap count")?,
            "--seed"=>seed=value.parse().map_err(|_|"invalid bootstrap seed")?,
            _=>return Err(format!("unknown option {flag}")),
        }
    }
    Ok(Some(Options {control:control.ok_or("--control is required")?,treatment:treatment.ok_or("--treatment is required")?,
        output:output.ok_or("--output is required")?,samples,seed}))
}
fn main()->ExitCode {
    let options=match parse() {Ok(Some(options))=>options,Ok(None)=>return ExitCode::SUCCESS,
        Err(error)=>{eprintln!("{error}\n{USAGE}");return ExitCode::from(2);}};
    let result=comparison::compare(&options.control,&options.treatment,options.samples,options.seed).and_then(|report| {
        eprintln!("strict proposed F1 delta: {}; decision: {}",report["primary"]["treatment_minus_control"],report["primary"]["go_no_go"]);
        write_report(&options.output,&report)
    });
    match result {Ok(())=>{println!("{}",options.output.display());ExitCode::SUCCESS},Err(error)=>{eprintln!("comparison failed: {error}");ExitCode::FAILURE}}
}
