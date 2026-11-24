//! CPU-only paired referee for strict proposed-mode eval_modes reports.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::eval::{comparison,modes::write_report};

const USAGE:&str="compare_modes (--h070 PINNED_COMPARISON.json | --control REPORT.json --treatment REPORT.json [--bootstrap 2000 --seed 20261016]) --output COMPARISON.json";
enum Comparison { Standard{control:PathBuf,treatment:PathBuf,samples:usize,seed:u64},H070(PathBuf) }
struct Options {comparison:Comparison,output:PathBuf}
fn parse()->Result<Option<Options>,String> {
    let (mut control,mut treatment,mut output,mut samples,mut seed,mut h070)=(None,None,None,None,None,None);
    let mut args=std::env::args().skip(1);
    while let Some(flag)=args.next() {
        if flag=="--help"||flag=="-h" {println!("{USAGE}");return Ok(None);}
        let value=args.next().ok_or_else(||format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--control"=>control=Some(PathBuf::from(value)),
            "--treatment"=>treatment=Some(PathBuf::from(value)),
            "--h070"=>h070=Some(PathBuf::from(value)),
            "--output"=>output=Some(PathBuf::from(value)),
            "--bootstrap"=>samples=Some(value.parse().map_err(|_|"invalid bootstrap count")?),
            "--seed"=>seed=Some(value.parse().map_err(|_|"invalid bootstrap seed")?),
            _=>return Err(format!("unknown option {flag}")),
        }
    }
    let comparison=if let Some(path)=h070{
        if control.is_some()||treatment.is_some()||samples.is_some()||seed.is_some(){return Err("--h070 uses the registered arms, seed and resample count".into());}
        Comparison::H070(path)
    }else{Comparison::Standard{control:control.ok_or("--control is required")?,treatment:treatment.ok_or("--treatment is required")?,
        samples:samples.unwrap_or(2000),seed:seed.unwrap_or(20261016)}};
    Ok(Some(Options {comparison,output:output.ok_or("--output is required")?}))
}
fn main()->ExitCode {
    let options=match parse() {Ok(Some(options))=>options,Ok(None)=>return ExitCode::SUCCESS,
        Err(error)=>{eprintln!("{error}\n{USAGE}");return ExitCode::from(2);}};
    let result=match options.comparison {
        Comparison::Standard{control,treatment,samples,seed}=>comparison::compare(&control,&treatment,samples,seed),
        Comparison::H070(path)=>comparison::h070::compare(&path),
    }.and_then(|report|write_report(&options.output,&report));
    match result {Ok(())=>{println!("{}",options.output.display());ExitCode::SUCCESS},Err(error)=>{eprintln!("comparison failed: {error}");ExitCode::FAILURE}}
}
