//! CPU-only paired referee for the registered H070 comparison of eval_modes reports.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::eval::{comparison,modes::write_report};

const USAGE:&str="compare_modes --h070 PINNED_COMPARISON.json --output COMPARISON.json";
struct Options {pins:PathBuf,output:PathBuf}
fn parse()->Result<Option<Options>,String> {
    let (mut pins,mut output)=(None,None);
    let mut args=std::env::args().skip(1);
    while let Some(flag)=args.next() {
        if flag=="--help"||flag=="-h" {println!("{USAGE}");return Ok(None);}
        let value=args.next().ok_or_else(||format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--h070"=>pins=Some(PathBuf::from(value)),
            "--output"=>output=Some(PathBuf::from(value)),
            _=>return Err(format!("unknown option {flag}")),
        }
    }
    Ok(Some(Options {pins:pins.ok_or("--h070 is required")?,output:output.ok_or("--output is required")?}))
}
fn main()->ExitCode {
    let options=match parse() {Ok(Some(options))=>options,Ok(None)=>return ExitCode::SUCCESS,
        Err(error)=>{eprintln!("{error}\n{USAGE}");return ExitCode::from(2);}};
    let result=comparison::h070::compare(&options.pins).and_then(|report|write_report(&options.output,&report));
    match result {Ok(())=>{println!("{}",options.output.display());ExitCode::SUCCESS},Err(error)=>{eprintln!("comparison failed: {error}");ExitCode::FAILURE}}
}
