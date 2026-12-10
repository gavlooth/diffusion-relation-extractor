//! Average native model weights into an atomic fresh-optimizer initialization bundle.
use std::{error::Error, path::PathBuf};
fn run() -> Result<(), Box<dyn Error>> {
    let mut args=std::env::args_os().skip(1);
    let output=PathBuf::from(args.next().ok_or("usage: average_weights OUTPUT INPUT INPUT...")?);
    let inputs:Vec<_>=args.map(PathBuf::from).collect();
    let report=diffusion_relation_extractor::train::checkpoint_conversion::average_weights(&output,&inputs)?;
    println!("{}",serde_json::to_string_pretty(&report)?);
    Ok(())
}
fn main() { if let Err(error)=run() { eprintln!("{error}"); std::process::exit(1); } }
