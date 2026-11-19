//! H050 count score on exhaustive documents; writes three `dre-completion-diagnostic-1` reports.
use std::path::PathBuf;
use std::process::ExitCode;
use diffusion_relation_extractor::eval::count_score::{Options,evaluate,write};

const USAGE:&str="count_score --bundle DIR --records PREPARED.jsonl --documents N --output CORRUPTED.json --hidden-output HIDDEN.json --start-output START.json --law NAME --hidden-law NAME --start-law NAME";

fn main()->ExitCode {
    let mut named=std::collections::BTreeMap::new();
    let mut args=std::env::args().skip(1);
    while let Some(flag)=args.next() {
        let Some(value)=args.next() else {eprintln!("{flag} needs a value\n{USAGE}");return ExitCode::from(2);};
        named.insert(flag,value);
    }
    let get=|key:&str|named.get(key).cloned().ok_or_else(||format!("{key} is required"));
    let parsed=(||->Result<_,String>{
        let options=Options{bundle:get("--bundle")?.into(),records:get("--records")?.into(),
            documents:get("--documents")?.parse().map_err(|_|"invalid --documents")?,
            laws:[get("--law")?,get("--hidden-law")?,get("--start-law")?]};
        let outputs:[PathBuf;3]=[get("--output")?.into(),get("--hidden-output")?.into(),get("--start-output")?.into()];
        if named.len()!=9 {return Err("unknown or repeated option".into());}
        Ok((options,outputs))
    })();
    let (options,outputs)=match parsed {Ok(value)=>value,Err(error)=>{eprintln!("{error}\n{USAGE}");return ExitCode::from(2);}};
    let result=evaluate(&options).and_then(|reports|{
        for (path,report) in outputs.iter().zip(&reports) {write(path,report)?;}
        Ok(())
    });
    match result {
        Ok(())=>{for path in &outputs {println!("{}",path.display());}ExitCode::SUCCESS},
        Err(error)=>{eprintln!("count score failed: {error}");ExitCode::FAILURE},
    }
}
