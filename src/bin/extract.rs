//! Source-anchored relation extraction (spec §9) from a checkpoint bundle, in provided-entity mode.
//!
//! ```sh
//! cargo run --release --bin extract -- --bundle runs/p2 --entities mentions.json --input document.txt
//! cat document.txt | cargo run --release --bin extract -- --bundle runs/p2 --entities mentions.json
//! ```
//!
//! The input is raw UTF-8 (a file or stdin, read as bytes). `--entities` is a JSON file
//! `{"entities": [{"id": "e1", "mentions": [{"start_byte": 0, "end_byte": 5}]}, ...]}` with spans in raw byte
//! offsets of the input. It is required: the span proposer of end-to-end mode (PLAN M10) is not implemented.
//! The spec §9 JSON goes to stdout; `--report FILE` writes the verification report (per-step source and token-id
//! checks, every candidate slot's distribution).

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use diffusion_relation_extractor::{EntityMentionsFile, Extractor};

struct Options {
    bundle: PathBuf,
    entities: PathBuf,
    input: Option<PathBuf>,
    source_id: Option<String>,
    report: Option<PathBuf>,
}

fn usage() -> &'static str {
    "usage: extract --bundle DIR --entities MENTIONS.json [--input FILE] [--source-id ID] [--report FILE]\n\
     (reads stdin when --input is absent)"
}

fn parse() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let (mut bundle, mut entities, mut input, mut source_id, mut report) = (None, None, None, None, None);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--entities" => entities = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--source-id" => source_id = Some(value),
            "--report" => report = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(Options {
        bundle: bundle.ok_or("--bundle is required")?,
        entities: entities.ok_or(
            "--entities is required: provided-entity mode only (the end-to-end span proposer, PLAN M10, is not implemented)",
        )?,
        input,
        source_id,
        report,
    })
}

fn run(options: Options) -> Result<(), String> {
    let text_raw = match &options.input {
        Some(path) => std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?,
        None => {
            let mut bytes = Vec::new();
            std::io::stdin().read_to_end(&mut bytes).map_err(|e| format!("stdin: {e}"))?;
            bytes
        }
    };
    let entities_json =
        std::fs::read_to_string(&options.entities).map_err(|e| format!("{}: {e}", options.entities.display()))?;
    let entities: EntityMentionsFile =
        serde_json::from_str(&entities_json).map_err(|e| format!("{}: {e}", options.entities.display()))?;
    let source_id = options.source_id.clone().unwrap_or_else(|| match &options.input {
        Some(path) => path.file_stem().map_or_else(|| "stdin".to_string(), |s| s.to_string_lossy().into_owned()),
        None => "stdin".to_string(),
    });

    let extractor = Extractor::from_bundle(&options.bundle).map_err(|e| e.to_string())?;
    if let Some(manifest) = extractor.manifest.as_ref().filter(|manifest| manifest.phase < 2) {
        eprintln!(
            "warning: {} is a phase-{} bundle; its annotation denoiser has not been trained (train phase 2 first)",
            options.bundle.display(),
            manifest.phase
        );
    }
    let extraction = extractor.extract(&source_id, &text_raw, &entities.entities).map_err(|e| e.to_string())?;
    if let Some(path) = &options.report {
        let report = extractor.report(&text_raw, &extraction);
        let json = serde_json::to_string_pretty(&report).expect("report serializes");
        std::fs::write(path, json).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!("{}", extraction.output.to_json());
    Ok(())
}

fn main() -> ExitCode {
    let options = match parse() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}\n{}", usage());
            return ExitCode::from(2);
        }
    };
    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("extract failed: {message}");
            ExitCode::FAILURE
        }
    }
}
