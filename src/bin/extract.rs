//! Source-anchored relation extraction (spec §9) with supplied or proposed entities and masked pointers.
//!
//! ```sh
//! cargo run --release --bin extract -- --bundle runs/p2 --entities mentions.json --input document.txt
//! cat document.txt | cargo run --release --bin extract -- --bundle runs/p2 --entities mentions.json
//! ```
//!
//! The input is raw UTF-8 (a file or stdin, read as bytes). `--entities` is a JSON file
//! `{"entities": [{"id": "e1", "mentions": [{"start_byte": 0, "end_byte": 5}]}, ...]}` with spans in raw byte
//! offsets of the input. Without `--entities` the span proposer runs on the cached final source bank.
//! The spec §9 JSON goes to stdout; `--report FILE` writes the verification report (per-step source and token-id
//! checks, every candidate slot's distribution).
//! `--guidance none|energy|constraints|both` selects A9; `--constraint-spec` replaces embedded definitions.
//! `--entity-facts` supplies optional trusted canonical IDs and complete known-type closures.

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use diffusion_relation_extractor::{EntityMentionsFile, Extractor};

struct Options {
    bundle: PathBuf,
    entities: Option<PathBuf>,
    mode: Option<diffusion_relation_extractor::extract::ExtractionMode>,
    input: Option<PathBuf>,
    source_id: Option<String>,
    report: Option<PathBuf>,
    namespace: Option<String>,
    language: Option<String>,
    guidance: Option<String>,
    constraint_specs: Vec<PathBuf>,
    entity_facts: Option<PathBuf>,
}

fn usage() -> &'static str {
    "usage: extract --bundle DIR [--entities MENTIONS.json] [--mode provided_entities|proposed_entities|masked_pointer] [--namespace NAME] [--language CODE] [--guidance none|energy|constraints|both] [--constraint-spec RULES.json ...] [--entity-facts FACTS.json] [--input FILE] [--source-id ID] [--report FILE]\n\
     (reads stdin when --input is absent)"
}

fn parse() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let (mut bundle, mut entities, mut input, mut source_id, mut report) = (None, None, None, None, None);
    let mut mode = None;
    let (mut namespace, mut language) = (None, None);
    let (mut guidance,mut constraint_specs,mut entity_facts)=(None,Vec::new(),None);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--entities" => entities = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--source-id" => source_id = Some(value),
            "--report" => report = Some(PathBuf::from(value)),
            "--namespace" => namespace = Some(value),
            "--language" => language = Some(value),
            "--guidance" => {
                if !matches!(value.as_str(),"none"|"energy"|"constraints"|"both"){return Err(format!("unknown guidance mode {value}"));}
                guidance=Some(value);
            },
            "--constraint-spec" => constraint_specs.push(PathBuf::from(value)),
            "--entity-facts" => entity_facts=Some(PathBuf::from(value)),
            "--mode" => mode = Some(match value.as_str() {
                "provided_entities" => diffusion_relation_extractor::extract::ExtractionMode::ProvidedEntities,
                "proposed_entities" => diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities,
                "masked_pointer" => diffusion_relation_extractor::extract::ExtractionMode::MaskedPointer,
                _ => return Err(format!("unknown extraction mode {value}")),
            }),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(Options {
        bundle: bundle.ok_or("--bundle is required")?,
        entities,
        mode,
        input,
        source_id,
        report,
        namespace,
        language,
        guidance,
        constraint_specs,
        entity_facts,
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
    let entities: Option<EntityMentionsFile> = options.entities.as_ref().map(|path| {
        let json = std::fs::read_to_string(path).map_err(|e|format!("{}: {e}",path.display()))?;
        serde_json::from_str(&json).map_err(|e|format!("{}: {e}",path.display()))
    }).transpose()?;
    let source_id = options.source_id.clone().unwrap_or_else(|| match &options.input {
        Some(path) => path.file_stem().map_or_else(|| "stdin".to_string(), |s| s.to_string_lossy().into_owned()),
        None => "stdin".to_string(),
    });

    let mut extractor = Extractor::from_bundle(&options.bundle).map_err(|e| e.to_string())?;
    extractor.calibration_namespace = options.namespace;
    extractor.calibration_language = options.language;
    if let Some(mode)=options.guidance {
        extractor.config.guidance.energy_enabled=matches!(mode.as_str(),"energy"|"both");
        extractor.config.guidance.constraints_enabled=matches!(mode.as_str(),"constraints"|"both");
    }
    if !options.constraint_specs.is_empty(){
        extractor.config.guidance.constraint_specs=options.constraint_specs.iter().map(|path|{
            let json=std::fs::read_to_string(path).map_err(|e|format!("{}: {e}",path.display()))?;
            dre_relations::factor_constraints::OntologyConstraints::from_json(&json)
        }).collect::<Result<Vec<_>,String>>()?;
    }
    if let Some(path)=options.entity_facts {
        let json=std::fs::read_to_string(&path).map_err(|e|format!("{}: {e}",path.display()))?;
        extractor.entity_facts=Some(serde_json::from_str(&json).map_err(|e|format!("{}: {e}",path.display()))?);
    }
    let mode = options.mode.unwrap_or(if entities.is_some() {
        diffusion_relation_extractor::extract::ExtractionMode::ProvidedEntities
    } else { diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities });
    let extraction = extractor.extract_mode(&source_id, &text_raw, entities.as_ref().map(|e|e.entities.as_slice()), mode).map_err(|e| e.to_string())?;
    if let Some(path) = &options.report {
        let report = extractor.report(&text_raw, &extraction);
        let json = serde_json::to_string_pretty(&report).expect("report serializes");
        std::fs::write(path, json).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let mut output = serde_json::to_value(&extraction.output).expect("output serializes");
    output.as_object_mut().expect("output object").insert("mode".into(),serde_json::to_value(extraction.mode).expect("mode serializes"));
    println!("{}", serde_json::to_string_pretty(&output).expect("output serializes"));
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
