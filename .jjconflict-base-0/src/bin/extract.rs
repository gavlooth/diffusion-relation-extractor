//! Source-anchored extraction with supplied entities or full-source boundary queries (EXP-004).
//!
//! ```sh
//! cargo run --release --bin extract -- --bundle runs/p2 --schema redfm --entities mentions.json --input document.txt
//! cat document.txt | cargo run --release --bin extract -- --bundle runs/p2 --schema redfm --entities mentions.json
//! ```
//!
//! The input is raw UTF-8 (a file or stdin, read as bytes). `--entities` is a JSON file
//! `{"entities": [{"id": "e1", "mentions": [{"start_byte": 0, "end_byte": 5}]}, ...]}` with spans in raw byte
//! offsets of the input. Without `--entities`, learned relation queries resolve boundaries in the source.
//! The spec §9 JSON goes to stdout; `--report FILE` writes the verification report (per-step source and token-id
//! checks, every candidate slot's distribution).
//! `--energy on|off` enables or disables learned energy features used by Fact selection.
//! `--entity-facts` supplies optional trusted canonical IDs and complete known-type closures.
//! `--schema` selects the exact native output task. It may be omitted only when the bundle records a default;
//! `--namespace` selects calibration independently and never supplies an output schema.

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
    output_schema: Option<String>,
    language: Option<String>,
    energy:Option<bool>,
    entity_facts: Option<PathBuf>,
}

fn usage() -> &'static str {
    "usage: extract --bundle DIR [--schema NAME] [--entities MENTIONS.json] [--mode provided_entities|proposed_entities] [--namespace NAME] [--language CODE] [--energy on|off] [--entity-facts FACTS.json] [--input FILE] [--source-id ID] [--report FILE]\n\
     (reads stdin when --input is absent)"
}

fn parse(mut args:impl Iterator<Item=String>)->Result<Options,String>{
    let (mut bundle, mut entities, mut input, mut source_id, mut report) = (None, None, None, None, None);
    let mut mode = None;
    let (mut namespace, mut language) = (None, None);
    let (mut energy,mut entity_facts)=(None,None);
    let mut output_schema = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--entities" => entities = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--source-id" => source_id = Some(value),
            "--report" => report = Some(PathBuf::from(value)),
            "--namespace" => namespace = Some(value),
            "--schema" => output_schema = Some(value),
            "--language" => language = Some(value),
            "--energy"=>energy=Some(match value.as_str(){
                "on"=>true,"off"=>false,_=>return Err(format!("energy must be on or off, got {value}")),
            }),
            "--entity-facts" => entity_facts=Some(PathBuf::from(value)),
            "--mode" => mode = Some(match value.as_str() {
                "provided_entities" => diffusion_relation_extractor::extract::ExtractionMode::ProvidedEntities,
                "proposed_entities" => diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities,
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
        output_schema,
        language,
        energy,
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
    extractor.output_schema = options.output_schema;
    extractor.calibration_language = options.language;
    extractor.capture_diagnostics=options.report.is_some();
    if let Some(energy)=options.energy{extractor.config.guidance.energy_enabled=energy;}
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
    let options=match parse(std::env::args().skip(1)){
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

#[cfg(test)]
mod tests{
    use super::*;
    fn args(values:&[&str])->impl Iterator<Item=String>{values.iter().map(|value|(*value).to_owned()).collect::<Vec<_>>().into_iter()}
    #[test]
    fn explicit_source_identity_is_preserved_for_replay(){
        let options=parse(args(&["--bundle","bundle","--input","document.txt","--source-id","roundtrip"])).unwrap();
        assert_eq!(options.source_id.as_deref(),Some("roundtrip"));
        assert_eq!(options.input,Some(PathBuf::from("document.txt")));
        let options=parse(args(&["--bundle","bundle","--schema","redfm","--namespace","temperature-fit"])).unwrap();
        assert_eq!(options.output_schema.as_deref(),Some("redfm"));
        assert_eq!(options.namespace.as_deref(),Some("temperature-fit"));
    }
    #[test]
    fn exp004_cli_has_only_energy_control_and_no_hard_rule_override(){
        assert_eq!(parse(args(&["--bundle","bundle","--energy","off"])).unwrap().energy,Some(false));
        assert_eq!(parse(args(&["--bundle","bundle","--energy","on"])).unwrap().energy,Some(true));
        for values in [
            ["--bundle","bundle","--guidance","none"],
            ["--bundle","bundle","--guidance","energy"],
            ["--bundle","bundle","--constraint-spec","rules.json"],
        ]{
            assert!(parse(args(&values)).err().unwrap().contains("unknown option"));
        }
        assert!(parse(args(&["--bundle","bundle","--energy","maybe"])).err().unwrap().contains("on or off"));
    }
}
