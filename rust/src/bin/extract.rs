//! Whole-triplet diffusion over immutable source, optionally conditioned on supplied spans.
//!
//! ```sh
//! cargo run --release --bin extract -- --bundle runs/p2 --schema redfm --source redfm --language en --max-slots 512 --max-calls 320 --entities mentions.json --input document.txt
//! ```
//!
//! The input is raw UTF-8 (a file or stdin, read as bytes). `--entities` is a JSON file
//! `{"entities": [{"id": "e1", "mentions": [{"start_byte": 0, "end_byte": 5}]}, ...]}` with spans in raw byte
//! offsets of the input. Without `--entities`, learned relation queries resolve boundaries in the source.
//! The spec §9 JSON goes to stdout; `--report FILE` writes the verification report (per-step source and token-id
//! checks, every candidate slot's distribution).
//! `--entity-facts` supplies optional trusted canonical IDs and complete known-type closures.
//! `--schema` selects the exact native output task. It may be omitted only when the bundle records a default;
//! `--ontology FILE` instead supplies `{"version":"semantic-definitions-v1","labels":["NO_RELATION","custom:id"],"no_relation":"NO_RELATION",
//! "relations":[{"id":"NO_RELATION","name":"No relation","description":"No relationship is asserted between the directed subject and object."},
//! {"id":"custom:id","name":"Relation name","description":"The meaning of this directed relation."}]}`.
//! Include the bundle's exact EMPTY definition; custom relation counts do not reload weights.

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
    source:String,
    language:String,
    max_slots:usize,
    max_calls:usize,
    timeout_ms:Option<u64>,
    report: Option<PathBuf>,
    output_schema: Option<String>,
    ontology: Option<PathBuf>,
    entity_facts: Option<PathBuf>,
}

fn usage() -> &'static str {
    "usage: extract --bundle DIR --source DATASET --language LANGUAGE --max-slots N --max-calls N [--timeout-ms N] [--schema NAME | --ontology ONTOLOGY.json] [--entities MENTIONS.json] [--mode provided_entities|proposed_entities] [--entity-facts FACTS.json] [--input FILE] [--source-id ID] [--report FILE]\n\
     (reads stdin when --input is absent)"
}

fn parse(mut args:impl Iterator<Item=String>)->Result<Options,String>{
    let (mut bundle, mut entities, mut input, mut source_id, mut report) = (None, None, None, None, None);
    let mut mode = None;
    let mut output_schema = None;
    let mut ontology = None;
    let mut entity_facts=None;
    let (mut source,mut language,mut max_slots,mut max_calls,mut timeout_ms)=(None,None,None,None,None);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--entities" => entities = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--source" => source=Some(value),
            "--language" => language=Some(value),
            "--max-slots" => max_slots=Some(value.parse::<usize>().map_err(|_|"invalid --max-slots")?),
            "--max-calls" => max_calls=Some(value.parse::<usize>().map_err(|_|"invalid --max-calls")?),
            "--timeout-ms" => timeout_ms=Some(value.parse::<u64>().map_err(|_|"invalid --timeout-ms")?),
            "--source-id" => source_id = Some(value),
            "--report" => report = Some(PathBuf::from(value)),
            "--schema" => output_schema = Some(value),
            "--ontology" => ontology = Some(PathBuf::from(value)),
            "--entity-facts" => entity_facts=Some(PathBuf::from(value)),
            "--mode" => mode = Some(match value.as_str() {
                "provided_entities" => diffusion_relation_extractor::extract::ExtractionMode::ProvidedEntities,
                "proposed_entities" => diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities,
                _ => return Err(format!("unknown extraction mode {value}")),
            }),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if output_schema.is_some()&&ontology.is_some(){return Err("--schema and --ontology are mutually exclusive".into());}
    Ok(Options {
        bundle: bundle.ok_or("--bundle is required")?,
        entities,
        mode,
        input,
        source_id,
        source:source.filter(|s|!s.is_empty()).ok_or("--source is required")?,
        language:language.filter(|s|!s.is_empty()).ok_or("--language is required")?,
    // Simplification X16 (operational limit): the CLI has no implicit slot/call budget; callers must choose both ceilings explicitly.
        max_slots:max_slots.filter(|&n|n>0).ok_or("--max-slots must be positive")?,
        max_calls:max_calls.filter(|&n|n>0).ok_or("--max-calls must be positive")?,
        timeout_ms,
        report,
        output_schema,
        ontology,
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
    let ontology:Option<diffusion_relation_extractor::OntologyConfig>=options.ontology.as_ref().map(|path|{
        let json=std::fs::read_to_string(path).map_err(|error|format!("{}: {error}",path.display()))?;
        serde_json::from_str(&json).map_err(|error|format!("{}: {error}",path.display()))
    }).transpose()?;
    let source_id = options.source_id.clone().unwrap_or_else(|| match &options.input {
        Some(path) => path.file_stem().map_or_else(|| "stdin".to_string(), |s| s.to_string_lossy().into_owned()),
        None => "stdin".to_string(),
    });

    let mut extractor = Extractor::from_bundle(&options.bundle).map_err(|e| e.to_string())?;
    extractor.output_schema = options.output_schema;
    extractor.capture_diagnostics=options.report.is_some();
    if let Some(path)=options.entity_facts {
        let json=std::fs::read_to_string(&path).map_err(|e|format!("{}: {e}",path.display()))?;
        extractor.entity_facts=Some(serde_json::from_str(&json).map_err(|e|format!("{}: {e}",path.display()))?);
    }
    let mode = options.mode.unwrap_or(if entities.is_some() {
        diffusion_relation_extractor::extract::ExtractionMode::ProvidedEntities
    } else { diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities });
    let provided=entities.as_ref().map(|entities|entities.entities.as_slice());
    let deadline=options.timeout_ms.map(|ms|std::time::Instant::now().checked_add(std::time::Duration::from_millis(ms)).ok_or("deadline overflow")).transpose()?;
    let request=diffusion_relation_extractor::extract::ExtractionRequest{source:&options.source,language:&options.language,
        limits:diffusion_relation_extractor::extract::ExtractionLimits{max_slots:options.max_slots,max_calls:options.max_calls,deadline}};
    let extraction=if let Some(ontology)=ontology.as_ref(){
        extractor.extract_mode_with_ontology(&source_id,&text_raw,provided,mode,ontology,request)
    }else{extractor.extract_mode(&source_id,&text_raw,provided,mode,request)}.map_err(|error|error.to_string())?;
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
    fn args(values:&[&str])->impl Iterator<Item=String>{
        ["--source","redfm","--language","en","--max-slots","32","--max-calls","8"].into_iter()
            .chain(values.iter().copied()).map(str::to_owned).collect::<Vec<_>>().into_iter()
    }
    #[test]
    fn explicit_source_identity_is_preserved_for_replay(){
        let options=parse(args(&["--bundle","bundle","--input","document.txt","--source-id","roundtrip"])).unwrap();
        assert_eq!(options.source_id.as_deref(),Some("roundtrip"));
        assert_eq!(options.input,Some(PathBuf::from("document.txt")));
        let options=parse(args(&["--bundle","bundle","--schema","redfm"])).unwrap();
        assert_eq!(options.output_schema.as_deref(),Some("redfm"));
        let options=parse(args(&["--bundle","bundle","--ontology","relations.json"])).unwrap();
        assert_eq!(options.ontology,Some(PathBuf::from("relations.json")));
        assert!(parse(args(&["--bundle","bundle","--schema","redfm","--ontology","relations.json"]))
            .err().unwrap().contains("mutually exclusive"));
    }
    #[test]
    fn triplet_cli_has_no_legacy_output_controls(){
        for values in [
            ["--bundle","bundle","--energy","on"],
            ["--bundle","bundle","--namespace","temperature-fit"],
            ["--bundle","bundle","--constraint-spec","rules.json"],
        ]{
            assert!(parse(args(&values)).err().unwrap().contains("unknown option"));
        }
    }
}
