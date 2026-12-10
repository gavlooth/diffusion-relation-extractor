//! Extract proposed tuples for an immutable, explicitly train-only record inventory.
use diffusion_relation_extractor::{data::Record, Extractor, extract::ExtractionMode};
use dre_text::source::sha256_hex;
use serde::Serialize;
use std::{collections::HashSet, env, fs, io::{BufRead, BufReader, Write}, path::{Path, PathBuf}, process::ExitCode};
use diffusion_relation_extractor::train::checkpoint_bundle::checksum;

#[derive(Serialize)]
struct Tuple { subject_span: dre_text::ByteSpan, predicate_id: String, object_span: dre_text::ByteSpan }
#[derive(Serialize)]
struct OutputRecord {
    split: String, source: String, language: String, id: String, record_sha256: String, tuples: Vec<Tuple>,
}
#[derive(Serialize)]
struct Output {
    format: &'static str, model_sha256: String, evaluator_sha256: String, bundle_sha256: String,
    input_records_sha256: String, records: Vec<OutputRecord>,
}
struct Options { bundle: PathBuf, records: PathBuf, output: PathBuf, max_slots:usize, max_calls:usize }
fn parse() -> Result<Options,String> {
    let mut values = std::collections::BTreeMap::new();
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        let value = args.next().ok_or_else(|| format!("{key} needs a value"))?;
        if !matches!(key.as_str(), "--bundle"|"--records"|"--output"|"--max-slots"|"--max-calls") { return Err(format!("unknown option {key}")); }
        if values.insert(key.clone(),value).is_some() { return Err(format!("duplicate option {key}")); }
    }
    let required=|key:&str|values.get(key).map(PathBuf::from).ok_or_else(||format!("{key} is required"));
    let limit=|key:&str|values.get(key).and_then(|s|s.parse::<usize>().ok()).filter(|&n|n>0)
        .ok_or_else(||format!("{key} must specify a positive resource bound"));
    Ok(Options{bundle:required("--bundle")?,records:required("--records")?,output:required("--output")?,
        max_slots:limit("--max-slots")?,max_calls:limit("--max-calls")?})
}
fn resolved_leaf(path:&Path)->Result<PathBuf,String> {
    let absolute=if path.is_absolute(){path.to_owned()}else{env::current_dir().map_err(|e|e.to_string())?.join(path)};
    if fs::symlink_metadata(&absolute).is_ok() { return fs::canonicalize(&absolute).map_err(|e|format!("{}: {e}",absolute.display())); }
    let parent=absolute.parent().ok_or_else(||format!("{} has no parent",absolute.display()))?;
    let parent=fs::canonicalize(parent).map_err(|e|format!("{}: {e}",parent.display()))?;
    let name=absolute.file_name().ok_or_else(||format!("{} has no filename",absolute.display()))?;
    Ok(parent.join(name))
}
fn same_file(a:&Path,b:&Path)->bool {
    if a==b{return true;}
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a),Ok(b))=(fs::metadata(a),fs::metadata(b)){return a.dev()==b.dev()&&a.ino()==b.ino();}
    }
    false
}
fn execute(options:Options)->Result<(),String> {
    let input_bytes=fs::read(&options.records).map_err(|e|format!("{}: {e}",options.records.display()))?;
    let records_path=fs::canonicalize(&options.records).map_err(|e|format!("{}: {e}",options.records.display()))?;
    let bundle_path=fs::canonicalize(&options.bundle).map_err(|e|format!("{}: {e}",options.bundle.display()))?;
    let manifest_path=bundle_path.join("manifest.json");
    let manifest_bytes=fs::read(&manifest_path).map_err(|e|format!("{}: {e}",manifest_path.display()))?;
    let manifest:diffusion_relation_extractor::train::checkpoint_bundle::BundleManifest=
        serde_json::from_slice(&manifest_bytes).map_err(|e|format!("{}: {e}",manifest_path.display()))?;
    let model_path=bundle_path.join("model.bpk");
    let model_sha256=checksum(&model_path).map_err(|e|e.to_string())?;
    if !manifest.files.iter().any(|f|f.file=="model.bpk"&&f.sha256==model_sha256) { return Err("model.bpk hash does not match bundle manifest".into()); }
    let executable=env::current_exe().map_err(|e|e.to_string())?;
    let evaluator_sha256=checksum(&executable).map_err(|e|e.to_string())?;

    // Validate the complete immutable input inventory before allocating the model.
    let total=input_bytes.split(|byte|*byte==b'\n').filter(|line|!line.is_empty()).count();
    let mut hashes=HashSet::with_capacity(total);let mut identities=HashSet::with_capacity(total);let mut parsed=Vec::with_capacity(total);
    for (index,line) in BufReader::new(input_bytes.as_slice()).lines().enumerate() {
        let line=line.map_err(|e|e.to_string())?;
        if line.trim().is_empty(){return Err(format!("blank input line {}",index+1));}
        let record:Record=serde_json::from_str(&line).map_err(|e|format!("record line {}: {e}",index+1))?;
        record.validate().map_err(|e|format!("record line {}: {e}",index+1))?;
        if record.split!="train" { return Err(format!("record line {} has non-train split {:?}",index+1,record.split)); }
        if !matches!(record.source.as_str(),"redfm"|"sredfm") { return Err(format!("record line {} has unsupported source {:?}",index+1,record.source)); }
        if record.id.is_empty()||record.language.is_empty(){return Err(format!("record line {} has empty id/language",index+1));}
        if !identities.insert((record.source.clone(),record.language.clone(),record.id.clone())) { return Err(format!("duplicate record identity at line {}",index+1)); }
        let record_sha256=record.sha256();
        if !hashes.insert(record_sha256.clone()){return Err(format!("duplicate canonical record hash at line {}",index+1));}
        parsed.push((record,record_sha256));
    }
    if parsed.is_empty(){return Err("records input is empty".into());}
    let output_parent=options.output.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(output_parent).map_err(|e|format!("{}: {e}",output_parent.display()))?;
    let output_path=resolved_leaf(&options.output)?;
    let temporary=output_path.with_extension(format!("{}.part",std::process::id()));
    if same_file(&output_path,&records_path)||same_file(&temporary,&records_path)
        ||same_file(&output_path,&executable)||same_file(&temporary,&executable)
        ||output_path.starts_with(&bundle_path)||temporary.starts_with(&bundle_path)
        ||same_file(&temporary,&output_path) {
        return Err("output or temporary output aliases the input records, executable or bundle".into());
    }
    if fs::symlink_metadata(&output_path).is_ok() {return Err("output already exists; refusing to replace frozen extraction".into());}
    if fs::symlink_metadata(&temporary).is_ok(){return Err(format!("temporary output already exists: {}",temporary.display()));}

    let extractor=Extractor::from_bundle(&bundle_path).map_err(|e|e.to_string())?;
    for schema in ["redfm","sredfm"] {
        if !extractor.config.output_schemas.iter().any(|s|s.id==schema) { return Err(format!("bundle does not define native {schema} output schema")); }
    }
    let device=dre_core::gpu_device();
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&device).map_err(|e|e.to_string())?;
    let mut records=Vec::with_capacity(parsed.len());
    for (index,(record,record_sha256)) in parsed.into_iter().enumerate() {
        let extraction=extractor.extract_mode_with_schema_and_relations(&record.id,record.text.as_bytes(),None,
            ExtractionMode::ProposedEntities,None,&record.source,&relations,
            diffusion_relation_extractor::extract::ExtractionRequest{source:&record.source,language:&record.language,
                limits:diffusion_relation_extractor::extract::ExtractionLimits{max_slots:options.max_slots,max_calls:options.max_calls,deadline:None}})
            .map_err(|e|format!("{}/{}/{}: {e}",record.source,record.language,record.id))?;
        let tuples:Vec<Tuple>=extraction.output.relations.into_iter().map(|relation|Tuple{
            subject_span:relation.subject_span,predicate_id:relation.predicate_id,object_span:relation.object_span}).collect();
        eprintln!("record {}/{}: {}/{}/{} tuples={}",index+1,total,record.source,record.language,record.id,tuples.len());
        records.push(OutputRecord{split:record.split,source:record.source,language:record.language,id:record.id,record_sha256,tuples});
    }
    let output=Output{format:"checked-training-tuples-v1",model_sha256,evaluator_sha256,bundle_sha256:sha256_hex(&dre_text::source::sha256(&manifest_bytes)),
        input_records_sha256:sha256_hex(&dre_text::source::sha256(&input_bytes)),records};
    let bytes=serde_json::to_vec_pretty(&output).map_err(|e|e.to_string())?;
    let mut file=fs::OpenOptions::new().write(true).create_new(true).open(&temporary).map_err(|e|e.to_string())?;
    file.write_all(&bytes).and_then(|_|file.write_all(b"\n")).and_then(|_|file.sync_all()).map_err(|e|e.to_string())?;
    fs::hard_link(&temporary,&output_path).map_err(|e|e.to_string())?;
    fs::remove_file(&temporary).map_err(|e|e.to_string())?;
    println!("collected {} records; model={} evaluator={} bundle={} input_records={}",output.records.len(),output.model_sha256,output.evaluator_sha256,output.bundle_sha256,output.input_records_sha256);
    Ok(())
}
fn main()->ExitCode { match parse().and_then(execute){Ok(())=>ExitCode::SUCCESS,Err(e)=>{eprintln!("collect_training_tuples: {e}");ExitCode::FAILURE}} }
