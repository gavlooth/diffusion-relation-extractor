//! H050 count-score reports (`dre-completion-diagnostic-1`, metric `count_nll`) on exhaustively
//! annotated documents: the count node's −log P(C = true count | s) under keyed common
//! corruptions of the canonical gold prefix at times 1..K−1 (one fresh score per time), at the
//! all-hidden state, and the feature-free conversion law at the same capacity. One run writes all
//! three reports for one bundle; see `crate::extract::DocumentCountScore`.
use std::path::{Path,PathBuf};
use serde_json::{Value,json};
use dre_relations::count_field::COUNT_PRIOR_FIT;
use dre_relations::triplet_head::TRIPLET_STEPS;
use dre_text::source::{sha256,sha256_hex};
use crate::extract::{DocumentCountScore,Extractor};
use crate::train::checkpoint_bundle::{MANIFEST_FILE,WEIGHTS_FILE,checksum};
use crate::train::count_network::COUNT_NETWORK_FILE;

pub struct Options {
    pub bundle:PathBuf,
    /// Prepared JSONL of exhaustive documents (every row is scored, in file order).
    pub records:PathBuf,
    pub documents:usize,
    /// Completion-law names written into the corrupted, hidden and start-law reports.
    pub laws:[String;3],
}

fn digest(value:&Value)->String {sha256_hex(&sha256(value.to_string().as_bytes()))}

/// Score every document and return the corrupted-state, all-hidden and start-law reports.
pub fn evaluate(options:&Options)->Result<[Value;3],String> {
    let executable=std::env::current_exe().map_err(|e|e.to_string())?;
    let evaluator_sha256=checksum(&executable).map_err(|e|e.to_string())?;
    let extractor=Extractor::from_bundle(&options.bundle).map_err(|e|e.to_string())?;
    let bundle=json!({"path":options.bundle,"manifest_sha256":checksum(&options.bundle.join(MANIFEST_FILE)).map_err(|e|e.to_string())?,
        "model_sha256":checksum(&options.bundle.join(WEIGHTS_FILE)).map_err(|e|e.to_string())?,
        "count_network_sha256":checksum(&options.bundle.join(COUNT_NETWORK_FILE)).map_err(|e|e.to_string())?});
    let source_bytes=std::fs::read(&options.records).map_err(|e|format!("{}: {e}",options.records.display()))?;
    let labels=crate::schema_domain::native_label_indices(&extractor.config.ontology)?;
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&extractor.device)?;
    let mut rows=Vec::new();let mut identities=Vec::new();
    for line in source_bytes.split(|&byte|byte==b'\n').filter(|line|!line.is_empty()) {
        let record:crate::data::Record=serde_json::from_slice(line).map_err(|e|e.to_string())?;
        if record.source!="redocred" {return Err(format!("count score needs exhaustive documents; {} is {}",record.id,record.source));}
        let id=record.id.clone();
        let example=crate::train::production_data::prepare_example(record,&extractor.tokenizer,&labels,extractor.config.encoder.max_tokens)?
            .ok_or_else(||format!("{id} exceeds encoder capacity; no replacement permitted"))?;
        let score:DocumentCountScore=extractor.count_score(&example,&relations).map_err(|e|format!("{id}: {e}"))?;
        let identity=json!({"source":example.record.source,"language":example.record.language,"id":example.record.id,
            "record_sha256":example.record.sha256()});
        identities.push(identity.clone());
        rows.push((identity,score));
    }
    if rows.len()!=options.documents {return Err(format!("{} documents scored, {} registered",rows.len(),options.documents));}
    let cohort=json!({"name":"redocred-en-validation-exhaustive-counts-v1","records":options.records,
        "source_sha256":sha256_hex(&sha256(&source_bytes)),"sha256":digest(&Value::Array(identities)),"document_count":rows.len()});
    let report=|law:&str,model:&Value,fresh:usize,documents:Vec<Value>|json!({
        "format":"dre-completion-diagnostic-1","completion_law":law,"evaluator_sha256":evaluator_sha256,
        "model_sha256":model,"bundle":bundle,"cohort":cohort,
        "completion_replicates":{"pools":1,"fresh_scores":fresh},
        "semantics":"count_nll = -log P(C = L | s) of the count node's marginal given the state's revealed fields, L the distinct positive gold facts of an exhaustive document; canonical gold prefix (training order, first alternative); keyed masked corruption by document and time (each field revealed iff its reveal time exceeds j, no soft mask), identical for every checkpoint; not conditioned on the count beyond the revealed fields' count limits",
        "completion":{"documents":documents}});
    let document=|identity:&Value,score:&DocumentCountScore,values:&[f64],extra:Value|{
        let target=json!({"count":score.count,"capacity":score.capacity});
        let mut row=identity.clone();
        row["occurrence"]=json!("0");row["matching_sha256"]=json!(digest(&json!(["canonical_gold_prefix",identity])));
        row["gold_event_sha256"]=json!(digest(&json!([identity,target])));
        row["replicates"]=json!(values.iter().enumerate().map(|(fresh,&value)|json!({"pool":0,"fresh":fresh,"measurements":{"count_nll":value}})).collect::<Vec<_>>());
        row["count"]=json!(score.count);row["capacity"]=json!(score.capacity);row["tokens"]=json!(score.tokens);row["diagnostics"]=extra;
        row
    };
    let model=bundle["model_sha256"].clone();
    let corrupted=rows.iter().map(|(identity,score)|document(identity,score,&score.corrupted_nll,
        json!({"times":(1..TRIPLET_STEPS).collect::<Vec<_>>(),"rows":score.rows}))).collect();
    let hidden=rows.iter().map(|(identity,score)|document(identity,score,&[score.hidden_nll],json!({}))).collect();
    let start=rows.iter().map(|(identity,score)|document(identity,score,&[score.start_law_nll],json!({}))).collect();
    let law_model=json!(format!("count-prior-fit:{}",digest(&json!(COUNT_PRIOR_FIT))));
    Ok([report(&options.laws[0],&model,TRIPLET_STEPS-1,corrupted),report(&options.laws[1],&model,1,hidden),
        report(&options.laws[2],&law_model,1,start)])
}

pub fn write(path:&Path,report:&Value)->Result<(),String> {
    let bytes=serde_json::to_vec_pretty(report).map_err(|e|e.to_string())?;
    std::fs::write(path,bytes).map_err(|e|format!("{}: {e}",path.display()))
}
