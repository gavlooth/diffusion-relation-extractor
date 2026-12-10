//! The hardest training batches, found by a scan of all training data, and the replay of one of them
//! as a training update.
//!
//! The scan reads every training shard through the loader's own pool and filters and keeps, per
//! quantity that drives an update's time and memory (tokens, labelled facts, candidate entity
//! pairs), the documents largest in it. From each list it packs the batch the loader's size rule
//! allows: documents in descending order of the quantity, each kept when its tokens fit what is
//! left of `batch_tokens` (the first always), or the first `batch_documents` when the budget is
//! token-free. A document's candidate spans are every start-end pair over its tokens (the pair
//! blocks span all values, `chain_pair_mass.rs` `PairInputs` φ `[documents, values, values]`), so
//! their order is the token order and the token batch is also the span batch. The same three lists
//! are kept again over the partly labelled documents only (H173), whose batches are named
//! `partial-` and the quantity.
//!
//! Each shard's lists are written as the shard finishes, so a scan stopped by a time limit resumes
//! where it stopped. `DRE_REPLAY_BATCH=FILE` makes the trainer train every update on FILE's documents
//! instead of the loader's draw.

use std::cmp::Reverse;
use std::path::{Path,PathBuf};
use std::time::Instant;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::OntologyConfig;
use super::checkpoint_bundle::TOKENIZER_CONFIG_FILE;
use super::production_data::{DocumentPlace,DocumentSize,Loader,LoaderConfig,ProductionExample,ScanSkips,read_documents,scan_shard,training_shards};
use super::production_loop::ProductionOptions;

/// The trainer's replay switch: a batch file written by the scan.
pub const REPLAY_BATCH:&str="DRE_REPLAY_BATCH";

/// The kept lists: each quantity over all documents, then over the partly labelled ones.
const LISTS:[(&str,bool);6]=[("tokens",false),("facts",false),("candidate_pairs",false),
    ("tokens",true),("facts",true),("candidate_pairs",true)];

fn list_label((name,partial):(&str,bool))->String {if partial {format!("partial-{name}")} else {name.to_string()}}

fn quantity(document:&DocumentSize,name:&str)->usize {
    match name {"tokens"=>document.tokens,"facts"=>document.facts,"candidate_pairs"=>document.candidate_pairs,_=>unreachable!("unknown quantity {name}")}
}

/// One shard's result: its skips and, per entry of `LISTS`, its largest documents, largest first.
#[derive(Debug,Serialize,Deserialize)]
struct ShardScan {
    path:PathBuf,
    documents:u64,
    skips:ScanSkips,
    seconds:f64,
    largest:Vec<Vec<DocumentSize>>,
}

/// A batch file: the documents one replayed update trains on.
#[derive(Debug,Serialize,Deserialize)]
pub struct ReplayBatch {
    pub quantity:String,
    pub documents:Vec<DocumentPlace>,
}

/// The documents largest in `name`, ties broken by tokens then by list order, largest first.
fn largest(mut documents:Vec<DocumentSize>,name:&str,keep:usize)->Vec<DocumentSize> {
    documents.sort_by_key(|document|Reverse((quantity(document,name),document.tokens)));
    documents.truncate(keep);
    documents
}

/// The loader's batch size rule over `documents`, taken in order.
fn pack(documents:&[DocumentSize],config:&LoaderConfig)->Vec<DocumentSize> {
    if config.tokens_per_batch==0 {return documents.iter().take(config.documents_per_batch).cloned().collect();}
    let mut batch=Vec::new();let mut tokens=0;
    for document in documents {
        if !batch.is_empty()&&document.tokens>config.tokens_per_batch.saturating_sub(tokens) {continue;}
        tokens+=document.tokens;batch.push(document.clone());
        if tokens>=config.tokens_per_batch {break;}
    }
    batch
}

/// The loader's configuration for `options`, with the run's bundled tokenizer when it has one.
fn loader_config(options:&ProductionOptions)->LoaderConfig {
    let mut config=options.loader_config();
    let bundled=options.output.join("latest").join(TOKENIZER_CONFIG_FILE);
    if bundled.exists() {config.tokenizer_config=bundled;}
    config
}

/// Scan every training shard (resuming from `out/shards`), then write `out/hardest.json` and one
/// `out/batch-QUANTITY.json` per distinct batch.
pub fn scan_hardest(options:&ProductionOptions,out:&Path)->Result<Value,String> {
    options.validate()?;
    let mut config=loader_config(options);
    config.workers=std::thread::available_parallelism().map_err(|error|error.to_string())?.get();
    let ontology=OntologyConfig::from_native_labels(Loader::discover(&config)?)?;
    let shards=training_shards(&config)?;
    let directory=out.join("shards");
    std::fs::create_dir_all(&directory).map_err(|error|format!("{}: {error}",directory.display()))?;
    // A batch never holds more documents than this, so each list keeps enough to pack one.
    let keep=if config.tokens_per_batch==0 {config.documents_per_batch} else {config.tokens_per_batch}.max(1);
    let mut scans=Vec::with_capacity(shards.len());
    for shard in &shards {
        let file=directory.join(format!("{}-{}.json",shard.source,shard.language));
        if let Ok(bytes)=std::fs::read(&file) {
            let scan:ShardScan=serde_json::from_slice(&bytes).map_err(|error|format!("{}: {error}",file.display()))?;
            if scan.path!=shard.path {return Err(format!("{} scanned {}, not {}",file.display(),scan.path.display(),shard.path.display()));}
            if scan.largest.len()!=LISTS.len() {return Err(format!("{} holds {} lists, not {}; scan into a new directory",file.display(),scan.largest.len(),LISTS.len()));}
            scans.push(scan);continue;
        }
        let started=Instant::now();
        let mut documents=Vec::new();
        let skips=scan_shard(&config,&ontology,&shard.path,|document|documents.push(document))?;
        let count=documents.len() as u64;
        let lists=LISTS.iter().map(|&(name,partial)|largest(documents.iter().filter(|document|!partial||document.partial).cloned().collect(),name,keep))
            .collect::<Vec<_>>();
        let scan=ShardScan{path:shard.path.clone(),documents:count,skips,seconds:started.elapsed().as_secs_f64(),largest:lists};
        let partial=file.with_extension("json.partial");
        std::fs::write(&partial,serde_json::to_vec(&scan).map_err(|error|error.to_string())?).map_err(|error|format!("{}: {error}",partial.display()))?;
        std::fs::rename(&partial,&file).map_err(|error|format!("{}: {error}",file.display()))?;
        eprintln!("{}",json!({"kind":"scan_shard","path":shard.path,"documents":count,"skips":scan.skips,"seconds":scan.seconds}));
        scans.push(scan);
    }
    let mut batches=Vec::<(Vec<String>,Vec<DocumentSize>)>::new();
    for (index,&list) in LISTS.iter().enumerate() {
        let documents=largest(scans.iter().flat_map(|scan|scan.largest[index].iter().cloned()).collect(),list.0,keep);
        let batch=pack(&documents,&config);
        if batch.is_empty() {continue;}
        match batches.iter_mut().find(|(_,documents)|documents==&batch) {
            Some((names,_))=>names.push(list_label(list)),
            None=>batches.push((vec![list_label(list)],batch)),
        }
    }
    let mut report=Vec::with_capacity(batches.len());
    for (names,documents) in &batches {
        let label=names.join("+");
        let file=out.join(format!("batch-{label}.json"));
        let replay=ReplayBatch{quantity:label.clone(),documents:documents.iter().map(|document|document.place.clone()).collect()};
        std::fs::write(&file,serde_json::to_vec_pretty(&replay).map_err(|error|error.to_string())?).map_err(|error|format!("{}: {error}",file.display()))?;
        let sum=|name:&str|documents.iter().map(|document|quantity(document,name)).sum::<usize>();
        report.push(json!({"quantities":names,"file":file,"documents":documents.len(),"tokens":sum("tokens"),"facts":sum("facts"),
            "candidate_pairs":sum("candidate_pairs"),"candidate_spans":documents.iter().map(|document|document.tokens*(document.tokens+1)/2).sum::<usize>(),
            "members":documents}));
    }
    let skipped=|field:fn(&ScanSkips)->u64|scans.iter().map(|scan|field(&scan.skips)).sum::<u64>();
    let maxima=LISTS.iter().enumerate().map(|(index,&list)|(list_label(list),
        json!(scans.iter().filter_map(|scan|scan.largest[index].first()).map(|document|quantity(document,list.0)).max().unwrap_or(0)))).collect::<serde_json::Map<_,_>>();
    let result=json!({"kind":"hardest_batches","shards":scans.len(),"documents":scans.iter().map(|scan|scan.documents).sum::<u64>(),
        "skipped":{"over_encoder_max_tokens":skipped(|skips|skips.over_encoder_max_tokens),
            "held_out_trusted_scoring_text":skipped(|skips|skips.held_out_trusted_scoring_text),
            "no_annotated_candidates":skipped(|skips|skips.no_annotated_candidates)},
        "scan_seconds":scans.iter().map(|scan|scan.seconds).sum::<f64>(),"maxima":maxima,
        "batch_documents":config.documents_per_batch,"batch_tokens":config.tokens_per_batch,"max_tokens":config.max_tokens,
        "tokenizer":config.tokenizer_config,"batches":report});
    let file=out.join("hardest.json");
    std::fs::write(&file,serde_json::to_vec_pretty(&result).map_err(|error|error.to_string())?).map_err(|error|format!("{}: {error}",file.display()))?;
    Ok(result)
}

/// The documents of the batch file `path`, prepared as the loader prepares a draw.
pub fn replay_batch(path:&Path,config:&LoaderConfig,ontology:&OntologyConfig)->Result<Vec<ProductionExample>,String> {
    let bytes=std::fs::read(path).map_err(|error|format!("{}: {error}",path.display()))?;
    let batch:ReplayBatch=serde_json::from_slice(&bytes).map_err(|error|format!("{}: {error}",path.display()))?;
    if batch.documents.is_empty() {return Err(format!("{}: no documents",path.display()));}
    read_documents(config,ontology,&batch.documents)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(offset:u64,tokens:usize,facts:usize)->DocumentSize {
        DocumentSize{place:DocumentPlace{path:"shard".into(),byte_offset:offset,id:offset.to_string()},tokens,facts,candidate_pairs:facts,partial:true}
    }

    /// Kept lists are the largest in the quantity; packing keeps each document that fits what is left
    /// of the token budget, so a long document past the budget does not end the batch.
    #[test]
    fn largest_documents_pack_under_the_loader_budget_cpu(){
        let documents=vec![document(0,700,3),document(1,300,9),document(2,500,9),document(3,100,1),document(4,400,5)];
        let by_facts=largest(documents.clone(),"facts",3);
        assert_eq!(by_facts.iter().map(|document|document.place.byte_offset).collect::<Vec<_>>(),[2,1,4]);
        let mut config=ProductionOptions::default().loader_config();
        config.tokens_per_batch=1000;
        let by_tokens=largest(documents.clone(),"tokens",5);
        assert_eq!(pack(&by_tokens,&config).iter().map(|document|document.place.byte_offset).collect::<Vec<_>>(),[0,1]);
        assert_eq!(pack(&largest(documents.clone(),"facts",5),&config).iter().map(|document|document.place.byte_offset).collect::<Vec<_>>(),[2,1,3]);
        config.tokens_per_batch=0;config.documents_per_batch=2;
        assert_eq!(pack(&by_tokens,&config).len(),2);
    }
}
