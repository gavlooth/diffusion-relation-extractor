//! Once-only native-test report with a predeclared timing-only sample-size rule.
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;
use serde_json::{Value, json};
use crate::extract::{ExtractionMode, Extractor};
use crate::train::checkpoint_bundle::{MANIFEST_FILE, TOKENIZER_CONFIG_FILE, WEIGHTS_FILE, checksum};
use crate::train::production_data::{LoaderConfig, ProductionExample, fixed_native_test};
use super::modes::{Options, DocumentScore, aggregate, slices, score, document_map, extract_batch, extraction_batches, ordered_batch_results};
use crate::train::production_loop::gold_likelihood::DocumentGoldLikelihood;

fn evaluate_document(extractor:&Extractor,example:&ProductionExample,provided:bool,
    result:Result<(crate::extract::Extraction,Option<DocumentGoldLikelihood>),crate::extract::ExtractError>)
    ->Result<(DocumentScore,Option<DocumentGoldLikelihood>),String>{
    let (extraction,likelihood)=match result{
        Err(crate::extract::ExtractError::NoReadout{reason,refinement,elapsed_ms})=>return Ok((DocumentScore::no_readout(example,&extractor.config,reason,elapsed_ms,*refinement)?,None)),
        other=>other.map_err(|e|format!("{}/{}/{}: {e}",example.record.source,example.record.language,example.record.id))?,
    };
    let diffusion=super::diffusion::DiffusionDocument::from_extraction(example,&extraction,&extractor.config,likelihood.as_ref())?;
    Ok((DocumentScore {id: example.record.id.clone(), source: example.record.source.clone(),
        language: example.record.language.clone(), record_sha256: example.record.sha256(),
        counts:score(example,&extraction,&extractor.config,provided),seconds:extraction.elapsed_ms/1000.,
        boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),step_counts:diffusion.steps.iter().map(|s|(s.step,s.counts)).collect(),
        refinement:extraction.refinement,proposed_selected_candidate_diagnostics:Default::default(),diffusion},likelihood))
}

/// Every example in batches of `Options::max_padded_tokens`, one result per example in order.
fn evaluate_examples(extractor:&Extractor,relations:&burn::prelude::Tensor<2>,pool:&rayon::ThreadPool,examples:&[ProductionExample],
    provided:bool,options:&Options,budgets:Option<&BTreeMap<String,std::time::Duration>>)
    ->Result<Vec<(DocumentScore,Option<DocumentGoldLikelihood>)>,String>{
    let mode=if provided{ExtractionMode::ProvidedEntities}else{ExtractionMode::ProposedEntities};
    let batches=extraction_batches(examples,extractor.config.guidance.readout_trajectories,options.max_padded_tokens);
    let results=document_map(pool,&batches,options.threads,&|range:&std::ops::Range<usize>|{
        let batch=&examples[range.clone()];
        let results=extract_batch(extractor,relations,batch,mode,true,&|example|options.limits(budgets,example)).into_iter().zip(batch)
            .map(|(result,example)|evaluate_document(extractor,example,provided,result)).collect::<Result<Vec<_>,String>>()?;
        Ok((range.start,results))
    })?;
    Ok(ordered_batch_results(results))
}

/// No fitting, alternate policies, or metric-dependent decisions exist on this path.
pub fn evaluate(options: &Options) -> Result<Value, String> {
    if options.bootstrap_samples < 100 || options.threads == 0 {
        return Err("native test requires bootstrap >=100 and positive threads".into());
    }
    let started = Instant::now();
    let evaluator_sha256 = checksum(&std::env::current_exe().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let manifest_path = options.bundle.join(MANIFEST_FILE);
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let extractor=Extractor::from_bundle(&options.bundle).map_err(|e|e.to_string())?;
    let budgets=options.budgets()?;
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&extractor.device)?;
    let evaluate=|examples:&[ProductionExample],pool:&rayon::ThreadPool,provided:bool|
        evaluate_examples(&extractor,&relations,pool,examples,provided,options,budgets.as_ref());
    let loader = LoaderConfig {prepared_root: options.prepared_root.clone(), checked_root: PathBuf::new(),
        tokenizer_config: options.bundle.join(TOKENIZER_CONFIG_FILE), max_tokens: extractor.config.encoder.max_tokens,
        documents_per_batch: 1, tokens_per_batch: 0, workers: 1, seed: 20261018,
        training_tokens:0,train_indefinitely:false,allocation_recovery:None,trusted_inventory:options.trusted_inventory.clone(),trusted_inventory_sha256:options.trusted_inventory_sha256.clone()};
    let mut shards = fixed_native_test(&loader, &extractor.config.ontology, 40)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(options.threads).build().map_err(|e| e.to_string())?;
    let first = &shards[0];
    if first.examples.is_empty() {return Err("timing shard has no usable documents".into());}
    let pilot_started = Instant::now();
    let mut proposed=evaluate(&first.examples,&pool,false)?;
    let mut provided=evaluate(&first.examples,&pool,true)?;
    let pilot_seconds = pilot_started.elapsed().as_secs_f64();
    let projected_seconds = pilot_seconds * shards.len() as f64;
    let per_shard = if projected_seconds > 7200.0 {25} else {40};
    let timing = json!({"source":first.source,"language":first.language,"documents":first.examples.len(),
        "seconds_both_modes":pilot_seconds,"projected_40_per_shard_seconds":projected_seconds,
        "selected_per_shard":per_shard,"rule":"40 lowest canonical SHA256 per native test shard; reduce to25 iff first-shard both-mode wall time times shard count exceeds7200 seconds; no metric inspected",
        "pilot_record_hashes":first.examples.iter().map(|example|example.record.sha256()).collect::<Vec<_>>(),
        "pilot_reuse":"retained pilot documents are never evaluated again; discarded ranks26-40, if any, never enter metrics"});
    eprintln!("PILOT_TIMING {}", timing);
    let mut inventories = Vec::new();
    let mut records = Vec::new();
    let mut skipped = 0usize;
    for (index, shard) in shards.iter_mut().enumerate() {
        shard.selected_hashes.truncate(per_shard);
        let selected: HashSet<_> = shard.selected_hashes.iter().map(String::as_str).collect();
        shard.examples.retain(|e| selected.contains(e.record.sha256().as_str()));
        let overlength = shard.selected_hashes.len() - shard.examples.len();
        skipped += overlength;
        inventories.push(json!({"path":shard.path,"source":shard.source,"language":shard.language,
            "sha256":checksum(&shard.path).map_err(|e| e.to_string())?, "selected_record_hashes":shard.selected_hashes,
            "selected":shard.selected_hashes.len(),"usable":shard.examples.len(),"over_encoder_max_tokens":overlength}));
        records.extend(shard.examples.iter().map(|e| json!({"source":e.record.source,"language":e.record.language,
            "id":e.record.id,"record_sha256":e.record.sha256()})));
        if index == 0 {
            proposed.retain(|(d,_)| selected.contains(d.record_sha256.as_str()));
            provided.retain(|(d,_)| selected.contains(d.record_sha256.as_str()));
        } else {
            proposed.extend(evaluate(&shard.examples,&pool,false)?);
            provided.extend(evaluate(&shard.examples,&pool,true)?);
        }
    }
    let cohort_sha256 = dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&records).map_err(|e| e.to_string())?));
    let mut modes = serde_json::Map::new();
    for (name, documents) in [("proposed_entities", proposed), ("provided_entities", provided)] {
        let (documents,likelihoods):(Vec<_>,Vec<_>)=documents.into_iter().unzip();
        let evidence=documents.iter().zip(likelihoods).map(|(d,likelihood)|json!({"id":d.id,"source":d.source,
            "language":d.language,"record_sha256":d.record_sha256,"gold_likelihood":likelihood})).collect::<Vec<_>>();
        let refs: Vec<_> = documents.iter().collect();
        modes.insert(name.into(), json!({"overall":aggregate(&refs, options.bootstrap_samples, options.bootstrap_seed, None),
            "by_source":slices(&documents, options.bootstrap_samples, options.bootstrap_seed, true),
            "by_language":slices(&documents, options.bootstrap_samples, options.bootstrap_seed, false),"documents":documents,"gold_likelihood_documents":evidence}));
    }
    Ok(json!({"version":3,"split":"test","bundle":options.bundle,"manifest":manifest,
        "bundle_sha256":checksum(&manifest_path).map_err(|e| e.to_string())?,
        "memory":super::modes::process_memory_report(),
        "bundle_hash_definition":"SHA256 of exact manifest.json bytes; manifest records constituent file hashes verified by bundle loader",
        "model_sha256":manifest["files"].as_array().and_then(|f| f.iter().find(|f| f["file"] == WEIGHTS_FILE)).map(|f| &f["sha256"]),
        "evaluator_sha256":evaluator_sha256,
        "trusted_inventory_sha256":options.trusted_inventory_sha256,"max_slots":options.max_slots,"max_calls":options.max_calls,"deadlines":options.deadlines,
        "cohort":{"name":"native-test-canonical-sha256-per-shard-20261018","split":"test","sha256":cohort_sha256,
            "records":records,"shards":inventories,"per_shard":per_shard,"skipped":{"over_encoder_max_tokens":skipped},
            "checked_diagnostics":false,"selection":"lowest canonical-record SHA256 per native test shard, before tokenization; no replacements"},
        "timing":timing,"modes":modes,
        "posterior_policy_sha256":extractor.config.posterior_policy_sha256(),
        "local_attention_radius":dre_attention::LOCAL_ATTENTION_RADIUS,"local_attention_policy":crate::config::LOCAL_ATTENTION_POLICY,
        "policy":{"mode":"soft_state_diffusion_final_circuit","calibration":"not fitted or applied"},
        "bootstrap":{"unit":"canonical record hash clusters preserving repeated row exposures","samples":options.bootstrap_samples,"seed":options.bootstrap_seed,"confidence":0.95,
            "method":"percentile cluster bootstrap; common draws across modes; slice-local resampling"},
        "semantics":{"scoring":"strict source-rated entity-pair label-set triples; duplicate triples deduplicated; unknown pairs are not negatives",
            "span_recall":"unique exact raw gold mentions present among decoded endpoints","pair_coverage":"unique positive ordered gold entity pairs with both exact decoded endpoints",
            "test_overlap":"LLM-checked diagnostic sets contain some native test documents; they were side reports only and never used for selection"},
        "latency":{"threads":options.threads,"document_execution":if options.threads==1{"inline_caller_thread"}else{"parallel_document_streams"},
            "total_wall_seconds":started.elapsed().as_secs_f64()}}))
}
