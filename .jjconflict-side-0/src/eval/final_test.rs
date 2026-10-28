//! Once-only native-test report with a predeclared timing-only sample-size rule.
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;
use serde_json::{Value, json};
use crate::extract::{EntityMentions, ExtractionMode, Extractor, SpanInput};
use crate::train::checkpoint_bundle::{MANIFEST_FILE, TOKENIZER_CONFIG_FILE, WEIGHTS_FILE, checksum};
use crate::train::production_data::{LoaderConfig, ProductionExample, fixed_native_test};
use super::modes::{Options, DocumentScore, aggregate, slices, score, record_digest, document_map};

fn evaluate_document(extractor: &Extractor, example: &ProductionExample, provided: bool) -> Result<DocumentScore, String> {
    let entities: Vec<_> = if provided {example.record.entities.iter().map(|entity| EntityMentions {
        id: format!("e{}", entity.id), mentions: entity.mentions.iter().map(|m| SpanInput {
            start_byte: m.start, end_byte: m.end,
        }).collect(),
    }).collect()} else {Vec::new()};
    let facts = provided.then(|| crate::guidance::record_facts(&example.record));
    let started = Instant::now();
    let extraction = extractor.extract_mode_with_schema(&example.record.id, example.record.text.as_bytes(),
        provided.then_some(entities.as_slice()), if provided {ExtractionMode::ProvidedEntities} else {ExtractionMode::ProposedEntities},
        facts.as_deref(), &example.output_schema).map_err(|e| format!("{}/{}/{}: {e}", example.record.source, example.record.language, example.record.id))?;
    Ok(DocumentScore {id: example.record.id.clone(), source: example.record.source.clone(),
        language: example.record.language.clone(), record_sha256: record_digest(example),
        counts: score(example, &extraction, &extractor.config, provided), seconds: started.elapsed().as_secs_f64(),
        mention_bank:super::modes::MentionBankCoverage::from_extraction(example,&extraction,extractor.config.no_relation_label()),
        boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),round_counts:Vec::new(),refinement:extraction.refinement,proposed_slot_diagnostics:Default::default()})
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
    let mut extractor = Extractor::from_bundle(&options.bundle).map_err(|e| e.to_string())?;
    // Raw configured decisions; this path never fits a policy or temperatures.
    extractor.calibration = None;
    let loader = LoaderConfig {prepared_root: options.prepared_root.clone(), checked_root: PathBuf::new(),
        tokenizer_config: options.bundle.join(TOKENIZER_CONFIG_FILE), max_tokens: extractor.config.encoder.max_tokens,
        documents_per_batch: 1, tokens_per_batch: 0, workers: 1, seed: 20261018,
        warm_start_tokens: 0, phase1_consolidation_tokens: 0, phase2_consolidation_tokens: 0, train_indefinitely:false, allocation_recovery: None};
    let mut shards = fixed_native_test(&loader, &extractor.config.ontology, 40)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(options.threads).build().map_err(|e| e.to_string())?;
    let first = &shards[0];
    if first.examples.is_empty() {return Err("timing shard has no usable documents".into());}
    let pilot_started = Instant::now();
    let mut proposed = document_map(&pool, &first.examples, options.threads, &|e| evaluate_document(&extractor, e, false))?;
    let mut provided = document_map(&pool, &first.examples, options.threads, &|e| evaluate_document(&extractor, e, true))?;
    let pilot_seconds = pilot_started.elapsed().as_secs_f64();
    let projected_seconds = pilot_seconds * shards.len() as f64;
    let per_shard = if projected_seconds > 7200.0 {25} else {40};
    let timing = json!({"source":first.source,"language":first.language,"documents":first.examples.len(),
        "seconds_both_modes":pilot_seconds,"projected_40_per_shard_seconds":projected_seconds,
        "selected_per_shard":per_shard,"rule":"40 lowest canonical SHA256 per native test shard; reduce to25 iff first-shard both-mode wall time times shard count exceeds7200 seconds; no metric inspected",
        "pilot_record_hashes":first.examples.iter().map(record_digest).collect::<Vec<_>>(),
        "pilot_reuse":"retained pilot documents are never evaluated again; discarded ranks26-40, if any, never enter metrics"});
    eprintln!("PILOT_TIMING {}", timing);
    let mut inventories = Vec::new();
    let mut records = Vec::new();
    let mut skipped = 0usize;
    for (index, shard) in shards.iter_mut().enumerate() {
        shard.selected_hashes.truncate(per_shard);
        let selected: HashSet<_> = shard.selected_hashes.iter().map(String::as_str).collect();
        shard.examples.retain(|e| selected.contains(record_digest(e).as_str()));
        let overlength = shard.selected_hashes.len() - shard.examples.len();
        skipped += overlength;
        inventories.push(json!({"path":shard.path,"source":shard.source,"language":shard.language,
            "sha256":checksum(&shard.path).map_err(|e| e.to_string())?, "selected_record_hashes":shard.selected_hashes,
            "selected":shard.selected_hashes.len(),"usable":shard.examples.len(),"over_encoder_max_tokens":overlength}));
        records.extend(shard.examples.iter().map(|e| json!({"source":e.record.source,"language":e.record.language,
            "id":e.record.id,"record_sha256":record_digest(e)})));
        if index == 0 {
            proposed.retain(|d| selected.contains(d.record_sha256.as_str()));
            provided.retain(|d| selected.contains(d.record_sha256.as_str()));
        } else {
            proposed.extend(document_map(&pool, &shard.examples, options.threads, &|e| evaluate_document(&extractor, e, false))?);
            provided.extend(document_map(&pool, &shard.examples, options.threads, &|e| evaluate_document(&extractor, e, true))?);
        }
    }
    let cohort_sha256 = dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&records).map_err(|e| e.to_string())?));
    let mut modes = serde_json::Map::new();
    for (name, documents) in [("proposed_entities", proposed), ("provided_entities", provided)] {
        let refs: Vec<_> = documents.iter().collect();
        modes.insert(name.into(), json!({"overall":aggregate(&refs, options.bootstrap_samples, options.bootstrap_seed, None),
            "by_source":slices(&documents, options.bootstrap_samples, options.bootstrap_seed, true),
            "by_language":slices(&documents, options.bootstrap_samples, options.bootstrap_seed, false),"documents":documents}));
    }
    Ok(json!({"version":3,"split":"test","bundle":options.bundle,"manifest":manifest,
        "bundle_sha256":checksum(&manifest_path).map_err(|e| e.to_string())?,
        "bundle_hash_definition":"SHA256 of exact manifest.json bytes; manifest records constituent file hashes verified by bundle loader",
        "model_sha256":manifest["files"].as_array().and_then(|f| f.iter().find(|f| f["file"] == WEIGHTS_FILE)).map(|f| &f["sha256"]),
        "evaluator_sha256":evaluator_sha256,
        "cohort":{"name":"native-test-canonical-sha256-per-shard-20261018","split":"test","sha256":cohort_sha256,
            "records":records,"shards":inventories,"per_shard":per_shard,"skipped":{"over_encoder_max_tokens":skipped},
            "checked_diagnostics":false,"selection":"lowest canonical-record SHA256 per native test shard, before tokenization; no replacements"},
        "timing":timing,"modes":modes,
        "posterior_policy_sha256":super::calibration::posterior_policy_sha256(&extractor.config),
        "policy":{"mode":"full_source_boundary_queries_exp004","calibration":"not fitted or applied; label decisions unchanged"},
        "bootstrap":{"unit":"canonical record hash clusters preserving repeated row exposures","samples":options.bootstrap_samples,"seed":options.bootstrap_seed,"confidence":0.95,
            "method":"percentile cluster bootstrap; common draws across modes; slice-local resampling"},
        "semantics":{"scoring":"strict source-rated entity-pair label-set triples; duplicate triples deduplicated; unknown pairs are not negatives",
            "span_recall":"unique exact raw gold mentions present among decoded endpoints","pair_coverage":"unique positive ordered gold entity pairs with both exact decoded endpoints",
            "test_overlap":"LLM-checked diagnostic sets contain some native test documents; they were side reports only and never used for selection"},
        "latency":{"threads":options.threads,"document_execution":if options.threads==1{"inline_caller_thread"}else{"parallel_document_streams"},
            "total_wall_seconds":started.elapsed().as_secs_f64()}}))
}
