//! CPU-only real publisher-fixture tests: no model tensors or GPU initialization.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use diffusion_relation_extractor::config::OntologyConfig;
use diffusion_relation_extractor::data::{Record, convert};
use diffusion_relation_extractor::text::tokens_to_raw;
use diffusion_relation_extractor::train::production_data::{Loader, LoaderConfig, LoaderState, ProductionExample, fixed_validation, prepare_example};
use dre_text::{ByteSpan, SentencePieceTokenizer};
use serde_json::Value;

static NEXT: AtomicU64 = AtomicU64::new(0);
struct FixtureRoot(PathBuf);
impl FixtureRoot {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("dre-production-data-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn config(&self) -> LoaderConfig {
        LoaderConfig {
            prepared_root: self.0.join("prepared"), checked_root: self.0.join("checked"),
            tokenizer_config: Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/dre-text/tests/fixtures/fixture_unigram_4099.json"),
            max_tokens: 8192, documents_per_batch: 7, workers: 3, seed: 20261014,
            warm_start_tokens: 500_000_000, phase1_consolidation_tokens: 100_000_000, phase2_consolidation_tokens: 100_000_000,
        }
    }
    fn write(&self, source: &str, language: &str, split: &str, records: &[Record]) {
        let path = self.0.join("prepared").join(source).join(language).join(format!("{split}.jsonl"));
        write_records(&path, records);
    }
}
impl Drop for FixtureRoot {
    fn drop(&mut self) { fs::remove_dir_all(&self.0).unwrap(); }
}
fn write_records(path: &Path, records: &[Record]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let text: String = records.iter().map(|record| serde_json::to_string(record).unwrap() + "\n").collect();
    fs::write(path, text).unwrap();
}
fn native_records() -> Vec<Record> {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/relation_native.json")).unwrap();
    let names = serde_json::from_value(fixture["relations"].clone()).unwrap();
    fixture["records"].as_array().unwrap().iter().map(|item| {
        convert(&item["native"], item["source"].as_str().unwrap(), item["language"].as_str().unwrap(), item["split"].as_str().unwrap(), &names).unwrap()
    }).collect()
}
fn ontology(records: &[Record]) -> OntologyConfig {
    let mut labels: BTreeSet<_> = records.iter().flat_map(|record| record.relations.iter().map(|relation| relation.label.clone())).collect();
    labels.remove("NO_RELATION");
    OntologyConfig::new(std::iter::once("NO_RELATION".into()).chain(labels).collect(), "NO_RELATION".into())
}
fn labels(ontology: &OntologyConfig) -> BTreeMap<String, usize> {
    ontology.labels.iter().cloned().enumerate().map(|(index, label)| (label, index)).collect()
}
fn copies(record: &Record, count: usize, source: &str, language: &str, split: &str) -> Vec<Record> {
    (0..count).map(|index| {
        let mut record = record.clone();
        record.id = format!("fixture-{index}");
        let old = record.source.clone();
        record.source = source.into(); record.language = language.into(); record.split = split.into();
        for relation in &mut record.relations {
            if relation.label != "NO_RELATION" { relation.label = format!("{source}:{}", relation.label.strip_prefix(&format!("{old}:")).unwrap()); }
        }
        record
    }).collect()
}
fn signature(examples: Vec<ProductionExample>) -> Vec<(Record, Vec<u32>, Vec<Vec<dre_relations::TokenSpan>>, Vec<dre_relations::GoldRelation>, Vec<(usize, usize)>)> {
    examples.into_iter().map(|example| (example.record, example.tokenized.ids().to_vec(), example.entities, example.gold, example.candidate_pairs)).collect()
}

#[test]
fn real_spans_map_to_raw_unicode_and_keep_nfc_alignment_and_licence() {
    let root = FixtureRoot::new(); let config = root.config();
    let records = native_records(); let ontology = ontology(&records);
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    for record in records {
        let example = prepare_example(record.clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap();
        assert_eq!(example.record, record);
        for (entity, mapped) in record.entities.iter().zip(&example.entities) {
            for (mention, &tokens) in entity.mentions.iter().zip(mapped) {
                assert!(tokens.start < tokens.end && tokens.end <= example.tokenized.len());
                let raw = tokens_to_raw(example.tokenized.tokens(), tokens);
                assert!(raw.start() <= mention.start && raw.end() >= mention.end);
                assert!(record.text.is_char_boundary(raw.start()) && record.text.is_char_boundary(raw.end()));
                let span = ByteSpan::new(mention.start, mention.end).unwrap();
                let normalized = example.tokenized.normalized.to_normalized(span).unwrap();
                let restored = example.tokenized.normalized.to_raw(normalized.span).unwrap();
                assert!(restored.span.start() <= mention.start && restored.span.end() >= mention.end);
            }
        }
        assert!(example.gold.iter().all(|gold| gold.row == 0 && gold.document == 0));
    }
    let mut decomposed = native_records().into_iter().find(|record| !record.relations.is_empty()).unwrap();
    decomposed.text.push_str(" Cafe\u{301}");
    let example = prepare_example(decomposed, &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap();
    assert!(example.tokenized.normalized.as_str().ends_with("Café"));
    assert!(example.tokenized.normalized.segments().iter().any(|segment| !segment.unchanged));
}

#[test]
fn source_semantics_keep_unknown_pairs_unknown_and_exhaustive_pairs_negative() {
    let root = FixtureRoot::new(); let config = root.config();
    let records = native_records(); let ontology = ontology(&records); let map = labels(&ontology);
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    for record in &records {
        let example = prepare_example(record.clone(), &tokenizer, &map, config.max_tokens).unwrap().unwrap();
        let annotated: BTreeSet<_> = record.relations.iter().map(|relation| (relation.subject, relation.object)).collect();
        let candidates: BTreeSet<_> = example.candidate_pairs.iter().copied().collect();
        if record.source == "redocred" {
            assert_eq!(candidates.len(), record.entities.len() * record.entities.len().saturating_sub(1));
            for &(subject, object) in candidates.difference(&annotated) {
                assert!(example.gold.iter().any(|gold| gold.subject == subject && gold.object == object && gold.label == map["NO_RELATION"]));
            }
        } else {
            assert_eq!(candidates, annotated, "{} must not acquire unannotated negatives", record.source);
        }
    }
    for source in ["sredfm", "redfm", "webred", "klue"] {
        let mut record = records.iter().find(|record| record.source == source).unwrap().clone();
        record.relations.clear();
        let example = prepare_example(record, &tokenizer, &map, config.max_tokens).unwrap().unwrap();
        assert!(example.candidate_pairs.is_empty() && example.gold.is_empty());
    }
    let mut record = records.iter().find(|record| record.source == "webred").unwrap().clone();
    record.relations[0].label = "NO_RELATION".into();
    let example = prepare_example(record, &tokenizer, &map, config.max_tokens).unwrap().unwrap();
    assert_eq!(example.candidate_pairs, vec![(0, 1)]);
    assert_eq!(example.gold[0].label, map["NO_RELATION"]);
}

#[test]
fn resume_discards_prefetch_but_matches_uninterrupted_records_rng_and_counters() {
    let root = FixtureRoot::new(); let config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    root.write("sredfm", "ar", "train", &copies(&base, 37, "sredfm", "ar", "train"));
    root.write("sredfm", "de", "train", &copies(&base, 23, "sredfm", "de", "train"));
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    loader.next_batch(1).unwrap();
    let state: LoaderState = serde_json::from_str(&serde_json::to_string(&loader.snapshot()).unwrap()).unwrap();
    assert!(!state.pending.is_empty(), "resume must cover a nonempty serialized bucketing pool");
    assert_eq!(state.emitted_documents, 7);
    let mut restored = Loader::restore(config, &ontology, state).unwrap();
    // Cross the automatic warm-start/consolidation boundary, including a partial CPU window.
    for _ in 0..20 {
        assert_eq!(signature(loader.next_batch(1).unwrap()), signature(restored.next_batch(1).unwrap()));
        assert_eq!(loader.snapshot(), restored.snapshot());
    }
    assert_eq!(loader.snapshot().stage, 2);
}

#[test]
fn consolidation_token_mixture_and_temperature_language_targets_match() {
    let root = FixtureRoot::new(); let mut config = root.config(); config.documents_per_batch = 500;
    let mut base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let relation = base.relations[0].clone();
    let mut subject = base.entities[relation.subject].clone(); subject.id = 0;
    let mut object = base.entities[relation.object].clone(); object.id = 1;
    base.entities = vec![subject, object];
    base.relations = vec![relation]; base.relations[0].subject = 0; base.relations[0].object = 1;
    // Identical real fixture text isolates mixture policy from token-length variance.
    for (source, _) in [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)] {
        root.write(source, "ar", "train", &copies(&base, 600, source, "ar", "train"));
    }
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let batch = loader.next_batch(2).unwrap();
    let total: usize = batch.iter().map(|example| example.tokenized.len()).sum();
    for (source, target) in [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)] {
        let tokens: usize = batch.iter().filter(|example| example.record.source == source).map(|example| example.tokenized.len()).sum();
        assert!((tokens as f64 / total as f64 - target).abs() < 0.015, "{source}");
    }

    let root = FixtureRoot::new(); let mut config = root.config(); config.documents_per_batch = 400;
    let counts = [1200usize, 600, 300, 150, 100, 100, 100, 100];
    for (index, count) in counts.iter().enumerate() { root.write("sredfm", &format!("l{index}"), "train", &copies(&base, *count, "sredfm", &format!("l{index}"), "train")); }
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let batch = loader.next_batch(2).unwrap();
    // Independently compute capped n^.3 probabilities by bisection.
    let mut low = 0.0; let mut high = 1.0;
    for _ in 0..100 {
        let scale = (low + high) / 2.0;
        let sum: f64 = counts.iter().map(|count| (scale * (*count as f64).powf(0.3)).min(0.15)).sum();
        if sum < 1.0 { low = scale; } else { high = scale; }
    }
    for (index, count) in counts.iter().enumerate() {
        let target = (high * (*count as f64).powf(0.3)).min(0.15);
        let actual = batch.iter().filter(|example| example.record.language == format!("l{index}")).count() as f64 / batch.len() as f64;
        assert!((actual - target).abs() < 0.01, "l{index}: actual {actual}, target {target}");
        assert!(actual <= 0.155);
    }
}

#[test]
fn fixed_validation_is_order_independent_and_never_uses_native_tests() {
    let root = FixtureRoot::new(); let config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let mut validation = copies(&base, 12, "sredfm", "ar", "validation");
    root.write("sredfm", "ar", "train", &copies(&base, 1, "sredfm", "ar", "train"));
    root.write("sredfm", "ar", "validation", &validation);
    // Invalid JSON in test proves discovery/validation never open it.
    fs::write(config.prepared_root.join("sredfm/ar/test.jsonl"), "not JSON\n").unwrap();
    let mut checked = copies(&base, 8, "sredfm", "hi", "test");
    for record in &mut checked { record.relations.clear(); }
    write_records(&config.checked_root.join("hi.jsonl"), &checked);
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let first = fixed_validation(&config, &ontology, 3).unwrap();
    assert_eq!(first.examples.len(), 6);
    assert!(first.skipped.is_empty());
    assert_eq!(first.examples.iter().filter(|example| example.record.language == "hi" && example.candidate_pairs.is_empty()).count(), 3);
    validation.reverse(); checked.reverse();
    root.write("sredfm", "ar", "validation", &validation);
    write_records(&config.checked_root.join("hi.jsonl"), &checked);
    assert_eq!(signature(first.examples), signature(fixed_validation(&config, &ontology, 3).unwrap().examples));
    let mut short = config.clone(); short.max_tokens = 1;
    let validation = fixed_validation(&short, &ontology, 3).unwrap();
    assert!(validation.examples.is_empty());
    assert_eq!(validation.skipped["over_encoder_max_tokens"], 6);
}

#[test]
fn overlong_records_are_skipped_with_reason_and_gold_stops_after_twenty_passes() {
    let root = FixtureRoot::new(); let mut config = root.config(); config.documents_per_batch = 100;
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    root.write("webred", "en", "train", &copies(&base, 2, "webred", "en", "train"));
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    assert_eq!(loader.next_batch(2).unwrap().len(), 40);
    assert!(loader.next_batch(2).unwrap().is_empty());
    assert_eq!(loader.snapshot().positions[0].completed_passes, 20);
    config.max_tokens = 1;
    let mut loader = Loader::new(config, &ontology).unwrap();
    assert!(loader.next_batch(2).unwrap().is_empty());
    assert_eq!(loader.realized_mix().skipped["over_encoder_max_tokens"], 40);
}

#[test]
fn multiple_labels_and_multiple_evidence_annotations_are_never_dropped() {
    let root = FixtureRoot::new(); let config = root.config();
    let mut record = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let mut extra = record.relations[0].clone(); extra.label = "sredfm:second_fixture_label".into();
    extra.evidence = record.entities[extra.subject].mentions.clone();
    record.relations.push(extra);
    let ontology = ontology(&[record.clone()]);
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let example = prepare_example(record.clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap();
    let pair = (record.relations[0].subject, record.relations[0].object);
    let labels: BTreeSet<_> = example.gold.iter().filter(|gold| (gold.subject, gold.object) == pair).map(|gold| gold.label).collect();
    assert!(labels.len() >= 2);
    root.write("sredfm", "ar", "train", &copies(&record, 1, "sredfm", "ar", "train"));
    let mut config = config; config.documents_per_batch = 1;
    let mut loader = Loader::new(config, &ontology).unwrap(); loader.next_batch(2).unwrap();
    let counts = &loader.realized_mix().strata["2/2/sredfm/ar"];
    assert_eq!(counts.multilabel_documents, 1);
    assert!(counts.multilabel_pairs >= 1);
}

#[test]
fn checksum_cache_reuses_inventory_and_invalidates_changed_training_shards() {
    let root = FixtureRoot::new(); let config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let mut records = copies(&base, 2, "sredfm", "ar", "train");
    root.write("sredfm", "ar", "train", &records);
    let discovered = Loader::discover(&config).unwrap();
    assert_eq!(Loader::discover(&config).unwrap(), discovered);
    let ontology = OntologyConfig::new(discovered, "NO_RELATION".into());
    let loader = Loader::new(config.clone(), &ontology).unwrap();
    let state = loader.snapshot();
    assert_eq!(state.shards[0].records, 2);
    assert_eq!(state.shards[0].sha256.len(), 64);
    records[0].relations[0].label = "sredfm:cache_invalidation_fixture".into();
    records.push(records[1].clone());
    root.write("sredfm", "ar", "train", &records);
    assert!(Loader::discover(&config).unwrap().contains(&"sredfm:cache_invalidation_fixture".into()));
    assert!(Loader::restore(config, &ontology, state).is_err());
}

#[test]
fn calibration_native_validation_never_opens_test_or_checked_and_asserts_split_metadata() {
    use diffusion_relation_extractor::train::production_data::fixed_native_validation;
    let root=FixtureRoot::new(); let config=root.config();
    let records=native_records(); let ontology=ontology(&records);
    let base=records.iter().find(|r|r.source=="redfm" && !r.relations.is_empty()).unwrap();
    let mut validation=copies(base,1,"redfm",&base.language,"validation");
    root.write("redfm",&base.language,"validation",&validation);
    let test_path=config.prepared_root.join("redfm").join(&base.language).join("test.jsonl");
    fs::write(&test_path,b"not JSON: native tests must never be read").unwrap();
    fs::create_dir_all(&config.checked_root).unwrap();
    fs::write(config.checked_root.join("diagnostic.jsonl"),b"not JSON: checked tests must never be read").unwrap();
    let selected=fixed_native_validation(&config,&ontology,8).unwrap();
    assert_eq!(selected.examples.len(),1);
    assert!(selected.examples.iter().all(|e|e.record.split=="validation"));
    validation[0].split="test".into();
    root.write("redfm",&base.language,"validation",&validation);
    assert!(fixed_native_validation(&config,&ontology,8).unwrap_err().contains("non-validation record"));
}

fn fixture_tokens(config: &LoaderConfig, record: &Record) -> u64 {
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let ontology = ontology(&[record.clone()]);
    prepare_example(record.clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap().tokenized.len() as u64
}

#[test]
fn measured_curriculum_budgets_resume_and_reach_all_sources_before_phase_two() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base);
    for (source, language, count) in [("sredfm", "ar", 100), ("redfm", "de", 20), ("redocred", "en", 20), ("klue", "ko", 20), ("webred", "en", 20)] {
        root.write(source, language, "train", &copies(&base, count, source, language, "train"));
    }
    config.warm_start_tokens = 50 * tokens;
    config.phase1_consolidation_tokens = 10 * tokens;
    config.phase2_consolidation_tokens = 7 * tokens;
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let mut phase1 = loader.next_batch(1).unwrap();
    let snapshot = loader.snapshot();
    assert!(!snapshot.pending.is_empty());
    let mut changed = config.clone(); changed.phase2_consolidation_tokens += 1;
    assert!(Loader::restore(changed, &ontology, snapshot.clone()).is_err());
    let state: LoaderState = serde_json::from_slice(&serde_json::to_vec(&snapshot).unwrap()).unwrap();
    let mut restored = Loader::restore(config, &ontology, state).unwrap();
    loop {
        let batch = loader.next_batch(1).unwrap();
        assert_eq!(signature(batch.clone()), signature(restored.next_batch(1).unwrap()));
        assert_eq!(loader.snapshot(), restored.snapshot());
        if batch.is_empty() { break; }
        phase1.extend(batch);
    }
    assert_eq!(phase1.len(), 60);
    assert!(phase1[..50].iter().all(|example| example.record.source == "sredfm"));
    assert_eq!(phase1[..50].iter().map(|example| &example.record.id).collect::<BTreeSet<_>>().len(), 50);
    assert_eq!(phase1[50..].iter().map(|example| example.record.source.as_str()).collect::<BTreeSet<_>>(), BTreeSet::from(["sredfm", "redfm", "redocred", "klue", "webred"]));
    let snapshot = loader.snapshot();
    assert_eq!(snapshot.phase_tokens, 60 * tokens);
    assert_eq!(snapshot.stage_tokens, 10 * tokens);
    assert_eq!(snapshot.realized.strata["1/1/sredfm/ar"].tokens, 50 * tokens);
    assert_eq!(snapshot.realized.strata.iter().filter(|(key, _)| key.starts_with("1/2/")).map(|(_, count)| count.tokens).sum::<u64>(), 10 * tokens);
    let phase2 = loader.next_batch(2).unwrap();
    assert_eq!(phase2.len(), 7);
    assert!(loader.next_batch(2).unwrap().is_empty());
    let snapshot = loader.snapshot();
    assert_eq!(snapshot.phase_tokens, 7 * tokens);
    assert_eq!(snapshot.stage_tokens, 7 * tokens);
    assert_eq!(snapshot.emitted_documents, 67);
    assert_eq!(snapshot.realized.strata.iter().filter(|(key, _)| key.starts_with("2/2/")).map(|(_, count)| count.tokens).sum::<u64>(), 7 * tokens);
}

#[test]
fn exhausted_source_budget_transfer_uses_the_current_training_phase_budget() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base);
    root.write("sredfm", "ar", "train", &copies(&base, 300, "sredfm", "ar", "train"));
    root.write("redfm", "de", "train", &copies(&base, 1, "redfm", "de", "train"));
    root.write("redocred", "en", "train", &copies(&base, 20, "redocred", "en", "train"));
    config.warm_start_tokens = 0;
    config.phase1_consolidation_tokens = 100 * tokens;
    config.phase2_consolidation_tokens = 200 * tokens;
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    for (phase, expected) in [(1, [("sredfm", 60u64), ("redfm", 20), ("redocred", 20)]), (2, [("sredfm", 140), ("redfm", 20), ("redocred", 40)])] {
        while !loader.next_batch(phase).unwrap().is_empty() {}
        for (source, target) in expected {
            let actual: u64 = loader.realized_mix().strata.iter().filter(|(key, _)| key.starts_with(&format!("{phase}/2/{source}/"))).map(|(_, count)| count.documents).sum();
            assert!(actual.abs_diff(target) <= 1, "phase {phase} {source}: {actual} documents, target {target}");
        }
    }
    assert!(!loader.realized_mix().strata.keys().any(|key| key.starts_with("1/1/")));
}

#[test]
fn zero_token_budgets_skip_stages_without_drawing_or_dividing_by_zero() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    root.write("sredfm", "ar", "train", &copies(&base, 2, "sredfm", "ar", "train"));
    config.warm_start_tokens = 0; config.phase1_consolidation_tokens = 0; config.phase2_consolidation_tokens = 0;
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    assert!(loader.next_batch(1).unwrap().is_empty());
    assert!(loader.next_batch(2).unwrap().is_empty());
    let state = loader.snapshot();
    assert_eq!(state.phase_tokens, 0);
    assert_eq!(state.stage_tokens, 0);
    assert_eq!(state.emitted_tokens, 0);
    assert_eq!(state.next_sequence, 0);
    assert!(state.realized.strata.is_empty());
}

#[test]
fn token_budget_boundaries_keep_whole_documents_without_truncation() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base); assert!(tokens > 1);
    root.write("sredfm", "ar", "train", &copies(&base, 20, "sredfm", "ar", "train"));
    config.warm_start_tokens = 2 * tokens + 1;
    config.phase1_consolidation_tokens = tokens + 1;
    config.phase2_consolidation_tokens = 1;
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let phase1 = loader.next_batch(1).unwrap();
    assert_eq!(phase1.len(), 5);
    assert!(phase1.iter().all(|example| example.record.text == base.text && example.tokenized.len() as u64 == tokens));
    assert!(loader.next_batch(1).unwrap().is_empty());
    assert_eq!(loader.realized_mix().strata["1/1/sredfm/ar"].documents, 3);
    assert_eq!(loader.realized_mix().strata["1/2/sredfm/ar"].documents, 2);
    assert_eq!(loader.next_batch(2).unwrap().len(), 1);
    assert!(loader.next_batch(2).unwrap().is_empty());
}

#[test]
fn curriculum_token_budget_fields_are_explicit_checkpoint_configuration() {
    let root = FixtureRoot::new(); let config = root.config();
    let value = serde_json::to_value(&config).unwrap();
    for field in ["warm_start_tokens", "phase1_consolidation_tokens", "phase2_consolidation_tokens"] {
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<LoaderConfig>(missing).is_err(), "missing {field} must not silently choose a new budget");
    }
    assert_eq!(serde_json::from_value::<LoaderConfig>(value).unwrap(), config);
}
