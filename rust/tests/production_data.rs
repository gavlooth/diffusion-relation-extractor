//! CPU-only real publisher-fixture tests: no model tensors or GPU initialization.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use super::common;

use diffusion_relation_extractor::config::OntologyConfig;
use diffusion_relation_extractor::data::{Record, convert};
use diffusion_relation_extractor::text::tokens_to_raw;
use diffusion_relation_extractor::train::production_data::{Loader, LoaderConfig, LoaderState, ProductionExample, fixed_validation, prepare_example};
use dre_text::{ByteSpan, SentencePieceTokenizer};
use serde_json::Value;

struct FixtureRoot(common::TempRoot);
impl FixtureRoot {
    fn new() -> Self {
        Self(common::TempRoot::new("dre-production-data"))
    }
    fn config(&self) -> LoaderConfig {
        LoaderConfig {
            prepared_root: self.0.join("prepared"), checked_root: self.0.join("checked"),
            tokenizer_config: Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/dre-text/tests/fixtures/fixture_unigram_4099.json"),
            max_tokens: 8192, documents_per_batch: 7, workers: 3, seed: 20261014,
            tokens_per_batch: 0,
            training_tokens: 100_000_000,
            train_indefinitely: false,
            allocation_recovery: None,
            trusted_inventory: None,
            trusted_inventory_sha256: None,
        }
    }
    fn write(&self, source: &str, language: &str, split: &str, records: &[Record]) {
        let path = self.0.join("prepared").join(source).join(language).join(format!("{split}.jsonl"));
        write_records(&path, records);
    }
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
    for record in records.iter().filter(|record|record.source == "webred") {
        for relation in record.relations.iter().filter(|relation|relation.label == "NO_RELATION") {
            if let Some(candidate) = relation.metadata.get("candidate_label").and_then(Value::as_str) {
                labels.insert(candidate.to_owned());
            }
        }
    }
    labels.remove("NO_RELATION");
    fixture_ontology(std::iter::once("NO_RELATION".into()).chain(labels).collect())
}
fn labels(ontology: &OntologyConfig) -> BTreeMap<String, usize> {
    diffusion_relation_extractor::schema_domain::native_label_indices(ontology).unwrap()
}
fn fixture_ontology(labels: Vec<String>) -> OntologyConfig {
    let definitions = labels.iter().map(|label| {
        if label == "NO_RELATION" { diffusion_relation_extractor::ontology::empty_definition() }
        else { diffusion_relation_extractor::RelationDefinition::new(label.clone(), label.clone(),
            format!("Directed fixture assertion for {label}; only released fixture annotations are known.")) }
    }).collect();
    OntologyConfig::new(labels, "NO_RELATION".into(), definitions)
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
        assert_eq!(example.output_schema,record.source,"native task schema is explicit independently of document identity");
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
fn mapped_evidence_duplicates_coalesce_without_losing_raw_spans_alternatives_or_labels() {
    use diffusion_relation_extractor::data::{Entity as RecordEntity, Relation, Span};
    use diffusion_relation_extractor::text::raw_to_tokens;

    let root = FixtureRoot::new(); let config = root.config();
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let text = "e\u{301} B";
    let span = |start, end| Span {
        start, end, text: text[start..end].into(), annotation_surfaceform: None,
    };
    let mut record = native_records().into_iter().find(|record| record.source == "klue").unwrap();
    record.text = text.into();
    record.entities = vec![
        RecordEntity { id: 0, mentions: vec![span(0, 3)], entity_type: "PER".into(), source_id: None },
        RecordEntity { id: 1, mentions: vec![span(4, 5)], entity_type: "ORG".into(), source_id: None },
    ];
    record.relations = vec![
        Relation { subject: 0, object: 1, label: "klue:composed".into(),
            evidence: vec![span(0, 1), span(0, 3), span(4, 5)], evidence_granularity: None, metadata: Value::Null },
        Relation { subject: 0, object: 1, label: "klue:other".into(),
            evidence: vec![span(0, 3)], evidence_granularity: None, metadata: Value::Null },
    ];
    let ontology = ontology(std::slice::from_ref(&record)); let map = labels(&ontology);
    let example = prepare_example(record.clone(), &tokenizer, &map, config.max_tokens).unwrap().unwrap();
    assert_eq!(example.record, record, "coalescing token supervision must not alter raw evidence");
    let first = raw_to_tokens(example.tokenized.tokens(), ByteSpan::new(0, 1).unwrap()).unwrap();
    let composed = raw_to_tokens(example.tokenized.tokens(), ByteSpan::new(0, 3).unwrap()).unwrap();
    let other = raw_to_tokens(example.tokenized.tokens(), ByteSpan::new(4, 5).unwrap()).unwrap();
    assert_eq!(first, composed, "the two distinct raw spans must exercise normalization-induced token aliasing");
    assert_ne!(composed, other);
    assert_eq!(example.gold.len(), 3, "keep two distinct evidence spans and the second label");
    assert_eq!(example.gold.iter().filter(|gold| gold.label == map["klue:composed"])
        .map(|gold| gold.evidence).collect::<Vec<_>>(), vec![Some(composed), Some(other)]);
    assert_eq!(example.gold.iter().filter(|gold| gold.label == map["klue:other"])
        .map(|gold| gold.evidence).collect::<Vec<_>>(), vec![Some(composed)]);


    // Resume stores pending source positions and rereads unchanged raw evidence.
    let records = copies(&record, 3, "klue", &record.language, "train");
    root.write("klue", &record.language, "train", &records);
    let mut loader_config = config;
    loader_config.documents_per_batch = 1;
    loader_config.training_tokens = 3 * example.tokenized.len() as u64;
    let mut loader = Loader::new(loader_config.clone(), &ontology).unwrap();
    assert_eq!(loader.next_batch().unwrap()[0].record, records[0]);
    let snapshot = loader.snapshot();
    assert_eq!(snapshot.pending.len(), 2, "restore must exercise cached source references");
    let serialized = serde_json::to_vec(&snapshot).unwrap();
    drop(loader);
    let mut restored = Loader::restore(loader_config, &ontology, serde_json::from_slice(&serialized).unwrap()).unwrap();
    for expected in &records[1..] {
        let batch = restored.next_batch().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(&batch[0].record, expected, "pending restore must preserve every original raw evidence span");
        assert_eq!(batch[0].gold, example.gold, "pending gold must be regenerated through prepare_example");
    }
    assert!(restored.next_batch().unwrap().is_empty());
}

#[test]
fn source_semantics_keep_unlisted_pairs_unknown_without_source_completeness() {
    let root = FixtureRoot::new(); let config = root.config();
    let records = native_records(); let ontology = ontology(&records); let map = labels(&ontology);
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let mut model_config=diffusion_relation_extractor::RelationExtractorConfig::for_tokenizer(
        diffusion_relation_extractor::TextConfig::new("unused.model".into(),"0".repeat(64),tokenizer.vocab_size()),ontology.clone());
    // A source inventory may contain only explicitly rated negatives, with no positive namespace label.
    for source in records.iter().map(|record|record.source.as_str()).collect::<BTreeSet<_>>() {
        if !model_config.output_schemas.iter().any(|schema|schema.id==source) {
            model_config.output_schemas.push(diffusion_relation_extractor::schema_domain::OutputSchemaConfig::new(
                source.to_owned(),vec![ontology.no_relation.clone()],
                BTreeMap::from([(ontology.no_relation.clone(),ontology.no_relation.clone())])));
        }
    }
    assert_eq!(model_config.ontology.labels,ontology.labels,"declaring source schemas must not expand the global ontology");
    for record in &records {
        let example = prepare_example(record.clone(), &tokenizer, &map, config.max_tokens).unwrap().unwrap();
        let domain=diffusion_relation_extractor::schema_domain::example_domain(&model_config,&example).unwrap();
        assert_eq!(domain.id(),record.source);
        assert!(example.gold.iter().all(|gold|domain.contains(gold.label)));
        let annotated: BTreeSet<_> = record.relations.iter().map(|relation| (relation.subject, relation.object)).collect();
        let candidates: BTreeSet<_> = example.candidate_pairs.iter().copied().collect();
        assert_eq!(candidates, annotated, "{} must not acquire unannotated negatives without explicit inventory trust", record.source);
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
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    loader.next_batch().unwrap();
    let state: LoaderState = serde_json::from_str(&serde_json::to_string(&loader.snapshot()).unwrap()).unwrap();
    assert!(!state.pending.is_empty(), "resume must cover a nonempty serialized bucketing pool");
    assert_eq!(state.emitted_documents, 7);
    let mut restored = Loader::restore(config, &ontology, state).unwrap();
    // Cross shard EOFs with a nonempty committed pool and a partial CPU window.
    for _ in 0..20 {
        assert_eq!(signature(loader.next_batch().unwrap()), signature(restored.next_batch().unwrap()));
        assert_eq!(loader.snapshot(), restored.snapshot());
    }
}

#[test]
fn current_source_token_mixture_and_temperature_language_targets_match() {
    let root = FixtureRoot::new(); let mut config = root.config(); config.documents_per_batch = 500;
    let mut base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let relation = base.relations[0].clone();
    let mut subject = base.entities[relation.subject].clone(); subject.id = 0;
    let mut object = base.entities[relation.object].clone(); object.id = 1;
    base.entities = vec![subject, object];
    base.relations = vec![relation]; base.relations[0].subject = 0; base.relations[0].object = 1;
    // Identical real fixture text isolates mixture policy from token-length variance.
    let targets = [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)];
    for (source, _) in targets {
        root.write(source, "ar", "train", &copies(&base, 600, source, "ar", "train"));
    }
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let batch = loader.next_batch().unwrap();
    let total: usize = batch.iter().map(|example| example.tokenized.len()).sum();
    for (source, target) in targets {
        let tokens: usize = batch.iter().filter(|example| example.record.source == source).map(|example| example.tokenized.len()).sum();
        assert!((tokens as f64 / total as f64 - target).abs() < 0.015, "{source}");
    }

    let root = FixtureRoot::new(); let mut config = root.config(); config.documents_per_batch = 400;
    let counts = [1200usize, 600, 300, 150, 100, 100, 100, 100];
    for (index, count) in counts.iter().enumerate() { root.write("sredfm", &format!("l{index}"), "train", &copies(&base, *count, "sredfm", &format!("l{index}"), "train")); }
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let batch = loader.next_batch().unwrap();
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
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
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
    let root = FixtureRoot::new();
    let mut serialized = serde_json::to_value(root.config()).unwrap();
    serialized.as_object_mut().unwrap().remove("train_indefinitely");
    let mut config: LoaderConfig = serde_json::from_value(serialized).unwrap();
    config.documents_per_batch = 100;
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    root.write("webred", "en", "train", &copies(&base, 2, "webred", "en", "train"));
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    assert_eq!(loader.next_batch().unwrap().len(), 40);
    assert!(loader.next_batch().unwrap().is_empty());
    assert_eq!(loader.snapshot().positions[0].completed_passes, 20);
    config.max_tokens = 1;
    let mut loader = Loader::new(config, &ontology).unwrap();
    assert!(loader.next_batch().unwrap().is_empty());
    assert_eq!(loader.realized_mix().skipped["over_encoder_max_tokens"], 40);
}

#[test]
fn indefinite_training_repeats_every_source_and_restores_weighted_draws_past_finite_limits() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.train_indefinitely = true;
    config.documents_per_batch = 5;
    config.training_tokens = 0;
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    for (source, _) in [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)] {
        root.write(source, "ar", "train", &copies(&base, 1, source, "ar", "train"));
    }
    root.write("sredfm", "de", "train", &copies(&base, 3, "sredfm", "de", "train"));
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    loader.next_batch().unwrap();
    let saved = loader.snapshot();
    assert!(!saved.pending.is_empty());
    let saved: LoaderState = serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
    let mut restored = Loader::restore(config, &ontology, saved).unwrap();
    for _ in 0..119 {
        let expected = loader.next_batch().unwrap();
        assert_eq!(expected.len(), 5);
        assert_eq!(signature(expected), signature(restored.next_batch().unwrap()));
        assert_eq!(loader.snapshot(), restored.snapshot());
    }
    let state = loader.snapshot();
    assert_eq!(state.emitted_documents, 600);
    assert!(state.sampled_tokens > state.config.training_tokens);
    assert!(state.positions.iter().all(|position| position.completed_passes > 20 && !position.exhausted));
    for (source, target) in [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)] {
        let actual: u64 = state.realized.strata.iter().filter(|(key, _)| key.starts_with(&format!("{source}/"))).map(|(_, count)| count.documents).sum();
        assert!((actual as f64 / 600.0 - target).abs() < 0.02, "{source}: {actual}");
    }
    let ar = state.realized.strata["sredfm/ar"].documents as f64;
    let de = state.realized.strata["sredfm/de"].documents as f64;
    assert!((de / (ar + de) - 3.0_f64.powf(0.3) / (1.0 + 3.0_f64.powf(0.3))).abs() < 0.02);
}


#[test]
fn indefinite_empty_overlong_and_unannotated_corpora_report_no_usable_data() {
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    for mode in ["empty", "overlong", "unannotated"] {
        let root = FixtureRoot::new();
        let mut config = root.config();
        config.train_indefinitely = true;
        config.documents_per_batch = 1;
        let mut records = copies(&base, 2, "webred", "en", "train");
        match mode {
            "empty" => records.clear(),
            "overlong" => config.max_tokens = 1,
            "unannotated" => records.iter_mut().for_each(|record| record.relations.clear()),
            _ => unreachable!(),
        }
        root.write("webred", "en", "train", &records);
        let ontology = fixture_ontology(Loader::discover(&config).unwrap());
        if mode == "empty" {
            let error = Loader::new(config, &ontology).err().expect("empty inventory must fail without starting a producer");
            assert!(error.contains("no usable training data"), "{mode}: {error}");
            continue;
        }
        let mut loader = Loader::new(config, &ontology).unwrap();
        let error = loader.next_batch().unwrap_err();
        assert!(error.contains("no usable training data"), "{mode}: {error}");
        assert_eq!(loader.next_batch().unwrap_err(), error);
    }
}

#[test]
fn indefinite_unusable_shards_are_excluded_without_stopping_usable_sources() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.train_indefinitely = true;
    config.documents_per_batch = 1;
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    root.write("webred", "en", "train", &copies(&base, 1, "webred", "en", "train"));
    let mut unusable = copies(&base, 2, "klue", "ko", "train");
    unusable.iter_mut().for_each(|record| record.relations.clear());
    root.write("klue", "ko", "train", &unusable);
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    assert_eq!(loader.next_batch().unwrap()[0].record.source, "webred");
    let saved = loader.snapshot();
    let excluded = saved.shards.iter().position(|shard| shard.source == "klue").unwrap();
    assert!(saved.positions[excluded].exhausted);
    assert_eq!(saved.positions[excluded].completed_passes, 1);
    assert_eq!(saved.realized.skipped["no_annotated_candidates_unknown_not_negative"], 2);
    let mut restored = Loader::restore(config, &ontology, saved).unwrap();
    for _ in 0..25 {
        assert_eq!(signature(loader.next_batch().unwrap()), signature(restored.next_batch().unwrap()));
        assert_eq!(loader.snapshot(), restored.snapshot());
    }
    assert_eq!(restored.snapshot().realized.skipped["no_annotated_candidates_unknown_not_negative"], 2);
}

#[test]
fn allocation_recovery_skips_only_training_and_does_not_consume_document_budgets() {
    use diffusion_relation_extractor::train::production_recovery::{RecoveryJournal, document_identity};
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.documents_per_batch = 100;
    config.allocation_recovery = Some(root.0.join("allocation-recovery.json"));
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    let records = copies(&base, 2, "webred", "en", "train");
    root.write("webred", "en", "train", &records);
    let mut validation = records[0].clone();
    validation.split = "validation".into();
    root.write("webred", "en", "validation", &[validation]);
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let example = prepare_example(records[0].clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap();
    let mut recovery = RecoveryJournal::default();
    recovery.skipped_documents.insert(document_identity(&example), "fixture: isolated document allocation refusal".into());
    fs::write(config.allocation_recovery.as_ref().unwrap(), serde_json::to_vec(&recovery).unwrap()).unwrap();
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let delivered = loader.next_batch().unwrap();
    assert_eq!(delivered.len(), 20);
    assert!(delivered.iter().all(|item| item.record.id == records[1].id));
    assert!(loader.next_batch().unwrap().is_empty());
    let state = loader.snapshot();
    assert_eq!(state.realized.skipped["allocator_refusal_single_document"], 20);
    assert_eq!(state.emitted_documents, 20);
    assert_eq!(state.sampled_documents, 20);
    assert_eq!(state.positions[0].documents, 20);
    assert_eq!(fixed_validation(&config, &ontology, 1).unwrap().examples.len(), 1);
}

#[test]
fn allocation_recovery_restores_pending_accounting_and_preserves_full_batch_coverage() {
    use diffusion_relation_extractor::train::production_recovery::{RecoveryJournal, BatchRecovery, document_identity, constrain_plans};
    use diffusion_relation_extractor::train::production_packing::{MicrobatchLimits, plan_query_microbatches};
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.documents_per_batch = 3;
    config.allocation_recovery = Some(root.0.join("allocation-recovery.json"));
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    let records = copies(&base, 12, "webred", "en", "train");
    root.write("webred", "en", "train", &records);
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let first = loader.next_batch().unwrap();
    let state = loader.snapshot();
    drop(loader);
    let source = fs::read_to_string(&state.shards[0].path).unwrap();
    let pending_record = |position: &diffusion_relation_extractor::train::production_data::BufferedPosition| {
        serde_json::from_str::<Record>(source[position.byte_offset as usize..].lines().next().unwrap()).unwrap()
    };
    let record = pending_record(&state.pending[0]);
    let pending_count = state.pending.iter().filter(|position| pending_record(position).id == record.id).count() as u64;
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let excluded = prepare_example(record.clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap();
    let mut recovery = RecoveryJournal::default();
    recovery.skipped_documents.insert(document_identity(&excluded), "fixture: irreducible allocation refusal".into());
    fs::write(config.allocation_recovery.as_ref().unwrap(), serde_json::to_vec(&recovery).unwrap()).unwrap();
    let mut restored = Loader::restore(config, &ontology, state.clone()).unwrap();
    assert_eq!(restored.snapshot().sampled_documents, state.sampled_documents - pending_count);
    assert_eq!(restored.snapshot().positions[0].documents, state.positions[0].documents - pending_count);
    assert_eq!(restored.realized_mix().skipped["allocator_refusal_single_document"], pending_count);
    let examples = restored.next_batch().unwrap();
    assert!(examples.iter().all(|example| example.record.id != record.id));
    let limits = MicrobatchLimits {row_tokens:512,row_slots:2048,max_padded_tokens:8192,max_padded_slots:8192,length_bucket:32,max_document_tokens:8192};
    let lengths: Vec<_> = first.iter().map(|example| example.tokenized.len()).collect();
    let candidates: Vec<_> = first.iter().map(|example| example.candidate_pairs.len()).collect();
    let plans = plan_query_microbatches(&lengths, &candidates, &limits).unwrap();
    let split = constrain_plans(plans, &first, &limits, Some(&BatchRecovery {step:7,max_documents:1,reason:"fixture".into()}),
        |index|first[index].candidate_pairs.len(),plan_query_microbatches).unwrap();
    assert_eq!(split.len(), first.len());
    let mut emitted: Vec<_> = split.iter().flat_map(|plan| plan.placement.iter().flatten().copied()).collect();
    emitted.sort_unstable();
    assert_eq!(emitted, (0..first.len()).collect::<Vec<_>>());
    assert!(split.iter().all(|plan| plan.placement.iter().map(Vec::len).sum::<usize>() == 1));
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
    let mut loader = Loader::new(config, &ontology).unwrap(); loader.next_batch().unwrap();
    let counts = &loader.realized_mix().strata["sredfm/ar"];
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
    let ontology = fixture_ontology(discovered);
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
fn restore_rehashes_every_training_shard_despite_cached_size_and_mtime() {
    let root = FixtureRoot::new(); let mut config = root.config(); config.documents_per_batch = 1;
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    for language in ["ar", "de"] {
        root.write("sredfm", language, "train", &copies(&base, 20, "sredfm", language, "train"));
    }
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    loader.next_batch().unwrap();
    let state = loader.snapshot();
    assert_eq!(state.shards.len(), 2);
    assert!(!state.pending.is_empty());
    assert!(state.positions.iter().any(|position| position.byte_offset > 0));
    let mut unchanged = Loader::restore(config.clone(), &ontology, state.clone()).unwrap();
    assert_eq!(unchanged.snapshot(), state);
    let expected = signature(loader.next_batch().unwrap());
    let expected_state = loader.snapshot();
    assert_eq!(signature(unchanged.next_batch().unwrap()), expected);
    assert_eq!(unchanged.snapshot(), expected_state);
    drop(loader);
    drop(unchanged);

    for shard in &state.shards {
        let original = fs::read(&shard.path).unwrap();
        let modified = fs::metadata(&shard.path).unwrap().modified().unwrap();
        let write_preserving_metadata = |bytes: &[u8]| {
            fs::write(&shard.path, bytes).unwrap();
            fs::File::options().write(true).open(&shard.path).unwrap().set_modified(modified).unwrap();
            let metadata = fs::metadata(&shard.path).unwrap();
            assert_eq!(metadata.len(), shard.bytes);
            assert_eq!(metadata.modified().unwrap(), modified);
        };
        let mut changed = original.clone();
        changed[0] = b'!';
        write_preserving_metadata(&changed);
        // Malformed JSON still discovers successfully only because the inventory cache is reused.
        assert_eq!(Loader::discover(&config).unwrap(), ontology.labels);
        for error in [
            Loader::restore(config.clone(), &ontology, state.clone()).err().expect("changed bytes must reject the saved cursor"),
            Loader::new(config.clone(), &ontology).err().expect("new loaders must also reject stale cached checksums"),
        ] {
            // The error names the changed shard, the sha256 it has now and the sha256 the checkpoint recorded.
            let now = dre_text::source::sha256_hex(&dre_text::source::sha256(&changed));
            assert!(error.contains(&shard.path.display().to_string()), "{error}");
            assert!(error.contains(&format!("now has sha256 {now}")), "{error}");
            assert!(error.contains(&format!("sha256 {})", shard.sha256)), "{error}");
        }
        write_preserving_metadata(&original);
    }

    let mut restored = Loader::restore(config, &ontology, state.clone()).unwrap();
    assert_eq!(restored.snapshot(), state, "failed restores must not advance the saved state");
    assert_eq!(signature(restored.next_batch().unwrap()), expected);
    assert_eq!(restored.snapshot(), expected_state);
}

#[test]
fn webred_negative_only_predicates_survive_discovery_cache_and_native_preparation() {
    use sha2::{Digest, Sha256};
    let root = FixtureRoot::new(); let config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    let mut records = copies(&base, 2, "webred", "en", "train");
    for (record, candidate) in records.iter_mut().zip(["webred:P1198", "webred:P3000"]) {
        record.relations.truncate(1);
        record.relations[0].label = "NO_RELATION".into();
        record.relations[0].metadata = serde_json::json!({"candidate_label":candidate,"num_pos_raters":0,"num_raters":2});
    }
    root.write("webred", "en", "train", &records);
    let mut other_source = records[0].clone(); other_source.source = "klue".into();
    other_source.relations[0].metadata["candidate_label"] = Value::String("webred:P17".into());
    root.write("klue", "ko", "train", &[other_source]);
    let expected = vec!["NO_RELATION".to_owned(), "webred:P1198".to_owned(), "webred:P3000".to_owned()];
    assert_eq!(Loader::discover(&config).unwrap(), expected, "cold discovery includes rated-only predicates");
    assert_eq!(Loader::discover(&config).unwrap(), expected, "warm discovery keeps rated-only predicates");

    let cache_root = std::env::var_os("XDG_CACHE_HOME").map(std::path::PathBuf::from)
        .or_else(||std::env::var_os("HOME").map(|home|std::path::PathBuf::from(home).join(".cache"))).unwrap()
        .join("dre/production-data");
    let mut key = Sha256::new();
    key.update(fs::canonicalize(&config.prepared_root).unwrap().as_os_str().as_encoded_bytes());
    key.update([0]);
    key.update(config.checked_root.as_os_str().as_encoded_bytes());
    let cache_path = cache_root.join(format!("{:x}.json", key.finalize()));
    let mut cache: Value = serde_json::from_slice(&fs::read(&cache_path).unwrap()).unwrap();
    cache["version"] = Value::from(1);
    for content in cache["by_checksum"].as_object_mut().unwrap().values_mut() {
        content["labels"] = serde_json::json!(["NO_RELATION"]);
    }
    fs::write(&cache_path, serde_json::to_vec(&cache).unwrap()).unwrap();
    assert_eq!(Loader::discover(&config).unwrap(), expected, "old positive-only cache metadata must be reparsed");
    let cache: Value = serde_json::from_slice(&fs::read(cache_path).unwrap()).unwrap();
    assert_eq!(cache["version"], 2);

    let ontology = OntologyConfig::from_native_labels(expected).unwrap();
    let model_config = diffusion_relation_extractor::RelationExtractorConfig::for_tokenizer(
        diffusion_relation_extractor::TextConfig::new("unused.model".into(), "0".repeat(64), 32), ontology.clone());
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    for record in records {
        let example = prepare_example(record.clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap();
        assert_eq!(example.record, record);
        assert_eq!(example.output_schema, "webred");
        assert_eq!(example.candidate_pairs, vec![(0, 1)]);
        assert_eq!(example.gold.len(), 1);
        assert_eq!(example.gold[0].label, model_config.no_relation_label(),
            "the rated assertion is negative, never a fabricated positive");
        let candidate = record.relations[0].metadata["candidate_label"].as_str().unwrap();
        let label = diffusion_relation_extractor::schema_domain::native_label_index(&model_config, "webred", candidate).unwrap();
        assert!(diffusion_relation_extractor::schema_domain::example_domain(&model_config, &example).unwrap().contains(label));
    }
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

#[test]
fn explicit_native_test_sample_is_canonical_hash_ranked_and_rejects_wrong_split() {
    use diffusion_relation_extractor::train::production_data::fixed_native_test;
    let root = FixtureRoot::new();
    let config = root.config();
    let records = native_records();
    let ontology = ontology(&records);
    let base = records.iter().find(|r| r.source == "redfm" && !r.relations.is_empty()).unwrap();
    let mut test = copies(base, 7, "redfm", &base.language, "test");
    root.write("redfm", &base.language, "test", &test);
    let directory = config.prepared_root.join("redfm").join(&base.language);
    fs::write(directory.join("validation.jsonl"), b"validation must not be opened").unwrap();
    fs::write(directory.join("train.jsonl"), b"train must not be opened").unwrap();
    fs::create_dir_all(&config.checked_root).unwrap();
    fs::write(config.checked_root.join("diagnostic.jsonl"), b"checked must not be opened").unwrap();
    let first = fixed_native_test(&config, &ontology, 4).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].examples.len(), 4);
    let mut hashes: Vec<_> = test.iter().map(|record| dre_text::source::sha256_hex(
        &dre_text::source::sha256(&serde_json::to_vec(record).unwrap()))).collect();
    hashes.sort();
    test.extend(test.clone());
    assert_eq!(first[0].selected_hashes, hashes[..4]);
    test.reverse();
    root.write("redfm", &base.language, "test", &test);
    let reversed = fixed_native_test(&config, &ontology, 4).unwrap();
    assert_eq!(first[0].selected_hashes, reversed[0].selected_hashes);
    assert!(reversed[0].examples.iter().all(|e| e.record.split == "test"));
    let mut short = config.clone();
    short.max_tokens = 1;
    let excluded = fixed_native_test(&short, &ontology, 4).unwrap();
    assert_eq!(excluded[0].selected_hashes.len(), 4);
    assert!(excluded[0].examples.is_empty(), "overlength selections must not be replaced");
    test[0].split = "validation".into();
    root.write("redfm", &base.language, "test", &test);
    assert!(fixed_native_test(&config, &ontology, 4).unwrap_err().contains("metadata"));
}

fn fixture_tokens(config: &LoaderConfig, record: &Record) -> u64 {
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let ontology = ontology(&[record.clone()]);
    prepare_example(record.clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap().tokenized.len() as u64
}

#[test]
fn current_token_budget_resumes_exactly_and_reaches_every_source() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base);
    for (source, language, count) in [("sredfm", "ar", 100), ("redfm", "de", 20), ("redocred", "en", 20), ("klue", "ko", 20), ("webred", "en", 20)] {
        root.write(source, language, "train", &copies(&base, count, source, language, "train"));
    }
    config.training_tokens = 60 * tokens;
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let mut documents = loader.next_batch().unwrap();
    let snapshot = loader.snapshot();
    assert_eq!(snapshot.version, 3);
    assert!(!snapshot.pending.is_empty());
    let mut changed = config.clone(); changed.training_tokens += 1;
    assert!(Loader::restore(changed, &ontology, snapshot.clone()).is_err());
    let state: LoaderState = serde_json::from_slice(&serde_json::to_vec(&snapshot).unwrap()).unwrap();
    let mut restored = Loader::restore(config, &ontology, state).unwrap();
    loop {
        let batch = loader.next_batch().unwrap();
        assert_eq!(signature(batch.clone()), signature(restored.next_batch().unwrap()));
        assert_eq!(loader.snapshot(), restored.snapshot());
        if batch.is_empty() { break; }
        documents.extend(batch);
    }
    assert_eq!(documents.len(), 60);
    assert_eq!(documents.iter().map(|example| example.record.source.as_str()).collect::<BTreeSet<_>>(),
        BTreeSet::from(["sredfm", "redfm", "redocred", "klue", "webred"]));
    let snapshot = loader.snapshot();
    assert_eq!(snapshot.sampled_tokens, 60 * tokens);
    assert_eq!(snapshot.sampled_documents, 60);
    assert_eq!(snapshot.emitted_documents, 60);
    assert_eq!(snapshot.realized.strata.values().map(|count| count.tokens).sum::<u64>(), 60 * tokens);
}

#[test]
fn exhausted_source_quota_transfers_against_the_current_token_budget() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base);
    root.write("sredfm", "ar", "train", &copies(&base, 300, "sredfm", "ar", "train"));
    root.write("redfm", "de", "train", &copies(&base, 1, "redfm", "de", "train"));
    root.write("redocred", "en", "train", &copies(&base, 20, "redocred", "en", "train"));
    config.training_tokens = 200 * tokens;
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config, &ontology).unwrap();
    while !loader.next_batch().unwrap().is_empty() {}
    for (source, target) in [("sredfm", 140u64), ("redfm", 20), ("redocred", 40)] {
        let actual: u64 = loader.realized_mix().strata.iter().filter(|(key, _)| key.starts_with(&format!("{source}/")))
            .map(|(_, count)| count.documents).sum();
        assert!(actual.abs_diff(target) <= 1, "{source}: {actual} documents, target {target}");
    }
}

#[test]
fn zero_token_budget_ends_without_drawing_or_dividing_by_zero() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    root.write("sredfm", "ar", "train", &copies(&base, 2, "sredfm", "ar", "train"));
    config.training_tokens = 0;
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config, &ontology).unwrap();
    assert!(loader.next_batch().unwrap().is_empty());
    assert!(loader.next_batch().unwrap().is_empty());
    let state = loader.snapshot();
    assert_eq!(state.sampled_tokens, 0);
    assert_eq!(state.sampled_documents, 0);
    assert_eq!(state.emitted_tokens, 0);
    assert_eq!(state.next_sequence, 0);
    assert_eq!(state.rng_state, state.config.seed);
    assert!(state.realized.strata.is_empty());
}

#[test]
fn token_budget_boundary_keeps_the_last_whole_document() {
    let root = FixtureRoot::new(); let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base); assert!(tokens > 1);
    root.write("sredfm", "ar", "train", &copies(&base, 20, "sredfm", "ar", "train"));
    config.training_tokens = 2 * tokens + 1;
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let documents = loader.next_batch().unwrap();
    assert_eq!(documents.len(), 3);
    assert!(documents.iter().all(|example| example.record.text == base.text && example.tokenized.len() as u64 == tokens));
    assert!(loader.next_batch().unwrap().is_empty());
    assert_eq!(loader.realized_mix().strata["sredfm/ar"].documents, 3);
    assert_eq!(loader.snapshot().sampled_tokens, 3 * tokens);
}

#[test]
fn current_token_budget_is_explicit_checkpoint_configuration() {
    let root = FixtureRoot::new(); let config = root.config();
    let value = serde_json::to_value(&config).unwrap();
    let mut missing = value.clone();
    missing.as_object_mut().unwrap().remove("training_tokens");
    assert!(serde_json::from_value::<LoaderConfig>(missing).is_err());
    assert_eq!(serde_json::from_value::<LoaderConfig>(value).unwrap(), config);
}

#[test]
fn token_batches_fill_whole_documents_ignore_document_count_and_resume_exactly() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base);
    config.documents_per_batch = 2;
    config.tokens_per_batch = (5 * tokens + tokens / 2) as usize;
    config.training_tokens = 23 * tokens;
    root.write("sredfm", "ar", "train", &copies(&base, 40, "sredfm", "ar", "train"));
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let first = loader.next_batch().unwrap();
    assert_eq!(first.len(), 5, "token batching must not retain the old document-count ceiling");
    assert!(first.iter().all(|example|example.record.text == base.text && example.tokenized.len() as u64 == tokens));
    let snapshot = loader.snapshot();
    assert!(!snapshot.pending.is_empty());
    let mut wrong = config.clone();
    wrong.tokens_per_batch += 1;
    assert!(Loader::restore(wrong, &ontology, snapshot.clone()).is_err(), "ordinary restore remains exact");
    let mut restored = Loader::restore(config.clone(), &ontology, snapshot).unwrap();
    let mut documents = first.len();
    loop {
        let batch = loader.next_batch().unwrap();
        assert_eq!(signature(batch.clone()),signature(restored.next_batch().unwrap()));
        assert_eq!(loader.snapshot(),restored.snapshot());
        if batch.is_empty() { break; }
        let used: usize = batch.iter().map(|example|example.tokenized.len()).sum();
        assert!(used <= config.tokens_per_batch);
        documents += batch.len();
    }
    assert_eq!(documents,23, "bucket tails must not lose or duplicate documents");
}

#[test]
fn smaller_token_batches_drain_oversized_restored_pool_without_loss_or_duplication() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    let mut base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    // Keep annotation offsets unchanged while making the token-based lookahead larger
    // than the document-count floor, even with this small publisher fixture.
    base.text.push_str(&" filler".repeat(64));
    let tokens = fixture_tokens(&config, &base) as usize;
    config.documents_per_batch = 1;
    config.tokens_per_batch = 16 * tokens;
    let old_capacity = (config.documents_per_batch * 16).max(config.tokens_per_batch / 16);
    let records = copies(&base, old_capacity + 7, "sredfm", "ar", "train");
    config.training_tokens = (records.len() * tokens) as u64;
    root.write("sredfm", "ar", "train", &records);
    let ontology = fixture_ontology(Loader::discover(&config).unwrap());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let first = loader.next_batch().unwrap();
    assert_eq!(first.len(), 16);
    let mut snapshot = loader.snapshot();
    drop(loader);
    assert_eq!(snapshot.next_sequence as usize, old_capacity, "leave unread records beyond the saved pool");

    // Preserve pending entries while explicitly lowering the batch target.
    snapshot.config.tokens_per_batch = 2 * tokens;
    let smaller_config = snapshot.config.clone();
    let capacity = (smaller_config.documents_per_batch * 16).max(smaller_config.tokens_per_batch / 16);
    assert!(snapshot.pending.len() > capacity, "the restored pool must exercise the shrinking-target edge");
    let serialized = serde_json::to_vec(&snapshot).unwrap();
    let mut restored = Loader::restore(smaller_config.clone(), &ontology, serde_json::from_slice(&serialized).unwrap()).unwrap();
    let mut emitted = first;
    let mut drained_oversized_pool = false;
    let mut resumed_refill = false;
    loop {
        let before = restored.snapshot();
        let batch = restored.next_batch().unwrap();
        let after = restored.snapshot();
        if before.pending.len() >= capacity {
            drained_oversized_pool = true;
            assert_eq!(after.positions, before.positions, "draining must not consume more shard input");
            assert_eq!(after.rng_state, before.rng_state, "draining must not draw new samples");
            assert_eq!(after.next_sequence, before.next_sequence);
            assert_eq!(after.sampled_tokens, before.sampled_tokens);
            assert_eq!(after.pending.len() + batch.len(), before.pending.len(), "keep every saved pending entry");
        }
        resumed_refill |= after.next_sequence > before.next_sequence;
        if batch.is_empty() { break; }
        assert!(batch.iter().map(|example| example.tokenized.len()).sum::<usize>() <= smaller_config.tokens_per_batch);
        emitted.extend(batch);
    }
    assert!(drained_oversized_pool && resumed_refill, "cover both draining and subsequent refill");
    assert_eq!(emitted.len(), records.len(), "no document may be lost or duplicated");
    for (example, expected) in emitted.iter().zip(&records) {
        assert_eq!(&example.record, expected, "preserve complete records and their original draw order");
        assert_eq!(example.tokenized.len(), tokens);
    }
    let final_state = restored.snapshot();
    assert!(final_state.pending.is_empty());
    assert_eq!(final_state.emitted_documents, records.len() as u64);
    assert_eq!(final_state.emitted_tokens, (records.len() * tokens) as u64);
}


#[test]
fn triplet_training_retains_exhaustive_single_mention_documents() {
    let root=FixtureRoot::new();
    let mut config=root.config();
    let records=native_records();
    let ontology=ontology(&records);
    let mut record=records.iter().find(|record|record.source=="redocred").unwrap().clone();
    record.entities.truncate(1);
    record.relations.clear();
    let language=record.language.clone();
    let documents=copies(&record,3,"redocred",&language,"train");
    root.write("redocred",&language,"train",&documents);
    fixture_inventory(&mut config,&documents.iter().map(|record|(record,"training")).collect::<Vec<_>>());
    let mut loader=Loader::new(config,&ontology).unwrap();
    let examples=loader.next_batch().unwrap();
    assert!(!examples.is_empty(),"EMPTY supervision must retain exhaustive documents without entity pairs");
    assert!(examples.iter().all(|example|example.entities.len()==1 && example.candidate_pairs.is_empty() && example.gold.is_empty()));
    assert!(examples.iter().all(|example|example.trusted_facts==Some(Vec::new())));
    assert_eq!(loader.realized_mix().skipped.get("no_annotated_candidates_unknown_not_negative"),None);
}

#[test]
fn canonical_training_indices_preserve_native_raw_gold_and_source_aliases() {
    let root = FixtureRoot::new();
    let config = root.config();
    let record = native_records().into_iter().find(|record| record.source == "redfm").unwrap();
    assert_eq!(record.relations[0].label, "redfm:manufacturer");
    let ontology = OntologyConfig::from_native_labels(vec![
        "NO_RELATION".into(), "redfm:manufacturer".into(), "sredfm:manufacturer".into(),
    ]).unwrap();
    let map = labels(&ontology);
    assert_eq!(map["redfm:manufacturer"], map["sredfm:manufacturer"]);
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let example = prepare_example(record.clone(), &tokenizer, &map, config.max_tokens).unwrap().unwrap();
    assert_eq!(example.record, record);
    assert_eq!(ontology.labels[example.gold[0].label], "wikidata:P176");
    let model_config = diffusion_relation_extractor::RelationExtractorConfig::for_tokenizer(
        diffusion_relation_extractor::TextConfig::new("unused.model".into(), "0".repeat(64), tokenizer.vocab_size()),
        ontology);
    let label = example.gold[0].label;
    assert_eq!(diffusion_relation_extractor::schema_domain::native_label(&model_config, "redfm", label).unwrap(), "redfm:manufacturer");
    assert_eq!(diffusion_relation_extractor::schema_domain::native_label(&model_config, "sredfm", label).unwrap(), "sredfm:manufacturer");
    assert_eq!(example.output_schema, "redfm");
}

fn fixture_inventory(config:&mut LoaderConfig,rows:&[(&Record,&str)]) {
    let path=config.prepared_root.parent().unwrap().join("trusted.json");
    let records=rows.iter().map(|(record,split)|serde_json::json!({
        "record_sha256":record.sha256(),"text_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(record.text.as_bytes())),
        "source":record.source,"language":record.language,"id":record.id,"split":split,
        "facts":record.relations.iter().filter(|fact|fact.label!="NO_RELATION")
            .map(|fact|serde_json::json!([fact.subject,fact.object,fact.label])).collect::<Vec<_>>()
    })).collect::<Vec<_>>();
    let bytes=serde_json::to_vec(&serde_json::json!({"version":1,"inputs":{"fixture":"immutable"},"records":records})).unwrap();
    fs::write(&path,&bytes).unwrap();config.trusted_inventory=Some(path);
    config.trusted_inventory_sha256=Some(dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes)));
}

#[test]
fn trusted_inventory_is_record_scoped_distinct_partitioned_and_not_source_quality() {
    use diffusion_relation_extractor::train::production_data::{TrustedFactInventory,TrustedFactSplit};
    let root=FixtureRoot::new();let mut config=root.config();let native=native_records();let ontology=ontology(&native);
    let mut record=native.iter().find(|record|record.source=="redfm").unwrap().clone();
    record.relations.push(record.relations[0].clone());
    fixture_inventory(&mut config,&[(&record,"training")]);
    let inventory=TrustedFactInventory::load(config.trusted_inventory.as_ref().unwrap(),&ontology).unwrap();
    let tokenizer=SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let mut example=prepare_example(record.clone(),&tokenizer,&labels(&ontology),config.max_tokens).unwrap().unwrap();
    assert!(example.trusted_facts.is_none());
    inventory.apply(&mut example,TrustedFactSplit::Training).unwrap();
    let facts=example.trusted_facts.clone().unwrap();let unique=facts.iter().collect::<BTreeSet<_>>();
    assert_eq!(facts.len(),unique.len());
    inventory.apply(&mut example,TrustedFactSplit::Scoring).unwrap();assert!(example.trusted_facts.is_none());
    record.annotation_quality="known_count".into();
    let mut changed=prepare_example(record,&tokenizer,&labels(&ontology),config.max_tokens).unwrap().unwrap();
    inventory.apply(&mut changed,TrustedFactSplit::Training).unwrap();assert!(changed.trusted_facts.is_none());
    let mut unlisted=prepare_example(native.iter().find(|record|record.source=="redocred").unwrap().clone(),
        &tokenizer,&labels(&ontology),config.max_tokens).unwrap().unwrap();
    inventory.apply(&mut unlisted,TrustedFactSplit::Training).unwrap();assert!(unlisted.trusted_facts.is_none());
}

#[test]
fn trusted_inventory_original_float_bytes_join_to_rust_identity_and_reject_tampering() {
    use diffusion_relation_extractor::train::production_data::{TrustedFactInventory,TrustedFactSplit};
    let root=FixtureRoot::new();let mut config=root.config();let native=native_records();let ontology=ontology(&native);
    let mut record=native.iter().find(|record|record.source=="redfm").unwrap().clone();
    record.relations[0].metadata=serde_json::json!({"confidence":1.0});
    let canonical=serde_json::to_string(&record).unwrap();
    let raw=canonical.replace("\"confidence\":1.0","\"confidence\":1e0");
    assert_ne!(raw,canonical);
    let raw_hash=dre_text::source::sha256_hex(&dre_text::source::sha256(raw.as_bytes()));
    assert_ne!(raw_hash,record.sha256(),"raw audit hash and canonical Rust record hash are different identities");
    fixture_inventory(&mut config,&[(&record,"training")]);
    let path=config.trusted_inventory.as_ref().unwrap();
    let mut manifest:Value=serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    manifest["records"][0]["record_sha256"]=serde_json::json!(raw_hash);
    manifest["records"][0]["record_json"]=serde_json::json!(raw);
    fs::write(path,serde_json::to_vec(&manifest).unwrap()).unwrap();
    let inventory=TrustedFactInventory::load(path,&ontology).unwrap();
    let tokenizer=SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let mut example=prepare_example(record,&tokenizer,&labels(&ontology),config.max_tokens).unwrap().unwrap();
    inventory.apply(&mut example,TrustedFactSplit::Training).unwrap();assert!(example.trusted_facts.is_some());
    manifest["records"][0]["record_json"]=serde_json::json!(canonical);
    fs::write(path,serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert!(TrustedFactInventory::load(path,&ontology).is_err(),"wrong original bytes cannot acquire trust");
}

#[test]
fn common_filtered_continuation_preserves_both_arms_order_tokens_occurrences_and_resume_position() {
    let root=FixtureRoot::new();let mut config=root.config();let native=native_records();let ontology=ontology(&native);
    let source=native.iter().find(|record|record.source=="redfm").unwrap();
    let mut documents=copies(source,4,"redfm",&source.language,"train");
    for (index,record) in documents.iter_mut().enumerate(){record.text.push_str(&" ".repeat(index));}
    root.write("redfm",&source.language,"train",&documents);
    config.documents_per_batch=1;
    let baseline=Loader::new(config.clone(),&ontology).unwrap().snapshot();
    fixture_inventory(&mut config,&[(&documents[0],"scoring"),(&documents[1],"training")]);
    let mut common=baseline.clone();common.config=config.clone();
    common.trusted_inventory_sha256=config.trusted_inventory_sha256.clone();
    assert_eq!(baseline.positions,common.positions);assert_eq!(baseline.rng_state,common.rng_state);
    let mut control=Loader::restore(config.clone(),&ontology,common.clone()).unwrap();
    let mut treatment=Loader::restore(config,&ontology,common).unwrap();
    for _ in 0..3 {
        let left=control.next_batch().unwrap();let right=treatment.next_batch().unwrap();
        assert_eq!(left.iter().map(|example|example.record.sha256()).collect::<Vec<_>>(),
            right.iter().map(|example|example.record.sha256()).collect::<Vec<_>>());
        assert!(left.iter().all(|example|example.record.id!=documents[0].id),"first raw candidate is excluded in both arms");
        assert_eq!(left.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>(),
            right.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>());
        let (left,right)=(control.snapshot(),treatment.snapshot());
        assert_eq!(left.pending,right.pending);assert_eq!(left.next_sequence,right.next_sequence);
        assert_eq!(left.sampled_tokens,right.sampled_tokens);assert_eq!(left.positions,right.positions);
    }
    assert!(control.realized_mix().excluded_scoring_records.contains_key(&documents[0].sha256()));
}

#[test]
fn trusted_inventory_rejects_duplicate_hashes_fit_scoring_text_overlap_and_wrong_pin() {
    use diffusion_relation_extractor::train::production_data::TrustedFactInventory;
    let root=FixtureRoot::new();let mut config=root.config();let native=native_records();let ontology=ontology(&native);
    let record=native.iter().find(|record|record.source=="redfm").unwrap();
    fixture_inventory(&mut config,&[(record,"training"),(record,"training")]);
    assert!(TrustedFactInventory::load(config.trusted_inventory.as_ref().unwrap(),&ontology).is_err());
    let mut alias=record.clone();alias.id.push_str("-alias");
    fixture_inventory(&mut config,&[(record,"training"),(&alias,"scoring")]);
    assert!(TrustedFactInventory::load(config.trusted_inventory.as_ref().unwrap(),&ontology).is_err());
    fixture_inventory(&mut config,&[(record,"training")]);config.trusted_inventory_sha256=Some("0".repeat(64));
    root.write("redfm",&record.language,"train",&[record.clone()]);
    assert!(Loader::new(config,&ontology).is_err());
}
