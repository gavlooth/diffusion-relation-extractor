//! CPU-only real publisher-fixture tests: no model tensors or GPU initialization.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use super::{common, resume};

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
            warm_start_tokens: 500_000_000, phase1_consolidation_tokens: 100_000_000, phase2_consolidation_tokens: 100_000_000,
            train_indefinitely: false,
            allocation_recovery: None,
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
    use dre_core::DocumentLayout;
    use dre_relations::{Candidates, DocumentEntities, Entity, RelationTargets, SlotPlan};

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

    // Exercise the downstream host constructor that rejected repeated mapped annotations.
    let assert_targets = |example: &ProductionExample| {
        let layout = DocumentLayout::one_document_per_row(&[example.tokenized.len()], example.tokenized.len());
        let documents = [vec![DocumentEntities {
            entities: example.entities.iter().cloned().map(Entity::provided).collect(),
        }]];
        let plan = SlotPlan::new(&layout, &documents, &Candidates::Supplied(vec![vec![example.candidate_pairs.clone()]])).unwrap();
        let targets = RelationTargets::new(&plan, &example.gold, ontology.labels.len(), map["NO_RELATION"], 0.1)
            .expect("token aliases must not produce GoldPairRepeated");
        assert_eq!(targets.labels(0), &[map["klue:composed"], map["klue:other"]]);
        assert_eq!(targets.evidence_spans(0), &[(composed.start, composed.end - 1), (other.start, other.end - 1)]);
    };
    assert_targets(&example);

    // Old checkpoints store pending source positions, not mapped GoldRelation values.
    // Restore must reread the unchanged raw evidence and regenerate deduplicated targets.
    let records = copies(&record, 3, "klue", &record.language, "train");
    root.write("klue", &record.language, "train", &records);
    let mut loader_config = config;
    loader_config.documents_per_batch = 1;
    loader_config.phase2_consolidation_tokens = 3 * example.tokenized.len() as u64;
    let mut loader = Loader::new(loader_config.clone(), &ontology).unwrap();
    assert_eq!(loader.next_batch(2).unwrap()[0].record, records[0]);
    let snapshot = loader.snapshot();
    assert_eq!(snapshot.pending.len(), 2, "restore must exercise cached source references");
    let serialized = serde_json::to_vec(&snapshot).unwrap();
    drop(loader);
    let mut restored = Loader::restore(loader_config, &ontology, serde_json::from_slice(&serialized).unwrap()).unwrap();
    for expected in &records[1..] {
        let batch = restored.next_batch(2).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(&batch[0].record, expected, "pending restore must preserve every original raw evidence span");
        assert_eq!(batch[0].gold, example.gold, "pending gold must be regenerated through prepare_example");
        assert_targets(&batch[0]);
    }
    assert!(restored.next_batch(2).unwrap().is_empty());
}

#[test]
fn source_semantics_keep_unknown_pairs_unknown_and_exhaustive_pairs_negative() {
    let root = FixtureRoot::new(); let config = root.config();
    let records = native_records(); let ontology = ontology(&records); let map = labels(&ontology);
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let model_config=diffusion_relation_extractor::RelationExtractorConfig::for_tokenizer(
        diffusion_relation_extractor::TextConfig::new("unused.model".into(),"0".repeat(64),tokenizer.vocab_size()),ontology.clone());
    for record in &records {
        let example = prepare_example(record.clone(), &tokenizer, &map, config.max_tokens).unwrap().unwrap();
        let domain=diffusion_relation_extractor::schema_domain::example_domain(&model_config,&example).unwrap();
        assert_eq!(domain.id(),record.source);
        assert!(example.gold.iter().all(|gold|domain.contains(gold.label)));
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
    let targets = [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)];
    for (source, _) in targets {
        root.write(source, "ar", "train", &copies(&base, 600, source, "ar", "train"));
    }
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let batch = loader.next_batch(2).unwrap();
    let total: usize = batch.iter().map(|example| example.tokenized.len()).sum();
    for (source, target) in targets {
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
    let root = FixtureRoot::new();
    let mut serialized = serde_json::to_value(root.config()).unwrap();
    serialized.as_object_mut().unwrap().remove("train_indefinitely");
    let mut config: LoaderConfig = serde_json::from_value(serialized).unwrap();
    config.documents_per_batch = 100;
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
fn indefinite_phase2_repeats_every_source_and_restores_weighted_draws_past_old_limits() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.train_indefinitely = true;
    config.documents_per_batch = 5;
    config.phase2_consolidation_tokens = 0;
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    for (source, _) in [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)] {
        root.write(source, "ar", "train", &copies(&base, 1, source, "ar", "train"));
    }
    root.write("sredfm", "de", "train", &copies(&base, 3, "sredfm", "de", "train"));
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    loader.next_batch(2).unwrap();
    let saved = loader.snapshot();
    assert!(!saved.pending.is_empty());
    let saved: LoaderState = serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
    let mut restored = Loader::restore(config, &ontology, saved).unwrap();
    for _ in 0..119 {
        let expected = loader.next_batch(2).unwrap();
        assert_eq!(expected.len(), 5);
        assert_eq!(signature(expected), signature(restored.next_batch(2).unwrap()));
        assert_eq!(loader.snapshot(), restored.snapshot());
    }
    let state = loader.snapshot();
    assert_eq!(state.emitted_documents, 600);
    assert!(state.stage_tokens > state.config.phase2_consolidation_tokens);
    assert!(state.positions.iter().all(|position| position.completed_passes > 20 && !position.exhausted));
    for (source, target) in [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)] {
        let actual: u64 = state.realized.strata.iter().filter(|(key, _)| key.starts_with(&format!("2/2/{source}/"))).map(|(_, count)| count.documents).sum();
        assert!((actual as f64 / 600.0 - target).abs() < 0.02, "{source}: {actual}");
    }
    let ar = state.realized.strata["2/2/sredfm/ar"].documents as f64;
    let de = state.realized.strata["2/2/sredfm/de"].documents as f64;
    assert!((de / (ar + de) - 3.0_f64.powf(0.3) / (1.0 + 3.0_f64.powf(0.3))).abs() < 0.02);
}

#[test]
fn explicit_indefinite_conversion_revives_legacy_exhaustion_without_resetting_progress() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.documents_per_batch = 2;
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    for source in ["sredfm", "webred"] {
        root.write(source, "ar", "train", &copies(&base, 1, source, "ar", "train"));
    }
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    while !loader.next_batch(2).unwrap().is_empty() {}
    let mut legacy = serde_json::to_value(loader.snapshot()).unwrap();
    for position in legacy["positions"].as_array_mut().unwrap() {
        position.as_object_mut().unwrap().remove("pass_had_usable_data");
        position.as_object_mut().unwrap().remove("pass_complete");
    }
    let old: LoaderState = serde_json::from_value(legacy).unwrap();
    assert!(old.positions.iter().all(|position| position.exhausted));
    assert_eq!(old.emitted_documents, 21);
    let mut converted = old.clone();
    converted.continue_indefinitely().unwrap();
    let mut expected = old.clone();
    expected.config.train_indefinitely = true;
    for position in &mut expected.positions {
        position.exhausted = false;
        position.pass_complete = true;
    }
    assert_eq!(converted, expected, "only the policy and finite exhaustion markers may change");
    converted.continue_indefinitely().unwrap();
    assert_eq!(converted, expected, "ordinary indefinite resume must not recapture or reset state");
    drop(loader);
    config.train_indefinitely = true;
    let mut restored = Loader::restore(config, &ontology, converted).unwrap();
    let batch = restored.next_batch(2).unwrap();
    assert_eq!(batch.len(), 2);
    let state = restored.snapshot();
    assert_eq!(state.phase, 2);
    assert_eq!(state.stage, 2);
    assert_eq!(state.phase_documents, old.phase_documents + state.next_sequence - old.next_sequence);
    assert_eq!(state.emitted_documents, old.emitted_documents + 2);
    assert!(state.positions.iter().all(|position| position.documents >= old.positions[position.shard_index].documents));
    for position in &state.positions {
        assert_eq!(position.completed_passes as u64, position.documents - u64::from(position.line_offset > 0 && !position.pass_complete),
            "resuming an already-accounted finite EOF must not count that pass twice");
    }
}

#[test]
fn legacy_partial_pass_conversion_preserves_usable_prefix_and_current_cursor() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.documents_per_batch = 1;
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    let tokens = fixture_tokens(&config, &base);
    let mut records = copies(&base, 2, "webred", "en", "train");
    records[1].relations.clear();
    root.write("webred", "en", "train", &records);
    config.phase2_consolidation_tokens = tokens;
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    assert_eq!(loader.next_batch(2).unwrap()[0].record, records[0]);
    let mut legacy = serde_json::to_value(loader.snapshot()).unwrap();
    legacy["positions"][0].as_object_mut().unwrap().remove("pass_had_usable_data");
    legacy["positions"][0].as_object_mut().unwrap().remove("pass_complete");
    let mut saved: LoaderState = serde_json::from_value(legacy).unwrap();
    let old = saved.clone();
    assert_eq!(saved.positions[0].line_offset, 1);
    assert!(saved.pending.is_empty());
    saved.continue_indefinitely().unwrap();
    assert_eq!(saved.positions, old.positions);
    drop(loader);
    config.train_indefinitely = true;
    let mut restored = Loader::restore(config, &ontology, saved).unwrap();
    assert_eq!(restored.snapshot().positions, old.positions);
    for _ in 0..25 {
        assert_eq!(restored.next_batch(2).unwrap()[0].record, records[0]);
    }
    assert!(restored.snapshot().positions[0].completed_passes > 20);
    assert!(!restored.snapshot().positions[0].exhausted);
}

#[test]
fn indefinite_policy_keeps_phase1_warm_start_and_consolidation_finite() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.train_indefinitely = true;
    config.documents_per_batch = 2;
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base);
    root.write("sredfm", "ar", "train", &copies(&base, 4, "sredfm", "ar", "train"));
    config.warm_start_tokens = tokens;
    config.phase1_consolidation_tokens = tokens;
    config.phase2_consolidation_tokens = tokens;
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let mut phase1_documents = 0;
    loop {
        let batch = loader.next_batch(1).unwrap();
        if batch.is_empty() { break; }
        phase1_documents += batch.len();
    }
    assert_eq!(phase1_documents, 2);
    let old = loader.snapshot();
    assert_eq!(old.realized.strata["1/1/sredfm/ar"].documents, 1);
    assert_eq!(old.realized.strata["1/2/sredfm/ar"].documents, 1);
    let mut wrong_phase = old.clone();
    assert!(wrong_phase.continue_indefinitely().is_err());
    assert_eq!(wrong_phase, old);
    assert_eq!(loader.next_batch(2).unwrap().len(), 2);
    assert!(loader.snapshot().phase_tokens > tokens);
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
        let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
        if mode == "empty" {
            let error = Loader::new(config, &ontology).err().expect("empty inventory must fail without starting a producer");
            assert!(error.contains("no usable phase-2 training data"), "{mode}: {error}");
            continue;
        }
        let mut loader = Loader::new(config, &ontology).unwrap();
        let error = loader.next_batch(2).unwrap_err();
        assert!(error.contains("no usable phase-2 training data"), "{mode}: {error}");
        assert_eq!(loader.next_batch(2).unwrap_err(), error);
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
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    assert_eq!(loader.next_batch(2).unwrap()[0].record.source, "webred");
    let mut saved = loader.snapshot();
    let excluded = saved.shards.iter().position(|shard| shard.source == "klue").unwrap();
    assert!(saved.positions[excluded].exhausted);
    assert_eq!(saved.positions[excluded].completed_passes, 1);
    assert_eq!(saved.realized.skipped["no_annotated_candidates_unknown_not_negative"], 2);
    let unchanged = saved.clone();
    saved.continue_indefinitely().unwrap();
    assert_eq!(saved, unchanged, "ordinary resume must not revive unusable full passes");
    let mut restored = Loader::restore(config, &ontology, saved).unwrap();
    for _ in 0..25 {
        assert_eq!(signature(loader.next_batch(2).unwrap()), signature(restored.next_batch(2).unwrap()));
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
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let tokenizer = SentencePieceTokenizer::load(&config.tokenizer_config).unwrap().0;
    let example = prepare_example(records[0].clone(), &tokenizer, &labels(&ontology), config.max_tokens).unwrap().unwrap();
    let mut recovery = RecoveryJournal::default();
    recovery.skipped_documents.insert(document_identity(&example), "fixture: isolated document allocation refusal".into());
    fs::write(config.allocation_recovery.as_ref().unwrap(), serde_json::to_vec(&recovery).unwrap()).unwrap();
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let delivered = loader.next_batch(2).unwrap();
    assert_eq!(delivered.len(), 20);
    assert!(delivered.iter().all(|item| item.record.id == records[1].id));
    assert!(loader.next_batch(2).unwrap().is_empty());
    let state = loader.snapshot();
    assert_eq!(state.realized.skipped["allocator_refusal_single_document"], 20);
    assert_eq!(state.emitted_documents, 20);
    assert_eq!(state.phase_documents, 20);
    assert_eq!(state.stage_documents, 20);
    assert_eq!(state.positions[0].documents, 20);
    assert_eq!(fixed_validation(&config, &ontology, 1).unwrap().examples.len(), 1);
}

#[test]
fn allocation_recovery_restores_pending_accounting_and_preserves_full_batch_coverage() {
    use diffusion_relation_extractor::train::production_recovery::{RecoveryJournal, BatchRecovery, document_identity, constrain_plans};
    use diffusion_relation_extractor::train::production_packing::{MicrobatchLimits, plan_microbatches};
    let root = FixtureRoot::new();
    let mut config = root.config();
    config.documents_per_batch = 3;
    config.allocation_recovery = Some(root.0.join("allocation-recovery.json"));
    let base = native_records().into_iter().find(|record| record.source == "webred").unwrap();
    let records = copies(&base, 12, "webred", "en", "train");
    root.write("webred", "en", "train", &records);
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let first = loader.next_batch(2).unwrap();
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
    assert_eq!(restored.snapshot().phase_documents, state.phase_documents - pending_count);
    assert_eq!(restored.snapshot().stage_documents, state.stage_documents - pending_count);
    assert_eq!(restored.snapshot().positions[0].documents, state.positions[0].documents - pending_count);
    assert_eq!(restored.realized_mix().skipped["allocator_refusal_single_document"], pending_count);
    let examples = restored.next_batch(2).unwrap();
    assert!(examples.iter().all(|example| example.record.id != record.id));
    let limits = MicrobatchLimits {row_tokens:512,row_slots:2048,max_padded_tokens:8192,max_padded_slots:8192,length_bucket:32,max_document_tokens:8192};
    let lengths: Vec<_> = first.iter().map(|example| example.tokenized.len()).collect();
    let candidates: Vec<_> = first.iter().map(|example| example.candidate_pairs.len()).collect();
    let plans = plan_microbatches(&lengths, &candidates, &limits).unwrap();
    let split = constrain_plans(plans, &first, &limits, Some(&BatchRecovery {step:7,max_documents:1,reason:"fixture".into()}),None,
        |index|first[index].candidate_pairs.len(),plan_microbatches).unwrap();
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

#[test]
fn token_batches_fill_whole_documents_ignore_document_count_and_resume_exactly() {
    let root = FixtureRoot::new();
    let mut config = root.config();
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&config, &base);
    config.documents_per_batch = 2;
    config.tokens_per_batch = (5 * tokens + tokens / 2) as usize;
    config.phase2_consolidation_tokens = 23 * tokens;
    root.write("sredfm", "ar", "train", &copies(&base, 40, "sredfm", "ar", "train"));
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config.clone(), &ontology).unwrap();
    let first = loader.next_batch(2).unwrap();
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
        let batch = loader.next_batch(2).unwrap();
        assert_eq!(signature(batch.clone()),signature(restored.next_batch(2).unwrap()));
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
    config.phase2_consolidation_tokens = (records.len() * tokens) as u64;
    root.write("sredfm", "ar", "train", &records);
    let ontology = OntologyConfig::new(Loader::discover(&config).unwrap(), "NO_RELATION".into());
    let mut loader = Loader::new(config, &ontology).unwrap();
    let first = loader.next_batch(2).unwrap();
    assert_eq!(first.len(), 16);
    let mut snapshot = loader.snapshot();
    drop(loader);
    assert_eq!(snapshot.next_sequence as usize, old_capacity, "leave unread records beyond the saved pool");

    // apply_phase2_restart preserves pending entries while replacing this field.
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
        let batch = restored.next_batch(2).unwrap();
        let after = restored.snapshot();
        if before.pending.len() >= capacity {
            drained_oversized_pool = true;
            assert_eq!(after.positions, before.positions, "draining must not consume more shard input");
            assert_eq!(after.rng_state, before.rng_state, "draining must not draw new samples");
            assert_eq!(after.next_sequence, before.next_sequence);
            assert_eq!(after.phase_tokens, before.phase_tokens);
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
fn exp004_phase2_reschedule_preserves_history_and_resets_same_mode_champion() {
    use diffusion_relation_extractor::{RelationExtractorConfig,TextConfig,TokenizerFiles};
    use diffusion_relation_extractor::train::production_checkpoint::ResumeState;
    use diffusion_relation_extractor::train::production_loop::{ProductionOptions,Phase2Restart,apply_phase2_restart};
    let root = FixtureRoot::new();
    let mut loader_config = root.config();
    loader_config.max_tokens = 4096;
    loader_config.warm_start_tokens = 0;
    let base = native_records().into_iter().find(|record| record.source == "sredfm" && !record.relations.is_empty()).unwrap();
    let tokens = fixture_tokens(&loader_config,&base);
    loader_config.phase1_consolidation_tokens = 4 * tokens;
    root.write("sredfm","ar","train",&copies(&base,40,"sredfm","ar","train"));
    let ontology = OntologyConfig::new(Loader::discover(&loader_config).unwrap(),"NO_RELATION".into());
    let (files, tokenizer) = TokenizerFiles::read(&loader_config.tokenizer_config).unwrap();
    let config = RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),ontology.clone());
    let mut loader = Loader::new(loader_config.clone(),&ontology).unwrap();
    let mut state = ResumeState {
        next_step:1491,total_steps:4248,phase1_steps:1489,
        elapsed_seconds:123.0,consumed_tokens:77,rng_seed:loader_config.seed,batch_documents:loader_config.documents_per_batch,
        baseline_best_f1:Some(0.4),
        selection_mode:diffusion_relation_extractor::extract::ExtractionMode::ProvidedEntities,latest_f1:Some(0.3),
        loader:serde_json::to_value(loader.snapshot()).unwrap(),
        validation_identity:"unchanged".into(),
        ..resume::resume_state()
    };
    let options = ProductionOptions {
        prepared_root:loader_config.prepared_root.clone(),checked_root:loader_config.checked_root.clone(),
        tokenizer:loader_config.tokenizer_config.clone(),batch_documents:loader_config.documents_per_batch,
        workers:loader_config.workers,seed:loader_config.seed,warm_start_tokens:loader_config.warm_start_tokens,
        phase1_consolidation_tokens:loader_config.phase1_consolidation_tokens,
        phase2_consolidation_tokens:loader_config.phase2_consolidation_tokens,batch_tokens:32768,phase1_steps:1489,
        slot_chunk:2048,max_padded_slots:16384,
        phase2_restart:Some(Phase2Restart {checkpoint:root.0.join("latest"),reason:"new token batching".into(),remaining_tokens:42_760_000,trial_steps:None}),
        ..Default::default()
    };
    let old_options = serde_json::json!({"batch_documents":7,"steps":4248});
    assert!(apply_phase2_restart(&mut state,&config,&options,old_options.clone()).is_err(),"estimated phase boundary cannot skip consolidation");
    while !loader.next_batch(1).unwrap().is_empty() {}
    state.loader = serde_json::to_value(loader.snapshot()).unwrap();
    let old_loader = loader.snapshot();
    let pre_restart = state.clone();
    apply_phase2_restart(&mut state,&config,&options,old_options.clone()).unwrap();
    assert_eq!(state.next_step,1491);
    assert_eq!(state.phase1_steps,1489);
    assert_eq!(state.phase1_finished_at,Some(1491));
    assert_eq!(state.consumed_tokens,77);
    assert_eq!(state.elapsed_seconds,123.0);
    assert_eq!(state.baseline_best_f1,Some(0.4));
    assert_eq!(state.total_steps,1491 + 42_760_000usize.div_ceil(32768));
    assert_eq!(state.schedule_changes[0].old_options,old_options);
    assert_eq!(state.schedule_changes[0].new_options,serde_json::to_value(&options).unwrap());
    assert_eq!(state.schedule_changes[0].new_options["slot_chunk"],2048);
    assert_eq!(state.packing.max_padded_slots,16384);
    let new_loader: LoaderState = serde_json::from_value(state.loader.clone()).unwrap();
    assert_eq!(new_loader.positions,old_loader.positions);
    assert_eq!(new_loader.realized,old_loader.realized);
    assert_eq!(new_loader.rng_state,old_loader.rng_state);
    assert_eq!(new_loader.config.tokens_per_batch,32768);
    assert_eq!(new_loader.config.phase2_consolidation_tokens,42_760_000);
    let start_lr = config.train.optimizer.learning_rate_at(1491,4248);
    assert_eq!(state.learning_rate(&config.train.optimizer,1491),start_lr);
    assert!((state.learning_rate(&config.train.optimizer,state.total_steps)
        - config.train.optimizer.learning_rate * config.train.optimizer.final_learning_rate_fraction).abs() < 1e-15);
    let restored: ResumeState = serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
    assert_eq!(restored.learning_rate(&config.train.optimizer,1492),state.learning_rate(&config.train.optimizer,1492));
    // A few committed phase-2 updates are retained, not replayed or silently discarded.
    let batch = loader.next_batch(2).unwrap();
    let delivered: u64 = batch.iter().map(|example|example.tokenized.len() as u64).sum();
    let phase2_loader = loader.snapshot();
    // An objective experiment starts separately, preserving optimizer/RNG/data history while
    // resetting the deployment champion so a different primary mode cannot inherit an old score.
    let source=root.0.join("copied-source/latest");
    std::fs::create_dir_all(&source).unwrap();
    let mut experiment=options.clone();
    experiment.output=root.0.join("runs/exp/source-queries");
    experiment.phase2_restart=None;
    experiment.experiment_start=Some(Phase2Restart {checkpoint:source.clone(),reason:"source query objective".into(),
        remaining_tokens:2_000_000,trial_steps:None});
    experiment.encoder_learning_rate=1e-5;
    experiment.selection_mode=diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities;
    let mut experiment_state=pre_restart.clone();
    experiment_state.best_f1=Some(0.2404);
    experiment_state.latest_f1=Some(0.2404);
    experiment_state.selection_mode=diffusion_relation_extractor::extract::ExtractionMode::ProposedEntities;
    experiment_state.selection_phase=Some(2);
    apply_phase2_restart(&mut experiment_state,&config,&experiment,serde_json::to_value(&options).unwrap()).unwrap();
    assert_eq!(experiment_state.next_step,pre_restart.next_step);
    assert_eq!(experiment_state.consumed_tokens,pre_restart.consumed_tokens);
    assert_eq!(experiment_state.rng_seed,pre_restart.rng_seed);
    assert_eq!(experiment_state.best_f1,None);
    assert_eq!(experiment_state.latest_f1,None);
    assert_eq!(experiment_state.selection_phase,None);
    assert_eq!(experiment_state.selection_mode,experiment.selection_mode);
    assert_eq!(experiment_state.schedule_changes.last().unwrap().new_options["encoder_learning_rate"],1e-5);
    assert!(experiment_state.record_selection(2,0.0),"the first new-architecture validation must select best even at zero");
    let mut production=experiment.clone();
    production.output=root.0.join("runs/prod/e2e-new");
    production.experiment_learning_rate_restart=Some(
        diffusion_relation_extractor::train::production_loop::LearningRateRestart {
            peak_learning_rate:config.train.optimizer.learning_rate,warmup_tokens:20_000,
        });
    let mut reset=pre_restart.clone();
    apply_phase2_restart(&mut reset,&config,&production,serde_json::to_value(&options).unwrap()).unwrap();
    let change=reset.schedule_changes.last().unwrap();
    assert_eq!(change.token_learning_rate.as_ref().unwrap().start_consumed_tokens,pre_restart.consumed_tokens);
    assert_eq!(change.new_options["experiment_learning_rate_restart"]["warmup_tokens"],20_000);
    assert_eq!(reset.learning_rate(&config.train.optimizer,reset.next_step),start_lr);
    reset.consumed_tokens+=20_000;
    assert!((reset.learning_rate(&config.train.optimizer,reset.next_step)-config.train.optimizer.learning_rate).abs()<1e-15);
    reset.consumed_tokens=pre_restart.consumed_tokens+2_000_000;
    assert!((reset.learning_rate(&config.train.optimizer,reset.next_step)
        -config.train.optimizer.learning_rate*config.train.optimizer.final_learning_rate_fraction).abs()<1e-15);
    let mut unsafe_experiment=experiment.clone();
    unsafe_experiment.output=root.0.join("runs/prod");
    assert!(apply_phase2_restart(&mut pre_restart.clone(),&config,&unsafe_experiment,Value::Null).is_err());
    unsafe_experiment.output=source.parent().unwrap().to_owned();
    assert!(apply_phase2_restart(&mut pre_restart.clone(),&config,&unsafe_experiment,Value::Null).is_err());
    let mut entered = pre_restart;
    entered.phase1_finished_at = Some(1491);
    entered.next_step = 1492;
    entered.loader = serde_json::to_value(&phase2_loader).unwrap();
    apply_phase2_restart(&mut entered,&config,&options,old_options).unwrap();
    assert_eq!(entered.phase1_finished_at,Some(1491));
    assert_eq!(entered.schedule_changes[0].step,1492);
    let after: LoaderState = serde_json::from_value(entered.loader).unwrap();
    assert_eq!(after.pending,phase2_loader.pending);
    assert_eq!(after.positions,phase2_loader.positions);
    assert_eq!(after.config.phase2_consolidation_tokens,42_760_000 + delivered);
    let effective_target=after.config.phase2_consolidation_tokens;
    let exact=Loader::restore(after.config.clone(),&ontology,after.clone()).unwrap();
    let saved=exact.snapshot();
    assert_eq!(saved.config.phase2_consolidation_tokens,effective_target);
    assert_eq!(saved.pending,after.pending);
    assert_eq!(saved.positions,after.positions);
    assert_eq!(saved.rng_state,after.rng_state);
    let exact_again=Loader::restore(saved.config.clone(),&ontology,saved).unwrap();
    assert_eq!(exact_again.snapshot().config.phase2_consolidation_tokens,effective_target,
        "ordinary resume must not reset or add the recorded token budget again");
}

#[test]
fn exp004_phase2_retains_exhaustive_single_mention_documents() {
    let root=FixtureRoot::new();
    let records=native_records();
    let ontology=ontology(&records);
    let mut record=records.iter().find(|record|record.source=="redocred").unwrap().clone();
    record.entities.truncate(1);
    record.relations.clear();
    let language=record.language.clone();
    root.write("redocred",&language,"train",&copies(&record,3,"redocred",&language,"train"));
    let mut loader=Loader::new(root.config(),&ontology).unwrap();
    let examples=loader.next_batch(2).unwrap();
    assert!(!examples.is_empty(),"all-mention supervision must retain exhaustive documents without entity pairs");
    assert!(examples.iter().all(|example|example.entities.len()==1 && example.candidate_pairs.is_empty() && example.gold.is_empty()));
    assert_eq!(loader.realized_mix().skipped.get("no_annotated_candidates_unknown_not_negative"),None);
}
