//! Deterministic multilingual source fixtures exercise the current physical packing planner.
//! No sampler or synthetic training driver participates in these assertions.

use std::collections::{BTreeMap, BTreeSet};
use super::document_fixtures::{SYNTHETIC_SOURCE, generate_corpus};
use diffusion_relation_extractor::{OntologyConfig, fixture_tokenizer_config};
use diffusion_relation_extractor::text::tokens_to_raw;
use diffusion_relation_extractor::train::batch::{BatchInputs, DocumentInput};
use diffusion_relation_extractor::train::production_packing::{MicrobatchLimits, plan_microbatches, plan_query_microbatches};
use diffusion_relation_extractor::train::sequence_length::padded_length;
use dre_text::SentencePieceTokenizer;

#[test]
fn multilingual_source_grounding_and_explicit_ratings_cpu() {
    let (tokenizer, _) = SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
    let ontology = OntologyConfig::synthetic();
    let corpus = generate_corpus("grounding", 5, 96, 128, &tokenizer, &ontology).unwrap();
    let again = generate_corpus("grounding", 5, 96, 128, &tokenizer, &ontology).unwrap();
    let mut labels = BTreeMap::new();
    let mut languages = BTreeSet::new();
    for (example, repeated) in corpus.iter().zip(&again) {
        assert_eq!(example.document.text, repeated.document.text, "seeded source generation");
        assert_eq!(example.tokenized.ids(), repeated.tokenized.ids(), "seeded tokenization");
        languages.insert(example.language());
        assert!(example.tokens() <= 128 && example.entities.len() >= 2);
        for (entity, spans) in example.document.entities.iter().zip(&example.entities) {
            for (raw, tokens) in entity.mentions.iter().zip(spans) {
                let back = tokens_to_raw(example.tokenized.tokens(), *tokens);
                assert!(back.start() <= raw.start() && back.end() >= raw.end());
                assert!(example.document.text.get(back.start()..back.end()).is_some(), "UTF-8 source span");
            }
        }
        let production = example.production_example("grounding", &ontology);
        assert_eq!(production.record.source, SYNTHETIC_SOURCE, "fixtures never borrow released-corpus annotation rules");
        assert_eq!(production.record.text, example.document.text);
        assert_eq!(production.entities, example.entities);
        assert_eq!(production.tokenized.ids(), example.tokenized.ids());
        let pairs: BTreeSet<_> = production.candidate_pairs.iter().copied().collect();
        assert_eq!(pairs.len(), example.candidate_count());
        assert_eq!(pairs.len(), production.candidate_pairs.len(), "no duplicate ordered pairs");
        assert_eq!(production.record.relations.len(), pairs.len(), "every candidate explicitly rated");
        assert_eq!(production.gold.len(), pairs.len());
        for ((record, &(subject, object)), gold) in production.record.relations.iter()
            .zip(&production.candidate_pairs).zip(&production.gold) {
            assert!(subject != object && subject < example.entities.len() && object < example.entities.len());
            assert_eq!((record.subject, record.object), (subject, object));
            assert_eq!((gold.row, gold.document, gold.subject, gold.object), (0, 0, subject, object));
            assert_eq!(ontology.labels[gold.label], record.label);
            match example.document.relations.iter().find(|relation| (relation.subject, relation.object) == (subject, object)) {
                Some(relation) => {
                    *labels.entry(relation.label.clone()).or_insert(0usize) += 1;
                    assert_eq!(record.label, relation.label);
                    assert_eq!(record.evidence.len(), 1);
                    let evidence = &record.evidence[0];
                    assert_eq!((evidence.start, evidence.end), (relation.evidence.start(), relation.evidence.end()));
                    assert_eq!(production.record.text.get(evidence.start..evidence.end), Some(evidence.text.as_str()));
                    assert!(gold.evidence.is_some());
                }
                None => {
                    assert_eq!(gold.label, ontology.no_relation_index().unwrap());
                    assert!(gold.evidence.is_none() && record.evidence.is_empty());
                    assert!(record.evidence_granularity.is_none());
                }
            }
        }
        for entity in &production.record.entities {
            for mention in &entity.mentions {
                assert_eq!(production.record.text.get(mention.start..mention.end), Some(mention.text.as_str()));
            }
        }
    }
    assert_eq!(labels.keys().map(String::as_str).collect::<BTreeSet<_>>(),
        BTreeSet::from(["FOUNDED", "BORN_IN", "WORKS_FOR", "LOCATED_IN"]));
    assert_eq!(languages.len(), 6, "all source scripts exercise grounding");
}

#[test]
fn current_packing_preserves_sources_pairs_and_document_boundaries_cpu() {
    let (tokenizer, _) = SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
    let ontology = OntologyConfig::synthetic();
    let examples = generate_corpus("packing", 11, 32, 128, &tokenizer, &ontology).unwrap();
    let lengths: Vec<_> = examples.iter().map(|example| example.tokens()).collect();
    let candidates: Vec<_> = examples.iter().map(|example| example.candidate_count()).collect();
    let limits = MicrobatchLimits {row_tokens:256,row_slots:512,max_padded_tokens:2048,
        max_padded_slots:4096,length_bucket:32,max_document_tokens:256};
    let device = burn::prelude::Device::ndarray();
    for plans in [plan_microbatches(&lengths, &candidates, &limits).unwrap(),
        plan_query_microbatches(&lengths, &candidates, &limits).unwrap()] {
        let mut seen = Vec::new();
        let mut shared_row = false;
        for plan in plans {
            let rows: Vec<Vec<DocumentInput<'_>>> = plan.placement.iter().map(|row| row.iter().map(|&index| {
                seen.push(index);
                DocumentInput {ids:examples[index].tokenized.ids(),entities:&examples[index].entities}
            }).collect()).collect();
            let batch = BatchInputs::new(&rows, plan.tokens, 0, &device).unwrap();
            let mut slots = 0;
            for (row, documents) in plan.placement.iter().enumerate() {
                shared_row |= documents.len() > 1;
                let used: usize = documents.iter().map(|&index| lengths[index]).sum();
                assert!(used <= limits.row_tokens && used <= plan.tokens);
                let mut first = 0;
                for (document, &index) in documents.iter().enumerate() {
                    let ids = &batch.host_ids[row*plan.tokens+first..row*plan.tokens+first+lengths[index]];
                    assert!(ids.iter().zip(examples[index].tokenized.ids()).all(|(&actual,&expected)| actual == expected as i32));
                    assert_eq!(batch.plan.rows()[row].iter().filter(|slot|slot.document == document).count(), candidates[index]);
                    slots += candidates[index];
                    first += lengths[index];
                }
                assert!(batch.host_ids[row*plan.tokens+used..(row+1)*plan.tokens].iter().all(|&id|id == 0));
            }
            assert_eq!(batch.plan.slot_count(), slots, "packing preserves every candidate, not only positive labels");
            assert!(plan.placement.len()*plan.tokens <= limits.max_padded_tokens);
            assert!(plan.placement.len()*plan.slots_per_row <= limits.max_padded_slots);
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..examples.len()).collect::<Vec<_>>(), "every source exactly once");
        assert!(shared_row, "fixture must exercise packed document boundaries");
    }
}

#[test]
fn padding_rounding_never_truncates_source_cpu() {
    for (longest, bucket, maximum, expected) in [(33,32,128,64),(127,32,127,127),(129,32,128,129),
        (17,0,128,17),(usize::MAX,32,usize::MAX,usize::MAX)] {
        assert_eq!(padded_length(longest,bucket,maximum), expected);
    }
}
