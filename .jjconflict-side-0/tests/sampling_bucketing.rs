//! `sampling_bucketing` (PLAN §7, spec §8.3): the synthetic corpus is deterministic and grounded; emitted language
//! frequencies match the temperature target; batches are grouped by token length and candidate count; packing
//! places every document of a batch exactly once in rows within the capacity.

use std::collections::BTreeMap;

use diffusion_relation_extractor::config::{OntologyConfig, SamplingConfig};
use diffusion_relation_extractor::fixture_tokenizer_config;
use diffusion_relation_extractor::text::tokens_to_raw;
use diffusion_relation_extractor::train::batch::place_documents;
use diffusion_relation_extractor::train::multilingual_sampling::{BucketBatcher, BucketKey, DocumentStats, padded_length};
use diffusion_relation_extractor::train::synthetic::{Language, generate_corpus};
use dre_text::SentencePieceTokenizer;
use rand::SeedableRng;
use rand::rngs::StdRng;

const MAX_TOKENS: usize = 128;

#[test]
fn sampling_bucketing() {
    let (tokenizer, _) = SentencePieceTokenizer::load(&fixture_tokenizer_config()).expect("fixture tokenizer");
    let ontology = OntologyConfig::synthetic();
    let corpus = generate_corpus("train", 5, 1500, MAX_TOKENS, &tokenizer, &ontology).expect("corpus");
    let again = generate_corpus("train", 5, 1500, MAX_TOKENS, &tokenizer, &ontology).expect("corpus");
    assert!(corpus.iter().zip(&again).all(|(a, b)| a.document.text == b.document.text), "generation is deterministic");

    // Every document is grounded: spans slice the text, map to tokens and back onto the same characters.
    let mut labels = BTreeMap::new();
    for example in &corpus {
        let text = &example.document.text;
        assert!(example.tokens() <= MAX_TOKENS && example.entities.len() >= 2, "{}", example.document.id);
        for (entity, spans) in example.document.entities.iter().zip(&example.entities) {
            for (raw, tokens) in entity.mentions.iter().zip(spans) {
                let back = tokens_to_raw(example.tokenized.tokens(), *tokens);
                assert!(back.start() <= raw.start() && back.end() >= raw.end(), "{}: {raw} → {back}", example.document.id);
                assert!(text.is_char_boundary(back.start()) && text.is_char_boundary(back.end()));
            }
        }
        for relation in &example.document.relations {
            assert!(text.get(relation.evidence.start()..relation.evidence.end()).is_some());
            *labels.entry(relation.label.clone()).or_insert(0usize) += 1;
        }
    }
    println!("gold relation counts: {labels:?}");
    assert_eq!(labels.len(), 4, "every relation label occurs");

    let stats: Vec<DocumentStats> = corpus
        .iter()
        .map(|e| DocumentStats { language: e.language(), tokens: e.tokens(), candidates: e.candidate_count() })
        .collect();
    let config = SamplingConfig::new();
    let batch = 4;
    let mut batcher = BucketBatcher::new(&stats, &config, batch);
    let target: BTreeMap<Language, f64> = batcher.sampler().target().into_iter().collect();

    // The target follows q_l ∝ p_l^(1/T) from the corpus shares.
    let total = stats.len() as f64;
    let raw: BTreeMap<Language, f64> = Language::ALL
        .iter()
        .map(|&l| (l, (stats.iter().filter(|s| s.language == l).count() as f64 / total).powf(1.0 / config.language_temperature)))
        .collect();
    let sum: f64 = raw.values().sum();
    for (language, q) in &target {
        assert!((q - raw[language] / sum).abs() < 1e-12, "{language}: target {q}");
    }

    let mut rng = StdRng::seed_from_u64(9);
    let mut counts: BTreeMap<Language, usize> = BTreeMap::new();
    let (mut pure, mut batches, mut emitted) = (0usize, 0usize, 0usize);
    let mut padding = 0usize;
    let (mut packed_rows, mut packed_padding) = (0usize, 0usize);
    const PACKED_ROW: usize = 256;
    for _ in 0..4000 {
        let rows = batcher.next_batch(&mut rng);
        assert_eq!(rows.len(), batch);
        let keys: Vec<BucketKey> = rows.iter().map(|&row| batcher.key(row)).collect();
        if keys.iter().all(|key| *key == keys[0]) {
            pure += 1;
        }
        let longest = rows.iter().map(|&row| stats[row].tokens).max().unwrap();
        let length = padded_length(longest, config.length_bucket, MAX_TOKENS);
        assert!(length >= longest && length <= MAX_TOKENS && (length % config.length_bucket == 0 || length == MAX_TOKENS));
        padding += rows.iter().map(|&row| length - stats[row].tokens).sum::<usize>();
        let lengths: Vec<usize> = rows.iter().map(|&row| stats[row].tokens).collect();
        let placement = place_documents(&lengths, PACKED_ROW, true);
        let mut placed: Vec<usize> = placement.iter().flatten().copied().collect();
        placed.sort_unstable();
        assert_eq!(placed, (0..batch).collect::<Vec<_>>(), "every document placed exactly once");
        let used: Vec<usize> = placement.iter().map(|row| row.iter().map(|&i| lengths[i]).sum()).collect();
        assert!(used.iter().all(|&u| u <= PACKED_ROW));
        let packed_length = padded_length(*used.iter().max().unwrap(), config.length_bucket, PACKED_ROW);
        packed_rows += placement.len();
        packed_padding += used.iter().map(|&u| packed_length - u).sum::<usize>();
        assert_eq!(place_documents(&lengths, PACKED_ROW, false).len(), batch, "no packing: one row each");
        for &row in &rows {
            *counts.entry(stats[row].language).or_default() += 1;
        }
        batches += 1;
        emitted += rows.len();
    }
    println!("language   target   emitted");
    for (language, q) in &target {
        let share = counts.get(language).copied().unwrap_or(0) as f64 / emitted as f64;
        println!("{language:<9}  {q:.4}   {share:.4}");
        assert!((share - q).abs() < 0.015, "{language}: emitted share {share:.4} vs target {q:.4}");
    }
    let purity = pure as f64 / batches as f64;
    println!("bucket-pure batches: {purity:.3}; mean padding per row: {:.1} tokens", padding as f64 / emitted as f64);
    println!(
        "packed into rows of {PACKED_ROW}: {:.2} rows per batch of {batch}, padding {:.1} tokens per document \
         (one per row: {:.1})",
        packed_rows as f64 / batches as f64,
        packed_padding as f64 / emitted as f64,
        padding as f64 / emitted as f64
    );
    assert!(packed_rows < batches * batch, "packing never shared a row");
    assert!(purity > 0.8, "only {purity:.3} of batches share one (length, candidate) bucket");
}
