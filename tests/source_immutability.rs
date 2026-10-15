//! `source_immutability` (PLAN §7, spec §6.6, §9): during extraction the raw source bytes (sha256) and the device
//! `input_ids` are compared with their snapshots after every executed refinement round (1..=8: the learned decider
//! may settle every slot early); all checks hold, the output reports `source_text_unchanged: true` computed from
//! the caller's bytes, and every output span slices the original bytes. The input mixes scripts, a decomposed accent
//! (NFC changes it) and characters the fixture
//! tokenizer encodes with byte fallback. An empty source is rejected as invalid input (spec §4.1.2).

use diffusion_relation_extractor::text::TokenizedSource;
use diffusion_relation_extractor::{
    EntityMentions, ExtractError, Extractor, OntologyConfig, RelationExtractorConfig, SpanInput, TextConfig,
    fixture_tokenizer_config,
};
use dre_core::gpu_device;
use dre_relations::REFINEMENT_ROUNDS;
use dre_text::source::sha256;
use dre_text::{SentencePieceTokenizer, SourceText};

const TEXT: &str = "Alice Mercer founded Acme Robotics in Brightwater. Ο Νίκος Παππάς γεννήθηκε στην πόλη Λευκόπολη. \
王晓明在星河科技工作。 Cafe\u{301} Ꮳ 🙂 تقع شركة النور للبرمجيات في مدينة عين الورد.";

fn mention(id: &str, surface: &str) -> EntityMentions {
    let start = TEXT.find(surface).unwrap_or_else(|| panic!("{surface} in the text"));
    EntityMentions { id: id.to_string(), mentions: vec![SpanInput { start_byte: start, end_byte: start + surface.len() }] }
}

#[test]
fn source_immutability() {
    let (tokenizer, _) = SentencePieceTokenizer::load(&fixture_tokenizer_config()).expect("fixture tokenizer");
    let text = TextConfig::new("fixture_unigram_4099.model".into(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
    let config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
    let device = gpu_device();
    device.seed(5);
    let model = config.init(&device).expect("valid config");
    let reference = TokenizedSource::new(&tokenizer, SourceText::new(TEXT)).expect("tokenizes");
    assert!(reference.encoding.byte_piece_count() > 0, "the input exercises byte fallback");
    let extractor = Extractor::new(config.clone(), model, tokenizer, device).expect("extractor");

    let entities = vec![
        mention("alice", "Alice Mercer"),
        mention("acme", "Acme Robotics"),
        mention("brightwater", "Brightwater"),
        mention("nikos", "Νίκος Παππάς"),
        mention("lefkopoli", "Λευκόπολη"),
        mention("wang", "王晓明"),
        mention("xinghe", "星河科技"),
        mention("alnour", "النور للبرمجيات"),
        mention("ain", "عين الورد"),
    ];
    let text_raw: Vec<u8> = TEXT.as_bytes().to_vec();
    let before = sha256(&text_raw);
    let extraction = extractor.extract("mixed-001", &text_raw, &entities).expect("extraction succeeds");

    // The learned decider may settle every slot before the last round, so the episode runs 1..=8 rounds; every
    // executed round is checked, and no slot ran more rounds than were checked.
    let executed = extraction.step_checks.len();
    assert!((1..=REFINEMENT_ROUNDS).contains(&executed), "{executed} executed rounds");
    assert_eq!(extraction.slot_steps.iter().copied().max(), Some(executed), "one check per executed round");
    for (index, check) in extraction.step_checks.iter().enumerate() {
        assert_eq!(check.step, index + 1);
        assert!(check.source_unchanged && check.input_ids_unchanged, "step {}: {check:?}", check.step);
    }
    let refinement = &extraction.refinement;
    assert_eq!(
        refinement.settled_count + refinement.unsettled_at_limit,
        refinement.slots,
        "every real slot either settled or ran to the round limit"
    );
    assert_eq!(sha256(&text_raw), before, "caller bytes unchanged");
    assert_eq!(extraction.input_ids, reference.ids(), "ids are the tokenizer's ids of the original text");
    assert!(extraction.output.source_text_unchanged);

    let n = entities.len();
    assert_eq!(extraction.slots.len(), n * (n - 1), "every ordered entity pair is a slot");
    for slot in &extraction.slots {
        let total: f32 = slot.distribution.iter().sum();
        assert!((total - 1.0).abs() < 1e-4, "Z_rel sums to {total}");
    }
    for (output, input) in extraction.output.entities.iter().zip(&entities) {
        assert_eq!(output.id, input.id);
        assert_eq!((output.span.start(), output.span.end()), (input.mentions[0].start_byte, input.mentions[0].end_byte));
    }
    for relation in &extraction.output.relations {
        for span in &relation.evidence {
            assert!(TEXT.get(span.start()..span.end()).is_some(), "evidence {span} slices the source");
        }
    }
    println!(
        "{} tokens, {} slots, {} relations output; checks: {:?}",
        extraction.input_ids.len(),
        extraction.slots.len(),
        extraction.output.relations.len(),
        extraction.step_checks
    );
}

#[test]
fn empty_source_is_invalid_input() {
    let (tokenizer, _) = SentencePieceTokenizer::load(&fixture_tokenizer_config()).expect("fixture tokenizer");
    let text = TextConfig::new("fixture_unigram_4099.model".into(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
    let config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
    let device = gpu_device();
    let model = config.init(&device).expect("valid config");
    let extractor = Extractor::new(config, model, tokenizer, device).expect("extractor");
    for entities in [vec![], vec![EntityMentions { id: "e".to_string(), mentions: vec![SpanInput { start_byte: 0, end_byte: 0 }] }]] {
        let result = extractor.extract("empty", b"", &entities);
        assert!(matches!(result, Err(ExtractError::EmptySource)), "{} entities: {result:?}", entities.len());
    }
}
