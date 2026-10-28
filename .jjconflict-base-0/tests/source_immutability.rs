//! `source_immutability` (PLAN §7, spec §6.6, §9): during extraction the raw source bytes (sha256) and the device
//! `input_ids` are compared with their snapshots after every configured call. The output reports
//! `source_text_unchanged: true` computed from the caller's bytes, and every output span slices the original bytes.
//! The input mixes scripts, a decomposed accent
//! (NFC changes it) and characters the fixture
//! tokenizer encodes with byte fallback. An empty source is rejected as invalid input (spec §4.1.2).

use super::output;
use burn::prelude::Device;
use diffusion_relation_extractor::text::TokenizedSource;
use diffusion_relation_extractor::{
    EntityMentions, ExtractError, Extractor, OntologyConfig, RelationExtractorConfig, SpanInput, TextConfig,
    fixture_tokenizer_config,
};
use dre_core::gpu_device;
use dre_text::source::sha256;
use dre_text::{SentencePieceTokenizer, SourceText};

const TEXT: &str = "Alice Mercer founded Acme Robotics in Brightwater. Ο Νίκος Παππάς γεννήθηκε στην πόλη Λευκόπολη. \
王晓明在星河科技工作。 Cafe\u{301} Ꮳ 🙂 تقع شركة النور للبرمجيات في مدينة عين الورد.";

fn mention(id: &str, surface: &str) -> EntityMentions {
    let start = TEXT.find(surface).unwrap_or_else(|| panic!("{surface} in the text"));
    EntityMentions { id: id.to_string(), mentions: vec![SpanInput { start_byte: start, end_byte: start + surface.len() }] }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn source_immutability() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let (tokenizer, _) = SentencePieceTokenizer::load(&fixture_tokenizer_config()).expect("fixture tokenizer");
    let text = TextConfig::new("fixture_unigram_4099.model".into(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
    let mut config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
    config.guidance.energy_enabled = false;
    let device = gpu_device();
    device.seed(5);
    let mut model = config.init(&device).expect("valid config");
    let mut bias = vec![-4.0; config.ontology.labels.len()];
    bias[config.no_relation_label()] = 0.0;
    bias[1] = 8.0;
    output::set_output_biases(&mut model, &bias, &device);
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

    // Source checks follow actual learned calls, including early commitment.
    let executed = extraction.step_checks.len();
    assert!(executed > 0 && executed <= config.schedule().steps);
    assert_eq!(extraction.slot_steps.iter().copied().max(), Some(executed), "one check per executed round");
    for (index, check) in extraction.step_checks.iter().enumerate() {
        assert_eq!(check.step, index + 1);
        assert!(check.source_unchanged && check.input_ids_unchanged, "step {}: {check:?}", check.step);
    }
    let refinement = &extraction.refinement;
    assert_eq!(refinement.rounds.len(),executed);
    assert_eq!(refinement.executed_round_sum,refinement.rounds.iter().map(|round|round.executed_slots).sum::<u64>());
    assert_eq!(refinement.executed_round_sum,extraction.slot_steps.iter().map(|&steps|steps as u64).sum::<u64>());
    assert!(extraction.slot_steps.iter().all(|&steps|steps<=config.schedule().steps));
    assert_eq!(sha256(&text_raw), before, "caller bytes unchanged");
    assert_eq!(extraction.input_ids, reference.ids(), "ids are the tokenizer's ids of the original text");
    assert!(extraction.output.source_text_unchanged);

    let n = entities.len();
    assert_eq!(extraction.slots.len() as u64+extraction.output_diagnostics.retained_no_relation,(n*(n-1)) as u64,
        "every ordered entity pair has a fact row unless its committed label is NO_RELATION");
    for slot in &extraction.slots {
        let total: f32 = slot.distribution.iter().sum();
        assert!((total - 1.0).abs() < 1e-4, "Z_rel sums to {total}");
    }
    for (output, input) in extraction.output.entities.iter().zip(&entities) {
        assert_eq!(output.id, input.id);
        assert_eq!((output.span.start(), output.span.end()), (input.mentions[0].start_byte, input.mentions[0].end_byte));
    }
    assert!(!extraction.output.relations.is_empty(), "the fixed positive head must exercise relation grounding");
    for relation in &extraction.output.relations {
        assert!(!relation.evidence.is_empty(), "every relation must exercise evidence slicing");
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
    let device = Device::ndarray();
    let model = config.init(&device).expect("valid config");
    let extractor = Extractor::new(config, model, tokenizer, device).expect("extractor");
    for entities in [vec![], vec![EntityMentions { id: "e".to_string(), mentions: vec![SpanInput { start_byte: 0, end_byte: 0 }] }]] {
        let result = extractor.extract("empty", b"", &entities);
        assert!(matches!(result, Err(ExtractError::EmptySource)), "{} entities: {result:?}", entities.len());
    }
}
