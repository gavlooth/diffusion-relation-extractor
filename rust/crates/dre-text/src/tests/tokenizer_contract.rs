//! `tokenizer_contract`: unigram / byte fallback / identity / whitespace / dummy prefix; round trip; no `<unk>`
//! (spec §1.1, §15.2; PLAN M2). Uses the fixture model trained by `train_tokenizer` (`V=4099`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use prost::Message;

use crate::normalization_offsets::normalize_nfc;
use crate::source::SourceText;
use crate::tokenizer_sentencepiece::model_proto::{ModelProto, NormalizerSpec, TrainerSpec};
use crate::tokenizer_sentencepiece::{
    Encoding, PieceKind, SPEC_TRAIN_FLAGS, SentencePieceTokenizer, TokenizerError, train_flags,
};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load() -> SentencePieceTokenizer {
    let (tokenizer, config) = SentencePieceTokenizer::load(&fixtures().join("fixture_unigram_4099.json")).unwrap();
    assert_eq!(config.vocab_size, 4099);
    for flag in SPEC_TRAIN_FLAGS {
        assert!(config.spm_train_flags.iter().any(|f| f == flag), "config lacks {flag}");
    }
    assert_eq!(&config.spm_train_flags[1..], &train_flags(4099)[..]);
    tokenizer
}

/// Encodes `raw` and checks: round trip of the NFC text, no `<unk>`, normalized spans partition the NFC text, raw
/// spans slice the source and cover it in order.
fn encode_checked(tokenizer: &SentencePieceTokenizer, raw: &str) -> Encoding {
    let source = SourceText::new(raw);
    let nfc = normalize_nfc(&source);
    let encoding = tokenizer.encode(&nfc).unwrap();
    assert_eq!(tokenizer.decode(encoding.ids()).unwrap(), nfc.as_str(), "round trip of {raw:?}");
    assert_eq!(encoding.unknown_count(), 0, "<unk> in {raw:?}");
    let mut norm_pos = 0;
    let mut raw_pos = 0;
    for token in encoding.tokens() {
        assert!(!matches!(token.kind, PieceKind::Control | PieceKind::UserDefined | PieceKind::Unused));
        assert_eq!(token.normalized.start(), norm_pos, "normalized spans are contiguous in {raw:?}");
        norm_pos = token.normalized.end();
        source.slice(token.raw).unwrap();
        if token.raw_widened {
            assert!(token.raw.start() <= raw_pos && token.raw.end() >= raw_pos);
        } else {
            assert_eq!(token.raw.start(), raw_pos, "raw spans are contiguous in {raw:?}");
        }
        raw_pos = raw_pos.max(token.raw.end());
    }
    assert_eq!(norm_pos, nfc.as_str().len());
    assert_eq!(raw_pos, raw.len());
    // input ids are a pure function of the text.
    assert_eq!(tokenizer.encode(&nfc).unwrap(), encoding);
    encoding
}

#[test]
fn tokenizer_contract() {
    let tokenizer = load();
    // §15.2 assertions.
    assert_eq!(tokenizer.algorithm(), "unigram");
    assert!(tokenizer.byte_fallback());
    assert_eq!(tokenizer.internal_normalization(), "identity");
    assert_eq!(tokenizer.vocab_size(), 4099);
    for (id, token) in ["<unk>", "<bos>", "<eos>", "<pad>", "<doc>"].iter().enumerate() {
        assert_eq!(tokenizer.special_id(token), Some(id as u32));
    }
    assert_eq!((0..4099).filter(|&id| tokenizer.piece_kind(id) == PieceKind::Byte).count(), 256);

    // Regression languages (§1.1) plus mixed scripts, emoji/ZWJ, combining marks and scripts absent from the
    // training corpus. Report bytes/token, characters/token and byte-fallback share per script.
    let samples = std::fs::read_to_string(fixtures().join("regression_samples.tsv")).unwrap();
    let mut by_script: BTreeMap<&str, (usize, usize, usize, usize)> = BTreeMap::new();
    println!("{:<11} {:<10} {:>6} {:>6} {:>11} {:>11} {:>10}", "language", "script", "bytes", "tokens", "bytes/token", "chars/token", "byte share");
    for line in samples.lines() {
        let mut fields = line.splitn(3, '\t');
        let (language, script, text) = (fields.next().unwrap(), fields.next().unwrap(), fields.next().unwrap());
        let encoding = encode_checked(&tokenizer, text);
        let (bytes, chars, tokens, byte_pieces) =
            (text.len(), text.chars().count(), encoding.len(), encoding.byte_piece_count());
        println!(
            "{language:<11} {script:<10} {bytes:>6} {tokens:>6} {:>11.2} {:>11.2} {:>10.3}",
            bytes as f64 / tokens as f64,
            chars as f64 / tokens as f64,
            byte_pieces as f64 / tokens as f64
        );
        let entry = by_script.entry(script).or_default();
        *entry = (entry.0 + bytes, entry.1 + chars, entry.2 + tokens, entry.3 + byte_pieces);
    }
    println!("per script:");
    for (script, (bytes, chars, tokens, byte_pieces)) in &by_script {
        println!(
            "{script:<10} bytes/token {:.2} chars/token {:.2} byte share {:.3}",
            *bytes as f64 / *tokens as f64,
            *chars as f64 / *tokens as f64,
            *byte_pieces as f64 / *tokens as f64
        );
    }
    assert!(by_script["Rare"].3 > 0, "scripts absent from the training corpus go through byte fallback");

    // Whitespace is neither collapsed nor stripped, and no dummy prefix is added or removed.
    for text in ["  two leading spaces", "trailing  ", "a  b   c", "tab\tand\nnewline\r\n", "   ", "\u{3000}ideographic space", ""] {
        let encoding = encode_checked(&tokenizer, text);
        assert_eq!(encoding.is_empty(), text.is_empty());
    }
    let first = tokenizer.encode(&normalize_nfc(&SourceText::new("Alice"))).unwrap();
    assert!(!tokenizer.piece(first.ids()[0]).starts_with('\u{2581}'), "no dummy prefix");

    // Decomposed input: tokens are taken from the NFC text, offsets point at the raw bytes.
    let raw = "Ségole\u{300}ne";
    let encoding = encode_checked(&tokenizer, raw);
    let last = encoding.tokens().last().unwrap();
    assert_eq!(last.raw.end(), raw.len());

    // Byte fallback: a character outside the vocabulary becomes its UTF-8 bytes; the first n-1 byte pieces have
    // the empty span at the character start, the last one spans the whole character.
    let raw = "x𐀀";
    let encoding = encode_checked(&tokenizer, raw);
    let bytes: Vec<_> = encoding.tokens().iter().filter(|t| t.kind == PieceKind::Byte).collect();
    assert_eq!(bytes.iter().map(|t| tokenizer.piece(t.id)).collect::<Vec<_>>(), ["<0xF0>", "<0x90>", "<0x80>", "<0x80>"]);
    for token in &bytes[..3] {
        assert_eq!((token.raw.start(), token.raw.end()), (1, 1));
    }
    assert_eq!((bytes[3].raw.start(), bytes[3].raw.end()), (1, 5));

    // Control symbols are never matched in source text.
    let encoding = encode_checked(&tokenizer, "<doc> <bos> <pad>");
    for special in ["<unk>", "<bos>", "<eos>", "<pad>", "<doc>"] {
        assert!(!encoding.ids().contains(&tokenizer.special_id(special).unwrap()));
    }

    // Whitespace serialization: a literal U+2581 in the source decodes as a space (SentencePiece escapes spaces
    // as U+2581), so decode is not a source-recovery path; the raw offsets still slice the original character.
    let raw = "a\u{2581}b";
    let source = SourceText::new(raw);
    let encoding = tokenizer.encode(&normalize_nfc(&source)).unwrap();
    assert_eq!(tokenizer.decode(encoding.ids()).unwrap(), "a b");
    let rebuilt: String = encoding
        .tokens()
        .iter()
        .map(|t| source.slice(t.raw).unwrap())
        .collect();
    assert_eq!(rebuilt, raw);
}

/// Models that break any §1.1 property are refused, reading the model's own proto.
#[test]
fn tokenizer_contract_refusals() {
    let bytes = std::fs::read(fixtures().join("fixture_unigram_4099.model")).unwrap();
    SentencePieceTokenizer::from_model_bytes(&bytes).unwrap();
    // Appending a second message merges into the first (protobuf merge), changing one field each time.
    let trainer = |spec: TrainerSpec| ModelProto { trainer_spec: Some(spec), ..ModelProto::default() };
    let normalizer = |spec: NormalizerSpec| ModelProto { normalizer_spec: Some(spec), ..ModelProto::default() };
    let cases = [
        (trainer(TrainerSpec { model_type: Some(2), ..TrainerSpec::default() }), "model_type"),
        (trainer(TrainerSpec { byte_fallback: Some(false), ..TrainerSpec::default() }), "byte_fallback"),
        (normalizer(NormalizerSpec { name: Some("nmt_nfkc".to_owned()), ..NormalizerSpec::default() }), "normalization rule"),
        (normalizer(NormalizerSpec { precompiled_charsmap: Some(vec![1, 2, 3]), ..NormalizerSpec::default() }), "character map"),
        (normalizer(NormalizerSpec { remove_extra_whitespaces: Some(true), ..NormalizerSpec::default() }), "remove_extra_whitespaces"),
        (normalizer(NormalizerSpec { add_dummy_prefix: Some(true), ..NormalizerSpec::default() }), "add_dummy_prefix"),
    ];
    for (patch, expected) in cases {
        let mut patched = bytes.clone();
        patch.encode(&mut patched).unwrap();
        match SentencePieceTokenizer::from_model_bytes(&patched) {
            Err(TokenizerError::Contract(violations)) => {
                assert_eq!(violations.len(), 1, "{violations:?}");
                assert!(violations[0].contains(expected), "{violations:?}");
            }
            other => panic!("patched {expected} was accepted: {other:?}"),
        }
    }

    // A config whose checksum does not match the model is refused.
    let (tokenizer, mut config) =
        SentencePieceTokenizer::load(&fixtures().join("fixture_unigram_4099.json")).unwrap();
    config.vocab_sha256 = "0".repeat(64);
    assert!(matches!(tokenizer.check_config(&config), Err(TokenizerError::Checksum { what: "vocab", .. })));
}
