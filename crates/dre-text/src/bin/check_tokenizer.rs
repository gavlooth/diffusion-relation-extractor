//! Checks a production model through dre-text's loader and reports held-out fragmentation.
//! Usage: check_tokenizer <config.json> <heldout.jsonl> <report.json>
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

use dre_text::{SourceText, SentencePieceTokenizer};
use dre_text::normalization_offsets::normalize_nfc;
use dre_text::tokenizer_sentencepiece::PieceKind;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Sample {
    text: String,
    language: String,
    script: String,
}

#[derive(Default, Serialize)]
struct Counts {
    lines: usize,
    bytes: usize,
    characters: usize,
    tokens: usize,
    byte_pieces: usize,
    unknowns: usize,
    bytes_per_token: f64,
    characters_per_token: f64,
    byte_fallback_share: f64,
    tokens_per_character: f64,
    token_per_character_inflation_vs_english: f64,
}

impl Counts {
    fn add(&mut self, bytes: usize, characters: usize, tokens: usize, byte_pieces: usize, unknowns: usize) {
        self.lines += 1;
        self.bytes += bytes;
        self.characters += characters;
        self.tokens += tokens;
        self.byte_pieces += byte_pieces;
        self.unknowns += unknowns;
        self.bytes_per_token = self.bytes as f64 / self.tokens.max(1) as f64;
        self.characters_per_token = self.characters as f64 / self.tokens.max(1) as f64;
        self.byte_fallback_share = self.byte_pieces as f64 / self.tokens.max(1) as f64;
        self.tokens_per_character = self.tokens as f64 / self.characters.max(1) as f64;
    }
}

fn check_text(tokenizer: &SentencePieceTokenizer, raw: &str) -> Result<(usize, usize, usize), Box<dyn std::error::Error>> {
    let source = SourceText::new(raw);
    let nfc = normalize_nfc(&source);
    let encoding = tokenizer.encode(&nfc)?;
    // U+2581 is SentencePiece's serialization metacharacter. Decode is not raw
    // source recovery: the authoritative byte map below must still retain it.
    let decoded = tokenizer.decode(encoding.ids())?;
    if !decoded.chars().eq(nfc.as_str().chars().map(|c| if c == '\u{2581}' { ' ' } else { c })) {
        return Err(format!("NFC decode mismatch for {raw:?}: {decoded:?}").into());
    }
    let mut normalized_end = 0;
    let mut raw_end = 0;
    let mut byte_pieces = 0;
    for token in encoding.tokens() {
        if matches!(token.kind, PieceKind::Unknown | PieceKind::Control | PieceKind::UserDefined | PieceKind::Unused) {
            return Err("unknown/special/control piece entered source text".into());
        }
        byte_pieces += usize::from(token.kind == PieceKind::Byte);
        if token.normalized.start() != normalized_end {
            return Err("non-contiguous normalized token spans".into());
        }
        normalized_end = token.normalized.end();
        source.slice(token.raw)?;
        if token.raw.start() > raw_end || token.raw.end() < raw_end {
            return Err("raw token map has a gap or runs backwards".into());
        }
        raw_end = raw_end.max(token.raw.end());
    }
    if normalized_end != nfc.as_str().len() || raw_end != raw.len() {
        return Err("token spans do not cover the complete source".into());
    }
    // Unknown pieces were rejected in the span-validation pass above.
    Ok((encoding.len(), byte_pieces, 0))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: check_tokenizer <config.json> <heldout.jsonl> <report.json>".into());
    }
    let (tokenizer, config) = SentencePieceTokenizer::load(Path::new(&args[0]))?;
    if tokenizer.vocab_size() != 131072 {
        return Err("production vocabulary must have exactly 131072 IDs".into());
    }
    if (0..131072).filter(|&id| tokenizer.piece_kind(id) == PieceKind::Byte).count() != 256 {
        return Err("production vocabulary must have exactly 256 byte pieces".into());
    }
    let probes = ["", "  leading  repeated   trailing  ", "tab\tnewline\nCRLF\r\n", "   ", "a\u{2581}b", "<unk> <bos> <eos> <pad> <doc>", "Ségole\u{300}ne", "👩\u{200d}🔬 😃", "عربی\u{200c}فارسی עברית", "ＡＢＣ ① Å", "rare 𐀀 𒀀 \u{10ffff}"];
    for probe in probes {
        check_text(&tokenizer, probe)?;
    }
    let mut languages: BTreeMap<String, Counts> = BTreeMap::new();
    let mut scripts: BTreeMap<String, Counts> = BTreeMap::new();
    let file = BufReader::new(std::fs::File::open(&args[1])?);
    for line in file.lines() {
        let sample: Sample = serde_json::from_str(&line?)?;
        let (tokens, byte_pieces, unknowns) = check_text(&tokenizer, &sample.text)?;
        let bytes = sample.text.len();
        let characters = sample.text.chars().count();
        languages.entry(sample.language).or_default().add(bytes, characters, tokens, byte_pieces, unknowns);
        scripts.entry(sample.script).or_default().add(bytes, characters, tokens, byte_pieces, unknowns);
    }
    for language in ["eng", "ell", "eus", "arb", "heb", "fas", "urd", "hin", "ben", "tam", "tha", "lao", "khm", "cmn", "jpn", "kor", "vie", "tur", "fin", "hun", "swh", "amh", "hye", "kat"] {
        if languages.get(language).is_none_or(|counts| counts.lines < 200) {
            return Err(format!("missing 200 real held-out lines for {language}").into());
        }
    }
    let english_tokens_per_character = languages["eng"].tokens_per_character;
    for counts in languages.values_mut().chain(scripts.values_mut()) {
        counts.token_per_character_inflation_vs_english =
            counts.tokens_per_character / english_tokens_per_character;
    }
    let report = serde_json::json!({
        "contract": {"algorithm":tokenizer.algorithm(), "byte_fallback":tokenizer.byte_fallback(), "normalization":tokenizer.internal_normalization(), "remove_extra_whitespaces":false, "add_dummy_prefix":false, "vocab_size":tokenizer.vocab_size(), "byte_pieces":256, "special_tokens":config.special_tokens, "model_sha256":config.model_sha256, "vocab_sha256":config.vocab_sha256},
        "edge_probes_passed":probes.len(),
        "heldout_file":args[1],
        "by_language":languages,
        "by_script":scripts,
        "literal_u2581_policy":"Decode maps literal U+2581 to space; authoritative source bytes are preserved by raw offsets. No claim of literal decode round-trip.",
        "inflation_definition":"Tokens per Unicode character relative to English held-out text; not a matched-translation semantic-length comparison.",
    });
    std::fs::write(&args[2], serde_json::to_string_pretty(&report)? + "\n")?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("check_tokenizer: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
