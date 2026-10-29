//! SentencePiece Unigram tokenizer with byte fallback and raw-byte token offsets (spec §1.1, §15.2; PLAN M2).
//!
//! Runtime: the `sentencepiece` 0.14.0 crate, statically built from the SentencePiece 0.2.1 C++ sources it
//! vendors. A model is accepted only when its own `ModelProto` says: Unigram, `byte_fallback=true`, normalizer
//! `identity` with no compiled character map, `remove_extra_whitespaces=false`, `add_dummy_prefix=false`, no
//! denormalizer, and 256 byte pieces. See `docs/references/tokenizer.md`.
//!
//! Offsets: SentencePiece reports each piece as a byte span of the string it was given (here the NFC text). Those
//! spans are mapped to raw source bytes through the M1 alignment map. For a character encoded by byte-fallback
//! pieces, SentencePiece 0.2.1 gives the first `n-1` byte pieces the empty span at the character start and the
//! last byte piece the whole character; that convention is kept unchanged.
//!
//! Whitespace: with `escape_whitespaces=true` (SentencePiece default) a space is stored as `▁` (U+2581) inside
//! pieces and decoded back to a space. A literal U+2581 in the source therefore decodes as a space; the raw
//! offsets still slice the original character. Exact source recovery is an offset operation, never a decode.

use std::fmt;
use std::path::{Path, PathBuf};

use prost::Message;
use sentencepiece::{SentencePieceError, SentencePieceProcessor};
use serde::{Deserialize, Serialize};

use crate::normalization_offsets::NormalizedText;
use crate::source::{ByteSpan, SpanError, sha256, sha256_hex};

/// The five §1.1 flags every model must be trained with.
pub const SPEC_TRAIN_FLAGS: [&str; 5] = [
    "--model_type=unigram",
    "--byte_fallback=true",
    "--normalization_rule_name=identity",
    "--remove_extra_whitespaces=false",
    "--add_dummy_prefix=false",
];

/// §1.1 special tokens, in id order (ids 0..=4). `<doc>` is a control symbol, so it is never matched in text.
pub const SPECIAL_TOKENS: [&str; 5] = ["<unk>", "<bos>", "<eos>", "<pad>", "<doc>"];

/// §1.1 `character_coverage`.
pub const CHARACTER_COVERAGE: &str = "0.9995";

/// Full `spm_train` flag list (without `--input` / `--model_prefix`) for a vocabulary of `vocab_size` pieces.
pub fn train_flags(vocab_size: usize) -> Vec<String> {
    let mut flags: Vec<String> = SPEC_TRAIN_FLAGS.iter().map(|f| (*f).to_owned()).collect();
    flags.extend([
        format!("--vocab_size={vocab_size}"),
        format!("--character_coverage={CHARACTER_COVERAGE}"),
        "--unk_id=0".to_owned(),
        "--bos_id=1".to_owned(),
        "--eos_id=2".to_owned(),
        "--pad_id=3".to_owned(),
        format!("--unk_piece={}", SPECIAL_TOKENS[0]),
        format!("--bos_piece={}", SPECIAL_TOKENS[1]),
        format!("--eos_piece={}", SPECIAL_TOKENS[2]),
        format!("--pad_piece={}", SPECIAL_TOKENS[3]),
        format!("--control_symbols={}", SPECIAL_TOKENS[4]),
    ]);
    flags
}

/// `ModelProto` subset read for the contract check (field numbers from SentencePiece `sentencepiece_model.proto`).
/// Undeclared fields are skipped by the decoder.
pub(crate) mod model_proto {
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct ModelProto {
        #[prost(message, repeated, tag = "1")]
        pub pieces: Vec<Piece>,
        #[prost(message, optional, tag = "2")]
        pub trainer_spec: Option<TrainerSpec>,
        #[prost(message, optional, tag = "3")]
        pub normalizer_spec: Option<NormalizerSpec>,
        #[prost(message, optional, tag = "5")]
        pub denormalizer_spec: Option<NormalizerSpec>,
    }

    #[derive(Clone, PartialEq, prost::Message)]
    pub struct Piece {
        #[prost(string, optional, tag = "1")]
        pub piece: Option<String>,
        #[prost(float, optional, tag = "2")]
        pub score: Option<f32>,
        #[prost(int32, optional, tag = "3")]
        pub r#type: Option<i32>,
    }

    #[derive(Clone, PartialEq, prost::Message)]
    pub struct TrainerSpec {
        #[prost(int32, optional, tag = "3")]
        pub model_type: Option<i32>,
        #[prost(int32, optional, tag = "4")]
        pub vocab_size: Option<i32>,
        #[prost(bool, optional, tag = "35")]
        pub byte_fallback: Option<bool>,
    }

    #[derive(Clone, PartialEq, prost::Message)]
    pub struct NormalizerSpec {
        #[prost(string, optional, tag = "1")]
        pub name: Option<String>,
        #[prost(bytes = "vec", optional, tag = "2")]
        pub precompiled_charsmap: Option<Vec<u8>>,
        #[prost(bool, optional, tag = "3")]
        pub add_dummy_prefix: Option<bool>,
        #[prost(bool, optional, tag = "4")]
        pub remove_extra_whitespaces: Option<bool>,
        #[prost(bool, optional, tag = "5")]
        pub escape_whitespaces: Option<bool>,
    }

    /// `TrainerSpec.ModelType.UNIGRAM`.
    pub const UNIGRAM: i32 = 1;
}

/// Piece type from the model (`ModelProto.SentencePiece.Type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl PieceKind {
    fn from_proto(value: Option<i32>) -> Option<Self> {
        Some(match value.unwrap_or(1) {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => return None,
        })
    }
}

/// Tokenizer artifact description: model file, checksums and the training flags it was built with.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerConfig {
    /// Model file name, relative to the config file's directory.
    pub model_file: String,
    pub vocab_size: usize,
    /// sha256 of the exact `.model` bytes.
    pub model_sha256: String,
    /// sha256 of the vocabulary (see [`SentencePieceTokenizer::vocab_sha256`]).
    pub vocab_sha256: String,
    pub special_tokens: Vec<String>,
    /// `spm_train` flags used to train the model (record of how it was built).
    pub spm_train_flags: Vec<String>,
}

impl TokenizerConfig {
    pub fn read(path: &Path) -> Result<Self, TokenizerError> {
        let bytes = std::fs::read(path).map_err(|e| TokenizerError::Io(path.to_owned(), e.to_string()))?;
        serde_json::from_slice(&bytes).map_err(|e| TokenizerError::Config(e.to_string()))
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("config holds only strings and numbers")
    }
}

/// Tokenizer loading or encoding failure.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenizerError {
    Io(PathBuf, String),
    Config(String),
    Proto(String),
    /// The model breaks the §1.1 tokenizer contract; one entry per violated property.
    Contract(Vec<String>),
    Checksum { what: &'static str, expected: String, actual: String },
    VocabSize { expected: usize, actual: usize },
    Special(String),
    SentencePiece(SentencePieceError),
    Span(SpanError),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(path, e) => write!(f, "{}: {e}", path.display()),
            Self::Config(e) => write!(f, "tokenizer config: {e}"),
            Self::Proto(e) => write!(f, "model proto: {e}"),
            Self::Contract(violations) => write!(f, "model refused: {}", violations.join("; ")),
            Self::Checksum { what, expected, actual } => {
                write!(f, "{what} sha256 mismatch: config {expected}, model {actual}")
            }
            Self::VocabSize { expected, actual } => write!(f, "vocab size {actual}, config says {expected}"),
            Self::Special(e) => write!(f, "special tokens: {e}"),
            Self::SentencePiece(e) => write!(f, "{e}"),
            Self::Span(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// One token with its offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenOffsets {
    pub id: u32,
    pub kind: PieceKind,
    /// Span in the NFC text.
    pub normalized: ByteSpan,
    /// Span in the raw source bytes.
    pub raw: ByteSpan,
    /// The raw span was moved outward to NFC segment limits.
    pub raw_widened: bool,
}

/// Token ids of one text and their offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoding {
    ids: Vec<u32>,
    tokens: Vec<TokenOffsets>,
}

impl Encoding {
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub fn tokens(&self) -> &[TokenOffsets] {
        &self.tokens
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Number of `<unk>` pieces (zero for any valid UTF-8 under byte fallback).
    pub fn unknown_count(&self) -> usize {
        self.tokens.iter().filter(|t| t.kind == PieceKind::Unknown).count()
    }

    /// Number of byte-fallback pieces.
    pub fn byte_piece_count(&self) -> usize {
        self.tokens.iter().filter(|t| t.kind == PieceKind::Byte).count()
    }
}

/// Unigram SentencePiece model that passed the contract check.
pub struct SentencePieceTokenizer {
    processor: SentencePieceProcessor,
    kinds: Vec<PieceKind>,
    pieces: Vec<String>,
    normalizer_name: String,
    model_sha256: [u8; 32],
    vocab_sha256: [u8; 32],
}

impl fmt::Debug for SentencePieceTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SentencePieceTokenizer")
            .field("vocab_size", &self.kinds.len())
            .field("model_sha256", &sha256_hex(&self.model_sha256))
            .finish()
    }
}

/// Lists every §1.1 property the model breaks.
fn contract_violations(model: &model_proto::ModelProto) -> Vec<String> {
    let mut violations = Vec::new();
    let trainer = model.trainer_spec.clone().unwrap_or_default();
    let normalizer = model.normalizer_spec.clone().unwrap_or_default();
    let model_type = trainer.model_type.unwrap_or(model_proto::UNIGRAM);
    if model_type != model_proto::UNIGRAM {
        violations.push(format!("model_type is {model_type}, not unigram ({})", model_proto::UNIGRAM));
    }
    if !trainer.byte_fallback.unwrap_or(false) {
        violations.push("byte_fallback is not enabled".to_owned());
    }
    let name = normalizer.name.as_deref().unwrap_or("");
    if name != "identity" {
        violations.push(format!("normalization rule is {name:?}, not \"identity\""));
    }
    if normalizer.precompiled_charsmap.as_ref().is_some_and(|m| !m.is_empty()) {
        violations.push("normalizer carries a compiled character map".to_owned());
    }
    if normalizer.remove_extra_whitespaces.unwrap_or(true) {
        violations.push("remove_extra_whitespaces is true".to_owned());
    }
    if normalizer.add_dummy_prefix.unwrap_or(true) {
        violations.push("add_dummy_prefix is true".to_owned());
    }
    if model.denormalizer_spec.as_ref().is_some_and(|d| d.precompiled_charsmap.as_ref().is_some_and(|m| !m.is_empty())) {
        violations.push("model carries a denormalizer".to_owned());
    }
    let byte_pieces = model.pieces.iter().filter(|p| p.r#type == Some(6)).count();
    if byte_pieces != 256 {
        violations.push(format!("{byte_pieces} byte pieces instead of 256"));
    }
    violations
}

/// sha256 over the vocabulary in id order: per piece, its byte length (u32 little endian), its UTF-8 bytes and
/// its type byte.
fn vocab_digest(pieces: &[String], kinds: &[PieceKind]) -> [u8; 32] {
    let mut bytes = Vec::new();
    for (piece, kind) in pieces.iter().zip(kinds) {
        bytes.extend_from_slice(&(piece.len() as u32).to_le_bytes());
        bytes.extend_from_slice(piece.as_bytes());
        bytes.push(match kind {
            PieceKind::Normal => 1,
            PieceKind::Unknown => 2,
            PieceKind::Control => 3,
            PieceKind::UserDefined => 4,
            PieceKind::Unused => 5,
            PieceKind::Byte => 6,
        });
    }
    sha256(&bytes)
}

impl SentencePieceTokenizer {
    /// Parses a serialized `.model`, refuses it unless it meets the §1.1 contract, then loads it.
    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let model = model_proto::ModelProto::decode(bytes).map_err(|e| TokenizerError::Proto(e.to_string()))?;
        let violations = contract_violations(&model);
        if !violations.is_empty() {
            return Err(TokenizerError::Contract(violations));
        }
        let mut kinds = Vec::with_capacity(model.pieces.len());
        let mut pieces = Vec::with_capacity(model.pieces.len());
        for (id, piece) in model.pieces.iter().enumerate() {
            let kind = PieceKind::from_proto(piece.r#type)
                .ok_or_else(|| TokenizerError::Proto(format!("piece {id} has unknown type {:?}", piece.r#type)))?;
            kinds.push(kind);
            pieces.push(piece.piece.clone().unwrap_or_default());
        }
        let processor = SentencePieceProcessor::from_serialized_proto(bytes).map_err(TokenizerError::SentencePiece)?;
        let normalizer_name = model.normalizer_spec.and_then(|n| n.name).unwrap_or_default();
        let vocab_sha256 = vocab_digest(&pieces, &kinds);
        Ok(Self { processor, kinds, pieces, normalizer_name, model_sha256: sha256(bytes), vocab_sha256 })
    }

    /// Reads a `.model` file without a config.
    pub fn open(model_path: &Path) -> Result<Self, TokenizerError> {
        let bytes =
            std::fs::read(model_path).map_err(|e| TokenizerError::Io(model_path.to_owned(), e.to_string()))?;
        Self::from_model_bytes(&bytes)
    }

    /// Loads the model named by a config file and checks it against the config: model and vocabulary sha256,
    /// vocabulary size and special tokens.
    pub fn load(config_path: &Path) -> Result<(Self, TokenizerConfig), TokenizerError> {
        let config = TokenizerConfig::read(config_path)?;
        let base = config_path.parent().unwrap_or(Path::new("."));
        let tokenizer = Self::open(&base.join(&config.model_file))?;
        tokenizer.check_config(&config)?;
        Ok((tokenizer, config))
    }

    /// Checks this model against a config.
    pub fn check_config(&self, config: &TokenizerConfig) -> Result<(), TokenizerError> {
        let model = self.model_sha256_hex();
        if model != config.model_sha256 {
            return Err(TokenizerError::Checksum { what: "model", expected: config.model_sha256.clone(), actual: model });
        }
        let vocab = self.vocab_sha256_hex();
        if vocab != config.vocab_sha256 {
            return Err(TokenizerError::Checksum { what: "vocab", expected: config.vocab_sha256.clone(), actual: vocab });
        }
        if self.vocab_size() != config.vocab_size {
            return Err(TokenizerError::VocabSize { expected: config.vocab_size, actual: self.vocab_size() });
        }
        for (id, token) in config.special_tokens.iter().enumerate() {
            match self.pieces.get(id) {
                Some(piece) if piece == token && matches!(self.kinds[id], PieceKind::Control | PieceKind::Unknown) => {}
                other => {
                    return Err(TokenizerError::Special(format!("id {id} should be {token}, model has {other:?}")));
                }
            }
        }
        Ok(())
    }

    /// Config describing this model (used after training).
    pub fn describe(&self, model_file: &str, spm_train_flags: Vec<String>) -> TokenizerConfig {
        TokenizerConfig {
            model_file: model_file.to_owned(),
            vocab_size: self.vocab_size(),
            model_sha256: self.model_sha256_hex(),
            vocab_sha256: self.vocab_sha256_hex(),
            special_tokens: SPECIAL_TOKENS.iter().map(|s| (*s).to_owned()).collect(),
            spm_train_flags,
        }
    }

    /// Always `"unigram"`: other model types are refused at load (§15.2).
    pub fn algorithm(&self) -> &'static str {
        "unigram"
    }

    /// Always true: models without byte fallback are refused at load (§15.2).
    pub fn byte_fallback(&self) -> bool {
        true
    }

    /// SentencePiece internal normalization rule name; `"identity"` (§15.2).
    pub fn internal_normalization(&self) -> &str {
        &self.normalizer_name
    }

    pub fn vocab_size(&self) -> usize {
        self.kinds.len()
    }

    pub fn piece(&self, id: u32) -> &str {
        &self.pieces[id as usize]
    }

    pub fn piece_kind(&self, id: u32) -> PieceKind {
        self.kinds[id as usize]
    }

    /// Id of a special token piece (control or unknown type).
    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.pieces
            .iter()
            .zip(&self.kinds)
            .position(|(p, k)| p == token && matches!(k, PieceKind::Control | PieceKind::Unknown))
            .map(|i| i as u32)
    }

    pub fn model_sha256_hex(&self) -> String {
        sha256_hex(&self.model_sha256)
    }

    pub fn vocab_sha256_hex(&self) -> String {
        sha256_hex(&self.vocab_sha256)
    }

    /// Encodes the NFC text and maps every token to raw source bytes.
    pub fn encode(&self, text: &NormalizedText) -> Result<Encoding, TokenizerError> {
        // The binding reports an empty result as an error; empty text has no tokens.
        if text.as_str().is_empty() {
            return Ok(Encoding { ids: Vec::new(), tokens: Vec::new() });
        }
        let pieces = self.processor.encode(text.as_str()).map_err(TokenizerError::SentencePiece)?;
        let mut ids = Vec::with_capacity(pieces.len());
        let mut tokens = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let normalized = ByteSpan::new(piece.span.0 as usize, piece.span.1 as usize).map_err(TokenizerError::Span)?;
            let raw = text.to_raw(normalized).map_err(TokenizerError::Span)?;
            ids.push(piece.id);
            tokens.push(TokenOffsets {
                id: piece.id,
                kind: self.piece_kind(piece.id),
                normalized,
                raw: raw.span,
                raw_widened: raw.widened,
            });
        }
        Ok(Encoding { ids, tokens })
    }

    /// Decodes ids to text (SentencePiece decode; `▁` becomes a space).
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        // The binding would read an empty C buffer; no ids decode to the empty string.
        if ids.is_empty() {
            return Ok(String::new());
        }
        self.processor.decode_piece_ids(ids).map_err(TokenizerError::SentencePiece)
    }
}
