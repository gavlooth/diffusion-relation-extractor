//! Source bytes, NFC offset map and SentencePiece tokenizer (no Burn dependency).
//!
//! * [`source`]: immutable source snapshot with sha256 and half-open byte spans (spec §0.1, §6.6).
//! * [`normalization_offsets`]: NFC with a raw ↔ normalized segment alignment map (spec §1.1).
//! * [`ontology`]: fixed relation label set with an optional no-relation label (spec §6.1).
//! * [`output`]: §9 output JSON built from byte offsets only.
//! * [`tokenizer_sentencepiece`]: SentencePiece Unigram + byte fallback with raw-byte token offsets (spec §1.1).

pub mod ontology;
pub mod normalization_offsets;
pub mod output;
pub mod source;
pub mod tokenizer_sentencepiece;

pub use ontology::{Ontology, OntologyError, PredicateRef};
pub use normalization_offsets::{AlignedSegment, MappedSpan, NormalizedText, normalize_nfc};
pub use output::{EntityOutput, ExtractionOutput, RelationOutput};
pub use source::{ByteSpan, InvalidUtf8, SourceText, SpanError};
pub use tokenizer_sentencepiece::{
    Encoding, PieceKind, SentencePieceTokenizer, TokenOffsets, TokenizerConfig, TokenizerError,
};

#[cfg(test)]
mod tests;
