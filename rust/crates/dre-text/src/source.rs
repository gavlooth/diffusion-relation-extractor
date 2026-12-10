//! Immutable source snapshot and half-open byte spans (spec §0.1, §6.1, §6.6).
//!
//! The relation extractor reads text that already exists. [`SourceText`] owns a copy of those UTF-8 bytes and
//! their sha256 taken at construction; there is no API that changes the bytes. Every annotation pointer is a
//! [`ByteSpan`] `[start_byte, end_byte)` into these bytes, validated by [`SourceText::check_span`].

use std::fmt;
use std::sync::Arc;

use serde::Serialize;
use sha2::{Digest, Sha256};

/// Simplification E14 (task adaptation): spans expose UTF-8 byte offsets only, not code-point or grapheme
/// coordinates; logical byte order is retained for RTL text.
/// Half-open byte range `[start_byte, end_byte)` in logical (storage) order.
///
/// Right-to-left scripts keep logical order: offsets never refer to visual screen positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct ByteSpan {
    #[serde(rename = "start_byte")]
    start: usize,
    #[serde(rename = "end_byte")]
    end: usize,
}

impl ByteSpan {
    /// Builds `[start, end)`; fails when `start > end`.
    pub fn new(start: usize, end: usize) -> Result<Self, SpanError> {
        if start > end {
            return Err(SpanError::Reversed { start, end });
        }
        Ok(Self { start, end })
    }

    pub fn start(&self) -> usize {
        self.start
    }

    pub fn end(&self) -> usize {
        self.end
    }

    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

impl fmt::Display for ByteSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{},{})", self.start, self.end)
    }
}

/// A span that does not point into a text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpanError {
    Reversed { start: usize, end: usize },
    OutOfRange { span: ByteSpan, len: usize },
    NotCharBoundary { span: ByteSpan, offset: usize },
}

impl fmt::Display for SpanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reversed { start, end } => write!(f, "span start {start} is after its end {end}"),
            Self::OutOfRange { span, len } => write!(f, "span {span} exceeds text length {len}"),
            Self::NotCharBoundary { span, offset } => {
                write!(f, "span {span}: offset {offset} is inside a UTF-8 character")
            }
        }
    }
}

impl std::error::Error for SpanError {}

/// Checks that `span` lies inside `text` and both ends sit on UTF-8 character boundaries.
pub(crate) fn check_span_in(text: &str, span: ByteSpan) -> Result<(), SpanError> {
    if span.end > text.len() {
        return Err(SpanError::OutOfRange { span, len: text.len() });
    }
    for offset in [span.start, span.end] {
        if !text.is_char_boundary(offset) {
            return Err(SpanError::NotCharBoundary { span, offset });
        }
    }
    Ok(())
}

/// Source bytes are not valid UTF-8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidUtf8 {
    pub valid_up_to: usize,
}

impl fmt::Display for InvalidUtf8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "source is not valid UTF-8 after byte {}", self.valid_up_to)
    }
}

impl std::error::Error for InvalidUtf8 {}

/// sha256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Lower-case hex form of a sha256 digest.
pub fn sha256_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Immutable copy of the raw source text plus the sha256 taken when it was copied.
///
/// Cloning shares the bytes. No method hands out mutable access.
#[derive(Clone, Debug)]
pub struct SourceText {
    text: Arc<str>,
    sha256: [u8; 32],
}

impl SourceText {
    /// Copies `bytes`; fails on invalid UTF-8 (the tokenizer contract covers every *valid* UTF-8 input).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidUtf8> {
        let text = std::str::from_utf8(bytes).map_err(|e| InvalidUtf8 { valid_up_to: e.valid_up_to() })?;
        Ok(Self::new(text))
    }

    /// Copies `text`.
    pub fn new(text: &str) -> Self {
        Self { text: Arc::from(text), sha256: sha256(text.as_bytes()) }
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.text.as_bytes()
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// sha256 recorded when the snapshot was taken.
    pub fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }

    /// Recomputes the sha256 of the held bytes and compares it with the recorded one.
    pub fn is_intact(&self) -> bool {
        sha256(self.as_bytes()) == self.sha256
    }

    /// True when `text_raw` hashes to the recorded sha256 and the held bytes are intact (spec §6.6, §9).
    pub fn matches(&self, text_raw: &[u8]) -> bool {
        sha256(text_raw) == self.sha256 && self.is_intact()
    }

    /// Checks that `span` points into this source on character boundaries.
    pub fn check_span(&self, span: ByteSpan) -> Result<(), SpanError> {
        check_span_in(&self.text, span)
    }

    /// The source substring at `span`; the only way annotation surfaces are produced.
    pub fn slice(&self, span: ByteSpan) -> Result<&str, SpanError> {
        self.check_span(span)?;
        Ok(&self.text[span.start..span.end])
    }
}
