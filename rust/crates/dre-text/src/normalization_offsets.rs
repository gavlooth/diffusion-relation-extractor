//! NFC normalization with a raw ↔ normalized byte alignment map (spec §1.1, PLAN M1).
//!
//! The source keeps its raw bytes; the tokenizer reads an NFC copy. The map between the two is a monotone list of
//! segment pairs `(raw byte range, normalized byte range)`:
//!
//! * The raw text is cut **before every character with canonical combining class 0 and `NFC_Quick_Check=Yes`**.
//!   Such a character never composes with what precedes it and is never reordered, so each segment can be
//!   normalized on its own and the concatenation equals whole-text NFC.
//! * Segment ends are the positions that exist in both coordinate systems; mapping is exact there. A segment
//!   that NFC changes (composition, reordering, singleton replacement) is many-to-one: an offset strictly inside
//!   it maps outward (span start to the segment start, span end to the segment end) and the result is flagged
//!   `widened`.
//! * Consecutive segments that NFC leaves unchanged are stored as one run; inside a run raw and normalized bytes
//!   are identical, so every character boundary maps exactly.
//!
//! Supplied annotation spans keep their raw endpoints; output always slices the raw source with them
//! ([`crate::SourceText::slice`]). Offsets are in logical order, also for right-to-left scripts.

use std::iter;

use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::source::{ByteSpan, SourceText, SpanError, check_span_in};

/// One aligned pair of byte ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedSegment {
    pub raw: ByteSpan,
    pub normalized: ByteSpan,
    /// NFC left these bytes as they were (raw and normalized bytes are identical).
    pub unchanged: bool,
}

/// A span mapped to the other coordinate system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedSpan {
    pub span: ByteSpan,
    /// An endpoint fell strictly inside a segment that NFC changed and was moved outward to the segment limit.
    pub widened: bool,
}

/// True when a new segment starts before `c`.
fn starts_segment(c: char) -> bool {
    c.is_ascii() || (canonical_combining_class(c) == 0 && is_nfc_quick(iter::once(c)) == IsNormalized::Yes)
}

/// NFC copy of a source together with its alignment map.
#[derive(Clone, Debug)]
pub struct NormalizedText {
    source: SourceText,
    text: String,
    segments: Vec<AlignedSegment>,
}

/// Normalizes `source` to NFC segment by segment and records the alignment.
pub fn normalize_nfc(source: &SourceText) -> NormalizedText {
    let raw = source.as_str();
    let mut text = String::with_capacity(raw.len());
    let mut segments: Vec<AlignedSegment> = Vec::new();
    let mut push = |text: &mut String, start: usize, end: usize| {
        let piece = &raw[start..end];
        let norm_start = text.len();
        let unchanged = if is_nfc_quick(piece.chars()) == IsNormalized::Yes {
            text.push_str(piece);
            true
        } else {
            text.extend(piece.chars().nfc());
            &text[norm_start..] == piece
        };
        let raw_span = ByteSpan::new(start, end).expect("segment start precedes its end");
        let norm_span = ByteSpan::new(norm_start, text.len()).expect("normalized text only grows");
        match segments.last_mut() {
            Some(last) if unchanged && last.unchanged => {
                last.raw = ByteSpan::new(last.raw.start(), end).expect("runs are contiguous");
                last.normalized = ByteSpan::new(last.normalized.start(), text.len()).expect("runs are contiguous");
            }
            _ => segments.push(AlignedSegment { raw: raw_span, normalized: norm_span, unchanged }),
        }
    };
    let mut segment_start = 0;
    for (offset, c) in raw.char_indices() {
        if offset > segment_start && starts_segment(c) {
            push(&mut text, segment_start, offset);
            segment_start = offset;
        }
    }
    if segment_start < raw.len() {
        push(&mut text, segment_start, raw.len());
    }
    NormalizedText { source: source.clone(), text, segments }
}

#[derive(Clone, Copy)]
enum Coordinates {
    Raw,
    Normalized,
}

impl Coordinates {
    fn of(self, segment: &AlignedSegment) -> ByteSpan {
        match self {
            Self::Raw => segment.raw,
            Self::Normalized => segment.normalized,
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Raw => Self::Normalized,
            Self::Normalized => Self::Raw,
        }
    }
}

impl NormalizedText {
    /// The NFC text handed to the tokenizer.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// The raw source this text was normalized from.
    pub fn source(&self) -> &SourceText {
        &self.source
    }

    /// The alignment map, ordered and contiguous in both coordinate systems.
    pub fn segments(&self) -> &[AlignedSegment] {
        &self.segments
    }

    /// Maps a raw span (on raw character boundaries) to normalized coordinates.
    pub fn to_normalized(&self, raw: ByteSpan) -> Result<MappedSpan, SpanError> {
        self.source.check_span(raw)?;
        Ok(self.map(raw, Coordinates::Raw, self.text.len()))
    }

    /// Maps a normalized span (on normalized character boundaries) back to raw coordinates.
    pub fn to_raw(&self, normalized: ByteSpan) -> Result<MappedSpan, SpanError> {
        check_span_in(&self.text, normalized)?;
        Ok(self.map(normalized, Coordinates::Normalized, self.source.len()))
    }

    fn map(&self, span: ByteSpan, from: Coordinates, other_len: usize) -> MappedSpan {
        let to = from.other();
        // Start: the segment whose range contains the offset (offset == text length maps to the other length).
        let start_index = self.segments.partition_point(|s| from.of(s).end() <= span.start());
        let (start, start_widened) = match self.segments.get(start_index) {
            None => (other_len, false),
            Some(segment) => {
                let (src, dst) = (from.of(segment), to.of(segment));
                if segment.unchanged {
                    (dst.start() + (span.start() - src.start()), false)
                } else {
                    (dst.start(), span.start() != src.start())
                }
            }
        };
        // End: the segment whose range ends at or after the offset, starting before it (offset 0 maps to 0).
        let (end, end_widened) = if span.end() == 0 {
            (0, false)
        } else {
            let end_index = self.segments.partition_point(|s| from.of(s).end() < span.end());
            let segment = &self.segments[end_index];
            let (src, dst) = (from.of(segment), to.of(segment));
            if segment.unchanged {
                (dst.start() + (span.end() - src.start()), false)
            } else {
                (dst.end(), span.end() != src.end())
            }
        };
        // An empty span strictly inside a changed segment widens to the whole segment; start <= end holds.
        MappedSpan {
            span: ByteSpan::new(start, end).expect("alignment map is monotone"),
            widened: start_widened || end_widened,
        }
    }
}
