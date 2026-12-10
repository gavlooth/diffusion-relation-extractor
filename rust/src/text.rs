//! Raw source bytes ↔ token spans, through the tokenizer's raw-byte offsets (spec §1.1, §9).
//!
//! Each token carries the raw byte span it came from. Byte-fallback pieces of one character follow the
//! SentencePiece 0.2.1 convention (`docs/references/tokenizer.md`): every piece but the last has the empty span
//! at the character start, the last piece spans the whole character.

use dre_relations::TokenSpan;
use dre_relations::plan::raw_covers_to_tokens;
use dre_text::{ByteSpan, Encoding, NormalizedText, SentencePieceTokenizer, SourceText, TokenOffsets, TokenizerError, normalize_nfc};

/// A source snapshot with its token ids and per-token raw offsets.
#[derive(Debug, Clone)]
pub struct TokenizedSource {
    pub source: SourceText,
    pub encoding: Encoding,
    /// NFC training view and its raw-byte alignment map; source bytes remain authoritative.
    pub normalized: NormalizedText,
}

impl TokenizedSource {
    /// NFC with the raw offset map, then SentencePiece on the NFC text (spec §9 pseudocode).
    /// Simplification X07 (task adaptation): model input is normalized NFC, while source bytes and their alignment remain authoritative for grounding.
    pub fn new(tokenizer: &SentencePieceTokenizer, source: SourceText) -> Result<Self, TokenizerError> {
        let normalized = normalize_nfc(&source);
        let encoding = tokenizer.encode(&normalized)?;
        Ok(Self { source, encoding, normalized })
    }

    pub fn ids(&self) -> &[u32] {
        self.encoding.ids()
    }

    pub fn tokens(&self) -> &[TokenOffsets] {
        self.encoding.tokens()
    }

    pub fn len(&self) -> usize {
        self.encoding.len()
    }

    pub fn is_empty(&self) -> bool {
        self.encoding.is_empty()
    }
}

/// Smallest token span covering every token whose raw bytes overlap `span`; `None` for an empty span or one
/// that no token reaches.
pub fn raw_to_tokens(tokens: &[TokenOffsets], span: ByteSpan) -> Option<TokenSpan> {
    raw_covers_to_tokens(tokens.iter().map(|token|(token.raw.start(),token.raw.end())),span.start(),span.end())
}


/// Raw byte span covered by the tokens `span` (half-open, document-relative token indices). When the span ends
/// inside a character split into byte pieces, it is extended to that character's end, so the result always
/// lies on character boundaries of the source.
pub fn tokens_to_raw(tokens: &[TokenOffsets], span: TokenSpan) -> ByteSpan {
    assert!(!span.is_empty() && span.end <= tokens.len(), "token span {span:?} outside {} tokens", tokens.len());
    let start = tokens[span.start].raw.start();
    let mut end = tokens[span.end - 1].raw.end();
    if tokens[span.end - 1].kind == dre_text::PieceKind::Byte
        && tokens[span.end - 1].raw.is_empty()
        && let Some(owner) = tokens[span.end..].iter()
            .take_while(|token| token.kind == dre_text::PieceKind::Byte && token.raw.start() == end)
            .find(|token| !token.raw.is_empty())
    {
        end = owner.raw.end();
    }
    for token in &tokens[span.start..span.end] {
        end = end.max(token.raw.end());
    }
    ByteSpan::new(start, end.max(start)).expect("start <= end by construction")
}

#[cfg(test)]
mod exp004_tests{
    use super::*;
    #[test]
    fn exp004_raw_cover_alignment_matches_fixed_and_decoded_mentions(){
        let covers=[(0,5),(5,6),(6,9)];
        assert_eq!(raw_covers_to_tokens(covers.into_iter(),6,9),Some(TokenSpan::new(2,3)));
        assert_eq!(raw_covers_to_tokens([(0,0),(0,0),(0,3),(3,4)].into_iter(),0,3),Some(TokenSpan::new(0,3)));
        assert_eq!(raw_covers_to_tokens(covers.into_iter(),1,4),Some(TokenSpan::new(0,1)));
        assert_eq!(raw_covers_to_tokens(covers.into_iter(),4,4),None);
    }
}
