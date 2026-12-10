"""NFC copy of a source text and the byte map between raw and NFC offsets.

Same rules as `rust/crates/dre-text/src/normalization_offsets.rs` (`docs/references/tokenizer.md`, "Offsets"):
the raw text is cut before every character with canonical combining class 0 and `NFC_Quick_Check=Yes`, each
piece is normalized on its own, pieces NFC leaves unchanged are merged into runs, and an offset strictly inside
a changed piece maps outward to the piece limits.

Unicode version: the Rust build uses `unicode-normalization` 0.1.25, whose tables are Unicode 17.0.0; Python
3.12's `unicodedata` is Unicode 15.0.0. Characters assigned since 15.0 are unassigned (and inert) for Python, so
the normalization properties of those characters are added here from that crate's `src/tables.rs`
(`CANONICAL_COMBINING_CLASS_KV`, `CANONICAL_DECOMPOSED_KV`, `COMPOSITION_TABLE_KV` and
`composition_table_astral`, `qc_nfc`). Properties of characters assigned in 15.0 never change (Unicode
normalization stability policy); the quick-check table below is the crate's complete `qc_nfc` table.
"""

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

#: Canonical combining classes of characters assigned after Unicode 15.0 (all others: `unicodedata.combining`).
COMBINING_CLASS_ADDED = {
    0x897: 230, 0x1ACF: 230, 0x1AD0: 230, 0x1AD1: 230, 0x1AD2: 230, 0x1AD3: 230, 0x1AD4: 230, 0x1AD5: 230,
    0x1AD6: 230, 0x1AD7: 230, 0x1AD8: 230, 0x1AD9: 230, 0x1ADA: 230, 0x1ADB: 230, 0x1ADC: 230, 0x1ADD: 220,
    0x1AE0: 230, 0x1AE1: 230, 0x1AE2: 230, 0x1AE3: 230, 0x1AE4: 230, 0x1AE5: 230, 0x1AE6: 220, 0x1AE7: 230,
    0x1AE8: 230, 0x1AE9: 230, 0x1AEA: 230, 0x1AEB: 234, 0x10D69: 230, 0x10D6A: 230, 0x10D6B: 230, 0x10D6C: 230,
    0x10D6D: 230, 0x10EFA: 220, 0x10EFB: 220, 0x113CE: 9, 0x113CF: 9, 0x113D0: 9, 0x1612F: 9, 0x1E5EE: 230,
    0x1E5EF: 220, 0x1E6E3: 230, 0x1E6E6: 230, 0x1E6EE: 230, 0x1E6EF: 230, 0x1E6F5: 230,
}
#: Full canonical decompositions of characters assigned after Unicode 15.0.
DECOMPOSITION_ADDED = {
    0x105C9: (0x105D2, 0x307), 0x105E4: (0x105DA, 0x307), 0x11383: (0x11382, 0x113C9),
    0x11385: (0x11384, 0x113BB), 0x1138E: (0x1138B, 0x113C2), 0x11391: (0x11390, 0x113C9),
    0x113C5: (0x113C2, 0x113C2), 0x113C7: (0x113C2, 0x113B8), 0x113C8: (0x113C2, 0x113C9),
    0x16121: (0x1611E, 0x1611E), 0x16122: (0x1611E, 0x16129), 0x16123: (0x1611E, 0x1611F),
    0x16124: (0x16129, 0x1611F), 0x16125: (0x1611E, 0x16120), 0x16126: (0x1611E, 0x1611E, 0x1611F),
    0x16127: (0x1611E, 0x16129, 0x1611F), 0x16128: (0x1611E, 0x1611E, 0x16120), 0x16D68: (0x16D67, 0x16D67),
    0x16D69: (0x16D63, 0x16D67), 0x16D6A: (0x16D63, 0x16D67, 0x16D67),
}
#: Primary composites with a character assigned after Unicode 15.0.
COMPOSITION_ADDED = {
    (0x105D2, 0x307): 0x105C9, (0x105DA, 0x307): 0x105E4, (0x11382, 0x113C9): 0x11383,
    (0x11384, 0x113BB): 0x11385, (0x1138B, 0x113C2): 0x1138E, (0x11390, 0x113C9): 0x11391,
    (0x113C2, 0x113B8): 0x113C7, (0x113C2, 0x113C2): 0x113C5, (0x113C2, 0x113C9): 0x113C8,
    (0x1611E, 0x1611E): 0x16121, (0x1611E, 0x1611F): 0x16123, (0x1611E, 0x16120): 0x16125,
    (0x1611E, 0x16129): 0x16122, (0x16121, 0x1611F): 0x16126, (0x16121, 0x16120): 0x16128,
    (0x16122, 0x1611F): 0x16127, (0x16129, 0x1611F): 0x16124, (0x16D63, 0x16D67): 0x16D69,
    (0x16D67, 0x16D67): 0x16D68, (0x16D69, 0x16D67): 0x16D6A,
}
#: `NFC_Quick_Check=No` ranges (inclusive), Unicode 17.0.
QUICK_CHECK_NO = (
    (0x0340, 0x0341), (0x0343, 0x0344), (0x0374, 0x0374), (0x037E, 0x037E), (0x0387, 0x0387), (0x0958, 0x095F),
    (0x09DC, 0x09DD), (0x09DF, 0x09DF), (0x0A33, 0x0A33), (0x0A36, 0x0A36), (0x0A59, 0x0A5B), (0x0A5E, 0x0A5E),
    (0x0B5C, 0x0B5D), (0x0F43, 0x0F43), (0x0F4D, 0x0F4D), (0x0F52, 0x0F52), (0x0F57, 0x0F57), (0x0F5C, 0x0F5C),
    (0x0F69, 0x0F69), (0x0F73, 0x0F73), (0x0F75, 0x0F76), (0x0F78, 0x0F78), (0x0F81, 0x0F81), (0x0F93, 0x0F93),
    (0x0F9D, 0x0F9D), (0x0FA2, 0x0FA2), (0x0FA7, 0x0FA7), (0x0FAC, 0x0FAC), (0x0FB9, 0x0FB9), (0x1F71, 0x1F71),
    (0x1F73, 0x1F73), (0x1F75, 0x1F75), (0x1F77, 0x1F77), (0x1F79, 0x1F79), (0x1F7B, 0x1F7B), (0x1F7D, 0x1F7D),
    (0x1FBB, 0x1FBB), (0x1FBE, 0x1FBE), (0x1FC9, 0x1FC9), (0x1FCB, 0x1FCB), (0x1FD3, 0x1FD3), (0x1FDB, 0x1FDB),
    (0x1FE3, 0x1FE3), (0x1FEB, 0x1FEB), (0x1FEE, 0x1FEF), (0x1FF9, 0x1FF9), (0x1FFB, 0x1FFB), (0x1FFD, 0x1FFD),
    (0x2000, 0x2001), (0x2126, 0x2126), (0x212A, 0x212B), (0x2329, 0x2329), (0x232A, 0x232A), (0x2ADC, 0x2ADC),
    (0xF900, 0xFA0D), (0xFA10, 0xFA10), (0xFA12, 0xFA12), (0xFA15, 0xFA1E), (0xFA20, 0xFA20), (0xFA22, 0xFA22),
    (0xFA25, 0xFA26), (0xFA2A, 0xFA6D), (0xFA70, 0xFAD9), (0xFB1D, 0xFB1D), (0xFB1F, 0xFB1F), (0xFB2A, 0xFB36),
    (0xFB38, 0xFB3C), (0xFB3E, 0xFB3E), (0xFB40, 0xFB41), (0xFB43, 0xFB44), (0xFB46, 0xFB4E), (0x1D15E, 0x1D164),
    (0x1D1BB, 0x1D1C0), (0x2F800, 0x2FA1D),
)
#: `NFC_Quick_Check=Maybe` ranges (inclusive), Unicode 17.0.
QUICK_CHECK_MAYBE = (
    (0x0300, 0x0304), (0x0306, 0x030C), (0x030F, 0x030F), (0x0311, 0x0311), (0x0313, 0x0314), (0x031B, 0x031B),
    (0x0323, 0x0328), (0x032D, 0x032E), (0x0330, 0x0331), (0x0338, 0x0338), (0x0342, 0x0342), (0x0345, 0x0345),
    (0x0653, 0x0655), (0x093C, 0x093C), (0x09BE, 0x09BE), (0x09D7, 0x09D7), (0x0B3E, 0x0B3E), (0x0B56, 0x0B56),
    (0x0B57, 0x0B57), (0x0BBE, 0x0BBE), (0x0BD7, 0x0BD7), (0x0C56, 0x0C56), (0x0CC2, 0x0CC2), (0x0CD5, 0x0CD6),
    (0x0D3E, 0x0D3E), (0x0D57, 0x0D57), (0x0DCA, 0x0DCA), (0x0DCF, 0x0DCF), (0x0DDF, 0x0DDF), (0x102E, 0x102E),
    (0x1161, 0x1175), (0x11A8, 0x11C2), (0x1B35, 0x1B35), (0x3099, 0x309A), (0x110BA, 0x110BA), (0x11127, 0x11127),
    (0x1133E, 0x1133E), (0x11357, 0x11357), (0x113B8, 0x113B8), (0x113BB, 0x113BB), (0x113C2, 0x113C2),
    (0x113C5, 0x113C5), (0x113C7, 0x113C9), (0x114B0, 0x114B0), (0x114BA, 0x114BA), (0x114BD, 0x114BD),
    (0x115AF, 0x115AF), (0x11930, 0x11930), (0x1611E, 0x16129), (0x16D67, 0x16D68),
)

_NOT_QUICK_YES = frozenset(
    code for first, last in QUICK_CHECK_NO + QUICK_CHECK_MAYBE for code in range(first, last + 1)
)
_ADDED_CHARACTERS = sorted(
    set(COMBINING_CLASS_ADDED) | set(DECOMPOSITION_ADDED)
    | {code for pair, composite in COMPOSITION_ADDED.items() for code in (*pair, composite)
       if unicodedata.category(chr(code)) == "Cn"}
)
#: Matches a character whose normalization Python's Unicode 15.0 tables do not know.
_ADDED_PATTERN = re.compile("[" + "".join(re.escape(chr(code)) for code in _ADDED_CHARACTERS) + "]")
_FIRST_ADDED = chr(_ADDED_CHARACTERS[0])


def _has_added_character(text: str) -> bool:
    # `max` rules out most texts (Latin, Greek, Cyrillic...) before the slower character-class search.
    return bool(text) and max(text) >= _FIRST_ADDED and _ADDED_PATTERN.search(text) is not None


def combining_class(code: int) -> int:
    added = COMBINING_CLASS_ADDED.get(code)
    return added if added is not None else unicodedata.combining(chr(code))


def starts_segment(character: str) -> bool:
    """A new segment starts before `character`: it never composes with or reorders against what precedes it."""
    code = ord(character)
    return code < 0x80 or (combining_class(code) == 0 and code not in _NOT_QUICK_YES)


def _decompose(text: str) -> list[int]:
    codes = []
    for character in text:
        added = DECOMPOSITION_ADDED.get(ord(character))
        if added is not None:
            codes.extend(added)
        else:
            codes.extend(ord(part) for part in unicodedata.normalize("NFD", character))
    # Canonical ordering: stable sort of each run of non-starters by combining class.
    start = 0
    while start < len(codes):
        if combining_class(codes[start]) == 0:
            start += 1
            continue
        end = start
        while end < len(codes) and combining_class(codes[end]) != 0:
            end += 1
        codes[start:end] = sorted(codes[start:end], key=combining_class)
        start = end
    return codes


def _compose_pair(first: int, second: int) -> int | None:
    added = COMPOSITION_ADDED.get((first, second))
    if added is not None:
        return added
    if unicodedata.category(chr(first)) == "Cn" or unicodedata.category(chr(second)) == "Cn":
        return None
    composed = unicodedata.normalize("NFC", chr(first) + chr(second))
    return ord(composed) if len(composed) == 1 else None


def nfc_with_added_characters(text: str) -> str:
    """NFC under Unicode 17.0 tables: decomposition, canonical ordering, canonical composition (UAX #15)."""
    codes = _decompose(text)
    if not codes:
        return ""
    starter_position = 0
    starter = codes[0]
    last_class = combining_class(starter)
    if last_class != 0:
        # A text that starts with a non-starter has nothing to compose with.
        last_class = 256
    kept = 1
    for code in codes[1:]:
        code_class = combining_class(code)
        composite = _compose_pair(starter, code)
        if composite is not None and (last_class < code_class or last_class == 0):
            codes[starter_position] = composite
            starter = composite
            continue
        if code_class == 0:
            starter_position = kept
            starter = code
        last_class = code_class
        codes[kept] = code
        kept += 1
    return "".join(chr(code) for code in codes[:kept])


def nfc(text: str) -> str:
    """NFC of `text` under the Rust build's Unicode 17.0 tables."""
    if not _has_added_character(text):
        return unicodedata.normalize("NFC", text)
    return nfc_with_added_characters(text)


@dataclass(frozen=True)
class NormalizedText:
    """The NFC text handed to the tokenizer and the map between its bytes and the raw source bytes.

    `segments` is `None` when NFC leaves the whole text unchanged: raw and NFC offsets are then equal.
    Otherwise it is `[S, 5]`: raw start, raw end, NFC start, NFC end, unchanged (1) or changed (0).
    """

    raw: bytes
    text: str
    encoded: bytes
    segments: np.ndarray | None

    def to_raw(self, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raw byte spans of NFC byte spans `[starts, ends)`, and whether each was moved outward."""
        if self.segments is None:
            return starts.copy(), ends.copy(), np.zeros(starts.shape, dtype=bool)
        return _map(self.segments, starts, ends, source=2, target=0, other_length=len(self.raw))

    def to_normalized(self, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """NFC byte spans of raw byte spans `[starts, ends)`, and whether each was moved outward."""
        if self.segments is None:
            return starts.copy(), ends.copy(), np.zeros(starts.shape, dtype=bool)
        return _map(self.segments, starts, ends, source=0, target=2, other_length=len(self.encoded))


def _map(segments, starts, ends, source, target, other_length):
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    source_start, source_end = segments[:, source], segments[:, source + 1]
    target_start, target_end = segments[:, target], segments[:, target + 1]
    unchanged = segments[:, 4] == 1
    count = len(segments)
    # Start: the segment whose range contains the offset; the text length maps to the other length.
    index = np.searchsorted(source_end, starts, side="right")
    inside = index < count
    at = np.minimum(index, count - 1)
    mapped_start = np.where(
        unchanged[at], target_start[at] + (starts - source_start[at]), target_start[at]
    )
    mapped_start = np.where(inside, mapped_start, other_length)
    start_widened = inside & ~unchanged[at] & (starts != source_start[at])
    # End: the segment that ends at or after the offset and starts before it; offset 0 maps to 0.
    index = np.minimum(np.searchsorted(source_end, ends, side="left"), count - 1)
    mapped_end = np.where(unchanged[index], target_start[index] + (ends - source_start[index]), target_end[index])
    end_widened = ~unchanged[index] & (ends != source_end[index])
    zero = ends == 0
    mapped_end = np.where(zero, 0, mapped_end)
    end_widened &= ~zero
    return mapped_start, mapped_end, start_widened | end_widened


def normalize(raw: str) -> NormalizedText:
    """NFC of `raw` piece by piece with the raw ↔ NFC byte map (Rust `normalize_nfc`)."""
    raw_bytes = raw.encode("utf-8")
    if not _has_added_character(raw) and unicodedata.is_normalized("NFC", raw):
        # Every piece is unchanged, so the pieces form one run and the map is the identity.
        return NormalizedText(raw_bytes, raw, raw_bytes, None)
    segments = []
    parts = []
    normalized_length = 0
    raw_offset = 0
    piece_start_char = 0
    piece_start_byte = 0

    def push(piece: str, raw_start: int, raw_end: int):
        nonlocal normalized_length
        normalized = nfc(piece)
        encoded = normalized.encode("utf-8")
        unchanged = normalized == piece
        start = normalized_length
        normalized_length += len(encoded)
        parts.append(normalized)
        if unchanged and segments and segments[-1][4] == 1:
            segments[-1][1] = raw_end
            segments[-1][3] = normalized_length
        else:
            segments.append([raw_start, raw_end, start, normalized_length, int(unchanged)])

    for index, character in enumerate(raw):
        if index > piece_start_char and starts_segment(character):
            push(raw[piece_start_char:index], piece_start_byte, raw_offset)
            piece_start_char = index
            piece_start_byte = raw_offset
        raw_offset += len(character.encode("utf-8"))
    if piece_start_char < len(raw):
        push(raw[piece_start_char:], piece_start_byte, raw_offset)
    text = "".join(parts)
    return NormalizedText(raw_bytes, text, text.encode("utf-8"), np.array(segments, dtype=np.int64).reshape(-1, 5))

