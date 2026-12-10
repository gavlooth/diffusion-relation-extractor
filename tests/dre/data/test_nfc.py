"""NFC with the raw ↔ NFC byte map, under the Rust build's Unicode 17.0 tables."""

import random
import unicodedata

import numpy as np

from dre.data.nfc import nfc_with_added_characters, normalize, starts_segment

# Characters that compose, reorder or decompose under NFC, mixed with plain ones.
_ALPHABET = (
    "aeiouAEOcnsSz ."
    "\u0300\u0301\u0302\u0303\u0308\u0323\u0327\u031b\u0345\u0342"  # Latin/Greek combining marks
    "\u03b1\u03c9\u1f00"  # Greek
    "\u1100\u1161\u11a8\uac00"  # Hangul jamo and a syllable
    "\u0928\u093c\u0915\u0937"  # Devanagari nukta
    "\u0bc6\u0bbe\u0bd7"  # Tamil two-part vowels
    "\ufb2a\u212b\uf900\u0344\u0958"  # singletons and non-starter decompositions
    "\u05e9\u05c1\u05bc"  # Hebrew points
)


def _random_texts(count, seed=0):
    generator = random.Random(seed)
    return ["".join(generator.choice(_ALPHABET) for _ in range(generator.randint(0, 12))) for _ in range(count)]


def test_the_composition_algorithm_equals_python_nfc_on_characters_both_tables_know():
    for text in _random_texts(3000):
        assert nfc_with_added_characters(text) == unicodedata.normalize("NFC", text), repr(text)


def test_characters_added_after_unicode_15_compose_as_in_unicode_17():
    # Gurung Khema (Unicode 16): U+1611E U+1611E U+1611F has the canonical composite U+16126.
    assert normalize("x\U0001611E\U0001611E\U0001611F").text == "x\U00016126"
    # Tulu-Tigalari (Unicode 16): U+113C2 U+113C9 composes to U+113C8.
    assert normalize("\U000113C2\U000113C9").text == "\U000113C8"
    assert not starts_segment("\U0001611F")


def test_piecewise_nfc_equals_whole_text_nfc_and_the_map_is_monotone():
    for text in _random_texts(3000, seed=1):
        normalized = normalize(text)
        assert normalized.text == unicodedata.normalize("NFC", text), repr(text)
        if normalized.segments is None:
            continue
        segments = normalized.segments
        assert segments[0, 0] == 0 and segments[0, 2] == 0
        assert segments[-1, 1] == len(normalized.raw) and segments[-1, 3] == len(normalized.encoded)
        assert (segments[1:, 0] == segments[:-1, 1]).all() and (segments[1:, 2] == segments[:-1, 3]).all()
        for raw_start, raw_end, start, end, unchanged in segments:
            if unchanged:
                assert normalized.raw[raw_start:raw_end] == normalized.encoded[start:end]


def test_an_offset_inside_a_changed_piece_moves_outward_and_is_marked():
    text = "Se\u0301gole\u0300ne"  # two decomposed accents
    normalized = normalize(text)
    assert normalized.text == "S\u00e9gol\u00e8ne"
    # "é" is bytes [1, 3) of the NFC text and bytes [1, 4) of the raw text; "ol" and "n" map byte for byte.
    start, end, widened = normalized.to_raw(np.array([1, 0, 4]), np.array([3, 1, 9]))
    assert start.tolist() == [1, 0, 5] and end.tolist() == [4, 1, 11]
    assert not widened.any()
    # Raw "e" alone, without its accent, lies inside the changed piece "e◌́".
    start, end, widened = normalized.to_normalized(np.array([1]), np.array([2]))
    assert (start.tolist(), end.tolist(), widened.tolist()) == ([1], [3], [True])


def test_text_already_in_nfc_maps_every_offset_to_itself():
    normalized = normalize("Zürich – 東京 \U0001F600")
    assert normalized.segments is None
    start, end, widened = normalized.to_raw(np.array([0, 2]), np.array([2, 5]))
    assert start.tolist() == [0, 2] and end.tolist() == [2, 5] and not widened.any()
