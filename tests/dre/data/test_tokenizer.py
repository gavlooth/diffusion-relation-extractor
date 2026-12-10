"""Tokenizer offsets, on the Rust build's fixture model (`rust/crates/dre-text/tests/fixtures`).

Same expectations as the Rust test `tokenizer_contract`.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from dre.data.tokenizer import Tokenizer, _pieces_from_proto

FIXTURES = Path(__file__).resolve().parents[3] / "rust/crates/dre-text/tests/fixtures"


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer(FIXTURES / "fixture_unigram_4099.json")


def _tile_the_raw_text(tokenizer, raw):
    tokens = tokenizer.encode(raw)
    position = 0
    for start, end in zip(tokens.raw_start.tolist(), tokens.raw_end.tolist()):
        if start == end:
            assert start == position, "the empty span of a byte piece sits at its character start"
        else:
            assert start == position, f"raw spans are contiguous in {raw!r}"
            position = end
    assert position == len(raw.encode())
    return tokens


def test_whitespace_is_neither_collapsed_nor_stripped(tokenizer):
    for text in ["  two leading spaces", "trailing  ", "a  b   c", "tab\tand\nnewline\r\n", "   ",
                 "\u3000ideographic space", ""]:
        tokens = _tile_the_raw_text(tokenizer, text)
        assert (len(tokens) == 0) == (text == "")
    first = tokenizer.encode("Alice").ids[0]
    assert not tokenizer.processor.id_to_piece(int(first)).startswith("\u2581"), "no dummy prefix"


def test_decomposed_input_is_tokenized_in_nfc_with_raw_offsets(tokenizer):
    raw = "Se\u0301gole\u0300ne"
    tokens = _tile_the_raw_text(tokenizer, raw)
    assert tokens.raw_end[-1] == len(raw.encode())
    assert tokens.ids.tolist() == tokenizer.encode("S\u00e9gol\u00e8ne").ids.tolist()


def test_byte_pieces_of_one_character_follow_the_sentencepiece_span_rule(tokenizer):
    tokens = _tile_the_raw_text(tokenizer, "x\U00010000")
    pieces = [tokenizer.processor.id_to_piece(int(index)) for index in tokens.ids]
    byte_positions = [index for index, piece in enumerate(pieces) if piece.startswith("<0x")]
    assert [pieces[index] for index in byte_positions] == ["<0xF0>", "<0x90>", "<0x80>", "<0x80>"]
    spans = list(zip(tokens.raw_start[byte_positions].tolist(), tokens.raw_end[byte_positions].tolist()))
    assert spans == [(1, 1), (1, 1), (1, 1), (1, 5)]


def test_special_tokens_never_come_from_the_text(tokenizer):
    tokens = tokenizer.encode("<doc> <bos> <pad>")
    assert not set(tokens.ids.tolist()) & {0, 1, 2, 3, 4}
    assert tokenizer.pad_id == 3


def test_a_literal_whitespace_piece_character_keeps_its_own_raw_bytes(tokenizer):
    raw = "a\u2581b a"
    tokens = _tile_the_raw_text(tokenizer, raw)
    rebuilt = b"".join(raw.encode()[start:end] for start, end in zip(tokens.raw_start, tokens.raw_end))
    assert rebuilt == raw.encode()


def test_spans_from_piece_lengths_equal_sentencepiece_spans(tokenizer):
    lines = (FIXTURES / "regression_samples.tsv").read_text().splitlines()
    texts = [line.split("\t")[-1] for line in lines] + ["x\U00010000\U00010001 \u00e9\U0001F468\u200d\U0001F469"]
    for text in texts:
        if "\u2581" in text or not text:
            continue
        ids, begins, ends = _pieces_from_proto(tokenizer.processor.encode(text, out_type="serialized_proto"))
        fast_begins, fast_ends = tokenizer._spans(np.array(ids, dtype=np.int64))
        assert fast_begins.tolist() == begins and fast_ends.tolist() == ends, text


def test_a_model_that_differs_from_its_config_is_refused(tmp_path):
    shutil.copy(FIXTURES / "fixture_unigram_4099.model", tmp_path / "fixture_unigram_4099.model")
    config = json.loads((FIXTURES / "fixture_unigram_4099.json").read_text())
    config["vocab_sha256"] = "0" * 64
    (tmp_path / "tokenizer.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="vocab sha256 mismatch"):
        Tokenizer(tmp_path / "tokenizer.json")
