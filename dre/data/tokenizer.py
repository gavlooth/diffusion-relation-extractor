"""The SentencePiece tokenizer of a snapshot, used as the Rust build uses it.

Mirrors `rust/crates/dre-text/src/tokenizer_sentencepiece.rs` and `rust/src/text.rs` (`TokenizedSource`); see
`docs/references/tokenizer.md`. What Rust does, and so what this does:

- the source text is put in NFC (`dre.data.nfc`) and SentencePiece encodes the NFC text with the model's own
  settings: no BOS or EOS, no sampling. Token ids are exactly SentencePiece's; no special token is added. Batch
  padding uses the id of `<pad>`;
- each piece's byte span in the NFC text is SentencePiece's own (for a character encoded as byte pieces, every
  piece but the last has the empty span at the character start, the last spans the whole character), mapped to
  raw source bytes through the NFC alignment map;
- the model is accepted only when its sha256, vocabulary sha256, size and special tokens equal the
  `tokenizer.json` beside it;
- the project pins SentencePiece 0.2.1, the release the Rust build vendors. In 0.2.1 the unigram search
  (`EncodeOptimized`, `src/unigram_model.cc`) adds a piece score to the path score in 64 bits (the score is the
  `double` of `IsUserDefined ? length * max_score_ - 0.1 : score`) and compares it with the stored 32-bit path
  score; 0.2.3 adds and compares in 32 bits. Two segmentations whose 32-bit path scores tie then split
  differently (`CCC`: 0.2.1 gives `CC C`, 0.2.3 `C CC`; 1 of the 1960 documents of `cases/data/tokens`). Either
  release tokenizes correctly; only 0.2.1 gives the Rust build's ids in such ties.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece

from dre.data.nfc import NormalizedText, normalize

_WHITESPACE_PIECE = "\u2581"
# `ModelProto.SentencePiece.Type` values, as written into the vocabulary checksum.
_NORMAL, _UNKNOWN, _CONTROL, _UNUSED, _BYTE = 1, 2, 3, 5, 6


@dataclass(frozen=True)
class TokenizedText:
    """Token ids of one source text and each token's raw byte span `[raw_start, raw_end)`."""

    normalized: NormalizedText
    ids: np.ndarray
    raw_start: np.ndarray
    raw_end: np.ndarray

    def __len__(self) -> int:
        return int(self.ids.shape[0])


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7


def _skip_field(data: bytes, offset: int, wire_type: int) -> int:
    if wire_type == 0:
        return _read_varint(data, offset)[1]
    if wire_type == 2:
        length, offset = _read_varint(data, offset)
        return offset + length
    if wire_type == 5:
        return offset + 4
    if wire_type == 1:
        return offset + 8
    raise ValueError(f"unexpected protobuf wire type {wire_type}")


def _pieces_from_proto(data: bytes) -> tuple[list[int], list[int], list[int]]:
    """Ids and NFC byte spans from a serialized `SentencePieceText` (pieces: field 2; id 2, begin 4, end 5)."""
    ids, begins, ends = [], [], []
    offset = 0
    while offset < len(data):
        key, offset = _read_varint(data, offset)
        if key >> 3 != 2 or key & 7 != 2:
            offset = _skip_field(data, offset, key & 7)
            continue
        length, offset = _read_varint(data, offset)
        stop = offset + length
        piece_id = begin = end = 0
        while offset < stop:
            field_key, offset = _read_varint(data, offset)
            field, wire_type = field_key >> 3, field_key & 7
            if wire_type == 0 and field in (2, 4, 5):
                value, offset = _read_varint(data, offset)
                if field == 2:
                    piece_id = value
                elif field == 4:
                    begin = value
                else:
                    end = value
            else:
                offset = _skip_field(data, offset, wire_type)
        ids.append(piece_id)
        begins.append(begin)
        ends.append(end)
    return ids, begins, ends


class Tokenizer:
    """The model named by a `tokenizer.json`, checked against it."""

    def __init__(self, config_path: str | Path):
        config_path = Path(config_path)
        config = json.loads(config_path.read_text())
        model_bytes = (config_path.parent / config["model_file"]).read_bytes()
        model_sha256 = hashlib.sha256(model_bytes).hexdigest()
        if model_sha256 != config["model_sha256"]:
            raise ValueError(f"model sha256 mismatch: config {config['model_sha256']}, model {model_sha256}")
        self.processor = sentencepiece.SentencePieceProcessor(model_proto=model_bytes)
        size = self.processor.get_piece_size()
        if size != config["vocab_size"]:
            raise ValueError(f"vocab size {size}, config says {config['vocab_size']}")
        pieces = [self.processor.id_to_piece(index) for index in range(size)]
        kinds = np.full(size, _NORMAL, dtype=np.int64)
        for index in range(size):
            if self.processor.is_byte(index):
                kinds[index] = _BYTE
            elif self.processor.is_control(index):
                kinds[index] = _CONTROL
            elif self.processor.is_unknown(index):
                kinds[index] = _UNKNOWN
            elif self.processor.is_unused(index):
                kinds[index] = _UNUSED
        digest = hashlib.sha256()
        for piece, kind in zip(pieces, kinds):
            encoded = piece.encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "little") + encoded + bytes([int(kind)]))
        if digest.hexdigest() != config["vocab_sha256"]:
            raise ValueError(f"vocab sha256 mismatch: config {config['vocab_sha256']}, model {digest.hexdigest()}")
        for index, token in enumerate(config["special_tokens"]):
            if pieces[index] != token or kinds[index] not in (_CONTROL, _UNKNOWN):
                raise ValueError(f"special tokens: id {index} should be {token}, model has {pieces[index]!r}")
        self.pad_id = pieces.index("<pad>")
        self.model_sha256 = model_sha256
        self.vocab_size = size
        self._is_byte = kinds == _BYTE
        self._byte_value = np.array(
            [int(piece[3:5], 16) if kind == _BYTE else 0 for piece, kind in zip(pieces, kinds)], dtype=np.int64
        )
        # Bytes of the NFC text one piece covers, when the text holds no literal U+2581: each `▁` stands for one
        # space. Byte pieces count one byte here; their spans are set by the byte-piece rule in `encode`.
        self._surface_bytes = np.array(
            [1 if kind == _BYTE else len(piece.encode("utf-8")) - 2 * piece.count(_WHITESPACE_PIECE)
             for piece, kind in zip(pieces, kinds)],
            dtype=np.int64,
        )

    def encode(self, text: str) -> TokenizedText:
        normalized = normalize(text)
        if not normalized.text:
            empty = np.zeros(0, dtype=np.int64)
            return TokenizedText(normalized, empty, empty, empty)
        if _WHITESPACE_PIECE in normalized.text:
            # A literal U+2581 and an escaped space are the same piece character; read SentencePiece's own spans.
            ids, begins, ends = _pieces_from_proto(
                self.processor.encode(normalized.text, out_type="serialized_proto")
            )
            ids = np.array(ids, dtype=np.int64)
            begins = np.array(begins, dtype=np.int64)
            ends = np.array(ends, dtype=np.int64)
        else:
            ids = np.array(self.processor.encode(normalized.text), dtype=np.int64)
            begins, ends = self._spans(ids)
        raw_start, raw_end, _ = normalized.to_raw(begins, ends)
        return TokenizedText(normalized, ids, raw_start, raw_end)

    def _spans(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """SentencePiece's NFC byte spans from the piece lengths (pieces tile the NFC text in order)."""
        lengths = self._surface_bytes[ids]
        ends = np.cumsum(lengths)
        begins = ends - lengths
        is_byte = self._is_byte[ids]
        if not is_byte.any():
            return begins, ends
        # Byte pieces of one character: all but the last get the empty span at the character start, the last
        # spans the whole character.
        continuation = is_byte & ((self._byte_value[ids] & 0xC0) == 0x80)
        lead = is_byte & ~continuation
        positions = np.arange(len(ids))
        character_first = np.maximum.accumulate(np.where(lead, positions, -1))
        character_start = begins[np.maximum(character_first, 0)]
        next_continues = np.append(continuation[1:], False)
        last_of_character = is_byte & ~next_continues
        begins = np.where(is_byte, character_start, begins)
        ends = np.where(is_byte & ~last_of_character, character_start, ends)
        return begins, ends


def check_tokenizer(tokenizer: Tokenizer, config: dict) -> None:
    """Verify that source and definition token IDs have the meaning the weights were trained with."""
    text = config["text"]
    expected = text["tokenizer_model_sha256"]
    if tokenizer.model_sha256 != expected:
        raise ValueError(f"tokenizer model sha256 differs from the model config: {tokenizer.model_sha256}, expected {expected}")
    expected = text["vocab_size"]
    if tokenizer.vocab_size != expected:
        raise ValueError(f"tokenizer vocab size differs from the model config: {tokenizer.vocab_size}, expected {expected}")
