"""Same-entity linking with H176's separate readings of vectors and plain numbers.

The wider, group-normalised trunk contains the snapshot's two hidden layers as
its first group. New connections into that group start at zero on warm load.
See `docs/references/linker_inputs.md`.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import heapq
import unicodedata
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor

DISTANCE_BUCKETS = 14
LEXICAL_FEATURES = 4 + DISTANCE_BUCKETS + 6
LEARNED_OUTPUT_WIDTH = 512
_OTHER_ALNUM = "345 363-36f 5b0-5bd 5bf 5c1-5c2 5c4-5c5 5c7 610-61a 64b-657 659-65f 670 6d6-6dc 6e1-6e8 6ed 711-73f 7a6-7b0 816-817 81b-82c 88f 897 8d4-8df 8e3-8e9 8f0-93b 93e-94c 94e-94f 955-963 981-983 9be-9c4 9c7-9c8 9cb-9cc 9d7 9e2-9e3 a01-a03 a3e-a42 a47-a48 a4b-a4c a51 a70-a75 a81-a83 abe-ac5 ac7-ac9 acb-acc ae2-ae3 afa-afc b01-b03 b3e-b44 b47-b48 b4b-b4c b56-b57 b62-b63 b82 bbe-bc2 bc6-bc8 bca-bcc bd7 c00-c04 c3e-c44 c46-c48 c4a-c4c c55-c56 c5c c62-c63 c81-c83 cbe-cc4 cc6-cc8 cca-ccc cd5-cd6 cdc ce2-ce3 cf3 d00-d03 d3e-d44 d46-d48 d4a-d4c d57-d63 d81-d83 dcf-dd4 dd6 dd8-ddf df2-df3 e31-e3a e4d eb1-eb9 ebb-ebc ecd f71-f83 f8d-f97 f99-fbc 102b-1036 1038 103b-103e 1056-109d 1712-1713 1732-1733 1752-1753 1772-1773 17b6-17c8 1885-18a9 1920-192b 1930-1938 1a17-1a1b 1a55-1a5e 1a61-1a74 1abf-1ac0 1acc-1ace 1b00-1b04 1b35-1b43 1b80-1ba9 1bac-1bad 1be7-1bf1 1c24-1c36 1c89-1c8a 1dd3-1df4 24b6-24e9 2de0-2dff a674-a67b a69e-a69f a7cb-a7dc a7f1-a802 a80b-a827 a880-a8c3 a8c5 a8ff-a92a a947-a952 a980-a983 a9b4-a9bf a9e5 aa29-aa36 aa43-aa4d aa7b-aabe aaeb-aaef aaf5 abe3-abea fb1e 10376-1037a 105c0-105f3 10940-10959 10a01-10a03 10a05-10a06 10a0c-10a0f 10d24-10d27 10d40-10d65 10d69 10d6f-10d85 10eab-10eac 10ec2-10ec7 10efa-10efc 11000-11045 11073-11074 11080-110b8 110c2 11100-11132 11145-11146 11180-111bf 111ce-111cf 1122c-11234 11237 1123e-11241 112df-112e8 11300-11303 1133e-11344 11347-11348 1134b-1134c 11357 11362-11363 11380-11389 1138b 1138e 11390-113b5 113b7-113c0 113c2 113c5 113c7-113ca 113cc-113cd 113d1 113d3 11435-11441 11443-11445 114b0-114c1 115af-115b5 115b8-115be 115dc-115dd 11630-1163e 11640 116ab-116b5 116d0-116e3 1171d-1172a 1182c-11838 11930-11935 11937-11938 1193b-1193c 11940-11942 119d1-119d7 119da-119df 119e4 11a01-11a0a 11a35-11a3e 11a51-11a97 11b60-11b67 11bc0-11be0 11bf0-11bf9 11c2f-11c36 11c38-11c3e 11c92-11ca7 11ca9-11cb6 11d31-11d36 11d3a 11d3c-11d3d 11d3f-11d41 11d43 11d47 11d8a-11d8e 11d90-11d91 11d93-11d96 11db0-11ddb 11de0-11de9 11ef3-11ef6 11f00-11f03 11f34-11f3a 11f3e-11f40 13460-143fa 16100-1612e 16130-16139 16d40-16d6c 16d70-16d79 16ea0-16eb8 16ebb-16ed3 16f4f-16f87 16f8f-16f92 16ff0-16ff6 187f8-187ff 18cff-18d1e 18d80-18df2 1bc9e 1ccf0-1ccf9 1e000-1e006 1e008-1e018 1e01b-1e021 1e023-1e024 1e026-1e02a 1e08f 1e5d0-1e5ed 1e5f0-1e5fa 1e6c0-1e6de 1e6e0-1e6f5 1e6fe-1e6ff 1e947 1f130-1f149 1f150-1f169 1f170-1f189 2b73a-2b73f 2cea2-2cead 2ebf0-2ee5d 323b0-33479"
_OTHER_ALNUM_RANGES = tuple(
    (int(part.split("-")[0], 16), int(part.split("-")[-1], 16))
    for part in _OTHER_ALNUM.split()
)
_NEW_CASE_FOLDS = {
    0x1C89: "\u1c8a", 0xA7CB: "\u0264", 0xA7CC: "\ua7cd", 0xA7DA: "\ua7db", 0xA7DC: "\u019b",
    **{code: chr(code + 0x20) for code in range(0x10D50, 0x10D66)},
}
_NEW_UPPERCASE = {0x1C89, 0xA7CB, 0xA7CC, 0xA7CE, 0xA7D2, 0xA7D4, 0xA7DA, 0xA7DC,
                  *range(0x10D50, 0x10D66), *range(0x16EA0, 0x16EB9)}
_NEW_NUMERIC = ((0x10D40, 0x10D49), (0x116D0, 0x116E3), (0x11BF0, 0x11BF9),
                (0x11DE0, 0x11DE9), (0x16130, 0x16139), (0x16D70, 0x16D79),
                (0x16FF4, 0x16FF6), (0x1CCF0, 0x1CCF9), (0x1E5F1, 0x1E5FA))


def _fold(text: str) -> str:
    return "".join(_NEW_CASE_FOLDS.get(ord(char), char.casefold()) for char in text)

@dataclass(frozen=True)
class LinkMention:
    """One raw mention and its token interval in a physical source row."""

    row: int
    document: int
    token_start: int
    token_end: int
    byte_start: int
    byte_end: int
    text: str

    def __post_init__(self) -> None:
        if self.token_start < 0 or self.token_end <= self.token_start:
            raise ValueError("mention token span must be nonempty")
        if self.byte_start < 0 or self.byte_end <= self.byte_start:
            raise ValueError("mention byte span must be nonempty")

    @classmethod
    def from_raw_span(cls, row: int, document: int, first_token: int, source_text: str,
                      covers: Iterable[tuple[int, int]], span: tuple[int, int]) -> "LinkMention | None":
        """Map a half-open UTF-8 byte span to all overlapping source tokens, as Rust does."""
        start, end = span
        encoded = source_text.encode("utf-8")
        if start < 0 or start >= end or end > len(encoded):
            return None
        try:
            surface = encoded[start:end].decode("utf-8")
        except UnicodeDecodeError:
            return None
        # Nonempty token covers overlap the mention strictly; empty byte-fallback covers
        # at a character start are included when that byte lies inside the mention.
        covered = []
        for index, (left, right) in enumerate(covers):
            if (start <= left < end) if left == right else (left < end and right > start):
                covered.append(index)
        if not covered:
            return None
        return cls(row, document, first_token + covered[0], first_token + covered[-1] + 1,
                   start, end, surface)


@dataclass(frozen=True)
class LinkBatch:
    mentions: tuple[LinkMention, ...]
    pairs: tuple[tuple[int, int], ...]

    @classmethod
    def within_documents(cls, mentions: Sequence[LinkMention]) -> "LinkBatch":
        groups: dict[tuple[int, int], list[int]] = {}
        for i, mention in enumerate(mentions):
            groups.setdefault((mention.row, mention.document), []).append(i)
        pairs = [(members[i], members[j]) for members in groups.values()
                 for i in range(len(members)) for j in range(i + 1, len(members))]
        return cls(tuple(mentions), tuple(pairs))

    @classmethod
    def with_pairs(cls, mentions: Sequence[LinkMention], pairs: Iterable[tuple[int, int]]) -> "LinkBatch":
        result = []
        seen = set()
        for a, b in pairs:
            if not (0 <= a < len(mentions) and 0 <= b < len(mentions)):
                raise ValueError(f"pair {(a, b)} names a missing mention")
            if a == b:
                raise ValueError("a mention cannot link to itself")
            if (mentions[a].row, mentions[a].document) != (mentions[b].row, mentions[b].document):
                raise ValueError(f"pair {(a, b)} crosses documents")
            pair = (min(a, b), max(a, b))
            if pair in seen:
                raise ValueError(f"repeated pair {pair}")
            seen.add(pair)
            result.append(pair)
        return cls(tuple(mentions), tuple(result))

def _alphanumeric(char: str) -> bool:
    """Rust `char::is_alphanumeric`: Unicode letters, numbers, and Alphabetic marks."""
    code = ord(char)
    if unicodedata.category(char)[0] in "LN":
        return True
    index = bisect_right(_OTHER_ALNUM_RANGES, (code, 0x110000)) - 1
    return index >= 0 and _OTHER_ALNUM_RANGES[index][0] <= code <= _OTHER_ALNUM_RANGES[index][1]


def _white_space(char: str) -> bool:
    """Unicode White_Space, matching Rust `char::is_whitespace` (not Python's extra C0 separators)."""
    code = ord(char)
    return code in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000) or 0x2000 <= code <= 0x200A


def _is_numeric(char: str) -> bool:
    code = ord(char)
    return char.isnumeric() or any(first <= code <= last for first, last in _NEW_NUMERIC)


def _is_upper(char: str) -> bool:
    return char.isupper() or ord(char) in _NEW_UPPERCASE


def _text_metadata(text: str) -> dict:
    folded = _fold(text)
    characters = list(folded)
    grams = {tuple(characters[i:i + 3]) for i in range(max(0, len(characters) - 2))}
    if len(characters) < 3:
        grams = {tuple(characters)}
    words_raw = [word for word in _split_text_words(text) if word]
    compact = "".join(char for char in characters if _alphanumeric(char))
    short = compact if len(words_raw) == 1 and len(compact) >= 2 else None
    initials = None
    if len(words_raw) >= 2:
        first = [word[0] for word in words_raw if word and _alphanumeric(word[0])]
        all_initials = _fold("".join(first))
        caps = _fold("".join(char for char in first if _is_upper(char) or _is_numeric(char)))
        initials = (all_initials, caps if len(caps) >= 2 else None)
    words = {word for word in _split_folded_words(folded) if word}
    char_set = set(compact)
    return {"folded": folded, "grams": grams, "short": short, "initials": initials,
            "compact": compact, "words": words, "characters": char_set}


def _split_text_words(text: str) -> list[str]:
    words, current = [], []
    for char in text:
        if _white_space(char) or char == "-":
            if current:
                words.append("".join(current)); current = []
        else:
            current.append(char)
    if current:
        words.append("".join(current))
    return words


def _split_folded_words(text: str) -> list[str]:
    words, current = [], []
    for char in text:
        if _alphanumeric(char):
            current.append(char)
        elif current:
            words.append("".join(current)); current = []
    if current:
        words.append("".join(current))
    return words


def _jaccard(a: set, b: set, empty: float = 0.0) -> float:
    if not a and not b:
        return empty
    return len(a & b) / len(a | b)


def _interval_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return intersection / (max(a[1], b[1]) - min(a[0], b[0])) if intersection else 0.0


def _distance_bucket(gap: int) -> int:
    if gap <= 4:
        return gap
    return min(gap.bit_length() + 2, DISTANCE_BUCKETS - 1)


def _features_from_metadata(a: LinkMention, b: LinkMention, ta: dict, tb: dict) -> list[float]:
    same_folded = ta["folded"] == tb["folded"]
    values = [float(a.text == b.text), float(same_folded),
              _jaccard(ta["grams"], tb["grams"], float(same_folded))]
    def abbreviates(short, initials):
        return short is not None and initials is not None and (short == initials[0] or (initials[1] is not None and short == initials[1]))
    values.append(float(abbreviates(ta["short"], tb["initials"]) or abbreviates(tb["short"], ta["initials"])))
    gap = max(0, max(a.token_start, b.token_start) - min(a.token_end, b.token_end))
    values.extend(float(i == _distance_bucket(gap)) for i in range(DISTANCE_BUCKETS))
    values.extend((_interval_iou((a.token_start, a.token_end), (b.token_start, b.token_end)),
                   _interval_iou((a.byte_start, a.byte_end), (b.byte_start, b.byte_end)),
                   float(a.token_start == b.token_start and a.token_end == b.token_end and a.token_end - a.token_start == 1),
                   float(bool(ta["compact"]) and ta["compact"] == tb["compact"]),
                   _jaccard(ta["words"], tb["words"]), _jaccard(ta["characters"], tb["characters"])))
    return values


def pair_text_features(a: LinkMention, b: LinkMention) -> list[float]:
    """The symmetric 24 plain-number features computed by Rust `MentionText`."""
    return _features_from_metadata(a, b, _text_metadata(a.text), _text_metadata(b.text))


def mention_vectors(source: torch.Tensor, mentions: Sequence[LinkMention]) -> torch.Tensor:
    """Pool `[B,T,H]` into `[N,3H]`: first, last and strict-interior mean (zero for ≤2 tokens)."""
    if not mentions:
        return source.new_empty((0, source.shape[-1] * 3))
    rows, tokens, _ = source.shape
    vectors = []
    for m in mentions:
        if m.row >= rows or m.token_end > tokens:
            raise ValueError("mention lies outside source tensor")
        span = source[m.row, m.token_start:m.token_end]
        interior = span[1:-1].mean(0) if span.shape[0] > 2 else source.new_zeros(source.shape[-1])
        vectors.append(torch.cat((span[0], span[-1], interior)))
    return torch.stack(vectors)


class GroupLayerNorm(nn.Module):
    """Independent LayerNorm over consecutive groups, with a gain and bias per unit."""

    def __init__(self, width: int, group_width: int):
        super().__init__()
        self.group_width = group_width
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        groups = x.unflatten(-1, (-1, self.group_width))
        normalised = F.layer_norm(groups, (self.group_width,), eps=1e-5).flatten(-2)
        return normalised * self.weight + self.bias


class LinkTrunk(nn.Module):
    """H176's wide layers, split into matrix blocks to retain snapshot parameter shapes."""

    def __init__(self, input_width: int, kind_width: int, hidden_width: int):
        super().__init__()
        joined = input_width + kind_width
        self.width = ((joined + hidden_width - 1) // hidden_width) * hidden_width
        extra = self.width - hidden_width
        self.first = nn.Linear(input_width, hidden_width)
        self.first_norm = nn.LayerNorm(hidden_width, eps=1e-5)
        self.second = nn.Linear(hidden_width, hidden_width)
        self.second_norm = nn.LayerNorm(hidden_width, eps=1e-5)
        self.output = nn.Linear(hidden_width, 1)
        self.kind_to_first = nn.Linear(kind_width, hidden_width, bias=False)
        self.first_new = nn.Linear(joined, extra)
        self.first_new_norm = GroupLayerNorm(extra, hidden_width)
        self.new_to_second = nn.Linear(extra, hidden_width, bias=False)
        self.second_new = nn.Linear(self.width, extra)
        self.second_new_norm = GroupLayerNorm(extra, hidden_width)
        self.output_new = nn.Linear(extra, 1, bias=False)
        self.zero_new_connections()

    @torch.no_grad()
    def zero_new_connections(self) -> None:
        self.kind_to_first.weight.zero_()
        self.new_to_second.weight.zero_()
        self.output_new.weight.zero_()

    def forward(self, raw: torch.Tensor, kinds: torch.Tensor) -> torch.Tensor:
        first = self.first_norm(F.gelu(self.first(raw) + self.kind_to_first(kinds), approximate="none"))
        first_new = self.first_new_norm(F.gelu(self.first_new(torch.cat((raw, kinds), -1)), approximate="none"))
        second = self.second_norm(F.gelu(self.second(first) + self.new_to_second(first_new), approximate="none"))
        second_new = self.second_new_norm(F.gelu(self.second_new(torch.cat((first, first_new), -1)), approximate="none"))
        return (self.output(second) + self.output_new(second_new)).squeeze(-1)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        copy_linear_weight(self.first, tensors, "mlp.first.weight")
        copy_tensor(self.first.bias, tensors, "mlp.first.bias")
        for name, parameter in (("mlp.first_norm.gamma", self.first_norm.weight), ("mlp.first_norm.beta", self.first_norm.bias)):
            copy_tensor(parameter, tensors, name)
        copy_linear_weight(self.second, tensors, "mlp.second.weight")
        copy_tensor(self.second.bias, tensors, "mlp.second.bias")
        for name, parameter in (("mlp.second_norm.gamma", self.second_norm.weight), ("mlp.second_norm.beta", self.second_norm.bias)):
            copy_tensor(parameter, tensors, name)
        copy_linear_weight(self.output, tensors, "output.weight")
        copy_tensor(self.output.bias, tensors, "output.bias")
        self.zero_new_connections()


class SameEntityLinker(nn.Module):
    # Extra adaptation H176: a separate two-layer reading for each kind of plain number.
    kind_widths = {"text_match": 5, "overlap": 5, "token_gap": 1, "block_size": 18}
    text_match = (0, 1, 3, 20, 21)
    overlap = (2, 18, 19, 22, 23)

    def __init__(self, source_hidden: int, hidden_width: int = LEARNED_OUTPUT_WIDTH, pair_chunk: int = 4096):
        super().__init__()
        if source_hidden <= 0 or hidden_width <= 0 or pair_chunk <= 0:
            raise ValueError("linker widths and pair_chunk must be positive")
        self.source_hidden = source_hidden
        self.pair_chunk = pair_chunk
        self.block_exponent = nn.Parameter(torch.ones(3))
        self.widen_first = nn.ModuleDict({kind: nn.Linear(width, source_hidden) for kind, width in self.kind_widths.items()})
        self.widen_second = nn.ModuleDict({kind: nn.Linear(source_hidden, source_hidden) for kind in self.kind_widths})
        self.mlp = LinkTrunk(9 * source_hidden + LEXICAL_FEATURES, len(self.kind_widths) * source_hidden, hidden_width)

    def _read_vectors(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Read each block at its learned scale without squaring its original magnitude."""
        blocks = vectors.unflatten(-1, (3, self.source_hidden))
        largest = blocks.abs().amax(-1, keepdim=True)
        empty = largest == 0
        largest = torch.where(empty, torch.ones_like(largest), largest)
        unit = blocks / largest
        mean_square = unit.square().mean(-1, keepdim=True)
        unit_rms = torch.where(empty, torch.ones_like(mean_square), mean_square).sqrt()
        log_rho = largest.log() + unit_rms.log()
        exponent = self.block_exponent.view(1, 3, 1)
        scaled = (unit / unit_rms) * (log_rho * (1 - exponent)).exp()
        # At zero the old vectors are bit-for-bit unchanged, while their scale still trains.
        reading = torch.where(exponent == 0, blocks, scaled)
        scaled = reading.detach() + (scaled - scaled.detach())
        sizes = torch.cat((log_rho.squeeze(-1), empty.squeeze(-1).to(vectors.dtype)), -1)
        return scaled.flatten(-2), sizes

    @torch.no_grad()
    def project_exponents(self) -> None:
        """After each update, interpolate only between raw (0) and RMS-normalised (1)."""
        self.block_exponent.clamp_(0, 1)

    def forward(self, source: torch.Tensor, mentions: Sequence[LinkMention], pairs: Sequence[tuple[int, int]]) -> torch.Tensor:
        if source.ndim != 3 or source.shape[-1] != self.source_hidden:
            raise ValueError("source must have shape [rows, tokens, source_hidden]")
        batch = LinkBatch.with_pairs(mentions, pairs)
        if not batch.pairs:
            return source.new_empty((0,))
        used = sorted({index for pair in batch.pairs for index in pair})
        compact = {index: position for position, index in enumerate(used)}
        active = [batch.mentions[index] for index in used]
        vectors, sizes = self._read_vectors(mention_vectors(source, active))
        metadata = [_text_metadata(mention.text) for mention in active]
        logits = []
        for first in range(0, len(batch.pairs), self.pair_chunk):
            tile = [(compact[a], compact[b]) for a, b in batch.pairs[first:first + self.pair_chunk]]
            index_a = torch.tensor([a for a, _ in tile], device=source.device)
            index_b = torch.tensor([b for _, b in tile], device=source.device)
            left, right = vectors[index_a], vectors[index_b]
            symmetric = torch.cat((left + right, (left - right).abs(), left * right), dim=-1)
            lexical = source.new_tensor([_features_from_metadata(active[a], active[b], metadata[a], metadata[b]) for a, b in tile])
            sa, sb = sizes[index_a], sizes[index_b]
            gap = source.new_tensor([[max(0, max(active[a].token_start, active[b].token_start)
                                        - min(active[a].token_end, active[b].token_end))] for a, b in tile])
            reads = {
                "text_match": lexical[:, self.text_match],
                "overlap": lexical[:, self.overlap],
                "token_gap": gap.log1p(),
                "block_size": torch.cat((sa + sb, (sa - sb).abs(), sa * sb), -1),
            }
            kinds = [F.gelu(self.widen_second[kind](F.gelu(self.widen_first[kind](read), approximate="none")), approximate="none")
                     for kind, read in reads.items()]
            logits.append(self.mlp(torch.cat((symmetric, lexical), -1), torch.cat(kinds, -1)))
        return logits[0] if len(logits) == 1 else torch.cat(logits)

    def new_parameter_names(self) -> tuple[str, ...]:
        retained = {f"mlp.{layer}.{part}" for layer in ("first", "first_norm", "second", "second_norm", "output")
                    for part in ("weight", "bias")}
        return tuple(name for name, _ in self.named_parameters() if name not in retained)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        self.mlp.load_rust(tensors)
        with torch.no_grad():
            self.block_exponent.zero_()


def group_mentions(mentions: int, gains: Sequence[float]) -> list[int]:
    """Rust extraction's positive summed-`2p−1` greedy grouping, with deterministic tie order."""
    if len(gains) != mentions * (mentions - 1) // 2:
        raise ValueError("one gain is required for every unordered pair")
    def index(a: int, b: int) -> int:
        high = max(a, b)
        return high * (high - 1) // 2 + min(a, b)
    current = list(gains)
    parent = list(range(mentions))
    heap = []
    for right in range(1, mentions):
        for left in range(right):
            gain = current[index(left, right)]
            if gain > 0:
                heapq.heappush(heap, (-gain, left, right))
    while heap:
        neg_gain, left, right = heapq.heappop(heap)
        gain = -neg_gain
        if parent[left] != left or parent[right] != right or current[index(left, right)] != gain:
            continue
        parent[right] = left
        for other in range(mentions):
            if other == left or parent[other] != other:
                continue
            kept = index(left, other)
            combined = current[kept] + current[index(right, other)]
            current[kept] = combined
            if combined > 0:
                heapq.heappush(heap, (-combined, min(left, other), max(left, other)))
    groups = []
    for mention, root in enumerate(parent):
        groups.append(sum(parent[i] == i for i in range(mention)) if root == mention else groups[root])
    return groups


class LinkProbabilityCache:
    """Reuse inference probabilities across readouts; score edges touching newly active mentions."""

    def __init__(self) -> None:
        self.probabilities: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
        self.active: set[tuple[int, int]] = set()

    def prepare(self, linker: SameEntityLinker, source: torch.Tensor, mentions: Sequence[LinkMention]) -> None:
        by_span = {(mention.byte_start, mention.byte_end): index for index, mention in enumerate(mentions)}
        if len(by_span) != len(mentions):
            raise ValueError("active mention spans must be unique")
        spans = sorted(by_span)
        missing: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for span in spans:
            if span in self.active:
                continue
            for other in spans:
                if span == other:
                    continue
                pair = (span, other) if span < other else (other, span)
                if pair not in self.probabilities:
                    missing.add(pair)
        if missing:
            missing = sorted(missing)
            pairs = [(by_span[left], by_span[right]) for left, right in missing]
            with torch.no_grad():
                probabilities = linker(source, mentions, pairs).sigmoid().cpu().tolist()
            self.probabilities.update(zip(missing, probabilities))
        self.active = set(spans)

    def groups(self, spans: Sequence[tuple[int, int]]) -> list[int]:
        ordered = list(spans)
        if ordered != sorted(set(ordered)):
            raise ValueError("grouping spans must be unique and sorted")
        gains = []
        for right, b in enumerate(ordered):
            for a in ordered[:right]:
                pair = (a, b)
                if pair not in self.probabilities:
                    raise KeyError(f"missing link probability for {pair}")
                gains.append(2.0 * self.probabilities[pair] - 1.0)
        return group_mentions(len(ordered), gains)
