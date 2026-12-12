"""Four source-pointer potentials and their byte-boundary queries (`pointer.rs`).

Fields are subject start, subject end, object start, object end. Token logits are scaled dot products between a
learned slot query and source values, restricted to the slot's own document plus the NONE value at physical
position T. The end query is conditioned on the revealed start embedding or, while hidden, the expected start
embedding. Byte queries and source logits form the circuit's conditional law over UTF-8 byte boundaries.
"""

import math

import torch
from torch import nn
from torch.nn import functional

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor
from dre.layout import BatchLayout


SUBJECT_START, SUBJECT_END, OBJECT_START, OBJECT_END = range(4)
POINTER_TILE_BYTES = 32 * 1024 * 1024


def position_features(positions: int, hidden: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """Sinusoidal offset features (`pointer::position_features`)."""
    position = torch.arange(positions, dtype=torch.float64, device=device).unsqueeze(1)
    channel = torch.arange(hidden, device=device)
    angle = position / torch.pow(torch.tensor(10000.0, dtype=torch.float64, device=device),
                                 (2 * (channel // 2)).double() / hidden)
    return torch.where(channel % 2 == 0, angle.sin(), angle.cos()).to(dtype)


def pointer_masks(layout: BatchLayout, slot_document: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`outside [B,Q,T+1]` and `query_missing [B,Q,1]`; `slot_document` counts documents within each row."""
    if slot_document.ndim != 2 or slot_document.shape[0] != layout.batch:
        raise ValueError("slot_document must be [B,Q]")
    batch, queries = slot_document.shape
    row_offsets = torch.tensor([0] + [len(row) for row in layout.documents_per_row[:-1]],
                               dtype=slot_document.dtype, device=slot_document.device).cumsum(0)
    valid_slot = slot_document >= 0
    documents = layout.document_id[:, None, :]
    allowed = valid_slot[:, :, None] & (documents == (slot_document + row_offsets[:, None])[:, :, None])
    outside = torch.cat([~allowed, torch.zeros(batch, queries, 1, dtype=torch.bool, device=slot_document.device)], -1)
    return outside, ~valid_slot.unsqueeze(-1)


def source_values(h_final: torch.Tensor, source_missing: torch.Tensor, none: torch.Tensor) -> torch.Tensor:
    """Source token values with padding set to zero and the learned NONE row appended."""
    source = h_final.masked_fill(source_missing.unsqueeze(-1), 0.0)
    return torch.cat([source, none.reshape(1, 1, -1).expand(h_final.shape[0], 1, -1)], dim=1)


def _expected_start_bytes(token_weights: torch.Tensor, byte_query: torch.Tensor, byte_source: torch.Tensor,
                          byte_outside: torch.Tensor, offset_features: torch.Tensor) -> torch.Tensor:
    """Expected offset features, tiled like `pointer.rs:542-584`, without a full `[B,Q,T,C]` temporary."""
    batch, slots, tokens = token_weights.shape
    classes = byte_query.shape[-1]
    # Rust's 32 MiB execution tile limits each probability array, not the model's legal support.
    tile = max(1, POINTER_TILE_BYTES // max(1, batch * slots * classes * token_weights.element_size()))
    offset_mass = token_weights.new_zeros(batch, slots, classes)
    for first in range(0, tokens, tile):
        last = min(first + tile, tokens)
        logits = byte_query.unsqueeze(2) + byte_source[:, None, first:last, :]
        legal = ~byte_outside[:, None, first:last, :]
        any_legal = legal.any(-1, keepdim=True)
        probability = torch.softmax(logits.masked_fill(~legal & any_legal, float("-inf")), -1)
        probability = probability.masked_fill(~any_legal, 0.0)
        offset_mass = offset_mass + (probability * token_weights[:, :, first:last, None]).sum(2)
    return offset_mass @ offset_features


class PointerHead(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        names = ("subject_start_query", "subject_end_query", "object_start_query", "object_end_query",
                 "subject_end_in", "subject_end_out", "object_end_in", "object_end_out",
                 "subject_start_byte_query", "subject_end_byte_query", "object_start_byte_query",
                 "object_end_byte_query")
        self.projections = nn.ModuleDict()
        for name in names:
            if name.endswith("_in"):
                self.projections[name] = nn.Linear(2 * hidden + 1, 2 * hidden)
            elif name.endswith("_out"):
                self.projections[name] = nn.Linear(2 * hidden, hidden)
            else:
                self.projections[name] = nn.Linear(hidden, hidden, bias=False)
        self.byte_source = nn.Linear(hidden, hidden, bias=False)
        nn.init.eye_(self.byte_source.weight)
        self.masks = nn.Parameter(torch.empty(4, hidden))
        self.none = nn.Parameter(torch.empty(hidden))
        nn.init.normal_(self.masks, mean=0.0, std=0.02)
        nn.init.normal_(self.none, mean=0.0, std=0.02)
        self.hidden_start_byte_scale = nn.Parameter(torch.ones(2))

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("denoiser.pointer_head.")`, checking all names and shapes."""
        expected = set()
        for name, layer in self.projections.items():
            expected.add(f"{name}.weight")
            if layer.bias is not None:
                expected.add(f"{name}.bias")
        expected |= {"byte_source.weight", "masks", "none", "hidden_start_byte_scale"}
        if set(tensors) != expected:
            raise KeyError(f"pointer tensors differ: missing {sorted(expected - set(tensors))}, extra {sorted(set(tensors) - expected)}")
        for name, layer in self.projections.items():
            copy_linear_weight(layer, tensors, f"{name}.weight")
            if layer.bias is not None:
                copy_tensor(layer.bias, tensors, f"{name}.bias")
        copy_linear_weight(self.byte_source, tensors, "byte_source.weight")
        for name in ("masks", "none", "hidden_start_byte_scale"):
            copy_tensor(getattr(self, name), tensors, name)

    def source_values(self, h_final: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        """Build `[B,T+1,H]` encoder values and NONE; the circuit receives these source features."""
        return source_values(h_final, layout.invalid.squeeze(-1), self.none)

    def forward(self, hidden: torch.Tensor, h_final: torch.Tensor, layout: BatchLayout, slot_document: torch.Tensor,
                start_embeddings: tuple[torch.Tensor, torch.Tensor], start_revealed: tuple[torch.Tensor, torch.Tensor],
                start_token_revealed: tuple[torch.Tensor, torch.Tensor], byte_outside: torch.Tensor,
                token_priors: list[torch.Tensor] | None = None, *, start_byte_outside: torch.Tensor | None = None):
        """Return token potentials `[4,B,Q,T+1]`, byte queries `[4,B,Q,C]`, and source logits `[B,T+1,C]`."""
        batch, queries, hidden_width = hidden.shape
        values = self.source_values(h_final, layout)
        outside, missing = pointer_masks(layout, slot_document)
        clean_hidden = hidden.masked_fill(missing, 0.0)
        tokens = layout.tokens
        offset_features = position_features(byte_outside.shape[-1], hidden_width, hidden.dtype, hidden.device)
        byte_logits = self.byte_source(values) @ offset_features.T / math.sqrt(hidden_width)

        def byte_query(name, state):
            return self.projections[name](state) @ offset_features.T / math.sqrt(hidden_width)

        def token_score(name, state, field):
            score = self.projections[name](state) @ values.transpose(1, 2) / math.sqrt(hidden_width)
            if token_priors is not None:
                score = score + token_priors[field].unsqueeze(1)
            return score.masked_fill(outside, float("-inf"))

        start_outside = byte_outside if start_byte_outside is None else start_byte_outside
        no_start_byte = start_outside.all(-1).unsqueeze(1)
        start_logits = [token_score("subject_start_query", clean_hidden, 0).masked_fill(no_start_byte, -torch.inf),
                        token_score("object_start_query", clean_hidden, 2).masked_fill(no_start_byte, -torch.inf)]
        start_byte = [byte_query("subject_start_byte_query", clean_hidden), byte_query("object_start_byte_query", clean_hidden)]
        effective_starts = []
        for role in range(2):
            safe_logits = start_logits[role].masked_fill(missing, 0.0)
            distribution = torch.softmax(safe_logits, -1).masked_fill(missing, 0.0)
            expected = distribution @ values
            expected = expected + self.hidden_start_byte_scale[role] * _expected_start_bytes(
                distribution[..., :tokens], start_byte[role], byte_logits[:, :tokens], start_outside[:, :tokens], offset_features)
            effective_starts.append(start_embeddings[role] * start_revealed[role] + expected * (1.0 - start_revealed[role]))

        end_hidden = []
        for role, name in enumerate(("subject_end", "object_end")):
            joined = torch.cat([clean_hidden, effective_starts[role], start_revealed[role]], -1)
            update = self.projections[f"{name}_out"](functional.gelu(self.projections[f"{name}_in"](joined)))
            end_hidden.append((clean_hidden + update).masked_fill(missing, 0.0))
        token = [start_logits[0], token_score("subject_end_query", end_hidden[0], 1),
                 start_logits[1], token_score("object_end_query", end_hidden[1], 3)]
        byte_queries = [start_byte[0], byte_query("subject_end_byte_query", end_hidden[0]),
                        start_byte[1], byte_query("object_end_byte_query", end_hidden[1])]
        token = [score.masked_fill(missing, 0.0) for score in token]
        byte_queries = [query.masked_fill(missing, 0.0) for query in byte_queries]
        return token, torch.stack(byte_queries), byte_logits, values, outside


def make_byte_outside(valid_offsets: list[list[list[list[int]]]], byte_classes: int, device=None) -> torch.Tensor:
    """Build `[B,T+1,C]` legality from each token's UTF-8 character-boundary offsets; NONE offset zero legal."""
    batch, tokens = len(valid_offsets), len(valid_offsets[0])
    outside = torch.ones(batch, tokens + 1, byte_classes, dtype=torch.bool, device=device)
    for row, row_tokens in enumerate(valid_offsets):
        for token, offsets in enumerate(row_tokens):
            if offsets:
                outside[row, token, offsets] = False
        outside[row, tokens, 0] = False
    return outside
