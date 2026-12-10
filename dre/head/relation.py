"""Text-conditioned relation definitions, relation potentials, and schema legality.

Definitions are tokenized `name + newline + description`, encoded by the shared encoder, then attention-pooled by
four learned heads (`model.rs::pool_definition_tokens`). The slot's relation potential is a scaled dot product
of a learned projection of its head-normalized vector with those definitions (`triplet_head.rs::project_heads`).
A dataset's declared output schema masks every other relation to `-inf` (`schema_domain.rs` and
`relation_domains.rs`).
"""

import math

import torch
from dre.layout import BatchLayout
from torch import nn

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor


#: Four attention pooling heads (`RELATION_DEFINITION_HEADS`, model.rs).
RELATION_DEFINITION_HEADS = 4
#: Initial relation definition RMS gain (`RELATION_DEFINITION_GAIN_INITIAL`, model.rs).
RELATION_DEFINITION_GAIN_INITIAL = 0.02


class RelationDefinitionPool(nn.Module):
    def __init__(self, hidden: int, heads: int = RELATION_DEFINITION_HEADS):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden width must divide evenly across definition-pooling heads")
        self.hidden = hidden
        self.heads = heads
        self.pool = nn.Linear(hidden, heads, bias=False)
        self.norm_gain = nn.Parameter(torch.full((hidden,), RELATION_DEFINITION_GAIN_INITIAL))
        self.projection = nn.Linear(hidden, hidden, bias=False)
        nn.init.eye_(self.projection.weight)
        self.norm_epsilon = 1e-5

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("relation_definition_")`."""
        expected = {"pool.weight", "norm.gamma", "projection.weight"}
        if set(tensors) != expected:
            raise KeyError(f"relation definition tensors differ: missing {sorted(expected - set(tensors))}, "
                           f"extra {sorted(set(tensors) - expected)}")
        copy_linear_weight(self.pool, tensors, "pool.weight")
        copy_tensor(self.norm_gain, tensors, "norm.gamma")
        copy_linear_weight(self.projection, tensors, "projection.weight")

    def forward(self, token_states: torch.Tensor, definition_id: torch.Tensor, definition_count: int) -> torch.Tensor:
        """Pool `[N,H]` definition tokens by `definition_id [N]` to `[R,H]` using per-head token softmax."""
        if token_states.ndim != 2 or definition_id.shape != token_states.shape[:1]:
            raise ValueError("definition states and indices differ")
        scores = self.pool(token_states)
        maxima = scores.new_full((definition_count, self.heads), float("-inf"))
        maxima.scatter_reduce_(0, definition_id[:, None].expand(-1, self.heads), scores.detach(),
                               reduce="amax", include_self=True)
        weights = (scores - maxima[definition_id]).exp()
        sums = scores.new_zeros(definition_count, self.heads).index_add(0, definition_id, weights)
        weights = weights / sums[definition_id]
        pieces = token_states.unflatten(-1, (self.heads, self.hidden // self.heads)) * weights.unsqueeze(-1)
        pooled = token_states.new_zeros(definition_count, self.heads, self.hidden // self.heads)
        pooled.index_add_(0, definition_id, pieces)
        pooled = pooled.flatten(1)
        normalised = pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + self.norm_epsilon) * self.norm_gain
        return self.projection(normalised)


def definition_batch(definitions: list[dict], tokenizer, row_width: int, device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, BatchLayout]:
    """Tokenize ordered definitions as `name + newline + description`, packing whole texts into rows."""
    if row_width <= 0 or not definitions:
        raise ValueError("relation definitions and a positive row width are required")
    sequences = [tokenizer.encode(f"{item['name']}\n{item['description']}").ids.tolist() for item in definitions]
    if any(not ids or len(ids) > row_width for ids in sequences):
        raise ValueError("each relation definition must fit within the encoder's maximum document length")
    pad = tokenizer.pad_id
    rows, ownership, starts = [], [], []
    row, ids, owners, start, used = 0, [], [], [], 0
    for definition, sequence in enumerate(sequences):
        if used + len(sequence) > row_width:
            rows.append(ids); ownership.append(owners); starts.append(start)
            row += 1
            ids, owners, start, used = [], [], [], 0
        start.append((used, len(sequence)))
        ids.extend(sequence)
        owners.extend([definition] * len(sequence))
        used += len(sequence)
    rows.append(ids); ownership.append(owners); starts.append(start)
    inputs = torch.full((len(rows), row_width), pad, dtype=torch.long, device=device)
    layout_lengths = []
    flat_positions, definition_ids = [], []
    for r, (values, labels, spans) in enumerate(zip(rows, ownership, starts, strict=True)):
        if values:
            inputs[r, :len(values)] = torch.tensor(values, dtype=torch.long, device=device)
        layout_lengths.append(tuple(length for _, length in spans))
        flat_positions.extend(r * row_width + i for i in range(len(values)))
        definition_ids.extend(labels)
    layout = BatchLayout.packed(layout_lengths, row_width, device)
    return (inputs, torch.tensor(flat_positions, dtype=torch.long, device=device),
            torch.tensor(definition_ids, dtype=torch.long, device=device), layout)


def encode_relation_definitions(encoder, bank_projection, pool: RelationDefinitionPool, definitions: list[dict], tokenizer,
                                row_width: int, device=None) -> torch.Tensor:
    """Encode definitions with the shared encoder and return their `[R,H]` embeddings."""
    inputs, positions, definition_ids, layout = definition_batch(definitions, tokenizer, row_width, device)
    states = bank_projection(encoder(inputs, layout)).h_final
    token_states = states.reshape(-1, states.shape[-1]).index_select(0, positions)
    return pool(token_states, definition_ids, len(definitions))


def schema_label_indices(config: dict, schema: str) -> list[int]:
    """Canonical ontology indices admitted by a named explicit output schema, including NO_RELATION."""
    selected = next((item for item in config["output_schemas"] if item["id"] == schema), None)
    if selected is None:
        raise ValueError(f"unknown output schema {schema}")
    labels = config["ontology"]["labels"]
    indices = []
    for native in selected["labels"]:
        canonical = selected["label_mapping"].get(native)
        if canonical not in labels:
            raise ValueError(f"schema {schema} maps {native} to unknown canonical identity {canonical}")
        indices.append(labels.index(canonical))
    result = sorted(indices)
    if not result or len(set(result)) != len(result) or config["ontology"]["no_relation"] not in labels or labels.index(config["ontology"]["no_relation"]) not in result:
        raise ValueError(f"schema {schema} needs unique labels including NO_RELATION")
    return result


def legal_relation_mask(slot_document: torch.Tensor, document_schemas: list[list[list[int]]], labels: int,
                        no_relation: int) -> torch.Tensor:
    """Boolean `[B,Q,R]` support for each slot's dataset; unowned slots allow only NO_RELATION."""
    batch, queries = slot_document.shape
    if len(document_schemas) != batch or labels <= 0 or not 0 <= no_relation < labels:
        raise ValueError("relation schema layout differs from slots")
    mask = torch.zeros(batch, queries, labels, dtype=torch.bool, device=slot_document.device)
    for row in range(batch):
        for query in range(queries):
            document = int(slot_document[row, query])
            allowed = [no_relation] if document < 0 else document_schemas[row][document]
            if not allowed or no_relation not in allowed or any(label < 0 or label >= labels for label in allowed):
                raise ValueError("each document schema must contain in-range NO_RELATION")
            mask[row, query, allowed] = True
    return mask


class RelationScores(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.projection = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.projection.bias)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("denoiser.relation_head.")`."""
        if set(tensors) != {"weight", "bias"}:
            raise KeyError("relation_head requires weight and bias")
        copy_linear_weight(self.projection, tensors, "weight")
        copy_tensor(self.projection.bias, tensors, "bias")

    def forward(self, hidden: torch.Tensor, relations: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Scaled relation-definition scores with illegal values set to `-inf` (`relation_domains.rs`)."""
        width = hidden.shape[-1]
        logits = self.projection(hidden) @ relations.transpose(0, 1) / math.sqrt(width)
        return logits.masked_fill(~legal, float("-inf"))
class GateScores(nn.Module):
    """Per-slot transition and initial-state gate logits (`GateHead`, triplet_head.rs)."""

    def __init__(self, hidden: int, groups: int):
        super().__init__()
        self.transition = nn.Linear(hidden, groups * groups)
        self.initial = nn.Linear(hidden, groups)
        nn.init.zeros_(self.transition.weight)
        nn.init.zeros_(self.transition.bias)
        nn.init.zeros_(self.initial.weight)
        nn.init.zeros_(self.initial.bias)
        self.groups = groups

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("denoiser.gate_head.")`."""
        expected = {"transition.weight", "transition.bias", "initial.weight", "initial.bias"}
        if set(tensors) != expected:
            raise KeyError(f"gate tensors differ: missing {sorted(expected - set(tensors))}, extra {sorted(set(tensors) - expected)}")
        for name in ("transition", "initial"):
            copy_linear_weight(getattr(self, name), tensors, f"{name}.weight")
            copy_tensor(getattr(self, name).bias, tensors, f"{name}.bias")

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, queries, _ = hidden.shape
        return (self.transition(hidden).reshape(batch, queries, self.groups, self.groups), self.initial(hidden))
