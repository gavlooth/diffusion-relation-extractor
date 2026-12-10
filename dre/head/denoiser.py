"""One relation-denoiser call through its final normalized slot vectors."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor
from dre.head.field_query import FieldQuery
from dre.head.slot_mixer import SlotMixer
from dre.head.state import FieldState, SlotLayout, SourceSupport, soft_evidence_factors
from dre.head.text_read import TextRead


@dataclass
class TextBanks:
    early: tuple[torch.Tensor, torch.Tensor]
    final: tuple[torch.Tensor, torch.Tensor]
    projected_relays: torch.Tensor  # [D,R,H]
    relay_document: torch.Tensor  # [B, documents_per_row*R], row-local document IDs

    def masks(self, slots):
        early_outside = slots.token_outside(self.early[0].shape[2])
        relay_outside = self.relay_document[:, None] != slots.slot_document.unsqueeze(-1)
        return early_outside, torch.cat((early_outside, relay_outside), -1)


@dataclass
class DenoiserCall:
    slot_vectors: torch.Tensor  # [B,Q,H], head-norm output
    field_input: torch.Tensor
    field_query: torch.Tensor
    query: torch.Tensor
    slot_contrast: torch.Tensor
    text_read_1: torch.Tensor
    graph_mixer_1: torch.Tensor
    text_read_2: torch.Tensor
    graph_mixer_2: torch.Tensor
    revealed: torch.Tensor
    soft_mask_strength: torch.Tensor
    start_embeddings: tuple[torch.Tensor, torch.Tensor]
    start_revealed: tuple[torch.Tensor, torch.Tensor]
    start_token_revealed: tuple[torch.Tensor, torch.Tensor]


class Denoiser(nn.Module):
    """The order is field query, early text read, slot mixer, final text/relay read, slot mixer, head norm."""

    def __init__(self, hidden: int, heads: int, head_dim: int, graph_hidden: int,
                 relay_width: int, relay_streams: int = 4):
        super().__init__()
        self.hidden = hidden
        self.field_query = FieldQuery(hidden)
        self.text_read_1 = TextRead(hidden, heads, head_dim)
        self.slot_mixer_1 = SlotMixer(hidden, heads, head_dim, graph_hidden)
        self.relay_readout = nn.Linear(relay_width * relay_streams, hidden)
        self.text_read_2 = TextRead(hidden, heads, head_dim)
        self.slot_mixer_2 = SlotMixer(hidden, heads, head_dim, graph_hidden)
        self.head_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.soft_evidence = nn.Parameter(torch.full((2,), torch.log(torch.expm1(torch.tensor(1.0))).item()))

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        self.field_query.load_rust(tensors)
        self.text_read_1.load_rust(tensors, "sparse_global_attention_1")
        self.slot_mixer_1.load_rust(tensors, "graph")
        copy_linear_weight(self.relay_readout, tensors, "relay_readout.weight")
        copy_tensor(self.relay_readout.bias, tensors, "relay_readout.bias")
        self.text_read_2.load_rust(tensors, "sparse_global_attention_2")
        self.slot_mixer_2.load_rust(tensors, "graph_final")
        copy_tensor(self.head_norm.weight, tensors, "head_norm.gamma")
        copy_tensor(self.soft_evidence, tensors, "soft_evidence")

    def evidence_factors(self, state, call, relation_legal, endpoint_legal, no_relation=0):
        """Row-shaped relation and canonical endpoint factors for ``circuit.HeadOutputs``."""
        if state.soft is None:
            return None, None
        return soft_evidence_factors(state.soft, call.soft_mask_strength, F.softplus(self.soft_evidence),
                                     relation_legal, endpoint_legal, call.revealed, no_relation)

    def prepare(self, h_early: torch.Tensor, h_final: torch.Tensor, relays_final: torch.Tensor,
                layout) -> TextBanks:
        """Project both text banks and relay streams once; reuse the result across denoiser calls."""
        h_early = h_early * layout.valid
        h_final = h_final * layout.valid
        early = self.text_read_1.project_bank(h_early)
        projected = self.relay_readout(relays_final.flatten(-2))
        batch, tokens, hidden = h_final.shape
        doc_counts = [len(row) for row in layout.documents_per_row]
        max_docs = max(doc_counts, default=0)
        relays = projected.new_zeros(batch, max_docs, projected.shape[1], hidden)
        cursor = 0
        for row, count in enumerate(doc_counts):
            if count:
                relays[row, :count] = projected[cursor:cursor + count]
            cursor += count
        relay_tokens = relays.reshape(batch, max_docs * projected.shape[1], hidden)
        final_source = torch.cat((h_final, relay_tokens), 1)
        final_bank = self.text_read_2.project_bank(final_source)
        relay_owner = torch.arange(max_docs, device=h_final.device).repeat_interleave(projected.shape[1])
        return TextBanks(early, final_bank, projected, relay_owner.unsqueeze(0).expand(batch, -1))

    def forward(self, state: FieldState, slots: SlotLayout, banks: TextBanks, support: SourceSupport,
                relations: torch.Tensor, source_values: torch.Tensor, offset_features: torch.Tensor,
                pointer_masks: torch.Tensor, no_relation: int = 0) -> DenoiserCall:
        state.bind_layout(slots)
        self.field_query.bind_pointer_embeddings(pointer_masks)
        relation_values, token_values, byte_values, inactive_values, revealed_interactions = state.revealed_inputs(
            support, relations.shape[0], no_relation, source_values, offset_features)
        revealed = state.revealed
        closed = (revealed[..., 0] & state.values[..., 0].eq(no_relation))
        for field in range(4):
            inactive_index = support.boundary_counts[slots.document_index.clamp_min(0)] + 1
            closed = closed | (revealed[..., field + 1] & state.values[..., field + 1].eq(inactive_index))
        query, field_input, field, contrast, strength, start_embeddings = self.field_query(
            relations, relation_values, token_values, byte_values, inactive_values, revealed_interactions,
            revealed, state.supplied, state.soft, source_values,
            offset_features, _slot_positions(slots, self.hidden, source_values.device).to(source_values.dtype),
            slots.slot_document, slots.slot_valid, closed)
        text_1, graph_1, text_2, graph_2, hidden = self.read_slots(query, slots, banks)
        return DenoiserCall(
            slot_vectors=hidden, field_input=field_input, field_query=field, query=query, slot_contrast=contrast,
            text_read_1=text_1, graph_mixer_1=graph_1, text_read_2=text_2, graph_mixer_2=graph_2,
            revealed=revealed, soft_mask_strength=strength, start_embeddings=start_embeddings,
            start_revealed=(revealed[..., 1:2], revealed[..., 3:4]),
            start_token_revealed=(token_values[:, :, 0], token_values[:, :, 2]))

    def read_slots(self, query, slots, banks):
        """Both decoder blocks and head norm, with padding cleared between blocks."""
        if query.shape[1] == 0:
            return (query,) * 5
        invalid = ~slots.slot_valid.unsqueeze(-1)
        early_outside, final_outside = banks.masks(slots)
        text_1 = self.text_read_1(query, banks.early, early_outside)
        adjacency = slots.slot_adjacency()
        graph_1 = self.slot_mixer_1(text_1, adjacency).masked_fill(invalid, 0)
        text_2 = self.text_read_2(graph_1, banks.final, final_outside).masked_fill(invalid, 0)
        graph_2 = self.slot_mixer_2(text_2, adjacency).masked_fill(invalid, 0)
        return text_1, graph_1, text_2, graph_2, self.head_norm(graph_2).masked_fill(invalid, 0)


def _slot_positions(slots: SlotLayout, hidden: int, device):
    """Deterministic sinusoidal features keyed by the stable logical slot ID."""
    positions = slots.logical_id.clamp_min(0).to(torch.float64).unsqueeze(-1)
    channel = torch.arange(hidden, device=device)
    angle = positions / torch.pow(torch.tensor(10000.0, device=device, dtype=torch.float64),
                                   (2 * (channel // 2)).double() / hidden)
    return torch.where(channel % 2 == 0, angle.sin(), angle.cos()).to(torch.float32).masked_fill(
        ~slots.slot_valid.unsqueeze(-1), 0)
