"""One relation-denoiser call through its final normalized slot vectors."""

from dataclasses import dataclass

import torch
from torch import nn

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor
from dre.head.field_query import FieldQuery
from dre.head.slot_mixer import SlotMixer
from dre.head.state import FieldState, SlotLayout, SourceSupport
from dre.head.text_read import TextRead


@dataclass
class TextBanks:
    early: tuple[torch.Tensor, torch.Tensor]
    final: tuple[torch.Tensor, torch.Tensor]
    projected_relays: torch.Tensor  # [D,R,H]
    early_outside: torch.Tensor  # [B,Q,T]
    final_outside: torch.Tensor  # [B,Q,T + documents_per_row*R]


@dataclass
class DenoiserCall:
    slot_vectors: torch.Tensor  # [B,Q,H], head-norm output
    field_input: torch.Tensor
    field_query: torch.Tensor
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

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        self.field_query.load_rust(tensors)
        self.text_read_1.load_rust(tensors, "sparse_global_attention_1")
        self.slot_mixer_1.load_rust(tensors, "graph")
        copy_linear_weight(self.relay_readout, tensors, "relay_readout.weight")
        copy_tensor(self.relay_readout.bias, tensors, "relay_readout.bias")
        self.text_read_2.load_rust(tensors, "sparse_global_attention_2")
        self.slot_mixer_2.load_rust(tensors, "graph_final")
        copy_tensor(self.head_norm.weight, tensors, "head_norm.gamma")

    def prepare(self, h_early: torch.Tensor, h_final: torch.Tensor, relays_final: torch.Tensor,
                layout, slots: SlotLayout) -> TextBanks:
        """Project both text banks and relay streams once; reuse the result across denoiser calls."""
        h_early = h_early * layout.valid
        h_final = h_final * layout.valid
        early = self.text_read_1.project_bank(h_early)
        projected = self.relay_readout(relays_final.flatten(-2))
        batch, tokens, hidden = h_final.shape
        doc_counts = [len(row) for row in layout.documents_per_row]
        max_docs = max(doc_counts, default=0)
        relays = projected.new_zeros(batch, max_docs, projected.shape[1], hidden)
        offsets, cursor = [], 0
        for row, count in enumerate(doc_counts):
            offsets.append(cursor)
            if count:
                relays[row, :count] = projected[cursor:cursor + count]
            cursor += count
        relay_tokens = relays.reshape(batch, max_docs * projected.shape[1], hidden)
        final_source = torch.cat((h_final, relay_tokens), 1)
        final_bank = self.text_read_2.project_bank(final_source)
        token_outside = slots.token_outside(tokens)
        relay_owner = torch.arange(max_docs, device=h_final.device).view(1, 1, max_docs)
        relay_outside = relay_owner != slots.slot_document.unsqueeze(-1)
        relay_outside = relay_outside.unsqueeze(-1).expand(-1, -1, -1, projected.shape[1]).reshape(batch, slots.slot_document.shape[1], -1)
        final_outside = torch.cat((token_outside, relay_outside), -1)
        return TextBanks(early, final_bank, projected, token_outside, final_outside)

    def forward(self, state: FieldState, slots: SlotLayout, banks: TextBanks, support: SourceSupport,
                relations: torch.Tensor, source_values: torch.Tensor, offset_features: torch.Tensor,
                pointer_masks: torch.Tensor, no_relation: int = 0) -> DenoiserCall:
        state.bind_layout(slots)
        state.validate(slots)
        self.field_query.bind_pointer_embeddings(pointer_masks)
        relation_values, token_values, byte_values, inactive_values, revealed_interactions = state.revealed_inputs(
            support, relations.shape[0], no_relation, source_values, offset_features)
        revealed = state.revealed.float()
        closed = (revealed[..., 0] & state.values[..., 0].eq(no_relation))
        for field in range(4):
            inactive_index = support.boundary_counts[slots.document_index.clamp_min(0)] + 1
            closed = closed | (revealed[..., field + 1] & state.values[..., field + 1].eq(inactive_index))
        query, field_input, field, contrast, strength, start_embeddings = self.field_query(
            relations, relation_values, token_values, byte_values, inactive_values, revealed_interactions,
            state.values, revealed, state.supplied, state.soft, source_values,
            offset_features, _slot_positions(slots, self.hidden, source_values.device),
            slots.slot_document, slots.slot_valid, closed)
        text_1 = self.text_read_1(query, banks.early, banks.early_outside)
        graph_1 = self.slot_mixer_1(text_1, slots.slot_adjacency())
        text_2 = self.text_read_2(graph_1, banks.final, banks.final_outside)
        graph_2 = self.slot_mixer_2(text_2, slots.slot_adjacency())
        hidden = self.head_norm(graph_2).masked_fill(~slots.slot_valid.unsqueeze(-1), 0)
        return DenoiserCall(
            slot_vectors=hidden, field_input=field_input, field_query=field, slot_contrast=contrast,
            text_read_1=text_1, graph_mixer_1=graph_1, text_read_2=text_2, graph_mixer_2=graph_2,
            revealed=revealed, soft_mask_strength=strength, start_embeddings=start_embeddings,
            start_revealed=(revealed[..., 1:2], revealed[..., 3:4]),
            start_token_revealed=(token_values[:, :, 0], token_values[:, :, 2]))


def _slot_positions(slots: SlotLayout, hidden: int, device):
    """Deterministic sinusoidal features keyed by the stable logical slot ID."""
    positions = slots.logical_id.clamp_min(0).to(torch.float64).unsqueeze(-1)
    channel = torch.arange(hidden, device=device)
    angle = positions / torch.pow(torch.tensor(10000.0, device=device, dtype=torch.float64),
                                   (2 * (channel // 2)).double() / hidden)
    return torch.where(channel % 2 == 0, angle.sin(), angle.cos()).to(torch.float32)
