"""Document-local attention and gated feedforward updates among slots."""

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor


def _linear(layer, tensors, prefix):
    copy_linear_weight(layer, tensors, f"{prefix}.weight")
    if layer.bias is not None:
        copy_tensor(layer.bias, tensors, f"{prefix}.bias")


class SlotMixer(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, graph_hidden: int):
        super().__init__()
        width = heads * head_dim
        self.hidden, self.heads, self.head_dim = hidden, heads, head_dim
        self.norm = nn.RMSNorm(hidden, eps=1e-5)
        self.query = nn.Linear(hidden, width)
        self.key = nn.Linear(hidden, width)
        self.value = nn.Linear(hidden, width)
        self.gate = nn.Linear(hidden, heads)
        self.output = nn.Linear(width, hidden)
        update = 2 * graph_hidden
        self.update_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.update_in = nn.Linear(hidden, update)
        self.update_gate = nn.Linear(hidden, update)
        self.update_out = nn.Linear(update, hidden)

    def load_rust(self, tensors: dict[str, torch.Tensor], prefix: str):
        for name in ("query", "key", "value", "gate", "output", "update_in", "update_gate", "update_out"):
            _linear(getattr(self, name), tensors, f"{prefix}.{name}")
        for name in ("norm", "update_norm"):
            copy_tensor(getattr(self, name).weight, tensors, f"{prefix}.{name}.gamma")

    def forward(self, slots: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        batch, count, hidden = slots.shape
        if count == 0:
            return slots
        normalized = self.norm(slots)
        shape = (batch, count, self.heads, self.head_dim)
        query = self.query(normalized).reshape(shape).transpose(1, 2)
        key = self.key(normalized).reshape(shape).transpose(1, 2)
        value = self.value(normalized).reshape(shape).transpose(1, 2)
        scores = query.float() @ key.float().transpose(-1, -2) / self.head_dim**0.5
        has_neighbors = adjacency.any(-1)
        # Private self edges for singleton documents and padding; their output is replaced with V exactly.
        eye = torch.eye(count, dtype=torch.bool, device=slots.device).expand(batch, -1, -1)
        outside = ~(adjacency | (eye & ~has_neighbors.unsqueeze(-1)))
        weights = torch.softmax(scores.masked_fill(outside[:, None], -torch.inf), -1)
        attended = (weights @ value.float()).transpose(1, 2)
        own_only = ~has_neighbors
        gate = torch.sigmoid(self.gate(normalized)).unsqueeze(-1)
        message = value.transpose(1, 2).float() * (1 - gate) + attended * gate
        message = torch.where(own_only[:, :, None, None], value.transpose(1, 2).float(), message)
        result = slots + self.output(message.reshape(batch, count, -1).to(slots.dtype))
        normalized = self.update_norm(result)
        update = F.silu(self.update_in(normalized)) * self.update_gate(normalized)
        return result + self.update_out(update)
