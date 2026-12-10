"""One-way attention from slots into a document's token bank."""

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor


def _linear(layer, tensors, prefix):
    copy_linear_weight(layer, tensors, f"{prefix}.weight")
    if layer.bias is not None:
        copy_tensor(layer.bias, tensors, f"{prefix}.bias")


def _normalise_heads(x, norm, amount):
    x = x.float()
    rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.eps)
    gain = norm.weight.view(*([1] * (x.ndim - 1)), -1)
    return x * ((1 - amount) + amount * gain * rms)


class TextRead(nn.Module):
    """A text read; keys and values are projected once by ``project_bank`` and reused."""

    def __init__(self, hidden: int, heads: int, head_dim: int):
        super().__init__()
        width = heads * head_dim
        self.hidden, self.heads, self.head_dim = hidden, heads, head_dim
        self.norm = nn.RMSNorm(hidden, eps=1e-5)
        self.query = nn.Linear(hidden, width)
        self.key = nn.Linear(hidden, width)
        self.value = nn.Linear(hidden, width)
        self.query_norm = nn.RMSNorm(head_dim, eps=1e-5)
        self.key_norm = nn.RMSNorm(head_dim, eps=1e-5)
        self.value_norm = nn.RMSNorm(head_dim, eps=1e-5)
        self.norm_gate = nn.Parameter(torch.ones(3))
        self.output = nn.Linear(width, hidden)

    def load_rust(self, tensors: dict[str, torch.Tensor], prefix: str) -> None:
        _linear(self.query, tensors, f"{prefix}.query")
        _linear(self.key, tensors, f"{prefix}.key")
        _linear(self.value, tensors, f"{prefix}.value")
        _linear(self.output, tensors, f"{prefix}.output")
        for name in ("query_norm", "key_norm", "value_norm", "norm"):
            copy_tensor(getattr(self, name).weight, tensors, f"{prefix}.{name}.gamma")
        copy_tensor(self.norm_gate, tensors, f"{prefix}.norm_gate")

    def project_bank(self, source: torch.Tensor):
        batch, tokens, _ = source.shape
        shape = (batch, tokens, self.heads, self.head_dim)
        key = self.key(source).reshape(shape).transpose(1, 2)
        value = self.value(source).reshape(shape).transpose(1, 2)
        key = _normalise_heads(key, self.key_norm, self.norm_gate[1])
        value = _normalise_heads(value, self.value_norm, self.norm_gate[2])
        return key, value

    def forward(self, slots, bank, outside):
        key, value = bank
        batch, queries, _ = slots.shape
        query = self.query(self.norm(slots)).reshape(batch, queries, self.heads, self.head_dim).transpose(1, 2)
        query = _normalise_heads(query, self.query_norm, self.norm_gate[0])
        scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) / self.head_dim**0.5
        scores = scores.masked_fill(outside[:, None], -torch.inf)
        weights = torch.softmax(scores, -1)
        read = torch.matmul(weights, value.float()).transpose(1, 2).reshape(batch, queries, -1)
        return slots + self.output(read.to(slots.dtype))
