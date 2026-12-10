"""Copying tensors of a Rust snapshot into PyTorch parameters, with the shape of each checked.

Burn stores a linear weight as `[inputs, outputs]` and PyTorch as `[outputs, inputs]`; the snapshot of
12400 confirms the Burn order (`encoder.embedding.projection.weight` is `[256, 640]` for 256 inputs).
"""

import torch
from torch import nn


def tensors_under(tensors: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """The tensors whose path starts with `prefix`, keyed by the rest of the path."""
    return {name[len(prefix):]: tensor for name, tensor in tensors.items() if name.startswith(prefix)}


def copy_tensor(parameter: torch.Tensor, tensors: dict[str, torch.Tensor], name: str) -> None:
    """Copies the snapshot tensor `name`, which must have the shape of `parameter`."""
    if name not in tensors:
        raise KeyError(f"the snapshot has no tensor {name!r}")
    value = tensors[name]
    if tuple(value.shape) != tuple(parameter.shape):
        raise ValueError(f"{name}: snapshot shape {tuple(value.shape)}, parameter shape {tuple(parameter.shape)}")
    with torch.no_grad():
        parameter.copy_(value)


def copy_linear_weight(linear: nn.Linear, tensors: dict[str, torch.Tensor], name: str) -> None:
    """Copies a Burn linear weight `[inputs, outputs]` into a PyTorch linear layer."""
    if name not in tensors:
        raise KeyError(f"the snapshot has no tensor {name!r}")
    value = tensors[name]
    expected = (linear.in_features, linear.out_features)
    if tuple(value.shape) != expected:
        raise ValueError(f"{name}: snapshot shape {tuple(value.shape)}, Burn order [inputs, outputs] is {expected}")
    with torch.no_grad():
        linear.weight.copy_(value.t())
