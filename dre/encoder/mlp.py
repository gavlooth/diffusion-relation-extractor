"""The feedforward operator of a block: `F(u) = W_o (SiLU(u W_g) ⊙ (u W_v))`, per position, no biases.

`SwiGluStage` in `rust/crates/dre-encoder/src/swiglu.rs`; `W_g` is Burn's `SwiGlu::linear_inner` (the SiLU
branch) and `W_v` its `linear_outer`. Initialisation: Burn's default, `U(−1/√fan_in, 1/√fan_in)`, which is
PyTorch's default as well.
"""

import math

import torch
from torch import nn
from torch.nn import functional

from dre.layout import BatchLayout
from dre.encoder.rust_weights import copy_linear_weight
from dre.encoder.streams import BranchProjection, zero_padding


class SwiGlu(nn.Module):
    def __init__(self, width: int, inner_width: int):
        super().__init__()
        self.gate = nn.Linear(width, inner_width, bias=False)
        self.value = nn.Linear(width, inner_width, bias=False)
        self.output = nn.Linear(inner_width, width, bias=False)
        # Equal intermediate channel groups, with the largest width shared by both projections.
        self.groups = inner_width // math.gcd(width, inner_width)

    def forward(
        self, u: torch.Tensor, layout: BatchLayout, projection: BranchProjection | None = None,
    ) -> torch.Tensor:
        """`[B, T, d] → [B, T, d]`; padding is selected to 0 before and after, so it cannot reach a real position."""
        u = zero_padding(u, layout)
        projection = projection if projection is not None else BranchProjection()
        gate, value = projection.inputs(u, (self.gate, self.value), groups=self.groups)
        hidden = functional.silu(gate) * value
        return zero_padding(projection.output(hidden, self.output), layout)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        copy_linear_weight(self.gate, tensors, "gate_value.linear_inner.weight")
        copy_linear_weight(self.value, tensors, "gate_value.linear_outer.weight")
        copy_linear_weight(self.output, tensors, "output.weight")
