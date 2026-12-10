"""The encoder's blocks over the four streams, and the two banks read out of them.

`Backbone15` and `BackboneStage` in `rust/crates/dre-encoder/src/backbone.rs`. Every block is one mixer read,
one operator and one mixer write (`streams.py`):

    u_i = Σ_s a_is RMSNorm(X_s)    [B, T, d], one read per structural group
    f_i = F_i(u_i)                 [B, T, d], partitioned intermediate channels/heads
    X'  = Q X + γ Σ_i b_i f_i      [B, T, 4, d]

`h_early` is read out after block 5, `h_final` after the last block; both are exactly zero at padding.
Padding is selected to zero before every read and before every write of an operator's output.

The operator of each block comes from a table by kind (`encoder.py`) and can be replaced afterwards
(`blocks[i].operator = module`); `silence` switches a block's operator output off for measurement.

Grouped operators share `BranchProjection`; unsplittable operators retain one group.
"""

from typing import NamedTuple

import torch
from torch import nn

from dre.layout import BatchLayout
from dre.encoder.rust_weights import tensors_under
from dre.encoder.schedule import OperatorKind
from dre.encoder.streams import BranchProjection, StreamMixer, StreamReadout, zero_padding


class BackboneOutput(NamedTuple):
    #: `[B, T, d]`, read out after the early block.
    h_early: torch.Tensor
    #: `[B, T, d]`, read out after the last block.
    h_final: torch.Tensor


class BackboneBlock(nn.Module):
    """Read the four source streams, apply the operator, and write its output into the streams."""

    def __init__(self, kind: OperatorKind, operator: nn.Module, mixer: StreamMixer):
        super().__init__()
        self.kind = kind
        self.operator = operator
        self.mixer = mixer
        #: When silenced the learned source stream rotation still applies.
        self.silenced = False

    def forward(self, streams: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        read = self.mixer.read(streams)
        projection = BranchProjection(read, self.mixer.write_scale)
        if self.silenced:
            output = torch.zeros_like(read.work)
        elif self.mixer.groups > 1:
            output = self.operator(read.work, layout, projection)
        else:
            output = self.operator(read.work, layout)
        delta = projection.write_delta
        if delta is not None:
            delta = zero_padding(delta, layout)
        written = self.mixer.write(read, zero_padding(output, layout), delta)
        return zero_padding(written, layout)


class Backbone(nn.Module):
    def __init__(
        self,
        blocks: list[BackboneBlock],
        early_readout: StreamReadout,
        final_readout: StreamReadout,
        early_bank_after_block: int,
    ):
        super().__init__()
        if not 1 <= early_bank_after_block <= len(blocks):
            raise ValueError(f"the early bank is read after block {early_bank_after_block} of {len(blocks)}")
        self.blocks = nn.ModuleList(blocks)
        self.early_readout = early_readout
        self.final_readout = final_readout
        self.early_bank_after_block = early_bank_after_block

    @property
    def schedule(self) -> tuple[OperatorKind, ...]:
        return tuple(block.kind for block in self.blocks)

    def silence(self, kind: OperatorKind, silenced: bool = True) -> None:
        """Switches the output of every operator of `kind` off (or on again)."""
        for block in self.blocks:
            if block.kind is kind:
                block.silenced = silenced

    def forward(self, streams: torch.Tensor, layout: BatchLayout) -> BackboneOutput:
        """Read the early and final token banks from source streams `[B, T, 4, d]`."""
        streams = zero_padding(streams, layout)
        h_early = None
        for number, block in enumerate(self.blocks, start=1):
            streams = block(streams, layout)
            if number == self.early_bank_after_block:
                h_early = zero_padding(self.early_readout(streams), layout)
        h_final = zero_padding(self.final_readout(streams), layout)
        return BackboneOutput(h_early, h_final)

    def load_rust(self, tensors: dict[str, torch.Tensor], rust_indices: tuple[int | None, ...]) -> None:
        """Load retained blocks by their original snapshot index, leaving inserted blocks untouched."""
        for index, block in zip(rust_indices, self.blocks, strict=True):
            if index is None:
                continue
            if block.kind is not OperatorKind.GRASSMANN:
                block.operator.load_rust(tensors_under(tensors, f"stages.{index}.operator.{block.kind.rust_name}."))
            block.mixer.load_rust(tensors_under(tensors, f"stages.{index}.ohc."))
        self.early_readout.load_rust(tensors_under(tensors, "early_readout."))
        self.final_readout.load_rust(tensors_under(tensors, "final_readout."))
