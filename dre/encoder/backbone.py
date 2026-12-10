"""The encoder's blocks over the four streams, and the two banks read out of them.

`Backbone15` and `BackboneStage` in `rust/crates/dre-encoder/src/backbone.rs`. Every block is one mixer read,
one operator and one mixer write (`streams.py`):

    u  = Σ_s a_s RMSNorm(X_s)      [B, T, d]
    f  = F(u)                      [B, T, d]     the block's operator, documents kept apart
    X' = Q X + γ b fᵀ              [B, T, 4, d]

A relay attention block also carries the relay streams `[D, 16, 4, d]` of every document through a second
mixer of its own. `h_early` is read out after block 5, `h_final` after the last block; both are exactly 0 at
padding. Padding is selected to 0 before every read and before every write of an operator's output.

The operator of each block comes from a table by kind (`encoder.py`) and can be replaced afterwards
(`blocks[i].operator = module`); `silence` switches a block's operator output off for measurement.

Operator interface:
- every kind except relay attention: `forward(u [B, T, d], layout) -> [B, T, d]`;
- relay attention: `forward(u [B, T, d], relay_work [D, 16, d], layout, write_relays) -> (output [B, T, d], state)`.
  `relay_work` is the relay mixer's read of the relay streams. The operator computes its relay update
  `[D, 16, d]` once and calls `fresh_work, state = write_relays(update)`; `write_relays` writes the update into
  the relay streams through the relay mixer and returns the new streams `state` `[D, 16, 4, d]` with their
  fresh read `fresh_work` `[D, 16, d]`, which the operator's source positions then attend to. The operator
  returns `state` unchanged; it becomes the relay streams of the next block.
"""

from typing import NamedTuple

import torch
from torch import nn

from dre.layout import BatchLayout
from dre.encoder.rust_weights import tensors_under
from dre.encoder.schedule import OperatorKind
from dre.encoder.streams import RelayStreamStart, StreamMixer, StreamReadout, zero_padding


class BackboneOutput(NamedTuple):
    #: `[B, T, d]`, read out after the early block.
    h_early: torch.Tensor
    #: `[B, T, d]`, read out after the last block.
    h_final: torch.Tensor
    #: `[D, 16, 4, d]`, the relay streams after the last relay attention block.
    relays_final: torch.Tensor


class BackboneBlock(nn.Module):
    """Mixer read, operator, mixer write; a relay attention block also reads and writes the relay streams."""

    def __init__(self, kind: OperatorKind, operator: nn.Module, mixer: StreamMixer, relay_mixer: StreamMixer | None):
        super().__init__()
        if (kind is OperatorKind.RELAY_ATTENTION) != (relay_mixer is not None):
            raise ValueError(f"a relay mixer belongs to relay attention blocks only, not to a {kind.value} block")
        self.kind = kind
        self.operator = operator
        self.mixer = mixer
        self.relay_mixer = relay_mixer
        #: When set, the operator is not run and its output, relay update included, is 0: the block only
        #: rotates the streams.
        self.silenced = False

    def forward(self, streams: torch.Tensor, relays: torch.Tensor, layout: BatchLayout) -> tuple[torch.Tensor, torch.Tensor]:
        """`streams` `[B, T, 4, d]` and `relays` `[D, 16, 4, d]` after this block. Other kinds pass relays on as they are."""
        read = self.mixer.read(streams)
        if self.relay_mixer is not None:
            relay_read = self.relay_mixer.read(relays)

            def write_relays(update: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                fresh = self.relay_mixer.write(relay_read, update)
                return self.relay_mixer.read_work(fresh), fresh

            if self.silenced:
                output = torch.zeros_like(read.work)
                _, relays = write_relays(torch.zeros_like(relay_read.work))
            else:
                output, relays = self.operator(read.work, relay_read.work, layout, write_relays)
        elif self.silenced:
            output = torch.zeros_like(read.work)
        else:
            output = self.operator(read.work, layout)
        written = self.mixer.write(read, zero_padding(output, layout))
        return zero_padding(written, layout), relays


class Backbone(nn.Module):
    def __init__(
        self,
        blocks: list[BackboneBlock],
        relay_start: RelayStreamStart,
        early_readout: StreamReadout,
        final_readout: StreamReadout,
        early_bank_after_block: int,
    ):
        super().__init__()
        if not 1 <= early_bank_after_block <= len(blocks):
            raise ValueError(f"the early bank is read after block {early_bank_after_block} of {len(blocks)}")
        self.blocks = nn.ModuleList(blocks)
        self.relay_start = relay_start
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
        """`streams` `[B, T, 4, d]` from the stream start. Relays start from the learned slots in every document.

        The layout holds no padding documents, so every relay stream belongs to a real document and none is
        selected away (the Rust build selects away the relays of documents beyond `document_count`).
        """
        streams = zero_padding(streams, layout)
        relays = self.relay_start(layout.document_count)
        h_early = None
        for number, block in enumerate(self.blocks, start=1):
            streams, relays = block(streams, relays, layout)
            if number == self.early_bank_after_block:
                h_early = zero_padding(self.early_readout(streams), layout)
        h_final = zero_padding(self.final_readout(streams), layout)
        return BackboneOutput(h_early, h_final, relays)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """Loads every block, the relay start and the readouts from `weights("encoder.backbone.")`."""
        for index, block in enumerate(self.blocks):
            block.operator.load_rust(tensors_under(tensors, f"stages.{index}.operator.{block.kind.rust_name}."))
            block.mixer.load_rust(tensors_under(tensors, f"stages.{index}.ohc."))
            if block.relay_mixer is not None:
                block.relay_mixer.load_rust(tensors_under(tensors, f"stages.{index}.relay_ohc."))
        self.relay_start.load_rust(tensors_under(tensors, "relay_init."))
        self.early_readout.load_rust(tensors_under(tensors, "early_readout."))
        self.final_readout.load_rust(tensors_under(tensors, "final_readout."))
