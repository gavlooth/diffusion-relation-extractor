"""The whole encoder: embedding, stream start, the blocks, the banks; and the maps from its width to the head's.

`Encoder` in `rust/crates/dre-encoder/src/encoder.rs` and `EncoderBankProjection` in `rust/src/model.rs`.
Every width, count and epsilon comes from the snapshot's configuration (`EncoderSettings.from_rust`).
"""

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from dre.layout import BatchLayout
from dre.encoder.backbone import Backbone, BackboneBlock, BackboneOutput
from dre.encoder.embedding import FactorisedEmbedding
from dre.encoder.mlp import SwiGlu
from dre.encoder.rust_weights import copy_linear_weight, copy_tensor, tensors_under
from dre.encoder.schedule import EARLY_BANK_AFTER_BLOCK, OperatorKind
from dre.encoder.streams import STREAMS, RelayStreamStart, StreamMixer, StreamReadout, StreamStart, rms_norm

#: Epsilon of the relay norm of the bank maps: Burn's `RmsNormConfig` default, which `EncoderBankProjection`
#: uses (the snapshot's configuration does not record it).
RELAY_NORM_EPSILON = 1e-5


@dataclass(frozen=True)
class EncoderSettings:
    vocabulary: int
    embedding_width: int
    width: int
    max_tokens: int
    stream_perturbation_std: float
    relay_slots: int
    relay_perturbation_std: float
    mixer_gate_scale_init: float
    mixer_write_scale_init: float
    mixer_gate_norm_epsilon: float
    mixer_norm_epsilon: float
    readout_epsilon: float
    readout_norm_epsilon: float
    #: Kind and Rust settings (`block_configs[i].<kind>`) of every block, in order.
    blocks: tuple[tuple[OperatorKind, dict], ...]
    early_bank_after_block: int = EARLY_BANK_AFTER_BLOCK

    @classmethod
    def from_rust(cls, config: dict) -> "EncoderSettings":
        """From a snapshot's `config.json`."""
        encoder = config["encoder"]
        backbone = encoder["backbone"]
        kinds = tuple(OperatorKind(name) for name in backbone["schedule"])
        blocks = []
        for index, (kind, block) in enumerate(zip(kinds, backbone["block_configs"], strict=True)):
            (name, settings), = block.items()
            if name != kind.rust_name:
                raise ValueError(f"block {index + 1} is {kind.value} in the schedule but {name} in block_configs")
            blocks.append((kind, settings))
        widths = {
            "embedding": encoder["embedding"]["d_model"],
            "stream_init": encoder["stream_init"]["d_model"],
            "ohc": backbone["ohc"]["d_model"],
            "readout": backbone["readout"]["d_model"],
            "relay_init": backbone["relay_init"]["d_model"],
        }
        if set(widths.values()) != {backbone["d_model"]}:
            raise ValueError(f"widths {widths} differ from backbone.d_model {backbone['d_model']}")
        return cls(
            vocabulary=encoder["embedding"]["vocab_size"],
            embedding_width=encoder["embedding"]["embedding_dim"],
            width=backbone["d_model"],
            max_tokens=encoder["max_tokens"],
            stream_perturbation_std=encoder["stream_init"]["perturbation_std"],
            relay_slots=backbone["relay_init"]["relay_slots"],
            relay_perturbation_std=backbone["relay_init"]["perturbation_std"],
            mixer_gate_scale_init=backbone["ohc"]["gate_scale_init"],
            mixer_write_scale_init=backbone["ohc"]["write_scale_init"],
            mixer_gate_norm_epsilon=backbone["ohc"]["gate_norm_epsilon"],
            mixer_norm_epsilon=backbone["ohc"]["norm_epsilon"],
            readout_epsilon=backbone["readout"]["epsilon"],
            readout_norm_epsilon=backbone["readout"]["norm_epsilon"],
            blocks=tuple(blocks),
        )

    def mixer(self) -> StreamMixer:
        return StreamMixer(
            self.width,
            self.mixer_gate_scale_init,
            self.mixer_write_scale_init,
            self.mixer_gate_norm_epsilon,
            self.mixer_norm_epsilon,
        )


def _local_attention(settings: dict) -> nn.Module:
    from dre.encoder.attention import LocalAttention

    return LocalAttention(settings["d"], settings["heads"], settings["head_dim"])


def _relay_attention(settings: dict) -> nn.Module:
    from dre.encoder.attention import LocalGlobalRelaySparse

    return LocalGlobalRelaySparse(settings["d"], settings["heads"], settings["head_dim"])


def _wavelet(settings: dict) -> nn.Module:
    from dre.encoder.wavelet import WaveletDyn

    return WaveletDyn(
        settings["d_model"],
        settings["levels"],
        settings["groups"],
        settings["coarse_gate_init"],
        settings["detail_gate_init"],
    )


def _ngram_memory(settings: dict) -> nn.Module:
    from dre.encoder.ngram_memory import NgramMemory

    return NgramMemory.from_config(settings)


def _kron_hola(settings: dict) -> nn.Module:
    from dre.encoder.kron_hola import BidirKronHola

    return BidirKronHola(**{name: value for name, value in settings.items() if name != "precision"})


def _swiglu(settings: dict) -> nn.Module:
    return SwiGlu(settings["d_model"], settings["d_ff"])


#: Builds a block's operator from its Rust settings. Pass a changed table to `Encoder` to replace a kind.
OPERATOR_BUILDERS: dict[OperatorKind, Callable[[dict], nn.Module]] = {
    OperatorKind.LOCAL_ATTENTION: _local_attention,
    OperatorKind.RELAY_ATTENTION: _relay_attention,
    OperatorKind.WAVELET: _wavelet,
    OperatorKind.NGRAM_MEMORY: _ngram_memory,
    OperatorKind.KRON_HOLA: _kron_hola,
    OperatorKind.SWIGLU: _swiglu,
}


class Encoder(nn.Module):
    def __init__(self, settings: EncoderSettings, builders: dict[OperatorKind, Callable[[dict], nn.Module]] = OPERATOR_BUILDERS):
        super().__init__()
        self.max_tokens = settings.max_tokens
        self.embedding = FactorisedEmbedding(settings.vocabulary, settings.embedding_width, settings.width)
        self.stream_start = StreamStart(settings.width, settings.stream_perturbation_std)
        blocks = [
            BackboneBlock(
                kind,
                builders[kind](block_settings),
                settings.mixer(),
                settings.mixer() if kind is OperatorKind.RELAY_ATTENTION else None,
            )
            for kind, block_settings in settings.blocks
        ]
        self.backbone = Backbone(
            blocks,
            RelayStreamStart(settings.width, settings.relay_slots, settings.relay_perturbation_std),
            StreamReadout(settings.width, settings.readout_epsilon, settings.readout_norm_epsilon),
            StreamReadout(settings.width, settings.readout_epsilon, settings.readout_norm_epsilon),
            settings.early_bank_after_block,
        )

    def streams(self, input_ids: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        """The four streams `[B, T, 4, d]` the first block reads."""
        longest = max((length for row in layout.documents_per_row for length in row), default=0)
        if longest > self.max_tokens:
            raise ValueError(f"a document has {longest} tokens; the encoder reads at most {self.max_tokens}")
        return self.stream_start(self.embedding(input_ids, layout), layout)

    def forward(self, input_ids: torch.Tensor, layout: BatchLayout) -> BackboneOutput:
        """Token ids `[B, T]` of the documents in `layout` to `h_early`, `h_final` and `relays_final`."""
        return self.backbone(self.streams(input_ids, layout), layout)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("encoder.")`."""
        self.embedding.load_rust(tensors_under(tensors, "embedding."))
        self.stream_start.load_rust(tensors_under(tensors, "stream_init."))
        self.backbone.load_rust(tensors_under(tensors, "backbone."))


class EncoderBankProjection(nn.Module):
    """Maps the banks from the encoder width to the head width; normalises each relay over its four streams.

    `EncoderBankProjection` in `rust/src/model.rs`: `h · W_early`, `h · W_final` with `W: [d_enc, d_head]` and
    no bias, and `RMSNorm` of each relay's flattened streams `[4 d_enc]`.
    """

    def __init__(self, encoder_width: int, head_width: int, relay_norm_epsilon: float):
        super().__init__()
        if not 0 < head_width <= encoder_width:
            raise ValueError(f"head width {head_width} must lie in 1..={encoder_width}")
        self.early = nn.Linear(encoder_width, head_width, bias=False)
        self.final_bank = nn.Linear(encoder_width, head_width, bias=False)
        self.relay_norm_gain = nn.Parameter(torch.ones(STREAMS * encoder_width))
        self.relay_norm_epsilon = relay_norm_epsilon
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # The first head_width encoder channels start as the identity; the rest of the map starts
        # U(−1/√added, 1/√added), as the Rust initialisation.
        for linear in (self.early, self.final_bank):
            head_width, encoder_width = linear.weight.shape
            added = encoder_width - head_width
            with torch.no_grad():
                linear.weight.zero_()
                linear.weight[:, :head_width] = torch.eye(head_width)
                if added:
                    limit = 1.0 / math.sqrt(added)
                    linear.weight[:, head_width:].uniform_(-limit, limit)
        nn.init.ones_(self.relay_norm_gain)

    def forward(self, banks: BackboneOutput) -> BackboneOutput:
        relays = banks.relays_final
        normalised = rms_norm(relays.flatten(-2), self.relay_norm_gain, self.relay_norm_epsilon)
        return BackboneOutput(self.early(banks.h_early), self.final_bank(banks.h_final), normalised.unflatten(-1, relays.shape[-2:]))

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("encoder_bank_projection.")`."""
        copy_linear_weight(self.early, tensors, "early.weight")
        copy_linear_weight(self.final_bank, tensors, "final_bank.weight")
        copy_tensor(self.relay_norm_gain, tensors, "relay_norm.gamma")
