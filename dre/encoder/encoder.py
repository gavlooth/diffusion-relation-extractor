"""The whole encoder: embedding, stream start, the blocks, the banks; and the maps from its width to the head's.

`Encoder` in `rust/crates/dre-encoder/src/encoder.rs` and `EncoderBankProjection` in `rust/src/model.rs`.
Legacy Rust settings and tensor names are translated at the import boundary, never by the operator itself.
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
from dre.encoder.rust_weights import copy_linear_weight, tensors_under
from dre.encoder.schedule import A5_SCHEDULE, EARLY_BANK_AFTER_BLOCK, GROWN_SCHEDULE, INSERT_AFTER, OperatorKind
from dre.encoder.streams import StreamMixer, StreamReadout, StreamStart


_LOCAL = "LocalAttention"
_HYBRID = "LocalGlobalRelaySparse"


def grown_config(config: dict) -> dict:
    """Keep the original Rust weight layout and record the 30-block schedule for native snapshots."""
    encoder = config["encoder"]
    backbone = encoder["backbone"]
    return {**config, "encoder": {**encoder, "backbone": {**backbone, "native_schedule": GROWN_SCHEDULE}}}


def retired_rust_encoder_tensors(config: dict) -> set[str]:
    """Exact retired Rust paths, qualified as in the full model snapshot; no wildcard skips."""
    backbone = config["encoder"]["backbone"]
    retired = set()
    if "relay_init" in backbone:
        retired.add("encoder_bank_projection.relay_norm.gamma")
        retired.update(f"encoder.backbone.relay_init.{name}" for name in ("relay_vectors", "scales", "offsets"))
    linears = ("query", "key", "value", "output")
    for index, kind in enumerate(backbone["schedule"]):
        if kind not in (_LOCAL, _HYBRID):
            continue
        prefix = f"encoder.backbone.stages.{index}."
        layers = linears
        if kind == _HYBRID:
            layers = tuple(f"{bank}_{name}" for bank in ("source", "relay") for name in linears)
            retired.update(prefix + "relay_ohc." + name for name in (
                "gate_projection.weight", "read_bias", "write_bias", "mix_bias", "read_scale",
                "write_gate_scale", "write_scale", "stream_norm.gamma",
            ))
        retired.update(f"{prefix}operator.{kind}.{layer}.{part}" for layer in layers for part in ("weight", "bias"))
    return retired


@dataclass(frozen=True)
class EncoderSettings:
    vocabulary: int
    embedding_width: int
    width: int
    max_tokens: int
    stream_perturbation_std: float
    mixer_gate_scale_init: float
    mixer_write_scale_init: float
    mixer_gate_norm_epsilon: float
    mixer_norm_epsilon: float
    readout_epsilon: float
    readout_norm_epsilon: float
    #: Kind and constructor settings of each block, in source order.
    blocks: tuple[tuple[OperatorKind, dict], ...]
    early_bank_after_block: int = EARLY_BANK_AFTER_BLOCK
    #: Zero-based snapshot block per native block; None means the whole block starts at identity.
    rust_indices: tuple[int | None, ...] = ()

    @classmethod
    def from_rust(cls, config: dict) -> "EncoderSettings":
        """From a snapshot's `config.json`."""
        encoder = config["encoder"]
        backbone = encoder["backbone"]
        blocks = []
        for index, (scheduled, block) in enumerate(zip(backbone["schedule"], backbone["block_configs"], strict=True)):
            (name, settings), = block.items()
            replaced = scheduled in (_LOCAL, _HYBRID)
            kind = OperatorKind.GRASSMANN if replaced else OperatorKind(scheduled)
            if name != (scheduled if replaced else kind.rust_name):
                raise ValueError(f"block {index + 1} is {scheduled} in the schedule but {name} in block_configs")
            if replaced:
                width = settings["d"]
                if width != backbone["d_model"] or width != settings["heads"] * settings["head_dim"]:
                    raise ValueError(f"block {index + 1}: inconsistent Rust attention width {width}")
                settings = {"width": width}
            blocks.append((kind, settings))
        rust_indices = []
        if "native_schedule" in backbone:
            if backbone["native_schedule"] != GROWN_SCHEDULE or tuple(kind for kind, _ in blocks) != A5_SCHEDULE:
                raise ValueError(f"{GROWN_SCHEDULE} requires the 20-block A5 snapshot schedule")
            # Use the first existing settings of each kind, not the wide terminal SwiGlu.
            templates = {}
            for kind, settings in blocks:
                templates.setdefault(kind, settings)
            grown = []
            for index, block in enumerate(blocks):
                grown.append(block)
                rust_indices.append(index)
                for kind in INSERT_AFTER.get(index + 1, ()):
                    grown.append((kind, templates[kind]))
                    rust_indices.append(None)
            blocks = grown
        widths = {
            "embedding": encoder["embedding"]["d_model"],
            "stream_init": encoder["stream_init"]["d_model"],
            "ohc": backbone["ohc"]["d_model"],
            "readout": backbone["readout"]["d_model"],
        }
        if set(widths.values()) != {backbone["d_model"]}:
            raise ValueError(f"widths {widths} differ from backbone.d_model {backbone['d_model']}")
        return cls(
            vocabulary=encoder["embedding"]["vocab_size"],
            embedding_width=encoder["embedding"]["embedding_dim"],
            width=backbone["d_model"],
            max_tokens=encoder["max_tokens"],
            stream_perturbation_std=encoder["stream_init"]["perturbation_std"],
            mixer_gate_scale_init=backbone["ohc"]["gate_scale_init"],
            mixer_write_scale_init=backbone["ohc"]["write_scale_init"],
            mixer_gate_norm_epsilon=backbone["ohc"]["gate_norm_epsilon"],
            mixer_norm_epsilon=backbone["ohc"]["norm_epsilon"],
            readout_epsilon=backbone["readout"]["epsilon"],
            readout_norm_epsilon=backbone["readout"]["norm_epsilon"],
            blocks=tuple(blocks),
            rust_indices=tuple(rust_indices),
        )

    def mixer(self, identity_start: bool = False, groups: int = 1) -> StreamMixer:
        return StreamMixer(
            self.width,
            self.mixer_gate_scale_init,
            self.mixer_write_scale_init,
            self.mixer_gate_norm_epsilon,
            self.mixer_norm_epsilon,
            identity_start=identity_start,
            groups=groups,
        )


def _grassmann(settings: dict) -> nn.Module:
    from dre.encoder.grassmann import GrassmannMixer

    return GrassmannMixer(**settings)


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


#: Builds each source operator from its settings.
OPERATOR_BUILDERS: dict[OperatorKind, Callable[[dict], nn.Module]] = {
    OperatorKind.GRASSMANN: _grassmann,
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
        self.rust_indices = settings.rust_indices or tuple(range(len(settings.blocks)))
        blocks = []
        for (kind, block_settings), source in zip(settings.blocks, self.rust_indices, strict=True):
            operator = builders[kind](block_settings)
            if source is None and kind is not OperatorKind.GRASSMANN:
                # Wavelet, bidirectional KronHola and SwiGlu all end with this bias-free linear.
                nn.init.zeros_(operator.output.weight)
            groups = getattr(operator, "groups", 1)
            blocks.append(BackboneBlock(kind, operator, settings.mixer(identity_start=source is None, groups=groups)))
        self.backbone = Backbone(
            blocks,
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
        """Token ids `[B, T]` of the documents in `layout` to the early and final token banks."""
        return self.backbone(self.streams(input_ids, layout), layout)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("encoder.")`."""
        self.embedding.load_rust(tensors_under(tensors, "embedding."))
        self.stream_start.load_rust(tensors_under(tensors, "stream_init."))
        self.backbone.load_rust(tensors_under(tensors, "backbone."), self.rust_indices)

    def new_parameter_names(self) -> set[str]:
        """Inserted blocks, replacement operators, and new grouped mixer predictors."""
        names = set()
        for index, (block, source) in enumerate(zip(self.backbone.blocks, self.rust_indices, strict=True)):
            prefix = f"backbone.blocks.{index}."
            if source is None:
                names.update(prefix + name for name, _ in block.named_parameters())
            elif block.kind is OperatorKind.GRASSMANN:
                names.update(prefix + "operator." + name for name, _ in block.operator.named_parameters())
            names.update(prefix + "mixer." + name for name in block.mixer.new_parameter_names())
        return names


class EncoderBankProjection(nn.Module):
    """Maps the early and final token banks from encoder width to head width without bias."""

    def __init__(self, encoder_width: int, head_width: int):
        super().__init__()
        if not 0 < head_width <= encoder_width:
            raise ValueError(f"head width {head_width} must lie in 1..={encoder_width}")
        self.early = nn.Linear(encoder_width, head_width, bias=False)
        self.final_bank = nn.Linear(encoder_width, head_width, bias=False)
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

    def forward(self, banks: BackboneOutput) -> BackboneOutput:
        return BackboneOutput(self.early(banks.h_early), self.final_bank(banks.h_final))

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("encoder_bank_projection.")`."""
        copy_linear_weight(self.early, tensors, "early.weight")
        copy_linear_weight(self.final_bank, tensors, "final_bank.weight")
