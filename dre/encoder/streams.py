"""The four residual streams of the encoder and their mixer, oHC (Guo et al., arXiv:2609.02672v1).

Same mathematics as `rust/crates/dre-ohc/src`; equations, sources and adaptations in `docs/references/ohc.md`.

Per position `t`, streams `X_t` of shape `[4, d]` and `x_t = vec(X_t)` of width `4d`:

    x'_t = x_t / (sqrt(mean(x_t²)) + ε_g)                 the epsilon is outside the root (Megatron mHC)
    p_t  = x'_t W                                         W: [4d, 16], no bias
    a_t  = σ(α_read p_t[0:4] + β_read) + 1e-6             read weights
    b_t  = 2 σ(α_write p_t[4:8] + β_write)                write weights
    Q_t  = rotation(α_mix p_t[8:16] + β_mix)               in SO(4), from a pair of unit quaternions
    u_t  = Σ_s a_ts RMSNorm(X_ts)                          what the block's operator reads
    X'_t = Q_t X_t + γ b_t f_tᵀ                            f = the operator's output

Every map is per position, so documents and padding stay apart.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from dre.layout import BatchLayout
from dre.encoder.rust_weights import copy_linear_weight, copy_tensor

#: oHC defines its mixer on exactly four streams (a rotation of R⁴ by a quaternion pair, oHC §3.6).
STREAMS = 4

#: Logits of one rotation: four per quaternion (oHC Eq. 12).
ROTATION_LOGITS = 8

#: ε of oHC Eq. (12). Appendix 10 asks only that 1 + ε round to 1 in 32-bit, so that zero logits give the
#: identity exactly; the Rust build uses 1e-12 (`dre-ohc/src/rotation.rs`).
QUATERNION_EPSILON = 1e-12

#: Added to the read weights, as Megatron's `h_pre = σ(·) + 1e-6` that oHC §5 says it shares.
READ_WEIGHT_FLOOR = 1e-6

# Left multiplication L_q and right multiplication by the conjugate R_r̄ of oHC Eq. (15):
# entry (row, column) is sign · quaternion[index].
_LEFT = (
    ((1, 0), (-1, 1), (-1, 2), (-1, 3)),
    ((1, 1), (1, 0), (-1, 3), (1, 2)),
    ((1, 2), (1, 3), (1, 0), (-1, 1)),
    ((1, 3), (-1, 2), (1, 1), (1, 0)),
)
_RIGHT_CONJUGATE = (
    ((1, 0), (1, 1), (1, 2), (1, 3)),
    ((-1, 1), (1, 0), (-1, 3), (1, 2)),
    ((-1, 2), (1, 3), (1, 0), (-1, 1)),
    ((-1, 3), (-1, 2), (1, 1), (1, 0)),
)


def _product_pattern() -> torch.Tensor:
    """`[16, 16]` matrix `M` with `vec(L_q R_r̄) = vec(q rᵀ) M` (oHC Appendix 8): row `a·4+b`, column `i·4+j`."""
    pattern = torch.zeros(16, 16)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                left_sign, a = _LEFT[i][k]
                right_sign, b = _RIGHT_CONJUGATE[k][j]
                pattern[a * 4 + b, i * 4 + j] += left_sign * right_sign
    return pattern


def zero_padding(values: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
    """`values` `[B, T, ...]` with every padded position selected to exactly 0.

    A selection, not a product: a NaN at padding neither reaches the output nor the gradients.
    """
    invalid = layout.invalid.reshape(layout.invalid.shape[:2] + (1,) * (values.dim() - 2))
    return values.masked_fill(invalid, 0.0)


class QuaternionRotation(nn.Module):
    """Rotations `[..., 4, 4]` from logits `[..., 8]` (oHC Eq. 8, 12, 15); zero logits give the identity."""

    def __init__(self):
        super().__init__()
        self.register_buffer("pattern", _product_pattern(), persistent=False)
        self.register_buffer(
            "identity_offset", torch.tensor([1.0, 0, 0, 0, 1.0, 0, 0, 0]), persistent=False
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] != ROTATION_LOGITS:
            raise ValueError(f"a quaternion pair needs {ROTATION_LOGITS} logits, got {logits.shape[-1]}")
        raw = logits + self.identity_offset
        q = _unit_quaternion(raw[..., :4])
        r = _unit_quaternion(raw[..., 4:])
        products = q.unsqueeze(-1) * r.unsqueeze(-2)
        return (products.flatten(-2) @ self.pattern).unflatten(-1, (4, 4))


def _unit_quaternion(raw: torch.Tensor) -> torch.Tensor:
    return raw / (raw.square().sum(-1, keepdim=True) + QUATERNION_EPSILON).sqrt()


class StreamStart(nn.Module):
    """Token features `[B, T, d]` to four streams `[B, T, 4, d]`: `X_ts = scale_s ⊙ e_t + offset_s`.

    `StreamInit` in `dre-ohc/src/streams.rs`. Padded positions are exactly 0, offsets included.
    """

    def __init__(self, width: int, perturbation_std: float):
        super().__init__()
        self.scales = nn.Parameter(torch.empty(STREAMS, width))
        self.offsets = nn.Parameter(torch.empty(STREAMS, width))
        self.perturbation_std = perturbation_std
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.scales, 1.0, self.perturbation_std)
        nn.init.normal_(self.offsets, 0.0, self.perturbation_std)

    def forward(self, features: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        features = zero_padding(features, layout)
        streams = features.unsqueeze(2) * self.scales + self.offsets
        return zero_padding(streams, layout)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        copy_tensor(self.scales, tensors, "scales")
        copy_tensor(self.offsets, tensors, "offsets")


class RelayStreamStart(nn.Module):
    """Learned relay positions of every document, as four streams `[D, slots, 4, d]`.

    `RelayStreamInit` in `dre-ohc/src/relay_streams.rs`: the same learned slots start every document.
    """

    def __init__(self, width: int, slots: int, perturbation_std: float):
        super().__init__()
        self.relay_vectors = nn.Parameter(torch.empty(slots, width))
        self.scales = nn.Parameter(torch.empty(STREAMS, width))
        self.offsets = nn.Parameter(torch.empty(STREAMS, width))
        self.perturbation_std = perturbation_std
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # E ~ N(0, 1) and P ~ U(−1/√d_emb, 1/√d_emb) give the projected source features variance 1/3;
        # the relays start at that variance (relay_streams.rs, `PROJECTED_SOURCE_VARIANCE`).
        nn.init.normal_(self.relay_vectors, 0.0, math.sqrt(1.0 / 3.0))
        nn.init.normal_(self.scales, 1.0, self.perturbation_std)
        nn.init.normal_(self.offsets, 0.0, self.perturbation_std)

    def forward(self, documents: int) -> torch.Tensor:
        streams = self.relay_vectors.unsqueeze(1) * self.scales + self.offsets
        return streams.expand(documents, *streams.shape)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        copy_tensor(self.relay_vectors, tensors, "relay_vectors")
        copy_tensor(self.scales, tensors, "scales")
        copy_tensor(self.offsets, tensors, "offsets")


@dataclass
class MixerRead:
    """What the mixer read from the streams, and what its write needs."""

    #: `u`, the operator's input, `[..., d]`.
    work: torch.Tensor
    #: The streams read, `[..., 4, d]`.
    streams: torch.Tensor
    #: `Q`, `[..., 4, 4]`.
    mix: torch.Tensor
    #: `b`, `[..., 4]`.
    write_weights: torch.Tensor


class StreamMixer(nn.Module):
    """oHC read and write around one block (`OhcStage` in `dre-ohc/src/stage.rs`).

    Works on any leading shape: source streams `[B, T, 4, d]` and relay streams `[D, slots, 4, d]`.
    `mix_scale` is α_mix, fixed at its initial value (oHC §5 "Implementation"); in the Rust build it equals
    the initial α_read and α_write (`ohc.gate_scale_init`).
    """

    def __init__(
        self,
        width: int,
        gate_scale_init: float,
        write_scale_init: float,
        gate_norm_epsilon: float,
        norm_epsilon: float,
    ):
        super().__init__()
        self.width = width
        self.gate_scale_init = gate_scale_init
        self.write_scale_init = write_scale_init
        self.mix_scale = gate_scale_init
        self.gate_norm_epsilon = gate_norm_epsilon
        self.norm_epsilon = norm_epsilon
        self.gate_projection = nn.Linear(STREAMS * width, 2 * STREAMS + ROTATION_LOGITS, bias=False)
        self.read_bias = nn.Parameter(torch.empty(STREAMS))
        self.write_bias = nn.Parameter(torch.empty(STREAMS))
        self.mix_bias = nn.Parameter(torch.empty(ROTATION_LOGITS))
        self.read_scale = nn.Parameter(torch.empty(1))
        self.write_gate_scale = nn.Parameter(torch.empty(1))
        self.write_scale = nn.Parameter(torch.empty(1))
        self.stream_norm_gain = nn.Parameter(torch.empty(width))
        self.rotation = QuaternionRotation()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Xavier-uniform limit of Megatron's projection [4d → n² + 2n = 24] (ohc.md, "Initialization").
        limit = math.sqrt(6.0 / (STREAMS * self.width + STREAMS * STREAMS + 2 * STREAMS))
        nn.init.uniform_(self.gate_projection.weight, -limit, limit)
        # Megatron starts every gate bias at 0 (ohc.md, "Initialization"). The Rust build started the read bias
        # at −ln 3, a choice the note records without a reason; this port follows Megatron.
        nn.init.zeros_(self.read_bias)
        nn.init.zeros_(self.write_bias)
        nn.init.zeros_(self.mix_bias)
        nn.init.constant_(self.read_scale, self.gate_scale_init)
        nn.init.constant_(self.write_gate_scale, self.gate_scale_init)
        nn.init.constant_(self.write_scale, self.write_scale_init)
        nn.init.ones_(self.stream_norm_gain)

    def gates(self, streams: torch.Tensor) -> torch.Tensor:
        """`p = x' W`, `[..., 16]`: the flattened streams divided by their RMS plus ε_g, then projected."""
        mean_square = streams.square().mean((-2, -1)).unsqueeze(-1)
        zero = mean_square == 0
        # The square root is never differentiated at zero: there its branch is replaced by a constant, so
        # the derivative of the whole map at zero is W / ε_g, as the formula x / (RMS(x) + ε_g) has.
        rms = torch.where(zero, 1.0, mean_square).sqrt().masked_fill(zero, 0.0)
        return self.gate_projection(streams.flatten(-2)) / (rms + self.gate_norm_epsilon)

    def _read_work(self, streams: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        read_weights = torch.sigmoid(gates[..., :STREAMS] * self.read_scale + self.read_bias) + READ_WEIGHT_FLOOR
        stream_rms = (streams.square().mean(-1) + self.norm_epsilon).sqrt()
        weighted = (read_weights / stream_rms).unsqueeze(-2)
        return (weighted @ streams).squeeze(-2) * self.stream_norm_gain

    def read_work(self, streams: torch.Tensor) -> torch.Tensor:
        """`u = Σ_s a_s RMSNorm(X_s)`, `[..., d]`."""
        return self._read_work(streams, self.gates(streams))

    def read(self, streams: torch.Tensor) -> MixerRead:
        if streams.shape[-2:] != (STREAMS, self.width):
            raise ValueError(f"streams of shape {tuple(streams.shape)}; the mixer reads [..., {STREAMS}, {self.width}]")
        gates = self.gates(streams)
        write_weights = 2.0 * torch.sigmoid(
            gates[..., STREAMS : 2 * STREAMS] * self.write_gate_scale + self.write_bias
        )
        mix = self.rotation(gates[..., 2 * STREAMS :] * self.mix_scale + self.mix_bias)
        return MixerRead(self._read_work(streams, gates), streams, mix, write_weights)

    def write(self, read: MixerRead, output: torch.Tensor) -> torch.Tensor:
        """`X' = Q X + γ b fᵀ`."""
        if output.shape != read.work.shape:
            raise ValueError(f"operator output {tuple(output.shape)} differs from its input {tuple(read.work.shape)}")
        rotated = read.mix @ read.streams
        return rotated + (read.write_weights * self.write_scale).unsqueeze(-1) * output.unsqueeze(-2)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        copy_linear_weight(self.gate_projection, tensors, "gate_projection.weight")
        for name in ("read_bias", "write_bias", "mix_bias", "read_scale", "write_gate_scale", "write_scale"):
            copy_tensor(getattr(self, name), tensors, name)
        copy_tensor(self.stream_norm_gain, tensors, "stream_norm.gamma")


class StreamReadout(nn.Module):
    """Four streams `[B, T, 4, d]` to one bank `[B, T, d]` (`OhcReadout` in `dre-ohc/src/readout.rs`).

    Megatron's hybrid-stack readout followed by its final norm (ohc.md, item 7):

        c_t = σ(s · (x_t W_c) / sqrt(mean(x_t²) + ε_n) + β_c) + ε,   H_t = RMSNorm(Σ_s c_ts X_ts)
    """

    def __init__(self, width: int, epsilon: float, norm_epsilon: float):
        super().__init__()
        self.width = width
        self.epsilon = epsilon
        self.norm_epsilon = norm_epsilon
        self.gate_projection = nn.Linear(STREAMS * width, STREAMS, bias=False)
        self.gate_bias = nn.Parameter(torch.empty(STREAMS))
        self.gate_scale = nn.Parameter(torch.empty(1))
        self.norm_gain = nn.Parameter(torch.empty(width))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Xavier-uniform limit of Megatron's `hc_head_fn: [n, n·C]`.
        limit = math.sqrt(6.0 / (STREAMS * self.width + STREAMS))
        nn.init.uniform_(self.gate_projection.weight, -limit, limit)
        nn.init.zeros_(self.gate_bias)
        nn.init.ones_(self.gate_scale)
        nn.init.ones_(self.norm_gain)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        flat = streams.flatten(-2)
        inverse_rms = (flat.square().mean(-1, keepdim=True) + self.norm_epsilon).rsqrt()
        weights = torch.sigmoid(self.gate_projection(flat) * inverse_rms * self.gate_scale + self.gate_bias)
        combined = ((weights + self.epsilon).unsqueeze(-1) * streams).sum(-2)
        return rms_norm(combined, self.norm_gain, self.norm_epsilon)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        copy_linear_weight(self.gate_projection, tensors, "gate_projection.weight")
        copy_tensor(self.gate_bias, tensors, "gate_bias")
        copy_tensor(self.gate_scale, tensors, "gate_scale")
        copy_tensor(self.norm_gain, tensors, "norm.gamma")


def rms_norm(values: torch.Tensor, gain: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Burn's `RmsNorm`: `x / sqrt(mean(x²) + ε) · gain` over the last axis."""
    return values / (values.square().mean(-1, keepdim=True) + epsilon).sqrt() * gain
