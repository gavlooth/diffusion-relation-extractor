"""Four residual streams, oHC rotation and sigmoid gates, with grouped branch interfaces (GHC).

Sources and departures: `docs/references/ohc.md` and `docs/references/ghc.md`.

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

    def __init__(self, *, identity_start: bool = False):
        super().__init__()
        self.identity_start = identity_start
        self.register_buffer("pattern", _product_pattern(), persistent=False)
        self.register_buffer(
            "identity_offset", torch.tensor([1.0, 0, 0, 0, 1.0, 0, 0, 0]), persistent=False
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] != ROTATION_LOGITS:
            raise ValueError(f"a quaternion pair needs {ROTATION_LOGITS} logits, got {logits.shape[-1]}")
        raw = logits + self.identity_offset
        # New blocks need 1 + epsilon to round to 1 even in float64 (oHC Appendix 10).
        # Preserve the snapshot's exact normalization in its retained mixers.
        epsilon = min(QUATERNION_EPSILON, torch.finfo(raw.dtype).eps / 2) if self.identity_start else QUATERNION_EPSILON
        q = _unit_quaternion(raw[..., :4], epsilon)
        r = _unit_quaternion(raw[..., 4:], epsilon)
        products = q.unsqueeze(-1) * r.unsqueeze(-2)
        return (products.flatten(-2) @ self.pattern).unflatten(-1, (4, 4))


def _unit_quaternion(raw: torch.Tensor, epsilon: float) -> torch.Tensor:
    return raw / (raw.square().sum(-1, keepdim=True) + epsilon).sqrt()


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
    #: Group inputs minus `work`, `[r, B, T, d]`; group zero is the shared reference.
    differences: torch.Tensor | None = None
    #: Group write weights minus `write_weights`, `[..., r-1, 4]`.
    write_differences: torch.Tensor | None = None


class BranchProjection:
    """Partition existing projections without repeating an operator's nonlinear computation.

    The common projection is evaluated in its original order, plus grouped corrections.
    Zero corrections therefore preserve a loaded oHC block bit for bit, not just algebraically.
    `bands` describes band-major output rows, as in the wavelet gate projection.
    """

    def __init__(self, read: MixerRead | None = None, write_scale: torch.Tensor | None = None):
        self.read = read
        self.write_scale = write_scale
        self.write_delta = None

    def corrections(
        self, weights: list[torch.Tensor], *, groups: int, bands: tuple[int, ...],
        start: int = 0, transform=None,
    ) -> tuple[torch.Tensor, ...] | None:
        if self.read is None or self.read.differences is None:
            return None
        # Group-major reads feed one batched matrix multiply for every input projection.
        # The reference group's difference is identically zero, so do not project it.
        first = int(start == 0)
        differences = self.read.differences[start + first : start + groups]
        if transform is not None:
            differences = transform(differences)
        rows = [
            weight.reshape(band, groups, -1, weight.shape[-1]).transpose(0, 1).flatten(1, 2)[first:]
            for weight, band in zip(weights, bands, strict=True)
        ]
        correction = torch.bmm(
            differences.flatten(1, -2), torch.cat(rows, 1).transpose(-1, -2),
        )
        correction = nn.functional.pad(correction, (0, 0, 0, 0, first, 0))
        shape = self.read.work.shape[:-1]
        pieces = correction.split([row.shape[1] for row in rows], -1)
        return tuple(
            piece.reshape(groups, *shape, band, -1).movedim(0, -2).flatten(-3)
            for piece, band in zip(pieces, bands, strict=True)
        )

    def inputs(
        self, values: torch.Tensor, layers: tuple[nn.Linear, ...], *,
        groups: int, bands: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        projected = tuple(layer(values) for layer in layers)
        bands = bands if bands is not None else (1,) * len(layers)
        corrections = self.corrections([layer.weight for layer in layers], groups=groups, bands=bands)
        if corrections is None:
            return projected
        return tuple(value + correction for value, correction in zip(projected, corrections, strict=True))

    def output(self, values: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        projected = layer(values)
        if self.read is not None and self.read.write_differences is not None:
            groups = self.read.write_differences.shape[-2] + 1
            hidden = values.unflatten(-1, (groups, -1))[..., 1:, :]
            columns = layer.weight.unflatten(-1, (groups, -1))[:, 1:, :].transpose(0, 1)
            outputs = torch.einsum("...ri,rdi->...rd", hidden, columns)
            weights = self.read.write_differences * self.write_scale
            self.write_delta = weights.transpose(-1, -2) @ outputs
        return projected


class StreamMixer(nn.Module):
    """oHC read and write around one block (`OhcStage` in `dre-ohc/src/stage.rs`).

    Operates on each position's four source streams `[B, T, 4, d]`.
    `mix_scale` is α_mix, fixed at its initial value (oHC §5 "Implementation"); in the Rust build it equals
    the initial α_read and α_write (`ohc.gate_scale_init`).

    Departure from GHC: its Eq. (9) signed gates and fixed first read are not used; the
    trained sigmoid gates are required for an exact warm start. GHC tested identity stream
    propagation, not our retained oHC rotation. Eq. (11) calibrates only added predictors here.
    """

    def __init__(
        self,
        width: int,
        gate_scale_init: float,
        write_scale_init: float,
        gate_norm_epsilon: float,
        norm_epsilon: float,
        *,
        identity_start: bool = False,
        groups: int = 1,
    ):
        super().__init__()
        self.width = width
        if groups < 1:
            raise ValueError(f"a branch needs at least one group, got {groups}")
        self.groups = groups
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
        self.rotation = QuaternionRotation(identity_start=identity_start)
        if groups > 1:
            # Group zero retains every trained name and shape. Other groups learn differences.
            # A zero-initialized addition must not consume RNG and move later networks' initialization.
            self.group_projection = nn.utils.skip_init(
                nn.Linear, STREAMS * width, (groups - 1) * 2 * STREAMS, bias=False,
                device=self.gate_projection.weight.device, dtype=self.gate_projection.weight.dtype,
            )
            self.group_read_bias = nn.Parameter(torch.empty(groups - 1, STREAMS))
            self.group_write_bias = nn.Parameter(torch.empty(groups - 1, STREAMS))
            self.group_read_scale = nn.Parameter(torch.empty(groups - 1, STREAMS))
            self.group_write_scale = nn.Parameter(torch.empty(groups - 1, STREAMS))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Xavier-uniform limit of Megatron's projection [4d → n² + 2n = 24] (ohc.md, "Initialization").
        limit = math.sqrt(6.0 / (STREAMS * self.width + STREAMS * STREAMS + 2 * STREAMS))
        nn.init.uniform_(self.gate_projection.weight, -limit, limit)
        if self.rotation.identity_start:
            nn.init.zeros_(self.gate_projection.weight[2 * STREAMS :])
        # Megatron starts every gate bias at 0 (ohc.md, "Initialization"). The Rust build started the read bias
        # at −ln 3, a choice the note records without a reason; this port follows Megatron.
        nn.init.zeros_(self.read_bias)
        nn.init.zeros_(self.write_bias)
        nn.init.zeros_(self.mix_bias)
        nn.init.constant_(self.read_scale, self.gate_scale_init)
        nn.init.constant_(self.write_gate_scale, self.gate_scale_init)
        nn.init.constant_(self.write_scale, self.write_scale_init)
        nn.init.ones_(self.stream_norm_gain)
        if self.groups > 1:
            nn.init.zeros_(self.group_projection.weight)
            nn.init.zeros_(self.group_read_bias)
            nn.init.zeros_(self.group_write_bias)
            nn.init.ones_(self.group_read_scale)
            nn.init.ones_(self.group_write_scale)

    def gates(self, streams: torch.Tensor) -> torch.Tensor:
        """Original 16 oHC predictors, with their trained arithmetic and parameter shape."""
        return self.gate_projection(streams.flatten(-2)) / self._gate_divisor(streams)

    def _gate_divisor(self, streams: torch.Tensor) -> torch.Tensor:
        mean_square = streams.square().mean((-2, -1)).unsqueeze(-1)
        zero = mean_square == 0
        # The square root is never differentiated at zero: there its branch is replaced by a constant, so
        # the derivative of the whole map at zero is W / ε_g, as the formula x / (RMS(x) + ε_g) has.
        rms = torch.where(zero, 1.0, mean_square).sqrt().masked_fill(zero, 0.0)
        return rms + self.gate_norm_epsilon

    def read(self, streams: torch.Tensor) -> MixerRead:
        if streams.shape[-2:] != (STREAMS, self.width):
            raise ValueError(f"streams of shape {tuple(streams.shape)}; the mixer reads [..., {STREAMS}, {self.width}]")
        divisor = self._gate_divisor(streams)
        gates = self.gate_projection(streams.flatten(-2)) / divisor
        read_dynamic = gates[..., :STREAMS] * self.read_scale
        write_dynamic = gates[..., STREAMS : 2 * STREAMS] * self.write_gate_scale
        read_logits = read_dynamic + self.read_bias
        write_logits = write_dynamic + self.write_bias
        write_weights = 2.0 * torch.sigmoid(write_logits)
        mix = self.rotation(gates[..., 2 * STREAMS :] * self.mix_scale + self.mix_bias)
        read_sigmoid = torch.sigmoid(read_logits)
        read_weights = read_sigmoid + READ_WEIGHT_FLOOR
        stream_rms = (streams.square().mean(-1) + self.norm_epsilon).sqrt()
        weighted = (read_weights / stream_rms).unsqueeze(-2)
        work = (weighted @ streams).squeeze(-2) * self.stream_norm_gain
        differences = write_differences = None
        if self.groups > 1:
            # Eq. (11)'s entry-wise scales and 1/sqrt(d) apply to the added predictor directions.
            # Departure: retained sigmoid predictors and their learned scales are not recalibrated.
            added = self.group_projection(streams.flatten(-2)) / divisor / math.sqrt(self.width)
            added = added.unflatten(-1, (self.groups - 1, 2 * STREAMS))
            read_change = (
                (self.group_read_scale - 1) * read_dynamic.unsqueeze(-2)
                + self.group_read_scale * added[..., :STREAMS] + self.group_read_bias
            )
            write_change = (
                (self.group_write_scale - 1) * write_dynamic.unsqueeze(-2)
                + self.group_write_scale * added[..., STREAMS:] + self.group_write_bias
            )
            # Subtract identical sigmoid evaluations at load, rather than summing partitioned
            # outputs in a different floating-point order. Both differences are exactly zero.
            read_difference = (
                torch.sigmoid(read_logits.unsqueeze(-2) + read_change)
                - read_sigmoid.unsqueeze(-2)
            )
            differences = (read_difference / stream_rms.unsqueeze(-2)) @ streams * self.stream_norm_gain
            differences = torch.cat((torch.zeros_like(work).unsqueeze(0), differences.movedim(-2, 0)), 0)
            write_differences = (
                2.0 * torch.sigmoid(write_logits.unsqueeze(-2) + write_change)
                - write_weights.unsqueeze(-2)
            )
        return MixerRead(work, streams, mix, write_weights, differences, write_differences)

    def write(
        self, read: MixerRead, output: torch.Tensor, write_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`X' = Q X + γ Σ_i b_i F_i(u_i)`, evaluated around the shared projection."""
        if output.shape != read.work.shape:
            raise ValueError(f"operator output {tuple(output.shape)} differs from its input {tuple(read.work.shape)}")
        rotated = read.mix @ read.streams
        written = rotated + (read.write_weights * self.write_scale).unsqueeze(-1) * output.unsqueeze(-2)
        return written if write_delta is None else written + write_delta

    def new_parameter_names(self) -> set[str]:
        """Only the grouped predictor parameters absent from existing checkpoints."""
        return {name for name, _ in self.named_parameters() if name.startswith("group_")}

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
