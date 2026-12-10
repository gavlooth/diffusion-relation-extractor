"""Dynamic undecimated wavelet token mixer (WNet-Dyn), spec §3.2.

Port of `rust/crates/dre-wavelet` with the same mathematics. Source: WNet, Salama et al., arXiv:2610.04720v1,
§4.1–4.2 Eqs. (6–7) and App. B Eq. (8). Equations, every adaptation and the boundary rule are in
`docs/references/wavelet.md`.

    V = U W_i
    A_0 = V,  A_j = s_{↑2^{j-1}} * A_{j-1},  D_j = A_{j-1} - A_j          (à trous, App. B Eq. 8)
    bands B = [A_J, D_J, …, D_1], each [B, T, d]
    G = σ(U W_g + b)  [B, T, J+1, groups], each group covers d/groups contiguous channels   (Eq. 6)
    out = ((Σ_j G_j ⊙ B_j) ⊙ U W_v) W_o                                     (Eq. 7)

The db10 filter is fixed, as in the paper's WNet-Dyn (a learned filter is only one of its ablations, Table 3).
Necessary adaptation (task fact: several documents are packed in one row): every level is computed inside each
document with a half-sample symmetric extension, instead of the paper's circular convolution, so nothing crosses
a document edge and documents shorter than the filter work.
"""

import functools
import math

import torch
import torch.nn.functional as F
from torch import nn

from dre.layout import BatchLayout
from dre.encoder.streams import BranchProjection

#: Daubechies db10 low-pass filter `h[0..20]` (sum `√2`), copied from PyWavelets
#: `pywt/_extensions/c/wavelets_coeffs.template.h` (`db10_`) at commit `c9b542b2d2c37d28ed1d9bd49d178d2769608905`.
DB10_LOW_PASS = (
    2.667005790055555358661744877130858e-2,
    1.881768000776914890208929736790939e-1,
    5.272011889317255864817448279595081e-1,
    6.884590394536035657418717825492358e-1,
    2.811723436605774607487269984455892e-1,
    -2.498464243273153794161018979207791e-1,
    -1.959462743773770435042992543190981e-1,
    1.273693403357932600826772332014009e-1,
    9.305736460357235116035228983545273e-2,
    -7.139414716639708714533609307605064e-2,
    -2.945753682187581285828323760141839e-2,
    3.321267405934100173976365318215912e-2,
    3.606553566956169655423291417133403e-3,
    -1.073317548333057504431811410651364e-2,
    1.395351747052901165789318447957707e-3,
    1.992405295185056117158742242640643e-3,
    -6.858566949597116265613709819265714e-4,
    -1.164668551292854509514809710258991e-4,
    9.358867032006959133405013034222854e-5,
    -1.326420289452124481243667531226683e-5,
)

#: The smoothing filter `s` of WNet App. B: the db10 low-pass filter normalised to unit sum.
SMOOTHING_FILTER = tuple(tap / sum(DB10_LOW_PASS) for tap in DB10_LOW_PASS)


def level_reach(dilation: int) -> tuple[int, int]:
    """`(left, right)` reach of a level: it reads positions `t - left ..= t + right`; tap `k` reads
    `t + right - k * dilation`."""
    span = dilation * (len(SMOOTHING_FILTER) - 1)
    left = span // 2
    return left, span - left


@functools.cache
def reversed_smoothing_filter(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """`s` in reverse order, rounded once from the 64-bit values to `dtype`, as a convolution weight `[20]`."""
    return torch.tensor(SMOOTHING_FILTER[::-1], dtype=torch.float64).to(device=device, dtype=dtype)


def document_extensions(layout: BatchLayout, levels: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per level `j` (dilation `2^j`), the documents of the batch laid end to end, each extended by `left`
    positions before and `right` after, and the way back to the batch.

    Returns `[(extended, placed)]`:
    - `extended [E]`: flat position `b * T + t` read at each position of the extended sequence. Inside a document
      of length `n`, the offset `i` from its first position maps to `m = i mod 2n`, then `m if m < n else
      2n - 1 - m` (half-sample symmetric extension, repeated as often as the reach needs).
    - `placed [B * T]`: column of the smoothed sequence (length `E - left - right`) holding each position;
      padding takes the zero column appended after it.
    """
    lengths_on_host = [length for row in layout.documents_per_row for length in row]
    device = layout.document_start.device
    lengths = layout.document_end - layout.document_start + 1
    first = layout.document_rows * layout.tokens + layout.document_start
    document = layout.document_id.reshape(-1)
    real = document >= 0
    document = document.clamp(min=0)
    position = layout.position_ids.reshape(-1)
    documents = torch.arange(len(lengths_on_host), device=device)
    extensions = []
    for level in range(levels):
        left, right = level_reach(1 << level)
        span = left + right
        segment = lengths + span
        segment_start = torch.cumsum(segment, 0) - segment
        total = sum(lengths_on_host) + span * len(lengths_on_host)
        owner = torch.repeat_interleave(documents, segment, output_size=total)
        length = lengths[owner]
        folded = torch.remainder(torch.arange(total, device=device) - segment_start[owner] - left, 2 * length)
        extended = first[owner] + torch.where(folded < length, folded, 2 * length - 1 - folded)
        placed = torch.where(real, segment_start[document] + position, total - span)
        extensions.append((extended, placed))
    return extensions


def undecimated_bands(columns: torch.Tensor, layout: BatchLayout, levels: int) -> list[torch.Tensor]:
    """À trous decomposition of `columns: [d, B * T]` (one column per position of the flat batch) into the
    `levels + 1` full-length bands `[A_J, D_J, …, D_1]`, each `[d, B * T]`, smoothed inside each document.

    Level `j` is `A_j[t] = Σ_k s[k] · A_{j-1}[t + right - k · 2^j]` over the symmetric extension, computed as a
    cross-correlation with the reversed dilated filter (`docs/references/wavelet.md`, choice 2).
    The bands add up to `columns`. At padding every `A_j` is 0 and `D_1` holds the input; Rust smooths a padding
    position with itself instead, which differs only where the input at padding is not 0, never in the mixer.
    """
    channels = columns.shape[0]
    weight = reversed_smoothing_filter(columns.dtype, columns.device).view(1, 1, -1).expand(channels, 1, -1)
    approximation = columns
    details = []
    for level, (extended, placed) in enumerate(document_extensions(layout, levels)):
        extended_columns = approximation.index_select(1, extended).unsqueeze(0)
        smoothed = F.conv1d(extended_columns, weight, dilation=1 << level, groups=channels).squeeze(0)
        smoothed = F.pad(smoothed, (0, 1)).index_select(1, placed)
        details.append(approximation - smoothed)
        approximation = smoothed
    return [approximation, *reversed(details)]


class WaveletDyn(nn.Module):
    """Dynamic undecimated wavelet mixer, `[B, T, width] -> [B, T, width]` (WNet-Dyn Eqs. 6–7).

    `coarse_gate_init` and `detail_gate_init` are the initial gate values `σ(b_0)` of `A_J` and `σ(b_j)` of every
    detail band, WNet §4.2 (0.88 and 0.12 there).
    """

    def __init__(self, width: int, levels: int, groups: int, coarse_gate_init: float, detail_gate_init: float):
        super().__init__()
        if width < 1:
            raise ValueError(f"wavelet width must be at least 1, got {width}")
        if levels < 1:
            raise ValueError("the wavelet mixer needs at least one level")
        if groups < 1 or width % groups != 0:
            raise ValueError(f"width {width} is not divisible into {groups} gate groups")
        for probability in (coarse_gate_init, detail_gate_init):
            if not 0.0 < probability < 1.0:
                raise ValueError(f"gate initial value {probability} is outside (0, 1)")
        self.width = width
        self.levels = levels
        self.groups = groups
        bands = levels + 1
        #: `W_i`: projection read by the wavelet bands.
        self.input = nn.Linear(width, width, bias=False)
        #: `W_g` and `b`: gate logits, `width -> (levels + 1) * groups`, band-major.
        self.gate = nn.Linear(width, bands * groups)
        #: `W_v`: value branch.
        self.value = nn.Linear(width, width, bias=False)
        #: `W_o`: output projection.
        self.output = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            logit = lambda probability: math.log(probability / (1.0 - probability))
            initial = [logit(coarse_gate_init)] + [logit(detail_gate_init)] * levels
            self.gate.bias.copy_(torch.tensor(initial).repeat_interleave(groups))

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """Fill the parameters from the snapshot tensors under `...operator.Wavelet.`.

        Burn stores a linear weight as `[inputs, outputs]`; the gate weight `[width, (levels + 1) * groups]` of
        snapshot 12400 confirms it.
        """
        targets = {
            "input.weight": self.input.weight,
            "gate.weight": self.gate.weight,
            "gate.bias": self.gate.bias,
            "value.weight": self.value.weight,
            "output.weight": self.output.weight,
        }
        if set(tensors) != set(targets):
            raise KeyError(f"wavelet tensors {sorted(tensors)}, expected {sorted(targets)}")
        with torch.no_grad():
            for name, parameter in targets.items():
                stored = tensors[name] if parameter.dim() == 1 else tensors[name].t()
                if stored.shape != parameter.shape:
                    raise ValueError(f"{name}: stored {tuple(tensors[name].shape)}, expected {tuple(parameter.shape)}")
                parameter.copy_(stored)

    def forward(
        self, u: torch.Tensor, layout: BatchLayout, projection: BranchProjection | None = None,
    ) -> torch.Tensor:
        """Mixes `u: [B, T, width]` inside each document of `layout`; the output at padding is exactly 0."""
        batch, tokens, width = u.shape
        positions = batch * tokens
        u = u.masked_fill(layout.invalid, 0.0)
        projection = projection if projection is not None else BranchProjection()
        features, logits, value = projection.inputs(
            u, (self.input, self.gate, self.value), groups=self.groups, bands=(1, self.levels + 1, 1),
        )
        bands = undecimated_bands(features.view(positions, width).t().contiguous(), layout, self.levels)
        # [levels + 1, groups, 1, B * T]: one gate per band, group and position, over the group's channels.
        gates = torch.sigmoid(logits).view(positions, self.levels + 1, self.groups).permute(1, 2, 0).unsqueeze(2).contiguous()
        mixed = sum(gates[band] * values.reshape(self.groups, -1, positions) for band, values in enumerate(bands))
        hidden = mixed.reshape(width, positions).t().reshape(batch, tokens, width) * value
        return projection.output(hidden, self.output)
