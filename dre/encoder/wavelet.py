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

import math

import torch
from torch import nn

from dre.layout import BatchLayout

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


def tap_sources(layout: BatchLayout, levels: int) -> torch.Tensor:
    """`[levels, taps, B * T]` row of the flat `[B * T, d]` batch that tap `k` of level `j` (dilation `2^j`)
    reads for each output position.

    Inside a document of length `n` the offset `i` from its first position maps to `m = i mod 2n`, then
    `m if m < n else 2n - 1 - m` (half-sample symmetric extension, repeated as often as a tap reaches).
    A padding position is a document of length one and reads itself.
    """
    batch, tokens = layout.doc_start.shape
    start = layout.doc_start
    # Padding has `doc_end = t - 1`, length 0, and becomes a length-one interval starting at itself.
    length = (layout.doc_end - start + 1).clamp(min=1)
    period = 2 * length
    positions = torch.arange(tokens, device=start.device)
    within = positions - start
    first_row = torch.arange(batch, device=start.device).unsqueeze(1) * tokens + start
    taps = torch.arange(len(SMOOTHING_FILTER), device=start.device).view(-1, 1, 1)
    sources = []
    for level in range(levels):
        dilation = 1 << level
        _, right = level_reach(dilation)
        folded = torch.remainder(within + right - taps * dilation, period)
        reflected = torch.where(folded < length, folded, period - 1 - folded)
        sources.append((first_row + reflected).reshape(len(SMOOTHING_FILTER), batch * tokens))
    return torch.stack(sources)


def undecimated_bands(v: torch.Tensor, sources: torch.Tensor) -> list[torch.Tensor]:
    """À trous decomposition of `v: [B, T, d]` into the `levels + 1` full-length bands `[A_J, D_J, …, D_1]`,
    each `[B, T, d]`, with the tap rows of `tap_sources`. The bands add up to `v`."""
    shape = v.shape
    approximation = v.reshape(-1, shape[-1])
    details = []
    for level_sources in sources:
        smoothed = approximation.index_select(0, level_sources[0]) * SMOOTHING_FILTER[0]
        for tap in range(1, len(SMOOTHING_FILTER)):
            smoothed.add_(approximation.index_select(0, level_sources[tap]), alpha=SMOOTHING_FILTER[tap])
        details.append(approximation - smoothed)
        approximation = smoothed
    return [band.view(shape) for band in [approximation, *reversed(details)]]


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

    def forward(self, u: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        """Mixes `u: [B, T, width]` inside each document of `layout`; the output at padding is exactly 0."""
        batch, tokens, width = u.shape
        u = u.masked_fill(layout.invalid, 0.0)
        bands = undecimated_bands(self.input(u), tap_sources(layout, self.levels))
        gates = torch.sigmoid(self.gate(u)).view(batch, tokens, self.levels + 1, self.groups, 1)
        mixed = sum(gates[:, :, band] * values.view(batch, tokens, self.groups, -1) for band, values in enumerate(bands))
        return self.output(mixed.view(batch, tokens, width) * self.value(u))
