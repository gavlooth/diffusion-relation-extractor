# Wavelet mixer (WNet-Dyn) — reference gate G4

Current implementation: `dre/encoder/wavelet.py`. Rust paths, build commands and test names in this source note are historical at their recorded commits (or `78e1624` when unpinned); they are not current build instructions. The source mathematics, pinned references and requirements remain applicable unless a later adaptation is recorded.

Component: `rust/crates/dre-wavelet` (`WaveletDynConfig`, `WaveletDyn`), spec §3.2, §11.6, §15.2; PLAN M4, test `wavelet`.

## Sources read

| Source | Version / identifier | Used for |
|---|---|---|
| WNet: Discrete Wavelets Transform for Efficient Token Mixing (Salama, Youssef, Diab) | arXiv:2610.04720**v1** (3 Oct 2026), HTML https://arxiv.org/html/2610.04720v1 | §3 Eq. (1), §4.1, §4.2 Eqs. (6–7), §5, App. B Eq. (8), App. C |
| Official code | none found: the paper, its arXiv abstract page and a web search give no repository link | — |
| PyWavelets filter table (db10 low-pass coefficients only) | https://github.com/PyWavelets/pywt, commit `c9b542b2d2c37d28ed1d9bd49d178d2769608905`, file `pywt/_extensions/c/wavelets_coeffs.template.h`, array `db10_` | the 20 numbers of `DB10_LOW_PASS` |

## Equations implemented

Notation: `U ∈ R^{T×d}` is the mixer input (spec `U`, paper `X` in Eqs. 6–7), `J` levels, `g` gate groups.

**Smoothing filter** (App. B): `s` is the wavelet's low-pass filter normalised to unit sum. For db10 this is the
Daubechies `h[0..19]` (sum `√2`, PyWavelets `rec_lo` order) divided by its sum. `s_{↑k}` is `s` with `k−1` zeros
between taps.

**À trous decomposition** (App. B Eq. 8), `A_0 = V = U W_i`:

```
A_j = s_{↑2^{j−1}} * A_{j−1},     D_j = A_{j−1} − A_j,     j = 1..J
```

Dilations `1, 2, 4, 8` for `J = 4`. No downsampling: every band keeps length `T`.

**Bands** (§4.1): `B_0 = A_J`, `B_1 = D_J`, …, `B_J = D_1`; for `J = 4` the five bands are `[A4, D4, D3, D2, D1]`.
Telescoping gives `A_J + Σ_j D_j = A_0` exactly for any filter (App. B); this is the reconstruction identity the
`wavelet` test checks (`Σ_j B_j(V) = V` up to FP32 rounding).

**WNet-Dyn** (§4.2 Eqs. 6–7):

```
G = σ(U W_g + b) ∈ (0,1)^{T×(J+1)×g}                        (6)
M(U) = ((Σ_j G_j ⊙ B_j(U W_i)) ⊙ U W_v) W_o                  (7)
```

Each gate group covers `d/g` contiguous channels (channel `c` belongs to group `⌊c/(d/g)⌋`). `W_i, W_v, W_o` have no
bias (none in Eq. 7); `W_g` has the bias `b`. Mixing parameters `3d² + (J+1)gd` as stated in §4.2, plus the
`(J+1)g` bias entries: `1,260,850` at the current `d=640, J=4, g=10`
(historically `806,952` at `d=512, J=4, g=8`).

**Gate initialisation** (§4.2): `σ(b_0) = 0.88` for the coarse band `A_J`, `σ(b_{j>0}) = 0.12` for every detail
band, the same for every group. `W_g` initialisation is not given; Burn's default `Linear` initialiser is used
(Kaiming uniform, `U(−1/√d, 1/√d)`), as for `W_i, W_v, W_o`.

**Filter trainability — settled by the source: fixed.** §2 ("the mixing itself remains a fixed wavelet
transform"), §8 ("WNet-Dyn keeps the wavelet transform fixed and linear-time") and Table 3, which lists
"learned filter (init. db10)" as an ablation of WNet-Dyn. The db10 filter is therefore a constant, not a parameter.

## Places where the spec adapts the paper

| Item | Paper | Spec / this crate | Why |
|---|---|---|---|
| Levels | `J = 3` for WNet-Dyn (Table 1, App. C) | `J = 4`, five bands | spec §3.2 dimension wins |
| Width / groups | `d = 256`, `g = 8` | current `d = 640`, `g = 10` (64 channels per group); historically `d = 512`, `g = 8` | capacity640 in `docs/SPEC.md` |
| Boundary | circular convolution over packed 256-token blocks (App. B) | symmetric extension **inside each document** of a packed row | spec §3.2 requires reflection/symmetric boundaries; circular wrap would also mix documents packed in one row |
| Placement | every attention sublayer of a pre-LN encoder | three standalone `W` stages inside the oHC backbone | spec §2 |

## Choices the source leaves open (documented engineering decisions)

1. **Boundary rule.** Half-sample symmetric extension (PyWavelets `symmetric` mode, edge sample repeated:
   `x[−1] = x[0]`, `x[n] = x[n−1]`) of each level's input, applied within each document. The extension is repeated
   (period `2n`) whenever a tap reaches farther than one document length, so documents shorter than the filter
   support — down to length 1 — are handled without error. Mapping of an offset `i` for a document of length `n`:
   `m = i mod 2n; position = m if m < n else 2n − 1 − m`. This keeps constants constant at every level (the filter
   has unit sum), so `A_J` of a constant document is that constant and all details are zero.
2. **Centring and orientation.** §5/Limitations say the filter is centred ("a centred filter lets a token see the
   next one") and Eq. 8 writes a convolution `*`. Level `j` with dilation `δ = 2^{j−1}` and `m = 20` taps uses
   `A_j[t] = Σ_{k=0}^{m−1} s[k] · A_{j−1}[t + R_δ − kδ]` with left reach `L_δ = ⌊δ(m−1)/2⌋` and right reach
   `R_δ = δ(m−1) − L_δ` (this is a true convolution with `s`, and the same placement as a PyTorch `padding="same"`
   cross-correlation with the reversed filter). Reaches: `(L, R) = (9,10), (19,19), (38,38), (76,76)`.
3. **Padding positions** map to themselves (never read by valid positions); the mixer zeroes `U` at padding first,
   so the output there is exactly 0 and padding never influences valid positions even when it holds NaN.
4. **Supported mixer widths.** `d_model` must be at least 1, with a positive number of gate groups dividing
   it exactly. The minimum is one channel with one group, or ten channels with the default ten groups; the
   smoothing kernels and group broadcast do not require a larger tile-aligned width. Zero width is rejected
   during configuration initialisation, before constructing projections. The native configuration remains
   `d_model=640`, `groups=10`, `levels=4`.
   Narrow CPU and opt-in CUDA witnesses compare the minimum and native widths, including all input/projection/
   gate-bias gradients, against the independent `f64` reference. Historical 512/8 and 128/8 fixtures state their
   dimensions explicitly rather than assuming the native defaults.

The wavelet tap, reflected-transpose and filter tensors are immutable metadata
owned by the exact `BatchLayout`, shared across layers and autodiff views without
retaining a computation graph. CUDA admission compares the convolution bands and
their analytic transpose to the independent `f64` oracle at the established FP32
tolerances. It also checks exact packed-document isolation and repeatability of
the same cached implementation after backward. Bit identity to the removed
per-tap tensor-operation sequence is not a model requirement.

## Discrepancies found in the paper

- **Boundary:** App. B states circular convolution, while the Limitations paragraph says the runs used
  "reflection padding" kernels. The spec's symmetric/reflection rule is used either way.
- **Receptive field numbers:** §5 gives the per-level support `(2^j−1)(m−1)+1`; for db10 (`m = 20`) and `J = 3`
  this is 134, but Table 1 lists RF1 = 127 for WNet-Dyn/MS, and RF1 = 254 for WNet-G (`J = 4`, where the formula
  gives 286, capped at `S = 256`). This crate measures the formula's value: the `A4` band of an impulse in a long
  document spans exactly `1 + 19·(1+2+4+8) = 286` positions (spec §3.2 estimate), and `D1..D4` span 20, 58, 134,
  286.
- Paper Eq. (6) uses the encoder input `X` while §4.2 WNet-G names the projected input `U = X W_i`; in Eq. (7) the
  gate and value projections read the mixer input and the bands read `X W_i`. The spec's `U` is the mixer input;
  bands read `V = U W_i`, gates and values read `U`, as in Eq. (7).

## Open question for the user

None blocking. Filter trainability is settled as fixed by the paper; a trainable-filter variant would be the
paper's own ablation and needs a separately named experiment (spec §15.3).
