# Grassmann encoder operator

## Sources

- Zhang Chong, *Attention Is Not What You Need*, [arXiv:2512.19428v1](https://arxiv.org/html/2512.19428v1), sections 3.2 and 4.1.
- The standalone v4 layer in [Infatoshi/grassmann-flows](https://github.com/Infatoshi/grassmann-flows/blob/67efbc158ad823f7196f0696415f6e32b5e2e2fa/src/models/grassmann_v4.py), commit `67efbc158ad823f7196f0696415f6e32b5e2e2fa`, MIT. This supplies the explicit normalization, gate, initialization and dropout used here.

`dre.encoder.grassmann.GrassmannMixer` implements the layer as an encoder residual operator. It does not choose the encoder schedule, remove summary positions or change the relation head. D1–D10 of [soft diffusion](soft_diffusion.md) remain unchanged.

## One pair of tokens

Let `u_t` be the width-`d` vector read from the encoder streams at token `t`. A shared affine map reduces it to `r` coordinates:

\[
z_t=W_{red}u_t+b_{red}.
\]

The wedge of two reduced vectors describes their oriented two-dimensional plane. Its independent **Plücker coordinates** are

\[
p_{ij}(t,s)=z_{t,i}z_{s,j}-z_{t,j}z_{s,i},\qquad i<j.
\]

There are `r(r-1)/2` coordinates. Swapping either the two tokens or the two coordinate indices negates the wedge. The implementation stores only `i<j`.

Normalize each pair separately:

\[
\widehat p(t,s)=p(t,s)/\max(\|p(t,s)\|_2,\epsilon).
\]

A zero wedge stays zero. A nonzero wedge below epsilon is divided by epsilon, not promoted to unit length. The clamp and its selected PyTorch derivative are retained, including at the boundary; a relative epsilon or a different plane-construction rule would change the layer.

## Neighbors and the layer output

The paper's rank is `r=32`, giving 496 coordinates. Its six distances are `{1,2,4,8,12,16}` (sections 3.2 and 4.1). Rank and distances remain constructor arguments rather than depending on encoder width.

For this encoder, a token reads partners at both signs of each distance, but only inside its own real document. Let `N_t` be that partner set. For a nonempty set,

\[
g_t=\frac{1}{|N_t|}\sum_{s\in N_t}(W_{plu}\widehat p(t,s)+b_{plu}).
\]

The divisor is the actual number of partners, not the configured window size. A token without partners has `g_t=0`, with no projection bias.

Projection is applied once after averaging the already normalized wedges. This is the exact identity `mean(W*p+b)=W*mean(p)+b` for a nonempty mean. Normalizing the aggregate instead would be a different mechanism.

The remaining operations are

\[
\alpha_t=\sigma(W_{gate}[u_t;g_t]+b_{gate}),\qquad
 y_t=\operatorname{Dropout}(\operatorname{LayerNorm}(\alpha_tu_t+(1-\alpha_t)g_t)).
\]

The standalone reproduction uses Xavier-uniform linear weights, zero linear biases, LayerNorm gain one/bias zero, Plücker epsilon `1e-8`, LayerNorm epsilon `1e-5` and dropout `0.1`. These are the defaults here, not tuned encoder thresholds.

## Necessary task adaptations

| Adaptation | Task fact that requires it |
|---|---|
| Read signed distances with shared weights and self-first wedge orientation. | This is a bidirectional source encoder, not the paper's causal language-model layer. |
| Exclude other documents and padding; divide by actual existing partners. | Several independent documents can occupy one padded row. |
| Return `delta_t = output_gate * (y_t-u_t)`, with a learned per-channel gate initially exactly zero. | The existing stream mixer consumes a residual delta, and a newly inserted operator must initially add zero. |

A single canonical earlier/later pair supplies opposite signs to its two endpoints. There is no separate learned directional projection. This geometry alone is reflection-equivariant; other encoder mechanisms carry direction.

The zero gate does not erase the new block's internal weights. At initialization its input and internal-parameter gradients are zero, while its gate can learn on the first update. Zero delta preserves a stream frame's silenced `QX` output, not the output of the trained attention block it may later replace. Trained stream mixers must be preserved separately at cutover.

## Compilation and numerical checks

Only the ordinary PyTorch pair mean is compiled, with Inductor, `fullgraph=True` and `dynamic=True`. There is no custom CUDA implementation, automatic eager fallback or alternate inference path.

Precision-preserving compiler options keep the two wedge products separately rounded. Otherwise a fused multiply/subtract can turn two identical float32 vectors `(1+2^-12,1+2^-12,0,...)` into a nonzero wedge above epsilon. The tests cover this exact counterexample and its input VJP.

The focused tests also compare the full layer to per-pair projection, check both wedge antisymmetries, packed/separate outputs and gradients, NaN padding, document isolation, empty partner sets, all clamp branches and zero-start learning. Float64 gradchecks use a fresh real compiled graph for each VJP: PyTorch's default buffer donation does not allow retaining a compiled backward graph. This is a test adapter, not a production derivative or runtime fallback.

## Cost evidence and limits

[H179](../../experiments/ledger/H179-grassmann-optimized-backward-cost.json) compared ordinary PyTorch, compiler fusion and a custom backward. Its joint result remains **KILLED**: the custom backward failed the selected radial VJP at the clamp boundary. It is not used.

[H180](../../experiments/ledger/H180-grassmann-compiled-report-reuse.json) separately admitted the completed compiler arm by reusing the preserved H179 evidence, without another GPU run. This was an explicitly post hoc component audit, not an independent experiment.

Measured on GB10, PyTorch 2.14.1+cu130, float32 with TF32 off, width 640; medians of five synchronized samples:

| Shape | Packing | Ordinary forward / forward+backward | Compiled forward / forward+backward |
|---|---|---:|---:|
| `[16,512]` | One document per row | 31.184 / 250.072 ms | 25.787 / 63.403 ms |
| `[16,512]` | Two documents and padding | 31.106 / 250.664 ms | 18.416 / 63.381 ms |
| `[2,4096]` | One document per row | 31.338 / 253.578 ms | 18.477 / 63.313 ms |
| `[2,4096]` | Two documents and padding | 31.320 / 253.659 ms | 18.466 / 63.453 ms |

Training peak allocated/reserved memory was approximately `0.86551/0.96875 GiB` ordinary versus `0.39788/0.55078 GiB` compiled. First-call compilation is separate: seven FX graphs across the whole probe, with first `[1,32]` eval-forward / training-forward+backward calls of `5.126/9.634 s`, and first target eval forward `6.828 s`.

The cost probe's full-layer equality certificate covered width 4, rank 3, float64, eval. Its width-640 float32 target rows established completion and finite outputs/gradients, not target-shape numerical equality. Operator cost is not full-encoder hardest-batch memory, extraction quality or training admission; no training follows from these results alone.
