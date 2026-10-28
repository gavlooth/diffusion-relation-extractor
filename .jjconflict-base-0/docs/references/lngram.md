# Compact Lngram reference

## Sources

- Zheng et al., [Lngram: N-gram Conditional Memory in Latent Space](https://arxiv.org/html/2605.24869v1), §2.2–2.5 and AppendixA.3.
- [Official implementation](https://github.com/zyaaa-ux/Lngram/tree/50a5d57b2d048ba8b1727563972aaf9ab525181c),
  single-table readout and one-bit approximate gradient.
- `crates/dre-lngram`: native module and independent f64 forward/surrogate oracle.

## Native equations

A5 has exactly three independent injections at blocks3/8/15. Each oHC read has
width512;64 routes use4 bits,16 symbols and width8 table rows. Orders are2/3,
with tables `[16384,8]` and `[262144,8]` per injection.

```text
z_t = RMSNorm_q(u_t) W_q                    W_q:[512,256], no bias
b[t,r,j] = 1[z[t,r*4+j] > 0]
a[t,r] = sum_j 2^j b[t,r,j]
g_n[t,r] = r*16^n + sum_(i=0..n-1) a[t-n+1+i,r]*16^i
e_n[t] = concat_r E_n[g_n[t,r]]
k_n = W_K e_n + b_K; v_n = W_V e_n + b_V
alpha_n = sigmoid(RMSNorm_query(u) · RMSNorm_key(k_n) / sqrt(512))
V = sum_n alpha_n v_n
x = RMSNorm_conv(V)
Y_t = V_t + SiLU(w_minus*x[t-delta] + w_zero*x[t] + w_plus*x[t+delta])
```

Key/value projections are shared across orders, not across injections. Default
smoothing is bidirectional three-tap, dilation `delta=max(order)=3`; external
document taps read zero. Output Y enters the oHC write, with no extra post-sum
projection or in-module residual add. This is hidden-state addressing, not
hashing tokenizer IDs. Code addresses are collision-free for declared symbols;
learned representation collisions remain possible.

## One-bit counterfactual gradient

Only discretizer-logit gradients are replaced. For a complete suffix ending at t,
slot position s and upstream row slice g, let `p_j=sigmoid(tau*z[s,r,j])`.

`dL/dz[s,r,j] += lambda*tau*p_j*(1-p_j)*dot(g,E_j(1)-E_j(0))`.

Force that one slot bit to1/0 while keeping other slots/routes fixed. Alternative
table rows are detached. Tables/projections/norms/smoothing use ordinary chain
rule. Burn constructs `memory=active_rows+lambda*(X-detach(X))`, with
`X=sum_slot,j p_j*detach(E_j(1)-E_j(0))`; forward correction is exactly zero.
Reuse the current row plus one flipped-row gather per slot/bit. Build this term
only for tracked logits; inference does no surrogate work. Native defaults are
`tau=lambda=1`. `LngramConfig.surrogate` retains the sole
`SurrogateGradient::OneBit` variant. Temperature/scale remain serialized and
actively affect this law; immutable v9 conversion preserves the exact config schema.

Every current/alternative row is selected out at incomplete suffixes **before**
subtraction/multiplication, avoiding `0*NaN` gradients. Route-wise gather sums
repeated indices. Forward output support and table gradients depend only on
actual hard-addressed rows, not the counterfactual reads.

## Prefixes, masks and initialization

The first n−1 tokens of every document have `e_n=0`, not a table lookup across
a boundary; readout can still produce projection bias contributions there.
Padding is selected out before normalization/projection, smoothing taps respect
document limits and padded outputs/input gradients are exactly zero. Independent
encoder windows have independent prefix resets.

Tables initialize to zero, W_q/W_K/W_V to Normal(0,.02), biases/smoothing kernels
to zero and RMS gains to one (`eps=1e-6`). With equal zero table rows, the initial
surrogate is exactly zero; discretizer learning begins after tables move. Compact
widths, per-document packing and bidirectional smoothing are extraction adaptations,
not missing paper internals.

## Optimizer and restart

The saved `optimizer.lngram_tables_reference_rule` selects table-only ×5 incoming
effective LR/zero decay versus the common profile. Readouts/discretizer/smoothing
keep general AdamW. Preserve the saved flag and encoder/head initialized/imported
LR ratios; ordinary resume does not reinterpret an old flag using new defaults.
Install groups before loading state, because applying Burn `with_group` after
load resets matched state. One optimizer bundle retains canonical names/IDs,
FP32 moment tensors and per-parameter clocks; clipping covers all groups once.
Dense moments can continue moving previously hit rows with zero current gradient;
zero decay does not freeze retained momentum. V9→v10 import preserves this profile.

## Independent numerical requirements

Retain `lngram_matches_f64_oracle_one_bit_surrogate` and its opt-in CUDA twin,
address-space round trips, packed/separate documents, repeated-row accumulation,
indexed-row AdamW, discretizer-gradient and code-statistics assertions. Smooth
f64 gradients use directional differences with hard addresses fixed; the native
surrogate uses its independent analytic oracle, not finite differences through bits.

Dirty-padding, smoothing and poisoned-unused-lookup checks compare actual input/
parameter gradients and prefix projection biases against clean inputs. NaN/Inf
in inactive rows must not leak; nonfinite real selected rows remain errors.
Optimizer checks retain all three native injections, touched/untouched rows,
momentum, incoming LR changes, group ratios and exact restart. These are
requirements, not new execution results or native-v10 quality measurements.
