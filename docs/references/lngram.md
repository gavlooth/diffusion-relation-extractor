# Lngram reference (gate G5)

Current implementation: `dre/encoder/ngram_memory.py`. Rust paths, build commands and test names in this source note are historical at their recorded commits (or `78e1624` when unpinned); they are not current build instructions. The source mathematics, pinned references and requirements remain applicable unless a later adaptation is recorded.

## Sources

- Paper: Zheng, Xia, Wang & Ren, *Lngram: N-gram Conditional Memory in Latent Space*, arXiv:2605.24869v1
  (24 May 2026), §2.2–2.5 and Appendix A: <https://arxiv.org/html/2605.24869v1>.
- Official implementation: <https://github.com/zyaaa-ux/Lngram>, commit `50a5d57b2d048ba8b1727563972aaf9ab525181c`
  (HEAD read 2026-10-13). Files read: `Single_table_Lngram.py` (module, readout, convolution, local exact
  surrogate), `Approximate_gradient_backpropagation.py` (one-bit surrogate), `README.md` ("start the reproduction
  with a single-table lngram combined with approximate gradient backpropagation").
- Implementation: `rust/crates/dre-lngram/src/lib.rs` (module), `src/statistics.rs` (code statistics),
  `tests/lngram/oracle.rs` (independent `f64` oracle), `tests/lngram/main.rs` (acceptance test `lngram`).

## Equations implemented

Notation per position `t` of one document, input `u_t ∈ R^d` (the oHC read), `R` routes, `m` bits per route,
`K = 2^m`, table row width `d_m`, orders `N`. Code values: `d=640` (the encoder width; the spec's 512 is the head interface), `R=64, m=4, K=16, d_m=8, N={2,3}`.

There are exactly **three injections**, each using both `{2,3}` orders: A4 blocks **3,8,13** and
A5 blocks **3,8,15**. A5 adds no fourth table order or fourth injection. Compact dimensions and
optional bidirectional three-tap smoothing are explicit original-user choices, not missing paper work.


Discretization (§2.2):

```text
z_t = RMSNorm_q(u_t) W_q                     W_q: [d, R·m], no bias
b_{t,r,j} = 1[z_{t, r·m+j} > 0]
a_{t,r}  = Σ_j 2^j b_{t,r,j}                 ∈ {0..K-1}
```

Exact suffix address and lookup (§2.3), one table per order `E^(n): [R·K^n, d_m]`:

```text
g^(n)_{t,r} = r·K^n + Σ_{i=0}^{n-1} a_{t-n+1+i, r} K^i      (oldest symbol has weight K^0, as in the code)
e^(n)_t     = Concat_r E^(n)[g^(n)_{t,r}]                    [R·d_m]
e^(n)_t     = 0 when the n-gram ending at t is not complete (see "Prefix positions")
```

Configuration computes `R·K^n` with checked exponentiation/multiplication and rejects zero routes,
zero order, host overflow, and supports larger than `i32::MAX` before allocation. This bound comes
from the routing kernels' signed 32-bit addresses, not a restriction to the default two orders.
The native tables and all accepted addresses are unchanged.

Context-aware readout (§2.4, single-table version, `inject` in `Single_table_Lngram.py`):

```text
k^(n)_t = W_K e^(n)_t + b_K,   v^(n)_t = W_V e^(n)_t + b_V      W_K, W_V: [R·d_m, d], shared across orders
α^(n)_t = σ( RMSNorm_query(u_t) · RMSNorm_key(k^(n)_t) / √d )
V_t     = Σ_n α^(n)_t v^(n)_t
```

Smoothing (adaptation of the §2.4 short convolution, see below), optional (`smoothing`, default on):

```text
x = RMSNorm_conv(V)
Y_t = V_t + SiLU( w_- ⊙ x_{t-δ} + w_0 ⊙ x_t + w_+ ⊙ x_{t+δ} )     taps outside the document read 0
```

Output `Y_t` at valid positions, exactly `0` at padding. The module returns `Y`; the residual add `H ← H + Y` of
the paper is done by the oHC write-back of the stage.

Counterfactual surrogate gradient (§2.5, App. A). Only the discretizer logits get a replaced gradient; tables,
projections, norms and smoothing get the ordinary chain rule. With `g = ∂L/∂e^(n)_{t,r}` (the `d_m` slice of the
lookup at an output position with a full n-gram), the slot `i` of that n-gram at position `s = t-n+1+i`,
`p_j = σ(τ z_{s,r·m+j})`:

```text
one-bit (App. A.3, default):     ∂L/∂z_{s,r,j} += λ τ p_j (1-p_j) ⟨g, E_j^(1) − E_j^(0)⟩
local expectation (App. A.2):    ∂L/∂z_{s,r,j} += λ τ Σ_c P(c|z_s) (β_j(c) − p_j) ⟨g, E_c⟩,
                                 P(c|z) = Π_j p_j^{β_j(c)} (1-p_j)^{1-β_j(c)}
```

summed over orders, output positions and slots. `E_j^(1/0)` is the row reached when bit `j` of the slot symbol is
forced to 1/0 (other slots and routes unchanged); `E_c` is the row reached with the slot symbol replaced by `c`.
Rows are read from the detached table (`table_weight.detach()` in the code). Defaults `τ = λ = 1` as in the
official configuration (`q_surrogate_temp`, `q_surrogate_scale`).

### How the surrogate is built in Burn

For each order the forward adds `λ Z`, where `Z` is a custom op (`routing.rs`) whose value is exactly zero
and whose VJP w.r.t. the bit probabilities is the gradient of `⟨g, X⟩`:

```text
active_rows = select(full_ngram, gather(E, g), 0)
memory = active_rows + λ Z,   Z = 0,   ∂⟨g, Z⟩/∂p = ∂⟨g, X⟩/∂p
one-bit:            X = Σ_slot Σ_j p_{slot,j} · detach(E_j^(1) − E_j^(0))
local expectation:  X = Σ_slot Σ_c P(c | z_slot) · detach(E_c)
```

`X` itself is never computed. It entered the forward only as `X − detach(X)`, exactly `0`; until 2026-12-04 a
forward kernel computed `X` for that subtraction alone. The op now returns zeros, and its backward kernel computes
`∂⟨g, X⟩/∂p` from the probabilities, the detached table and the addresses. Incomplete n-grams contribute nothing.

`∂⟨g, X⟩/∂z_j` is `τ p_j(1-p_j)⟨g, E_j^(1)−E_j^(0)⟩` resp. `τ Σ_c P(c|z)(β_j(c)−p_j)⟨g,E_c⟩`, identical to the
formulas above, and the detached rows give the tables no extra gradient. The one-bit term reuses the current
row, so it needs one extra gather per (slot, bit): `E^(1)−E^(0) = sign·(E_current − E_flipped)`, `sign = +1` if
the bit is set. The term is built only when the logits are tracked by autodiff (training); inference does no
extra work.

The tables are gathered per route (`[R, K^n, d_m]`, gather along axis 1) instead of `embedding`/`select`: Burn's
`select_assign` backward runs one GPU thread per row column (8 threads walking all `B·T·R` indices), the gather
backward scatters with `R·d_m` threads. Both sum repeated indices.

## Prefix positions, document limits and padding

The paper sets `e^(n)_t = 0` when `t < n` (1-based), the code masks the first `n−1` positions of the sequence
(`_build_global_indices`, `valid[:, n-1:] = True`). The reference has no packing or padding handling (it runs on
whole sequences, `attention_mask` is not used by the Lngram branch). Our rule applies the same prefix rule per
**document**: `e^(n)_t = 0` unless `t − doc_start(t) ≥ n−1` and `t` is not padding. So:

- an n-gram never spans two documents or padding; the first `n−1` tokens of each document read no row;
- as in the reference, those positions still produce `Σ_n α^(n) b_V` through the projection biases;
- input padding is selected to zero before discretizer/query normalization and projections;
- the surrogate only uses positions with a full n-gram; current and alternative gathered rows are selected
  before arithmetic, so inactive row values cannot affect discretizer or table gradients;
- smoothing first selects input padding before RMSNorm, then selects taps outside `[doc_start, doc_end]`
  before multiplying by the trainable kernel (the reference's causal convolution zero-pads the sequence start);
- padded outputs are selected to exactly `0`, and padded inputs have exactly zero gradient.

D5 window boundaries therefore behave like document starts/ends.

## Adaptations of the paper (spec §3.3 wins on dimensions)

| Item | Paper / official code | Here | Why |
|---|---|---|---|
| Discretizer | `W_q: d×d` (`R = d/m`) | `W_q: 640×256`, `R=64` | spec compact code |
| Row width | `memory_dim = 16` (code default) | `d_m = 8` | spec |
| Discretizer norm | `U = RMSNorm(H)`, code reuses the base layer's `input_layernorm` | own `RMSNorm_q` on the oHC read `u` | no base layer around the stage |
| Gate query | `query_norm(H)` of the residual stream | `RMSNorm_query(u)` | the stage only receives `u` |
| Short convolution | causal depthwise, kernel 4, dilation `max N`, RMSNorm → conv → SiLU, zero-init, no bias | bidirectional 3 taps `t−δ, t, t+δ`, `δ = 1` by default (`smoothing_dilation`, unset means the immediately adjacent tokens; a stored config that says the old stock 3 is rewritten to 1 on conversion), same RMSNorm/SiLU/zero-init/no bias | spec: "optional depthwise 3-tap bidirectional smoothing" for an encoder; the encoder uses adjacent tokens |
| Residual | `H ← H + Y` inside the layer | module returns `Y`; oHC writes it back | spec §2.1 |
| Lookup dropout | `dropout` option, default 0 | not present | default 0 |
| Prefix | sequence start | each packed document start | packing (spec §8.3, D5) |

Kept from the code: tables start at zero (`table_init_mode="zeros"`), `W_q`, `W_K`, `W_V` from `N(0, 0.02)`
(`initializer_range`), biases zero, RMSNorm `eps = 8e-7` (the official 1e-6 times 0.8, the full-width norms' setting in `docs/SPEC.md`), one sigmoid gate per order (the softmax fusion is the
multi-table version, not used).

## Production optimizer profile and restart contract

Paper §3.1 trains tables with a higher learning rate and no decay; official
`build_lngram_optimizer_param_groups` supplies the concrete **×5 / decay 0** defaults. Current native
v9 defaults `optimizer.lngram_tables_reference_rule=true`; setting it false explicitly selects the
general common-decay profile. Other parameters retain the configured general AdamW policy.

`rust/src/train/production_checkpoint.rs::production_optimizer` constructs one real Burn `ModuleOptimizer`.
Its table-only group matches the actual `encoder.backbone.stages.<i>.operator.Lngram.tables.<n>.weight`
parameters, not the discretizer, key/value projections, smoothing kernel or unrelated embedding tables.
The group's AdamW-compatible optimizer multiplies the **incoming effective module rate** by five and
uses zero decay. It does not replace the imported/new A5 module-rate policy or the encoder/head ratio,
restart a scheduler, or independently clip a table group. Production accumulates and globally clips
the complete gradient set once before the same optimizer step. Thus imported A5 tables get
`5 × imported_rate`; newly initialized modules keep their recorded rates, and readouts do not receive
the table multiplier.

All groups save/load/step through the same checksummed **`optimizer.bpk`** in production bundles.
Model parameter names, IDs, shapes and table dimensions are unchanged. Per-parameter state remains
`<id>.momentum.moment_1`, `<id>.momentum.moment_2` (both FP32, same shape as the parameter),
`<id>.momentum.time`, `<id>.__rank`, and the canonical path metadata. There is no second optimizer
file, table-specific clock, or runtime legacy-math switch.

Burn's `with_group` resets matching states if applied **after** loading. The production constructor
therefore installs the groups **before** `.load`/`.load_record`; explicit v6→v9 import can reconstruct
the same retained moments under the selected new profile without resetting them. The import must
record the changed config/profile explicitly. An ordinary native resume reconstructs the **saved**
flag and module-rate/scheduler state; it never changes a saved false flag to true just because the
current constructor defaults changed. Historical pre-v9 math requires the explicit policy import.

Dense AdamW moments still update previously hit rows when their current gradient is zero. Zero decay
means a never-hit nonzero row with zero moments stays unchanged; it does **not** mean previously hit
rows freeze when a different suffix is selected. The CPU regression
`production_lngram_table_profile_lr_decay_momentum_and_restart_cpu` checks three actual Lngram
injections, touched and untouched rows, retained momentum, scheduled input LR changes, unchanged A5
imported/new module ratios, and exact optimizer restart. It also checks explicit common→table-group
conversion without changing any ID, moment or clock, and unchanged common-profile native resumes.
The matching `_cuda` regression is ignored and requires `DRE_TEST_GPU=1`.

## Discrepancies and open points

- Spec §3.3 says "context-aware readout gates and final projection to `[B,T,512]`". Neither the paper nor the
  code has a projection after the gated sum: `W_V` already maps to `d`. No extra projection was added; the spec
  phrase is read as `W_V` (plus the oHC write). If a separate output projection is wanted, it is an architecture
  addition, not a paper internal.
- The official release is PyTorch; it was not run here (no working `torch` on this machine), so the GPU surrogate
  is compared with the independent `f64` oracle only (PLAN §8.1 "if G5 finds a runnable release").
- A plain straight-through estimator is not implemented (PLAN M6 allows it only as a labeled comparison).
- With zero-initialized tables the surrogate is exactly 0 at the first step (all counterfactual rows are equal);
  the discretizer starts learning once the tables move. This is the reference behavior, shown in the toy task.

## G5 toy task

`d=32, R=8, m=4, d_m=4, N={2,3}`, reference initialization. Inputs are embeddings of 6 random token ids in packed
rows `[[10,14],[24],[7,9,8],[24]]`; the target at positions with a full bigram is a random vector per
(previous id, id) pair; loss is the masked mean squared error; AdamW (lr 1e-2, decay 0), 30 steps. Measured
(2026-10-13, Arc iGPU): `|∂L/∂W_q|` = 0 at step 0, 1.2e-3 at step 1, rising to 0.19; loss 1.039 → 0.609.

## Test coverage (`cargo test --release -p dre-lngram --test lngram`)

- `lngram_address_space_round_trip`: spec sizes; every suffix of the declared space for `n=2` (16,384) and `n=3`
  (262,144) once, decoded back to route and symbols; rows cover `[0, R·K^n)` exactly; prefix and padding give `-1`.
- `lngram_matches_f64_oracle_one_bit_surrogate`, `..._local_expectation_surrogate`: non-default sizes
  (`d=24, R=4, d_m=3, T=11`, packed `[[4,1,6],[7]]`, repeated `ABABAB` document). Oracle gradients checked by central
  differences (8 directions per parameter group, addresses fixed); GPU output and every gradient (input, `W_q` and
  its RMSNorm through the surrogate, tables, projections, norms, smoothing) against the oracle under §8.1; table
  gradients exactly 0 on rows not indexed and summed on repeated rows; padded outputs and input gradients exactly 0.
- `lngram_packed_rows_equal_separate_documents`: spec sizes, both surrogates; packed = one document per row, and
  padding filled with values of size 1e3 changes nothing beyond rounding.
- `lngram_adamw_step_changes_only_indexed_rows`, `lngram_toy_task_discretizer_gradient`, `lngram_code_statistics`
  (route entropy, symbol and key utilization, hit entropy, code entropy; per script group).
- CPU dirty-padding regressions compare actual input and parameter gradients with a clean run, using NaN,
  positive/negative infinity and large finite sentinels, including empty rows and all-inactive inputs:
  `exp004_lngram_dirty_padding_preserves_all_parameter_gradients_cpu` and
  `exp004_lngram_smoothing_dirty_padding_preserves_input_and_parameter_gradients_cpu`.
- `exp004_lngram_incomplete_ngrams_select_poisoned_lookup_rows_before_surrogate_arithmetic_cpu` puts NaN in
  unused table rows for documents shorter than the n-gram order. Both surrogate modes must retain finite,
  unchanged input/parameter gradients and the real prefix-position projection biases, with zero table gradients.
