# Grouped residual interfaces over oHC

Source: Li et al., [*GHC: Expanding Residual Interfaces in Hyper-Connections*, arXiv:2611.31350v1](https://arxiv.org/html/2611.31350v1), §4.1 Eqs. (5)–(8), §4.2, and §4.4 Eqs. (9), (11).

The encoder still has four residual streams. A branch now reads and writes separately for each independent group of its existing intermediate computation. Its intermediate width, nonlinear operations, document boundaries, early bank and final bank are unchanged. There is no configuration switch: grouping follows the operator's structure; one group is the original mixer.

## Equations

Let the token's streams be `X` of shape `[4,d]`. For `r` groups, the paper partitions the input projection into `W_in,i : d → M_in/r` and the output projection into `W_out,i : M_out/r → d` (Eq. 5). Its read and write weights each have shape `[r,4]` (Eq. 6):

\[
 u_i = \sum_s a_{is}X_s,\qquad
 o_i = F_i(u_i),\qquad
 X' = H^{res}X + \sum_i b_i^\top o_i.
\]

These are Eqs. (7)–(8): the interface widens from `d` to `r*d`, not the intermediate computation. Every group still sees all `d` input channels and writes to all `d` output channels.

Here the retained oHC normalization, stream rotation and output scale give

\[
 u_i = \sum_s a_{is}\,\mathrm{RMSNorm}(X_s),\qquad
 X' = Q(X)X + \gamma\sum_i b_i^\top F_i(u_i).
\]

`Q` is the same trained quaternion-pair rotation as before. Read weights remain `sigmoid(logit) + 1e-6`; write weights remain `2*sigmoid(logit)`. The shared normalization gain and all existing mixer parameter names and shapes are retained.

## Derived groups

| Operator | Existing independent computation | Derived `r` | 640-wide, 30-block encoder |
|---|---|---|---|
| Wavelet | Contiguous channel groups in its band gates; decomposition and value multiplication are channelwise | `operator.groups` | 10 groups, 64 channels each; 5 blocks |
| Bidirectional KronLSTM + HOLA | Heads within each direction; convolution, recurrence, surprise-based cache selection, HOLA and RMS normalization are all per head | `2 * heads` | 8 groups: 4 heads in each direction; 7 blocks |
| SwiGlu | Elementwise intermediate gate/value multiplication, followed by a linear down projection | `d_ff / gcd(d_model, d_ff)` | 12 groups of 128 channels for 7 ordinary blocks; 24 groups of 128 for the terminal double-width block |
| Grassmann | No independent projection groups | 1 | 7 blocks |
| Latent n-gram memory | No independent route-to-output branch functions | 1 | 3 blocks |

SwiGlu's grouping is an architectural derivation, not a group count taken from the paper: the group width is the largest common channel tile of the input and intermediate widths. Both widths come from the actual projections; no new count is configured.

Grassmann's pairwise wedge coordinates span the reduced rank, their Plücker normalization spans those coordinates, and its later gate and LayerNorm mix the result across channels. Splitting rank coordinates or output channels would change those nonlinear operations, not merely partition a projection.

N-gram routes do not define additive branch functions. Their memories are concatenated before shared key/value projections; a full-width key RMSNorm and query/key dot product produce one gate per order. The optional full-width smoothing RMSNorm and SiLU further couple route contributions. Giving each route its own read/write mixture would change those operations. Routes therefore remain together.

Wavelet gate rows are band-major, so each group's read is used for that group's row in **every** band, as well as its feature/value channels. KronLSTM's reverse direction reverses each group's read differences within the document before projection, then returns head outputs to source order before writing. Packed documents never exchange inputs or cache entries.

## Exact kind-B warm start

Group zero keeps the original predictor. Each additional group learns differences from it. Let `p_read` and `p_write` be the original scaled dynamic predictors, `beta` their retained biases, and `D_i` an added predictor on the flattened streams normalized exactly as in oHC. The new group logit is

\[
 t_i = \beta + p + (s_i-1)\odot p
       + s_i\odot D_i z/\sqrt d + \delta\beta_i.
\]

The new projections and biases initialize to zero; entrywise scales `s_i` initialize to one. Thus every group's sigmoid weights equal the trained original weights exactly. Group zero and all differences remain trainable.

The implementation also preserves floating-point reduction order. It does **not** sum newly partitioned output projections to reconstruct the old result:

1. Compute the original common read `u_0` with the original arithmetic.
2. Compute `delta_u_i` from the difference between group and common sigmoid weights. At load those differences are exactly zero.
3. Evaluate the original full input projection plus the corresponding projection of `delta_u_i`. Apply the operator's nonlinear computation once, at its unchanged total width.
4. Evaluate the original full output projection on the concatenated intermediate channels. Add group writes only for `b_i - b_0`:

\[
 X' = QX + \gamma b_0^\top W_{out}h
      + \gamma\sum_{i>0}(b_i-b_0)^\top W_{out,i}h_i.
\]

This is the grouped update for all parameter values, not a special initialization branch. At tied initialization every added term is exactly zero; the common projections, sigmoid gates and residual addition have the original reduction order. Tests require `torch.equal` in float64, including every block and both banks on recorded 12400 documents. Inserted blocks still start at identity as described in [encoder_depth.md](encoder_depth.md).

For a Python checkpoint, `--migrate-from PLAN.json` lists the retained parameter names (old to new), retired names, and fresh names. A GHC-only change retains the previous tensors under their unchanged names; a depth change can map existing blocks to their new indices. The retained tensors carry their AdamW moments and per-parameter steps to the new names. Retired entries are removed and fresh parameters start at AdamW step zero; `reset_reason` explains these changes. The random streams and compatible circuit-optimizer history carry over. If the loss changed, `pending_circuit_reset_reason` discards unfinished circuit flow without resetting completed circuit momentum or steps. Rust import retains its exact original tensor map.

`StreamMixer.new_parameter_names()` reports only its new grouped predictors; `Encoder.new_parameter_names()` includes them alongside inserted blocks and replacement operators. The extraction initialized-set and optimizer-group tests include those names without treating retained tensors as new.

## Departures from the paper

- **oHC plus GHC.** The paper permits `H_res` in the update but tests the identity transition. This encoder retains its trained input-dependent rotation `Q`. Rotation with grouped residual interfaces is our combination, not a result tested by Li et al.
- **No signed gates.** Eq. (9) is `TanhSiLU(t) = tanh(t*sigmoid(t))`. It is not used: substituting it would change trained reads/writes and break the required kind-B warm start. The original positive sigmoid gates, their read floor and write factor stay.
- **Partial width calibration.** Eq. (11) applies entrywise scales initialized to one and `1/sqrt(d)` to the paper's complete new signed predictor. Here those scales and width factor apply to the added predictor directions, while the original learned scalar scales and predictor remain unchanged. This is not a full Eq. (11) migration or a claim that the retained predictor has the paper's width-invariance property.
- **Normalization and first read.** The existing per-stream RMSNorm-before-read is retained, rather than adding groupwise normalization of the mixed input. The first read remains trainable; it is not replaced with the paper's fixed cyclic read pattern. Both changes are necessary to retain the loaded encoder's function.
- **Unfused exact arithmetic.** The common-plus-difference form performs extra linear projections to guarantee exact warm-start reduction order. It does not duplicate nonlinear branch work or change intermediate width, but it does not have the paper's unchanged projection FLOPs or fused no-extra-memory-traffic result. PyTorch materializes read differences and partial group outputs. The measured costs below concern this implementation, not the paper's ideal fused kernels.

## Parameter counts

A width-`d` original mixer has `65*d + 19` parameters. Each additional group adds

- `group_projection.weight`: `[8*(r-1), 4*d]`;
- `group_read_bias`, `group_write_bias`: each `[r-1,4]`, initially zero;
- `group_read_scale`, `group_write_scale`: each `[r-1,4]`, initially one.

Thus the addition is `(r-1)*(32*d + 16)` parameters. Operators and readouts gain no parameters.

| At `d=640` | Added per block | Blocks | Added total |
|---|---:|---:|---:|
| Wavelet, `r=10` | 184,464 | 5 | 922,320 |
| KronLSTM + HOLA, `r=8` | 143,472 | 7 | 1,004,304 |
| SwiGlu, `r=12` | 225,456 | 7 | 1,578,192 |
| Terminal SwiGlu, `r=24` | 471,408 | 1 | 471,408 |
| Grassmann and n-gram, `r=1` | 0 | 10 | 0 |
| **Total** | | **30** | **3,976,224** |

The 30 mixers grow from 1,248,570 to 5,224,794 parameters. The added fp32 weights occupy 15.17 MiB, before gradients and optimizer state.

The whole encoder grows from 95,551,798 to 99,528,022 parameters, a 4.16% increase.

## CPU verification

On dgx-christos, with two CPU threads, no visible CUDA device, and a 20 GiB memory scope:

```sh
cd ~/dre-scratch/port/dre-ghc
systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 \
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
  DRE_REFERENCE="$HOME/dre-scratch/reference/12400" \
  "$HOME/dre-scratch/dre-venv/bin/python" -m pytest -q -rs -m "not gpu" \
  tests/dre/encoder tests/dre/head tests/dre/extract tests/dre/train
```

Result: **227 passed, 3 skipped, 15 GPU tests deselected**, in 89.72 seconds. The skips are two opt-in GPU cost checks and one opt-in head reference fit; no recorded encoder case is skipped.

The recorded cases `short` and `three-documents` both exercise float64 equality for all 30 blocks, `h_early`, and `h_final`. Use the original reference directory above: a config-only directory with native 30-block settings does not contain these case files.

A separate check imports the actual pre-change `StreamMixer` source, rather than only using the new mixer's `r=1` case. With the 12400 weights, both recorded cases also give exact float64 equality for all 30 block outputs and both banks against that original implementation.

Other tests compare independently read/written group functions against the implementation, verify document separation and padding, check new parameter gradients after an update, and verify that inserted blocks remain exact identities before learning.

## Execution cost

Input-projection corrections for all gate/value/band projections are combined into one batched matrix multiply per operator, or per KronLSTM direction. Group-major read differences avoid repeatedly rearranging the full read bank; the identically zero reference group is not multiplied. Common and grouped reads share their stream RMS and common sigmoid evaluation. The source streams themselves are not copied.

The new zero predictor uses uninitialized allocation followed by zero initialization. It does not consume random draws and shift the existing operators' or later head networks' seeded initialization.

The following measurements are individual blocks, not full training updates. Inputs are fp32 `[B,T,4,640]`; both input and parameter gradients are included. Each row uses one warmup, then the best of two forward-plus-backward calls on two CPU threads. The comparison uses the same operator weights and copied original mixer parameters, with `r=1` for the previous mixer.

| Operator | `[B,T]` | Previous mixer, seconds | Grouped, seconds | Ratio |
|---|---|---:|---:|---:|
| Wavelet, `r=10` | `[2,32]` | 0.0155 | 0.0409 | 2.63× |
| KronLSTM + HOLA, `r=8` | `[2,32]` | 0.0430 | 0.0404 | 0.94× |
| SwiGlu, `r=12` | `[2,32]` | 0.00967 | 0.0239 | 2.47× |
| Wavelet, `r=10` | `[16,512]` | 0.897 | 1.720 | 1.92× |
| Wavelet, `r=10` | `[2,4096]` | 0.867 | 1.687 | 1.95× |
| KronLSTM + HOLA, `r=8` | `[16,512]` | 1.843 | 2.692 | 1.46× |
| KronLSTM + HOLA, `r=8` | `[2,4096]` | 2.142 | 2.969 | 1.39× |
| SwiGlu, `r=12` | `[16,512]` | 1.087 | 2.692 | 2.48× |
| SwiGlu, `r=12` | `[2,4096]` | 1.102 | 2.714 | 2.46× |
| Terminal SwiGlu, `r=24` | `[16,512]` | 1.875 | 4.421 | 2.36× |
| Terminal SwiGlu, `r=24` | `[2,4096]` | 1.758 | 4.294 | 2.44× |

These are short CPU measurements, not throughput estimates for the live GPU training run. In particular, do not interpret the small-shape KronLSTM difference as an established speedup.

Peak process RSS was 4.29 GiB for the ordinary real-shape timing process and 5.44 GiB for the small/terminal-block process. Each process also held the full encoder and measured several cases; these are not isolated per-call memory peaks or GPU memory measurements.

### What removing exact reduction order would save

A separate, temporary diagnostic replaced the common-plus-difference projections with batched grouped projections of `u_i`, and wrote their partial outputs directly. It kept the same total intermediate width and nonlinear functions; it was not a fused GPU kernel.

| Operator | `[B,T]` | Exact anchored, seconds | Non-anchored, seconds | Time saved |
|---|---|---:|---:|---:|
| Wavelet | `[16,512]` | 1.489 | 1.302 | 12.6% |
| Wavelet | `[2,4096]` | 1.532 | 1.341 | 12.5% |
| SwiGlu | `[16,512]` | 2.392 | 1.665 | 30.4% |
| SwiGlu | `[2,4096]` | 2.292 | 1.912 | 16.6% |

These are paired timings within that diagnostic process; they are not mixed with the preceding process's measurements. Avoiding the anchor saves a substantial part of the linear work, but does not remove all grouped-interface overhead.

The alternative fails the required float64 exactness test even at tied initialization. On `[2,17,4,640]` inputs, Wavelet and SwiGlu each differed from the anchored result by `4.44e-16` maximum absolute error, approximately `1e-16` relative to the output peak. This is a measured witness, not a tolerance bound for every document or for the whole encoder.

The alternative was not retained: accepting a numerical tolerance instead of exact equality would change the warm-start requirement. No GPU benchmark, training run, or quality comparison is implied by these CPU block timings.

