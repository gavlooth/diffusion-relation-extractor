# CUDA and explicit mixed precision

> **Historical regression evidence.** Dated fixtures and measurements below describe the modules present when those checks ran, not native v10 CUDA/mixed-precision certification or a current parameter inventory. The current mixer is [`kron_hola.md`](kron_hola.md); the circuit/commitment contract is [`joint_circuit.md`](joint_circuit.md). Shared backend arithmetic fixes remain applicable.

The default build selects Vulkan and does not enable Burn's CUDA dependency. On the Spark use
`--features cuda`; `dre_core::gpu_device()` then selects `Device::cuda(0)`. The feature is forwarded by
all GPU crates, including standalone test packages. The CPU-only tokenizer crate needs no CUDA feature.
The default build and the CUDA build use the same modules and model parameter shapes.

## Source checks (Burn 0.22 / CubeCL 0.11)

- `burn-cuda 0.22.0/src/lib.rs` defines `Cuda = burn_cubecl::Cube`: all CubeCL runtimes share one
  backend, selected by the tensor's device. `burn-backend-extension/src/catalog.rs` has one `Cube`
  selector for every CubeCL runtime. Therefore the existing `#[backend_extension(Cube, Autodiff,
  Fusion)]` implementations cover CUDA, including dispatch, fusion and autodiff; separate CUDA
  implementations would duplicate the same backend type.
- `cubecl-cuda 0.11.0/src/runtime.rs` reads warp width, shared-memory capacity and grid limits from the
  CUDA driver. The GB10 CUDA warp has 32 units. Attention launches exactly 32 units per workgroup;
  the local backward kernel uses at most 24 KiB shared memory, checked against device capacity.
  Local and relay kernels flatten X/Y dispatch coordinates and discard excess logical workgroups.
  These attention kernels do not require the Vulkan-specific subgroup-width workaround.
- Burn's `burn-cubecl/src/kernel/matmul/base.rs` uses `MatmulElems::from_globals`; in
  `cubek-matmul 0.3.0/src/definition/elems.rs` FP16/BF16 output selects FP32 accumulation. Thus the
  mixed dense projections use BF16 operands and output storage with FP32 accumulation.
- CUDA libraries are dynamically loaded. The Spark dependency build compiled `burn-cuda 0.22.0`,
  `cubecl-cuda 0.11.0` and `cudarc 0.19.10` against its CUDA 13 installation without installing
  additional system packages. CUDA dependencies are not enabled by the default feature set.
- The aarch64 target uses `-fuse-ld=lld` in `rust/.cargo/config.toml`. The Spark already has `ld.lld`
  installed (`sudo apt install lld` supplies it on a fresh Ubuntu installation). GNU ld leaves
  bundled LLVM ORC and native-initializer references unresolved because the pliron static archive
  comes later on the link line; lld supports backward archive references. The default x86-64 Vulkan
  target is unchanged.

## Policy

`dre_core::Precision` serializes as `fp32` or `bf16_mixed`. `EncoderConfig::with_precision` forwards
this choice to its operators. Root training selects it through `train.precision`.

| Operation / value | `fp32` | `bf16_mixed` |
|---|---|---|
| Trainable parameters and optimizer master weights/state | FP32 | FP32 |
| Passing dense projections (embedding, local/relay attention, SwiGLU, Lngram key/value) | FP32 | BF16, FP32 accumulation |
| Source and relay stream initialization storage | FP32 | BF16 |
| Residual streams after oHC writes | FP32 | FP32 (oHC candidate failed its gate) |
| RMSNorm input, reduction and gain | FP32 | FP32 |
| oHC controller, readout, quaternion/mixing/residual arithmetic | FP32 | FP32 (component fallback) |
| Pure local attention Q/K/V and output kernel storage | FP32 | FP32 (failed BF16 f64 cancellation gate); dense projections still BF16 |
| Source-relay attention Q/K/V and output kernel storage | FP32 | BF16 |
| Attention dot products, online softmax, saved LSE, backward sums | FP32 | FP32 |
| Relay-query Burn attention | FP32 | FP32 |
| Kron/HOLA recurrent Q/K/V, state, surprise, exact cache reads, gates and adjoints | FP32 | FP32 |
| Kron/HOLA dense projections | FP32 | Explicit mixed projections; not CUDA/BF16-certified by the CPU mechanism gates |
| Wavelet projections, filter/band summation | FP32 | FP32 (component fallback) |
| Lngram addressing/discretizer, probability and gate reductions | FP32 | FP32 |
| Losses | FP32 | FP32 |

There is no autocast. `dre_core::project` explicitly casts operands inside the autodiff graph;
master parameters are never downcast in place. Its result is promoted before bias, nonlinearities,
norms and reductions. Attention kernels cast each BF16 load to FP32 and only cast
final output/gradient on storage. Saved attention LSE remains FP32. Native Kron/HOLA
recurrence/cache arithmetic is FP32; it has no inherited mixed-precision pass.

## Numeric gate and reproduction

The mixed gate compares with the original, unquantized independent f64 oracle, not an oracle whose
operands have already been rounded to BF16. Use `DRE_BF16_GATE=1` on the existing f64 comparison
commands. FP32 tests keep their original tolerances. Mixed tests use the elementwise rule

`abs(actual-reference) <= 0.01 * abs(reference) + 0.01 * max(RMS(reference), declared_scale)`.

BF16 has seven fraction bits and unit roundoff 2^-8 (about 0.0039). A projection includes operand
rounding and output rounding; backward crosses those boundaries again. A 1% relative term plus a
1% RMS-scaled absolute term accounts for this rounding and cancellation near zero without allowing
an all-zero implementation to pass a nondegenerate fixture. Padding and reset checks remain exact.
Tests print maximum absolute/relative errors and error/tolerance percentiles; the
independent relay test checks forward and all five input gradients against an f64
analytic adjoint.

### Current CUDA commands (2026-11-12)

`./scripts/cuda_gates.sh` compiles once with `--features cuda` and serially runs three
ignored `dre-relations` tests: `shared_root_fp64_oracle_gpu`,
`shared_root_supplied_span_fp64_oracle_gpu`, and
`shared_root_positive_only_mixed_evidence_fp64_gpu`. It requires an already managed
exclusive Spark window (`DRE_GPU_WINDOW=1`); it does not acquire locks, inspect remote
processes, enforce deadlines, collect Xid/log files, or control a training service.
Real-checkpoint compatibility and training/extraction checks use
`scripts/integration_suite.mjs`. None was rerun for the deletion-only cleanup.

### Historical command selectors (superseded)

The former label-based runner checked repository GPU processes and NVIDIA Xid counts,
used 600-second group deadlines, and wrote `runs/cuda-gates/LABEL.log` and `results.tsv`.
Its `timing_fp32 timing_bf16` labels measured B=4, T=2048 full-encoder forward/backward,
excluding optimizer and loading, with cold then warm iterations. Those labels and logs
describe historical evidence, not the current script.

The former native replacement selectors were:

| Label | Focused target | Evidence boundary |
| --- | --- | --- |
| `kron_hola_cpu` | `dre-kron-hola --lib`, ordinary ndarray suite | parent-reported16 CPU passes |
| `kron_hola_encoder_cpu` | `dre-encoder --lib kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_cpu` | parent-reported1 CPU pass |
| `kron_hola` | ignored `kron_scan_gpu_`, `hola_gpu_`, `kron_hola_whole_layer_f64_forward_and_gradients_gpu` in `dre-kron-hola --lib --features cuda` |8 GPU cases ignored in the reported CPU suite; no CUDA certification |
| `kron_hola_encoder` | ignored `kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_gpu` in `dre-encoder --lib --features cuda` | opt-in GPU gate, not a reported pass |

Those replacement fixtures use f32 and do not implement `DRE_BF16_GATE`.
Never present the historical focused FP32 selectors or mixed measurements as
executed current CUDA/BF16, quality or launch certification.

## Spark measurements (15 Oct 2026)

The CUDA capability test reports `supports_dtype(BF16)=true`, plane width 32, 48 streaming
multiprocessors, 101,376 bytes maximum shared memory per block, 1,024 threads per block and maximum
grid `(2147483647, 65535, 65535)`. CUDA is 13.0.88 on aarch64; the existing NVIDIA Xid count is 21.
The lld CUDA test build completed in 7m48s. No extra system packages were installed.

| CUDA group | Result | Tests | Xid before → after | Test wall time |
|---|---|---:|---|---:|
| `gpu_matmul_correctness` | PASS | 1 | 21 → 21 | 44.76 s |
| `gpu_reduce_broadcast_correctness` | PASS | 1 | 21 → 21 | 7.18 s |
| `gpu_bf16_supported` | PASS | 1 | 21 → 21 | 0.27 s |
| `attention_kernel` (unfiltered FP32) | PASS | 2 | 21 → 21 | 4.83 s |
| `relay_` | PASS | 7 | 21 → 21 | 280.65 s |
| `forced_split` | PASS | 2 | 21 → 21 | 7.90 s |
| BF16 `attention_kernel` | FAIL numeric tolerance | 1 pass, 1 fail | 21 → 21 | 1.06 s |
| Independent BF16 local + relay f64 forward/backward | PASS | 2 | 21 → 21 | 0.75 s |
| BF16 embedding f64 | PASS | 1 | 21 → 21 | 5.17 s |
| BF16 SwiGLU f64 forward/backward | PASS | 1 | 21 → 21 | 9.37 s |
| BF16 wavelet f64 | FAIL numeric tolerance | 1 fail | 21 → 21 | 18.52 s |
| BF16 Lngram f64 (both surrogates) | PASS | 2 | 21 → 21 | 24.78 s |
| Default encoder gradients, strict FP32 | PASS | 1 | 21 → 21 | 76.22 s |
| Full encoder packing equivalence, strict FP32 | PASS | 1 | 21 → 21 | 32.17 s |
| BF16 oHC, after strict-FP32 matmul correction | FAIL numeric tolerance | 1 fail | 21 → 21 | 10.78 s |
| Default encoder gradients, validated mixed policy | PASS | 1 | 21 → 21 | 34.59 s |
| BF16 relation projection f64 forward/backward | PASS | 1 | 21 → 21 | 25.25 s |
| BF16 mention-pool f64 | PASS | 1 | 21 → 21 | 16.98 s |
| BF16 sparse-global f64 | FAIL numeric tolerance | 1 fail | 21 → 21 | 38.96 s |
| BF16 complete denoiser f64 forward | PASS | 1 | 21 → 21 | 78.06 s |
| Atomic checkpoint + exact Adam resume | PASS | 1 | 21 → 21 | 4.28 s |
| Root `train_smoke`, final precision paths | PASS | 1 | 21 → 21 | 263.11 s |
| B=4 T=2048 encoder FP32 forward + backward | PASS | 1 | 21 → 21 | warm step 13.029763 s |
| B=4 T=2048 encoder validated BF16-mixed forward + backward | PASS | 1 | 21 → 21 | warm step 23.706729 s |

Commands were run by `scripts/cuda_gates.sh` using the labels corresponding to each group. The table
contains test execution time, not compilation or rsync time. Earlier GNU-ld link attempts failed
before GPU execution; those failures are not numerical gate failures.

### Local-attention storage fallback

The attention measurements below and the earlier encoder timing table are historical radius128 results. Current local, hybrid source-local and span-prior attention is fixed at radius24. The precision boundaries described here are retained, but smaller support changes pretrained outputs; radius24 correctness, quality, latency and memory require their own admission/measurement rather than reusing these numbers as new evidence.

The original sinusoidal f64 fixture rejected BF16 pure-local kernel storage at T=100. Output index 3
was `-0.0065307617` against `-0.006149769683921168`; the absolute error was about `3.810e-4`,
or 1.303 times the declared BF16 tolerance. This fixture has cancellation near zero. Its FP32
maximum error was `1.874e-7`. The T=1 BF16 maximum error was `1.879e-3` (0.1352 times tolerance).
Production `LocalAttention` therefore keeps only its attention kernel boundary FP32, while its dense
Q/K/V/output projections stay mixed. BF16 kernel support remains available and tested independently;
the failed larger fixture is not relabeled as passing.

The independent unquantized f64 analytic-adjoint fixture passed both BF16 kernels. Relay forward
maximum absolute error was `1.225e-3`; Q/K/V/relay-K/relay-V gradient maxima were respectively
`1.195e-3`, `3.243e-4`, `5.234e-4`, `3.259e-4`, `8.799e-4`. The worst elementwise error/tolerance
ratio was 0.5619. Pure-local forward maximum absolute error was `2.043e-3`; Q/K/V gradient maxima
were `2.144e-3`, `1.953e-3`, `2.483e-3`; its worst ratio was 0.5729. All saved LSE tensors were
asserted FP32. Source-relay kernel storage stays BF16 because its gates passed.

### Passing dense components and FP32 component fallbacks

- **Embedding:** f64 maximum absolute error `7.019e-3`, maximum relative error `4.610e-1` near
  cancellation, error/tolerance p50 `0.03415`, p99 `0.3280`. Padding remains exactly zero.
- **SwiGLU:** forward maximum absolute error `1.690e-3`, input-gradient maximum absolute error
  `2.032e-3`; error/tolerance p99 `0.1376` and `0.1438`. Both pass.
- **Lngram:** both one-bit and local-expectation f64 surrogate comparisons pass, including exact
  addressing, table sparsity and all parameter/input gradients. Forward maximum absolute error
  `1.223e-2` (p99 ratio `0.4194`). One-bit input-gradient max `1.570e-2`, discretizer-weight max
  `3.695e-2` (p99 ratio `0.7130`), discretizer-norm max `2.940e-2` (p99 ratio `0.7702`).
- **Wavelet:** mixed forward at d=128 failed: maximum absolute error `2.260e-3`, maximum relative
  error `1.129`, p99 ratio `0.9832`, 167 of 17,920 entries outside the elementwise rule. The full
  wavelet component therefore stays FP32 in the encoder; its standalone config still exposes the
  mixed candidate for reproduction.
- **oHC:** BF16 stream initialization passes (maximum absolute error `6.901e-3`); the random
  controller's full write fails even with true FP32 rotation arithmetic: maximum absolute error
  `1.962e-2`, maximum relative error `8.332e-2`, error/tolerance p99 `0.7563`, worst ratio `1.2109`.
  The encoder keeps oHC controllers, writes and readouts FP32. BF16 initialization remains enabled.

### True FP32 rather than implicit TF32

The vendored matmul arithmetic retains true F32 rather than silently promoting
F32 operands to TF32. Incompatible reduced-mantissa accelerator choices are
declined; full-F32 kernels remain eligible. BF16 accelerator selection and FP32
accumulation are unchanged. CUDA tuning uses a `-dre-cuda-ieee-f32-v1` namespace
so cached TF32 choices cannot survive the change. This is a backend arithmetic
contract, not a native v10 numerical certification.

### FP32 flash attention selection

Burn's accelerated attention blackbox uses F16 fragments even for F32 problem tensors. It also
selected a nonlaunchable accelerated tile during the first CUDA smoke test's phase-2 step, after
phase 1 had completed all 40 steps. Xid remained 21. `rust/vendor/burn-cubecl` pins 0.22.0 and selects
the existing `FlashUnit` strategy for F32 attention. The unit routine's
`AttentionElems::register_tile_type` preserves F32 operands and accumulators, without storing a
query-by-key score tensor. Other dtypes keep the existing strategy selection. This is an explicit
algorithm/precision choice, not exception suppression or a retry. Relation exact-read also has a
separate explicitly FP32 masked-score implementation owned by the relation crate.

### Relation precision gates

The relation dense-projection f64 gate checks forward, input gradients and parameter gradients for
mention pooling, pair features, graph query/key/value/output/update, baseline logits and sparse
read projections. It passes in BF16. Mention-pool maximum absolute error is `2.674e-3` (p99 ratio
`0.185`). Complete denoiser BF16 forward maxima are relation logits `5.377e-3`, evidence start
`3.017e-3`, evidence end `3.834e-3`; their p99 ratios are `0.280`, `0.199`, `0.185`.

Sparse-global S1 fails its BF16 weight-gradient f64 gate: maximum absolute error `1.314e-3`,
maximum relative error `0.3916`, p99 ratio `0.863`, with at least one entry above tolerance. Sparse
global reads in both the denoiser and baseline therefore stay FP32; passing relation projections
elsewhere remain mixed.

## Final encoder step comparison

Both modes use the same final default 15-stage encoder, B=4, T=2048, seed 7301, FP32 master
parameters, sensitive arithmetic and component fallbacks described above. The timed loss involves
early/final source outputs and final relays; the measurement includes forward and backward,
with device synchronization, but excludes optimizer/data-loader work. Each process first performs
one compilation/autotuning iteration, then records one warm iteration.

| Mode | First iteration | Warm forward + backward | Xid before → after |
|---|---:|---:|---|
| `fp32` | 43.390339 s | **13.029763 s** | 21 → 21 |
| `bf16_mixed` (validated component policy) | 112.652376 s | **23.706729 s** | 21 → 21 |

The validated mixed policy is **1.82× slower** in this single-step comparison, not faster.
This measurement does not separate conversion cost from kernel cost. It does not justify relaxing
the f64 gates or silently replacing the user's selected policy. An earlier FP32 timing used a
temporary explicit relay-query implementation and is excluded; the table uses the final FP32
FlashUnit implementation in both modes.

Final root smoke training passed both phases: baseline first/last-eight-step mean loss
`1.6808 → 0.9110` over 40 steps; denoiser `8.6369 → 4.6743` over 30 steps. Every gradient norm and
loss stayed finite; phase 1 packed four documents into fewer than four rows in all 40 batches.
All executed CUDA groups, including the deliberate failed BF16 candidates, left Xid at **21**:
**zero new NVIDIA Xids**. Shared inference services were not stopped or modified.

Final local compile checks passed with and without `--features cuda`:
`cargo check --release -p dre-encoder --tests [--features cuda]`.

## Allocation safety after the production memory incident

Subsequent production tuning reported `NV_ERR_NO_MEMORY` and a safeguard reboot. The earlier
correctness/timing measurements above describe the pre-reboot test period; they are not a guarantee
that an arbitrary production batch fits memory.

`rust/vendor/cubecl-cuda` now enforces limits before any CUDA backing-page allocation:

```
DRE_CUDA_MEMORY_LIMIT_BYTES=70000000000
DRE_CUDA_MEMORY_RESERVE_BYTES=30000000000
```

These are also the safe defaults; the cap can only be lowered and the host reserve only raised.
The cap includes retained CubeCL pool pages across all streams, with atomic process-wide reservations
and rollback on allocation failure. Checked addition prevents counter overflow. On Linux,
each nonempty request additionally requires `MemAvailable - requested >= reserve`, with fail-closed
handling of unavailable host-memory information. Core selects synchronous CUDA allocation to avoid
an additional untracked asynchronous driver pool. Default Vulkan builds remain unchanged.

The over-cap regression calls the actual allocator with a null stream and confirms a clean
out-of-memory error without creating a CUDA context or making a driver allocation. Six CPU-only
regressions passed locally, including cross-stream budget accounting; the earlier four-test proof
passed on the Spark. The Spark proof used a `MemoryMax=70G` / `MemoryHigh=65G`
scope, timeout 600, and an independent one-second watcher stopping below 35 GB available memory.
Minimum observed host availability was **113,207,205,888 bytes**; Xid stayed **0 → 0** after the reboot.
These checks complement, not replace, production's cgroup and host-memory watcher.

Public CPU-only memory accounting is available through
`burn::cubecl::cuda::cuda_memory_usage()`: current/peak committed backing bytes and current/peak
reserved cap bytes. The committed peak is suitable for a labeled `cuda_pool_peak_bytes` metric;
it is not total physical GPU memory. The reserved peak is conservative and can include failed
driver-allocation reservations. Both cover all streams and retained CubeCL pool pages, without
using NVML, cgroup RSS or host `MemAvailable` as a substitute for GPU backing bytes.

See [`rust/vendor/cubecl-cuda/PATCHES.md`](../../rust/vendor/cubecl-cuda/PATCHES.md) for the exact checks,
limits, platform scope and CPU-only regression command.

## Later production fusion correction

A subsequent real-data pilot exposed a CUDA 700/Xid 31 in a fused backward select, unrelated to
BF16 eligibility or memory-budget enforcement. A broadcast singleton index vector was addressed
using the larger common reference extent. The workspace now vendors `burn-cubecl-fusion 0.22.0`
with select coordinates reduced by each index tensor's logical length. Fusion and model losses
remain enabled.

The fixed backend passed three exact gather/backward/packed-axis regressions, CUDA memcheck with
zero errors, and **299 real-data optimizer steps from checkpoint 72 to 371**. Post-fix Xid stayed
**4 → 4** throughout replay and all final application review groups. See
[`rust/vendor/burn-cubecl-fusion/PATCHES.md`](../../rust/vendor/burn-cubecl-fusion/PATCHES.md)
for the specialization, argument sizes, preserved legacy source and replay-control amendment.

## Non-finite entropy from a finite one-hot input (EXP-004, 19 October 2026)

After the relay-mask materialization fix (`relay_attention.md`), the dense-mask CUDA probe ran under
`compute-sanitizer --tool memcheck` with **0 errors**
(`runs/exp/exp004-heads-20261019/materialized-mask-probe.json`). The following ordinary, sanitizer-free
full serial validation over the native-216 cohort (one document worker, step-5298 bundle) then failed
after **450.721 s** (`runs/exp/exp004-heads-20261019/native216-worker1-materialized-mask-run.json`;
stderr capture on the Spark at `runs/exp/exp004-heads-20261019/native216-worker1-materialized-mask.stderr`).
The failing case was provided mode, source `sredfm`, language `nl`, document `4570897`, `FactOutputDecider`
row 239. The opt-in failed-row capture showed the object-end entropy input as **−Inf**, while the actual
token-probability row for that boundary was a finite one-hot vector whose CPU `f64` entropy is **0**;
every other `FactOutputDecider` input was finite.

This is a different symptom from the earlier relay-mask out-of-bounds read: the GPU result for that
entropy differs from the value its own inputs give on the CPU. It is consistent with a problem in the
fused GPU evaluation of the entropy expression, but no specific kernel or fusion pattern has been
identified. The user approved computing the entropy with explicit selection and using constant values
for observed boundaries.

**Workaround and result.** The shared `learned_output::probability_entropy` now removes zero entries before the
log (exact `−p·log p` for every positive entry, no clamp), the boundary, root and `RemaskDecider` entropies use it,
and observed fields enter as exact constants. Its CPU tests passed
(`runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`) and both CUDA tests passed
(`runs/exp/exp004-heads-20261019/selected-entropy-probe.json`). The ordinary full serial native-216 validation
(216 documents, one inline worker, the immutable step-5298 bundle, evaluator `8705baf4…`) then passed in
**1465.371 s** (`runs/exp/exp004-heads-20261019/native216-worker1-selected-entropy-verified.json`, output sha256
`37fce44b43aeef083720ebd3683ba6b556a70d8d4fd94eb85be3b20dc09f1ded`). The change avoids the failing evaluation; it
does not show which kernel or fusion pattern produced the −Inf, which remains unproven. The first production validation at step 5300 also completed without an invalid probability and its `best/`
bundle was verified (`runs/exp/exp004-heads-20261019/first-validation.json`).

## Logarithm adjoints for positive subnormal probabilities (EXP-004, 20 October 2026)

The numerical-source audit found a separate finite-forward, invalid-gradient case in the existing
vendored `burn-autodiff`: logarithm backward formed `reciprocal(input) * upstream`. For a positive
FP32 mass near `exp(-90)` (about `8.2e-40`), the reciprocal overflows although both the entropy
`-p log(p)` and its derivative `-(log(p) + 1)` are finite. A zero upstream also becomes `0 * Inf`.
Selecting exact zero before the logarithm does not remove these positive masses.

The logarithm adjoint now computes `upstream / input` directly. This preserves the operation and
its derivative without clipping probabilities, changing masks, detaching features, or changing
loss weights. Added regressions cover direct nonzero/zero upstream quotients, exact entropy
derivatives at `1e-40`, and real `RemaskDecider` forward/loss/backward with masked token/byte
softmaxes, supplied endpoints and physical padding. The remask fixture requires an actual positive
subnormal softmax output rather than accepting a rounded zero as evidence.

For a saved-batch diagnostic, `DRE_DIAG_ENTROPY_INPUTS=1` enables read-only entropy-input summaries
with call location, shape, exact-zero count, reciprocal-overflow mass count and first index,
minimum positive mass, maximum mass and negative/NaN/Inf counts. This opt-in reads device values
and changes synchronization timing; ordinary training does not perform those readbacks.

Controlled old-versus-corrected regressions passed the corrected CPU and actual CUDA cases.
Restoring only the old logarithm backward made both direct-log regressions fail with
`finite log quotient became inf`; the corrected tests retain exact stored subnormal-input checks.

This establishes the independent arithmetic defect, not the cause of update 5527. A faithful
clean-process replay with the original adjoint had finite gradients and 285 entropy-input samples
with no reciprocal-overflow mass (minimum positive mass approximately `5.995453e-28`).
The original production failure remains unexplained by that replay. Neither result establishes
a backend race or replaces the earlier measured mask-memory correction.

## Open: CUDA_ERROR_INVALID_PTX in the checked side report (EXP-004, 19 October 2026)

**Observed.** After the step-5300 native-216 validation passed and `best/` was verified, the LLM-checked side
report failed on the Spark. `runs/prod/exp004-heads-20261019/service.log` (lines 4–37) records process 1070654
panicking at `src/learned_output.rs:391` during the `FactOutputDecider` probability readback
(`learned_output::probabilities` → `decide_outputs` → `Extractor::extract_mode_with_facts_observed` →
`production_validation::extraction_evaluation` → `production_loop::validation`) with
`Unable to load the PTX: DriverError(CUDA_ERROR_INVALID_PTX, "a PTX JIT compilation failed")`. The log also shows
a skipped `ElemwiseFuse` that needed memory `ManagedMemoryId 9322175`, carrying failure #5957711; that fusion is a
downstream consumer, not an identified failed compilation. The log does not name the checked document or the
failing kernel. The user then switched the checked side report off for this run (`PLAN.md` EXP-004-A1,
`checked_diagnostics_option`); native-216 validation passed twice and is unchanged.

**What the existing cache can and cannot show.** The cache database
`target/environment/dre-exp004-heads-selected-entropy-0d8eec8d163c4d67bd3ae883988337e6-dre-cuda-ieee-f32-v1.db`
(namespace `cuda/0.11.0/ptx_sm121-llvm-ptx90`; failed session 1792420571066709956, restart session
1792422662172323242) was inspected read-only. Its last successful compilation in the failed session is sequence
6357, `ReduceKernel<TensorArgs>` (key `b86e5f508e36cfa25b41c1696b6a48b7`); this is **not** identified as the
failed kernel. In CubeCL 0.11 a failed compilation trip records nothing (`cubecl-server` `compiler.rs:83–85,
125–129`), and the LLVM route loads PTX before inserting it into the cache (`cubecl-cuda` `context.rs:287–313`),
so rejected PTX is in neither the cache nor the compilation records. The failing kernel and shape cannot be
recovered from these files. A byte-for-byte copy of the database with its `-wal` and `-tshm` companions (copied
after its producer had stopped, without opening, checkpointing or migrating SQLite) is kept on the Spark at
`runs/exp/exp004-heads-20261019/c4-invalid-ptx-cache/` with a `manifest.json`; the audit
`runs/exp/exp004-heads-20261019/c4-invalid-ptx-cache-preserved.json` (on the Spark and locally) records matching
SHA-256, sizes and nanosecond modification times for all three files (303,465,536 bytes in total). Keep both copies
read-only and do not reuse the namespace for a probe.

**Controls in the installed CubeCL 0.11 for one future guarded probe** (deferred by the main agent until after the
active production run; not to be started now).

- `CUBECL_CUDA_DUMP_PTX=/absolute/dir` writes `<KernelId>.ptx` immediately before the driver load, including PTX
  the driver then rejects (best effort; write errors are ignored, file names come from the kernel ID display).
- A `cubecl.toml` in the probe's own working directory with `[compilation.logger] level = "full"` and an absolute
  log file, `[environment.records] level = "full"`, a separate `[environment] path`, and the production
  `cache = true`, `check_mode = "auto"` and `persistent_memory = "size-match"`. Use this instead of
  `CUBECL_DEBUG_LOG` or `CUBECL_DEBUG_OPTION=debug*`, which also turn on profiling and autotune logging.
- `CUBECL_ENVIRONMENT=<new unique name>`, `CUBECL_ENVIRONMENT_RECORDS=full`, `CUBECL_CUDA_BACKEND=llvm` (the
  default; switching to `cpp` would be a different experiment), `RUST_BACKTRACE=full`. `CUBECL_CUDA_DEBUGINFO=1`
  is optional and may be ignored by the LLVM route.

**Prerequisites before that probe can run.** There is no command that runs the checked side report on its own:
`eval_modes` covers native validation and test only, and native-216 or resumed training do not reproduce it. A
standalone checked entry point must load the immutable verified step-5300 bundle with the same loader options,
select the non-validation records of `production_data::fixed_validation(…, per_shard = 8)`, sort them exactly as
`production_loop.rs` does, and call `production_validation::extraction_diagnostics`. To capture the shape, it must
log on the host, before the failing readback, the document ID, source, language and mode, the token and query
counts, and the `.dims()` of every `FactOutputDecider` input group and of its output, without any tensor data
readback (`debug_fact_inputs_after_failure` and `DRE_EXP004_PROFILE=1` do not serve this purpose). The probe runs
once, with no other GPU process present, in one transient scope with `timeout 600`, the existing memory limits, a
fresh output directory and no automatic retry, and does not touch the production service. A timeout is not
evidence that the failure is absent. The cause of the invalid PTX is not identified.

## Module-load failure capture (EXP-004 native validation, 20 October 2026)

Native validation at update 5700 also stopped with `CUDA_ERROR_INVALID_PTX`; unlike the older
checked side report, native validation remains required. The last saved checkpoint is update
5697. The training-batch identity in the existing CUDA failure JSON is not evidence of which
validation document or refinement round failed.

The vendored `cubecl-cuda 0.11.0` loader now calls `cuModuleLoadDataEx` with only the driver
error-log options. Target selection and optimization settings are unchanged. Its 16 KiB stack
buffer avoids a heap allocation for successful loads; successful PTX is not logged or written.
On failure, the compilation error includes the kernel ID, entry point, selected backend,
device architecture, configured PTX version, actual `.version`/`.target` directives, cache
origin, build ID, PTX byte count/hash, driver version/result, and driver JIT error log.

Set `CUBECL_PTX_FAILURE_DIR` to an absolute directory beneath
`runs/exp/ptx-repair-5700/` for a diagnosis run. Only failed loads write
`rejected-ptx-PID-SEQUENCE.ptx` and `.metadata.txt`; freshly generated modules also retain
their `.ll` or `.cpp` source. The `.ptx` file preserves the exact supplied bytes, including
the trailing NUL. Existing evidence is never overwritten. Capture I/O errors are reported
without replacing the original CUDA error, and there is no module-load retry or backend
substitution. A cached load records `persistent-cache` or `second-line-cache`; new code
records `fresh-llvm` or `fresh-nvrtc`.

The focused CPU-only regression group is
`cargo test -p cubecl-cuda --lib compute::ptx_failure::tests` on a CUDA-capable build host,
with `RUST_TEST_THREADS=1`. It checks empty/terminated/full JIT logs, exact non-UTF-8 PTX byte
preservation, source and metadata retention, header extraction, and refusal to overwrite an
artifact. These tests do not load a CUDA module or require a GPU. For an actual rejection,
retain the driver log and assemble the original PTX with the installed `ptxas -v` into a new
diagnosis output file, recording its version and stderr. Matching syntax/type errors support
a code-generation defect; acceptance by `ptxas` alone does not prove driver compatibility.
No specific root cause follows from `CUDA_ERROR_INVALID_PTX` without those artifacts.

The vendored `cubecl-llvm 0.11.0` starts from crate checksum
`697df4fd08a5a03d8b5b8c544175bbee9f3e68041c67624ae46dd53208baba6d`.
Its retained `.cargo_vcs_info.json` identifies CubeCL revision
`52c5086d3c5e73e56b3ee4cb711bdda495a360f0`, path `crates/cubecl-llvm`.
The dependency lock also identifies `llvm-sys 231.0.1`,
`tracel-llvm-bundler 23.1.0-3`, `pliron`/`pliron-llvm 0.19.0`, and `cudarc 0.19.10`.
An upstream reproduction should include the rejected PTX and pre-optimization LLVM IR,
driver/JIT and standalone assembler output, selected architecture/PTX version, and the
exact frozen executable/source hashes from the diagnosis preservation manifest.

Driver API references: [module loading and JIT options](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html)
and [JIT error-buffer option types and sizes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html).

## Packed FP32 reduction carry repair (20 October 2026)

The isolated saved-data diagnosis also exposed a separate numerical failure:
softmax on exact finite `[1, 30, 942]` relation logits produced values above one.
The retained input is `runs/exp/ptx-repair-5700/captured-doc1-logits.json`
(SHA-256 `0afdfec61025dd6b92a5544bc8a5e5dd49e67234afa918bb38b6886b103463ff`).
Reusing the failed experiment's autotune choice reproduces the fault without
the model or earlier GPU work. Fresh tuning can choose a different kernel and
therefore is not an adequate old/new comparison.

The selected `cube_vectorized_parallel_reduce` SUM packs two row results.
Its exact LLVM IR, Cube IR, compilation record, and PTX are retained as
`captured-doc1-softmax/sum-outsize2.*`. The original PTX SHA-256 is
`6eee68a9c9005a6744da83e4721feb2b6ff98de8b43d878d4780940235095ab5`.
Direct driver execution of that module, and execution of its separately
assembled CUDA 13.0 cubin, both replace every even output with the sum of
even-indexed columns from the following row. Odd outputs remain correct.
The failure occurs independently of Burn's graph and allocator. The observed
environment is NVIDIA GB10 `sm_121a`, driver `580.178.04`, driver API `13000`,
and `ptxas` CUDA 13.0 V13.0.88; this does not establish a defect in every packed
instruction or every toolkit.

The printed LLVM IR and PTX carry the completed first result through the next
reduction in a packed register. A one-instruction diagnostic change carries
the completed scalar directly instead of extracting that register's low half
after the second reduction. With the same module ABI, inputs, grid, threads,
and shared memory, the original maximum SUM error is `5.948221532353273`
versus `4.6524837671313435e-7` for that diagnostic variant. Row-constant input
has errors `13188` versus `0`. Reports are `packed-sum-driver/report.json`,
`packed-sum-offline-cubin/report.json`, and `packed-sum-first-scalar/report.json`.

The source repair uses LLVM's supported
[`nvptx-no-f32x2` option](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/NVPTX/NVPTXSubtarget.cpp)
to keep FP32 lanes in scalar registers. LLVM, fusion, tensor vectorization,
the selected reduction algorithm, and floating-point operations remain in use.
This is not a runtime retry, alternate backend, probability clamp, or a
change to model/data/training settings. The option is required to exist in the
pinned LLVM rather than silently ignored. The LLVM cache namespace becomes
`ptx_sm121-llvm-scalar-f32x2-v1-ptx90` on the observed device so previously
accepted but incorrect packed PTX cannot be loaded as repaired code.

The CPU-only compiler regression
`nvptx::codegen::tests::packed_sum_carry_uses_scalar_fp32_registers`
compiles the exact retained LLVM IR and checks the original architecture,
PTX version and launch dimensions, scalar FP32 addition, and absence of
packed FP32 instructions. The targeted compiler regression passed once on the
build host. The source-built captured-logit comparison also passed using the
retained strategy index `2` (`cube_vectorized_parallel_reduce`), not fresh
autotuning: zero invalid probabilities, maximum CPU-f64 error
`1.021167e-7`, and maximum row-mass error `1.576719e-7`.

The actual repaired SUM still has input and output vector sizes `2`, the same
64-byte shared-memory requirement, and a fresh compilation in
`cuda/0.11.0/ptx_sm121-llvm-scalar-f32x2-v1-ptx90`. Its PTX contains no `.f32x2`
instructions and retains scalar FP32 additions. The repaired module SHA-256 is
`0077d0222ca7edb4ba5e9af0fc8be5738b06414cbf4dfde02a17fa16cce9589c`.
Source, PTX and compilation records are retained under
`captured-doc1-fixed/sum-outsize2-fixed.*`; the resolved strategy/cache/module
comparison is `captured-doc1-fixed/compiler-comparison-resolved.json`.
This verifies the source repair on the isolated captured-strategy regression,
not full native validation. The original `CUDA_ERROR_INVALID_PTX` remains
separate and unattributed until its rejected module and driver log are captured.

