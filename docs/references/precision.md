# CUDA and explicit mixed precision

Current precision and backend safety contracts are below. Earlier component
fixtures are not native-v10 CUDA/BF16, throughput or resource certification.
The current [mixer](kron_hola.md) and [circuit](joint_circuit.md) retain independent
numerical references. Source checks do not establish workload admission or measured
v10 recall. The [source/recovery contract](../../PLAN.md#source-and-runtime-state)
distinguishes expected recovery from new exclusions and fatal failures.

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
- The aarch64 target uses `-fuse-ld=lld` in `.cargo/config.toml`. The Spark already has `ld.lld`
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

`./scripts/cuda_gates.sh` runs the CUDA acceptance groups and mixed gates serially on the Spark,
checking repository GPU processes and NVIDIA Xid counts before/after each group. Each group has a
600-second deadline and explicit SIGKILL escalation after ten seconds. Individual labels may be
passed to run only those groups. Logs are `runs/cuda-gates/LABEL.log`, with statuses in
`runs/cuda-gates/results.tsv`. For production-shape timing use labels `timing_fp32 timing_bf16`:
B=4, T=2048, default full encoder, forward plus backward, synchronized GPU wall time, first iteration
compilation/autotuning and second iteration warm. Optimizer and data loading are not included.

Native replacement selectors in `scripts/cuda_gates.sh` are:

| Label | Focused target | Evidence boundary |
| --- | --- | --- |
| `kron_hola_cpu` | `dre-kron-hola --lib`, ordinary ndarray suite | 16 CPU passes in the stripped child |
| `kron_hola_encoder_cpu` | `dre-encoder --lib kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_cpu` | 1 CPU pass in the stripped child |
| `kron_hola` | ignored `kron_scan_gpu_`, `hola_gpu_`, `kron_hola_whole_layer_f64_forward_and_gradients_gpu` in `dre-kron-hola --lib --features cuda` |8 GPU cases ignored in the reported CPU suite; no CUDA certification |
| `kron_hola_encoder` | ignored `kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_gpu` in `dre-encoder --lib --features cuda` | opt-in GPU gate, not a reported pass |

There is no BF16 mixer label: replacement fixtures use f32 and do not implement
`DRE_BF16_GATE`. Never present these focused FP32 selectors or historical mixed
measurements as executed native CUDA/BF16, quality or launch certification.

### Local-attention storage fallback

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
phase 1 had completed all 40 steps. Xid remained 21. `vendor/burn-cubecl` pins 0.22.0 and selects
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

## Allocation safety

Correctness checks and allocator accounting do not guarantee that a production
batch fits. Exact live limits and any admission decision belong to the operator.

`vendor/cubecl-cuda` now enforces limits before any CUDA backing-page allocation:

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

CPU allocator regressions call the actual over-cap path without creating a CUDA
context or driver allocation and retain cross-stream budget accounting. These
guards complement, not replace, production cgroup/host-memory protection.

Public CPU-only memory accounting is available through
`burn::cubecl::cuda::cuda_memory_usage()`: current/peak committed backing bytes and current/peak
reserved cap bytes. The committed peak is suitable for a labeled `cuda_pool_peak_bytes` metric;
it is not total physical GPU memory. The reserved peak is conservative and can include failed
driver-allocation reservations. Both cover all streams and retained CubeCL pool pages, without
using NVML, cgroup RSS or host `MemAvailable` as a substitute for GPU backing bytes.

See [`vendor/cubecl-cuda/PATCHES.md`](../../vendor/cubecl-cuda/PATCHES.md) for the exact checks,
limits, platform scope and CPU-only regression command.

## Indexed views and entropy arithmetic

Vendored fusion Select reduces coordinates by each index tensor's logical length,
not the larger common reference extent. Broadcasting never enlarges singleton
index storage. [Guidance backend safety](guidance.md#indexed-view-backend-safety)
and [vendor patches](../../vendor/burn-cubecl-fusion/PATCHES.md) retain the exact
regressions and immutable replay locator `runs/cuda-fusion-fault/`.

`learned_output::probability_entropy` removes exact-zero entries before log and
uses exact `-p*log(p)` for positive entries, without clamping. Observed boundary
features are constants. A separate retained `burn-autodiff` repair computes log's
adjoint as `upstream/input`, not `reciprocal(input)*upstream`: positive subnormal
probabilities can overflow the reciprocal despite finite entropy and derivatives.
Direct nonzero/zero-upstream, entropy and masked-head regressions preserve exact
positive-subnormal inputs. They establish arithmetic correctness, not the cause
of a particular unexplained production failure.

`DRE_DIAG_ENTROPY_INPUTS=1` is opt-in read-only capture of mass counts/ranges with
call/shape context. It synchronizes device reads and is not ordinary throughput.

## Module-load failure capture

The vendored CUDA loader uses `cuModuleLoadDataEx` driver error-log options without
changing architecture selection or optimization. A16-KiB stack buffer avoids a
success-path heap allocation; successful modules are not logged or written.
Failure reports retain kernel/entry/backend/device/PTX directives, cache origin,
build ID, PTX bytes/hash, driver result/version and JIT error log.

With `CUBECL_PTX_FAILURE_DIR` set to an absolute diagnostic output, only failed
loads write exact rejected PTX (including trailing NUL) and metadata; fresh
compilation also retains `.ll`/`.cpp` source. Never overwrite existing evidence.
Capture errors do not replace the original failure. There is no module retry or
backend substitution. Existing evidence is at `runs/exp/ptx-repair-5700/`; source,
driver and frozen executable identities must accompany any reproduction.

CPU-only `compute::ptx_failure::tests` in `cubecl-cuda` covers JIT log handling,
exact byte preservation, metadata/source retention, headers and no-overwrite.
It does not load a GPU module. Standalone `ptxas` acceptance alone cannot prove
driver compatibility; a specific invalid-PTX cause needs the rejected module and
driver log. Reference: [driver module loading/JIT options](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html)
and [option types](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html).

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

