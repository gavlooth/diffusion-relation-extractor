# Explicit precision and backend safety

The default build selects Vulkan; `--features cuda` selects CUDA. CPU numerical
references use ndarray. Backend selection does not change native parameter shapes.
Component arithmetic requirements do not certify native-v10 CUDA/BF16, quality,
throughput or workload admission. [PLAN](../../PLAN.md#source-and-runtime-state)
and the [production record](../benchmarks/prod_training.md) retain that boundary.

## Precision policy

`dre_core::Precision` serializes as `fp32` or `bf16_mixed`; there is no autocast.
Dense mixed projections cast operands inside autodiff, accumulate FP32 and promote
before bias/nonlinearities/norms. Master parameters/Adam state remain FP32.

| Operation | Mixed policy |
|---|---|
| Passing dense projections, embeddings, SwiGLU, Lngram key/value |BF16 operands/storage, FP32 accumulation |
| Source/relay stream initialization |BF16 storage |
| oHC controller/readout/write and residual streams |FP32 |
| RMSNorm input/reduction/gain, losses |FP32 |
| Pure local kernel Q/K/V/output storage |FP32; its dense projections remain mixed |
| Source-relay kernel Q/K/V/output storage |BF16; dot products/online softmax/LSE/backward sums FP32 |
| Relay-query Burn attention |FP32 |
| Kron/HOLA recurrence, Q/K/V, state, surprise, cache reads/gates/adjoints |FP32 |
| Kron/HOLA dense projections |Explicit mixed projection support, not native CUDA/BF16 certification |
| Wavelet projections/filter/band sums |FP32 |
| Lngram addressing/discretizer/probability/gate reductions |FP32 |
| Exact relation all-source reads |FP32 |

Local-kernel, wavelet and oHC FP32 fallbacks reflect component failures against
unquantized f64 references; do not reinterpret removed experiment tables as
passing mixed behavior. Passing dense projections do not certify an entire module.

## Independent numerical rules

FP32 tolerances are in [PLAN](../../PLAN.md#focused-verification-contract).
Mixed comparisons use the original unquantized independent f64 oracle:

`abs(actual-ref) <= .01*abs(ref) + .01*max(RMS(ref),declared_scale)`.

Report max absolute/relative and normalized-error percentiles; masked/reset
values and gradients remain exact zero. BF16 operand/output rounding and
cancellation justify a separate tolerance, not quantizing the oracle first.
`DRE_BF16_GATE=1` selects implemented component comparisons only. Kron/HOLA
fixtures remain FP32 and do not imply an implemented BF16 mixer gate.

## FP32 attention and matrix arithmetic

Vendored matmul preserves true F32, not implicit TF32. Reduced-mantissa choices
are declined; BF16 acceleration/FP32 accumulation is unchanged. The CUDA tuning
namespace `-dre-cuda-ieee-f32-v1` prevents reuse of old TF32 choices.

FP32 Burn attention uses `FlashUnit` with F32 operands/accumulators rather than
an accelerated F16 fragment path. Exact relation reads also have their own FP32
masked implementation. Online attention saves row maximum and shifted total
separately; reconstruct `exp(score-maximum)/total`, not from a rounded combined
log-sum. This preserves equal-key adjoints under large finite offsets. Initial
maxima come from eligible scores, never a finite negative sentinel. Backward uses
actual tensor strides and device-aware split grids without float atomics.

## Indexed views, entropy and empty reductions

Fusion Select reduces coordinates by each index tensor's logical length, not the
larger common broadcast extent. Broadcasting never enlarges singleton storage.
Gather/Select/Concat and zero-reduction behavior remain covered by independent
backend regressions; see [output safety](custom_op_pattern.md) and
[vendor patches](../../vendor/burn-cubecl-fusion/PATCHES.md).

Entropy selects exact-zero entries out before log, retaining exact `-p*log(p)`
for every positive mass and errors for invalid mass. Log's adjoint is
`upstream/input`, not `reciprocal(input)*upstream`, because a subnormal reciprocal
can overflow despite a finite derivative. Preserve direct zero/nonzero-upstream,
subnormal-entropy and masked-head assertions. No clamp or input special case
replaces the arithmetic law.

## CUDA compiler and failure capture

The LLVM NVPTX path requires supported `nvptx-no-f32x2` to keep FP32 reduction
lanes in scalar registers. Preserve tensor vectorization, selected reduction
algorithm and floating-point operations; do not replace them with retries,
probability clamps or alternate backends. The observed-device namespace
`ptx_sm121-llvm-scalar-f32x2-v1-ptx90` prevents stale packed PTX reuse. The
independent compiler regression retains the captured LLVM reduction ABI/launch
geometry, scalar FP32 additions and absence of packed FP32 instructions. This
isolated regression is not full native validation or attribution of every PTX fault.

Module loading uses `cuModuleLoadDataEx` JIT error logs with a16-KiB stack buffer;
successful loads allocate/write no diagnostic payload. Optional absolute
`CUBECL_PTX_FAILURE_DIR` records failed exact PTX, metadata and available compiler
sources without overwriting evidence. Capture errors do not replace the original
driver failure and no load retry/backend substitution occurs. CPU metadata tests
do not load a GPU module; `ptxas` acceptance alone does not prove driver compatibility.
See [NVIDIA module loading](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html).

## Allocation safety

The CUDA allocator checks process-wide retained backing-page reservations before
allocation with checked arithmetic and rollback on driver failure. Defaults are
`DRE_CUDA_MEMORY_LIMIT_BYTES=70000000000` and
`DRE_CUDA_MEMORY_RESERVE_BYTES=30000000000`; the limit can only decrease and
reserve only increase. Linux requests require adequate `MemAvailable`, failing
closed if unavailable. Synchronous allocation avoids an untracked async pool.
CPU regressions exercise refusal/cross-stream accounting without driver allocation.

`cuda_memory_usage()` distinguishes current/peak committed backing bytes from
current/peak reserved bytes. Neither is total physical GPU memory, cgroup RSS or
NVML usage; reserved peaks can include failed reservations. See
[allocator patches](../../vendor/cubecl-cuda/PATCHES.md). These protections do
not guarantee a workload fits and do not replace operator-owned host/cgroup policy.
