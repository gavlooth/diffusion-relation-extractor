# DRE deterministic parallel indexed addition

Pinned dependency: `burn-cubecl` **0.22.1**. Original license files are preserved. The workspace
patches this dependency locally. Fusion stays enabled.

## Strided native vector-matrix loads (3 November 2026)

The vendored CubeK matmul launches in
`cubek-matmul/src/multi_level/routines/gemv_unit_perpendicular/launch.rs` and
`cubek-matmul/src/multi_level/routines/gemm/launch.rs` now constrain ordinary
float vector widths by the actual physical vector-axis stride, every varying
outer stride, and the binding's byte offset. K/N divisibility alone cannot
justify a contiguous vector load. Unit-size outer dimensions do not shift a
load and therefore do not unnecessarily reduce valid contiguous vector widths.
Packed quantized inputs retain their existing scheme-specific selection.

The production shared-NONE gradient multiplies a `[B,1,2048]` view selected from
`[B,2048,257/513]` by `[B,2048,512]`. Its K stride is257/513, not1. Both special
native launchers previously selected a width using dimensions alone; the
resulting vector read consumed adjacent, unselected source columns instead of
adjacent logical K values. The ordinary batch launch's stride eligibility was
not used on these two paths. GEMM's matrix-only relayout also left singleton
vector operands exposed.

The CUDA regression `gpu_shared_none_strided_matrix_values_and_gradients` in
the existing `dre-gpu-check` `arange` target reproduced NaN forward output
before this fix with NaN-poisoned unused columns, while the independent exact
binary-fraction oracle expected0.1171875. It covers both production pitches,
contiguous legal views, both operand gradients and zero gradients outside the
slice. The fix retains every candidate algorithm, FP32 accumulation, legal
contiguous widths and scalar execution for strided operands. No copying
workaround, candidate blacklist, cache reset or cache-key change is introduced.
Post-fix verification remains for the parent's CUDA gate.

## Native CUDA generic and matrix execution (3 November 2026)

`src/fusion/registry.rs` omits the built-in `ElementWise` and `Matmul` providers
when constructing CUDA execution streams. Generic elementwise operations and
matrix multiplication use their existing native CUDA implementations. This is
the CUDA default, not a runtime flag or an alternate model path. Reduction,
broadcast-reduction, NHWC relayout, and custom optimization providers remain
enabled. The filter uses concrete built-in provider types, so it does not remove
a custom replacement sharing a built-in name. Backend-extension CUDA kernels,
including compensated likelihood and replay kernels, are unchanged. Vulkan
and other runtimes retain the previous provider list.

Actual-service records showed recurring first-seen elementwise programs across
updates. The diagnostic Full-IR sample contained 447 keys and 443 distinct
normalized IR/source programs; its address-sized literals were only 0–16,
with shapes, strides, and scalar values loaded at runtime. Thus pretending
different IR had one cache key would be incorrect, and a smaller operation
limit would not address most of the observed small programs. These records
cover a diagnostic tail and partial next update, not a complete warm update.

Subsequent actual-service records isolated recurring compound-matmul compilation
and tuning. At the same `M=2048, N=512, K=32768` FP32 geometry and transposed-left
layout, fused keys differed by operation/output-buffer counts: 64/16, 64/32 and
128/32. Recorded tuning durations were 12.999s, 15.108s and 25.662s respectively.
The partial update719 attribution assigned 45.483s to fused-matmul compilation,
versus 2.543s to native matmul. These are diagnostic observations, not a measured
speedup for this cutover.

Native matmul retains its existing autotuner, supported candidates, precision,
cache namespace and shape/stride/layout/dtype keys. It does not carry fused graph
operation or output-buffer counts in its key. Existing native winners are not
reset; previously unseen legal native layouts can still require tuning.

The cutover changes execution granularity, not tensor shapes, model parameters,
precision, or optimizer policy. It can increase native launches and intermediate
memory traffic; that cost must be measured rather than assumed free. No cache
identity is weakened and no cache reset is needed. `dre-gpu-check`'s existing
`arange` integration target includes CUDA values and analytic-gradient
regressions across repeated graphs with different shapes, slice ranges, strides
and aliasing. Its matrix regression includes input/output side consumers and
non-aligned matrix tails. Throughput acceptance remains separate.

## Exclude unsupported accelerated matmul candidates (3 November 2026)

`src/kernel/matmul/tune/base.rs` assigns `PRIORITY_NEVER` to an accelerated
candidate when `tile_matmul_supported` proves its register element types have
no supported tile size on the device. Previously `PRIORITY_MIN` retained these
unexecutable candidates. CubeCL orders group priority before member priority,
so a minimum-priority member of the accelerated group could still be tried
before a supported unit kernel. The obsolete “last resort” explanation was
removed.

All supported candidates, their priorities, cache keys, IEEE-FP32 policy, and
matmul arithmetic remain unchanged. Existing CUDA matmul/head-flow gates are
the integration checks; this change does not claim a measured speedup.

## Stable 0.22.1 reconciliation (25 October 2026)

The baseline is the published crates.io archive, not an unreleased branch:

| Version | Immutable archive | SHA-256 |
| --- | --- | --- |
| 0.22.0 comparison base | <https://static.crates.io/crates/burn-cubecl/burn-cubecl-0.22.0.crate> | `c3148435a918946ac264ce33e0972c9fe8f1474f83056c2a1332424bf6ec6208` |
| 0.22.1 baseline | <https://static.crates.io/crates/burn-cubecl/burn-cubecl-0.22.1.crate> | `8d00b95290d2a8de2529aea94c1106a96c7f433eb314da1bba133c068479e3ce` |

Published VCS provenance changed from
`b8d75ad07f426537594a5beb9309d62d916bcf05` to
`907ab111a02c2dea47bc41633754f095c6b2220e` (`crates/burn-cubecl`).
Upstream 0.22.1 adds the `persistence = ["cubecl/persistence"]` feature and optional
`branches` dependency for `doc`, updates the Burn/CubeCL/CubeK manifest requirements to
0.22.1/0.11.1/0.3.1, and removes the broken `template` module documentation link.
All those published changes are included. The original published `Cargo.toml.orig`
and `.cargo_vcs_info.json`, previously absent locally, are restored for provenance.
The crate's bundled `Cargo.lock` remains omitted; the workspace owns resolution.

Complete-tree comparison against pristine 0.22.0 found exactly three locally modified
Rust source files, all retained without replacement or overlapping upstream hunks:

| File | Retained local behavior |
| --- | --- |
| `src/kernel/index/select_assign.rs` | Empty-tensor no-launch handling and deterministic FP32 GPU narrow chunk/scan and wide destination-segmented select-add dispatch/kernels, respecting strides and copy-on-write. |
| `src/kernel/matmul/base.rs` | Empty-operand matmul returns an empty output or explicitly fills a nonempty zero-reduction output with zero. |
| `src/ops/module.rs` | Force `AttentionStrategy::FlashUnit` for FP32 attention so accelerated F16 fragments cannot silently lower precision. |

None of these three source patches is upstream-equivalent in 0.22.1; their pristine
0.22.0 and 0.22.1 files are identical. Existing README and MIT/Apache license files are
unchanged. Other source files remain the published release sources.

No builds, tests, linters, formatters or GPU runs were performed for this upgrade.
All verification results below describe historical 0.22.0 patches, not 0.22.1
acceptance. Integration should rerun the existing CPU and CUDA `select_assign::`
regressions, empty-matmul and FP32-attention regressions after workspace lockfile cutover.
GPU commands below require the parent's approved idle-device window; they are not a
request to run remotely or against production.

## Empty matmul and FP32 attention dispatch

Two patches found by the full-tree comparison were not previously documented here.
`src/kernel/matmul/base.rs` checks both operand shapes before kernel setup. Zero output
elements return immediately; a nonempty result with an empty reduction is filled with
zero using the existing dtype-aware fill path instead of reading uninitialized output.

`src/ops/module.rs` selects `FlashUnit` only for FP32 attention; all other dtypes keep
the default strategy. This preserves both FP32 arithmetic and the no-score-matrix
memory contract. It does not disable attention or change model callers.

## A5 profile and choice

The A5 Nsight trace in `runs/prod/diagnosis/a5-throughput/` identified
`select_assign_kernel_f_f32_i_i32` as 59.7% of GPU kernel time (9,929 launches). The kernel
starts one unit per non-selected coordinate. For a rank-one incident-energy vector that means
one useful thread, looping over every edge; the observed launch has one block of 32 threads.
Learned-head incident reductions alone took 111–240 GPU seconds per measured update.

A project-only alternative is to upload per-query padded incident-edge lists and gather/reduce
those rows. That avoids the forward scatter, but padding costs `queries * maximum_degree`,
changes topology construction/callers, and does not fix backward of a gather. In particular,
`burn-autodiff::float_select` differentiates to additive `float_select_assign`: categorical
compatibility gathers scatter back into a flattened `classes * classes` gradient. At 942
classes that is 887,364 output entries, even when nearly every edge uses one label pair.
Changing only incident sums would leave this second serial path intact. Gather's own adjoint
uses `scatter`, not `select_assign`; this patch does not change the separate scatter kernel or
its existing atomic-add behavior.

The vendor fix covers **FP32 additive select_assign** on GPU devices with at least 1,024
updates. Non-selected extents of 1–31 use the two narrow layouts below; extents of at least
32 use the destination-segmented layout. Other operations, dtypes, CPU devices and small
inputs retain the existing kernel and arithmetic order. Empty destinations or updates return
without launching a kernel or dividing by the selected-axis extent. There are no new
floating-point atomics. The autodiff implementation and all project callers remain unchanged,
so both explicit indexed additions and select's backward use this patch.

## Two deterministic narrow layouts

Let `E` be the selected-axis input length, `U` the product of other dimensions, and `N` the
number of output elements. Request `K = min(ceil(E/256), 1024)` consecutive input chunks.

1. **Small output:** allocate a zeroed private output for each chunk. Limit the logical private
   storage to 16 MiB, so `K_actual = min(K, floor(16 MiB / (4*N)))`. If the full request fits,
   or at least 32 chunks fit, launch `K_actual * U` useful threads. Each thread processes at
   most `ceil(E/K_actual)` consecutive updates. A second kernel launches `N` useful threads;
   each adds its private sums in increasing chunk order, starting from the existing output.
   Strides of the source, destination and private tensors are respected.
2. **Large output:** if the private storage limit would leave fewer than 32 chunks and would
   reduce the requested parallelism, sort the `E` input positions by `(destination, original
   position)` using parallel binary-search merges. Each merge pass has `E` useful threads and
   at most `ceil(log2(run_width+1))` serial comparisons per thread. Load the correspondingly
   ordered values and run a deterministic inclusive segmented scan at distances 1,2,4,...
   Each scan pass has `E*U` useful threads and at most one FP32 addition per thread. Only the
   last position of a destination segment writes back, once per non-selected coordinate.
   Duplicate destinations, including the all-equal case, do not serialize the reduction.
   Scratch storage scales with updates, not output cardinality: sort uses `8*E` logical bytes;
   the scan uses `4*E + 8*E*U` after the spare position array is released (12*E bytes at U=1).
   Both sort and scan have `ceil(log2 E)` passes; there are three other short kernels.

The checked kernels reject selected-axis indices outside the output extent. Valid indices
retain the same meaning, including expanded/strided index vectors and strided source views.
Copy-on-write and nonoverlapping-destination requirements match the original implementation.
Sorting ties by original position makes the result independent of GPU scheduling.

### Work for the profiled shapes (not measured speedups)

At `U=1`, an incident vector of at most 992 queries requests 235 chunks for 60,000 edges:
235 useful reduction threads, at most 256 updates/thread, then up to 992 combine threads
with 235 partial additions each. At 2,300,000 edges it uses 1,024 useful reduction threads,
at most 2,247 updates/thread, and 1,024 additions per combine thread. The previous path uses
one useful thread and 60,000–2,300,000 serial updates **per incident endpoint call**.

For 942-class compatibility gradients, 16 MiB would fit only four private outputs. Rather
than running four threads for up to 575,000 serial updates each, the large-output path uses
60,000–2,300,000 threads per merge/scan pass, with 16–22 passes of each kind. Reduction depth
is 16–22 additions, followed by one addition to the existing output. At 2.3 million updates,
logical scratch peaks at 27.6 MB during the scan, independent of the 887,364 output entries.
These figures describe work and storage only; GPU timing awaits an approved idle-GPU window.

## Wide destination-segmented layout

The second A5 trace (`runs/prod/diagnosis/a5-slowness/`) found 7.768 GPU seconds in 3,577
wide serial launches with only two blocks. Parallelizing only the non-selected coordinates
leaves a `[4096,512]` gradient destination with just 512 useful threads, each scanning every
update, even though independent destination rows can run concurrently.

For `E >= 1024`, `U >= 32`, and `E <= u32::MAX`, the wide path:

1. Sorts only the `E` original positions by `(destination, original position)`, using the
   same deterministic parallel merges as the narrow large-output layout. Values are not sorted
   or copied to update-by-unit scratch tensors.
2. Computes `D+1` segment starts, where `D` is the selected-axis output extent. Each start is
   a parallel lower-bound search in the sorted positions. The final entry counts valid
   selected-axis indices; empty segments require no special initialization.
3. Launches one block per `(destination, unit tile)`, with consecutive lanes owning consecutive
   logical non-selected units. A tile has `min(256, next_power_of_two(U))` threads, and the last
   tile's excess lanes exit. Each worker starts from the existing destination value and adds
   only that destination's contributors, in increasing **original update order**. Empty
   segments exit without writing, preserving untouched signed zero and NaN payloads.

The reduction address width includes the padded launch extent `D * padded_units`, as well
as every tensor's required address width, so unit-tile padding cannot overflow U32 positions
when the logical tensor itself would still fit in U32.

The output/value offsets are reconstructed from their independent strides. Strided and expanded
index vectors use their existing linear views. Exclusive, nonoverlapping destinations are
updated in place; shared or overlapping destinations are copied before mutation, including when
the values share the destination buffer. No trainable path, index dtype, public operation,
or gradient implementation changes.

If the final segment start differs from `E`, some index is outside the selected-axis extent.
Only destination zero's unit workers then run the original checked serial loop, in original
update order, instead of the segmented reduction. This preserves the old flat-address checks
without a host synchronization or extra scratch: in particular an invalid positive inner-axis
index can still address a subsequent outer slice, as before. Valid-index inputs never take
this branch. Inputs that already caused overlapping writes through invalid indices retain
that legacy behavior; they are not given a new deterministic interpretation.

Scratch is two `E`-element U32 position arrays while sorting, followed by one position array and
`D+1` U32 starts. Logical live scratch therefore peaks at
`max(8*E, 4*E + 4*(D+1))` bytes, below the conservative `8*E + 4*(D+1)` bound and independent
of the unit width. Allocator reuse/caching can retain released device memory separately.
There are `ceil(log2(E))` merge launches, one position initialization, one segment-start launch
and one reduction launch. Reduction work is `E_valid*U` FP32 additions; the longest individual
worker processes the largest destination's contributor count. Unlike the narrow scan, an
all-equal index vector still has only `U` useful reduction workers, intentionally retaining the
original addition order. The narrow chunk/scan implementations remain unchanged.

For **100,000 updates, 512 units and 4,096 destinations**, this yields:

- **8,192 reduction blocks, 2,097,152 useful workers**, versus the old two blocks/512 workers;
  nonempty destinations determine how much reduction work is available.
- **800,000 bytes** peak logical scratch (about 0.763 MiB); the conservative bound is
  816,388 bytes. The reduction retains 416,388 bytes after the spare positions are dropped.
- **20 launches** (17 sort passes and the three other kernels), versus one serial launch.
  There are no `E*U` scratch arrays (two such FP32 arrays would consume 409.6 MB).

These are expected work/storage counts, not measured speedups. This wide path preserves the
serial per-destination FP32 association, including cancellation-heavy sums and select-adjoint
gradients; the narrow reassociation/error discussion below does not apply to the wide path.


## FP32 arithmetic and replay

The addition association changes only on the two narrow paths. Those are deterministic for a
fixed input shape, indices and backend; they are **not bit-identical to the old optimizer trajectory**.
Initial output values are added exactly once. No model term or gradient is dropped.

For finite FP32 additions without overflow, write `gamma(n) = n*u/(1-n*u)`, `u=2^-24`, and
`A_j = abs(initial_j) + sum(abs(update_i))` for updates targeting output j. If j receives
`n_j` updates, the old ordered sum differs from its exact real sum by at most
`gamma(n_j)*A_j`. The private-chunk result has error at most
`gamma(ceil(E/K_actual)+K_actual)*A_j`; the sorted scan has error at most
`gamma(ceil(log2 E)+1)*A_j`. Thus old/new absolute differences are at most the sum of the
corresponding two error bounds. These bounds apply when the gamma denominator is positive.
They are absolute-error statements, not a relative tolerance for cancellation-heavy sums.
The same calculation applies to accumulated gradients. Exactly representable test sums and
gradients are compared exactly; cancellation cases are checked against these FP32 bounds.

## Regression coverage and commands

`crates/dre-relations/tests/select_assign.rs` covers values, copy-on-write, repeated indices,
expanded stride-zero indices, non-last selected axes, strided source/value views, explicit
indexed-add gradients, select's backward (including the 942*942 gradient destination), the
unchanged gather/scatter adjoint, fixed-tree cancellation and repeated-run bit identity.
The expanded regressions include zero non-selected coordinates; a `[2,70000,3]` destination
selected on axis 1 (the large-output path with U=6); E=4,096 on both parallel paths; and
E=262,145 into 992 outputs, which leaves empty chunks after rounding the chunk size upward.
The CUDA suite also calls the direct Cube backend with uniquely owned transposed destinations
on both paths, asserting exclusive ownership, nonoverlap and unchanged physical strides so a
copy cannot silently remove the in-place stride coverage.
CPU tests also compare the two parallel-reference algorithms with ordered FP32 and exact FP64
sums under the error bounds above. Existing energy, guidance and learned-output CPU tests cover
the model callers. CPU execution does not exercise the GPU kernels.

The wide regressions additionally compare a host destination-segmented reference with ordered
FP32 addition for first/middle/last selected axes, widths 32/34/512, cancellation, untouched
signed zeros/NaN payloads, aliases between the values and destination, expanded indices and
destinations, and empty selected/non-selected extents. CUDA-only coverage checks invalid signed
indices, legacy checked inner-axis flat addressing, and exclusively owned transposed destinations
and values while asserting retained destination strides. Explicit indexed-add gradients and select-backward gradients are compared
with ordered references. Separate large CUDA cases use `[100000,512]` and `[131072,512]`
updates into 4096 rows, including duplicate-heavy and power-of-two inputs, with exact replay.
CPU tests exercise the reference/public CPU behavior, not CubeCL GPU dispatch.

Run just the new wide CUDA regressions in the GPU window approved by the parent:

```sh
CARGO_TARGET_DIR=/home/heefoo/Documents/code/dre-perf2/target \
  CARGO_BUILD_JOBS=8 \
  DRE_TEST_GPU=1 cargo test --release --features cuda -p dre-relations --test integration \
  select_assign::select_assign_wide_ -- --ignored --nocapture --test-threads=1
```

### Wide-path local verification (24 October 2026)

With the target directory above, dev/test debug information disabled, and eight build jobs:

- `cargo test -p dre-relations --test integration select_assign:: -- --nocapture` passed **4/4** CPU tests.
- `cargo check -p dre-relations --features cuda --test integration` passed, including the
  patched `burn-cubecl` implementation and the gated CUDA integration-test code.

The standalone command `cargo check -p burn-cubecl --features cuda` cannot select features
because this patched dependency is outside the workspace membership; the workspace command
above enables that dependency's CUDA feature instead. No CUDA test or GPU execution was run.
Runtime CubeCL CUDA compilation, GPU numerical acceptance, and timings remain unverified.
The older recorded results below describe the preceding narrow-path patch.


Local CPU regression (no GPU initialization):

```sh
CARGO_BUILD_JOBS=8 cargo test -p dre-relations --test integration select_assign:: -- --nocapture
```

Only in the next GPU window approved by the parent, run both ignored CUDA regressions:

```sh
./scripts/remote.sh env CARGO_BUILD_JOBS=4 DRE_TEST_GPU=1 \
  CUBECL_ENVIRONMENT=select-add-parallel-20261023 \
  cargo test --release --features cuda -p dre-relations --test integration \
  select_assign:: -- --ignored --nocapture --test-threads=1
```

The production-size regression executes 2,300,003 updates into both 992 incident destinations
and 942*942 compatibility destinations, including a nearly all-equal index vector. It compares
GPU values exactly with the documented host addition tree and checks repeat-run identity.
Use a fresh environment name when collecting a cold trace. To profile just these regressions,
without replaying or modifying production state:

```sh
./scripts/remote.sh env CARGO_BUILD_JOBS=4 DRE_TEST_GPU=1 \
  CUBECL_ENVIRONMENT=select-add-profile-20261023 \
  nsys profile --trace=cuda --force-overwrite=true \
  --output=runs/prod/diagnosis/a5-throughput/select-add-parallel \
  cargo test --release --features cuda -p dre-relations --test integration \
  select_assign::select_assign_a5_scale_cuda -- --ignored --nocapture --test-threads=1
```

Neither CUDA command has been run by this patch's author; production owns the Spark GPU.

### Recorded verification (23 October 2026)

With `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=8`, targeted local
CPU tests passed: the new `select_assign` suite 2/2; `dre-relations --lib energy_guidance` 11/11;
its `--test integration energy_guidance::` 1/1; root `--lib guidance` 5/5; root `--test integration guidance::` 2/2 with one
GPU test ignored; root `--lib learned_output` 16/16; root `--lib mentions_first` 13/13;
`dre-relations --lib a5_` 6/6; and root `--test integration energy_batching::` 3/3. Total: 59 passing CPU
tests. Existing NdArray deprecation and unused-code warnings remain.

After the zero-unit dispatch correction and expanded layout cases, the local `select_assign`
suite passed 3/3, including the new empty-non-selected-axis regression. The FP32 error test now
also covers E=4,096 and the empty-chunk E=262,145 case; value/gradient tests include U=6 on the
large-output path. The other CPU results above precede this dispatch-eligibility correction.

The Spark release CUDA test build also passed, without executing any test or GPU process:

```sh
./scripts/remote.sh env CARGO_BUILD_JOBS=4 nice -n 15 \
  cargo build --release --features cuda --tests -p dre-relations
```

This is host-side compilation evidence, not GPU numerical or performance acceptance. Runtime
CubeCL CUDA compilation and the two ignored CUDA regressions remain for the approved GPU window.
