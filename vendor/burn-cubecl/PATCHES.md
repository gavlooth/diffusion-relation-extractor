# DRE deterministic parallel indexed addition

Pinned dependency: `burn-cubecl` **0.22.0**. Original license files are preserved. The workspace
patches this dependency locally. Fusion stays enabled.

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

The vendor fix therefore covers **FP32 additive select_assign** on GPU devices when there are
at least 1,024 updates and 1–31 non-selected coordinates. Other operations, dtypes, empty tensors,
CPU devices and small/already-parallel inputs retain the existing kernel and arithmetic order.
There are no new floating-point atomics. The autodiff implementation and all project callers
remain unchanged, so both explicit indexed additions and select's backward use this patch.

## Two deterministic layouts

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

## FP32 arithmetic and replay

The addition association changes only on the new path. It is deterministic for a fixed input
shape, indices and backend; it is **not bit-identical to the old optimizer trajectory**.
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

Local CPU regression (no GPU initialization):

```sh
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=8 \
  cargo test -p dre-relations --test select_assign -- --nocapture
```

Only in the next GPU window approved by the parent, run both ignored CUDA regressions:

```sh
./scripts/remote.sh env CARGO_BUILD_JOBS=4 DRE_TEST_GPU=1 \
  CUBECL_ENVIRONMENT=select-add-parallel-20261023 \
  cargo test --release --features cuda -p dre-relations --test select_assign \
  -- --ignored --nocapture --test-threads=1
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
  cargo test --release --features cuda -p dre-relations --test select_assign \
  select_assign_a5_scale_cuda -- --ignored --nocapture --test-threads=1
```

Neither CUDA command has been run by this patch's author; production owns the Spark GPU.

### Recorded verification (23 October 2026)

With `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=8`, targeted local
CPU tests passed: the new `select_assign` suite 2/2; `dre-relations --lib energy_guidance` 11/11;
its `--test energy_guidance` 1/1; root `--lib guidance` 5/5; root `--test guidance` 2/2 with one
GPU test ignored; root `--lib learned_output` 16/16; root `--lib mentions_first` 13/13;
`dre-relations --lib a5_` 6/6; and root `--test energy_batching` 3/3. Total: 59 passing CPU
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
