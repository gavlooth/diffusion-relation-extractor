# DRE fused select broadcast correction

Pinned dependency: `burn-cubecl-fusion` **0.22.1**. Published license metadata is preserved. The workspace
patches this dependency locally; fusion remains enabled.

## CUDA generic and matrix execution policy (3 November 2026)

The companion `burn-cubecl` registry selects native execution for generic CUDA
elementwise work and matrix multiplication instead of constructing its built-in
`ElementWiseFuser` or `MatmulFuser`. Reduction, broadcast-reduction, NHWC relayout
and custom optimization providers remain available. Concrete built-in provider
types are filtered, not custom providers with matching names. Vulkan and other
runtime selection is unchanged. There is no new runtime mode or precision
setting; specialized custom CUDA kernels remain enabled.

Full-IR evidence showed genuinely different generated elementwise programs, not
baked batch-address constants. Subsequent actual updates also incurred repeated
compound-matmul compilation/tuning with the same matrix geometry but different
operation and output-buffer counts. Native matmul retains its existing anchored
shape/layout/dtype tuning keys, supported strategies and cache namespace, without
the graph-dependent counts. Neither kernel identities nor precision are weakened,
and existing native tuning winners are not reset. Fused matmul remains available
on the unchanged non-CUDA provider path.

Native launch count and intermediate traffic can increase. The existing
`dre-gpu-check` `arange` integration target checks values and analytic gradients
for changed layouts, matrix tails and input/output side consumers, independently
of any later performance measurement.

## Exclude unsupported accelerated matmul candidates (3 November 2026)

`src/optim/matmul/tune.rs` now returns `PRIORITY_NEVER`, not `PRIORITY_MIN`,
when `tile_matmul_supported` proves an accelerator cannot execute the requested
register element types. This matches the native matmul eligibility fix.
CubeCL ranks a group before its members, so merely demoting an unsupported
accelerator did not make it a last resort behind supported unit kernels.
The obsolete comment claiming otherwise was removed.

Supported candidates and priorities, fused expressions, cache identities, and
IEEE-FP32 arithmetic are unchanged. Existing CUDA matmul/head-flow gates remain
the integration checks; no new performance result is asserted here.

## Stable 0.22.1 reconciliation (25 October 2026)

The baseline is the published crates.io archive, not an unreleased branch:

| Version | Immutable archive | SHA-256 |
| --- | --- | --- |
| 0.22.0 comparison base | <https://static.crates.io/crates/burn-cubecl-fusion/burn-cubecl-fusion-0.22.0.crate> | `f0ab3f9e821880a1872dbc078ffbe841b300f01780a255e7f8d9e68ab45476ae` |
| 0.22.1 baseline | <https://static.crates.io/crates/burn-cubecl-fusion/burn-cubecl-fusion-0.22.1.crate> | `cc9bd97d88c053b3c4d62159b21681f6d67018fe1b63d48317cc15e8b349925d` |

Published VCS provenance changed from
`b8d75ad07f426537594a5beb9309d62d916bcf05` to
`907ab111a02c2dea47bc41633754f095c6b2220e` (`crates/burn-cubecl-fusion`).
The published original manifest and VCS metadata, previously absent locally, are
restored. The normalized manifest includes Burn 0.22.1, CubeCL 0.11.1, CubeK 0.3.1
and upstream's optional `branches` dependency for `doc`. The bundled `Cargo.lock`
remains omitted in favor of workspace resolution. README and declared
`MIT OR Apache-2.0` licensing are unchanged; neither published archive bundles separate
license files in this crate.

### Published fuser improvements retained

The entire 0.22.1 source delta is in `src/engine/fuser.rs`, which had no local changes:

- [Burn #5991](https://github.com/tracel-ai/burn/pull/5991) fixes indexed-operation
  reference layouts. Select and Cat must have exactly the block's reference output
  shape. `reference_fixed` prevents a later operation from widening that reference,
  and is cleared at reset/new-block boundaries.
- [Burn #6053](https://github.com/tracel-ai/burn/pull/6053) checks estimated binding
  usage for the first fused operation as well as later operations. The published
  oversized, under-limit and at-limit Cat regressions are included.

The upstream reference lock deliberately changes fusion eligibility. Historical
four-select and singleton/sibling reproductions below may now split into separate
blocks or kernels; their public values/gradient checks remain relevant, but a single
specific fused kernel is no longer required or implied. The local logical-length and
physical-stride fixes are retained, not substituted for or allowed to bypass the new
reference lock. No unreleased held-input/lifetime fix is included.

### Remaining local source patches

Complete-tree comparison against pristine 0.22.0 found exactly four locally modified
Rust files. Their pristine files are unchanged in 0.22.1, so all local hunks and existing
regressions remain without overlapping-source conflicts:

| File | Retained local behavior |
| --- | --- |
| `src/engine/codegen/kernel.rs` | Select uses its index tensor's logical length and trailing physical stride; Gather/Select/Cat broadcast singleton vector lanes using zero lane stride instead of reading beyond the view. |
| `src/engine/trace/block.rs` | Deduplicate repeated exports by tensor and local/global kind, count distinct export slots independently of map length, retain optional trace-build diagnostics and CPU/CUDA regressions. |
| `src/optim/reduce_broadcasted/fuser/base.rs` | Commit the already-validated candidate rather than replaying `fuse_no_check`, retaining the candidate-vs-replay GPU regression. |
| `src/optim/matmul/optimization.rs` | Route matmuls with any zero operand/output extent through the existing eager fallback before fused setup. |

The singleton-lane codegen guards and empty-matmul fallback above were previously
undocumented here. The pre-existing storage-tiled matmul fallback is already in
pristine 0.22.0/0.22.1, so it is upstream baseline, not a remaining local patch.
No executable local hunk was removed as upstream-equivalent.

No builds, tests, linters, formatters or GPU runs were performed for this upgrade.
All results below are historical 0.22.0 evidence, not 0.22.1 acceptance. Integration
should rerun the published `cat_*max_bindings*` fuser tests, repeated-export CPU/CUDA
tests, `reduce_broadcast_candidate_commit_matches_replay_gpu`, existing fused-select
tests and empty-matmul regressions after lockfile cutover and in an approved GPU window.

## Production failure

A real-data phase-2 pilot resumed at optimizer step 72 failed in microbatch 2 backward with CUDA
error 700 and NVIDIA Xid 31. The reported packed context was B=2, T=512, M=11, E=89. A temporary
server trace with a real CUDA stream synchronization after each launch identified this first failed
specialization:

- Kernel: `burn_cubecl_fusion::optim::elemwise::optimization::elemwise_fuse::ElemwiseFuse`.
- Kernel stable hash: `328172108432243205080934261609643140759`.
- Two F32 input vectors, logical length 6, stride 1, 32-byte backing views.
- Two I32 index vectors, logical lengths 1 and 7, stride 1, respectively 4- and 32-byte backing views.
- Four fused selects: both source vectors selected with each index vector; output lengths 1, 1, 7, 7.
- Rank 1, vector width 1, common reference extent 7.

The model operation is the backward of document-wise additive `select_assign` accumulation:
its adjoint selects document gradients using the term-to-document index vectors. The regression
reproduces this path directly, without invalid input indices or a fake kernel.

## Root cause and fix

`select_indices` calculated the index-vector coordinate modulo the shared reference shape. A
singleton select is allowed to fuse with a seven-element select by broadcasting its output. The
shared reference therefore has extent 7, but the singleton still owns just one index. Coordinates
1 through 6 read outside that index buffer, and the resulting value can become an illegal data
index. The deferred host-read failure did not identify the original launch.

Both scalar-indexing branches now use the **logical length of that select's index tensor** as the
modulus. The index coordinate belongs to that select, not to the common reference. Use
`global_len`, not axis-zero shape: fusion left-pads lower-rank input shapes with singleton axes, so
axis zero would incorrectly report length 1 for a seven-index vector fused into a rank-3 block.
Physical row padding must not contribute indices either.

The logical coordinate must also be converted into a **physical index-buffer offset**. Both
Select branches multiply it by the index vector's actual trailing-axis stride, as Gather does.
The trailing axis is required because fusion left-pads rank-one index tensors. Legal expanded
indices have stride zero and retain a singleton backing allocation; legal index views may also
have a non-unit stride. Neither view may be read as a contiguous index vector.

This changes no model parameters, input validation, dtype, loss, scheduling or fusion eligibility.
It does not disable fusion, clamp user-provided indices, catch/suppress CUDA errors, or special-case
the production batch.

## Regression coverage

`crates/dre-gpu-check/tests/fused_select.rs` contains:

1. The exact four-select `[6] -> [1]/[7]` fusion pattern.
2. Backward through paired document-gradient additive accumulations with repeated valid indices.
3. All three axes of a `[2,512,6]` tensor, paired singleton/long index vectors of lengths 7, 11 and
   89, including CUDA pitched rows. All values are exactly representable, so comparisons are exact.
4. Expanded singleton indices of logical length 1024 (physical stride zero) and extension-created
   legal rank-one views (physical stride two), selecting each axis of a rank-three source and adding
   one to force a fused consumer. Both are compared exactly against direct, unfused CubeBackend
   Select operations on the same GPU and against a host indexing reference. The raw index-view
   stride is asserted, so materializing a contiguous test input cannot silently weaken coverage.
   The extension changes only metadata over real index storage: public slice/reshape currently
   materializes these views, so using those operations would fail to exercise non-unit strides.

The complete guarded CUDA suite passed **5/5** on the Spark, including both physical-stride
regressions, using fresh environment `fixvendor-select-strides-20261016-d` and the 74G/80G
memory guard shown below (systemd scope `run-u1198.scope`). Comparisons are exact; no tolerances were
relaxed. This newer result is separate from the original broadcast-only replay below.

Run the complete Select suite on the Spark with a fresh environment name:

```sh
./scripts/remote.sh systemd-run --user --scope \
  -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0 \
  timeout --kill-after=10s 600 env CUBECL_ENVIRONMENT=select-strides-fresh \
  cargo test --release --features cuda -p dre-gpu-check --test fused_select \
  -- --nocapture --test-threads=1
```

The original broadcast-only guarded Spark regression process passed **3/3**. Those tests under CUDA 13 Compute Sanitizer
memcheck passed **3/3**, with **ERROR SUMMARY: 0 errors**. NVIDIA Xid remained **4 -> 4**. Each used
`MemoryHigh=65G`, `MemoryMax=70G`, `MemorySwapMax=0`, the 70 GB backing cap / 30 GB host reserve,
a 35 GB host-memory watchdog and timeout 600 with kill escalation.

The initial local fix used axis-zero shape; the rank-3 regression exposed its error before replay.
The final logical-length fix passes both rank-1 and rank-3 cases. Temporary CUDA launch/argument
logging, stream synchronization and PTX dumping were removed before the final replay binary build.

Production replay artifacts are under `runs/cuda-fusion-fault/` on the Spark. The legacy source
snapshot is preserved separately because concurrent application review changes moved the resume
format to v4. The replay uses the original v3 model/optimizer/loader/RNG semantics with only this
backend correction; see the recorded replay-control amendment for the termination-policy and
bundled-tokenizer path changes needed to continue beyond the original 100-step trial.

## Real-data replay result

The preserved v3 checkpoint replay completed **299 real-data optimizer updates**, next-step
**72 -> 371**, in three guarded chunks (72->81, 81->166, 166->371). All chunks exited 0;
NVIDIA Xid stayed **4 -> 4**, and the 35 GB watchdog never fired. Minimum available host memory
was **116,314,554,368 bytes**. The final replay executable SHA-256 was
`8aa693ce5dce59e44133927904c1546c1caa74403472f583dc93f7c22d799255`.

The replay retained the original LR horizon of 100, model/optimizer bytes, loader positions and
RNG. Only its termination-policy metadata and copied-tokenizer path were amended to allow more
than 200 updates beyond the original short trial. The original checkpoint/source remained
untouched. Recorded results and the amendment are `replay-results.json` and
`replay-control-amendment.json`; full explanation is in `docs/references/guidance.md`.

## EXP-004 broadcast-reduction candidate reuse

`src/optim/reduce_broadcasted/fuser/base.rs::ReduceBroadcastedFuser::fuse` already clones its state,
applies an operation to the candidate, and validates the candidate's full/fallback coverage. The
accepted path now commits that validated candidate instead of repeating `fuse_no_check` on the
original state. Closed/aborted early returns, readiness checks, consistency validation, and the
rejected-candidate transition to `Closed` are unchanged. No fusion eligibility, arithmetic, model
parameters, execution configuration, or kernel limit is changed.

The focused `reduce_broadcast_candidate_commit_matches_replay_gpu` unit regression follows the
existing real-device workflow fixture. At every operation it compares candidate reuse with the
previous replay implementation: status, operation count, internal block operation lists, readiness,
score, and complete serialized optimization state. Only map-entry order is normalized for the
serialized-state comparison; all operation/resource sequences retain their original order. The
workflow includes reduction, broadcast, a second reduction, an unsupported operation, and the
closed-state early return. This test initializes the actual Cube device/client and is GPU-only,
not a CPU-only metadata test. It has not been executed by the patch author; central verification
must run the focused regression on the Spark.

## Repeated multi-block export slots (20 October 2026)

`engine/trace/block.rs::FuseBlockBuilder::multi_block_variable` assigned an export slot using
`writes.len()`, the number of distinct source tensors. Exporting tensor A twice added two writes
under one map entry, assigning slots 0 and 1 without increasing the map length after the second
write. Exporting tensor B next assigned slot 1 again. The two source tensors then addressed the
same generated `RuntimeCell`; a consumer could read B where it requested A.

Exports now reuse their existing slot for the same tensor and local/global kind. A separate slot
counter keeps different kinds and different tensors distinct, without adding duplicate source
writes for repeated consumers. The pure CPU metadata regression checks repeated exports, distinct
tensors, both kinds, mixed kinds and cloned builders. The CUDA regression executes the generated
source writes and consumer reads through the real elementwise fusion compiler, without an
autotuner selecting an unfused alternative. Its exact expected value is `2 + 2 + 7 = 11`; the old
slot assignment instead aliases the latter two arguments and computes `2 + 7 + 7 = 16`.

Targeted filters in the `burn-cubecl-fusion` library tests:

- `engine::trace::block::tests::fusion_repeated_multiblock_exports_keep_stable_distinct_slots_cpu`
- `engine::trace::block::tests::fusion_repeated_multiblock_exports_preserve_cuda_values`

`DRE_DIAG_FUSION_EXPORTS=1` logs repeated source-export requests, their source block/tensor,
reused slot and the old next-slot expression. Each message explicitly says `trace_build_only=true`:
candidate construction is not proof that the candidate's kernel was selected or executed.
Production's `fusion.beam_search.max_blocks = 1` limits search blocks, not the internal blocks
created by `ReduceBroadcastedFuser`, so it does not exclude this source path.

Both targeted regressions passed with the correction. In a controlled old-method build retaining
the same tests, the CPU case failed because the first and repeated export keys were 0 and 1.
The actual CUDA case returned `[16; 5]` instead of `[11; 5]`. The corrected source was restored
byte-for-byte after those comparisons; the old-method source and test executables were preserved.

This is independent of the logarithm adjoint correction and recovery changes. The corrected
exact-update-5527 clean-process replay completed with finite gradients and zero
`DRE_DIAG_FUSION_EXPORTS=1` reuse events. The original update-5527 failure has not been reproduced
in a clean process, and this export defect is not established as its cause.

## Empty iteration domains with nonempty outputs (25 October 2026)

Elementwise fusion could combine `Zeros([0])` with `Zeros([1])` and choose the empty
output as its reference. The resulting launch had zero work, so it allocated but
never initialized the scalar output. A later addition read that buffer. In the
boundary-loss regression this affected all six document accumulators: forward
losses varied with allocation history while gradients remained correct.

`ElemwiseOptimization::run` now resolves the reference dimensions for the current
invocation. If the reference is empty but an output is nonempty, it executes the
original operations through the existing fallbacks, before launch planning takes
inputs or registers outputs. `ReduceBroadcastedOptimization::execute` applies the
same check before running nested elementwise blocks, whose direct `execute` calls
otherwise bypass the standalone check. Representable traces retain normal fusion;
there are no tensor readbacks, added synchronization, or arithmetic changes.

The check uses dimension predicates rather than shape products or allocations.
Replaying this invalid combination is preferable to changing the reference:
that alternative also needs empty-operation removal and vectorization changes.
Encoding zero dimensions specially in relative IR would change a wider contract
without being necessary for this correction.

The unchanged CUDA boundary oracle retains 129 rows, 7 rounds, unknown/masked rows,
and backward-before-readback order. With production `max_blocks = 1`, the unfixed
0.22.1 stack returned 6.441755 fresh and 6.7704673 warm instead of the f64
6.091895800747971. The correction returns 6.091896 in both processes
(absolute error 2.5638093515e-7; maximum gradient error 1.2600792319e-9).
The direct `a5_empty_placeholder_preserves_nonempty_initializer_cuda` regression
also checks retained scalar/vector values and gradients with changing scalar
bindings. Both regressions share the existing root library test binary and are
included in `scripts/cuda_gates.sh`; no additional test binary is introduced.
