> **Historical production-training record.** Every timing, quality, service,
> import and architecture statement below is scoped to its recorded revision.
> None is a launch instruction or acceptance result for continuous evidence.
> Current behavior, migration and gates are in [SPEC](../SPEC.md),
> [the whole-triplet design](../triplet_diffusion_design.md), and
> [the current plan](../../PLAN.md). The live training service and its immutable
> source checkpoints are not changed by these documentation corrections.

Physical document-cap settings below are historical v10 policies, not the current
triplet token/slot-packing contract. Current GPU requirements are in
[PLAN](../../PLAN.md); the [packing record](triplet_packing_gpu_plan.md)
contains historical measurements, not launch instructions.

# Production training on DGX Spark

## Selective CUDA work publication, 25 October 2026

The candidate adds [`dre_core::publish_pending_cuda_work`](../../crates/dre-core/src/lib.rs)
at grouped CPU-preparation boundaries. It is CUDA-only: CPU and Vulkan scheduling
are unchanged, including builds without `--features cuda`. This is a separate
execution change from the already-deployed retained-head/circuit batching below.
There is no new option, microbatch cap, planner change or channel batch/sleep change.

The helper covers **both** queue layers in pinned Burn 0.22.1 / CubeCL 0.11.1:

1. `get_client::<CubeBackend>().try_sync` publishes the upstream partial channel
   batch and drains the calling stream's pending Fusion segment on the upstream runner.
   Here `try_sync` means host-side graph dispatch, not `Device::sync` or a GPU barrier.
2. After that drain, the existing typed
   `DeviceHandle::<<CudaRuntime as Runtime>::Server>` uses the raw `CudaDevice` id
   and calls `flush_queue` on the downstream channel. This is the same service,
   stage and registry key used by CUDA's `Runtime::client`; an existing service is
   reused, not duplicated. The channel pads the partial batch with no-op tasks so
   it is published without waiting for another 32 real tasks.

The public `Device::flush` was considered but is not used: although it drains
Fusion and publishes CubeCL, CUDA's server flush also retires backing pages,
including `cuMemFree` for the production synchronous allocator. Vulkan's normal
flush can likewise wait in its submission-load throttler. A backend extension
or new vendor API is unnecessary because Fusion's drain and the runtime's typed
service handle are already public. The only new dependency edge is the existing
pinned `cubecl-runtime = 0.11.1`, optional behind `dre-core/cuda`.

Training publishes after encoder submission before document/query/offset planning,
after each retained pair-round feature batch before fact/duplicate target metadata,
and after diagnostic boundary-head loss before supplied-bank metadata. The
head/energy preparation helpers also publish at their grouped CPU boundaries.
There are no per-tensor-operation flushes. No tensor is read, detached, moved to
another stream or replaced by publication; model math, checkpoint identity,
normalization, dropout/corruption draw order and masks remain unchanged. Dispatch
still has its ordinary compilation/autotuning/allocation behavior on cold paths.
The helper adds no GPU-completion wait or backing-page cleanup.

**Deployed from original checkpoint 9161; three finite live updates observed.**
Five targeted CPU contracts passed, including metadata/cache invalidation, energy
values/gradients/RNG and conservative lazy-index cache reservation. The publication
consumer regression and six inherited independent CUDA oracles each passed fresh
and warm (fourteen executions). The publication test observes dispatch before a
tensor read and checks shared-consumer values/gradients; it is not a timing-based
proof of asynchronous overlap.

The user then requested direct deployment and ordinary live measurement rather than
the remaining offline queue. The in-flight recorded-microbatch replay was canceled,
not failed. No completed micro0 gradient comparison, copied-checkpoint optimizer
trial, or matched short/dense profiler comparison was obtained for this revision.

Runtime source: `81dd6fe2`. Trainer SHA256:
`9deaa355cc6f35bbc5f01fca91430bfaf8528669ed05421ee662021a203b4dba`.
Normal resume retained options, model, sampling/selection policy, LR schedule,
memory limits and the eight-document cap. Previous `964f2c56` trainer and original
checkpoint remain available for rollback.

| Live step | Startup condition | Seconds | Tokens | Query slots | Microbatches |
|---|---|---:|---:|---:|---:|
| 9162 | First process, fresh cache namespace | 402.978 | 8,065 | 27,798 | 7 |
| 9163 | Subsequent update | 93.324 | 7,969 | 28,139 | 4 |
| 9164 | Subsequent update | 108.319 | 8,024 | 30,972 | 5 |

All three had finite losses/gradient norms, no gradient retry and zero service
restarts. Checkpoint 9164 was saved; the watchdog resumed after the first finite
checkpoint. Native reserved/pool peak reached 79,642,023,424 bytes against the
unchanged 80 GB allocation limit.

The user observed worse utilization islands and explicitly requested no revert
while the run settled. No rollback or restart occurred; automatic rollback was
disabled. These are different workloads, and a cold namespace alone does not prove
JIT caused the initial delay. Neither a speed-up nor an idle-fraction improvement
has been established. The bounded three-update observer finished; ordinary
production metrics continue without additional profiling or synchronizing probes.
Evidence: `runs/exp/submit-host-verify-20261025/`, and local
`~/.cache/dre-submit-host/deployment/{result.json,live-updates.json}`.

## Retained-head batching and circuit-message fusion, 25 October 2026

Candidate `1da7b67f` batches auxiliary head scoring after each complete refinement
window, using compact known rows across rounds and grouped document/round reductions.
The dependent denoiser rollout remains sequential. Original padded dropout draws,
unknown-row exclusion, equal-document/live-round weighting and final-round-only
energy-ranking cache are retained. Fact and duplicate forwards were already batched
within a round; this change combines work across completed rounds.

The circuit uses a private FP32 transition-message operator and custom VJP for its
forward/reverse log-sum-exp recurrence. Each edge needs one output kernel instead
of materializing the state-by-state score/reduction intermediates. Actual strides,
impossible support, observed evidence gradient masks and selective tracked parents
are covered by independent references. No state count or mathematical circuit change.

Controlled Nsight comparisons use the same step-8703 weights, saved batch states,
physical placements, seeds, production fusion settings and existing memory limits.
Each process runs twice; these are warm second-repeat measurements, without
concurrent CPU compilation. Baseline is deployed runtime `0b3c3038`, not the older
pre-upgrade binary.

| Recorded batch | Baseline seconds | Candidate seconds | Speed-up | Baseline launches | Candidate launches |
|---|---:|---:|---:|---:|---:|
| Short 8720 | 59.226 | 52.849 | 1.121× | 161,882 | 137,227 |
| Dense 8706 | 179.845 | 147.866 | 1.216× | 870,779 | 736,756 |

Both repeats of each case have finite losses and norms, with zero NaN/Inf in the
parameter diagnostics. All gradient groups pass `1e-6 + 1e-4*abs(reference)`;
maximum relative loss/norm differences are below `4e-5`. Shared recorded layout
details match exactly in these whole-batch comparisons.

The known step-8705 micro0 sampling-sensitive branch instead matches the retained
unfused-reference layout. Its gradients also pass the same absolute-plus-relative
check; the earlier uniform/CDF threshold analysis explains why exact categorical
choices are not a numerical equivalence requirement.

Twelve distinct targeted CPU contracts and twelve fresh/warm CUDA test executions
passed. Coverage includes independent f64 forward/full VJP checks, S64 circuit
consumers, strides, nonfinite/impossible/empty cases, grouped losses, original
129-row/seven-round loss oracle, captured-dropout RNG behavior and actual retained
energy-ranking consumer gradients. No full-suite queue or standalone evaluator.

Verification also found and corrected prediction-only boundary views mutating
shared lazy parameter gradient flags; a prediction-first/supervision-later
consumer regression retains strict gradient checks.

Reports: Spark `runs/exp/head-circuit-verify-20261025/`,
`comparison-step-8720.json` and `comparison-step-8706.json`.
Sampled system memory headroom is not a native GPU allocation peak.

The isolated update from a copied checkpoint 9131 passed, then the deployed trainer
resumed the original production checkpoint 9131 and saved a finite live step 9132
at 17:14:46 UTC. Live loss was 2.996386244893074, gradient norm 9.370409032144087.
All production options, model configuration, ablation switches, selection phase and
LR schedule were retained. The service had zero restarts; the watchdog resumed after
the finite checkpoint proof.

Trainer SHA256:
`964f2c56a71f9e2ef4779f45f068430fe6cd61cfe6b31312332fff1544c594a5`.
Runtime source is `1da7b67f`; previous `202a4530` trainer and original checkpoint
are preserved for rollback. External working directory/cache settings and
80 GB / 27 GB memory cap/reserve remain unchanged. Deployment proof:
`runs/exp/head-circuit-verify-20261025/deployment/result.json`.

Physical microbatch limits and the eight-document cap are unchanged; increasing
them is explicitly deferred.

### Remaining GPU idle intervals

The existing warm Nsight captures confirm intermittent GPU work after these
optimizations. Intervals below merge overlapping kernel and memcpy activity,
clipped to the measured update; this is not summed kernel duration or SM occupancy.

| Candidate workload | Kernel/copy active fraction | No recorded kernel/copy running |
|---|---:|---:|
| Short 8720 | 64.27% | 18.882 s |
| Dense 8706 | 62.85% | 54.928 s |

Idle gaps of at least 1 ms account for most idle time, despite median individual
gaps near 4 microseconds. Recorded `clock_nanosleep` stacks resolve to
`std::thread::sleep` inside CubeCL's `custom_channel::Server::start`, not driver JIT.
The channel source fetches batches at 32 queued tasks, spins/yields, then sleeps
150 microseconds. Sleeping therefore does not establish that its queue is empty:
partial task batches or a producer still building work can also leave it waiting.

The sleep overlap does not prove that removing sleeps would recover all idle time.
Producer CPU instruction/context-switch samples were not captured. The next
execution bottleneck to investigate is task production/publication and partial-batch
waiting, not model parameter count or an unsupported claim of slow CUDA readbacks.
This analysis reused existing captures; no new profiling run interrupted training.
Evidence: `runs/exp/head-circuit-verify-20261025/islands/`.

## Burn 0.22.1 upgrade and scalar fusion repair, 25 October 2026

The upgrade uses Burn 0.22.1, CubeCL 0.11.1 and CubeK 0.3.1, retaining all seven local
vendor overrides and their patches. Upstream indexed-operation reference and
first-operation binding-limit fixes are included. The separate upstream held-input
change is not present in the published 0.22.1 fusion sources.

A small CUDA regression exposed an additional defect: fusion combined an empty
initializer with a scalar initializer and selected the empty iteration domain.
The kernel performed zero writes, leaving document-loss accumulators uninitialized.
Correct gradients did not establish correct forward losses.

The repair rejects that unrepresentable execution plan at run time and submits its
original operations through existing fallbacks. The same guard covers nested
elementwise execution in reduction/broadcast plans. Normal fusion remains enabled;
the loss formula, model, masks, precision and backward graph are unchanged.

The independent f64 loss is 6.091895800747971. These are the unchanged 129-row,
7-round oracle results with the exact production `burn.toml` (`max_blocks = 1`):

| Source | Process/cache | Observed loss | Absolute error |
|---|---|---:|---:|
| Upgraded, before repair | Fresh | 6.441755 | 0.349859 |
| Upgraded, before repair | Warm | 6.7704673 | 0.678571 |
| Repaired `0b3c3038` | Fresh | 6.091896 | 2.5638093515e-7 |
| Repaired `0b3c3038` | Warm | 6.091896 | 2.5638093515e-7 |

Maximum gradient error remained 1.2600792319e-9. No oracle graph or tolerance was
changed to obtain the passing result. The diagnostic tensor/launch logging was
removed before building the repaired candidate.

Root test binary SHA256:
`8221ef4bbd0174ab6d5100bf8ac823cc3dcca0f6c90ae93a1ddd6281fcad58a3`.
Evidence is under Spark
`runs/exp/burn0221-verify-20261025/{production-fusion,scalar-shape-fix}`.
Build output, CubeCL environments and CUDA driver caches are outside the repository,
under `/home/christos/dre-scratch`. External test working directories must carry the
production `burn.toml` as well as their cache-specific `cubecl.toml`; otherwise they
silently use different fusion search settings.

The repaired real microbatch has finite loss and gradients, with zero NaN/Inf in
the parameter diagnostics. Fused and unfused runs choose different fact-row layouts
(798 versus 790), but this was traced to one inverse-CDF sample in round 1, query 19:
the object-end token changes from 17 to 16. All 409 shared mentions have identical
structural provenance and entity-cap membership.

A post-decision reconstruction conditions on the actual preceding sampled fields
and reproduces both original choices. The identical uniform is 0.16047489643096924;
the token 16 cumulative probabilities are 0.1604749858379364 with fusion and
0.16047462821006775 without fusion. Their difference straddles the uniform. Host
f64 and sequential FP32 sums independently reproduce the respective GPU choices.
Maximum individual probability difference is 5.9604644775e-7; distribution L1
difference is 2.2423223656e-6. This explains the discrete downstream layout change
without changing sampling, precision, masks or model semantics. The reconstruction
is not a recording of the original sampler kernel, but its choices match the
retained original proposals in both executions.

The matched replay is numerical evidence only: CPU compilation overlapped one run,
so those timings are not a throughput comparison.

An isolated optimizer update from a copied step-9018 checkpoint passed with finite
loss 4.3195760846138 and gradient norm 12.179441947492657, writing step 9019.
Model configuration, all 23 compared policy fields and the saved token-LR endpoint
117268124 were unchanged. Native CUDA pool/reserved peak was 56,975,897,600 bytes;
this is allocator-reserved memory, not a measurement of live tensor storage.

The repaired trainer was deployed as an ordinary resume from the original production
step 9018, not from the trial output. Its first finite live update and normal step-9019
checkpoint were observed at 10:37:22 UTC on 25 October. The service remained active
with zero restarts; the watchdog resumed only after that proof. Production options,
model configuration, ablation switches, selection phase and LR schedule were retained.

Trainer SHA256:
`202a45303a41e2471c36ac282fe9475d68ae1e6537cb9b98a7b8dd6153352100`.
Runtime Rust source is `0b3c3038`; cleaned source and documentation snapshot is
`489cc8d7`. The prior `97369dfe` trainer remains beside it for rollback.
The service now uses `/home/christos/dre-scratch/burn0221-run` as its working directory
with the exact production `burn.toml`, external CubeCL environment storage and
CUDA driver cache. Absolute data/tokenizer/checkpoint paths were checked and the
same directory was exercised by the isolated update before switching the service.
Memory cap/reserve remain 80 GB / 27 GB. The reversible systemd override changes only
working directory and cache-environment settings.

Deployment evidence:
`runs/exp/burn0221-verify-20261025/deployment/result.json`.
`eval_modes` also built successfully, but no standalone evaluator or full validation
was run as part of this upgrade; its next ordinary validation remains scheduled.

## A5 throughput optimizations deployed, 25 October 2026

Production run `exp004-codpula-final-20261024` resumed at step 8912 as an ordinary resume with trainer
`97369dfe…` (commit `b84ab76c`), kernel environment `dre-aed-20261025`. The previous trainer `48b6ff31…` is kept
next to it as `executables/prod_train-48b6ff31`. Retained non-mixer changes include fused wavelet smoothing
with explicit backward; boundary-scorer option projections run as one row-wise GEMM
(`[roles·65,512]·[512,512]`) instead of a broadcast batched GEMM; the scheduler no longer prepares
supplied-pair readouts it never consumes and reuses round-invariant tensors. Model, checkpoint, policy hash
and objectives are unchanged.

Fixed-weight replays of three recorded batches (step-8703 weights, warm second repeat, same Nsight flags as
the baseline capture):

| Batch | Baseline s | New s | Speed-up | Kernel launches | Device-to-host copies | Max rel. loss/norm diff |
|---|---:|---:|---:|---:|---:|---:|
| 8705 (90 docs) | 132.575 | 113.420 | 1.17× | 605,093 → 522,602 | 718 → 517 | 3.1e-5 |
| 8706 (191 docs) | 215.145 | 171.011 | 1.26× | 979,491 → 877,797 | 1,276 → 901 | 7.2e-6 |
| 8720 (25 docs) | 67.479 | 62.955 | 1.07× | 188,089 → 163,881 | 199 → 145 | 1.1e-5 |

All replays had finite losses and gradient norms, with identical loader and physical plans. A copied-latest
resume completed two finite updates (8913, 8914); the first production update after deployment reproduced
its loss to 3.5e-6. Peak CUDA pool 79.65 GB of the 80 GB limit, so the allocation-retry path stays enabled.
Evidence: Spark `runs/exp/perf-verify-aed-20261025/report.md`.

**Not deployed:** the batched per-document learned-head losses (slice B). On CUDA, the full combination
produced NaN gradient norms on real batches, although each of its three parts alone matched the baseline on
the first microbatch. Cause not found; `runs/exp/bisect-20261024/bisect-report.md` has the bisection.
**Open defect in the deployed code:** a CUDA oracle test shows the per-document boundary-loss *value* can be
wrong and change between cold and warm runs (6.48 and 6.75 against an f64 value of 6.09), while its
gradients match f64. Logged boundary-loss values are therefore not reliable on CUDA.

## In-process allocation recovery, 24 October 2026 (not yet GPU-validated)

A5 now retries a splittable training allocation refusal before the optimizer in the same process.
The existing `allocation-recovery.json` format and document-limit halving are unchanged. A failed
attempt owns the complete logical batch's temporary forward tensors and gradient accumulator;
unwinding drops them all, including gradients from earlier successful physical microbatches.
Every retry starts from the original physical placement plus the latest journal limit, not the
previous split's reordered rows. Plans and per-microbatch seeds therefore match a fresh-process
replay at that limit, including repeated splits of unequal documents. It does not draw another
loader batch, update weights, touch AdamW, advance token counters or save a partial checkpoint.
The loader and diagnostic snapshots receive each new journal limit, including across already
prefetched batches, so a relocated checkpoint carries these limits without its old sidecar file.

Cleanup has three parts:

1. `Device::memory_cleanup()` on the autodiff device now also collects abandoned forward
   branches and their saved activations. Previously that collection happened after backward:
   dropping a forward that failed during a readback was not enough to free its saved tensors.
   Still-referenced branches and parameters remain valid; a graph currently running backward
   is skipped rather than locking it recursively.
2. Drain the fusion queue and check the device, then call CubeCL's error-returning
   `client.memory_cleanup()` across its streams. This waits for pending frees, releases unused
   pool pages and the unpinned metadata cache. It does not clear compiled kernels or fusion
   execution-plan caches.
3. Resolve and check all retained model parameter handles and synchronize again. Any error
   here is terminal (`fatal CUDA execution:`, exit 78), not another allocation retry on an
   uncertain device. A bare device synchronization is not a substitute for checking handles:
   the former deliberately does not report a failed buffer's deferred allocation error.

The panic hook allows unwinding only on the thread running the complete pre-optimizer attempt,
while the failed physical microbatch has more than one document. A host readback panic must
include the original allocation-refusal error; an opaque panic is never treated as OOM.
Allocation panics on other threads retain process replay and journal recording. Illegal
address, launch failure, assertion and every sticky device status listed by the CUDA backend
remain terminal. A singleton refusal after this process has split the batch exits 70 without
excluding the document: the supervisor retries the recorded smaller plan in a fresh process
before deciding whether the document is irreducible. A singleton refusal in that fresh process
retains the existing recorded exclusion policy. Optimizer or unattributed refusals are not
retried in process. An existing nonfinite retry's physical-plan identity remains enforced, so
an allocation replan cannot silently change that recorded retry.

Returned allocation errors now use this same split/fresh-process/exclusion policy; previously
they propagated as ordinary errors (exit 1, no journal entry). Unknown returned errors are
unchanged. The metrics event is `oom_recovery` with `action: split_logical_batch_in_process`;
`cuda_memory_before_attempt` and `cuda_memory_after_cleanup` contain CubeCL's four backing-memory
counters (null without CUDA), and normal step timing includes failed work and cleanup. These
are not total physical GPU usage. Retained float, integer and boolean module tensors are all checked.

### Why allocation refusals do not require a new CUDA process

The checked dependency versions are `cubecl-cuda`/`cubecl-server` 0.11.0 and `burn-fusion` 0.22.0:

- Vendored `cubecl-cuda/src/compute/storage/gpu.rs::alloc` rejects the budget before obtaining
  storage or calling the driver. A driver OOM also returns `IoError::OutOfMemory` and rolls
  back its byte reservation. Neither marks the context poisoned; `compute/events.rs` lists
  execution faults separately.
- `cubecl-server::stream::ExecuteScope` records failure on the outputs that were not written
  and skips dependent launches. Its failure store explicitly has no independent device-wide
  allocation-error state. The diagnostic about buffers still holding a failure describes
  those live buffers, not a poisoned server. Pool reclamation/rebinding clears their failure
  references; unallocated-buffer records hold only weak references.
- `burn-fusion` consumes failed/skipped operations, restores its operation lists, resets
  relative execution metadata and releases last-use local handles even when an operation did
  not run (`stream/queue/execution.rs`, `stream/execution/ordering.rs`, `FusionRuntime::free_handle`).
  It does not leave the failed block queued to run against old tensors on the retry.

These are source-code findings, not a completed CUDA recovery experiment. GPU validation must
still establish that actual A5 forward/backward refusals release their working set and that the
subsequent update is finite and equivalent to a fresh run with the same smaller plan.

### Comparison with predictive planning

Before execution, documents, padded tokens, source-query counts and model dimensions can
estimate encoder and three-call source-query storage. They do not determine the decoded
mention union, same-entity linking work or the eventual pair bank. After linking, for document
entity counts `E_d`, the exact ordered-pair count of a source row is
`P_r = sum_d E_d * (E_d - 1)`. A pair group's padded work is its row count times
`pair_axis_bucket(max_r P_r)`, and seven retained relation calls scale with that work and the
source/label/circuit dimensions. A useful peak estimator would also need calibrated saved
activation, backward-temporary and pool-overhead terms, not just the largest allocation.

A5 already groups rows to limit pair-axis padding. Merely making those groups smaller does
not release their saved graphs: their losses are added into one `JointObjective` and backward
runs afterwards. Separate group backwards cannot reuse the shared encoded source/cache:
Burn intentionally has no `retain_graph`, and a second backward through consumed ancestry
is rejected. A complete lower-memory version therefore needs replayed encoder/source
forwards per group, or an explicit gradient transfer through independently rebuilt source
graphs, preserving dropout, bank decisions, per-document reductions and encoder gradients.
That is a larger compute/semantic change than recovering the existing failed batch. No
uncalibrated predictive byte limit or partial group-backward implementation was added.

### Observed restart cost and expected effect

CPU-only reads of `exp004-a5b-20261023-r2/metrics.jsonl` found 9 `start` events and 17 completed
step records for only 8 distinct optimizer step numbers (8729–8736). The log spans 2,579.990
seconds; the distinct updates contain 63,826 tokens, or **24.739 tokens/s** over that span.
Repeated completed updates alone consumed **953.230 seconds**. The eight matching recent
journal entries are all batch splits (limits 2–16 documents); there are no document exclusions.

For allocation refusals that pass cleanup and retained-parameter checks, the intended process
restart count is zero: only the interrupted logical batch is recomputed, rather than restarting
the runtime and replaying every uncheckpointed update. This should remove both cold-kernel
startup and checkpoint replay from that failure pattern. The failed attempt, whole-batch
recomputation, smaller-plan execution and pool refill still cost time. No new throughput or
restart-reduction measurement is claimed.

### CPU coverage and verification

New isolated CPU tests inject forward/readback, backward and gradient-accumulation refusals,
plus returned allocation errors, with a real ndarray autodiff/AdamW model and the real physical
planner. They exercise `8 -> 4 -> 2` replanning, dropping all failed-attempt gradients, journal
persistence, unchanged checkpoint/AdamW state until success, exactly one update and preservation
of a separate live backward branch. Unequal-document tests compare repeated-split plans and
seeds with fresh-process builds; loader tests preserve the embedded journal across prefetch
and restore. Opaque panics, mixed OOM/illegal-address messages, other-thread allocation panics
and singleton refusals retain their required stop/replay behavior. A vendor regression checks
actual saved-step/checkpoint destruction, retained live branches and non-recursive cleanup.
The following CPU checks passed on 24 October 2026, run one at a time with
`CARGO_TARGET_DIR=/home/heefoo/Documents/code/dre-perf2/target`,
`CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_PROFILE_TEST_DEBUG=0` and `CARGO_BUILD_JOBS=8`:

```text
cargo test -p burn-autodiff --lib
cargo test --lib train::production_recovery::
cargo test --lib train::production_loop::
cargo test --bin prod_train
cargo test --lib a5_
```

| Command selection | Parent-suite result |
|---|---|
| `-p burn-autodiff --lib` | 5 passed, 0 failed |
| `--lib train::production_recovery::` | 15 passed, 0 failed |
| `--lib train::production_loop::` | 104 passed, 0 failed, 5 ignored; 560.65 s |
| `--bin prod_train` | 8 passed, 0 failed, 1 ignored |
| `--lib a5_` | 32 passed, 0 failed; 418.39 s |

The recovery suite initially exposed an invalid loader test fixture (empty KLUE annotations
produce no eligible candidates); changing that fixture to the supported empty Re-DocRED
phase-2 case fixed it, and the complete recovery suite passed afterwards. The supervisor
suite intentionally runs a failing `supervisor_signal_fixture` child to test panic handling;
its parent suite passed. Ndarray deprecation and dead-code warnings remain. These are CPU
control-flow/numerical checks, not CUDA allocation-recovery or throughput measurements.

No GPU or production service action was taken.

## Audit fixes deployed as `exp004-a4h-20261022`, 22 October 2026

Commit `a5ad4e4a`, binary `a3dcca87…`, started from a copy of `exp004-a4g-20261022` at step 7374 (86,564,364
tokens consumed; endpoint 112,222,821 unchanged; kernel environment `dre-a4g-20261022` reused). Changes, each
reviewed separately:

- A non-finite objective now follows the non-finite-gradient policy (pending record with `quantity: objective`,
  one in-process retry, pre-step checkpoint, exit 78, fresh-process retry by the watchdog, then exclusion).
- Energy reranking draws each (row, document) from its own stream, so validation's batched final row picks the
  same candidates as single-document extraction. Validation and `eval_modes` numbers from a4h on are not
  directly comparable with earlier runs' (same procedure, different candidate draws).
- Rows with zero joint-circuit mass keep their previous distributions in refinement and boundary candidates,
  and produce no fact row (counted as `zero_mass_relation`) instead of NaN. Valid rows are bit-identical.
- The watchdog now runs from pinned copies in `runs/prod/bin/` (installed 22 October 17:37 local time).

Validations on a4g before the switch (proposed F1): 0.1545 at 7050, 0.1522 at 7200, **0.1747 at 7350**.

## Fused Select/Gather/Cat read wrong elements; fix deployed, 22 October 2026

**Defect (vendored `burn-cubecl-fusion`, `engine/codegen/kernel.rs`).** In a fused elementwise block, the
vector width is chosen from the other operands; indexed operands (Gather, Select, Cat) are excluded from that
choice. When an indexed operand has extent 1 on the vector axis (for example a `[N,1]` source, or `[B,1]`
indices) and the block width is 4, lanes 1–3 still stepped by that axis's stride. They read the next rows or
elements past the tensor, with no bounds check, so the result depended on neighbouring data and stale pool
memory. The fix gives such a singleton axis a lane step of 0. A second, separate defect: a matmul with an empty
shared dimension (`[M,0]@[0,N]`) returned its output buffer unwritten instead of zeros
(`burn-cubecl/src/kernel/matmul/base.rs`; the fused matmul now falls back to it for empty dimensions).

**Evidence** (`runs/prod/diagnosis/nan-repro/`, Spark):

- CUDA regressions in `src/train/production_diagnosis.rs` fail on main's vendored code and pass with the fix:
  singleton-index Gather, singleton-source Gather, singleton-source Select (unpatched output
  `[12,23,NaN,NaN]` instead of `[12,22,32,42]`), Cat, zero-K matmul (15 NaN). Two controls pass on both.
- Exact replays of failed batches (unpatched, 1 GiB NaN pool poison, launch logger): 6605 ran 29 affected fused
  Selects and 6270 microbatch 1 ran 8, in `BoundaryPairScorer::score_rows` (`boundary_pair.rs:547-583`, source
  `[scored_roles×65,1]`) and the role selects in `learned_output.rs:306-314` (source `[2×roles,1]`).
  All four replays (unpatched and patched) were finite; the fix changed 6270's loss from 4.7009 to 4.7794 and
  its gradient norm from 32.95 to 39.64.
- `fused_select_logged_production_shapes_match_host_cuda` uses exactly the five logged source shapes: unpatched,
  141,354 of 188,472 values were wrong (all five shapes); patched, all matched the host reference exactly.

So both replayed failed batches used wrong values in their boundary-candidate features and role probabilities;
how many other steps hit these blocks was not measured. The NaN stops were not
reproduced in a replay, so the link to them is inferred (the unpatched kernel produces NaN when the extra reads
reach stale memory); the next stops, or their absence, will tell. A CPU (ndarray) reference replay was not
possible: the custom attention op has no CPU implementation.

**Deployment.** `runs/prod/exp004-a4g-20261022` from a copy of r4's step-6920 checkpoint (82,898,948 tokens
consumed; endpoint 112,222,821 unchanged), binary `be3aa8d7…` (both fixes, batched coupling loss, non-finite
batch exclusion), fresh kernel environment `dre-a4g-20261022` so no kernel or tuning result from the old code is
reused. Validations before the fix: proposed F1 0.1443 at 6750, **0.1490 at 6900**.

**First results.** 133 updates (6921–7053) with no non-finite gradient attempt and no gradient spike; before the
fix there were 17 non-finite attempts in 1,061 updates. At that old rate, 133 clean updates would happen by
chance about 12% of the time, so this supports the fix but does not yet settle it. Proposed F1 **0.1545 at 7050**.
The exclusion path has not yet fired in production.

## Automatic resume watchdog, 22 October 2026

`python3 scripts/prod_autoresume.py install` copies the watchdog and `prod_service.py` from the checkout into
`runs/prod/bin/` as read-only files and records their SHA-256 hashes and repository root in `manifest.json`
beside them. The user timer `dre-prod-autoresume.timer` runs that pinned watchdog every two minutes, and the
watchdog calls the pinned service script. Both receive the repository root explicitly; when run by hand without
`--repo-root`, pinned copies read the root from their manifest. Moving them out of `scripts/` does not change
config, binary or output paths. Normal `remote.sh` syncs exclude `runs/` and do not replace the installed recovery
scripts; upgrade them explicitly by rerunning `install` from the reviewed checkout. An interrupted install's
read-only temporary files are replaced by the next installation.
Installation starts the timer for this boot only and never enables it at startup: after a reboot it stays off until
`install` is run again. Lingering is enabled, so it keeps running without a login.
It reads the installed `dre-prod-training.service` to find the current run and acts only when that unit has
**failed** (a deliberate `systemctl stop` leaves it inactive and is never undone):

- **Failed with a pending non-finite objective or gradient record** (the trainer's exit 78; the exit status itself
  is not checked): starts `<run>-rN` from a read-only copy of `latest`
  with the record moved to `autoresume-provenance.json`, same binary, options, kernel environment and token
  endpoint, so the failed batch is retried once in a fresh process (the manual procedure used for 6270–6468).
- **Same batch fails again after such a retry:** starts the next run with a recorded
  `excluded_nonfinite_batches` entry in the copied `resume.json`; its manifest checksum is updated and
  provenance records the exclusion. The trainer consumes that exact logical batch without a forward pass,
  backward pass, weight change or AdamW update, then logs `nonfinite_batch_excluded` with its step, hash and
  nonpadding tokens. The loader advances normally, the logical step advances, and those tokens count as
  consumed: later batches and step-indexed seeds, the LR schedule and the fixed token endpoint stay on
  the original timeline instead of adding replacement data or extending training.
  Trainers built before this change refuse the unknown resume field, so the watchdog first checks that the
  run's `prod_train` contains the field name; if it does not, it pauses as before.
- **An already excluded batch hash fails again:** pauses instead of creating an exclusion loop.
  A drawn batch whose hash differs from the recorded exclusion at that step is a trainer error (exit 78),
  never a silent skip.
- **Creating the new run fails** (copy, install or start): pauses with the error in the pause file, so a partly
  created `<run>-rN` is left for a person rather than failing every two minutes.
- **Failed without a pending record** (systemd's own three restarts in ten minutes are used up): resets and
  restarts the same run from its latest checkpoint.
- **Post-failure gradient diagnostics still running 3 minutes after retry exhaustion:** kills the trainer
  (they hung on out-of-memory re-splits at 6468), but only if the exhaustion event is newer than this process's
  start reported by systemd. An old event cannot kill a replacement process while it loads the same run.
  The failure record, pre-step checkpoint and exact plans are written before those diagnostics, so nothing
  needed for the retry is lost; the next check then resumes.
- At most eight new runs (including exclusion runs) or restarts per 24 hours, then it pauses.

Every action is appended to `runs/prod/autoresume.jsonl`. Pausing: `touch runs/prod/AUTORESUME_PAUSED`
(delete the file to re-enable; the watchdog also creates it when it gives up and writes the reason in it).
CPU regressions in `tests/test_prod_autoresume.py` mock service/systemd calls and use temporary checkouts to check
fresh-process objective/gradient retry, repeated-batch exclusion with a valid copied manifest and unchanged token
endpoint, exclusion-loop pause, creation-failure pause, the daily rate limit, process-start checks and pinned scripts
surviving checkout edits. These dry runs do not modify the production service.

### GPU jobs and CPU tests

Full-size tuning (`prod_tune.py`), phase-2 batching trials and `nan_repro.py run` require the production unit to be
inactive and no process named `prod_train` to be running. This includes the pinned trainer at
`runs/prod/<run>/executables/prod_train`, not just `target/release/prod_train`. They also refuse other repository
GPU executables launched from `target/release/`, including test binaries, evaluation and extraction.
Full-model NaN replays still require `--gpu-window-open`; the small `nan_repro.py regression` commands keep
their explicit-window rule. `cuda_gates.sh` checks these conditions on the remote host before running Cargo;
the workstation's local training unit and processes do not decide whether a Spark gate can run.
`tests/test_prod_gpu_guards.py` exercises the Python checks with mocked processes and shell checks with stub
commands in temporary directories; none of those tests uses CUDA or contacts the GPU host.

The CUDA tests in `dre-gpu-check` are ignored by plain `cargo test`; its Flex CPU test remains enabled.
Running a GPU test deliberately requires both `DRE_TEST_GPU=1` and `--ignored`, with the `cuda` feature on the
Spark. `cuda_gates.sh` supplies the opt-in and `--ignored` for its `dre-gpu-check` gates, after the stopped checks.

## Stop at 6468 on the unbatched binary, 21 October 2026

The rollback run `exp004-a4e-20261021` (binary `83116fa3…`) validated at 6450 (proposed F1 **0.1421**), then
stopped at **6468** (batch `bf6c7753…`, NaN on both attempts) after 109 updates. So the batched coupling loss is
not the only cause; the stop rate was 3 in ~125 updates batched vs 1 in 109 unbatched, too few to tell apart.
Its post-failure gradient diagnostics kept hitting out-of-memory and re-splitting, ignored SIGTERM for ~10
minutes, and were killed; a copy of its step-6468 checkpoint (taken before the stop) seeds
`runs/prod/exp004-a4f-20261021`, same binary and options. The batch retried finitely (norm 658, clipped).

## Repeated NaN stops on the batched-coupling binary; rollback, 21 October 2026

After the 6270 resume, the batched-coupling binary (`35cd4860…`) stopped again at **6327** (batch `dac62504…`,
52 short documents, 2 microbatches) and **6359** (`8c76e8b0…` plan, 28 documents): three exit-78 stops in about
125 updates. The previous A4 binary (`83116fa3…`, per-document coupling loss) trained 6074–6232 (158 updates)
without a stop. Exact-plan replays of all three failed batches, with production paused, were finite (losses
23.40, 8.69, 9.20; 0 NaN elements). The 6327 batch was retried in a fresh process and trained (norm 20.30).

Production now runs `runs/prod/exp004-a4e-20261021` from step 6359 on the previous binary `83116fa3…`, to test
whether the batched coupling loss raises the stop rate (v2 also had such stops, so it is unlikely to be the
only cause). It is ~1.4× slower per update. Pending records are kept in each run's provenance file.

## Stop at 6270 and resume, 21 October 2026

`exp004-a4b-20261021` exited 78 at 15:27 CEST: batch `10e199d6…` produced NaN gradients on both attempts
(26,391,095 NaN elements; 326 of 396 bad tensors in `encoder.backbone`), and the component diagnosis then
ran out of memory at the pointer component. This is the fourth such stop on this lineage (v2: 5527, 5700,
5726). An isolated replay of the same batch on the idle GPU (`runs/prod/diagnosis/a4b-6270`) was finite for
every component and the total (norm 64.45), but under a different 3-microbatch split (plan `ae7d481c…`
vs the failed attempt's `e872bcbc…`), so it is not an exact reproduction; the cause is unknown.

Production continues as `runs/prod/exp004-a4c-20261021` from a copy of the step-6270 checkpoint with the
pending record moved to `a4c-provenance.json` (agent decision under the user's instruction to work
autonomously). The batch was retried once and trained finitely (norm 64.07, no retry). Same trainer
(`35cd4860…`), options and endpoint; 34,561,417 tokens remain.

**Source trace (same day).** The failed attempt's recorded plan put four documents (rows 3, 2, 0, 1; 1,792 tokens,
1,024 queries per row) in microbatch 0 and document 4 alone in microbatch 1. The component replay gained a
`DRE_DIAG_PLANS` override that executes recorded `physical_plans` verbatim. With production paused, the exact
replay (plan identity `e872bcbc…`, identical to the failed attempt; same weights, documents, seeds) was
**finite**: 0 NaN elements, loss 23.40. So the failure is **not reproduced** from data, grouping and seeds alone.
Both in-process attempts failed, while fresh processes (the resumed run and the isolated replay) trained the same
batch finitely; dependence on long-running process state (allocator placement, uninitialized or stale memory, a
race) is the leading hypothesis, not a finding. The v2 failure at 5726 had an unrelated batch shape (197 short
documents, 4 microbatches). Nearly every parameter was non-finite, so the backward pass, not one module, carried
the NaN. The kernel is not identified.

## EXP-004-A4 continuation with batched coupling loss, 21 October 2026

**Current status:** `runs/prod/exp004-a4b-20261021` is training from step 6232 of `exp004-a4-20261021`
(copy `source/latest-6232`, hash-verified, read-only), started about 14:50 UTC. Trainer SHA-256
`35cd486015455a67346822096b7417ea47a45e2f1d3de888c1e29f5be0966b82`; CubeCL environment `dre-a4-trial-20261021`;
`checkpoint_minutes` 5 (was 1; user approved: ~3 s per save, ~2.6% of training time at one-minute saves).
34,867,680 tokens remain to the unchanged endpoint 112,222,821.

**Why:** A4 updates were 1.5× (light batches) to 3.6× (4-microbatch batches) slower than A3, and the gap grew
with documents per batch. The coupling loss built a separate small graph for every refinement call ×
document (about 20 operations per field, uploads and a forward/backward chain each), multiplying kernel
launches. It is now one batched graph per call over all documents, with each document's groups weighted
`1/groups` so the loss value is unchanged.

**Replay of production steps 6074–6093 (same batches, same kernel cache):** losses equal to 4–5 digits;
after three warmup updates (new kernel shapes), steps 6077–6093 took 691 s instead of 966 s (**1.40×**);
4–5-microbatch updates 90–103 s → 48–68 s. Evidence: `runs/exp/a4-coupling-speed-20261021/trial`.

## EXP-004-A4 deployment, 21 October 2026

**Current status:** `runs/prod/exp004-a4-20261021` is training since 09:05:40 UTC, from a v4 import
of A3 step 6073 (`runs/exp/a4-deploy-20261021/import-v4`, source copy `source-v3-6073`, hash-verified,
read-only). Policy `learned_output_heads_v4` (joint annotation circuit, `docs/references/joint_circuit.md`).
Trainer SHA-256 `83116fa38cb35601f375df14b8fc4e7e883b37ef0df89f08e8e0f3656809cdd2`; CubeCL environment
`dre-a4-trial-20261021` (reuses the trial's compiled kernels); options identical to A3 except output and
`experiment_start` (36,150,069 tokens remaining to the unchanged endpoint 112,222,821; LR curve continues).

**Safety trial** (`runs/exp/a4-deploy-20261021/trial`, 20 updates, discarded): all updates finite, no retries;
coupling loss within ±0.02 (the circuit starts close to the product distribution); native validation proposed
F1 0.1010 (different checkpoint from A3's 0.0839 at 6000, not a quality result); CUDA pool peak 73.9 GB (A3:
78.9 GB). Seconds per update: median ~68 s, mean ~121 s, against A3's ~30 s. The slow updates were scattered,
consistent with first-time kernel compilation in the fresh environment, so steady-state cost is still to be
measured in production.

**A3 at the switch:** the A3 run trained 6000–6073 after the 6000 validation (proposed F1 0.0839) and was stopped
cleanly; it is resumable from its `latest`.

**Step-6150 native validation (first A4 production validation, 77 updates after the switch):** proposed
strict F1 **0.1050** (TP 80, FP 35, FN 1,329; precision 0.70, recall 0.057). False negatives: 849 span
never decoded, 277 never paired, 203 wrong relation or rejected; span recall 1,275/3,299, pair coverage
520/1,340. A3 for reference: 0.0773 at 5850 (TP 58), 0.0839 at 6000 (TP 63). Single 216-document
validation, not matched for training length; one point, not yet a trend.

**Steady-state cost:** last 60 updates median 60.9 s and 114 tok/s overall, against A3's last 60 at 33.1 s and
172 tok/s: about 1.5× slower per token. At this rate the remaining ~36 M tokens take roughly 88 hours of
updates (A3: ~58 hours), plus validations (~20 minutes each).

## EXP-004-A3 deployment, 20 October 2026

**Current status (21 October, 05:00 UTC):** `runs/prod/exp004-a3-20261020` is training,
resumed at 04:10:52 UTC from step 5825 after the crash below, with 0 restarts since. Policy is
`learned_output_heads_v3` (retained answers, outcome-trained remasking, eight live calls).
Trainer SHA-256 `99b37bdd306bd2870d8c68c70a8c2d53441a0d44b9a333d85e52571f20c39170` since step 5825
(launch binary `e6053925…` kept beside it); history in the run's `a3-provenance.json`.
CubeCL environment `dre-prod-a3-20261021`; serial validation; options otherwise identical to the
v2 continuation. The endpoint stays 112,222,821 tokens: 38,951,962 remained at 5726. LR continues
the existing token curve (1.9714e-4 at 5726). Steps are ~8,100 tokens at ~260–280 tok/s (~30 s).

**Step-5850 native validation:** proposed strict F1 **0.0773** (TP 58, FP 33, FN 1,351; precision
0.64, recall 0.043). False negatives: 937 gold span never decoded, 256 both spans decoded but never
paired by a query, 158 pair selected but wrong relation or rejected. Span recall 1,144/3,299; pair
coverage 437/1,340. For comparison, not matched conditions: replay at 5829 0.0828, v2 reconstructed
5700 0.0675. Read-only copy for later analysis: `runs/exp/codpula-diagnostic-5850/bundle`.

**Crash at step 5826 and fix.** The first launch (22:56:45 UTC, 20 October) trained 5727–5825 with
finite updates, then the joint objective was NaN on microbatch 3 of update 5826 (batch `716f270a…`)
on every attempt; systemd stopped after four restarts. Localization on a copied checkpoint
(`runs/exp/a3-nan-5826`) found non-finite provided-entity features from mention pooling, while the
encoder output was finite. The partial pooling tile's mask was assembled on the device by
concatenating the uploaded mask with a computed dummy mask; on CUDA this gave non-finite rows for
some buffer placements, and building the tiles on the host was finite in every placement tested.
The exact mechanism was not identified. Replaying 5826–5829 with host-built tiles gave four finite
updates (no retries) and proposed F1 0.0828. The heartbeat monitor missed this crash because every
poll failed on a quoting error; that is fixed and verified.

The v2 continuation below stopped itself at 5726 (exit 78): batch `dd5f93a7…` gave NaN gradients
(25,891,007 non-finite elements across the 464 checked parameter tensors, concentrated in the
encoder embedding, stream initialization and backbone) on both its attempt and retry, with finite
losses; its component diagnosis then ran out of CUDA memory (960,495,616-byte allocation). Its cause
is not established and is not shown to share the mention-pooling fix.
Evidence: `runs/prod/exp004-heads-ptx-repair-20261020/diagnosis/gradient-nonfinite-5726-*`.

Deployment steps (Spark `runs/exp/a3-deploy-20261020`): read-only hash-verified copy
`source-v2-5726`; `prod_train --import-v2` into `import-v3` (475 Adam parameter states
kept, 11 retired). The v2 pending failure record moved to `refinement_import.json` (approved by
the user on 21 October); cumulative counters (6 retries/8 failures) are kept. The first CUDA trial exposed an
integer-dtype mismatch in on-device span coherence (I64 raw bounds against backend index
tensors); fixed by building the bounds with the shared index dtype, with CPU and Spark CUDA
regressions `exp004_coherent_choices_accept_complete_argmax_spans_*`. Trial `trial2`
then completed5 finite updates: its first update recomputed `dd5f93a7…` with gradient norm
15.31 and no retry; later norms16.6–38.7; 150–203 tok/s after startup. Its end-of-trial native
validation gave proposed F1 0.0622 (v2 reconstructed5700: 0.0675) — after five
updates with a freshly initialized decider, not a quality result.

## Previous EXP-004 continuation (v2), approved19 October 2026

**Status,20 October (superseded):** the repaired continuation launched at18:51:40UTC
in `runs/prod/exp004-heads-ptx-repair-20261020`, from verified5702. The previous
gradient-repair run stopped at native5700 with `CUDA_ERROR_INVALID_PTX`;
its original latest5697 and all run artifacts remain unchanged. The saved-data
reconstruction is not identical to the original unsaved5700 weights.

The captured native rejection is now reproduced and repaired: an actual fused
entry used47,192 bytes of kernel parameters, above CUDA's32,764-byte limit.
Compiler and host now share a per-kernel budget decision and use the existing
device metadata buffer only when by-value metadata would exceed the limit.
Fusion, all records, the native policy, eight rounds, serial document execution,
eval150 and checked-side-off remain unchanged. A separate independently
reproduced packed-FP32 SUM error is corrected through LLVM's scalar-FP32
code-generation option.

The repaired original failing record passed with identical6,806 queries and
6,895,041 duplicate readouts. Full native216 then passed in1,492.97 seconds,
with all216 cohort occurrences completed in original order in **each** mode:
proposed TP50/FP22/FN1359, F1**0.067521944632**; provided TP552/FP468/FN857,
F1**0.454508027995**. This is reconstruction-checkpoint validation, not the
original5700 quality result.
PTX/JIT evidence, source fixes and guarded commands are in
`docs/benchmarks/exp004.md` and Spark `runs/exp/ptx-repair-5700`.

Updates5701 and5702 then completed with finite saved model/Adam and finite
gradients, including a separate-process restore before5702. Raw pre-clip norms
were24.1537787788 and11.1943413472; reconstructed5700's finite1106.983909
spike remains captured and unexplained, not stability evidence.
The handoff checkpoint is
`runs/exp/ptx-repair-5700/metadata-abi-resume5702/capture-trial/latest`:
73,079,377 consumed tokens,39,143,444 remaining to the unchanged112,222,821
endpoint; next head/encoder rates0.00019744248422419984/
0.000009872124211209992. Counters remain six gradient failures/five retries,
pending null. The frozen final trainer is
`4a4caf87d610a28f4d0b68ed9fe244934a7f7e4074a93b3a84c4ea2944fdc847`.
The production service uses that frozen executable, a fresh CubeCL environment,
serial validation and the unchanged token learning-rate curve. Its
`CUBECL_PTX_FAILURE_DIR` saves rejected modules and JIT diagnostics under the new
run's `ptx-failures/` directory. All seven source files, the executable and the
allocation journal were hash-verified before launch; the journal contains22
batch recoveries and zero excluded documents. `repair-provenance.json` records
the source hashes, full-validation result and continuation budget.

Post-launch observation reached saved step5713 with no service restart. The
first five minutes had no completed update; a permitted stack capture located
startup work inside CUDA driver PTX compilation/loading, not data loading.
The following ten-minute window completed nine updates, with173.85tok/s
reported update throughput and118.16tok/s wall throughput. CUDA backing peak
was47,076,198,912bytes. `latest` was saved at5713; no production validation had
yet completed in this continuation. The next scheduled validation is5850.
This demonstrates active continuation, not long-run stability.


The earlier run `runs/prod/exp004-heads-20261019` launched at**08:50:31UTC on
19 October2026**, through `experiment_start` from the read-only, hash-verified
step5250 copy at `runs/exp/exp004-20261018/source`. The previous `exp004-20261019` run was stopped by
the user at5251 before its first validation; it is not resumed or modified.
The earlier `exp004-20261018` stopped record is also retained.

**20 October continuation:** `runs/prod/exp004-heads-gradient-repair-20261020`
launched at05:55:32UTC from the verified5531 checkpoint. The former run stopped
after both attempts at5527 produced non-finite gradients; its files remain
unchanged. Two independently reproduced backend defects are repaired:
overflowing reciprocal intermediates in logarithm backward, and colliding
fusion export slots. Neither is proven to explain the original production5527
failure, which clean-process old-code replay did not reproduce.

Trainer`7842d8c6692b569cf90b4b212e17676e1172d3193e5975be961cd7426b7b8b90`
retains debug assertions, dense attention masks, all objectives and the original
token learning-rate curve. Remaining budget is40,523,194 tokens:
112,222,821 original schedule endpoint minus71,699,627 consumed tokens.
Validation remains every150 updates with one document worker; checked-side
evaluation remains off. CUDA illegal-address/poison stops without automatic
replay. The existing single non-finite-gradient retry remains, with component
diagnosis after a second failure. Pending data clears only after optimizer
completion. The source copy is hash-verified and read-only; launch evidence is
`repair-provenance.json` in the new run directory. Verification below includes
five finite updates and a separate-process restore, not a long-run stability
guarantee. The original5439 CUDA failure and immutable5438 are also preserved.

The first300-second service observation completed two production updates,
5532–5533, and saved both checkpoints with no service restart. The last update
took88.56s for7,711 tokens(87.07tok/s); the startup-inclusive observation measured
52.56tok/s. Neither is a warmed long-run throughput estimate. CUDA backing peak
was48,593,697,792bytes. No new validation completed during that observation;
the next scheduled validation remains5550. Evidence: `first_hour_report.json`
in the new run directory(the filename is historical; this observation was5minutes).


### Verification after gradient repair

The repaired continuation remained active with zero service restarts. Native
validation at5550 completed in1,231.92s and wrote `best/` at step5550.
Proposed strict F1 was0.0492813 (TP36/FP16/FN1373); supplied-entity F1 was
0.4584. There were1,183 emitted positive slots, of which1,131 were on unknown
or unmapped pairs; those remain unscored rather than false positives. This is
early training output, not a final quality result. At step5552 the trainer was
active with no retry on that update; the checkpoint source remains5531.
GPU memory observed was approximately50,443MiB. Per-round details are not
available in the current eval record.
Full serial native216 qualification completed successfully in
1,465.371s. First production5300 validation and all`best/` hashes were verified
at15:00:48UTC: proposed F1=0 (TP0/FP0/FN1,409), supplied F1=0.463366
(585/531/824). This is not a quality improvement:16 proposed positive outputs
were emitted, all on unscored unknown/unmapped pairs. They are never invented
false positives.

Earlier attempts failed on different provided documents: relation probability
1.0684011, a CUDA illegal address and object-end entropy`-Inf`. All captures and
the original5298 state remain preserved. Cold one-document passes alone had
not established full-history correctness.

The zero/one-hot/empty-input and inactive-value CPU checks passed, but CPU passes
and cold GPU probes did not reproduce the full-history failure. Actual
compute-sanitizer then found2,241 invalid Flash-attention byte-mask reads. Relay
now supplies dense full`[D,8,16,T+16]` mask storage instead of a zero-stride
broadcast view. A focused production CUDA regression passed under actual
memcheck with0 errors, including output and all input-gradient comparisons.
The debug-assertions gate passed11 cases and exact-entropy gate12/12.
The requested Fact/checked-option gates passed9 cases:6 new distinct cases and3
affected regressions.
The interval-only guard passed one further case; eval150 was applied through the
tested narrow transition. The training-layout/debug-index gate passed15 cases.
The fatal-CUDA stop gate passed9 further selected cases:four new Rust parents,
two service tests and three affected regressions. Complete exercised CPU evidence
is295 distinct cases (271 Rust/24 Python),330 successful executions.
Twelve distinct CUDA cases passed in16 executions, including exact one-hot
features through the actual root Fact path and Remask controller gradients.

The corrected mask executable's ordinary full native216 attempt still failed
after450.721s on provided Dutch SREDFM`4570897`: object-end token entropy was
`-Inf`, despite the actual captured probability row being finite exact one-hot
with FP64 CPU entropy0. Every other Fact input group was finite. This distinct
fusion symptom is recorded in the precision reference. The released correction
uses selected entropy terms and exact observed feature constants, not probability
clamping. Its CUDA build passed32.069s (`c4ca52e8…` trainer/`8705baf4…` evaluator).
All previous failed artifacts remain preserved. The successful full serial
native216 qualification is recorded separately from production validation.
Actual execution is recorded; one-worker mode runs inline on the caller thread.
Invalid-probability outputs preserve the exact current native state and exit78
without clamping or automatic replay. Details and evidence are in
[`exp004.md`](exp004.md).

After a captured non-finite combined backward and a finite exact-loss replay,
the same run resumed from its strict native5254 checkpoint at**09:30:23UTC**.
The only changed option is the explicitly recorded
`retry_nonfinite_gradient_once:true`: discard first non-finite gradients without
touching model/Adam, recompute the same batch once with identical plans/seeds,
apply only finite gradients, and stop on a second failure. Pending retry identity,
plan fingerprint and cumulative native/validation counts are durable. No model,
objective, LR, data or allocation option changed. That continuation's trainer SHA-256:
`94f2f3083940086e8e0056a551331e1916beda6d41c94266e398f26cccde8921`;
continued options:
`fb4d29cffea0a6258c7ff997254d80604b807e79d4d4562b947776244b9d2bd5`.
The recovery's ten targeted CPU case executions and guarded three-binary CUDA
build passed; its complete evidence and retained initial records are in
[`exp004.md`](exp004.md).

At the first-hour observation(09:50:50UTC), the continued service was active at
5275 with no restart since continuation. It had recovered one actual GPU
non-finite attempt by recomputing5268 once; the finite update's norm was33.086645.
Counters were1 retry/1 failure. Recent20-update throughput was175.749759tok/s;
full elapsed-run throughput was55.988962tok/s including diagnostics/stopped time,
and the resumed segment measured137.945502tok/s including startup/recovery.
Recorded CUDA backing peak was55,069,858,816bytes. Exact timing bases and captures
are retained in the experiment's `one-hour.json` and `first-hour-recovery.json`.

For the saved5527 failure, the opt-in `production_component_gradient_replay`
test also accepts reports beneath `runs/exp/gradient-repair-5527`. It checks the
pending batch hash and physical-plan/seed digest before backward, records actual
non-finite gradient elements, and supports `DRE_DIAG_CPU_NORMS=1` for host-FP64
norms of the original FP32 elements. `DRE_DIAG_CPU=1` selects the CPU backend.
The separate ignored `production_bundle_finiteness` test reads every saved
FP32 model/Adam tensor without constructing a GPU graph.

An isolated `DRE_DIAG_UPDATE=1` replay requires the complete objective and the
bundle's own loader. It rejects any non-finite loss, norm or raw gradient before
AdamW, uses the recorded encoder/head learning-rate groups, and clears a pending
batch only after its successful update. Failure/retry counters are retained.
Each saved result is inspected again for finite model/Adam tensors. These tests
do not start the production service or modify the source bundle.
Finite norms above100 preserve a pre-update spike copy but still run the normal
clipped update. The former capture-and-stop path could report a passing test
without completing the requested resume updates; it is no longer used.

Production now performs component diagnosis after the second failed attempt;
only the first failure defers that work for the one unchanged-batch retry.
The pending batch remains present until the finite optimizer update completes.

The immutable saved5527 input is batch
`3557b807a949f85e308965f3fd864a299b1049536c40fadfb0fa123f17884476`,
plan/seed digest
`50a4ddbcc7c81ca2a392c49586597465709665d0826c57566f00c82b5ca78c2d`:
36 documents in two physical microbatches. Its saved model and Adam tensors
were all finite. Original production gradients contained25,731,407 NaN
elements; neither failed attempt ran AdamW.

Clean-process old-code replays, including the production loss-readback order,
did not reproduce those NaNs. The uninstrumented combined backward completed
in192.74s with host-FP64 norm21.56656347007183 and zero raw NaN/Inf elements.
An instrumented backward sampled285 entropy inputs: minimum positive mass
5.995453e-28, no reciprocal-overflow masses. Thus the separately demonstrated
subnormal logarithm-adjoint defect was not exercised by that replay. These
results do not establish the cause of the original production failure.
Spark evidence is retained under `runs/exp/gradient-repair-5527`, including
byte-identical source-bundle copies, old source archives and executables,
`input-evidence.json`, and `faithful-old-{complete,traced}.jsonl`.

The repaired runtime passed24 targeted CPU tests and4 actual CUDA tests.
Controlled reversals confirmed that the original logarithm adjoint returns
infinity for a finite tiny-input quotient on both backends, and that the
original repeated-export register assignment computes16 instead of11 in an
actual generated CUDA fusion kernel. The corrections preserve the mathematical
objective; see [precision](../references/precision.md) and the vendored fusion
patch notes.

The fixed exact5527 combined backward was finite with host-FP64
norm21.566565540786737 and zero raw NaN/Inf elements. Its opt-in export-reuse
diagnostic emitted no events, so this clean replay also does not tie the
register-assignment defect to the original failure. Three consecutive saved-data
updates completed5527–5529 with finite gradients and finite saved model/Adam
tensors. The resulting checkpoint retained five failures/four retries and cleared
the pending batch through the successful optimizer path, without editing counters.
An independent process restored that native5529 model, Adam and loader, then
completed5530–5531. Both raw gradients and every saved model/Adam tensor were
finite; the first resumed norm227.54307755936054 preserved a spike copy and
proceeded through normal clipping. The final native5531 checkpoint still records
five failures/four retries, no pending batch, and71,699,627 consumed tokens.
Its report is `fixed-resume-complete/report.jsonl`; the final checkpoint is
`fixed-resume-complete/capture-trial/latest` beneath the same evidence directory.








Architecture policy `learned_output_heads_v2` trains BoundaryPairScorer,
FactOutputDecider, DuplicateFactDetector, SameEntityLinker and RemaskDecider jointly.
The first four replace the former fixed terminal decisions. The fifth learns
per-field remasking and slot settling, replacing the hand-set Adaptive policy.
Every hidden MLP layer is512-wide with GELU, LayerNorm and dropout0.1; only the
boundary head adds one four-head512-wide comparison layer over its65 candidates.

Training executes all8 rounds on every slot, with the four terminal heads trained
on the final state and policy BCE across all rounds. Extraction and validation
default to8 rounds and freeze a slot's base state when its learned settled output
reaches0.5. Observed provided boundaries remain fixed. Unrated targets get zero
loss, and unmatched exhaustive queries have known `NO_RELATION` only for relation,
not fabricated boundary or evidence negatives.

Strict proposed native216 F1 still selects best. The same validation pass decodes
cached round states in a batch to record strict F1 after rounds1–8, actual
per-round/per-field remask rates, settling counts/mean and extraction throughput.
No encoder or denoiser pass is repeated for those readouts. Raw
FactOutputDecider sigmoid is explicitly uncalibrated; automatic separate
temperature/dynamics fitting is removed from production.

The additional token budget remains42,793,971, with427,940 warmup tokens then
cosine, encoder peak LR1e-5 and other trainable heads2e-4. Provided pair-feature
parameters remain frozen while gradients can reach the encoder through their
inputs. Logical batches target8,192 tokens, FP32. The guarded20-update smoke uses
fresh CubeCL namespace names per process and SIGTERM checkpoint/resume.
**There is no throughput launch requirement for this amendment**; throughput and
memory are recorded, with diagnosis requested below200 tok/s.

The initial171-document physical batch exhausted the CUDA backing limit after
one finite update. Qualification now uses `max_documents_per_microbatch:64`,
an independently recorded physical split/replan limit. Logical8,192-token
batches, whole source documents, all length-scaled queries and eight rounds
remain unchanged. The two new CPU limit/resume regressions and the two affected
loader tests passed; the initial failed run is retained under the experiment
directory rather than used as a restart source.

After fixed observed roles bypassed Boundary candidate/scorer work and detached
annotation-state updates stopped building unused backward graphs, the formerly
failing8,896-query provided batch completed. The observed-role smoke completed17
finite updates5251–5267, including SIGTERM checkpoint/resume at5261, with maximum
recorded CUDA backing78,793,293,824bytes. Its next attempted update5268 stopped
before the optimizer on a non-finite gradient norm. That attempt did not qualify
and was not used as a production restart source.
The13 completed warm-window updates measured189.609405tok/s, excluding the first
two updates in each process. A guarded private5261 replay completed5262–5270
without reproducing the failure; it is not labeled fixed. Exact failure-only
component capture remains enabled; no loss or supervision rule was suppressed.

Final qualification reduced the existing physical `max_padded_slots` from16,384
to8,192, keeping logical8,192-token batches, every document/query/key/loss and the
64-document limit. Its20 finite updates5251–5270 passed, with native SIGTERM
checkpoint/resume at5261 and verified hashes. CUDA backing peaked at
**47,215,676,928bytes**, below the70GB qualification target and80GB device limit;
no allocation recovery or document exclusion occurred.

The declared window excludes the first two updates in each process:128,784tokens
in733.815405759s, or**175.499177tok/s**. All twenty updates measured126.266524tok/s;
guarded process wall time was1,315.542s. The orchestrator directed immediate
launch of this exact qualified binary/configuration, leaving speed attribution
to existing traces and CPU sampling. Any subsequent correction requires a
recorded checkpoint restart; no extra GPU profiling run preceded launch.

Frozen trainer SHA-256 is
`75191c3f2d45c72e00e33375ad51d3dc861582a7a93e68b651a351a43e388a4b`;
production options SHA-256 is
`14dd0fa26a9c56ed4b216f723acc55f0492157392bfe72ae04d1d816dada0623`.
Fresh namespace:
`dre-exp004-heads-prod-58adc7eb6d8e410f8b4a8690e76df7fc`.
The service launched active/running with supervisor PID764856, zero restarts,
74G/80G/no-swap settings and SIGTERM forwarding. Its source remains5250, not the
smoke5270 checkpoint.

Full design, source/binary hashes and observed execution results belong in
[`exp004.md`](exp004.md).

## Original EXP-004 production policy, approved18 October 2026 — historical

The18 October approved cutover was **joint source-boundary diffusion** in
`runs/prod/exp004-20261018`, starting through `experiment_start` from the verified,
read-only copy of **step5250** at `runs/exp/exp004-20261018/source`.
The full design and observed execution evidence are recorded in
[`exp004.md`](exp004.md). Historical production directories remain unchanged.

The new policy removes the span shortlist/scorer, mention caps and old masked-pointer
mode. Length-scaled relation queries refine four full-document token/byte boundaries,
relation and evidence together. Strict **proposed-mode native216 F1** selects best.
Provided entities remain fixed inputs in the training mixture and diagnostic mode.
Training is FP32, with encoder peak LR1e-5 and other trainable heads at the existing
2e-4 peak,427,940-token warmup then cosine over42,793,971 new tokens. Logical batches
target8,192 tokens. Query-count coverage is measured on training data only.

**Historical outcome: stopped: launch rule not met.** This original target was never
started (`MainPID=0`, `NRestarts=0`, inactive/dead). Its final fixed batch/document-axis
twenty-update smoke reached **251.012148923 tok/s**, below the unchanged300 tok/s
rule; the earlier255.178 result and withdrawn temporary acceptance remain in the
record. `runs/prod/exp004-20261018/launch.json` and the run directory are retained.
Per the user's conditional decision, no launch or further performance fix follows
this miss. No first production validation, production `best/` or one-hour production
throughput measurement exists.

Qualification uses the corrected
model with provided mention/pair-feature parameters frozen, encoder input gradients
retained through those features, and the existing energy model still trainable.
Phase-1 pair training is unchanged.

Execution pads T to256 multiples, Q to powers of two of at least64 and byte positions
to powers of two of at least32. Final packing policy v5 also rounds batch and
execution-document axes to powers of two, with genuinely empty rows and inactive
relay metadata rather than fake logical documents. Compatible physical row groups
obey both padded tensor budgets without removing rows, queries or source keys.
The measured candidate uses8,192 logical tokens,16,384 physical query slots,
`slot_chunk=2048`, and standard `burn.toml` fusion `max_blocks=1`.
Existing per-document relay reads and source RoPE run in batches with the same
document-local source positions, unrotated relay queries/keys and exact key masks.
Encoder layers/parameters, sixteen real relay slots/document and both denoiser
sparse global attention layers are unchanged. Targeted CPU validation passed20
groups/125 case executions. The final twenty-update smoke completed finite losses,
memory fit and SIGTERM checkpoint/resume, but failed its unchanged speed rule.

Earlier exploratory profiles reused a default CubeCL cache and initially updated
pair-feature parameters; neither is final launch qualification. The corrected,
explicitly fresh-cache five-update run recorded371.08 tok/s after its predeclared
first two updates,150.42 tok/s including those cold updates, finite losses/norms and
25,864,083,456 bytes CUDA backing peak. That short screening result did not qualify
the run: the final20-update result was251.012 tok/s over128,784 post-startup tokens
and513.058832222 update seconds. All20 updates delivered161,457 tokens at175.376
tok/s; total guarded wall time was957.956s. CUDA backing peaked at57,657,180,160
bytes without allocation recovery or token-batch reduction. Each process used a
fresh empty CubeCL namespace; exactly its first two updates were excluded.
SIGTERM checkpoint5261 and final checkpoint5270 passed bundle hash checks.
Final trainer SHA-256 is
`5675a42dbb5a3fbb7bd2fccfb88b047c3e1f5d0032574180ce27c54740e82394`;
the final model hash is
`2b3a29fdd8ebe4ce780da81844f90c223ab68933f48f24337ddef0ad8fe63ea0`.
Full provenance and the stopped-run outcome are in [`exp004.md`](exp004.md).

Current profiling uses explicit experiment paths; it never selects or launches production:

```sh
./scripts/remote.sh env BURN_DEVICE=cuda CARGO_BUILD_JOBS=12 \
  python3 scripts/phase2_perf.py source-pointer-profile \
  --run runs/exp/exp004-20261018 \
  --options runs/prod/exp004-20261018/options.json \
  --source-checkpoint runs/exp/exp004-20261018/source \
  --tokens 8192 --padded-tokens 8192 --slots 16384 --chunk 2048 \
  --steps 20 --profile
```

Profiling `--run` must be under `runs/exp/`, not the live production output.
Each trial writes only `RUN/phase2-perf/LABEL/`, imports the supplied read-only checkpoint
through `experiment_start`, and records the explicit EXP-004 learning-rate restart
(2e-4 peak,427,940-token warmup), encoder LR1e-5, boundary/pointer losses1, and
`max(64,ceil(10T/29))` source queries. A new experiment has no inherited best score.
Cloning legacy options removes `adaptive_refinement` and `constraints_enabled`,
including `guidance.constraints_enabled`, without changing active guidance settings
or the source options; the root importer supplies the current eight-round policy.
Use the same `--run` with `--analyze`, `--gates`, or `--validation-gates`; trials additionally
require `--options` and `--source-checkpoint`. `--native-validation` retains both current
extraction modes and proposed-entities selection. Service operations belong to
`scripts/prod_service.py ACTION --config runs/prod/exp004-20261018/options.json`.
The profiler's historical `--select`, `--validation-restart`, `--start`, and `--monitor`
operations are removed; commands using them below are historical evidence, not current instructions.

Every new profiler trial now overrides inherited `CUBECL_ENVIRONMENT` with a fresh
UUID-backed **environment name**, not a JSON configuration filename. CubeCL stores
that named environment as a database under its configured cache root; `dre_core`
adds the CUDA IEEE-FP32 compatibility suffix. `runtime-environment.json` and the
report record the requested name, initially absent stores, actual final database
paths/sizes/timestamps, and CubeCL/Burn TOML contents and hashes. Earlier trials
using the shared/default database are diagnostic evidence only, not launch qualification.
Fresh smoke and resume processes each incur cold tuning. Predeclare the warm
aggregate by excluding exactly the first two completed updates of **each process**;
retain every later batch, including slow large-slot batches, and use total tokens
divided by total update seconds rather than selecting a convenient trailing window.

For synchronized EXP-004 attribution, set `DRE_EXP004_PROFILE=1`, `--steps 1`,
and a suitably long `--timeout` (for example7200). Do not combine this diagnostic with
throughput selection. JSON begin/end records distinguish startup, encoder forward,
each document's token/query shape and mode, source banks, refinement, matching-score
GPU-to-host reads, Hungarian CPU work, losses, full backward including encoder,
clipping and optimizer. Actual tensor handles are resolved and checked at boundaries.
Host time includes any synchronous reads/JIT work already incurred; resolve and wait
times can also include compilation/autotuning and must not be called kernel-only time.
Summarize a captured log with:

```sh
./scripts/remote.sh python3 scripts/exp004_profile.py \
  runs/exp/exp004-20261018/phase2-perf/exp004-one-update/service.log
```

The summary reports nested-region exclusive wall time, per-document cost, first versus
repeated observed shapes, and unfinished regions if a trial was interrupted. First-shape
overhead alone does not prove compilation is the cause; use the matching readback
records, core region timings and optional `--nsys` trace to distinguish the causes.

For A5 per-phase memory attribution, set `DRE_MEMORY_PHASES=1` (optionally with
`DRE_CUDA_BUDGET_DIAGNOSTICS=1` and `DRE_CUDA_ALLOCATION_LOG_MIN_BYTES=<bytes>`) on a
`production_component_gradient_replay` run, never on the service. Each `memory_phase` JSON
record on stderr follows a device barrier and reports CubeCL backing bytes (`committed_bytes`,
retained pool pages included), live tensor bytes, host `MemAvailable` and the backing
high-water mark since the previous record (`phase_peak_committed_bytes`; the mark restarts after
every record), plus the phase's shapes: per-document tokens, source queries, mention spans,
union mentions U, linked entities E, link pairs, pair rows and padded slots, energy edges.
Records cover the A5 objective phases, every refinement round and its sub-steps, every
`dre_core::profile::component` region and every learned-head round. Refusals and large backing
allocations are printed between records, which attributes a failed lazy allocation to the
phase that requested it even though the panic surfaces at a later readback.
`DRE_MEMORY_PHASES_CLEANUP=1` also releases free pool pages after each record. Synchronization
changes fusion, so these runs attribute memory, not production throughput.

The diagnostic runtime also patches **burn-autodiff0.22.0** through the existing
`[patch.crates-io]` mechanism at `vendor/burn-autodiff`, preserving its Apache/MIT
licenses and upstream source metadata (Burn commit
`b8d75ad07f426537594a5beb9309d62d916bcf05`; registry package checksum
`1db9c1868928b1c33b176f9004c38c8a782e905aab6e89bad7f91eab8ea455ae`).
Only `DRE_EXP004_PROFILE=1` enables registration counters and graph statistics.
Each backward reports the stored server-step count, exact reachable tape steps,
leaf/operation steps, parent edges and root depth, plus separate ancestry collection,
tape construction, gradient initialization, execution and cleanup times.
The extra metadata walk is separately timed and absent when profiling is disabled.
Root encoder/chain/loss/energy regions record actual registration-call and new
server-entry deltas without traversing the graph. These are not tensor-handle counts,
globally unique node counts, CUDA operation counts or kernel launches. Reachable
steps summed across microbatches count executed backward work, including leaf steps
shared between separate tapes. Registration totals are process-global; nested region
deltas overlap and must not be added. `scripts/exp004_profile.py` preserves both
completed and interrupted autodiff records alongside the component timings.

## Historical production continuations before EXP-004

The historical production root stopped at step2428. EXP-002 continuation
`runs/prod/e2e-20261017` stopped durably at2758 on user direction; its successor
`runs/prod/e2e-20261017b` completed at7249 and selected its best at5250.
The records below describe those older policies and measurements, not EXP-004.

## Approved end-to-end continuation

New output: `runs/prod/e2e-20261017/`, started through a recorded `experiment_start`
from a separate immutable copy of `runs/exp/exp002-matched-warm128-joint-2428/latest`.
Training remains EXP-002: frozen encoder/pair encoder, trainable128x1 scorer, span loss1,
8192-token batches,4096 padded slots, cap64, confidence threshold off, and bank adaptation
disabled. The completed matched pair found the scorer **not proven; no significant
difference**: proposed F1.095593 versus control.073059, paired95% delta
[-.007629,+.055631]. This is not a formal non-inferiority result.

Cap96 is a **proven inference gain on the joint checkpoint**: strict proposed F1.119062
versus cap64.095593, paired95% delta[.012809,.035816], at2.183x observed extraction time.
Production native validation therefore reports proposed mode at both64 and96, and
**cap96 strict native proposed F1 selects best**. Training/latest configuration remains64;
the selected best bundle and its calibration fingerprint both use96. Unknown outputs remain
unscored, never negative labels; test-derived checked diagnostics never select or fit.

The phase2 target is restored to the historical loader's **42,793,971 tokens**. The joint
loader has delivered **5,866,290 phase2 tokens** through2673, leaving **36,927,681 tokens**.
These are loader-derived actual counts, not a subtraction from estimated steps. Source
weights, optimizer moments, source RNG and loader positions are retained, with the new
schedule recorded. At623.82 wall tok/s this is **[INFERENCE] approximately16.44 training
hours**, excluding validation, calibration and checkpoints.
The source short arm had reached its cosine floor. The approved
`experiment_learning_rate_restart` therefore preserves Adam moments but explicitly resets
the schedule: linear warmup over**369,277 actual tokens** from the source current LR to
the original phase2 peak**2e-4**, then cosine over the remaining budget to the usual
absolute floor. The typed schedule, token origin and old/new options are persisted; no
checkpoint JSON or source optimizer state is edited.

The first continuation kept the fixed mention veto and skipped EXP-003/phase3.
The subsequent learned veto and selected-predicate studies are documented in
`docs/benchmarks/veto_head.md`; neither is adopted. EXP-003 finished with the mandatory
`INFEASIBLE_IN_THIS_FORM` / NO_GO stop in `e2e_training.md`. Cap96 was confirmed on
the separate784-record cohort. These measured results do not change the resumed
production configuration: fixed veto remains default and both learned heads stay off.

Central pre-launch CPU acceptance passed:9 production-loop restart/source/warm-artifact/
token-LR/champion-cap tests (the two GPU regressions explicitly excluded),4 dual-cap
validation/calibration-binding tests,1 stream ordering/error test, and1 real-loader
schedule-change integration test. These15 tests do not demonstrate GPU extraction quality.

### Observed launch and first best

The guarded `dre-prod-training.service` was observed active at**2026-10-17 04:07:41 UTC**,
supervisor PID2314786, zero restarts, MemoryHigh74G/MemoryMax80G/no swap, KillMode=mixed
so SIGTERM reaches the supervisor and is forwarded to its CUDA child.
The fresh frozen CUDA trainer is `runs/prod/e2e-20261017/executables/prod_train`, SHA256
`d8d48d74d77cfc401dbd5e069b15ab156fbbb8ae5a01d7b81ba0234fcc5842a2`.
Recorded options SHA256:
`e8ac40c6bd76f119f55dcde4bcca738e6f4b9f347294fc52f8364bc1fb751ea9`.

First native216 validation completed at**step2700**, after27 updates /216,832 new tokens
(48,841,809 total), and atomically wrote `runs/prod/e2e-20261017/best`.

| Mode / inference cap | TP / FP / FN | Strict F1 | Exact span recall | Positive pair coverage |
|---|---:|---:|---:|---:|
| Provided / training policy | 463 /634 /946 | .369513 | Not run | 1 |
| Proposed /64 | 60 /88 /1349 | .077071 | .254926 | .226119 |
| **Proposed /96, champion** | **83 /124 /1326** | **.102723** | **.317369** | **.293284** |
| Masked pointer /64 | 59 /278 /1350 | .067583 | .254926 | .226119 |

The four-mode/cap validation took901.128s. All first-best manifest checksums were checked;
the calibration model hash and selected cap96 posterior-policy hash match. Best config
is96 and latest config remains64. Full evidence, including optimizer/resume/calibration
hashes and typed LR schedule, is in Spark `runs/prod/e2e-20261017/first-validation.json`;
`launch.json` records source/budget/options/executable/service provenance.

- Best model: `1a44ba5f683a6d70e9f952975b1e2553900e8386ba62fc50a94aa93be13d7237`
- Best config: `5888824d633174f05e515f11cd3aacdc0beac9463d8f28bc18d487a35819c356`
- Calibration policy: `fcb1bd164ff1cae0440f73a583608478034078d210182c5252b9718281a88349`

The first27 updates measured300.24 tok/s including cold/JIT work; the final20 measured
568.14 tok/s. LR rose from2e-5 to.000121729 as recorded, still inside the369,277-token
warmup. The service remained active with zero restarts; sampled service memory high-water
was7,731,404,800 bytes (cgroup scope, not isolated activation peak). An observer-only
assertion initially expected calibration's split marker `validation`; its documented value
is `native_validation`. Metadata collection was corrected without rerunning GPU work or
changing training. All manifest checksums and selected policy binding had already passed.

**[INFERENCE]** At the final20-update speed, the remaining run is approximately18 training
hours plus7–8h of periodic validation at the current150-update cadence, before additional
new-best calibration/checked diagnostics/checkpoint costs: roughly26h plus those variable
costs. The initial production point estimate is lower than the source checkpoint's cap96
.119062; this first result establishes a functioning run/champion policy, not a new quality
win or deployment readiness.

### User-directed relaunch, 17 October 2026

The stopped durable bundle is **step2758**, with**49,310,083 cumulative tokens**.
It was copied without modification to
`runs/exp/production-relaunch-20261017b/source`, checksum-compared against every
manifest member and made read-only. Its model/optimizer/resume hashes are recorded
in the new output's `launch.json`. No earlier production directory is a writer target.

The original2673 token-schedule origin is**48,624,977**, and its original remaining
budget was**36,927,681**. Therefore:

```text
post-2673 tokens = 49,310,083 - 48,624,977 = 685,106
remaining tokens = 36,927,681 - 685,106 = 36,242,575
unchanged cumulative endpoint = 85,552,658
```

`experiment_learning_rate_continue: true` is the explicit relocation policy. It
requires `experiment_start`, excludes `experiment_learning_rate_restart`, and checks
that the requested remainder equals the saved token curve's remaining distance.
The append-only relocation record has `continue_learning_rate: true`; LR evaluation
retains the preceding real schedule rather than creating another cosine or warmup.
Original origin48,624,977, warmup369,277, peak2e-4, starting LR2e-5 and the original
36,927,681-token horizon remain unchanged. At2758 the token index is685,106 and
the expected next-update LR is**0.00019996685521887403**. Ordinary resumes and old
records retain their prior behavior. Two targeted CPU token-LR tests passed.

New output: `runs/prod/e2e-20261017b`. It restores source Adam moments, loader/pending
records and RNG; EXP-002 scorer remains trainable, encoder/pair encoder frozen,
span weight1,8,192-token batches,4,096 padded slots, cap64 and confidence threshold0.
Bank adaptation is off. Checkpoint cadence remains**one minute**, not the bank
pilot's25-update policy. Validation remains every150 updates, reporting proposed64/96
and selecting best by **cap96 strict proposed F1**. Best/calibration use96; latest
retains64. The fixed veto and original energy policy remain; learned heads stay off.

The guarded `dre-prod-training.service` launched at**2026-10-17 10:30:25 UTC**, using
the new frozen executable, fresh CubeCL file,74G/80G/no-swap limits, `KillMode=mixed`,
and the existing supervisor's SIGTERM forwarding. Initial PID2669140 and the
first-validation observer both reported active/running with zero restarts.
Frozen trainer SHA256:
`ced97a5cb87cd140e4ddf6aec62d8e26aea44d2655b1ab08f67679208b22aae4`.
Options SHA256:
`53f99347e5760a6ca2adc936dbfc7135751bbc1cec9488066b0409d0d3205da7`.

#### First relaunch validation and calibrated best verified

The first new validation completed at**step2850**, after**92 updates /743,304 added
tokens**, reaching**50,053,387 cumulative tokens**. The original cumulative endpoint
therefore leaves35,499,271 tokens after this point. The first new update at2759 logged
LR**0.00019996685521887403**, exactly the source curve's expected value; its typed
continuation record retains the original schedule rather than beginning a second warmup.

| Mode / inference cap | TP / FP / FN | Strict F1 | Exact span recall | Positive pair coverage |
|---|---:|---:|---:|---:|
| Provided /64 | 518 /652 /891 | .401706 | Not run | 1 |
| Proposed /64 | 94 /117 /1315 | .116049 | 825/3299 = .250076 | 311/1340 = .232090 |
| **Proposed /96, champion** | **130 /162 /1279** | **.152851** | **1020/3299 = .309185** | **410/1340 = .305970** |
| Masked pointer /64 | 85 /138 /1324 | .104167 | .250076 | .232090 |

The four-mode/cap validation took**998.660s**. `best/` was written at2850 with cap96
and a native-validation calibration tied to that exact model and selected posterior
policy. All eight best-manifest member checksums passed; training/latest cap64 and
best cap96 were checked independently. The observer saw exactly one GPU process,
the new production trainer. Measured update throughput through this point was
538.40 tok/s including cold work; the final20 updates measured691.22 tok/s.

- Best model: `c5acdedaef03515ed5594808e0b0d165f04a592589c5e541d7db83e0068a5256`
- Best config: `5888824d633174f05e515f11cd3aacdc0beac9463d8f28bc18d487a35819c356`
- Calibration policy: `fcb1bd164ff1cae0440f73a583608478034078d210182c5252b9718281a88349`

The production `launch.json` and `first-validation.json` retain the complete source/
optimizer/resume/manifest hashes, budget arithmetic, LR continuity and validation
evidence. An observer-only Node hash serialization error occurred **after** validation,
calibration, checksum and GPU-owner checks had completed; converting its ArrayBuffer
input to Uint8Array allowed final evidence serialization from the captured data.
No GPU work or acceptance checks were rerun for that correction.

This point has higher F1 than the first continuation's initial validation, but no paired
uncertainty comparison was run here. It demonstrates the requested continuing run and
correct champion/calibration policy, not learned-head adoption or deployment readiness.
Rated precision still excludes unknown outputs. Earlier production paths remain
unchanged, and production continues under the same service.

## Runtime and data policy

`prod_train --config OPTIONS.json` supports fresh runs and recorded experiment starts.
EXP-004 reuses step5250 encoder/relation/diffusion parameters and retained Adam moments,
initializes the new query/boundary/byte parameters, and unfreezes the encoder. A single
AdamW update uses the encoder LR group at1e-5 peak and other trainable parameters at
2e-4 peak; FP32 parameters/state, weight decay0.05 and global-norm clipping1.0 remain.
Logical gradient accumulation precedes clipping and the optimizer update. CUDA is an
optional feature; normal builds remain Vulkan. The encoder and both sparse global
source-attention layers are structurally unchanged.

Input is the prepared JSONL under `~/data/dre/relations/prepared/SOURCE/LANGUAGE/train.jsonl`. Native source
labels remain namespaced, and the unchanged source record—including its licence—is retained during tokenization.
The production131072-piece SentencePiece config/model comes from `models/tokenizer/`.
EXP-004 uses the production tokenizer, including its preserved raw UTF-8→NFC→token
alignment, not string search.

**Long-document policy:** skip only documents whose tokenizer length exceeds the encoder limit (4096), with reason
`over_encoder_max_tokens`. No prefix truncation or fabricated evidence is used. This is the requested counted-skip
alternative to D5 window splitting; the skip rate and source/language realized mix are recorded in metrics/checkpoints.
`row_tokens` tunes short-document packing; rows expand for a valid longer document instead of silently skipping it.
Packing uses strict document layouts for every encoder operator and every relation read. Real unannotated pairs in
SREDFM/REDFM/LLM-checked silver remain unknown, WebRED exposes only rated candidates, and Re-DocRED's absent
directed entity pairs supply exhaustive negatives. Provided-pair multi-label targets
use uniform cross-entropy over distinct labels; proposed-query matching retains a
separate gold triple for each distinct label. Native labels are not dropped.

The loader's initial silver warm-start uses unique SREDFM records, language weights proportional to count^0.3,
15% maximum per language and at most3M unique documents. The completed source run's
phase1 budget was split5:1 between SREDFM warm-start and all-source consolidation;
this did not complete the full500M+100M curriculum. EXP-004 keeps that recorded
history and resumes the source loader's all-source positions/pending records rather
than repeating phase1 or resetting data order. Its recorded new phase2 token
budget is42,793,971, and its encoder is trainable. Consolidation token weights remain
35/20/20/15/10% (SREDFM/REDFM/Re-DocRED/KLUE/WebRED), with language-temperature balancing and at most20 passes over
small gold/validated shards. Missing/exhausted gold source budgets move to SREDFM. Token budgets stop at whole-document
boundaries, so the final document may overshoot a cap; no record is truncated. `steps`/`phase1_steps` estimate LR/run
length from measured throughput, while real production transitions/end follow token exhaustion. Explicit marked
trials retain fixed-step termination. Realized counts—not nominal weights—are included in `data_mix` metrics.
Multi-label pair counts and total candidate-pair counts are reported per phase/stage/source/language.

Native validation retains the fixed bottom-eight-per-native-validation-shard cohort,
native216, with its saved identity checked on restart. Phase2 calls the extraction
entry point in provided and proposed modes. **Strict proposed-mode micro triple F1**
selects deployable `best`; a higher provided-mode score cannot replace it.
Source-rated pairs are a separate scoring mask, never a query restriction. Unknown
outputs are unscored, not negative labels. Multi-label gold sets are retained.
Mention outputs are deduplicated only for identical subject/object byte spans and
relation label, then the existing exact alias matcher maps mentions to gold entities
for scoring. Equal strings at separate source positions are not merged.

Re-DocRED alone supplies exhaustive absent-pair negatives. An explicitly rated
`NO_RELATION` from any native source remains a known label. Hungarian matching assigns
known gold triples one-to-one to proposed queries using relation and source-pointer
cost. Matched query losses supervise subject/object start/end token and byte positions,
relation and known evidence. Unmatched Re-DocRED queries learn `NO_RELATION` only;
unknown endpoint/evidence fields have zero loss. Other sources' unmatched queries
have zero loss for every field. Gold targets beyond query count have no loss and
never become negatives. Re-DocRED's additional mention-boundary loss uses every
annotated mention through the same new start/end heads, not a separate proposer.

The new boundary query count has floor64 and scales with document token length using
the training-only99.9th-percentile coverage measurement. Every head reads all valid
tokens of its document plus `NONE`; physical query tiling never limits source keys.
Start-conditioned end scoring avoids a token-by-token matrix. The in-piece byte
heads choose valid UTF-8 boundaries into immutable source bytes, which are never
rewritten. See `exp004.md` for the measured formula, exceptions and execution cost.

The pinned Wikidata hard rules and learned energy operate on decoded output triples.
Uncertain predicted types do not become hard exclusions. Provided-entity examples
keep fixed endpoints; no learned coreference is added. Self-conditioning and the
recorded four-to-eight-round refinement policy remain annotation-only.

Calibration runs only for a new phase2 native-validation best, before its atomic
directory commit. LLM-checked records derived from native test are diagnostic-only:
they never select, stop, tune or fit the model. Calibration binds the exact model
hash and current posterior-policy hash, including the source query rule and new
pointer semantics. A mismatched or absent fit yields raw scores and an explicit
calibration status rather than silently reusing the old cap96 policy.


## Exact restart and storage

Only `latest/` and `best/` are committed bundles. Each includes model/config/tokenizer/
manifest, FP32 AdamW moments, and `resume.json` with the next optimizer/LR step, loader
committed byte offsets/pass/mix/RNG state, native champion and recorded token schedule.
Checksum coverage includes optimizer and resume files. Host/device RNGs are indexed by
saved seed, optimizer step and microbatch; each microbatch reseeds before stochastic work.
Burnpack preserves parameter IDs so retained source moments attach to the same weights.

EXP-004 uses predicted annotation feedback throughout each refinement chain and a
deterministic half-provided/half-source-query document mix. The old production
self-conditioning fraction ramp is removed, not advanced as inactive state. Its history
remains in the immutable source checkpoint. Generic synthetic training retains its own
separate self-conditioning schedule. Legacy architecture/resume import is explicit at
`experiment_start`; ordinary new-bundle loading is strict.

The scaled curriculum's three token budgets live in loader configuration/state and are compared on restore.
`resume.token_budget_schedule` distinguishes real token-budget termination from marked fixed-step trials.
Old experimental pilot metadata requires an explicit migration with its original budgets and an updated resume
checksum; no silent defaults change an existing run's data order or curriculum.

Checkpoints are written to a sibling temporary directory and synced, then committed through Linux atomic
rename-exchange (or rename for the first write). Existing latest stays visible until the new bundle is complete.
The temporary directory containing the older bundle is deleted immediately after commit. `latest` is saved every
configured minutes, at phase boundaries and on completion/graceful SIGTERM. `best` is created/replaced only by a
phase-2 extraction evaluation with a higher selected-mode native-validation F1; its selection phase/mode are also
persisted in the manifest. Extraction rejects initialized or phase-1 bundles instead of running an untrained
denoiser. SIGTERM or SIGINT finishes the current optimizer step and saves latest. In non-trial production,
the launcher supervisor forwards either signal sent to its single PID to the CUDA-owning child and waits
for the child's checkpoint/exit. Once shutdown is requested it never replays the child, even if the child
returns the recoverable allocation-refusal status. Restart uses latest automatically and rejects changed
schedule/batch/RNG/precision, validation identity or selection mode.

## Historical implementation and qualification before EXP-004

The following dated records preserve earlier measurements and commands. Removed
proposer, mention-cap and masked-pointer options are historical descriptions only;
they are not supported by the EXP-004 executables.

### Deliberate phase-2 batching restart

`batch_tokens` optionally replaces the logical document-count ceiling with a nonpadding token ceiling.
The loader keeps its oldest-document-anchored length/candidate buckets, emits whole documents up to that
ceiling (a single longer document stands alone), and retains the final partial batch. `batch_documents`
still sizes the limited lookahead pool; it does not limit documents per token-budget step. Physical
planning continues to pack 512-token target rows, preserve long documents, and enforce both padded-token
and padded-slot caps per microbatch. Candidate counts, labels, and all loss denominators are unchanged.

Ordinary restarts remain exact: changing `batch_tokens`, physical limits, schedule, corpus or curriculum
is rejected. The explicit `phase2_restart` object instead supplies a verified `checkpoint` directory,
a nonempty `reason`, and `remaining_tokens`. It loads both weights and AdamW moments, preserves phase-1
steps/history and committed loader positions, and records an append-only `schedule_changes` entry in
`resume.json` plus a `schedule_change` metrics row: old/new options, actual boundary/restart step, source,
remaining tokens, recalculated phase-2 step count, and starting learning rate. The new phase-2 cosine
starts at the old schedule's current LR, without another warmup, and spans
`ceil(remaining_tokens / batch_tokens)` updates. Token exhaustion remains the production stopping rule;
whole-document batches make this count an estimate. Marked throughput trials may specify `trial_steps`;
they retain the complete objective but skip separately gated evaluation/calibration.

**The real phase-1 boundary is token exhaustion, not the estimated step 1489.** Both the 35,632,172-token
silver warm-start and the 7,126,435-token all-source consolidation must finish before cutover. Stopping at
the estimate while still in silver would skip gold consolidation. `scripts/phase2_batching.py wait-boundary`
waits for a committed transition checkpoint before stopping the service; it records any phase-2 steps
completed during the polling/stop interval. It never edits checkpoint JSON or checksums.

The guarded operational sequence is `wait-boundary`, CUDA regressions, `trials`, `start`, `monitor --minutes 30`
using `scripts/phase2_batching.py`. Trials load production `latest/` without changing it, run eight phase-2
updates each at 32,768 and 65,536 tokens, and select measured optimizer tokens/s only among complete safe
runs. The remaining phase-2 budget is explicitly 42,760,000 tokens. Those initial trials used a
600-second scope guard (65G high, 70G max, no swap), 70GB CUDA cap and 35GB available-memory stop watcher;
the later exclusive-Spark policy below supersedes those limits.
Trials and production observation sample `nvidia-smi -lms 500`; mean utilization and zero-utilization
idle share are recorded separately from metrics' 30-second samples. Artifacts live in
`runs/prod/phase2-batching/`; only `latest/` and `best/` remain production checkpoint bundles.

```sh
./scripts/remote.sh python3 scripts/phase2_batching.py wait-boundary
./scripts/remote.sh python3 scripts/phase2_batching.py regressions
./scripts/remote.sh python3 scripts/phase2_batching.py trials
./scripts/remote.sh python3 scripts/phase2_batching.py start
./scripts/remote.sh python3 scripts/phase2_batching.py monitor --minutes 30
```

The same restart object remains in `options.json` after cutover. Reusing it is an exact restart,
not a second schedule change; accidental option changes are rejected. Another deliberate reschedule
requires a different explicit restart object. The old configured final LR floor is retained.

Local acceptance for this cutover: `cargo check --workspace --all-targets` succeeded. CPU tests passed:
production data **16**, physical packing **16**, optimizer configuration **1**, relation conversion **5**,
sampling/bucketing **1**, production-loop accounting/safety **3**, checkpoint conditioning/phase policy **2**,
and pointer/evidence CPU regressions **3** (**47 total**). The new data tests cover token-batch fill,
whole-document tails, exact loader replay, rejection of an early estimated phase boundary, recorded
options/LR rescheduling, unchanged phase-1 history and retention of already-entered phase-2 positions.
Python syntax compilation passed. The CUDA production binary and changed regression executables compiled
on the Spark without running GPU work alongside production.

An extra `source_immutability` target was mistakenly included in the local CPU batch: its empty-input
test passed, but its GPU extraction test failed because the local device lacks plane operations.
It was not rerun locally; GPU regression execution belongs on the stopped Spark.

The real phase-1 token boundary was **step 2309**, not the estimated 1489. The service was stopped
at **2026-10-15 22:19:06 UTC**, after its first phase-2 update, with `latest.next_step=2310`,
`phase1_finished_at=2309`, **42,792,658 total delivered tokens**, and zero service restarts. This
retains the complete silver and all-source consolidation history; the one already-committed phase-2
update and its loader positions are intentionally retained. `boundary.json` records the old options,
loader state and stopped service status.

All eight guarded CUDA regression commands passed (**26 tests**, including the CPU cases bundled in
the pointer suite): packed endpoint values/adjoints and f64 checks **1**, mention pooling f64 **1**,
full denoiser f64 **1**, span/pointer and packed document-normalized proposer equivalence **11**,
compacted/adaptive scheduler **7**, full production pointer/proposer/energy resume and extraction
equivalence **2**, source immutability **2**, and exact Adam/atomic bundle replay **1**. The GPU source
immutability test passed on CUDA; the local unsupported-device failure above was not a code regression.
Each command had the 600-second memory/scope guard. Minimum available memory across gates was
**119,946,334,208 bytes**; maximum measured scope peak was **1,113,411,584 bytes**.
Evidence: `runs/prod/phase2-batching/regressions.json` and `regression-*.log`.

### Phase-2 launch-bound profiling and execution tiling

`scripts/phase2_perf.py LABEL` runs a fresh, guarded trial from the preserved production boundary,
without advancing production. `--nsys` records CUDA kernels/API calls and OS-runtime waits to
`runs/prod/phase2-perf/LABEL/trace.nsys-rep` and exports SQLite. `--profile` enables
`DRE_COMPONENT_PROFILE=1`: synchronized timings for encoder, frozen pair features, span proposer,
energy/guidance, document cache, pointer-bank construction, each denoiser-chain step, query assembly,
both source-attention stages, graph attention, heads, losses, backward and optimizer. These nested
JSON records are in `service.log`; parent and child times must not be added together. Synchronization
changes fusion, so component profiles are attribution runs, not throughput-selection measurements.

The phase-2 encoder and pair encoder already run in validation/no-autodiff mode. Both encoder
readouts are computed once per physical microbatch, and projected denoiser source banks are reused
throughout the chain. There is no encoder backward in phase 2. Cross-step feature caching would not
help a streaming corpus with different documents each step.

`slot_chunk` is now an explicit production execution option (default 64), separate from the
microbatch's `max_padded_slots`. It tiles the same candidate queries, without pruning candidates,
changing the eight supervised training steps, or changing source attention, losses or denominators.
A change requires the recorded `phase2_restart` path; an ordinary restart checks it exactly.
The selected value is persisted in both model configuration and recorded options, so extraction,
native validation and calibration use the same larger execution tiles. Validation reports elapsed
time separately for all three modes while retaining masked-pointer native-F1 selection.

The initial Nsight capture completed four identical 32K-token batches (757, 1,335, 10,950 and
12,309 slots). Kernel launches per optimizer update were **44,890 / 61,663 / 113,724 / 99,268**.
Their kernel-busy wall shares were **9.5% / 25.2% / 35.9% / 45.1%**; first-use compilation is
included. The heavy 10,950-slot update spent 23.15 seconds inside 653 CUDA module-load calls,
5.83 seconds inside kernel launches and 3.22 seconds in event synchronization. The profiler's
CPU instruction sampling/context-switch tracing is unsupported on this host; CUDA API and OS-runtime
traces remain usable. Across the capture, the serial indexed-add kernel alone consumed 30.13 GPU
seconds; graph attention forward consumed only 0.93 seconds. Source-attention/head chunking at 64
queries caused tens of thousands of tiny operations. `trace-summary.json` retains the per-step
counts and GPU-busy attribution.

Synchronized attribution (`components-64`, nested totals, seconds):

| Component | Light, 1,335 slots | Heavy, 10,950 slots |
|---|---:|---:|
| Complete optimizer step | 33.88 | 105.63 |
| Frozen encoder forward; encoder backward is absent | 11.64 | 12.25 |
| Span proposer | 0.33 | 1.01 |
| Frozen pair features | 1.03 | 2.36 |
| Energy/guidance training objective | 3.08 | 19.57 |
| Denoiser source cache | 0.07 | 0.10 |
| Pointer bank and targets | 0.01 | 0.03 |
| Eight-step denoiser chains, summed over microbatches | 4.02 | 19.53 |
| ↳ Query assembly | 1.23 | 5.50 |
| ↳ Early source attention | 0.21 | 1.13 |
| ↳ Graph attention and update | 0.15 | 3.39 |
| ↳ Final source attention | 0.20 | 1.99 |
| ↳ Pointer/relation/evidence heads | 0.24 | 3.21 |
| ↳ Chain losses and state updates | 1.73 | 2.39 |
| Effective-batch losses and readback | 0.012 | 0.037 |
| Backward and gradient accumulation | 11.93 | 50.32 |
| Optimizer and clipping | 0.15 | 0.024 |

The heavy batch contains ten physical microbatches, hence eighty supervised chain iterations.
Per-step chain times and per-component counts are retained in `components-summary.json`.

`chain-iterations.json` further separates iterations 1–8: **1.915 / 0.972 / 0.181 / 0.189 /
0.192 / 0.196 / 0.186 / 0.190 seconds** for the light batch, and **11.221 / 2.324 / 1.215 /
1.015 / 0.943 / 0.952 / 0.932 / 0.928 seconds** for the heavy batch, summed over their physical
microbatches. First-use compilation is concentrated in the first two iterations, not silently
charged to every iteration's steady-state arithmetic.

Loss readback is not the bottleneck; deferring it would not address the observed costs. The energy scorer's
document reduction now uses contiguous host-known document segments and parallel tensor sums instead
of a single-thread indexed add across every graph edge. All edges, local terms and document sums are
retained; the only arithmetic difference is FP32 reduction association. Topology ranges are built
once, including after pointer resolution, without a device readback.
Soft rule factors are additionally grouped by their four learned feature coefficients. A scalar
weight slice broadcasts over a group instead of gathering the same coefficient once per factor;
its adjoint is a parallel reduction, not another single-thread indexed add. Arbitrary input factor
ordering, empty documents, all four weight gradients and label-state gradients have independent
f64/reference regression coverage.

Every tuning row below includes startup/first-use costs in optimizer time and samples GPU utilization
at 500 ms across the entire guarded process. Profiling overhead is not silently removed. The original
334-token/s interrupted run contains six steps; the later 32K trials contain eight, including its
same first six batches plus two additional batches.

| Configuration | Tokens/s | Mean GPU util | Zero-util share | Peak CUDA GB |
|---|---:|---:|---:|---:|
| Original 32K tokens, 8K padded slots, chunk 64 (6 steps) | 334.09 | 29.5% | 50.0% | 30.21 |
| Chunk 512 only, same 8K slot cap | 487.17 | 40.4% | 38.7% | 38.22 |
| Parallel energy reductions + chunk 512, 8K cap | 530.41 | 30.9% | 46.0% | 45.98 |
| Same, 16K padded-slot cap | 592.56 | 25.4% | 49.6% | 51.26 |
| Same, chunk 2048 | 941.52 | 39.8% | 34.5% | 64.16 |
| Same, chunk 4096, native CPU sampling enabled | 1296.73 | 43.9% | 29.8% | 70.00 |
| Same, exact-size persistent weight/gradient reuse | 1451.56 | 37.3% | 32.6% | 67.36 |
| Same, chunk 8192 | 1420.82 | 41.5% | 34.9% | 67.36 |
| 64K tokens, chunk 4096, original allocator policy, 4 steps | 691.23 | 21.5% | 62.1% | 45.86 |
| 64K tokens, exact-size reuse, warm 4-step prefix | 1519.14 | 35.5% | 44.7% | 51.04 |
| **32K tokens, exact-size reuse, full 16-step comparison** | **1042.42** | **33.7%** | **44.1%** | **69.46** |
| 64K tokens, longer comparison, timed out after 6/8 steps | 679.85 | 27.6% | 52.8% | 67.48 |

The 16K cap reduces physical microbatches in the heavy steps from 10→9 and 16→13. Chunk 2048
cuts the 36,749-slot step from 177.80 seconds originally to 72.67 seconds, without removing any
candidate or supervised chain step. CUDA backing-page peak is distinct from CPU cgroup peak.
CPU thread sampling is also recorded: in the chunk-2048 trial, the CubeCL submission thread consumed
202.13 CPU seconds, upload thread 142.95 seconds and main training thread 153.99 seconds over
291.36 seconds of process wall time.

The apparently faster four-step 64K result is **not** the selection basis: that prefix has only
48,909 slots, versus 73,700 in the eight-step 32K prefix. The exploratory longer comparison used a
nominal **524,288-token** workload, not a convenient light prefix. The successful 32K run
delivered **522,189 tokens / 138,486 slots** in 16 updates. The longer 64K run reached almost the
same candidate workload (**138,765 slots**) but delivered only 392,473 tokens before the 600-second
guard terminated it; it is ineligible. On the exact same first six logical batches as the original
334.09-token/s run, that 70GB candidate measured **1,409.61 tokens/s (4.22×)**. Its more
conservative full-comparison average was **3.12×** the original rate; it is not automatically eligible
for production under the final 30-update headroom rule.

Doubling the physical candidate cap again to 32,768 was also rejected: the sixth update failed a
**4,582,277,120-byte device allocation** under the then-current 70GB cap. Its five completed steps
are not treated as a successful trial. The scope remained safe (minimum available memory 50.17GB).
The 16K cap's full comparison retained at least **48.45GB MemAvailable**. Raising chunk
4096 to 8192 did not improve throughput. The original failure did not distinguish a cap refusal
from a CUDA-driver failure; the new opt-in diagnostics distinguish these without changing reclaim behavior.

Native CPU profiling required `linux-tools-6.17.0-1032-nvidia` (installed without rebooting or
lowering `perf_event_paranoid`). `--perf` attaches privileged sampling to the otherwise unprivileged
training process. `cpu.data` and `cpu.txt` identify the serial submission costs: managed-memory
descriptor updates, free-handle scans, page coalescing and runtime reference-count/channel atomics.
On one GB10 PMU, descriptor update/free checks/coalescing alone account for roughly 25% of sampled
cycles; PMU reports are separate and percentages are not added across PMUs. `cubecl.toml` now uses
`persistent_memory = "size-match"`, reusing exact-sized recurring weight/gradient buffers through
the existing CubeCL policy rather than changing the allocator implementation or enabling an
unaccounted asynchronous CUDA pool.

**The short-trial GPU-utilization target above 60% was not reached.** The best safe configuration
is still launch/allocator/CPU-bound, and the next physical capacity failed allocation. Removing
slow single-thread GPU sums can itself reduce `utilization.gpu` while increasing useful tokens/s.
The utilization shortfall is reported rather than hidden by padding, lower precision, fewer
denoising steps, candidate pruning or cheaper validation semantics.

The optimized **70GB** Nsight capture recorded **54,621 / 77,173 / 61,529** kernels for
757 / 1,335 / 10,950 slots, respectively. The heavy update fell from **113,724 to 61,529 launches**
(45.9% fewer), with kernel-busy wall share increasing from **35.9% to 73.1%**, and optimizer time
falling from about **121 seconds to 24.50 seconds** in these captures. Light-batch launch counts did
not uniformly fall: parallel per-document energy sums add launches, trading the previous serialized
indexed additions for useful parallel reductions. These are observed profiler captures, including
their first-use behavior, not compilation-controlled microbenchmarks.


### Exclusive-Spark memory policy and final qualification

The user subsequently released the GPU exclusively to training and changed the project policy:

| Control | Previous | Current |
|---|---:|---:|
| CUDA process backing-page cap and configured-bytes ceiling | 70GB | **80GB** |
| Allocator MemAvailable-after-request reserve | 30GB | **27GB** |
| In-process hard exit(75) | below 30GB | **below 27GB** |
| In-process boundary checkpoint/stop | below 35GB | **below 30GB** |
| Trial stop watcher / minimum qualifying MemAvailable | 35GB | **32GB** |
| Pool-peak comparison threshold | initially72GB | **Operator-waived for the selected finalist;80GB hard cap retained** |
| Host scope/service MemoryHigh / MemoryMax | 65G / 70G | **74G / 80G**, no swap |

Thirty-update finalists run continuously, without resetting the process or its allocator cache,
from the unchanged `runs/prod/latest` step-2310 source checkpoint. Their logical-batch SHA-256
identities, token totals and slot totals must agree. The 30-update comparison uses a **1200-second**
guarded deadline, explicitly approved because 30 representative 32K-token updates exceed the original
600-second short-trial deadline. The initial comparison rule excluded runs above72GB backing-page
peak. After the same-batch results below, the operator explicitly waived that pool-peak rule, not the
32GB available-memory floor. Per-step minima are sampled at500ms, retained in `host-memory.json`,
and joined to optimizer timestamps so the heaviest batches' observed minima remain visible.

The first 80GB finalist, `final-80gb-slots-16384` (32K tokens, 16K padded slots, chunk4096,
size-match persistent reuse), completed **30 continuous updates** with exit0 in1151.73seconds:

| Optimizer tokens/s | GPU mean | Zero-util share | CUDA peak | Minimum MemAvailable | Qualification |
|---:|---:|---:|---:|---:|---|
| 865.53 | 30.3% | 50.4% | **76.304GB** | **43.573GB** | **Rejected: exceeds72GB peak** |

All30 logical-batch identities were recorded. The heaviest batches and their sampled memory minima were:

| Step | Slots | Seconds | Minimum MemAvailable during step |
|---:|---:|---:|---:|
| 2316 | 36,749 | 77.27 | 44.433GB |
| 2330 | 33,701 | 41.09 | 58.986GB |
| 2319 | 24,053 | 52.45 | 44.462GB |
| 2334 | 23,346 | 37.89 | 54.066GB |
| 2329 | 20,041 | 26.06 | 64.920GB |

Evidence: `runs/prod/phase2-perf/final-80gb-slots-16384/{report,summary,host-memory}.json`,
`metrics.jsonl`, `gpu.csv` and `service.log`. This is2.59× the334.09-token/s original baseline,
and was rejected under the interim72GB rule. Two further finalists then completed the same30 batches:

| Padded slots / query chunk | Tokens/s | GPU mean | Zero-util share | Backing-page peak | Min MemAvailable |
|---|---:|---:|---:|---:|---:|
| **16,384 /2,048** | **1,507.09** | **41.0%** | **33.2%** | **77.948GB** | **40.694GB** |
| 12,288 /4,096 | 915.31 | 36.8% | 43.8% | 77.905GB | 41.019GB |

`finalist-comparison.json` confirms identical logical-batch hashes, token totals and slot totals
across all three30-update runs. The operator selected the faster **16K slots / slot_chunk2048**
setting and canceled the8192-slot fallback, interpreting the similar peaks as retained pool growth
toward the configured cap rather than a useful live-demand threshold. Selection provenance uses:
**`operator-selected; peak tracks pool cap; protected by split recovery`**.

These same-batch throughput comparisons predate the pointer detach-policy and final audit repairs described
below. They compare execution tiling on the same then-current objective; they are not substituted for the
final corrected production observation. Honoring the checkpoint's existing detach setting repairs its
configured derivative, rather than selecting a cheaper loss or reducing the eight supervised steps.

The backing-page counters do not retrospectively reveal peak live tensors in those trials. Production
now samples the runtime's host-side `MemoryReport` with30-second GPU telemetry, recording
`cuda_live_snapshot_bytes`, `cuda_runtime_pool_reserved_snapshot_bytes`, padding, stream count,
query time and snapshot timestamp. These are current in-use and pool-reserved snapshots, **not peak
live activation memory**, and add no tensor readback or extra trial.

For the selected2048-chunk run,500ms sampling on its heaviest batches found:

| Step | Slots | Seconds | Minimum MemAvailable during step |
|---:|---:|---:|---:|
| 2316 | 36,749 | 41.19 | 42.158GB |
| 2330 | 33,701 | 31.08 | 59.982GB |
| 2319 | 24,053 | 23.38 | 41.162GB |
| 2334 | 23,346 | 32.99 | 54.725GB |
| 2329 | 20,041 | 22.09 | 42.175GB |

The full-run minimum40.694GB is separately measured across startup, checkpointing and all updates.

Read-only hashing after this trial recorded the still-unchanged source at step2310 in
`runs/prod/phase2-perf/source-checkpoint-initial.json`:

- Directory digest: `008e654d5d00e12720b6b276d7ccf00b8233987f2d1caa74f63e6f8f90805d14`.
- Manifest SHA-256: `85fbf261cf7ebd909b052f975fe24dde51be4d6c198fe8996caf81cac7d101ca`.
- Model SHA-256: `d840d49af332f7b0390084a6955ff439b5b0b1595871ca982212ca5892b79cfb`.

The directory digest is SHA-256 of UTF-8 canonical JSON (`sort_keys=True`, compact separators)
of lexically sorted `{file, bytes, sha256}` entries. The artifact retains every file digest and the
old/new memory controls. At that point production remained stopped and the initial GPU trial had ended.


The service's80GB cap and27GB allocator reserve were installed before starting production. After all
eleven acceptance groups passed, the operator-selected finalist was launched. `phase2_perf.py --select`
records a directory SHA-256 over sorted per-file hashes, source manifest/model SHA-256, source next-step,
and old/new memory policy. Both checkpoint and manifest digests enter the recorded `phase2_restart.reason`;
`--start` checks that the manifest has not changed before writing production options and starting the service.
The subsequent CPU-validation repair uses `--validation-restart` to bind the newer retained checkpoint.
Trials write artifacts only under `runs/prod/phase2-perf/`, never into the source `latest/`.

### Allocation-failure replay without a crash loop

`allocation-recovery.json` is an atomically replaced, fsynced recovery journal. The loader also stores
its contents in checkpoint snapshots. A failed training microbatch records its logical-batch hash and
a strictly smaller document limit. The GPU-owning process then exits with status70: a poisoned async
GPU server is never reused. Production's lightweight `prod_train` parent starts a fresh child only if
the journal demonstrates a stricter split or a newly excluded irreducible input. Identical-policy
retries stop with status78, which systemd does not automatically restart. The existing service start
limit remains unchanged; valid in-service recovery does not consume it.

On exact replay from `latest/`, the batch is rebuilt as more physical microbatches. Full-logical-batch
relation, evidence, subject, object, span and document-energy denominators remain unchanged. Each
microbatch adds its gradients to the cumulative parameter gradients before resolving and checking
those cumulative buffers, while that microbatch's recovery context is still active. Checking only
the incoming gradients misses deferred allocation refusals in the additions themselves; a device
barrier alone also cannot detect failed output handles. The accumulator keeps `GradientsParams`
directly and uses Burn's per-parameter addition rule, avoiding a drain/reinsert traversal just to
borrow its cumulative outputs. Physical splitting changes the existing indexed physical-RNG
partition; it does not remove candidates, introduce negatives, truncate annotations, or cheapen
the objective.

After all microbatches, gradient norm/clipping is no longer attributable to a document. The clipped
gradient buffers are resolved and checked before the optimizer consumes them. Optimizer completion
likewise resolves and checks the updated parameter handles, which depend on AdamW's moments.
Allocation refusals in norm/clipping or the optimizer stop with status78 without splitting a batch
or excluding a document; they must not reuse the most recent microbatch's identity.

The CPU regression injects a refusal at the production buffer-check callback and verifies the
cumulative-gradient ordering, durable smaller plan, and non-document optimizer/clip failures.
Ndarray performs additions eagerly: this is an attribution/order test, not evidence of a real
deferred GPU allocator refusal. The guarded, ignored CUDA regressions remain the device-level
checks for backward and optimizer buffer failures.

**User-approved exception:** if a document fails in a one-document microbatch, its full-record SHA-256
(including annotation geometry and labels) is excluded on subsequent training reads. Its hash and
allocation reason are logged as `oom_document_skip`; `realized.skipped.allocator_refusal_single_document`
counts it like an overlength skip. Already-buffered references are removed with corresponding
phase/stage/shard document and token accounting reversed before emission. New reads are filtered before
their quotas are counted. Other documents continue; native validation and calibration are never filtered.

`oom_recovery`, `oom_recovery_replay` and `oom_process_replay` events make these changes auditable.
The monitor reports child recoveries separately from systemd `NRestarts` and requires a clean final
30-minute observation tail; it also verifies all three native extraction modes over216 documents and
a phase-2 masked-pointer `best/` bundle.

### Numerical, replay and recovery acceptance

The initial optimization CUDA build and all **86 tests across11 acceptance groups passed**. Evidence is
`runs/prod/phase2-perf/acceptance/{report,summary}.json` and the per-group logs:

| Group | Passed |
|---|---:|
| Relation f64/equivalence and large-slot coverage | 20 |
| Span/pointer partitioning and eight-step chunk adjoints | 12 |
| Energy/guidance f64 values and adjoints | 5 |
| Scheduler and segmented document-energy reductions | 11 |
| Production replay / best-selection regressions | 2 |
| Source immutability | 2 |
| Optimizer/checkpoint resume | 4 |
| Loader and allocation-exclusion accounting | 18 |
| Project memory guard | 2 |
| Durable allocation recovery subprocess/progress tests | 3 |
| CUDA allocation budget | 7 |

The standalone CUDA proof retains the existing explicit `--skip zero_size_allocations` for the
previously documented driver null-stream issue. No numeric tolerance or original replay assertion
was weakened. An initial lib-test compile caught a missing optional journal field in the replay
fixture; that fixture was migrated and the full acceptance sequence then passed. The initial
compilation failure and its logs remain in `acceptance-compile-failure-1792143851/`.



The orchestrator separately changed host safeguards at the user's request; these are not project
guard settings and were not modified by the training scripts:

- `relex-memory-watchdog`: NVRM-OOM rule at **15% free** (about 19GB), TERM at **4%**, KILL at **3%**,
  REBOOT at **2%**. The project 27GB hard floor is roughly 8GB above the NVRM line.
- `earlyoom`: **`-m 3.75,3`**.
- `softhang-rebooter`: **4608MB**.

The NVRM override is documented in
`/etc/systemd/system/relex-memory-watchdog.service.d/30-dre-80gb-cuda-pool.conf`.
Its documented rollback, for that override only, is:

```sh
sudo rm /etc/systemd/system/relex-memory-watchdog.service.d/30-dre-80gb-cuda-pool.conf
sudo systemctl daemon-reload
sudo systemctl restart relex-memory-watchdog
```

The softhang override is `/etc/systemd/system/softhang-rebooter.service.d/30-dre-80gb-cuda-pool.conf`;
revert it by removing that file, then `sudo systemctl daemon-reload` and
`sudo systemctl restart softhang-rebooter`. The earlyoom backup is `/etc/default/earlyoom.bak-20261016`;
restore with `sudo cp /etc/default/earlyoom.bak-20261016 /etc/default/earlyoom` and
`sudo systemctl restart earlyoom`. Removing the NVRM override alone does not revert these settings.

Read-only inspection during the validation repair found both watchdog and softhang **active but in dry-run**:
their pre-existing `99-dryrun.conf` files set `RELEX_WATCHDOG_DRY_RUN=1` and `SOFTHANG_DRY_RUN=1`,
confirmed by `systemctl show -p Environment`. These configured host thresholds must not be described as
enforcing protection in that state. The orchestrator was notified; the training agent did not change those
overrides. Project allocator/guard thresholds remain enforcing and independent of the host daemons.






`scripts/remote.sh` excludes the entire `/runs/` tree from synchronization: it neither uploads local run files
nor deletes remote checkpoints/logs. The earlier `P /runs/` filter protected only the directory itself; a dry run
showed descendant checkpoints would be deleted during a sync. This was corrected before any production service
launch. The corrected dry run showed no run-file deletions. Historical remote tuning artifacts missing after
concurrent syncs are not usable as restart bundles; retained timing summaries are explicitly historical evidence.

### Native validation CPU bottleneck and shared-path repair

The first production observation reached optimizer step2350, then spent over40minutes in the216-document,
three-mode native validation without completing it. A15-second CPU profile attributed **53.98%** of sampled
CPU time to `ConstraintSolver::solve`, **20.84%** to `OntologyConstraints::soft_factors`, and7.49% to `memcmp`.
The service was explicitly stopped; the retained periodic latest at2337 loses less than15minutes of updates.
Evidence is `phase2-perf/native-validation.cpu.{data,txt}` and the interrupted observer archive.

The operator authorized search-limited exact projection, rather than changing losses, candidates, missing-label
semantics or native selection. The shared extraction/validation path now caches namespace compilation and
content-keyed relative soft factors, builds canonical factor groups without quadratic all-slot scans, and solves
independent CPU components on eight nice10-or-lower-priority workers. Full enumeration remains exact below
the configured65,536-assignment per-component **and per-document** budgets. A component exceeding either budget
retains the existing visible `fallback_size_limit` status and Level-1 independent labels. BFS/report ordering,
exact score accumulation and tie behavior are preserved. Work limits live in checkpointed `guidance` config;
an exact resume cannot change them. An explicit recorded phase2 restart may change only these projection limits,
not the other guidance settings. This is a historical projection policy; current solver limits and output semantics are in [the whole-triplet design](../triplet_diffusion_design.md#5-final-triplets-produce-entities-and-aliases).

The preceding guarded CUDA acceptance passed **38/38 tests across seven groups**:
11 constraint tests (including the729-assignment×20-score oracle, every soft-factor scope against an independent
quadratic oracle, aliases/exceptions, cache invalidation, total-budget fallback and4096collapsed pointer slots);
one indexed-BFS/order/tie test over127 rule-pattern combinations; three extraction/config/provenance tests;
two extraction/validation/resume regressions, including parallel posterior and calibration-row equality;
six energy FP64/finite-difference/adjoint tests;13span/pointer tests, including chunk adjoints and an independently
assembled detached rollout; and two FP64/extreme/nonfinite norm tests. All scopes exited0 without memory guard stops.
Those logs are archived under `phase2-perf/`; final post-audit acceptance is recorded below.
The original86-test optimization acceptance is not substituted for these checks.

The first, constraint-only repair removed the solver bottleneck but was not sufficient: the next full-validation trial still
hit its1200-second deadline without a complete evaluation. Its solver workers used about1second of CPU in total;
the main thread used912.5seconds. A second300-second CPU capture showed runtime/allocator atomics, soft-factor
construction/upload, RNG and logarithms rather than exhaustive solve as the remaining costs.

Final ranking had been passing one-hot candidate graphs through dense `E×R` by `R×R` energy multiplication.
The categorical ranking path now gathers the exact selected compatibility/local entries and computes the
canonical ordered sum on CPU in FP64, including exact integer-count soft features weighted in FP64.
Candidate-index ties are deterministic; soft training/guidance retain the fractional polynomial.
The context also caches uploaded static factor indices with a256MiB/16-entry LRU bound and full content/device
keys, avoiding repeated multi-million-term grouping/upload for identical proposed-entity banks. These changes
apply equally to validation and extraction. `DRE_VALIDATION_PROFILE=1` records per-document mode/timing/shape
without changing the graph or enabling the synchronized component profiler.

Document-level timing then exposed a separate masked-pointer expansion: provided mode completed216documents
in132.33seconds and proposed mode in301.54seconds, but only20masked-pointer documents consumed650.10seconds.
Resolved endpoint collisions made4032query slots induce enormous duplicate-pair soft-factor lists. Final
categorical ranking now computes their exact integer feature counts by canonical pair/anchor/label groups,
without merging query variables or dropping a term. Counted and expanded categorical factors share the same
canonical FP64 score order, covered by an independent oracle and thread-count equivalence tests.
The original soft path is retained for training and enabled per-step guidance. Posterior logarithms are reused
across candidates without changing RNG draw order. Native validation overlaps documents within eight nice workers,
including the solver, with per-call entity facts and immutable shared model/tokenizer state. Ordered aggregation
and the full extraction implementation remain common to validation and the CLI.

The first native-validation smoke stopped before loading weights because Burn's generated config deserializer
requires nonoptional fields even when their constructor has a default. The new document budget is therefore
an optional serialized field: missing means the old unbounded total budget; newly constructed configs and the
explicit restart record65536. A regression checks both paths. Original checkpoint bytes were not edited.
The pre-step failure is retained in `native-validation-65536-before-legacy-decode/`.

The production allocator snapshot at step2350 showed **43.050GB live in-use** versus **78.970GB pool reserved**;
the host query took0.72ms. These are post-update snapshots, not live activation peaks. This supports the pool-cap
interpretation without claiming a retrospective peak-live measurement.

Guarded acceptance, a full216-document validation timing, and the new source-checkpoint SHA are recorded by:

```sh
./scripts/remote.sh python3 scripts/phase2_perf.py validation-acceptance --validation-gates
./scripts/remote.sh cargo build --release --features cuda --bin prod_train
./scripts/remote.sh python3 scripts/phase2_perf.py native-validation-grouped-parallel \
  --native-validation --steps 1 --tokens 32768 --slots 16384 --chunk 2048 --timeout 1200
./scripts/remote.sh python3 scripts/phase2_perf.py native-validation-grouped-parallel \
  --validation-restart --operator-selected
./scripts/remote.sh python3 scripts/phase2_perf.py selected --start
./scripts/remote.sh python3 scripts/phase2_perf.py selected --monitor --minutes 30
```

The complete native216-document/all-three-mode evaluation measured **607.30seconds**: provided140.95,
proposed239.11 and masked-pointer227.05. This **misses the180-second target**. The operator explicitly accepted
the roughly10-minute ceiling and deferred a batched-extraction/encoder-scheduling redesign, rather than pruning
candidates, reducing modes or weakening selection. CPU document overlap cannot remove the serial CubeCL
submission/upload bottleneck. The trial reached its1200-second deadline while calibration was still serial;
the final calibration gates cover the subsequent parallel collector and same-weight reuse. The live observation
must demonstrate a real calibrated `best` commit.

The operator changed phase2 `eval_interval` **47→150 updates** to amortize the measured cost: about one native
validation per hour at22seconds/update, roughly15% validation overhead and about9phase2 validations. These are
planning estimates, not a guarantee of wall-clock cadence or an estimate including calibration/checked diagnostics.
All three modes and native masked-pointer F1 selection remain unchanged. This change, its reason, the target
waiver, source SHA, and80/27/30GB policy enter the recorded restart provenance. The source loader's actual
phase2 budget is retained and delivered tokens are subtracted; the original42.76M budget is not repeated.
Trials write only under `phase2-perf/` and remove their temporary checkpoint bundles after recording evidence.

### Initial optimized restart from2337 (later interrupted)

After the final calibration/replay gates passed, production restarted from the untouched retained2337bundle.
`phase2-perf/source-checkpoint.json` records every file hash, the parent2310provenance, accepted validation
ceiling, interval change, solver budgets, calibration policy and memory thresholds:

- Checkpoint directory SHA-256: `f3e80a08ab66d4786f4c36dc0a5af6f8e13c7d27b4fc908f1d2090fb2bde030b`.
- Manifest SHA-256: `94d286b6a0f57ae1420702f2a19d4c3c0be6ff8f916869ed91554cc43067b1de`.
- Model SHA-256: `4739f31e40dfe54aea1f746c065363f7ee2a472a89d523eec8e381567561cf27`.

The loader's saved phase2budget is42,793,971tokens, of which915,738were delivered at this source checkpoint;
the new recorded remaining budget is **41,878,233tokens**. Weights, Adam moments, loader positions, LR and
curriculum history are retained. Production keeps only atomic `latest/` and native-selected `best/` bundles.
The observer samples utilization/idle share and host memory every500ms, watches service restart count and
child replay events, and requires all216native documents/all three modes plus a calibrated phase2masked-pointer
`best` with verified calibration/report/model checksums before completing.

### Pointer feedback defect, exact-batch regression and resume from2361

The first optimized production observation stopped at optimizer input step2367 with a nonfinite FP32
global norm. No invalid update was applied; the retained periodic checkpoint was2361. A private mount
namespace bound an isolated copy onto the original production path, preserving the exact saved options,
LR schedule, seeds and corpus paths while writing only under `phase2-perf/`. Each diagnostic backward
stopped before applying the target optimizer update. The production directory was not modified by these probes.

The actual failing batch identity is
`fda4906189a44e2baa839fbb9160dc748229feff90549e588e3f2fec3bd22880`:
114 documents in11physical microbatches. The largest problematic layout is17rows×930padded slots=15,810,
below the16,384cap; the32,768setting is the logical **token** budget, not a32K-slot microbatch.
Relation/subject/object supervision masses were8548.25each, evidence935, so tiny fractional denominators
were not the cause. Microbatch1 had L2=7.32494e19; the other ten had L2 between0.0244and1.2279.
Every gradient element was finite, but summing its squared FP32 norm overflowed.

Separate backward passes on this same batch and weights gave:

| Weighted loss component | FP64 gradient L2 before repair |
|---|---:|
| Relation | 2.03525e19 |
| Evidence | 8.59308e19 |
| Subject/object pointer | 2.05770e19 |
| Span proposer | 0.360502 |
| Energy ranking | 1.24393 |
| Full objective | 7.32494e19 |
| Separate sampled self-conditioning loss | Not present in the masked-pointer branch; feedback was the unrolled state path |

Energy ranking does not backpropagate through the denoiser in this objective, and categorical grouped-count
factors are inference-only; training retains the soft-factor path. The deployed softplus clamps the inactive
exponential branch, and relation/pointer/evidence CE uses log-softmax rather than `log(underflowed_probability)`.
These suspects were not addressed by suppressing losses, gradients or data. The recurrent evidence feedback
was isolated instead: relation-loss adjoint norms at chain iterations1/2/3/4/8 were
0.1643/49.01/5490.78/972192/2.03525e19.

The checkpoint explicitly sets **`train.denoiser.detach_between_steps=true`**, but pointer training had never
accepted or honored that flag. Annotation training already did. Both pointer-training callers now forward
the existing setting; true detaches relation/evidence and subject/object intermediate state after transitions.
All eight losses, pointer masks, source/value-bank gradients and step embeddings remain trained. Explicitfalse
still supports the fully differentiable chain. No inference transition or configured loss weight changed.

On the old2367weights, honoring the flag changed the forward objective only from9.34236089885to9.34236131608
(4.17e-7FP32 association difference) and reduced L2 to79.928. That is still an outlier: the old weights include
the preceding incorrectly trained updates. Replaying the **entire corrected trajectory from2361** produced
prior update norms3.863,5.368,2.960,3.440,2.084,2.240 and **11.39546 at the same failing batch**, with no
NaN/Inf gradients. This is the resume trajectory, not evidence that the old2367weights immediately become normal.

For completeness, per-parameter-group FP64 L2 values are below. The right column is the corrected
2361→2367trajectory on the same logical batch; its six preceding updates are intentionally corrected too.

| Parameter group | Buggy2367weights/path | Corrected trajectory |
|---|---:|---:|
| denoiser.evidence_end_field | 2.82927e18 | 5.25022 |
| denoiser.evidence_end_key | 3.59736e19 | 2.90323 |
| denoiser.evidence_end_mask | 1.32760e18 | 0.028506 |
| denoiser.evidence_end_query | 4.12384e19 | 2.61906 |
| denoiser.evidence_source | 3.80384e18 | 7.90780 |
| denoiser.evidence_start_field | 9.06673e17 | 2.19907 |
| denoiser.evidence_start_key | 3.74808e15 | 1.97090 |
| denoiser.evidence_start_mask | 1.36057e18 | 0.030165 |
| denoiser.evidence_start_query | 3.60874e15 | 1.69216 |
| denoiser.graph | 4.14090e19 | 2.39777 |
| denoiser.head_norm | 2.34895e18 | 0.300806 |
| denoiser.object_field | 9.00276e17 | 0.235058 |
| denoiser.pointer_head | 1.71023e18 | 1.20342 |
| denoiser.query_norm | 2.40778e18 | 0.166405 |
| denoiser.relation_field | 8.72844e17 | 0.020792 |
| denoiser.relation_head | 5.17928e13 | 1.11420 |
| denoiser.relation_labels | 1.54883e14 | 0.007393 |
| denoiser.relation_mask | 1.36087e18 | 0.029424 |
| denoiser.sparse_global_attention_1 | 1.66391e19 | 1.03696 |
| denoiser.sparse_global_attention_2 | 1.81682e19 | 1.24011 |
| denoiser.step_embedding | 1.93831e18 | 0.026935 |
| denoiser.subject_field | 8.91193e17 | 0.226067 |
| energy.interaction | 1.19665 | 1.16867 |
| energy.local | 0.339706 | 0.334867 |
| energy.rule_weights | 0 | 0 |
| span_proposer.end | 0.285298 | 0.282894 |
| span_proposer.start | 0.220379 | 0.219084 |

Top ten tensors by maximum absolute gradient in the failing backward:

| Tensor | Maximum \|g\| | Flat index |
|---|---:|---:|
| denoiser.evidence_end_query.weight | 6.76982e17 | 189505 |
| denoiser.evidence_end_key.weight | 5.52576e17 | 246116 |
| denoiser.graph.update_in.weight | 5.15936e17 | 189660 |
| denoiser.graph.value.weight | 4.80392e17 | 189687 |
| denoiser.head_norm.gamma | 4.48584e17 | 44 |
| denoiser.query_norm.gamma | 3.81894e17 | 498 |
| denoiser.graph.output.weight | 3.16496e17 | 150307 |
| denoiser.sparse_global_attention_1.output.bias | 2.72391e17 | 249 |
| denoiser.graph.update_out.weight | 2.63239e17 | 233251 |
| denoiser.graph.norm.gamma | 2.61996e17 | 404 |

The norm reducer also has a max-scaled fallback when the ordinary FP32 sum overflows. It preserves configured
global-norm clipping for large **finite** gradients and still rejects actual NaN/Inf. It is not used as a substitute
for the detach fix. FP64/extreme-value/nonfinite tests cover clipping at1.0and0.25; the common finite path is unchanged.
The detached pointer regression compares an independent eight-step rollout, unchanged forward values,
source-feature adjoints, every step embedding, one-step equality and retained explicitfalse full autodiff.

Reports: `exact-nonfinite-replay/{component-gradients,chain-gradients,feedback-detach-regression,fixed-trajectory}.json`.
The old-boundary probe's≤16criterion failed at79.928; the corrected2361trajectory passed at11.39546.
Raw metrics and checkpoint hashes remain in that artifact directory; temporary isolated model/optimizer
copies and all source-level diagnostic overrides/probes were removed after recording the evidence.

The operator requested rewind to2310only if its original directory SHA
`008e654d5d00e12720b6b276d7ccf00b8233987f2d1caa74f63e6f8f90805d14` could be verified. No such copy was found.
The old `phase2-batching/tokens-32768/latest` has identical model/config/tokenizer bytes but different
optimizer/resume digests and directory SHA`13216c1c…`; it was not substituted for a verified original state.
Local bundles, remote runs and temporary directories were searched; the checkpoint/workspace-backup
directories were empty, and the separately preserved pilot has different weights.

Per the explicit fallback decision, the exact resume retains **51 prior undetached updates after the2310
boundary**; that boundary's original metadata already records one early phase2update. This quality/provenance
limitation is recorded rather than silently claiming a clean phase2rewind. The resumed2361bundle hashes are:

- Directory: `6ecd96d2b97eb9260820f94dede510dd493b719c355a11382673a8554e460b08`.
- Manifest: `44c10389aeaf11f0da00e8fedb45a573a5e08e80b375277a0b96fe36930fbf16`.
- Model: `b52c68954d8bd625d5309faecdd380d6adbf01b98e86ee217ed4317d194fd7df`.

The corrected2361launch reused the original recorded phase2restart options and LR schedule **without another
reschedule**, preserving Adam, loader state and remaining budget. It later stopped on a lowercase allocator
refusal missed by the old panic classifier; systemd had restarted it once before the explicit stop.
No completed native validation or calibrated best is claimed for that interrupted attempt.

### Final allocation and exact-restart audit

The final recovery path recognizes typed/display/debug allocator refusals case-insensitively, including
`out of device memory allocating ...`. A device-wide `sync()` does not inspect failed buffers; production now
checks actual backward/accumulated gradient handles before releasing physical-microbatch attribution.
A recoverable failure persists a strictly smaller document partition and replays in a fresh child. An
irreducible single document is skipped only with its hash/reason and the existing counted-skip accounting.

After AdamW, production checks every updated parameter handle before committing the step. The updated
parameters depend on both newly computed first/second moments and the weight-decay parameter read, so their
buffer errors cover failed moment allocations too, without copying optimizer state to CPU. This check clears
document attribution: optimizer failure stops with78 and cannot exclude an innocent document.

Explicit new restart requests select and checksum their named bundle even when output/latest exists;
identical already-applied requests resume newer latest progress. Restored loader tokenizer paths are rebound
to the selected bundle's verified tokenizer, never a historical filesystem path. Shrinking token batches
drains a larger restored pending pool using saturating capacity arithmetic. Production honors the configured
gradient-clip norm and rejects the unsupported `lngram_tables_reference_rule=true` option.

The same audit canonicalized byte-fallback/NFC proposal pooling boundaries, deduplicated raw evidence
alternatives that map to the same token span (including regenerated pending records), and made final
categorical energy ranking canonical FP64. Shared extraction/validation and calibration-policy provenance
include the final ranking and mention-adjusted NO_RELATION policy. Pointer refinement rejects randomized
or non-unrolled incompatible training configurations rather than silently ignoring them.

The fused Select fix respects non-unit index strides in both gather branches. Its dedicated Spark CUDA
regressions passed5/5 before integration. The required attention repair stores FP32 maximum/normalizer
separately in private `[B,H,T,2]` activation statistics, reconstructing probabilities as
`exp(score−maximum)/normalizer`; no model parameters, checkpoint schema or configuration changed.
Hunt2Fixes's guarded CUDA acceptance passed19cases: four extreme-score checks (including equal eligible
keys), five relay tests, one tiny backward, two forced-grid-split, two BF16 and five lengths100–4097.
Evidence is `phase2-perf/hunt2-lse/acceptance.json` plus `extreme-negative-corrected.log`. The first extreme
compile failure is retained separately; corrected checks used a fresh kernel-cache environment.

The final exact-resume source is next step2383 (the last valid periodic checkpoint from that corrected
trajectory), retaining its saved LR schedule rather than adding another phase2restart schedule change:

- Directory SHA-256: `989a7d5abd7e1d46ef3fc327dbf6e2b108000937c486020175c8a276d39c5d0e`.
- Manifest SHA-256: `5c5122e3f8c579c647eabf0f5a63819e13806ca05d40084f8019eb8d23f02f52`.
- Model SHA-256: `4820d92e79a66a8bd8d1aba0064423f4286ad59d35da9336164c92a528daf07a`.

The user explicitly accepted continuation from latest2383 despite the retained51updates during
2310–2361that used the undetached pointer path and were clipped to norm1.0. The configured detach policy
is fixed from2361onward. This acceptance is recorded in restart provenance, not presented as a clean rewind.

`phase2-perf/source-checkpoint.json` contains all file digests, inherited51-update limitation, cap/guard policy,
final repairs and the acceptance report path. The interrupted attempt's source/launch/options/samples are
preserved in `production-observation-lowercase-oom-1792165878/`; historical service restarts are not erased
from that evidence. The next launch records prior service state before resetting the per-launch counter.

The first post-audit guarded integration run passed **101 tests in14 groups** (119.28GB minimum
MemAvailable,5.38GB maximum host cgroup peak, no guard stops). Groups: constraints11, relation-library19,
extraction/guidance3, exact replay/source/tokenizer7, energy8, pointer/span13, norm2, loader20,
recovery7, launcher3, config3, explicit backward refusal1, native-best policy3 and explicit optimizer refusal1.
The two ignored CUDA refusal parents were each run separately with `--ignored --exact`; their actual
embedding-backward and AdamW allocation refusals passed, rather than merely being counted as ignored.
This run precedes the newly requested attention LSE repair; post-LSE acceptance is recorded separately.

Post-LSE integration then passed **101/101 tests across14 groups**, with minimum MemAvailable
**119,142,682,624bytes** and maximum host cgroup peak **5,635,346,432bytes**. No guard stopped a scope.
Evidence is `phase2-perf/validation-acceptance/{report,summary}.json` and per-group logs; the preceding
101-test run is retained in `validation-acceptance-before-lse-1792166390/`. The source report records
the exact acceptance SHA and production executable SHA
`ca801166f0778456a791e6654d947de4477d94e1d4a26093ae9c32db2342859c`.

The stronger optimizer witness passed conclusively within the operator's30-minute time-box. A real
AdamW update first refuses both moment allocations under a2,000,000-byte cap with a1,920,000-byte held
blocker. Both returned moment buffers report OOM and no backing allocation. The blocker is then freed,
allocator cleanup proves ample headroom, and a second real update consumes those failed moment tensors.
Its updated parameter still reports OOM **without any new allocator-refusal diagnostic**. Thus the check
observes inherited moment errors, not merely an independent refusal to allocate the updated parameter.
`finish_optimizer` exits78 before a step commit, with byte-identical recovery journal and no document
exclusion. The earlier in-place-identity attempt intentionally failed (id8versus0); it was not relaxed
into false proof. No burn-optim vendoring or per-step optimizer-state host copy was introduced.

The production unit now uses fresh `CUBECL_ENVIRONMENT=dre-phase2-lse-final-20261016`,80GB cap,27GB
reserve,74G/80G host limits and no swap. `launch.json` records launcher PID1725718, active state and
NRestarts0, plus the prior stopped service's one historical restart. The original saved restart options
are reused exactly, including eval_interval150; there is no new LR reschedule.

```sh
./scripts/remote.sh env CUBECL_ENVIRONMENT=dre-phase2-lse-final-20261016 \
  python3 scripts/phase2_perf.py validation-acceptance --validation-gates
./scripts/remote.sh cargo build --release --features cuda --bin prod_train
./scripts/remote.sh env CUBECL_ENVIRONMENT=dre-phase2-lse-final-20261016 \
  python3 scripts/prod_service.py install --config runs/prod/options.json
./scripts/remote.sh python3 scripts/phase2_perf.py selected --start
./scripts/remote.sh python3 scripts/phase2_perf.py selected --monitor --minutes 30
```

Acceptance was resumed by recorded group after the strict-alias witness was replaced; already-passing
post-LSE crate groups were not rerun. `report.json` retains all14 guarded commands/results in canonical
order; rejected attempts remain in separate logs/JSON.

### Completed corrected phase-2 observation

The observer ran **2,210.40seconds (36.84minutes)**,2026-10-16T16:16:14.98–16:53:05.38UTC, through
17updates2384–2400, full native validation and the calibrated best commit. Launcher PID1725718 stayed
active/running with **NRestarts0 and zero child allocation replays**. Final service inspection confirmed the
same PID/state. No allocation-exclusion journal was needed. Production contains only `latest/` and `best/`
as manifest-bearing checkpoint directories; latest committed2399and native-selected best committed2400.

| Measurement window | Tokens/s | GPU mean | Zero-util share | CUDA backing peak | Min MemAvailable |
|---|---:|---:|---:|---:|---:|
| Original32K-token baseline | 334.09 | 29.5% | 50.0% | 30.2GB | — |
| Selected same30-batch finalist, before objective/audit repairs | 1,507.09 | 41.0% | 33.2% | 77.948GB | 40.694GB |
| Corrected production, all17updates | 572.33 | 30.24% | 44.71% | 78.426GB¹ | 40.392GB¹ |
| Corrected production, last8updates (descriptive only) | 1,136.72 | 32.65% | 42.39% | — | — |
| Full36.84-minute observation, including validation/calibration | 251.22 | 30.77% | 26.85% | 78.426GB | 40.392GB |

¹Memory values cover the whole observation, not a separately measured training-only peak/minimum.
The controlled30-update selection achieved4.51×baseline; the corrected final8updates achieved3.40×,
but the **whole17-update production rate did not meet2×**, and GPU mean above60% remains unmet.
The first update took210.26seconds and other early updates61–138seconds in the fresh cache environment;
the final8totaled230.07seconds. These differently shaped short windows are not a new controlled selection
or proof of a steady-state ceiling. All initial slow updates remain in the aggregate. CPU launch/allocator
work and first-use compilation remain the observed profiling limits; no padding, pruning or loss reduction
was used to raise utilization.

Observed heaviest batches, with500ms MemAvailable samples:

| Step | Slots | Seconds | Minimum MemAvailable during step |
|---:|---:|---:|---:|
| 2400 | 31,537 | 43.98 | **40.392GB** |
| 2391 | 31,275 | 57.56 | 72.813GB |
| 2388 | 25,902 | 117.04 | 75.983GB |
| 2390 | 25,635 | 48.72 | 75.472GB |
| 2387 | 12,482 | 137.73 | 94.028GB |

At the post-update2400snapshot, live tensors occupied **19.060GB** versus **57.904GB runtime pool
reservation/backing**; the host report took0.319ms. The run's backing high-water was78.426GB, not a peak-live
measurement. The minimum40.392GB stays above32GB qualification,30GB checkpoint stop and27GB hard reserve.

Full native216-document evaluation completed in **740.03seconds**: provided entities138.70s/F1**0.269913**,
proposed entities308.89s/F1**0.00283487**, masked pointer292.26s/F1**0.00269179**. It retained all three modes
and native masked-pointer selection. This actual12.33-minute validation exceeds both the original180s target
and the earlier607s trial; the operator had accepted the approximately10-minute ceiling rather than a batched
extraction redesign. The evaluation-to-best interval was **468.79seconds**, including native calibration
collection/fitting and atomic best serialization. Calibration is only fitted for a new selected best.
These measured costs are additional to optimizer throughput and make the earlier15% overhead a planning
estimate, not an observed all-inclusive duty cycle.

`best/` at2400contains native-validation calibration format2, **24 temperature fits**, matching model/report
checksums and policy provenance:

- Model SHA-256: `8407d95c5d4dc05647aa4aec056e1f6c343d618d6cc06a396f04ba44c1e6ef00`.
- Posterior-policy SHA-256: `4087b4c007d0dda9f837d49e2c6c4c141d70c4ed7a0fa14333a0c73396e7b156`.

**Gradient-quality warning:** no NaN/Inf appeared, but raw finite global norms still spiked at2391
(**956.97**),2393(**655.65**) and2396(**11,887.94**); the other14observed updates ranged1.42–9.82.
Configured norm1.0clipping remained active. These are not claimed to be reduction artifacts or normal
gradient stability, and the orchestrator was notified. The user accepted continuing the retained51legacy
updates; that acceptance is not represented as a diagnosis or acceptance of these new outliers.
The service remains running; low early extraction F1 is reported, not presented as a quality target met.

Evidence: `phase2-perf/monitor.json`, `production-observation-summary.json`,
`production-step-attribution.json`, `production-selection-evidence.json`, `production-gpu.csv`,
`production-host-memory.json` and the append-only production metrics/service log.


## Historical commands before EXP-004

The production tokenizer and CUDA component checks are complete. Never start a second GPU executable on the Spark.
The user has disabled the former llama/GLiNER GPU services; do not restart them. The GPU is no longer shared, but
the 80GB aggregate CUDA allocation cap and 27GB system reserve remain mandatory.

The orchestrator selected **true FP32** for the production run: CUDA's validated BF16-mixed policy measured
23.706729 s versus 13.029763 s for FP32 encoder forward+backward at B=4, T=2048 (**1.82× slower**).
Mixed BF16 remains available, with FP32 fallbacks for components that failed their f64 checks, but using it would
work against the requested throughput goal. The FP32 matmul vendor patch prevents silent TF32 promotion.
These are historical tuning observations, not native mixer certification.
Trials recorded a synchronized per-stage encoder forward profile at the second
baseline step, plus synchronized encoder/relation/backward timings for representative steps of each
phase. Stage timings exclude backward and synchronization can change fusion. Selection now uses **all observed
source batches**, including expensive Re-DocRED batches, rather than discarding the first two as warm-up.

The final v4 retune uses `throughput_only: true` **only in explicitly marked trials**: it measures the identical
encoder/proposer/pointer/energy training objective without repeating separately checked validation/calibration
work in every short trial. It still saves the resumable latest bundle. Production rejects this flag before any
device initialization and uses normal periodic extraction validation and calibration; a CPU regression checks
that restriction. Evaluation/checkpoint overhead is not mislabeled optimizer throughput.
Fresh kernel cache environment after the fusion-select index fix:
`CUBECL_ENVIRONMENT=dre-prod-v4-fusion-select-fix-k617-20261015`.

```sh
./scripts/remote.sh cargo build --release --features cuda --bin prod_train
# All finalists must complete 30 identical updates within the 72GB / 32GB qualification rule.
./scripts/remote.sh env CUBECL_ENVIRONMENT=dre-prod-v4-fusion-select-fix-k617-20261015 python3 scripts/phase2_perf.py final-80gb-slots-16384 --tokens 32768 --slots 16384 --chunk 4096 --steps 30 --timeout 1200
# After comparing finalists, pass acceptance, select the measured winner, then use:
./scripts/remote.sh env CUBECL_ENVIRONMENT=dre-prod-v4-fusion-select-fix-k617-20261015 python3 scripts/phase2_perf.py acceptance --gates
# --select requires the actual winning trial label; --start requires its provenance.
./scripts/remote.sh python3 scripts/phase2_perf.py production --start
./scripts/remote.sh python3 scripts/phase2_perf.py production --monitor --minutes 30
./scripts/remote.sh python3 scripts/prod_service.py status
./scripts/remote.sh python3 scripts/prod_service.py stop
```

Tuning runs are serial,
use real data and finish/kill each subprocess before the next trial. Every trial runs in a user systemd scope with
MemoryHigh=74G, MemoryMax=80G and MemorySwapMax=0; an external 250 ms MemAvailable watcher terminates only that
scope below **32GB**. Per-trial logs record minimum system-available memory, kernel cgroup memory peak and process
RSS peak. Current phase-2 logs/checkpoints live under `runs/prod/phase2-perf/`. Historical phase-1 logs remain
under `runs/prod-tuning/`. Options change only through an explicitly recorded `phase2_restart`;
ordinary exact resume still rejects unrecorded changes. The historical 48-hour estimate used measured phase step/token
throughput plus 10% slack; actual evaluation/checkpoint time and data-length variation affect completion time.

Service: `dre-prod-training.service`, `systemd --user`, Restart=on-failure, Nice=10, CPUWeight=20, IOWeight=20,
MemoryHigh=74G/MemoryMax=80G, MemorySwapMax=0. Metrics JSONL, service output, options, tuning measurements and
service logs live in `runs/prod/`. GPU utilization uses nvidia-smi every30seconds; aggregate CUDA backing-page
current/peak counters refresh every optimizer step without a driver call. GB10's driver does not report
`memory.used/total`; system MemAvailable, process RSS/HWM and CPU scope peak remain separately named.
Use `--no-probes` while all former shared GPU services are disabled by the user; do not restart those services.

An in-process memory thread samples every second, requests a boundary checkpoint/stop below **30GB**, and uses
a direct exit(75) below the **27GB** reserve. The vendored CUDA allocator enforces an aggregate process backing-page
cap of **80GB across all CUDA streams** and checks MemAvailable minus each requested allocation against 27GB
**before calling CUDA**. Environment settings may only tighten these limits:
`DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000`, `DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000`. Allocation uses Sync, avoiding
unaccounted CUDA asynchronous-pool retention. The independent host safeguard changes are documented above.

Physical batches cap both padded B×T and B×M: defaults 8192 padded tokens, 2048 padded relation slots and 512 slots
per packed row. Rows are bucketed by token/candidate shape. Documents exceeding a row target remain whole in
one-document **rows**, but similar rows are grouped under the physical B×T/B×M caps. Only a document individually
exceeding a physical cap requires a standalone plan. No entity pair, label or document is truncated. Relation and
evidence loss denominators are accumulated separately across physical groups, then gradients are globally clipped
once before one optimizer update. Resume v3 stores all limits plus required policy `token_candidate_rows_v2`;
experimental checkpoints lacking the policy are rejected instead of changing their physical RNG partition silently.

## Preparation and checkpoint checks

- Real prepared corpus: 35,221,325,018 bytes; checked diagnostic directory: 11,491,166 bytes (`du -sb` on Spark).
- CPU-only inventory command:
  `./scripts/remote.sh timeout --kill-after 5 600 target/release/prod_train --prepare-data runs/prod-tuning/inventory-options.json`
  completed in **109.727818 s**, discovering **942 labels including NO_RELATION** and priming checksum-keyed metadata.
  This cold corpus scan is outside the timed GPU trials.
- Production tokenizer: **131072 pieces**, model SHA-256
  `84b3a1e92342bfc6792fed0b2caa601a6039765c7ac345ab80171e6381b24907`.
  TokenizerCorpus reported successful real training/runtime checks; model/config are installed in `models/tokenizer/`.
- Final v3 CUDA optimizer/atomic-checkpoint regression:
  `env DRE_TEST_GPU=1 cargo test --release --features cuda --test integration production_checkpoint::production_optimizer_and_atomic_bundles_resume_exactly_cuda -- --ignored --exact --nocapture --test-threads=1`
  through `scripts/prod_tune.py::run_guarded` — **1 passed, 0 failed, 3.96 s** in the 70G/65G scope with the
  70 GB allocator cap, 30 GB reserve and active 35 GB stop watcher. Minimum available **111,876,886,528 bytes**;
  scope peak **5,885,014,016 bytes including the Cargo build**.
  The command above uses the current CUDA test name and opt-in. The recorded result predates that rename;
  `production_optimizer_and_atomic_bundles_resume_exactly` now exercises the same Adam/checkpoint continuation in an isolated ndarray process without a GPU. The child sets `BURN_DEVICE=ndarray` because Burn materializes restored optimizer tensors on its default device before moving them to each parameter's device.
  The regression checks persisted parameter IDs/Adam moments, bit-identical next optimizer update, atomic latest
  replacement, retained best, exactly two committed bundle directories and optimizer-checksum corruption rejection.
  Primary output: `runs/prod-gates/checkpoint-final-v3.log` (local retained log).
- CPU checks exercised: production loader **8/8** (ProdData), physical packing/serde **13/13**, persistent
  self-conditioning **1/1**, safety/metric/weighted-supervision accounting **4/4**. Root production executable checks
  (default and CUDA features) and control-script syntax checks succeeded.
- Preparation health baselines: classifier HTTP 200 in **43.36 ms**, GLiNER HTTP 200 in **6.82 ms**, published
  vision-llama HTTP 200 in **3.793 ms**. The first attempted vision port 8080 was not published; Docker inspection
  found its actual host port **18080**. That historical baseline predates the user's shutdown of that service;
  current probes deliberately omit it.

## Tuning failure and corrected implementation

Initial FP32/chunked-scan trials are retained at `runs/prod-tuning/20261015T052934Z/`. Row-target512/documents8 and
16 finished, but the documents32 trial completed baseline step4 then exhausted unified memory before its first
denoiser step. Kernel NVRM NV_ERR_NO_MEMORY entries occurred at local07:33:35,07:41:37 and07:41:43; the existing
machine safeguard rebooted the Spark at07:48:11. No multi-day production service had been installed or launched.
Explicit cleanup targeted only this assistant's tuner/training trial processes; none survived the reboot.

The documents16 phase-2 trace identifies the problem: one batch with **5 Re-DocRED documents,1386 native candidate
pairs (1428 total),4391 tokens** took **91.361 s**, and available memory fell from **97.29 GB to47.23 GB**. Neighboring
20/48-slot batches took3.928/7.797 s. Its originally printed172.53 phase-2 tokens/s excluded the heavy batch as a
warm-up and is **not representative**; all four observed phase-2 batches give approximately **68.0 tokens/s**.
The production graph path gathered K/V into edge-by-channel arrays; batch M/degree padding and full-horizon8
autograd retention amplified that storage. Loader prefetch stores CPU record references and is not the source of
the tens-of-GB GPU expansion.

DenoiserFix replaced that path with exact CSR-neighbor attention retaining projected Q/K/V, indices and FP32 LSE,
and recomputing gradients rather than keeping expanded edge/channel arrays. Root training now uses the physical
token/slot planner, correctly weighted physical-gradient accumulation, hard allocation limits, independent memory
guards and scoped limits described above. Local root safety/accounting tests pass4/4 and the executable check
passes. The new CSR CUDA gates precede any fresh guarded tuning. No final safe throughput choice, planned end
time, service launch or first-hour observation is reported before those measurements actually exist.

## Guarded performance diagnosis

The first corrected CSR grid (`runs/prod-tuning/20261015T063329Z/`) completed all seven trials without a memory stop.
Its best observed row-target1024/documents32/accumulation2 setting measured **433.71 phase-1 tokens/s** and
**174.05 phase-2 tokens/s**, with **95,578,112,000 minimum available bytes**, **4,172,939,264 scope peak bytes** and
**1,811,451,904 process RSS-peak bytes**. Those are all-source measurements, not the discarded tiny-only warm subset.

A larger-cap trial completed at row-target512/documents64/accumulation1: **428.04 /285.56 phase-1/phase-2 tokens/s**,
minimum available **96,147,853,312 bytes**, scope peak **4,130,430,976 bytes**. The superseded remaining grid was
terminated through its own SIGTERM/scope cleanup while the final row-grouping correction landed.

A 15-second active NVML trace had fourteen idle GPU samples and one96% sample. CudaPort's brief read-only gdb
snapshot found the host fusion worker doing ReduceBroadcastedFuser/TraceOperationFuser analysis and FuseOp-vector
reallocation while the driver worker slept—not a sampled malloc or compilation stack. The old planner created
33 physical microbatches for long sparse rows544–704 tokens because every above-target document was forced into
its own plan. The final CPU regression preserves all33 documents but groups them into **6 physical batches**
under16K-token/8K-slot caps; the full planner suite passes **16/16**. `cubecl.toml` also enables compiled-kernel
persistence for cold starts/restarts; it does not pretend to remove warm host-fusion analysis.

The policy-tagged v3 CUDA checkpoint regression was repeated after that cutover: **1/1 passed in4.25s**,
minimum available **111,651,074,048 bytes**, scope peak **5,211,017,216 bytes including Cargo**. Retained log:
`runs/prod-gates/checkpoint-final-policy-v2.log`. Final grouped-row throughput measurements determine the launch
choice; no multi-day service has been started at the time of these diagnostic records.

## Kernel rollback check before the feature hold

Kernel `6.17.0-1032-nvidia`, driver `580.178.04`, restored `CmaTotal=128MB`, fresh
`CUBECL_ENVIRONMENT=dre-cuda-k6170-driver580-csrstride-v2-20261015`.
The guarded row512/docs64/accumulation1 trial reported exit0: phase1 **338.11 tokens/s**, phase2
**241.94 tokens/s**, minimum available memory **105.15GB**, cgroup CPU-memory peak **5.06GB**.
These include fresh-environment cache warm-up and are not directly comparable with the earlier warm-cache winner.
The docs128 trial reported exit0 but emitted no usable phase summary, so it is not a throughput candidate.
The remaining accumulation trial was stopped with SIGTERM after the user held launch; its scope and owned remote
training process were cleaned up, and the Spark GPU was released for feature acceptance checks.
CPU cgroup/RSS peaks do **not** measure unified CUDA backing allocations. New metrics expose allocator committed/
reserved current and peak bytes separately; the next feature-complete trials must record those peaks.

## Integrated checkpoint and curriculum checks

The guarded Spark CUDA atomic checkpoint regression passed **1/1 in8.85s** (18.55s build), with minimum
MemAvailable **120190963712 bytes**, CPU cgroup peak **5219999744 bytes**, and no guard stop. It covers exact
optimizer next-update equality, latest/best rotation, phase2 calibration checksums, rejection of test-split fitting
without replacing committed best, and removal of stale calibration on an uncalibrated replacement.
Evidence: `runs/prod-gates/calibrated-checkpoint.json` (local run evidence, deliberately not rsynced).
Local CPU loader tests passed14/14 after scaled-budget integration; packing passed16/16. The token-budget phase
regression passed1/1 and final root CUDA `cargo check --release --bins --tests` passed3.21s. Python scripts compiled.
These checks do not establish training stability: the separate real-slice feature pilot reported CUDA error700
at a guidance host-read synchronization after step64, under investigation by the feature owners. Production and
feature-complete throughput selection remain on hold; no multi-day start/end time is reported.

## Review-fix acceptance

The final guarded Spark CUDA review run passed the extraction/validation equivalence and full
pointer/proposer/energy resume regressions **2/2 in72.46s**, the pointer suite **10/10**, optimizer resume **1/1**,
calibration overrides/applicability **1/1**, CLI **1/1**, and checkpoint roundtrip **1/1**. The roundtrip compared
**425 parameter tensors bit-for-bit**, with identical in-process and fresh-process final distributions.
The resume regression saves after two real prepared-data updates, restores model/Adam/loader/schedule state,
and requires identical next-step component losses and every parameter. The historical fixture retained
the full production-width512 encoder. Native validation mention IDs and guidance facts both use
`e{native_id}`; the regression exercises their checked ID/order contract.

CudaPort executed these GPU groups serially with fresh CubeCL environments, timeout600, and systemd user scopes
`MemoryHigh=65G`, `MemoryMax=70G`, `MemorySwapMax=0`. Xids remained **4→4**. The final root group recorded minimum
MemAvailable **120669134848 bytes**, cgroup peak **1391050752 bytes**, and no guard stop.
Evidence on the Spark: `runs/cuda-fusion-fault/review-root-review-final-result.json` and
`review-root-review-final.log`; the other passing groups are in `review-results.json` and `review-*.log`.
The final root report supersedes the earlier invalid-width/ID fixture attempts retained in those logs.

Local CPU review checks passed calibration10/10, checkpoint policy/schedule3/3, loader14/14, packing16/16,
loss-denominator/scoring2/2, pointer/evidence CPU3/3, ordinary schedule2/2 and dre-text6/6.
Default and CUDA-feature root test-target compile checks passed. These are correctness checks, not new
production-throughput or extraction-quality measurements.


## Final feature-complete v4 throughput selection

Current normal root binary, CUDA FP32, chunked scan and fusion enabled with the checked logical-index modulo
fix. All seven guarded trials completed successfully, eight optimizer steps each (four per phase), using real
production-tokenizer records and the full proposer/pointer/energy objective. Physical caps were16384 padded
tokens and8192 padded slots, with2048 slots per row. Every trial retained at least73.68GB MemAvailable.

| Row target | Documents | Accumulation | Phase1 tokens/s | Phase2 tokens/s | CUDA backing peak GB |
|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 1 | 48.90 | 33.67 | 4.76 |
| 512 | 16 | 1 | 359.85 | 115.46 | 4.01 |
| 512 | 32 | 1 | 555.80 | 112.60 | 22.91 |
| 512 | 64 | 1 | 664.15 | 320.64 | 24.85 |
| 512 | 64 | 2 | 693.63 | 372.51 | 47.12 |
| **512** | **128** | **1** | **759.73** | **430.87** | **40.56** |
| 1024 | 128 | 1 | 688.14 | 358.98 | 44.21 |

GB here means decimal bytes/1e9, not GiB. The first small trial includes fresh-environment compilation; no
heavy source batches were removed from any reported rate. Source draws and physical shapes vary by document
batch size, so these short measurements are not controlled quality comparisons. The two128-document row-length
trials have equal observed phase token counts;512 wins both phases and uses less memory.

**Selected:** row512,128 documents, accumulation1, six loader workers. Equal-token two-phase harmonic throughput
is549.88 tokens/s. Peak successful CUDA backing allocation was40557225472 bytes; minimum MemAvailable was
80614318080 bytes. CPU cgroup peak was3182997504 bytes and process peak RSS1574055936 bytes; these are separate
from CUDA allocations. That historical launch used a70GB cap and30GB reserve; the exclusive-Spark policy above supersedes them.

Measured48h schedule: phase1=42758607 tokens (35632172 silver warm-start +7126435 consolidation), phase2=42758607
all-source tokens. Estimated4248 optimizer steps, phase1 estimate1489, linear warmup212 steps, periodic evaluation
every47 steps and latest checkpoint every15minutes. This is the **scaled5:1 curriculum**, not500M+100M completed.
The estimate includes10% time slack, but complete extraction evaluation/calibration costs were not included in
the optimizer-only trials and can extend wall time.

Evidence directories: `runs/prod-tuning/20261015T112047Z/` and `runs/prod-tuning/20261015T114358Z/`.
The chosen normal production options are `runs/prod/options.json`; `throughput_only` defaultsfalse there.

## Launch and operations

Confirmed launch record:2026-10-15T11:57:15.757035+00:00. Estimated end:
2026-10-17T11:56:18.227539+00:00 (172742.47s measured schedule). The initial unit-file start attempt was rejected
before executing training because `WorkingDirectory=` incorrectly used command-token quotes; the writer now
uses the path-valued setting directly. The corrected unit passed `systemd-analyze --user verify` before start.
This was not a model-process crash or training restart.

```sh
./scripts/remote.sh env CUBECL_ENVIRONMENT=dre-prod-v4-fusion-select-fix-k617-20261015 python3 scripts/prod_service.py install --config runs/prod/options.json
./scripts/remote.sh python3 scripts/prod_service.py start --no-probes
./scripts/remote.sh python3 scripts/prod_service.py watch --minutes 60 --no-probes
./scripts/remote.sh python3 scripts/prod_service.py status
./scripts/remote.sh python3 scripts/prod_service.py stop
ssh dgx-christos 'journalctl --user -u dre-prod-training.service --no-pager'
```

Actual process output is `runs/prod/service.log`; metrics are `runs/prod/metrics.jsonl`, launch metadata
`runs/prod/launch.json`, and the completed observation will write `runs/prod/first_hour_report.json`.
The GPU is reserved for this service while active. Former shared GPU services remain user-disabled, so health
probes are explicitly skipped; none were restarted. Do not run acceptance tests alongside production.

### Initial diagnostic scheduling correction

The first live process logged one checked-test diagnostic at step0 from an obsolete initial-phase1 block,
despite the v4 rule that only a saved phase2 extraction best should trigger that diagnostic. It was explicitly
`selection:false`; no gradients, thresholds, stopping or checkpoint choices used its result. The block was
removed and the normal binary rebuilt for future starts. The already-running process had passed the block,
so no training restart was introduced; subsequent checked diagnostics remain under saved phase2-best selection.
The original metrics are retained, not rewritten to conceal this scheduling error.

## Completed first-hour observation

The watcher observed3600.027s and180 optimizer steps. Service PID252196 remained active/running with
**NRestarts=0**; a kernel-journal query since launch found no new NVRM Xid entries.
First10-step mean loss was8.40139; last10-step mean loss2.16180. Optimizer throughput was1018.57 non-padding
tokens/s; wall throughput including startup, validation and checkpointing was997.98 tokens/s.

| Native baseline evaluation step | Relation F1 excluding NO_RELATION | Gold-mention proposer recall |
|---:|---:|---:|
| 0 | 0.0006394 | 0.0027281 |
| 47 | 0.0466603 | 0.0051531 |
| 94 | 0.0536913 | 0.0115186 |
| 141 | 0.0645574 | 0.0184905 |

These are early phase1 diagnostics, not deployable phase2 scores or evidence of the99% proposer recall target.
The recall target is **not met**. Phase2 selection uses the configured masked-pointer extraction protocol;
baseline scores cannot create/replace the deployable best bundle.

`latest` committed at steps0,38,82,133, demonstrating15-minute rotation. There is no fabricated phase1 `best`:
the first deployable `best` will be saved only after phase2 native extraction evaluation under the v4 policy.
First-hour peak successful CUDA backing allocation was**63289304576 bytes (63.29GB)**—higher than the short
trial's40.56GB. Minimum system MemAvailable was**56748367872 bytes (56.75GB)**, above the35GB graceful-stop
threshold; the70GB allocator cap and30GB reserve were not hit. CPU service cgroup MemoryPeak was4095676416 bytes.

Full observation: remote `runs/prod/first_hour_report.json`; compact retained evidence:
local `runs/prod-gates/production-first-hour-summary.json`. That observation preceded the earlier phase-2 pause.

## 16 October pause: isolated gradient and proposer diagnosis

The orchestrator stopped production after reported step 2406. The committed `latest/` resumes at
`next_step=2401`; `best/` is the step-2400 masked-pointer selection. These are different boundaries:
the six later metric rows do not imply their optimizer state was committed. The read-only,
hash-preserved `preserved-20261016-pause/` copies are not trial output and must not be modified.
All new replay output and trial bundles belong under `runs/prod/diagnosis/`.

`train::production_loop::diagnosis::production_component_gradient_replay` is an explicitly ignored
Spark-only diagnostic. `DRE_DIAG_WEIGHTS` selects a complete copied weight bundle, independently of
`DRE_DIAG_STATE`, which selects the historical loader/RNG resume state. It advances the deterministic
loader without optimizer updates, filters exact logical batch hashes with `DRE_DIAG_HASHES`, and uses
the original step/microbatch seeds. Each relation/evidence/pointer/span/energy and combined backward
owns a fresh graph, with the same effective-batch component denominators as production. JSONL output
records component loss, raw total gradient norm and parameter-module norms. This is a replay at the
selected fixed weights; it does not reconstruct unavailable pre-spike Adam/model state.

`production_proposer_validation_dump` records raw start/end logits, raw token offsets and every gold
mention on native validation documents. It never fits on or selects from a test split. Invoke these
ignored tests serially with a fresh `CUBECL_ENVIRONMENT`, `timeout 600`, `CARGO_BUILD_JOBS=12`, and
`systemd-run --user --scope -p MemoryHigh=74G -p MemoryMax=80G -p MemorySwapMax=0`; never overlap them
with production or another GPU process. `DRE_DIAG_REPORT` must be under `runs/prod/diagnosis/` or
`runs/exp/`, never a production run directory. Paths containing `..` are rejected before writing.

### Fixed-weight replay evidence

The historical token-batched loader in
`phase2-batching/tokens-32768/latest/resume.json` starts at step 2310. Advancing it reproduced the
exact hashes of the batches reported as steps 2391, 2393 and 2396. At copied `latest` weights
(`diagnosis/weights-2401`), their combined raw norms were **2.52687, 4.39323 and 9.93525**.
The step-2396 batch has 40 documents, 32,729 tokens, 2,285 slots, 13 physical microbatches and
53 evidence-supervised candidate slots. Its separate weighted component norms were relation
**1.22006**, evidence **8.62502**, pointer **1.48808**, proposer **0.02518** and energy **0.44808**.
Evidence start-key/start-query norms were **7.03520/4.19102**, end-key/end-query **1.40310/0.68332**.
These are GPU-reduced measurements, not independent host-adjoint references.

Evidence: `diagnosis/grad-before.jsonl` and `diagnosis/grad-total-before.jsonl`. The first cold run
hit its 600-second deadline after recording the five separate components, before the combined pass;
the subsequent combined-only replay passed for all three hashes in 435.34 seconds. This does **not**
prove the original spikes repaired: the unavailable pre-spike weights differ from the selected fixed
weights. No evidence weight, clipping threshold, detach policy, supervision mask or training objective
was changed on the basis of these normal replay norms.

The same ignored diagnostic supports `DRE_DIAG_UPDATE=1` only with the weight bundle's own loader,
unfiltered batches and `DRE_DIAG_COMPONENTS=total`. It runs AdamW in isolation, saves each trial
update under `diagnosis/capture-trial/latest`, and captures a complete **pre-update** bundle and
exact pre-batch loader when either the production GPU norm or an independent host-FP64 reduction
exceeds 100. `DRE_DIAG_CPU_NORMS=1` enables the latter cross-check from actual FP32 gradient elements.
The production norm is measured before the readback; the diagnostic does not substitute CPU clipping.

### Automatic capture on resumed production with explicit retention limits

The final additional trial used copied step-2400 `best` weights on the same three historical hashes.
Independent FP64 host reductions of actual FP32 gradients gave **2.52630, 4.39350 and 9.96035**.
That trial passed in 455.19 seconds. The original spikes remain **unreproduced**, not “fixed by
changing the evidence loss.” Further spike trials were stopped at the orchestrator's direction.

The earlier production implementation compared each phase-2 raw norm with
**50 times the median of the previous31 norms**, excluding the current norm
from its own baseline. A limited metrics-tail read seeds history on resume using
only committed phase-2 steps and the most recent row of a replayed step;
uncommitted future rows are excluded. Finite triggers keep at most two complete
pre-update bundles, `diagnosis/gradient-spike-0/latest` and
`diagnosis/gradient-spike-1/latest`, without overwriting either. A trigger logs
the batch hash, baseline, weighted component norms and parameter-module norms.
The already computed production gradients still receive their original clipping
and optimizer update; diagnostic gradients are discarded.

The EXP-004 path captures a **non-finite norm before the optimizer**. It logs the
original weighted losses and exact bad parameter paths, groups, IDs, shapes and
element counts; NaN and infinities remain explicit strings in JSON. Its retained
bundle contains pre-update model/Adam state and the pre-batch loader.
Existing captures are never overwritten; after both ordinary spike slots fill,
a unique `gradient-nonfinite-{step}-{n}` path retains the new failure.

With recovery disabled, failure-only diagnosis separately recomputes all eleven
components on fresh graphs with identical seeds and denominators, then stops.
The encoder is trainable, so these passes do not share a frozen-encoder readout.

The19 October approved continuation enables `retry_nonfinite_gradient_once`.
On its first non-finite norm, it discards those gradients, preserves model and
Adam, retains the capture, and recomputes the same batch once with the same
physical plans and seeds. Only finite recomputed gradients may update the model.
A second non-finite attempt stops the run with exit78, which the service does
not automatically restart. Pending batch identity/attempt count and cumulative
`nonfinite_gradient_retries`/`nonfinite_gradient_failures` are durable native
state; validation records carry the cumulative counts. The immediate recovery
does not run the eleven-component research pass or alter any objective/mask.
Enabling the flag is an explicitly recorded, otherwise exact native continuation,
not a new experiment or learning-rate restart. Captures remain available for a
later recorded backend investigation.

The corrected whitespace-grounding proposer passed all **15/15** guarded Spark span/pointer tests
in 86.62 seconds, including the new direct evidence-head component/total adjoint invariant and
the GPU whitespace-grounding fixture. Its **6/6** host canonical/whitespace boundary tests passed
in 0.01 seconds. These checks do not establish high corpus recall; the rank/cap and exact-byte
representability limits belong to that historical proposer. Current raw token/byte domains are specified in [the whole-triplet design](../triplet_diffusion_design.md#bytes-legality-and-full-support).

### Gold-bank pointer control and restart handoff

The guarded native-validation gold-bank control passed in 197.27 seconds. With all ordered gold
entity pairs in the graph, the fixed configured chain, and only source-rated pairs scored, endpoint
counts were subject **2427/4849**, object **3042/4849**, jointly correct **1511/4849**. On positive
relation pairs alone they were **849/1340**, **1001/1340**, jointly **642/1340 (47.91%)**.
NONE and self-pair mistakes count as misses. This control does not use proposal pruning, calibration
or energy reranking. It establishes that pointer quality is also still limited even with gold
spans; a low-recall bank cannot be treated as the only quality limitation.
Evidence: `diagnosis/gold-bank-pointer.jsonl`.

The capture history/retention policy tests passed **3/3**. The production resume regression
was extended to replay all five diagnostic components, require nonzero finite norms, preserve every
parameter, and retain exact subsequent checkpoint/resume updates; that guarded test passed **1/1
in 71.02 seconds** before the frozen-readout sharing optimization.

`ProductionOptions.proposal_max_spans` and `proposal_length_prior` expose the pruning policy.
Ordinary exact resume rejects a mismatch with the saved configuration; an explicit recorded
`phase2_restart` may change it. `diagnosis/restart-candidate.json` is an **inactive candidate**, not
the installed production options. It preserves the 64-span/32-token limits and remaining
**39,787,527** training tokens, supplies the training-positive length prior, and records the pause,
unreproduced spikes, new posterior policy and automatic diagnostics. Applying it through the
existing restart path records a schedule change; it does not alter the training objective.

`production_native_mode_validation` uses the same extraction/guidance/scoring entry points as
production, with `DRE_DIAG_MODE` selecting one reported mode and optional
`DRE_DIAG_PROPOSAL_OPTIONS` selecting an explicit candidate options file. Optional
`DRE_DIAG_START`/`DRE_DIAG_COUNT` split a complete validation into guarded serial scopes without
changing document graphs. Reports include exact half-open document ranges and the total native
document count. Combine TP/FP/FN and matched/gold/proposed counts across a complete nonoverlapping
cover; never average shard F1 values or describe a subset as full validation.

At this diagnostic handoff, production has **not** been restarted and no post-change production
mode F1, 30-minute observation or subsequent full phase-2 validation is claimed.

### Final pruning-policy implementation checks

The train-positive-only length prior is fitted from 200 historically seen training documents and
1,715 deduplicated physical mentions (mapped token aliases remain distinct positive observations).
It is used only for capped retention: repeatedly choose the best remaining candidate by
`raw_confidence * prior[token_length - 1] / (selected_of_that_length + 1)`, then return retained spans
in raw-confidence order. Public proposal confidence, the 64-span/32-token limits, all training losses
and unknown-annotation semantics stay unchanged. The fixed-prior-only alternative was rejected:
it regressed eleven source/language slices. The diversified selector's CPU replay improves native
validation **447→849/3299 (13.55→25.74%)** and the seen-training sample **413→712/1715
(24.08→41.52%)**, with no captured validation source/language regression. These are replayed
proposal-retention counts, not post-change GPU corpus F1 or proof that more training alone reaches
the high-recall target.

Increasing the diversified cap to 96/128/192/256 gives CPU validation recall
**32.34/38.10/46.10/52.83%**, but multiplies ordered-pair slots by approximately
**2.26/4.03/9.09/16.15** and pointer-distribution elements by **3.38/8.00/26.97/63.81** relative to
64. No larger bank was silently activated. Full curves and train-fit provenance are under
`diagnosis/proposer-marginal-cap-curves.json` and `diagnosis/proposer-length-prior-fit.json`.

The initial legacy-config regression correctly found that Burn's constructor defaults did not
default a missing serde field. `SpanProposerConfig` now has explicit serde decoding with only the
new prior field defaulting to empty; existing constructors/builders and the Config contract remain
available. The fixed root configuration suite passed **4/4**. The final canonical/whitespace/prior
CPU selector suite passed **10/10**, and the final full Spark span/pointer suite passed **15/15
in 74.29 seconds**, including the configured-prior GPU wrapper and direct-head adjoint invariants.

The final frozen-readout-sharing automatic-diagnostic resume regression passed **1/1 in 65.41
seconds**. The normal CUDA `prod_train` release binary built successfully in **15.30 seconds**;
SHA-256: `e4ed813fba02743b6139cf7425ce7d0d4efc49905785fe6019748edb84805639`.
Structured source/evidence checksums and the exact handoff state are in
`diagnosis/handoff.json`. The candidate has not been activated; the service remains paused pending
the full native per-mode candidate check and recorded restart/observation.

## v10 import and native-54 recall observation

Prepare the Kron-HOLA architecture with
`prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT`. Direct older-architecture
resume and direct v6 import are unsupported. The importer accepts the pinned
detached, full-policy-score-sum v9 objective; it rejects measured-cost or
horizon-scaled alternatives.

`NEW_OUTPUT/kron_import.json` records exact copies, removed tensors, pure row
subsets and fresh parameters. Retained Adam moments, per-parameter clocks,
training counters, stream positions and RNG remain intact. Row subsets apply
the same selection to weights and both moments. Fresh mixer/shared-circuit
parameters have no imported Adam state and use the recorded initialized-rate
ratio. Previous quality/calibration selection does not transfer.

`NEW_OUTPUT/start_options.json` contains the native launch options. Only active
output/tokenizer/recovery paths and the removed reranking option change;
captured indefinite learning rates, historical restart requests and schedule
history do not restart. Import prepares a candidate; it does not authorize a
training transition or deployment.

Native indefinite resume accepts a positive change of
`max_documents_per_microbatch` when it is the sole serialized option difference.
The startup checkpoint records the new active cap; logical batch tokens,
loader/RNG state, captured learning rate and historical continuation options
remain unchanged. A cap change combined with another option change is rejected.

The existing heartbeat accepts an optional `--quality-reference APPROVED_JSON`.
The reviewed reference must bind the exact run, metric file, v10 model/output
policy, posterior-policy digest and production validation identity. The saved
9450 identity is
`f1c5eab7678be85f9b423a24c03ce74c0cbd46f458d20d0333862c0f5dc2a8d7`:
the production digest of ordered native and checked records, not the diagnostic
row/tokenizer/shard fingerprint. Native scoring must contain all 54 row
occurrences, including the duplicate record, and 287 gold relations.

The baseline is TP28/FP14/FN259, recall 28/287. A natural native-54 result below
that recall alerts. A result below both the source baseline and the best prior
compatible v10 recall produces a latched **stop recommendation**; an improving
fresh model below baseline is not stopped solely for its initial score.
Missing or contradictory identity/count evidence alerts as unverified.
Restart, log rotation or a later improved result cannot clear a stop.
The observer never stops/restarts the trainer, installs itself, chooses an
unverified rollback checkpoint or returns to GDN automatically. Enable the
reference only with the explicitly approved new training transition.
The session alert waiter delivers a quality alert even while service health is
healthy, retaining the quality reason and latest completed step. A recovered
last result does not hide an earlier alert in the same observer record.

Saved native-54 tokenizer offsets give document-token p50/p90/p95/p99/max
153/575/798/887/887; 29/54 documents exceed 128 tokens. Of 287 gold relations,
23 (8.01%) have a closest-exact-alias token gap above 128. The saved 9450
checkpoint recovers one of these, and 9786 recovers none; this category can
contain at most one of the 16 newly lost recoveries. It does not explain most
of that regression. Training-document length percentiles and maximum remain
unmeasured: no representative training sample or full tokenizer scan was run.
These historical CPU counts are not v9 or v10 quality measurements. v10 recall
recovery remains unmeasured until a compatible natural evaluation completes.

