# Local patches

Pinned dependency: `burn-autodiff` **0.22.1**. Original license files are preserved.
The workspace patches this dependency locally.

## Stable 0.22.1 reconciliation (25 October 2026)

The baseline is the published crates.io archive, not an unreleased branch:

| Version | Immutable archive | SHA-256 |
| --- | --- | --- |
| 0.22.0 comparison base | <https://static.crates.io/crates/burn-autodiff/burn-autodiff-0.22.0.crate> | `1db9c1868928b1c33b176f9004c38c8a782e905aab6e89bad7f91eab8ea455ae` |
| 0.22.1 baseline | <https://static.crates.io/crates/burn-autodiff/burn-autodiff-0.22.1.crate> | `a60d3db71557485596b984b7e627328f85ef596c82c3f3a2c900b687b26e5e24` |

Published VCS provenance changed from
`b8d75ad07f426537594a5beb9309d62d916bcf05` to
`907ab111a02c2dea47bc41633754f095c6b2220e` (`crates/burn-autodiff`).
The two pristine releases have identical Rust sources, original manifest, README and
license files; upstream changed only the normalized manifest, bundled lockfile and VCS
metadata. The normalized manifest now requests Burn 0.22.1. The vendored crate continues
to omit its bundled `Cargo.lock`; the application workspace owns dependency resolution.

Comparison of the complete original vendor tree against pristine 0.22.0 found these
remaining local source deltas, all retained without replacement or conflict:

| File | Retained local behavior |
| --- | --- |
| `src/backend.rs` | Collect dropped forward graphs before inner-backend memory cleanup. |
| `src/lib.rs` | Export the hidden, `std`-only local `profile` module. |
| `src/ops/activation.rs` | Compact output-only softmax/log-softmax backward state. |
| `src/ops/tensor.rs` | Compute the logarithm adjoint as `grad / input`, not `grad * recip(input)`. |
| `src/profile.rs` | Opt-in tape-registration counters, reachable-graph statistics, phase timings and metadata regression. |
| `src/runtime/graph.rs` | Explicit abandoned-forward cleanup, pointer-identity distinct-graph snapshots, nonblocking orphan cleanup and regressions. |
| `src/runtime/memory_management.rs` | Shared-ancestor linear classification, insertion-stack node set, whole-orphan drain and regressions. |
| `src/runtime/server.rs` | Profiling hooks and saved-step/checkpoint release for explicit/unreferenced and orphan cleanup. |

No local source delta was dropped as upstream-equivalent: none was incorporated into
this release. Existing `Cargo.toml.orig` and license files remain unchanged; normalized
manifest and `.cargo_vcs_info.json` carry the published 0.22.1 versions/provenance.

No builds, tests, linters, formatters or GPU runs were performed for this upgrade.
Verification results recorded below are historical 0.22.0 patch results, not 0.22.1
acceptance. Integration should rerun `cargo test -p burn-autodiff --lib` and the existing
normalization, logarithm-gradient, recovery and A5 regression suites after lockfile cutover.

## Logarithm adjoint and optional graph diagnostics

The previously undocumented `src/ops/tensor.rs` patch divides the incoming gradient by
the saved logarithm input directly. A tiny input's reciprocal can overflow even when
the quotient is finite; the patch avoids that intermediate overflow without clamping
inputs or suppressing invalid arithmetic.

The previously undocumented `profile` module is enabled only with
`DRE_EXP004_PROFILE=1` or `DRE_TIME_PHASES=1`, and is exposed only with `std`.
It records registration calls/new step insertions, reachable backward operations,
leaf/edge counts, root depth and backward phase durations. Counts describe tape entries,
not tensor handles or kernel launches. Server registration/backward hooks and the
existing metadata-only regression are retained.

## Linear shared-ancestor graph cleanup

`src/runtime/memory_management.rs` keeps the existing unavailable/useful propagation
rules and freed-node sets, but removes two sources of repeated work:

- After both propagation passes finish, node statuses are final. The deletion/leaf
  traversal now starts from all leaves with one visited set and skips nodes already
  visited when popping. It reads parent lists without cloning them. Shared ancestors
  are classified once, including nodes reached while already waiting in the stack.
- `PopNodeSet` keeps a vector of pending IDs alongside its membership hash set.
  Successful insertion appends once; popping removes the last ID and its membership.
  It no longer restarts a hash-table iteration for every removal. The visitation
  order remains unspecified; no ordering is required by useful propagation.

For L leaves, V reachable nodes, E reachable parent edges and hash-table capacity C,
the previous classification traversal cost up to O(L * (V + E)), including repeated
deletions. Classification now costs O(V + E) expected time with O(V + E) temporary
storage in the worst case (pending duplicate edges are skipped before classification).
The previous queue could spend O(N * C) scanning the table while removing N entries,
quadratic when C scales with N. Queue insertion and pop now take expected amortized
O(1) time, with O(N) extra vector storage. These are algorithmic bounds, not measured
A5 wall-clock speedups.

CPU regression tests retain the previous classification traversal and hash-set pop
as a comparison. A graph with 128 leaves, 8,193 shared ancestors and direct/transitive
paths to the same root compares complete freed-node sets and surviving leaves. Since
all nodes are non-useful, deletion entries count actual classification visits:
1,048,960 before versus exactly 8,321 after. Thirty-two deterministic mixed graphs
also compare freed sets, retained nodes and leaves with the previous algorithm,
including referenced nodes and absent root/intermediate parents. A sparse queue test
checks one vector removal per node, duplicate insertion, empty pops and reinsertion.

Verification commands (CPU only):

```text
cargo test -p burn-autodiff --lib
cargo test --lib a5_
```

`cargo test -p burn-autodiff --lib` passed all four tests (three cleanup/queue
regressions and the existing reachable-graph profiling test).
`cargo test --lib a5_` passed all 31 top-level tests (zero failures or ignored
tests), including the grouped-pair equivalence and active-dropout replay CPU tests.
The root test run finished in 445.05 seconds; this is suite duration, not an isolated
cleanup benchmark. No post-change GPU or A5 cleanup wall-clock measurement was run.

## Explicit collection of abandoned forward graphs

`Autodiff::memory_cleanup` now collects unreferenced forward branches before invoking the
inner backend's pool cleanup. Forward allocation refusals can surface at a host readback,
before `backward` runs its usual sweep; dropping the output alone previously retained saved
steps and checkpoint activations in the graph server. A pool-only cleanup cannot free those.

The new graph-client sweep visits each distinct graph once and uses the existing
`free_unavailable_nodes` rules. It removes abandoned steps/checkpoint builders and their
locator entries without running backward or discarding still-referenced branches/parameters.
Graph locks use `try_lock`: cleanup requested from inside a profiled backward, or concurrent
with another graph's backward, skips that in-use graph instead of locking recursively.
It does not reset the graph registry, tensor IDs or underlying compiled kernels.

The CPU regression
`runtime::graph::tests::explicit_cleanup_drops_abandoned_steps_and_checkpoints_but_keeps_live_branches_cpu`
counts actual saved-state destruction, checks locator removal, preserves a referenced root
and sibling branch, and calls cleanup while that graph is locked. The production retry tests
also retain a real ndarray backward branch across failed-attempt cleanup and compare its
gradient afterwards. CPU verification on 24 October 2026 passed:
`cargo test -p burn-autodiff --lib` (5 passed) and
`cargo test --lib train::production_recovery::` (15 passed). No GPU validation has been performed.

## Distinct-graph orphan cleanup

`src/runtime/graph.rs` snapshots graphs by their `Arc` allocation identity for both
cleanup entry points. Each distinct graph contributes one retained `Arc`, rather
than cloning the full node-to-graph locator map or cloning an `Arc` for every alias.
Two surviving graph objects can share their original node ID when a consumed root
is used again; pointer identity keeps both in the cleanup snapshot. The locator
mutex is released before attempting any graph mutex. Contended graphs are still
skipped with `try_lock`, including a graph already executing an outer backward on
this thread.

The old orphan cleanup revisited a graph for every locator alias, testing all its
node owners each time and removing at most one root layer per visit. Merely
deduplicating those visits would leave abandoned chain layers behind.
`GraphMemoryManagement::free_orphaned_nodes` instead checks ownership once under
the graph mutex: if any node has another strong reference, the entire graph is
left unchanged. Otherwise all stored nodes are abandoned, so it drains their
steps and saved checkpoint builders once and clears the obsolete leaf/status
metadata. The normal unavailable/useful cleanup for mixed live graphs is unchanged.
This removes repeated owner scans and root-layer scans without detaching any
reachable backward path.

CPU regressions compare complete freed-node sets with the previous per-alias
root sweeps for a 128-operation chain, shared/forked graphs, and 32 deterministic
graphs with missing leaf and intermediate parents. Referenced roots,
intermediates and leaves each prevent a drain. A separate saved-state test merges
two origins, removes the original locator entry, and supplies many aliases:
the sweep visits 3 distinct graphs instead of 135 aliases, retains only one
additional `Arc` per graph, releases each abandoned step/checkpoint exactly once,
and preserves both a referenced sibling graph and a contended graph until safe.
These are operation counts, not measured A5 wall-clock improvements.
The same-origin regression recreates a consumed root's graph while its first graph
still has descendants, then verifies both objects release every saved step and
checkpoint rather than skipping either object.


CPU verification after the pointer-identity follow-up:
`cargo test -p burn-autodiff --lib` passed all 10 tests
(0 failures, 0 ignored; 1.94 seconds in the test suite).
After all related training changes landed,
`BURN_DEVICE=ndarray cargo test --lib a5_ -- --test-threads=1` passed all 33
top-level tests, with 0 failures and 0 ignored tests; all five isolated CPU
child tests also passed. The main suite took 428.47 seconds, including the child
runs. This includes grouped-pair values, decisions, RNG and gradient equivalence,
active-dropout replay, and shared boundary-projection training coverage.

## Compact softmax and log-softmax backward state

`src/ops/activation.rs` provides dedicated autodiff implementations while forwarding
softmax and log-softmax evaluation unchanged to the inner backend. Each backward
operation retains only its output primitive and normalization axis, rather than
the generic arithmetic graph's intermediate tensors. For incoming gradient `g`,
softmax uses `p * (g - sum(g * p))`; log-softmax uses
`g - exp(log_p) * sum(g)`. These equivalent derivatives permit FP32 reassociation;
they do not change precision, masks, dropout or RNG consumption.
The circuit's existing all-negative-infinity and zero-mass wrappers are unchanged.

CPU regressions in `dre-relations::read::normalization_tests` compare the previous
arithmetic decomposition with these operations for values, masks, zero mass and
gradients. The `[1, 8, 4, 512]` FP32 saved-state fixture, including a common
output-consuming square, reports per-slot softmax state decreasing from 49,184
to 16,384 bytes and log-softmax state from 32,800 to 16,384 bytes. This counts
unique saved ndarray storage, not A5/device peak memory. The corrected full
`cargo test -p dre-relations --lib -- --nocapture --test-threads=1` run passed
161 tests, with 0 failures and 1 ignored profiling test (150.90 seconds in the
main suite). No GPU validation or A5 performance measurement was run.

## Exact GELU backward

Burn 0.22.1 computes GELU's forward exactly, `x · (1 + erf(x/√2)) / 2`
(`burn-backend` `src/backend/ops/activation.rs:69-76`), but the default
`gelu_backward` of the same trait (lines 98-126) differentiates the tanh
approximation, with rounded constants. Fusion, the cube backends and ndarray keep
that default; only Flex overrides it. Its slope differs from the true slope by up
to 8.7e-4 (at x ≈ −2.02, evaluated in f64 from the formula).

`src/ops/activation.rs` now computes the GELU adjoint inside the autodiff backward
as `grad · (Φ(x) + x·φ(x))`, with `Φ(x) = (1 + erf(x/√2)) / 2` and
`φ(x) = e^{−x²/2} / √(2π)`, from the saved input and the inner backend's own
`erf`, `exp` and arithmetic. One implementation then serves every inner backend
(CUDA and the other cube runtimes through Fusion, ndarray, Flex); the inner
backends' `gelu_backward` is no longer called. Forward values, the saved state
(the input only) and checkpointing are unchanged, so a trained checkpoint computes
the same forward; only gradients change.

The regression is `dre-relations` `gelu_gradient_tests`: the gradient of
`sum(gelu(x))` on x = −6, −5.99, …, 6 against the exact slope computed in f64,
on ndarray and the cube CPU device, and on CUDA with `DRE_TEST_GPU=1`. It allows
11 f32 units (1.3e-6), one per rounded operation of the backward. Measured on the
training host on 3 December 2026, largest absolute slope error (largest relative
error where the slope is at least √ε of f32):

| Device | Before | After |
| --- | ---: | ---: |
| ndarray | 8.682e-4 (3.8e-1) | 1.090e-7 (3.4e-5) |
| cube CPU | 8.682e-4 (3.8e-1) | 2.117e-7 (1.3e-4) |
| CUDA | 8.682e-4 (3.8e-1) | 2.230e-7 (9.5e-5) |

Before the patch the test failed on all three devices; after it, it passes on all three.

## Borrowed cleanup metadata and status-backed useful queue

The fbfa/029161ce runtime already contains the linear shared-ancestor and
insertion-stack fixes above. This patch does not claim to remove those costs
again. It reduces the remaining constant-factor bookkeeping:

- Take the old leaves set for the duration of the graph-locked sweep rather than
  copying its hash-table storage three times.
- Split immutable node metadata from mutable availability statuses, so recursive
  availability classification borrows parent slices rather than allocating a
  cloned vector at every visited operation.
- Borrow parent slices in useful propagation too. Mark useful ancestors when
  enqueueing them, using their final `Useful` status as queue membership. A
  shared useful ancestor is enqueued once; the priority worklist is fully drained
  before inspecting another ordinary node. Two plain vectors and one explored
  set replace two insertion-stack sets plus two separate visited sets.
- Skip unused-root parent lookups for useful or externally owned nodes.

No tensor operation, gradient traversal/execution order, precision, compensated
sum, optimizer, RNG stream, checkpoint, or backend allocation policy changes.
The same availability rule still distinguishes consumed intermediate operations
from consumed no-op leaf steps. The final deletion/leaf classifier is unchanged.
All classification worklists are local to the same synchronous sweep; no saved
step or checkpoint state is deferred to another microbatch. No scratch storage
is retained across sweeps, so this does not trade speed for increased retained
memory.

`src/runtime/memory_management_regressions.rs` retains the immediate fbfa cleanup
as a test-only differential oracle, including its already-linear queues. Its
mixed-DAG test compares freed IDs, surviving metadata, new leaves and cleared
statuses over repeated consumption/owner-drop rounds. The opt-in
`cleanup_trace_sized_benchmark_cpu` compares nine metadata fixtures using the
registered/reachable counts from warm native update9480. Fixtures use 697 owned
roots, width64, and about 1.5 parent edges per operation. They exclude backend
tensor destruction and locator removal, and are not a replay of the native graph.

### Native trace attribution boundary

The persistent-cache-warm fbfa Nsight export is
`/home/christos/.cache/dre-v10-speed-program-20261029/cap4-profile-old/native.sqlite`;
its `profile.json` and `training.log` supply graph counts and the existing
`exp004_autodiff_backward` timers. The warm update has nine backward passes:

| Microbatch | Registered steps before backward | Reachable tape entries | Cleanup seconds |
| --- | ---: | ---: | ---: |
| 0 | 91,248 | 57,176 | 4.979629 |
| 1 | 88,946 | 55,081 | 3.741818 |
| 2 | 83,562 | 51,520 | 3.025094 |
| 3 | 52,316 | 27,685 | 2.035581 |
| 4 | 63,076 | 39,766 | 3.043199 |
| 5 | 96,004 | 62,842 | 6.426869 |
| 6 | 86,194 | 53,268 | 5.111835 |
| 7 | 36,649 | 24,506 | 1.067613 |
| 8 | 85,642 | 51,227 | 4.103111 |

Totals are 683,637 registered entries, 423,071 reachable tape entries and
33.534747679 cleanup seconds. These are actual graph counts, not an estimate
from the 1,384,500 kernel launches (one autodiff operation need not map to one
kernel). The difference, 260,566 entries, bounds the unconsumed saved steps at
cleanup entry but does not count retained consumed-node metadata or missing
ancestor IDs.

`AutodiffServer::cleanup` holds the locator cleaner, classifies unavailable and
useful ancestry, identifies surviving leaves/deletions, checks unused roots,
clears statuses, removes node metadata and unconsumed steps/checkpoint builders
(running their destructors), and removes both deleted and consumed locator
entries. `build_tape` already removed reachable steps and checkpoint builders;
their execution/destruction is timed before cleanup. The subsequent
`GraphCleaner::cleanup_orphaned_entries` is outside the cleanup timer. The SQLite
export has no CPU sampling/backtrace tables, so the 33.5 seconds cannot honestly
be assigned among classifier, destructors and locator removal from that export.

An authorized low-rate live CPU attach collected no samples: the DGX kernel has
`perf_event_paranoid=4` and perf has no capabilities. Its bpftrace also explicitly
requires root. No root, debugger, signal or GPU allocation was used. The local
CPU reproduction is therefore the supported way to distinguish metadata work
from backend destruction without changing the live process.

### Untracked non-recomputable no-op steps

`OpsPrep<UnTracked>::finish` now omits registration only when both conditions hold:
the output is not `MemoryBound` (no retro-forward can require its ancestry), and
the checkpoint builder has no explicit or backup actions. Untracked outputs have
no gradient parents. Their primitive, node ID, order and computing property are
still constructed exactly as before, so later mixed tracked operations retain
the same depth/order and `require_grad()` can still register a new source root.
Memory-bound/recomputable outputs and any saved checkpoint actions retain their
original registration path. `NoCheckpointing` already forces compute-bound
properties, so its untracked arithmetic no longer creates useless singleton
graph, step, action-builder, locator and node-metadata entries.

The root's opt-in `autodiff_cleanup_production_scaling_cpu` fixture keeps twenty
native encoder blocks, ten refinement rounds, 64 circuit states, full512 hidden
width, 64 source queries and twelve gold entities per document. It uses a
13-token source with two relation labels. B1 applies three consecutive real
production-objective/AdamW updates to one deterministic episode. B4 repeats
three fixed-weight backward passes: moving weights legitimately change the
sampled graph and therefore cannot prove identical map sizes. Each pass emits
loss bits, gradient-presence/value SHA-256 over all719 parameter entries,
updated-parameter SHA-256, subsequent RNG bits and registration counts.
Internal maps are asserted identical after passes2 and3, after backward and
after update/cleanup. A separate CPU regression checks untracked constants used by
tracked arithmetic, conversion into a new required-grad root, and balanced
gradient-checkpointing behavior.

Existing opt-in diagnostics additionally expose quiescent map snapshots and
`DRE_AUTODIFF_UNUSED_PROFILE=1` with `DRE_TIME_PHASES=1` operation attribution.
The latter records each registered operation's concrete backward type, removes
consumed IDs, and counts discarded IDs by type. Registration node IDs divisible
by64 are sampled; at most four stacks per type are reported. This expensive flag is for isolated CPU fixtures
only, not native timing or live training. With it unset no stack/map allocation
occurs. Source-stack sampling and exact operation-type counts are deliberately
distinguished.

### Idle fusion-handle release

`burn-fusion`0.22.1 and `cubecl-common`0.11.1 are now vendored; the initial
`FusionTensor` drop, `MultiStream` and device-channel sources were SHA-256
identical to the DGX registry copies. The plain CubeCL tensor has no active
custom Drop: managed storage liveness is Arc-based. Physical CUDA pool release
uses `cuMemFreeAsync` during storage flushing, not one synchronous driver free
per tensor Drop.

Last-use owner drops now submit their small tensor/stream description directly.
On the device actor, an existing stream with **no pending operation** releases
the handle and variable/shared-source metadata without creating generic Drop IR,
reserving an unfused-op arena slot, relativizing IR or searching/executing a
fusion plan. The runtime's `free_handle` hook, logical execution cursor and
already-ready deferred frees are maintained. Streams with pending operations,
and tensors without an existing stream, use the original Drop registration path.
Cross-thread and unwinding drops retain their existing handling. Nothing is
batched before submission or retained for a later sweep: an idle handle is freed
at least as early as before; pending readers/producers keep their old boundary.
No floating-point operation, kernel/reduction order, RNG or optimizer state is
changed.

**Removed on 2026-12-04.** The direct idle release freed buffers that later reads
still needed. Commit `5a30a23b` disabled it only outside tests (`cfg!(not(test))`),
so test builds still ran it. `MultiStream::drop_if_idle` is now deleted: every
last-use owner drop still submits its small description to the device actor, which
registers the same queued Drop operation upstream Burn registers. The idle-release
tests became `idle_owner_drop_is_registered_as_a_queued_drop` and
`queued_owner_drop_releases_error_and_shared_source_metadata`. The measurements
below describe the removed path.

The device queue still defaults to32 tasks. The optional
`gpu-drop-bench-large-channel` root feature selects4096 for measurement only.
Both variants keep the original524288-spin/4096-yield producer budgets.
Two32-slot buffers plus their4096-byte-per-slot arenas use266240 host bytes;
4096 slots use34078720. `channel-stats` is a dev-only dependency feature:
ordinary builds contain no enqueue counters.

### Exercised evidence

- Burn autodiff runtime:11 targeted tests passed, including the128-seed
  differential cleanup/deletion/leaf oracle and saved-state/orphan regressions.
  The trace-sized metadata-only benchmark was neutral/slightly slower:
  median0.124440138s before vs0.127546942s after across nine fixture graphs.
  No standalone metadata speedup is claimed.
- Existing production B1 and B4 fixtures: three passes each before/after the
  untracked-registration change passed strict map stability after warm-up.
  All three loss/gradient-presence/gradient-value/parameter/RNG fingerprints
  match across source versions, covering all719 parameter entries. Warm B1
  recording falls431004→310081 calls (120923 fewer), while the root tape's
  148134 reachable steps remain unchanged. B4 registered/reachable graph sizes
  reach1,059,572/469,095 initially and984,091/448,110 when warm.
- Balanced-checkpointing/untracked-new-root regression:1 passed.
- Fusion release/pending-read/cross-stream/error tests:38 passed,1 timing
  fixture intentionally ignored. Device-channel tests:26 passed, including
  counter arithmetic; the4096 counter test also passed.
- Tiny Vulkan three-AdamW-update A/B: all121 loss, input-gradient,
  parameter-gradient, updated-parameter and subsequent RNG u32 values match
  bitwise. It ran under the display-GPU flock in11.68s.

The opt-in Vulkan drop benchmark uses400000 distinct full-range slice views over
one tiny backing allocation, interleaved scalar arithmetic and readbacks.
All400685 queued jobs are counted; each complete invocation took under3.3s.
No long GPU workload or DGX GPU run was performed.

| Queue / path | Drop seconds | ns/drop | Full enqueues | Full retries | Yields / sleeps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 / original reference | 1.236486419 | 3091.216 | 12499 | 25843520 | 0 / 0 |
| 32 / specialized idle release | 0.272276219 | 680.691 | 12448 | 2075372 | 0 / 0 |
| 4096 / original reference | 1.445001376 | 3612.503 | 92 | 126713 | 0 / 0 |
| 4096 / specialized idle release | 0.370813957 | 927.035 | 97 | 188569 | 0 / 0 |

Keep32: enlarging the queue reduces full-buffer events but is slower here.
The default fast path saves a measured0.964210200 seconds per400000 local
drops (4.54x throughput). That is a CPU-side per-update estimate only if an
update releases about400000 comparable last-use handles. It does **not** explain
or establish the cause of the DGX's33.534747679 cleanup seconds. Local retries
never reached the yield/sleep thresholds.

The warm native export contains no OS-runtime or scheduler activity. Intersecting
all nine cleanup ranges finds no CUDA synchronization events or driver
free/wait calls; only64 launches plus64 `cuCtxSetCurrent` calls, totaling
0.263344ms on `DSD-0-0`. It cannot say which CPU thread was busy or spinning.
The next exclusive DGX window must therefore add `osrt` to the launcher's
`--trace=cuda,nvtx` argument, keep GPU memory tracing off, and compare the same
seeded cap4 batches/checkpoint before/after. Use `native-pair.mjs` with fresh
labels, the respective isolated binary paths, `profile --seed-observed-batches`;
its owner-authorization, inactive-live-service and empty-GPU guards remain
mandatory. Compare second-update wall time, summed cleanup and orphan-sweep
time, kernel count, loss/norm, peak memory, and OS-runtime wait/yield/sleep events
by training thread versus `DSD-0-0`. Do not add the local per-drop saving to the
source-circuit saving without measuring their combined remaining handle count.
