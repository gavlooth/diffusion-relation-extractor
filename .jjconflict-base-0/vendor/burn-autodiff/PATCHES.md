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
