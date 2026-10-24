# Local patches

Pinned dependency: `burn-autodiff` **0.22.0**. Original license files are preserved.
The workspace patches this dependency locally.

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
