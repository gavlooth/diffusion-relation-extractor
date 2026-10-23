# DRE allocation safety patch

Pinned source: `cubecl-cuda` **0.11.0**, from its crates.io package. The original `LICENSE-APACHE`
and `LICENSE-MIT` are preserved. This dependency is patched only by this workspace; the Cargo
registry and other workspaces are not modified.

## Pre-driver allocation checks

`compute/storage/gpu.rs::GpuStorage::alloc` calls the budget check before obtaining an allocation
ID or making either CUDA allocation call. One atomic process-wide counter includes every backing
page retained by every CubeCL CUDA stream, not just memory held by live tensors. Each request
reserves its bytes atomically before the driver call; failure rolls the reservation back. A successful
free releases its bytes; a failed free keeps them charged. The existing per-storage counter is
retained as an additional check, but is not mistaken for an aggregate cross-stream cap.

- `DRE_CUDA_MEMORY_LIMIT_BYTES`: default and compiled maximum **80,000,000,000 bytes** (decimal 80 GB).
  May be lowered, including to zero, but values above that ceiling fail at storage initialization.
- `DRE_CUDA_MEMORY_RESERVE_BYTES`: default and minimum **27,000,000,000 bytes** (decimal 27 GB). May be raised;
  values below the safety floor fail at initialization.
- A checked addition rejects a backing allocation if `allocated + requested` overflows or exceeds
  the configured limit. Rejection returns `IoError::OutOfMemory` before calling the CUDA driver.
- On Linux, `/proc/meminfo` is read immediately before each nonempty backing allocation. Reject
  with `IoError::OutOfMemory` if `MemAvailable - requested < reserve`, including subtraction
  underflow. Missing, malformed or unreadable `MemAvailable` fails closed with `IoError::Unknown`.
  The input buffer is reused between checks. The host-reserve check is Linux-specific; other
  CUDA hosts still enforce the backing-page cap.
- `DRE_CUDA_BUDGET_DIAGNOSTICS=1` reports whether a refusal came from the per-storage cap,
  aggregate process cap, host reserve, or CUDA driver. It leaves the original `OutOfMemory`
  variants and reclaim/retry behavior intact and is disabled during ordinary production.
- `DRE_CUDA_ALLOCATION_LOG_MIN_BYTES=<bytes>` prints every successful backing allocation of at least
  that size with the committed total afterwards. Diagnostic only; unset in production.

These limits were updated on 16 Oct 2026 for exclusive Spark training. The project guard checkpoints
and stops below 30GB MemAvailable and hard-exits below 27GB. Finalists must complete 30 continuous
updates with CUDA peak at most 72GB and minimum MemAvailable at least 32GB. Trial/service host scopes
use MemoryHigh=74G, MemoryMax=80G and no swap. Host watchdog policies are independent; see
`docs/benchmarks/prod_training.md` for the operator's watchdog changes and rollback command.

`dre_core::gpu_device()` explicitly selects the synchronous CUDA backing allocator. CUDA's separate
asynchronous allocator pool can retain driver allocations beyond CubeCL's tracked backing pages;
using the synchronous allocator avoids that untracked pool. If the runtime was initialized first
with an asynchronous allocator, core refuses to proceed rather than silently running unprotected.
Default Vulkan builds are unaffected.

The checks prevent this process from submitting a disallowed request. They are not an atomic
reservation against allocations by other processes, and do not account for host allocations,
CUDA contexts, compilation or driver overhead as part of the backing-page cap. The production
host-memory watcher and process cgroup remain separate protection layers. An allocation denial
can stop the current GPU computation; it is not a guarantee that training can produce a final
checkpoint after an out-of-memory error.

## Public backing-memory measurements

The same dependency exports `cuda_memory_usage() -> CudaMemoryUsage`, reachable without another
dependency through `burn::cubecl::cuda::cuda_memory_usage()` when CUDA is enabled.

| Field | Meaning |
|---|---|
| `committed_bytes` | Current successfully allocated CUDA backing bytes held by CubeCL, including retained pool pages across all streams |
| `peak_committed_bytes` | Process-lifetime high-water mark of committed backing bytes |
| `reserved_bytes` | Committed backing bytes plus outstanding pre-driver allocation reservations |
| `peak_reserved_bytes` | Conservative high-water mark of the cap counter; failed driver allocations can contribute |

The getter performs only four CPU atomic loads: no CUDA call, allocation, device creation or
synchronization. Commit and successful-free bookkeeping update the counters; failed allocations
roll back reservations without increasing committed bytes. Neither high-water mark resets when
memory is freed. Concurrent updates can occur between snapshot fields.
`reset_cuda_memory_peaks()` restarts both high-water marks at the current counters. Only opt-in phase
telemetry (`DRE_MEMORY_PHASES=1`) calls it; production never does.

These are **CubeCL backing-memory measurements, not total physical GPU usage**. They exclude
CUDA context/module/driver overhead, allocations by other libraries/processes and pinned CPU
storage. For production JSON, `cuda_pool_peak_bytes` can use `peak_committed_bytes`; report the
reserved high-water mark separately and identify it as conservative. Cgroup RSS and host
`MemAvailable` must not be substituted for either counter.

## CPU-only regression tests

```
CARGO_TARGET_DIR=target cargo test --release --manifest-path vendor/cubecl-cuda/Cargo.toml --lib compute::storage:: -- --skip zero_size_allocations
```

The allocation-over-cap test calls the actual `GpuStorage::alloc` with a null CUDA stream and a
request of `u64::MAX`; it must return `IoError::OutOfMemory`, with no storage entry or allocated
bytes. It creates no CUDA context and launches no GPU work. Additional pure tests cover addition
overflow, exact reserve boundaries, subtraction underflow and `/proc/meminfo` parsing/units.
The existing GPU-backed zero-size test is deliberately excluded from this CPU-only command.
The cross-stream accounting test fills the shared budget through two independent reservations,
checks that their sum cannot cross the cap, and checks rollback and arithmetic overflow.

The vendored manifest has its own empty `[workspace]` table so this CPU-only test target does not
become part of the application workspace's default build. On a GNU-ld host, use
`RUSTFLAGS=-Clink-arg=-fuse-ld=lld` for the LLVM static archives, as on the Spark aarch64 target.

## Observed safety proof (15 Oct 2026)

- Local CPU-only test: **6 passed**, zero failed, including process-wide cross-stream reservations
  and committed-versus-reserved high-water marks;
  no CUDA context was created.
- Application integration: `cargo check --release -p dre-core --features cuda` passed.
- Spark CPU-only proof: **4 passed**, zero failed, in a user systemd scope with `MemoryMax=70G`,
  `MemoryHigh=65G`, the two byte limits above, and `timeout --kill-after=10s 600`.
  An independent one-second host-memory watcher was set to stop the scope below 35,000,000,000
  available bytes. Minimum observed `MemAvailable` was **113,207,205,888 bytes**; the watcher did not
  stop the proof. NVIDIA Xid count was **0 before and 0 after** the proof (after the reported reboot).
