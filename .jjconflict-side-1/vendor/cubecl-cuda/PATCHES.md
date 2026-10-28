# DRE allocation safety patch

Pinned source: `cubecl-cuda` **0.11.1**, from its published crates.io package. The original
`LICENSE-APACHE` and `LICENSE-MIT` are preserved. This dependency is patched only by this
workspace; the Cargo registry and other workspaces are not modified.

## Stable 0.11.1 / CubeK 0.3.1 reconciliation

The original vendored trees were compared file-by-file with pristine published `cubecl-cuda`,
`cubecl-wgpu`, and `cubecl-llvm` 0.11.0 and `cubek-matmul` 0.3.0 before rebasing onto the exact
published 0.11.1 / 0.3.1 packages. None of the local source fixes described below was upstreamed
in those new packages, so all are retained. This is a published stable-package upgrade, not an
unreleased-source overlay or an upgrade to CubeCL 0.11.3.

### Immutable source provenance

Each archive is available at
`https://static.crates.io/crates/<crate>/<crate>-<version>.crate`.
SHA-256 values below identify the exact downloaded archive bytes, including the pristine
old packages used to inventory every local delta:

| Crate | Version | Archive SHA-256 |
|---|---|---|
| `cubecl-cuda` | 0.11.0 | `0f10277e142dfaf556d24875cf5b347322892b7d7a0650f85b7590bae95e6a86` |
| `cubecl-cuda` | 0.11.1 | `7091c3152f53c364a140a9f846663561bc2ec1abdee03dcd51d397874293335f` |
| `cubecl-wgpu` | 0.11.0 | `2b8c6f4eb4af39ed3bbb3e4126373d8132cbe018e669172d8d4f1c775b828497` |
| `cubecl-wgpu` | 0.11.1 | `8b2547c41cf892703b8378d005daf35aa588610e110b5a71a1296120bb2d48aa` |
| `cubecl-llvm` | 0.11.0 | `697df4fd08a5a03d8b5b8c544175bbee9f3e68041c67624ae46dd53208baba6d` |
| `cubecl-llvm` | 0.11.1 | `3e2d212a3eea04c3691ff07a7acd42b1d9e3221d8b5b5c6555dd59ae6e70cde9` |
| `cubek-matmul` | 0.3.0 | `59816f7d5baf51ca06f417899ee194d46d76f633541907c94091163b4ade20ff` |
| `cubek-matmul` | 0.3.1 | `11362e390ac15e89a9dad87645a0869e0fa73998c26fc62dfffbca62893b0f28` |

Published `.cargo_vcs_info.json` identifies CubeCL 0.11.0 as commit
`52c5086d3c5e73e56b3ee4cb711bdda495a360f0`, and 0.11.1 as
`11c7f8370461fcc5c83a6097093164aa8ea9b840`, under `crates/<crate>`.
CubeK matmul 0.3.0 identifies commit `b6ac1f2ee54c773f345c0bfbd9f330c9022cc3a8`,
and 0.3.1 identifies `245851cc83e95e179b91bc145c2b3a1e305bfdba`, both under
`crates/cubek-matmul`. These commits describe pristine upstream provenance, not the locally
patched contents.

Existing packaging choices are retained: CUDA and matmul omit `Cargo.toml.orig` and
`.cargo_vcs_info.json`; CUDA, LLVM, and matmul omit their package-local `Cargo.lock`.
The provenance above records the omitted upstream metadata without adding new files.
WGPU retains its package-local lockfile and original manifest, both replaced with the
published 0.11.1 versions, its updated VCS metadata, and its existing `.cargo-ok` marker.
LLVM retains the published original manifest and updated VCS metadata. License files are
unchanged; matmul's published package contains no separate license files.

### CUDA local delta inventory

- `src/compute/storage/budget.rs`, `gpu.rs`, `storage/mod.rs`, and `src/lib.rs` retain the
  complete pre-driver cap/reserve checks, atomic cross-stream reservations, rollback on failed
  allocations, accounting released only after successful free, allocation diagnostics, public
  committed/reserved current/peak telemetry, peak reset, and CPU-only regression tests described
  below. Synchronous allocation selection remains the application's existing policy; both
  backend allocator paths retain the pre-driver checks.
- `src/compute/context.rs` retains backend-aware cache identity and the
  `llvm-scalar-f32x2-v1-metadata-abi-v2` namespace, with its cache-exclusion regression. It also
  retains the per-kernel LLVM metadata-ABI choice; `server.rs` uses that same decision for host
  launch arguments, including cached modules. The existing resource-loop cleanup is retained.
- `src/compute/ptx_failure.rs`, `compute/mod.rs`, and `context.rs` retain error-only
  `cuModuleLoadDataEx` JIT diagnostics, the stack-backed 16 KiB error log, driver/PTX/cache-origin
  metadata, poison-error mapping, and optional `CUBECL_PTX_FAILURE_DIR` capture. Captures preserve
  exact PTX bytes including the trailing NUL, include fresh LLVM/C++ source when available,
  and never overwrite earlier evidence. The existing replacement of the successful-load
  `CUBECL_CUDA_DUMP_PTX` dumper remains intact, as do the artifact/log tests.
- The isolated `[workspace]` in `Cargo.toml` is retained for allocator-only regression tests.

Published CUDA 0.11.1 changes only manifests, package lockfile, and VCS metadata relative to
0.11.0; its runtime/build/test sources are identical. The vendored manifest incorporates all
published version changes while retaining its local workspace table. The only adjustment to
existing local CUDA source is updating the PTX failure report's package-version labels to
0.11.1.

### Companion LLVM local deltas and upstream changes

The existing local patches in `vendor/cubecl-llvm` are retained:

- `src/nvptx/abi.rs` exposes `MAX_KERNEL_PARAMETER_BYTES = 0x7ffc` and the saturating
  `grid_constants_fit` decision, accounting for buffer pointers, optional dynamic metadata,
  and padded static metadata. Boundary/overflow and captured 1,685-buffer regressions remain.
- `src/shared/base.rs` falls back from by-value static metadata to the device-buffer ABI when
  that entry-point parameter limit is exceeded. `src/nvptx/offline_tests.rs` retains the
  compiler/host ABI agreement regression at the aligned limit.
- `src/nvptx/codegen.rs` requires LLVM's `nvptx-no-f32x2` option to keep FP32 register lanes
  scalar on the affected CUDA toolchain. The exact `fixtures/packed_sum_carry.ll` module
  and offline PTX regression remain intact; tensor vectorization and FP32 arithmetic are
  not replaced with reduced-precision operations.

All published LLVM 0.11.1 changes are incorporated: docs.rs skips native LLVM setup,
`tracel-llvm-bundler` is updated from `23.1.0-3` to `23.1.0-4`, CPU optimization uses a
native target machine with the host triple/data layout/features, and every backend passes an
explicit target machine to LLVM's pass pipeline. The shared module and AMDGPU/CPU codegen
files had no local deltas and use the pristine new files. The NVPTX `run_passes` call is
updated in place, preserving its local scalar-FP32 option and regression.

### Companion matmul local delta and upstream changes

`vendor/cubek-matmul/src/multi_level/definition/blueprint.rs` retains the complete local
IEEE-FP32 policy: ordinary F32 matmul is not silently narrowed to TF32 for accelerators;
unsupported accelerator candidates decline so the planner can choose a full-F32 kernel.
Existing flex32-to-F16 handling and BF16 tensor-core selection are unchanged.

All published matmul 0.3.1 changes are incorporated: CubeCL dependencies move to 0.11.1,
CubeK dependencies to 0.3.1, plane-selector compensation no longer narrows a legal cube
below one plane, and the upstream small-F32 CMMA execution regression is retained unchanged.
That upstream test assumes an available F32 accelerator path; the local IEEE-FP32 policy
can intentionally decline a TF32-only path, so its expectation must not be confused with
the application's full-F32 fallback behavior.

The WGPU inventory and its upstream instance-lifetime/feature changes are recorded in
`../cubecl-wgpu/PATCHES.md`. No builds, tests, formatters, lints, or GPU runs were performed
for this rebase. The observed safety proof later in this file predates this upgrade.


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
