# Local patches

## Published 0.11.1 rebase and provenance

Pinned source is the actual published `cubecl-wgpu` **0.11.1** archive:
`https://static.crates.io/crates/cubecl-wgpu/cubecl-wgpu-0.11.1.crate`,
SHA-256 `8b2547c41cf892703b8378d005daf35aa588610e110b5a71a1296120bb2d48aa`.
Its VCS metadata identifies commit `11c7f8370461fcc5c83a6097093164aa8ea9b840`,
path `crates/cubecl-wgpu`. Original MIT/Apache license files are preserved.
Old/new archive provenance for all companion vendors is recorded in
`../cubecl-cuda/PATCHES.md`.

Before the upgrade, comparison against pristine published 0.11.0 found exactly one
locally modified source file, `src/runtime.rs`, with the subgroup fix described below;
the other local additions were this document and the preserved `.cargo-ok` marker.
The subgroup fix is absent from published 0.11.1 and is retained in full.

The 0.11.1 runtime changes are merged alongside it: adapter probing serializes Vulkan
instance creation/destruction, shared backend instances survive individual device lifetimes,
and adapter selection uses the resulting `AdapterInfo` values. The new upstream
`tests/dry_run_profiling.rs` regression is included. The published manifests, package lockfile,
and VCS metadata are updated intact, including `std` in defaults, weak forwarding of optional
compiler `std`/default features, and disabling those compilers' implicit defaults.
No existing local source delta was dropped or replaced by a whole-file local overlay.
No builds, tests, formatters, lints, or GPU runs were performed for this rebase; the
regression observations below are historical.


## Variable Vulkan subgroup widths and CubeCL plane width

`src/runtime.rs` reports `adapter_info.subgroup_max_size` as `HardwareProperties::plane_size_max`. CubeCL GEMM uses this value as a compile-time plane width. Its plane-cooperative Dot routine partitions K work by that width and performs a subgroup reduction; CubeCL's matmul setup reads `plane_size_max` directly (`cubek-matmul` 0.3.1, `multi_level/components/batch/gemm/setup.rs`). WGPU does not expose Vulkan's `requiredSubgroupSize` pipeline-stage setting, so an adapter advertising a variable subgroup range (ANV reports 8–32) cannot guarantee that the chosen width matches the subgroup size used for a dispatch.

For non-Apple adapters with variable subgroup width, the patch sets CubeCL's advertised plane minimum and maximum to 1 and omits `Plane::Ops`. This makes plane-cooperative algorithms select their single-lane fallback, which does not depend on a subgroup collective width. Matmul, fusion, and autotuning remain enabled and execute on the GPU. Fixed-width adapters, including Apple Silicon's existing width-32 path, retain plane operations.

The only source delta from the registry's `cubecl-wgpu` 0.11.1 is conservative variable-width handling for `plane_size_min`, `plane_size_max`, and `Plane::Ops` registration in `src/runtime.rs`.

`dre-core::gpu_device()` loads the normal CubeCL config (including environment overrides) and switches to a `-dre-plane-width-1` environment namespace before creating the Vulkan device. This avoids loading persisted autotune choices made with the previous plane width, while keeping a persistent cache for the corrected setup.

## GDN-2 document-aware causal mask correction

This issue was in `dre-gdn2`, not the Vulkan backend or the vendored CubeCL code. The causal depthwise convolution represented `doc_start` as the absolute first-token index and compared it with a zero-padded shifted `doc_start`. At the first token of a document starting at position 0, both values are zero, so equality incorrectly enabled lag `l > 0`. The convolution now builds an explicit position tensor and enables a tap only when `position - doc_start >= lag` and the token is valid. This also removes the shifted-start concatenation used only for the mask.

The correction is in `crates/dre-gdn2/src/layer.rs::causal_depthwise`; the CubeCL WGPU patch above remains only for variable Vulkan subgroup widths. Current regression coverage is `dre-gdn2::gdn2_causal_depthwise_nan_padding_preserves_values_and_actual_gradients_cpu` (independent f64 convolution values and gradients) and `dre-gdn2::gdn2_layer_packed_multiple_rows_matches_separate_documents` (full packed-versus-separate layer values and gradients).

Focused Vulkan-on-GB10 regressions passed after the correction. Current CPU and opt-in CUDA commands for the retained coverage are:

```text
cargo test -p dre-gdn2 --lib gdn2_causal_depthwise_nan_padding_preserves_values_and_actual_gradients_cpu -- --nocapture
./scripts/remote.sh env DRE_TEST_GPU=1 CUBECL_ENVIRONMENT=gdn2-mask-fix-layer-2026 cargo test --release --features cuda -p dre-gdn2 --lib gdn2_layer_matches_f64 -- --ignored --nocapture
./scripts/remote.sh env DRE_TEST_GPU=1 CUBECL_ENVIRONMENT=gdn2-mask-fix-packed-2026 cargo test --release --features cuda -p dre-gdn2 --lib gdn2_layer_packed_multiple_rows_matches_separate_documents -- --ignored --nocapture
./scripts/remote.sh env DRE_TEST_GPU=1 CUBECL_ENVIRONMENT=gdn2-mask-fix-encoder-2026 cargo test --release --features cuda -p dre-encoder --lib packing_equivalence_full_encoder -- --ignored --nocapture
```
