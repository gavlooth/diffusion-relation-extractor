# Local patches

## Variable Vulkan subgroup widths and CubeCL plane width

`src/runtime.rs` reports `adapter_info.subgroup_max_size` as `HardwareProperties::plane_size_max`. CubeCL GEMM uses this value as a compile-time plane width. Its plane-cooperative Dot routine partitions K work by that width and performs a subgroup reduction; CubeCL's matmul setup reads `plane_size_max` directly (`cubek-matmul` 0.3.0, `multi_level/components/batch/gemm/setup.rs`). WGPU does not expose Vulkan's `requiredSubgroupSize` pipeline-stage setting, so an adapter advertising a variable subgroup range (ANV reports 8–32) cannot guarantee that the chosen width matches the subgroup size used for a dispatch.

For non-Apple adapters with variable subgroup width, the patch sets CubeCL's advertised plane minimum and maximum to 1 and omits `Plane::Ops`. This makes plane-cooperative algorithms select their single-lane fallback, which does not depend on a subgroup collective width. Matmul, fusion, and autotuning remain enabled and execute on the GPU. Fixed-width adapters, including Apple Silicon's existing width-32 path, retain plane operations.

The only source delta from the registry's `cubecl-wgpu` 0.11.0 is conservative variable-width handling for `plane_size_min`, `plane_size_max`, and `Plane::Ops` registration in `src/runtime.rs`.

`dre-core::gpu_device()` loads the normal CubeCL config (including environment overrides) and switches to a `-dre-plane-width-1` environment namespace before creating the Vulkan device. This avoids loading persisted autotune choices made with the previous plane width, while keeping a persistent cache for the corrected setup.

## GDN-2 document-aware causal mask correction

This issue was in `dre-gdn2`, not the Vulkan backend or the vendored CubeCL code. The causal depthwise convolution represented `doc_start` as the absolute first-token index and compared it with a zero-padded shifted `doc_start`. At the first token of a document starting at position 0, both values are zero, so equality incorrectly enabled lag `l > 0`. The convolution now builds an explicit position tensor and enables a tap only when `position - doc_start >= lag` and the token is valid. This also removes the shifted-start concatenation used only for the mask.

The correction is in `crates/dre-gdn2/src/layer.rs::causal_depthwise`; the CubeCL WGPU patch above remains only for variable Vulkan subgroup widths. The permanent `dre-gpu-check::gpu_reduce_broadcast_correctness` test compares packed and separate raw and normalized q/k outputs.

Focused Vulkan-on-GB10 regressions passed after the correction:

```text
./scripts/remote.sh env CUBECL_ENVIRONMENT=gdn2-mask-fix-qk-2026 cargo test --release -p dre-gpu-check --lib gpu_reduce_broadcast_correctness -- --nocapture
./scripts/remote.sh env CUBECL_ENVIRONMENT=gdn2-mask-fix-layer-2026 cargo test --release -p dre-gdn2 --lib gdn2_layer_matches_f64 -- --nocapture
./scripts/remote.sh env CUBECL_ENVIRONMENT=gdn2-mask-fix-packed-2026 cargo test --release -p dre-gdn2 --lib gdn2_layer_packed_multiple_rows_matches_separate_documents -- --nocapture
./scripts/remote.sh env CUBECL_ENVIRONMENT=gdn2-mask-fix-encoder-2026 cargo test --release -p dre-encoder --lib packing_equivalence_full_encoder -- --nocapture
```
