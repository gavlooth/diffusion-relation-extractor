# Local patches

## Variable Vulkan subgroup widths and CubeCL plane width

`src/runtime.rs` reports `adapter_info.subgroup_max_size` as `HardwareProperties::plane_size_max`. CubeCL GEMM uses this value as a compile-time plane width. Its plane-cooperative Dot routine partitions K work by that width and performs a subgroup reduction; CubeCL's matmul setup reads `plane_size_max` directly (`cubek-matmul` 0.3.0, `multi_level/components/batch/gemm/setup.rs`). WGPU does not expose Vulkan's `requiredSubgroupSize` pipeline-stage setting, so an adapter advertising a variable subgroup range (ANV reports 8–32) cannot guarantee that the chosen width matches the subgroup size used for a dispatch.

For non-Apple adapters with variable subgroup width, the patch sets CubeCL's advertised plane minimum and maximum to 1 and omits `Plane::Ops`. This makes plane-cooperative algorithms select their single-lane fallback, which does not depend on a subgroup collective width. Matmul, fusion, and autotuning remain enabled and execute on the GPU. Fixed-width adapters, including Apple Silicon's existing width-32 path, retain plane operations.

The only source delta from the registry's `cubecl-wgpu` 0.11.0 is conservative variable-width handling for `plane_size_min`, `plane_size_max`, and `Plane::Ops` registration in `src/runtime.rs`.

`dre-core::gpu_device()` loads the normal CubeCL config (including environment overrides) and switches to a `-dre-plane-width-1` environment namespace before creating the Vulkan device. This avoids loading persisted autotune choices made with the previous plane width, while keeping a persistent cache for the corrected setup.
