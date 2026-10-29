# M0b — attention timing

## Attention section

The CubeCL kernel and the Burn dense baseline at B=1,T=1024 used three warm-ups and five timed forward-plus-backward runs with device synchronization each run. The T=2048 dense baselines used one warm-up and one timed run. Values are milliseconds:

| Workload | Timed runs (ms) |
|---|---|
| Tiled CubeCL attention, B=1, T=2048 | 453.254, 440.361, 444.637, 428.945, 445.271 |
| Tiled CubeCL attention, B=4, T=2048 | 1697.856, 1648.841, 1577.831, 1550.781, 1447.517 |
| Burn dense masked attention, B=1, T=1024 | 147.586, 149.287, 184.645, 145.780, 150.404 |
| Burn dense masked attention, B=1, T=2048 | 549.548 |
| Burn dense masked attention, B=4, T=2048 | 2109.500 |

The tiled attention kernel is faster than dense masked attention at B=1 and B=4,T=2048 in these runs. The CubeCL kernel uses shared K/V tiles in forward and query-owned dQ, plus shared query/output/gradient tiles in key-owned dK/dV.

## Vulkan on GB10

The DGX Spark exposes the NVIDIA GB10 as Vulkan adapter 0 with `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`; llvmpipe is adapter 1 and reports as a CPU. `dre_core::gpu_device()` selects `DeviceKind::IntegratedGpu(0)`, matching the local Intel iGPU and the Spark GB10. The GB10 reports a fixed Vulkan subgroup size of 32 (`minSubgroupSize = maxSubgroupSize = 32`), so the vendored CubeCL workaround for variable subgroup widths does not change its plane settings.

Run remote commands through `./scripts/remote.sh <cargo arguments...>`. It syncs the workspace to `dgx-christos:~/code/diffusion-relation-extractor`, excludes `target/` and `.jj/`, and sets `CARGO_BUILD_JOBS=12`.

The `DRE_M0B_BATCH=4` selector runs only the B=4 kernel timing and skips dense attention baselines.

```sh
./scripts/remote.sh env DRE_M0B_BATCH=4 cargo test --release -p dre-attention --lib m0b_attention_timing -- --nocapture
```

### Attention kernel

The B=4, T=2048 timings measure forward plus backward, with three warm-ups and five timed runs (milliseconds):

| Timed runs (ms) |
|---|
| 314.037, 313.562, 314.872, 313.976, 313.227 |

