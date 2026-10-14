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

## GDN-2 section

The recurrence op uses 32-token dispatch segments; backward runs one value column per work item and reduces key-channel gradients across columns in a separate dispatch. These historical measurements cover **one direction only** (the raw recurrence op, not both directions or the full bidirectional layer). They used one warm forward-plus-backward run followed by one timed run with device synchronization. Current M0b runs use three warm-ups and five timed runs. Historical timings from `cargo test --release -p dre-gdn2 --lib gdn2_m0b_warm_forward_backward_timing -- --nocapture`:

| Batch | Tokens | Warm forward + backward |
| ---: | ---: | ---: |
| 1 | 2048 | 238.726 ms |
| 4 | 2048 | 596.553 ms |

The short-shape scaling test `gdn2_kernel_scaling_timing` also measured B=1 forward-plus-backward at T=8, 32, and 128: 4.195 ms, 8.084 ms, and 26.394 ms, respectively (one warm run, one timed run, and device synchronization for each size).

## Vulkan on GB10

The DGX Spark exposes the NVIDIA GB10 as Vulkan adapter 0 with `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`; llvmpipe is adapter 1 and reports as a CPU. `dre_core::gpu_device()` selects `DeviceKind::IntegratedGpu(0)`, matching the local Intel iGPU and the Spark GB10. The GB10 reports a fixed Vulkan subgroup size of 32 (`minSubgroupSize = maxSubgroupSize = 32`), so the vendored CubeCL workaround for variable subgroup widths does not change its plane settings.

Run remote commands through `./scripts/remote.sh <cargo arguments...>`. It syncs the workspace to `dgx-christos:~/code/diffusion-relation-extractor`, excludes `target/` and `.jj/`, and sets `CARGO_BUILD_JOBS=12`.

The `DRE_M0B_BATCH=4` selector runs only the B=4 kernel timing and skips dense attention baselines.

```sh
./scripts/remote.sh env DRE_M0B_BATCH=4 cargo test --release -p dre-attention --lib m0b_attention_timing -- --nocapture
./scripts/remote.sh env DRE_M0B_BATCH=4 cargo test --release -p dre-gdn2 --lib gdn2_m0b_warm_forward_backward_timing -- --nocapture
```

### Attention kernel

The B=4, T=2048 timings measure forward plus backward, with three warm-ups and five timed runs (milliseconds):

| Timed runs (ms) |
|---|
| 314.037, 313.562, 314.872, 313.976, 313.227 |

### GDN-2

The raw recurrence op covers one direction only (not both directions or the full bidirectional layer). T=2048, three warm-ups and five timed forward-plus-backward runs, each in its own process with a fresh `CUBECL_ENVIRONMENT` (milliseconds).

The scan, backward, and reduction kernels launch one logical task per cube, and `CubeDim::new(&client, 1)` gives a full 32-unit plane. All three kernels now stop every unit except unit 0, so exactly one unit owns each write. Before this change only backward did; in scan and reduction all 32 units repeated the same task and wrote the same addresses. Current kernels, two runs:

| Batch | Timed runs (ms) |
| ---: | --- |
| 1 | 536.958, 536.713, 389.999, 429.276, 449.452 |
| 1 | 462.204, 469.128, 471.331, 458.180, 465.063 |
| 4 | 1548.004, 1525.993, 1488.710, 1509.274, 1509.366 |
| 4 | 1512.378, 1571.024, 1382.116, 1281.237, 1283.513 |

The same session also ran a build without the unit-0 guard in scan and reduction (the previous kernels):

| Batch | Timed runs (ms) |
| ---: | --- |
| 1 | 409.268, 424.369, 425.615, 416.182, 409.081 |
| 4 | 1315.511, 1320.853, 1310.667, 1429.069, 1437.111 |

An earlier session measured the previous kernels at B=4 as 1320.847, 1320.644, 1318.872, 1319.107, and 1318.344 ms. The ranges overlap, so on the GB10 the duplicated work cost no measurable time and the guard brings no measurable speedup. A likely reason (not measured) is that a plane runs its units in lockstep, so 31 duplicate units take about as long as one. Run-to-run spread across sessions (about 390–540 ms at B=1, 1280–1570 ms at B=4) is larger than any difference between the two builds.
