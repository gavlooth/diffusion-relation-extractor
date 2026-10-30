# Warm triplet objective: offline Nsight analysis

## Scope and provenance

This report analyzes **existing measurements**, not a new GPU run. The measured
source was `01c83d90ff73d2006cf75f7e9fc01f5d89187615`. Subsequent byte, sampling,
message-backward and loss-graph changes are **not** exercised by this trace.
No build, test, GPU workload, source modification or live-v10 operation was
performed during this analysis. A CPU-only SQLite export was created in `/tmp`.

Related documents:

- [Training-cost analysis and candidate changes](triplet_head_cost.md).
- [Original bounded profiling procedure](triplet_gpu_profile.md).
- [Future warm optimizer-window procedure and correctness gates](triplet_warm_gpu_plan.md).

The operator's window record is `local://gpu-window-20261030.md`. Original DGX
artifacts are under
`/home/christos/dre-scratch/triplet-runs/profile-20261030/`:

| Artifact | Evidence used |
|---|---|
| `profile-summary.json` | Run identities, shapes, objective/profile walls, losses, readbacks and phase aggregates |
| `phase-times.csv` | Synchronized phase aggregates across B1/B2/B4 and repeated B1 |
| `imported/profile-b1-phases.jsonl` | Session-tagged begin/end intervals for both B1 processes |
| `b1-nsys.nsys-rep` | Repeated B1 CUDA API, kernel, memcpy and OS-runtime trace |
| `b1-nsys.log` | Repeated B1 completion result and capture completion |

The window record reports all four prescribed CUDA gates passing and complete,
finite ten-round objective/backward profiles at B1/B2/B4. Those are the
operator's baseline results, not checks rerun by this analysis. No profile loads
or steps the optimizer, writes a training checkpoint, or measures a full
production logical update.

## Cold/process-cache sensitivity, not a scaling curve

All cases use physical T768/Q512 and byte domain32. The selected documents are
real positive-gold prepared examples. B1/B2/B4 execute sequentially in separate
processes; later shapes can encounter different compilation/tuning/cache work.
The repeated B1 is a separate process captured by Nsight after the earlier cases.

| Run | Physical B | Objective s | Whole profile s | Encoder s | Advance s, ten rounds | Byte marginals s, inside advance | Round backward s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial B1 | 1 | 85.184721 | 88.860613 | 7.535959 | 16.162972 | 4.335470 | 25.249142 |
| B2 | 2 | 44.393543 | 46.963651 | 2.510128 | 11.733782 | 5.480639 | 18.446964 |
| B4 | 4 | 61.460701 | 64.001033 | 1.057938 | 22.288648 | 11.572915 | 21.304853 |
| Repeated B1, Nsight | 1 | **13.754005** | **16.347260** | **0.443149** | **5.944691** | **2.678067** | **2.667631** |

Initial and repeated B1 use document `1194841` (`sredfm`, language `ca`),550 valid
tokens, identical text hash
`7591fdf4775723cc7f2b26e66de09a8e499b28d45b40db3bd10a97c31298ac75`, and identical
reported loss **39.45237731933594**. Their objective-wall ratio is **6.19x**.
This demonstrates large process/cache sensitivity without changing the reported
workload. It is **not a candidate-versus-baseline speedup** and does not isolate
how much cold time belongs to compilation, autotuning, loading or other startup.
There is no equivalent cold Nsight trace supporting that decomposition.

The repeated trace still records1,690 CUDA module-load calls. Here “warm” means
warmed persistent caches relative to the preceding measurements, not zero
process-local initialization or fully warmed ordinary training. Both phase
synchronization and profiler overhead remain. Do not infer a B8/B16 latency,
production update time, scaling law or Adam-memory peak from these rows.

## Counting and interval conventions

- **Kernel count** counts `CUPTI_ACTIVITY_KIND_KERNEL` records, not Rust tensor
  operations, unique names, blocks, lanes or profiler API calls.
- **Kernel seconds** sum `end-start` over those records. All recorded kernels use
  CUDA stream14. Counts and times distinguish the complete capture from the
  objective interval.
- **Device-busy union** merges kernel and memcpy intervals before summing. Copies
  can overlap kernels; adding their durations would overcount busy time.
- **Idle** means no recorded kernel or memcpy executing during the interval. It
  is not a claim that the GPU hardware or CPU was universally idle, nor that all
  gaps can be removed by launch fusion.
- **API seconds** sum host-side CUDA API durations. They overlap GPU work and must
  not be added to phase or device time as independent costs.
- **Logical readback** is the application's wrapped host-download count. Physical
  D2H counts come from memcpy records. Their agreement here does not make the two
  definitions interchangeable in every execution.
- Phase rows are **nested**: byte marginals and sampling are inside advance, which
  is inside the objective. Never add nested phase walls to their parents.

The trace records UTC epoch `1793330084450520022` ns. The repeated phase session
is recorded as `1793330084494541337` in the completion log; JSON number parsing
can display its rounded numeric representation as `1793330084494541300`.
Session selection used the last B1 phase session, not just phase names or IDs,
which repeat between processes. For phase timestamps:

```text
trace_relative_ns = round((phase.unix_time - trace_utc_epoch_seconds) * 1e9)
```

The resulting objective bounds are approximately
`[3118492365,16872735023)` trace-relative ns. Their13.754243s interval differs
slightly from the reported13.754005s phase wall because phase serialization and
start-synchronization boundaries are not identical. Kernel membership uses start
inside the interval. Epoch floating-point timestamps do not support nanosecond
accuracy; sub-microsecond digits here are not a precision claim.

## Warm phase attribution

| Region | Synchronized wall s | Kernel count | Kernel s | Physical D2H count | Module-load API s | Kernel-launch API s |
|---|---:|---:|---:|---:|---:|---:|
| Objective, inclusive | **13.754005** | **156,093** | **6.097990** | **105** | 2.162295 | 0.780528 |
| Encoder | 0.443149 | 2,373 | 0.313880 | 0 | 0.105430 | 0.052803 |
| Source prior | 0.124145 | 137 | 0.065542 | 0 | 0.037970 | 0.000955 |
| Advance, inclusive | **5.944691** | **73,316** | **2.370715** | **84** | 0.352044 | 0.337159 |
| Sampling, within advance | **1.307584** | **5,866** | **1.172051** | **0** | 0.164007 | 0.028401 |
| Byte marginals, within advance | **2.678067** | **46,673** | **0.501943** | **0** | 0.018997 | 0.201795 |
| Round backward | **2.667631** | **30,210** | **1.780949** | **0** | 1.065921 | 0.186328 |

The complete capture has **156,657 kernels /6.104064 kernel seconds**. The564
kernels outside the objective belong to the surrounding measured process, not
missing objective work. Across the complete capture,116,764 kernels (**74.5%**)
last under10us.

Byte marginals have kernel time equal to only **18.7%** of their synchronized
phase wall, with no D2H copies. This identifies a large host/graph/submission
gap, not a byte-table download bottleneck. “Host graph construction” is a
source-supported explanation for the many small operations, not a CPU-stack
measurement. Sampling differs: its kernel time is **89.6%** of phase wall.

### Device-busy union and gaps

Inside the objective timestamp bounds:

| Quantity | Seconds |
|---|---:|
| Kernel+memcpy union busy | **6.200453** |
| No recorded kernel/memcpy running | **7.553790** |
| Timestamp interval | 13.754243 |

The device-busy fraction is **45.1%**. Device-idle gaps, after merging kernels and
memcopies, are:

| Gap length | Gap count | Total s |
|---|---:|---:|
| <10us | 99,896 | 0.450426 |
| 10–100us | 81,789 | 2.511343 |
| 0.1–1ms | 3,742 | 1.483340 |
| 1–10ms | 726 | 1.602381 |
| >=10ms | 48 | 1.506299 |

For comparison, the **complete capture's kernel-only** inter-kernel gaps total
8.065762s, including3.630540s in gaps>=1ms. That is a different interval/activity
definition from the objective's7.553790s device-idle total; it is not a
contradiction or an extra additive cost.

The capture metadata says CPU tracing and thread-state tracing are disabled.
There is no `autodiff_cleanup` phase. The evidence therefore cannot assign these
gaps, or the residual backward wall, specifically to autodiff cleanup,
allocation/refcounting, logging, scheduler waits or individual CPU stacks.

## CUDA APIs, transfers and readback waits

Complete-capture API summary:

| API | Calls | Summed host API s |
|---|---:|---:|
| `cuModuleLoadDataEx` | 1,690 | 2.175882 |
| `cuEventSynchronize` | 1,904 | 1.986476 |
| `cuLaunchKernel` | 156,657 | 0.783293 |
| `cuMemAlloc_v2` | 5,056 | 0.166418 |
| `cuMemcpyHtoDAsync_v2` | 30,399 | 0.154088 |

Much API time overlaps device execution. Intersecting API intervals with the
objective's actual device-idle intervals gives only0.610100s module loading,
0.079429s event synchronization and0.085712s device allocation. These are interval
overlaps, not independent causal speedup estimates. Summed OS-runtime waits span
multiple threads and likewise cannot be subtracted directly from wall time.

| Physical transfer direction | Operations | Bytes | Device copy s |
|---|---:|---:|---:|
| H2D | 30,727 | 1,056,097,802 | 0.123466 |
| D2H | 108 | 9,356,216 | 0.000864 |

The warm objective has105 wrapped readbacks taking0.262914s, including associated
wait/wrapper work; advance accounts for84 and0.215599s. Whole-profile wrapped
readbacks are108 and0.275959s. Raw D2H bandwidth is therefore not the dominant
cost. Even removing all objective readback-wrapper time would account for only
about1.9% of the observed warm objective; moving a wait can also move work into
a different phase rather than eliminate it.

## Proven sampling issue: quadratic cumulative sum

Baseline source paths are relative to the measured repository:

- `vendor/burn-cubecl/src/ops/numeric.rs:355–362`: sum accumulator starts at zero
  and executes FP additions.
- `vendor/burn-cubecl/src/ops/numeric.rs:412–454`: each output-class lane repeats
  the ascending loop from0 through its own class index.
- `crates/dre-relations/src/joint_circuit.rs`: `categorical`,
  `categorical_residual` and the branched sampler.

Despite the vendor comment calling it an efficient parallel scan, this cumulative
kernel does **C(C+1)/2 additions per C-class row**. It is quadratic prefix
recomputation. It does not launch a separate host kernel for each class.

The large scan geometry is an exact match to8192 draws per round
(`B1*Q512*M16`):

| Kernel/role | Calls | Grid | Threads/block | Element count per call | Summed GPU s |
|---|---:|---|---|---:|---:|
| `cumulative_kernel_c_f32_fee96153`, endpoints | 40 | 24608x1x1 | 32x8x1 | 6,299,648 =8192*769 | **0.334903264** |
| Same kernel, relation | 10 | 30144x1x1 | 32x8x1 | 7,716,864 =8192*942 | **0.122383744** |
| `cumulative_kernel_c_f32_801fbd45`, latent states | 100 | 2048x1x1 | 32x8x1 | 524,288 =8192*64 | 0.014457504 |
| Same kernel, document-root rows | 10 | 1x1x1 | 32x8x1 | Launch geometry alone is only an upper bound | 0.000084512 |

The50 large scans consume **0.457287008s**,39.0% of sampling kernel time and3.3%
of the warm objective. The5,866 sampling kernels are not all CDF kernels:
other leading entries include404 `add_kernel_b2b273dc` calls/0.095771s,
72 `elemwise_fuse_31118f24` calls/0.074225s and110 `add_kernel_eab76c14`
calls/0.049783s, plus normalization, reductions, gathers and masks.

### Exact-order replacement contract

A dedicated row scan can consume the existing **materialized FP32 probabilities**
and add them once in ascending class order, preserving each old prefix's FP32
addition order. This removes the need to assume equivalence between exponentials
compiled into different kernels. Required semantics remain:

1. FP32 accumulator starts at zero; no tree/reassociated scan or precision change.
2. First strict `CDF > uniform` crossing with positive probability is selected.
3. Last positive class remains the cumulative-roundoff fallback.
4. Positive-support and finite/uniform-in-[0,1) validity rules remain.
5. Residual origin is **`CDF_at_choice - probability_at_choice`**, not the prior
   prefix; those can round differently.
6. Invalid draws retain the old residual expression with guarded denominator and
   clamp; do not unconditionally replace residuals with zero.
7. NaN/Inf probabilities/uniforms, subnormals, zero support, ties, boundary
   uniforms, expanded/strided inputs and native Int/Bool output semantics require
   unchanged reference comparison.

For the50 large scans, ascending-prefix additions analytically change
**133,399,592,960 ->329,154,560**, or405.28x fewer additions. This is an operation
count, **not** a latency claim. A row-per-draw launch has different occupancy,
access patterns and instruction scheduling; its speed must be measured.

Separately, baseline `categorical_residual` calls `categorical` and then repeats
both exponentiation and cumulative sum. Sharing their probability/CDF removes
half of the100 latent64-state scans: approximately7.2ms of baseline scan time,
plus duplicated exponentiation. Do not attribute the full457ms large-field scan
budget to that small duplicate-CDF cleanup.

## Backward component bounds

These full-trace custom kernel totals lie inside round backward:

| Kernel | Calls | Summed GPU s |
|---|---:|---:|
| `left_backward_kernel_20e65d08` | 104 | 0.263862432 |
| `right_backward_kernel_cb77eb96` | 104 | 0.246592928 |
| `normalization_kernel_121656e3` | 280 | 0.104857504 |
| `backward_kernel_9655a46b` | 280 | 0.072878144 |
| `normalizer_backward_kernel_60432b98` | 280 | **0.072498720** |

Normalizer-backward geometry groups are76 calls at grid256,160 at grid8,40 at
grid2 and4 at grid3, each with128 threads/block. The main backward kernel has
matching counts/geometries. The trace records no arguments establishing which
calls request a transition VJP; equal counts alone do not prove reuse eligibility.

When a transition VJP is already required, using its original ascending-column
subtraction for the reverse-message normalizer avoids repeated score/exp work.
The measured old normalizer-kernel budget is72.5ms, **not a promised saving**.
The combined left/right leaf VJP budget is0.510455s. Neither establishes a
seconds-scale backward improvement by itself, and neither attributes unmeasured
CPU cleanup.

## Implications for the next candidate

| Priority | Source-supported opportunity | Measured baseline region/budget | What is not yet proven |
|---|---|---|---|
| 1 | Fuse exact positive-byte feedback and replace many tiled tensor graphs | 2.678067s wall,46,673 kernels,0.501943s kernel time | Candidate latency, gradients and full-update gain; removing all2.678s is only an unattainable zero-cost ceiling |
| 2 | Exact ascending-FP32 categorical scan and choice/residual fusion | 0.457287s large-class CDF execution, plus surrounding sampling graph | Hardware gain from the405.28x addition reduction; exact-bit GPU equivalence |
| 3 | Reuse reverse-message normalizer VJP from required transition VJP | <=0.072499s old normalizer-kernel budget | Actual eligible launch count and measured saving |

Preserve existing independent FP64 value/gradient gates and fixed-probability
sampling comparisons without relaxed tolerances. None of these proposals should
change cache/support semantics, discrete uniforms, document/slot identity,
EMPTY conditioning, model width, loss weights or optimizer clock. The new GPU
byte/CDF/shared-root gradient gates and ordinary optimizer-update measurements
are specified in the [future window plan](triplet_warm_gpu_plan.md). No candidate
GPU result or completed triplet optimizer update is claimed here.

## Reproducing the CPU analysis

These commands read the existing capture and create only a derived SQLite file;
they do not profile a running process or initialize a GPU workload. The analysis
used installed Nsight Systems2025.3.2 on the DGX:

```sh
nsys stats --sqlite /tmp/kernel-speed-review-b1.sqlite \
  --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,osrt_sum \
  --format csv --output - \
  /home/christos/dre-scratch/triplet-runs/profile-20261030/b1-nsys.nsys-rep
```

Raw aggregate queries, using `sqlite3 -readonly` on that export:

```sql
SELECT count(*) AS kernels,
       sum(end-start)/1e9 AS kernel_seconds,
       min(start)/1e9 AS first_kernel_s,
       max(end)/1e9 AS last_kernel_s
FROM CUPTI_ACTIVITY_KIND_KERNEL;

SELECT streamId, count(*) AS kernels, sum(end-start)/1e9 AS kernel_seconds
FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY streamId;

SELECT copyKind, count(*) AS copies, sum(bytes) AS bytes,
       sum(end-start)/1e9 AS device_copy_seconds
FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind;

SELECT n.value AS api, count(*) AS calls, sum(r.end-r.start)/1e9 AS api_seconds
FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds n ON n.id=r.nameId
GROUP BY n.value ORDER BY api_seconds DESC;

SELECT n.value AS kernel, k.gridX, k.gridY, k.gridZ,
       k.blockX, k.blockY, k.blockZ, count(*) AS calls,
       sum(k.end-k.start)/1e9 AS kernel_seconds
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id=k.shortName
WHERE n.value LIKE 'cumulative%'
GROUP BY n.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
ORDER BY kernel_seconds DESC;
```

For phase attribution, pair JSONL begins/ends by `(session_id,id)`, convert their
UTC timestamps using `TARGET_INFO_SESSION_START_TIME`, then count/sum kernel or
API records with `start >= phase_start AND start < phase_end`. Aggregate equal
phase names only after assigning intervals; keep rounds and sessions separate.
The objective kernel-count query is:

```sql
SELECT count(*) AS kernels, sum(end-start)/1e9 AS kernel_seconds
FROM CUPTI_ACTIVITY_KIND_KERNEL
WHERE start >= 3118492365 AND start < 16872735023;
```

The device-union and idle/API-intersection analysis used read-only `bun:sqlite`
CPU queries for sorted kernel/memcpy/API intervals and an in-memory sweep:

```text
clip every kernel/memcpy interval to the objective
sort by start; covered = objective.start; busy = 0
for [start,end):
    if start > covered: record idle [covered,start)
    busy += max(0, end - max(start,covered))
    covered = max(covered,end)
record any final idle interval through objective.end
for each API name:
    intersect its sorted intervals with the idle intervals
```

Complete-capture kernel-only gaps use the same sweep with kernels alone and no
objective clipping. These definitions explain the different gap totals above.
Do not rerun `nsys profile`, launch `prod_train`, or touch live v10 to reproduce
this offline analysis.
