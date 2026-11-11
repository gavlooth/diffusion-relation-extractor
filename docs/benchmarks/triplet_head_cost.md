# Triplet head cost: current accounting and historical evidence

> **Implementation verification, not a quality gate (2026-11-11).** The corrected prior-policy baseline and final γ0.1/sampled-depth production-shaped update both completed. Current affected behavior, save/reload and paired native54 diagnostics passed their correctness checks. Refinement did not improve the measured checkpoint's quality. Owner-authorized production continuation is a separate subsequent operation. Backing/residency are not peak live memory; historical tables retain their original policies/shapes.

### Current affected behavior verification (2026-11-11)

Source361b9370 completed17 pure behavior/conversion cases and16 CUDA cases in23 invocations; latest f8c155f1 CUDA libraries/binaries also compile. Evidence `/home/christos/dre-scratch/soft-diffusion-regressions-361b9370/summary.json`. Includes exact support, source/NONE gradients after metadata reuse, document/padding/interleaved-slot isolation, deterministic depths/resume, training/extraction prefix parity, partial unknown masks, K1/2/4 modal insertion, circuit-only max-slot selection and full source/definition/prior/model gradient agreement. Managed pause11.6611min; production restored active/running, no private test processes.

Controlled default-γ fixture: cross-slot hidden max difference0.032210033; target NLL0.11139344→0.11850211 (worse, not useful-refinement evidence); graph query/key max gradient0.0017214713/0.002153059. Numerical repeatability and document isolation passed.

The Q2/H64 gradient oracle measured streaming34.7809s first, retained4.0158s second in the same process after releasing streaming device outputs. Cold/JIT/order effects are not isolated, so this is not evidence of an8.7× production speedup. Sampled live bytes before/after: streaming11,245,672/18,163,592; retained11,307,912/18,176,016. Backing after both30,576,640B; neither is a peak-live observation or a real-packing memory comparison. Keep streaming production; retained stays test-only. Final-policy real packed update and labeled cohort remain unexercised until separately recorded.

### First real-checkpoint representative costs (2026-11-11)

Source6b5d48a9, immutable raw2074 conversion, fixed native54 identity `cfebfaef3b4dd45c42a6c5b5feb0f6cd06fd7fdc905d85fe2e842f14a097476f` (54 rows/53 unique hashes). Actual median-token, longest-token and most-prepared-gold representatives, unchanged text/token limits/query capacity; proposed includes gold diagnostics, provided uses actual native inventories.

| Document | Tokens / queries | Prepared gold assertions | Provided / proposed including diagnostics |
|---|---:|---:|---:|
| Nicky Ladanowski | 240 /256 | 657 | 42.5412s /16.7060s |
| 1180293 | 154 /256 | 4 | 6.7301s /5.0545s |
| 2461151 | 887 /512 | 3 | 23.7565s /9.2226s |

Setup68.6040s separately. Mean/max paired document cost34.6703/59.2472s; setup+54×mean/max =1940.8006/3267.9537s. These extrema-selected observations are neither an unbiased mean nor a guaranteed bound. A3600s full both-mode cap is the rounded110% maximum-representative envelope, not an easier cohort. Other command caps2340s plus3600s cohort =99min; a115min reservation leaves16min for saving/recovery, whose observed prior overhead was about0.67–1.61min but has no hard bound.

Evidence `/home/christos/dre-scratch/soft-diffusion-native54-cost-20261111-followthrough1/evidence/native54-cost-basis.json`. Managed pause3.551983min; production restored active2988395; immutable source/input/converted files unchanged. This run predates the precise positive-competition/tie loss-attribution correction. Its mechanism/timings are real, but the corrected source's representative check remains required before the final cohort.

Corrected-source78294677 representative verification also passed (new tuple-rank/tie distinctions plus first/final invariants). Setup59.83095s; provided/proposed means19.35503/10.28878s; paired mean/max29.64381/53.55383s. Setup+54×mean/max1660.59657/2951.73784s;3600s cap retained, covering the earlier cold envelope too. Evidence `/home/christos/dre-scratch/soft-diffusion-native54-cost-20261112-followthrough2/evidence/native54-cost-basis.json`. Pause3.469033min; production active3040665, no private processes, inputs unchanged. At22:25:31Z all earlier rolling pauses totaled123.43205min; adding the115min final reservation gives238.43205/240, allowed. This is a reservation check and representative estimate, not an observed full-cohort/runtime result.

### Final integrated verification

Compiled source78294677, real raw2074→2075:90documents/8117tokens, five microbatches and unchanged128document/8192token limits,512token/2048query row targets, unfrozen encoder. Update575.909841s; whole command591.246s; finite loss2.849367611 and gradient norm23.750993246. Backing peak49,644,830,720B, committed after cleanup4,205,838,336B; maximum sampled private-process residency45,483MiB. Peak live/category-live peaks remain unobserved. Static parameter/Adam payload391,353,256/782,706,408B. The575.91s versus602.10s baseline is not a controlled speedup: policy, inputs to the denoiser and cache/first-use conditions differ.

There were18 physical detached passes: five matching, five first corrupted predictions and eight further prefixes. The extra eight measured4.693156s total. Input-depth counts0/1/2/3 were45/16/21/8; all90 documents were in the continuous-noise origin on this update (the existing15% all-hidden atom is shared across an update). Gamma updated0.1→0.1001834795. Field visibility/strengths and every decomposed loss are in `summary.json`; negative coefficient remains1.

Synchronized totals (nested, not additive): host reference/CSR0.461933s, upload0.012774s, pointer support0.051401s, matching head46.851584s, proposals12.722297s, corruption6.988412s, first corrupted predictions3.076442s, attached head1.626175s, source-false complement198.447679s, attached backward99.219566s, prior backward28.840490s, encoder backward83.646722s and optimizer3.778518s. The selector's measured cost does not justify a new batching implementation.

Native policy conversion retained complete model/Adam/resume bytes. Save/no-update reload retained656 model and1312 optimizer tensor payloads plus typed metadata exactly, and cursor/RNG/schedule/counters; native Duration serialization changed elapsed time by0.08microseconds only. Proposed/provided CLI commands passed40.210/33.105s. The single all-mode native54 run took389.822s, with54 proposed documents and42 provided successes;12 ambiguous shared-span/multiple-cluster inventories were explicitly rejected, not repaired or counted as zero.

| Proposed native54 | Step1 | Step4 |
|---|---:|---:|
| TP /FP /FN | 63 /11 /224 | 64 /50 /223 |
| F1 | 0.34903047 | 0.31920200 |
| Fixed first-assignment gold NLL (52 paired positive documents) | 6.54812314 | 7.21191121 |
| Gold missing from pool /losing EMPTY | 161 /25 | 126 /8 |
| Higher-ranked positive competitor /final projection loss | 30 /8 | 78 /11 |

Paired53-record-cluster bootstrap (54 fixed exposures,2000 draws): ΔF1−0.02982848,95% interval[−0.06498175,0.01421423]; Δgold NLL+0.66378807,[0.38044577,0.97256283]. This is document uncertainty at one checkpoint/seed, not training/checkpoint uncertainty. On42 mutually successful rows, proposed/provided invalid-random rates0.370710/0 and gold tuple pool coverage0.556604/0.839623. Unique counts are positive **slot/raw-tuple events**, not independently deduplicated document facts; no cross-slot unique-fact count is asserted.

Evidence root `/home/christos/dre-scratch/soft-diffusion-final-20261112-followthrough3/evidence/`: `summary.json`, `phase-and-proposal-measurements.json`, `native-save-reload-proof.json`, `native-policy-update-proof.json`, `paired-real-checkpoint-summary.json` and full `native54-report.json`. First offline attempt used an incomplete snapshot; corrected to the full immutable short5 bundle for the separate policy-byte check only. Actual training always used clean raw2074 with production packing. Managed final pause17.99075min; old production restored active3049011, no private PIDs, all inputs/unit/binary/options unchanged. No quality improvement or deployment inference follows.

## Current accounting contract

- Training costs include detached all-hidden matching/inventory, the first corrupted-state prediction where needed, and the maximum selected document prefix depth in each physical batch. Each own-prediction document draws input depth uniformly1..K−1; first advance is hidden-field-only, later detached steps fully revise unsupplied state. Exactly one attached weight1 clean-target pass plus separately valid auxiliaries and required encoder/prior backwards remain. Report actual physical detached passes, not average depth multiplied by0.5.
- Extraction runs K4 with40 circuit draws per slot per step, retains distinct raw proposals plus a legal final modal candidate, and evaluates every pooled event under the last circuit. Include source/definition encoding, graph work, legal byte sampling, raw-event scoring, constraints, aliases and public evidence in end-to-end cost.
- `FieldReference` holds document-local legal-pair ignorance and complete graph edges. Report `sum_doc(q_doc²)` plus private padded self-edges, not the square of an entire packed row. At a single document's Q2048 there are4,194,304 directed pairs. New graph γ0.1 opens initial communication but adds no tensor/kernel versus the same interpolation at zero. These are arithmetic/code facts, not measured speedups.
- Report paired first/last-step gold likelihood/F1 and K-budget utility alongside latency, throughput and peak-memory boundaries (D9/D10). Distinguish cold compilation/loading, synchronized device-inclusive work, host submission and save/pause overhead. Allocator backing, live-used bytes and physical device memory are different quantities.

H016 remains `KILLED`: its registered graph contrast moved in the wrong direction despite passing correctness checks. The owner authorized the mandated implementation despite that result, not deployment, production cutover, a new experiment or long training. Its synthetic timings and uninstrumented peak memory do not establish v7 runtime or usefulness. Frozen ledgers/results remain unchanged.

### Review follow-through measurement requirements

The corrected baseline must use the actual saved production configuration/data identities and report logical document/token limits separately from physical B/T/Q axes. Existing phase profiling should distinguish source preparation, host legal-reference/CSR construction/upload, detached prefixes, corruption selection/readback, attached head, circuit losses, backward and optimizer; nested phases are not additive. Compilation/first-use, diagnostic and checkpoint time stay separate.

Count parameter/Adam payloads, encoder tape, source priors, immutable support/state/reference/graph data, pool and circuit intermediates. `memory_phase` can expose synchronized **sampled** live-used/padding bytes and backing peaks; samples are not a continuously observed peak-live value. Report unavailable live peak honestly. Process GPU residency is a third measure. Compare retained/streaming gradient agreement and actual cost at the same workload before changing the sole production path; do not use a tiny retained oracle to assert production packing fits.

Current repairs retain the hard-negative most-probable-other law, exact constraints, complete document connectivity and negative weight1. Batch corruption work only if the measured profile justifies its added code. Shared immutable metadata must not detach source/NONE/projection gradients or cache across physical batches. Future evidence belongs here with its source/checkpoint identities; no new timing or memory result is asserted by these instructions.

### Corrected production-shaped baseline before optimization

Source `7280e5ce`, private executable SHA256 `5b15efb53770f695c050ffc606ae93bf4536d093935e05f3a4b171b3b2ea4994`, immutable raw2074 conversion. Active saved workload inspected: logical128documents/8192tokens, physical row targets512tokens/2048queries, unfrozen encoder. Actual2074→2075 update used90documents/8117tokens in five microbatches: three4×512×2048, one1×512×2048, one4×512×1024. Exact document edges5,898,240 plus7680 private padded self-edges.

| Measurement | Observed |
|---|---:|
| Update / command including startup+save | 602.104s /616.745s |
| Loss / gradient norm | 2.6124489084 /15.3845106033, finite |
| Allocator backing peak committed/reserved | 49,582,964,736B |
| Maximum sampled process GPU residency | 45,424MiB |
| Parameter / Adam tensor payload | 391,353,256B /782,706,408B |
| Peak live / per-category live peak | unavailable |

Existing synchronized phase totals: source encoder23.775s, relation encoder29.126s, priors7.760s, attached head1.835s, attached backward103.794s, prior backward30.123s, encoder backward87.346s and optimizer3.720s. Nested totals overlap. Coarse observed setup intervals sum0.525s for pointer/reference/CSR/upload,78.573s for detached/matching/corruption setup,228.663s for attached losses/auxiliaries. These are not isolated corruption/CSR/JIT measurements.

Evidence: `/home/christos/dre-scratch/soft-diffusion-packed-baseline-7280e5ce-20261111T2135/evidence/summary.json`. Managed pause11.893min; production active/running MainPID2969436 afterwards; inputs and production files unchanged. No throughput or quality comparison with the final repair follows from this older-policy baseline.

The prescribed exact-reservation CSR and shared pointer metadata changes were prepared while this unchanged pinned baseline ran. The duplicate was proven directly: detached/attached constructors received identical plan, source covers and byte bucket; only learned source/NONE values differ. The replacement shares masks/legal supports/products and rebuilds only those values, retaining their gradients. CSR now enumerates document query runs and reserves the exact edge total, including arbitrary slot permutations and private padding. The coarse0.525s baseline interval supplies no claim of a material end-to-end speedup. Hard-negative batching is not justified by a separately measured selector cost and is therefore not added. Streaming remains the sole production gradient path; the retained test oracle measures agreement and cost, but no real-packing retained-memory evidence justifies switching production to it.

## Current integrated verification observations

- Source `db71594a`, converted immutable raw checkpoint2074, logical128documents/8192tokens, configured physical512tokens/2048queries per row: the private attempt advanced through recorded microbatches but hit the nonfinite-update guard before optimizer execution, then its600.003s cap. The checkpoint's failure counter changed2→3 while its step stayed2074. Exact offending parameters were not recorded by that build; source `e9529f37` adds failure-only attribution. A smaller workload cannot by itself explain or dismiss this failure.
- A clean raw2074 short workload reproduced the defect (`e9529f37`, `short4`): loss7.8501777649 was finite, global gradient normNaN, exit78 after102.239s including the existing one retry. Parameter attribution isolated the shared graph and its upstream first attention. `FieldReference` had emitted empty CSR rows for padded physical slots, unlike `SlotPlan`'s required self-edge invariant; fused attention divided0/0 before outer masking. The correction (`7280e5ce`) gives padding only its own self-edge, with no valid↔padding or cross-document edges. The new CUDA full-step regression passed at γ0 and0.75: all present parameter/source/gamma leaf gradients finite; added padding preserved valid hidden values, exact event loss and adjoints. Unpadded/padded losses were10.281473/10.281473 and8.383917/8.383917; γ adjoints were0.048594277/0.04859428 and−0.0046365727/−0.0046365727.
- Completed phase wall durations included247.69/98.20/74.08/78.99s. They include existing synchronization/submission boundaries; kernel compilation was not separately measured. Do not label the difference as warmup or infer a production throughput from those intervals.
- The private process held57,856MiB when inspected during cleanup. This is an observed process allocation, **not peak live memory**. Production was restored after the private process was terminated; the production unit/source were not changed.
- CUDA correctness fixtures establish first-step hidden max-absolute difference0, normalized marginal probability difference5.960464478e−8 and event-logP difference0 versus the masked self-graph reference. They do not establish production-scale cost or quality.
- Existing tiny labeled inference fixture (`58dc3155`, `triplet-query-data`, record SHA256 `4046a84d7fe55ced8459cd2bd5ddc2455bb07384657c93adbc8dd4e89f4b0cfa`) emitted paired exact circuit gold NLL13.6408891678/14.3600902557 and native first/last F1 both0 (TP/FP/FN0/0/1). It uses controlled zero relation compatibility and no training. These exercise reporting, not the migrated checkpoint's quality or H016's signature.
- Fresh clean-source `7280e5ce/short5` repeated only the previously failing real workload, not the production-sized attempt: configured maximum4documents/256tokens and128token/256query row targets; actual3documents/233tokens, one physical microbatch with4×256token×256query padded axes,768active slots. Update2074→2075 completed in49.214878807s (loader through completed optimizer buffers and loader snapshot, excluding checkpoint/diagnostics), loss7.850177764892578, gradient norm124.52897190513539. CUDA allocator peak committed/reserved backing was38,303,690,752bytes, not peak live tensors. Model and Adam payloads changed; γ became0.00018439949781168252.
- No-update reload retained exact loader cursors/pending references/full-width RNG/schedule/counters and model hash. The optimizer container hash changed with serialization order/layout; an offline native BurnPack comparison established exact equality of all1,312 tensors by name, parameter ID, shape, dtype and raw payload, plus every typed scalar and parameter-name mapping. Both files and the per-tensor SHA256 proof remain under `soft-diffusion-verification-7280e5ce-short5/evidence/`. This is state/load equivalence, not a next-update numerical parity or quality comparison.
- Saved2075 CLI extraction completed in proposed/provided modes,32.899s/5.144s command wall time including loading (different sequential modes, not a speedup comparison). Source SHA256 `d93c15af98803dc2d9617e49a4b02a8314f752a74490de5c4d537149fc9a1993`,9tokens,256slots, K4,10,240draws/step, zero probability clamps, source/input IDs unchanged through all four steps. Proposed invalid draws were2518/2413/2288/2212; provided invalid draws were0 throughout. They remain invalid, not repaired into artificial support. The CLI input has no gold labels: these outputs are not gold NLL/F1 or quality evidence. Extraction peak live memory was not measured.
- Verification used private outputs, direct training-child mode, no-fork GPU flock, bounded commands and private-PID finally cleanup. The production USER service/source were preserved and finally observed active/running (MainPID2788078). No production cutover, adaptation comparison or deployment occurred.


## Historical baseline and scope


Baseline: `9b9fc36c`. Shape below is one physical microbatch, **one round**, FP32, frozen encoder, B=4 or 8, T=768, Q=512, H=512, K=64, Z=16, M=16, L=942. Let N=BQ, C=T+1=769, W=L+4C=4018. Byte-axis bucket U is data-dependent (at least 32); gold targets G, canonical token alternatives A, byte aliases J, chosen facts F and known entity-link pairs P are also data-dependent. A logical 128-document batch is not a single physical batch. Ten rounds multiply recurring costs by ten; matching runs only in round one, source-prior preparation/backward once per microbatch. No full-model CPU or GPU run was used to manufacture phase measurements.

## Measured evidence, not extrapolated speedups

The previous authorized DGX window logged B8 allocation refusal after 2391.056 s and B4 replay still had no completed update after 2788.629 s. Diagnostic committed-memory maxima were 79,395,859,456 B and 36,693,504,000 B respectively; these are neither complete live-tensor peaks nor proofs that B4 fits. v10's next successful logical128 update was 124.124332171 s. No circuit/round/phase latency or kernel count was measured there. The earlier approximately 0.16 s circuit measurement at B4/T512/Q256 is a different shape and not a timing of this rollout. Source: `local://triplet-gpu-window-results.md`, archived `window-9b9fc36c-20261030T0001/{smoke-evidence-summary.json,smoke8-fresh-1793315433590.log}`. The archived model config confirms H512/L942/K64/Z16, **slot_chunk=2048**, FP32.

## The 8,725,200,896-byte allocation is a backing page

The diagnostic is emitted by `vendor/cubecl-cuda/src/compute/storage/budget.rs::allocation_log/check` when CUDA storage backs a CubeCL **page**, not when a tensor is declared. The resolved `cubecl-server 0.11.1` adaptive arena (`dynamic/arena.rs::PageSizing::fit`) grows with

`page_bytes = align_MiB(tensor_slice_bytes + 1 MiB)`, subject to the device page cap.

Thus the logged request is **8321 MiB**. A newly growing arena with this page size was triggered by a slice in `(8319 MiB, 8320 MiB]`, but subsequent *smaller* tensors can request additional pages of that same size. Six repeated page requests do not prove six identical huge tensors. `cubecl.toml`'s persistent `size-match` policy does not disable the dynamic adaptive arena.

There is a compelling arithmetic match: a fully materialized root-input RHS at B8/Q512 would have shape `[8,512,1040,512]`, where `1040=2H+Z`; its FP32 payload is `8,724,152,320 B = 8320 MiB`, giving exactly the logged page after slack. Likewise a materialized root-output RHS `[8,512,512,64]` is512MiB and matches the immediately preceding537,919,488-byte513MiB page. **These tensor identities remain [INFERENCE], not an observed or statically proven broadcast allocation.** Tracing Burn Linear, fusion IR/tuner, Cubek input binding and TMA arguments preserves singleton RHS batch dimensions on the routes inspected. The archive lost the producing-operation backtrace and original B8 physical-entry file; `latest/resume.json` retained neither loader state nor failed batch. Inventing an exact tensor origin from the factorization would be incorrect.

The root affine cutover nevertheless removes the repeated Z-axis shared projection and all rank4 root GEMMs by proof of algebra and CPU output/adjoint tests. It therefore precludes this specific broadcast-weight hypothesis while independently saving32.73GFLOP per B4 round. It does **not** justify claiming the historical page request has been reproduced or eliminated on CUDA. The next synchronized phase capture supplies the missing allocation-phase evidence; a surviving giant page requires an operation/shape trace before further tiling.

## Counting convention

All costs below are **static estimates**, not GPU timings. A multiply-add counts as two FLOPs. Exponential/logarithm, masking, reduction and gather work is listed in element lanes separately: assigning a GPU FLOP number to transcendental operations would be misleading. Tensor bytes are the largest named payload/intermediate (not allocator committed bytes, not summed tape liveness). Matmul workspaces, padding, high/low split-coordinate copies, and the attached backward tape add memory. B8 doubles shape-linear entries. Kernel launch counts are source-level work units/estimates; fusion, reduction scheduling, autotuning and tiled backend kernels prevent an exact CUDA launch count from source alone. The profiling plan collects the actual count with nsys. Host synchronization means a device-to-host tensor download; optional phase-boundary barriers add two waits per timed scope and are off in production.

For an explicit scalar-FLOP proxy, the finite-path compensated`two_sum` has6 add/sub operations and`add_pair` has14. The leaf-normalizer kernel evaluates one compensated score twice: about**32 add/sub FLOPs + one exp per NKW lane**. A normalized field readout or transition score has three compensated adds and two scans: about**88 add/sub FLOPs + one exp per lane**, plus output logs/reductions. Infinities/masks shorten paths; comparisons/address arithmetic are excluded. Tracked transition forward statistics can recompute a second score scan for backward. These are dense finite-path upper estimates, not hardware-instruction counts or throughput predictions.

The table below records the original baseline and first cutover`01c83d90`. The later measured warm breakdown and follow-on byte/sampling/backward replacements are described separately below; in particular, the original byte-tile launch counts are not counts for the new fused contraction.

| Part | One-round arithmetic, B4 / B8 | Named payload / peak intermediate, B4 / B8 | Kernel launch work estimate | Host downloads, baseline |
|---|---|---|---|---|
| Cached source prior (once/microbatch, not perround) | imported width28/source512/scorer1024: `I=B(28T−378)`=84,504/169,008 intervals at fullT; scoring `2I[(3H+32)1024+1024²+1024]`=448.76/897.51 GF plus H2 source attention/FF | one1024-wide retained interval activation346.13/692.26 MB over all tiles; scorer tile4096×1024=16.78 MB; two scorer stages and their backward tape remain live until final surrogate | 3 GEMMs perceil(I/4096) score tiles plus H2 attention/FF; once-only prior backward traverses this graph | 0 intrinsically |
| Denoiser source banks | `8 B T H²` = 6.44 / 12.88 GFLOP | four source K/V banks: `16 B T H` = 25.17 / 50.33 MB | 4 GEMMs + masks/layout | 0 |
| Denoiser S1/S2 + graph | slot projections `8 N H²`=4.29/8.59 GF; reads `8 N T H`=6.44/12.88 GF; graph affine+FF `12 N H²`=6.44/12.88 GF; CSR self-edge query graph `O(NH)` | per attention score `4 B heads min(chunk,Q) T`: 50.33/100.66 MB at archived chunk2048; 6.29/12.58 MB with chunk64 | two layers × ceil(Q/chunk), each 4 GEMM/read units + softmax/norm; graph 6 GEMMs + CSR | 0 |
| Pointer/relation heads | pointer projection/read upper accounting `8NH²+8NCH`=10.75/21.49 GF; relation `2NHL`=1.98/3.95 GF | four token logits `16NC`=25.20/50.40 MB; relation logits `4NL`=7.72/15.43 MB | 4 token key/query reads + relation GEMM, norms/masks | 0 |
| Document root neural prepare | `2NZ((2H+Z)H+HK)`=37.04/74.09 GF baseline; affine split saves32.73/65.46 GF/round | baseline root input136.31/272.63 MB; a materialized broadcast RHS would be **4.36/8.72 GB** plus root-output RHS268.44/536.87 MB [INFERENCE: backend path not observed]; flattened affine precludes those copies; hidden67.11/134.22 MB unchanged | root input/output/prior3 GEMMs + broadcast/cat/SiLU; fixed path projects shared base once then adds code rows | 0 |
| Circuit construction / leaf normalization | one base leaf contraction`NKW`=526.65M/1053.29M lanes ≈16.85/33.71 scalar GFLOP + same number of exp; active continuous evidence can add weighted normalizer passes | shared transition component`4NK²`=33.55/67.11MB per high/low tensor; endpoint base tables`16BCK`=3.15/6.30MB; no required`[N,C,K,K]` | 5 leaf-normalizer kernel units per complete pass, projections/gates and split-coordinate reductions | 0 |
| Prepared partition | known-value gathers + cached unknown masses`O(5NK)`; backward`4NK²`=33.55M/67.11M lanes ≈2.95/5.91 scalar GFLOP +33.55M/67.11M exp per branch; then`NZK` root mixture and`NZ` document reductions; EMPTY/statistics add passes | local tables`O(NK)`; rho`4NZK`=8.39/16.78MB; full source-class tensors are not rebuilt by scaled_emissions_using | ≥4 message kernels per branch + gathered emission/mask/reduction units; baseline repeats this at every raw-event call, now one attached and one detached prepare | 0 |
| Leave-one-slot root / field marginals | cavity reductions`O(NZK+NZ)`; normalized field readout`NKW`≈46.34/92.69 scalar GFLOP +526.65M/1053.29M exp per branch, plus transition work; field-self-exclusion can multiply readout by5 | combined field probabilities`4NW`=32.92/65.83MB, root rho`4NZK`=8.39/16.78MB; high/low coordinates double retained quantities | ≥5 leaf +4 message units per readout branch, split reductions | 0 by itself |
| Event NLL per gold alternative | baseline **one full B×Q emission/backward pass per maximum alternatives/owner rank**, not`O(K²)` at requested owners; work`rank×[4NK²+O(5NK)]` per branch plus byte factors; known-value emissions reuse cached normalizers, not source-class contractions | full call transition/leaf state shared, repeated attached message graphs kept until round backward; alternative output`8AK` high+low bytes | ≥4 message kernels perrank/branch plus gathered emission/union/scatter units | 0 by itself |
| Sampling M16 | draw-coordinate work `NM W`=131.66M/263.32M lanes upper bound (all field classes); transition rows only `4NMK`=8.39M/16.78M lanes, not `NMK²`; byte sampling adds `4NMU` | maximum full relation draw scores `4NML`=123.47/246.94 MB; selected byte query gather `4 tile_rows H` (baseline0.52MB at256rows, now≤8.39MB at4096rows); coordinates `20NM`=0.66/1.31 MB | fixed field/state/byte loops, M already tensorized; categorical CDF/reduction units perfield | baseline fixed6 proposed/7 provided; now4 plus `sum_field ceil(unique_sampled_owner_token_rows/tile_rows)` byte-table downloads |
| Advance / feedback | continuous expectation`2NHW+8NHU` plus byte marginals`4NCU` lanes (U32:201.59M/403.18M lanes, two log-softmaxes and weighted scatter per lane) | positive byte marginal`16NU` (U32:1.05/2.10MB); conditional table target1MiB, output tile64 owners; prior field marginals32.92/65.83MB | byte tiles`4ceil(N/64)ceil(64C/tile_rows)` =1664/3328 at U32; each about10–20 fusable tensor work units plus reductions/scatters, not measured CUDA launches | fixed phase downloads; byte-sampler worst case U32 falls512/1024→32/64 tile downloads; no per-slot device wait |
| Tuple encoding | N chosen rows worst case: own span+tuple affine `2N[2(3H+8)H+(5H+8)H]`=11.86/23.72 GF **plus26.04/52.08 GF imported H2 span scorer** for2N spans | tuple input total21.04/42.07MB but largest tile`4×256×(5H+8)`=2.63MB; imported scorer1024-wide; no all-span Cartesian grid | baseline span features create O(N) host-issued slice/mean/cat nodes before batched GEMMs; now batched gathers and one geometry upload per tile | 0 |
| Duplicate detector | forF tuples unary `2F(3H+L)64`; known pairs P pairMLP `2P(197×128+128)`=50,688P FLOPs | tuple encoded `256F` bytes; pair tile chunk×197×4 and hidden chunk×128×4; pair indices/geometry O(P), not H-wide allpairs | 1 unary +2ceil(P/chunk) GEMMs plus pair gather/GELU/BCE; candidate relation rows now one indexed gather insteadF slices+cat | 0 |
| Matching | baseline `sum_doc G_doc ceil(Q_doc/64)` raw-event calls, each preparing and evaluating a full-batch circuit for every alternative rank; Hungarian host arithmetic O(G²Q) | costs `4sum G_doc Q_doc`; repeated circuit intermediates, not cost matrix, dominate | baseline call multiplicity above ×event kernel work | `sum_doc G_doc ceil(Q_doc/64)` |
| Streamed backward | attached differentiable forward roughly doubles GEMM arithmetic for input+weight adjoints; reductions/gather backward data-dependent; 10 independent round tapes, one prior/source surrogate backward | one round tape + cached source/prior graph + detached adjoints (four`BT` prior arrays and one`BTH` H2 array); no justified numeric live peak from source alone | backward registration count scales with attached forward graph, not just FLOPs; old repeated event graphs multiply it | no intrinsic download; finite-gradient and metric checks outside backward can wait |

The **head-only** microbatch total is source preparation + ten times recurring forward/advance/objective/backward + matching once + one prior/source surrogate backward. The frozen encoder still executes once and is timed separately (`encoder`); it is not included in this head cost table. Counting only denoiser GEMMs gives tens of GFLOPs/round, not tens of minutes; repeated full-domain event work, massive host-issued graphs and synchronization are the high-gain targets. This is an operation-count diagnosis, **not a measured ≥100× speedup claim**.

## Exact cutover and CPU evidence

The implementation reuses one prepared attached circuit per round (and one detached decision/matching version), packs independent event alternatives into indexed tiles, batches all matching cost matrices before a single microbatch transfer, and packs fixed feedback/metric downloads. Matching changes from`sum_doc G_doc ceil(Q_doc/64)` downloads and full prepared calls to one transfer (zero for no targets). Metric gate summaries change from four downloads to one perround; feedback fixed downloads change6/7→4 plus conditional-byte tiles. At byte bucket32, increasing sampled conditional-table tiles256→4096 rows reduces those byte downloads by up to16× without changing CPU FP64 inverse-CDF arithmetic or draw identity. The event and head regression tests retain old-output or independent numerical references. Reduction regrouping permits a stated small FP32 tolerance; no probability support, sampling seed, candidate, loss, matching policy or gradient-lifetime semantics may change. Actual targeted test commands/results are recorded with the final delivery.

For complete raw tuples, event evaluation now gathers requested scalar potentials and K-state table rows directly; unknown fields in a plain local circuit reuse cached emissions. It performs`O(AK²+AZK)` local/root work, never a full B×Q pass per alternative rank. At K64, the four-edge message proxy is about1.44M scalar add/sub FLOPs +16,384 exp per positive alternative. Homogeneous transition high/low matrices are gathered once per distinct owner and broadcast over alias rank: saved physical matrices scale with distinct owners, not alternatives. The backward's logical transition tile is bounded to2048×64×64×2×4 =**64MiB**, independent of B4/B8; the final high/low alternative score bank still costs`8AK` bytes and is explicitly data-dependent. Supplied partial-endpoint constraints use a separately bounded rank-batched fallback, retaining original inventory-fold order. Both paths are compared with the previous rank implementation in the CPU oracle.

Illustrative static matching count (not a measured workload): four documents,20 gold targets/document,512 slots/document and one canonical alternative give640 old raw-event calls/downloads versus one prepared indexed call/download;40,960 candidate groups remain necessary. Counting one four-edge branch in both preparation and event scoring gives about42.95B old message lanes versus0.705B after cutover (roughly61× less such work). Byte likelihoods, EMPTY branches, marginals, launch overhead and the rest of the model are excluded, so this is **not** an end-to-end speedup prediction.

Duplicate relation rows now use one indexed gather instead of a per-candidate GPU slice/cat loop. Duplicate feature pooling starts on the inner backend, then rejoins only the detector's autodiff graph: the previous completed-base detach already prohibited every source/head adjoint, so recording that entire candidate-feature graph was provably wasted. A CPU oracle compares the completed features and every detector weight adjoint exactly, and checks the same absent source/hidden/relation adjoints. The underlying shared training/inference feature constructor still preserves attachment for callers that request it; no model loss or parameter clock is changed.

See [the bounded GPU profiling plan](triplet_gpu_profile.md) for B1/B2/B4 shape-pinned real objective runs. Production phase timestamps are wall time (asynchronous submission plus any existing waits) unless `profile_phase_sync=true`; only synchronized profiling rows may be interpreted as isolated device-inclusive phase latency. Nested phases must not be added to their parents.

## Original CPU verification (`01c83d90`)

The consolidated CPU test binaries were built with:

```sh
CARGO_TARGET_DIR=/home/heefoo/build-targets/diffusion-relation-extractor \
CARGO_BUILD_JOBS=2 cargo test --locked --no-run --lib --bin prod_train \
  -p diffusion-relation-extractor -p dre-relations -p dre-core --message-format=short
```

Then a Bun driver listed those binaries and ran only34 explicitly selected tests, each with`--exact TEST_NAME --test-threads=1`: root training/profile12, relation circuit/head19, core phase telemetry2, CLI1. **34 distinct tests passed; no outstanding failure.** This was not a full suite, full-model CPU run, GPU test or GPU benchmark. The first circuit-equivalence execution exposed a fixture-only non-leaf`require_grad` setup; detaching the concatenated test weights fixed it, and only that failed test was rebuilt/rerun. No production code changed after the initial33 passing tests.

- Indexed event vs previous rank arithmetic: modes plain/weighted/supplied, full and partial fields, limits1/3/8/2048, repeated owners, uneven aliases, distinct source rows, impossible groups; values and adjoints within3e-6, identical gradient presence and clamp counts.
- Ten new head regressions: packed draws/validity/supplied indices; scalar-vs-batched span values and adjoints with/without H2; expanded-vs-factored root affine; cache ownership/reuse and cloned interventions; EMPTY optimization and explicit zero optimizer adjoints; exact keyed byte draws; exact packed feedback statistics with logical downloads2→1; packed/padded document summary values and source adjoints. Root/span reassociation tolerances range2e-5–5e-5.
- Five new production-loss regressions: global packed matching vs candidate reference (2e-5), cached pointer/token mixing (2e-5), exact metric means with downloads4→1, exact duplicate relation rows with adjoints within1e-6, exact inner-backend duplicate features and detector adjoints with absent source/head adjoints.
- Existing FP64 shared-root masses/marginals/events, root gradients, supplied spans, positive-only mixed evidence, ten-round raw-event loss, streamed-vs-retained production gradients/source adjoints, frozen encoder/four source priors, duplicate detach and keyed physical permutation/first-valid-draw regressions all passed.
- Phase/session tests exercised default-off synchronization, explicit CPU barriers, logical readback counting, immediately flushed partial JSONL rows, strict model/RNG resume options with a diagnostic-only sync toggle, and deterministic positive profiling-cohort eligibility. CLI parsing was exercised without initializing a GPU.

Exact selected names, stdout, elapsed CPU-test times and the corrected fixture failure are retained in`local://triplet-speed-cpu-results.json`. At that CPU handoff CUDA compilation/gates and GPU phase latencies had not yet been exercised; the subsequent authorized window below closes those baseline measurements.

## Follow-on: measured warm bottlenecks and CPU-only cutover

The subsequent authorized GPU window tested **`01c83d90`**, not the newer changes described here. All four prescribed CUDA gates passed. B1/B2/B4 completed all ten rounds and backward at T768/Q512 with finite loss and gradient norm; objective times were85.1847/44.3935/61.4607s and allocator peaks1.804/3.022/5.457GB. These were synchronized single objectives **without optimizer load or step**, not 128-document training updates. Sequential cases include cold compilation/loading and cannot establish a scaling curve.

A separate same-document B1 Nsight repeat measured **13.7540s** objective, versus85.1847s in the earlier B1 process (same reported loss). This is6.19× process/cache sensitivity, **not a change-to-change speedup**. Offline CPU analysis of its trace attributed:

| Synchronized warm B1 region | Wall s | Kernel count | GPU kernel s |
|---|---:|---:|---:|
| Objective/backward | 13.7540 | 156,093 | 6.0980 |
| Advance, inclusive | 5.9447 | 73,316 | 2.3707 |
| Byte feedback, within advance | 2.6781 | 46,673 | 0.5019 |
| Circuit sampling, within advance | 1.3076 | 5,866 | 1.1721 |
| Round backward | 2.6676 | 30,210 | 1.7809 |

Nested rows overlap. The byte region had zero D2H copies: it is dominated by many tiny tensor launches/host graph construction, **not byte-table readbacks**. Advance's84 D2H operations are elsewhere. Overall74.5% of kernels were shorter than10µs. The complete trace contains8.0658s of inter-kernel gaps (3.6305s in gaps≥1ms); these gaps are not all independently attributable to launches. Full raw provenance and CPU trace queries are in[the warm analysis](triplet_warm_analysis.md).

### New proven changes, not yet measured on a GPU

- **Byte feedback:** replace thousands of host-selected conditional-table/scatter graphs with one plane contraction over64-token execution parts and one FP32 part reduction. Both log-softmax stages, masks, calibration and all source tokens/NONE remain; supplied-span feedback and keyed byte sampling are unchanged. At B4/T768/Q512/C32, the partial result is13MiB, materialized token mass24.03MiB and penalties24.03MiB. Token mass uses one old-style FP32 exponentiation before the custom op, not the same exponentiation in every byte lane. The full769MiB field×slot×token×byte table is never materialized; the old implementation also tiled that table, so769MiB is not a measured memory saving. Host metadata scales as`O(BV+FN)` instead of traversing field×slot×token×byte evidence masks. A tiny opt-in CUDA oracle is added, but not executed in this CPU-only work.
- **Categorical sampling:** the existing vendor cumulative kernel assigns a lane to each output class and re-adds every prefix, which is quadratic in class count. One draw lane now adds materialized FP32 probabilities in the **same ascending order**, preserving first strict CDF crossing, positive support, last-positive fallback and the established residual origin`CDF_at_choice−p_at_choice`. It stops once that first crossing fixes every output; otherwise it scans all classes for the fallback. The caller's existing FP32 exponentiation remains materialized. Measured large-class CDFs consumed457.287ms GPU in50 calls; their analytic prefix additions fall from133,399,592,960 to at most329,154,560 (at least405.28× fewer additions, **not** a measured latency gain). Latent-state residuals also share their scan instead of recomputing it. Device-configured boolean output is produced from an I32 valid flag, avoiding an unsafe U32/U8 storage assumption.
- **Reverse-message backward:** when transition VJP is already requested, its values supply the normalizer's original ascending column subtraction. This avoids recomputing those scores and exponentials, without another saved tensor or changed reduction order. The old trace's280 relevant normalizer kernels totaled72.499ms; eligibility was not recorded, so that is a replaceable-work budget, not a guaranteed saving.
- **Tuple ranking:** two event passes per physical microbatch replace two per nonempty document. Positive and canonical EMPTY remain separate so the cached EMPTY shortcut is preserved; document sums/normalization stay in original order.
- **Coverage backward:** four indexed owner gathers/softmaxes replace four per-target slices/softmaxes. This removes repeated full-source-shaped slice adjoints. Boundary aliases remain a set; only independent target/field and zero-padded alias reductions are regrouped, with an explicit FP32 tolerance.
- **Real-step reporting:** logical documents, physical microbatch count and B/T/Q shapes, valid tokens/s, documents/s, completed optimizer-step flag and timing boundary are now reported by the standard production loop. No alternate same-weights profile is presented as training throughput.

The new byte contraction and sampling kernels require their explicit CUDA equivalence gates before larger work. No GPU run, live-v10 operation or new speedup measurement was performed for this follow-on cutover. The next authorized procedure is[the bounded warm real-training plan](triplet_warm_gpu_plan.md), with B8/B16 profiles and **four** genuinely completed, saved optimizer updates: one priming update plus three post-priming warm observations. Partial or time-limited work is not reported as that result.

### Follow-on CPU verification

The final source was built with the same consolidated CPU command above, then42 specifically selected tests were run serially with`--exact NAME --test-threads=1`:15 root training/profile,24 relation circuit/head,2 core telemetry and1 CLI. **All42 passed; zero failures.** This includes the previous34 focused cases, six new regressions/admission cases and two existing message-VJP oracles. No full suite, full-model CPU training or GPU operation was run.

- Fused byte feedback versus the retained tiled reference: tolerance5e-6, exact zero/positive support, mass, NONE/padding/UTF-8/center masks and raw coordinates beyond i32 range.
- Categorical scan versus the frozen quadratic-prefix arithmetic: exact choice/validity/residual bits across thresholds, fallback, missing support and nonfinite cases, including a NaN after an already selected prefix.
- Reverse normalizer reuse: exact FP32 column-subtraction bits; existing FP64 full-VJP/strides/support/empty and large-common-score CPU oracles also passed.
- Batched ranking and coverage versus the previous per-document/per-target code: losses within2e-5, all parameter adjoints within3e-5 relative, identical gradient presence, empty documents, duplicate owners and alias unions. Coverage's independent reductions are the only intended new FP32 regrouping.
- B8/B16 CLI/helper admission reached the CUDA-feature guard without initializing any device; standard phase/resume/RNG invariants remained covered.

That CPU build and raw outputs are preserved in`local://triplet-warm-cpu-results.json`. The subsequent CUDA admission of`66c280f8` failed at the raw-coordinate constructor as detailed below; it did not reach the later gates or throughput measurements.

## Index-width admission fix after `66c280f8`

The first CUDA byte-admission test panicked converting I64 raw coordinate`2147483665` to the device's default I32 at`proposed_byte_marginals`. This value came from the existing shifted-raw-coordinate fixture, **not a flattened B16 tensor offset**. `Tensor::from_data` resolves the device's default integer dtype and converts data during construction; a`Vec<i64>` alone does not request an I64 tensor. CPU NdArray's default I64 had hidden the defect.

The three raw metadata tensors (centers, token raw starts, document bounds) now request`(&device, DType::I64)` **at construction**, before any narrowing, and the private byte operation asserts that contract. No global device defaults, raw coordinates, or probabilities are clipped or changed.

### New-kernel and index-tensor audit

Raw integer **values**, integer **indices**, and unsigned GPU **address arithmetic** are separate contracts. All new byte/CDF/message/compensated-add launches now select dynamic address width through one shared selector. It includes actual backing-buffer requirements, raw dimensions/strides and checked logical products; normal buffers retain U32, large views use U64. Large metadata never silently wraps. Unchanged leaf kernels' domains fit the audited B16 bounds below.

For B16/T768/Q512/M16/K64/L942, let`N=8192`, `V=769`, `F=4`, byte classes`C=32`:

| Domain | Maximum contiguous element offset |
|---|---:|
| Byte query`F×N×C` | 1,048,575 |
| Byte source/mask`B×V×C` | 393,727 |
| Token mass/penalty`F×N×V` | 25,198,591 |
| Byte partial`F×N×ceil(V/64)×C` | 13,631,487 |
| Centers / raw starts / bounds | 32,767 / 12,303 / 16,383 |
| Relation sampling`N×M×L` | 123,469,823 |
| Endpoint sampling`N×M×V` | 100,794,367 |
| Latent sampling`N×M×K` | 8,388,607 |
| Message transition/VJP`N×K×K` | 33,554,431 |
| Packed message/input VJP / backward statistics | 1,048,575 / 1,572,863 |
| Event transition tile`2048×K×K` | 8,388,607 |
| Direct relation / endpoint potential | 7,716,863 / 6,299,647 |
| Endpoint table`B×V×K` | 787,455 |
| Leaf mixture statistics | 15,433,727 |

These normal contiguous domains fit signed I32 and unsigned U32. Actual pitched/strided layouts are selected from their backing buffers and metadata, not assumed contiguous.

- Categorical output values stay I32: they are class IDs below942, not addresses. Valid flags remain0/1.
- New coverage owner gathers and matching/ranking event owners are at most8191. Complete matching cost-group count is at most`16×512×512=4,194,304`; those IDs also fit I32.
- For a variable field/inventory width`U`, flattened event potential indices reach`8192×U−1`. At`U=262144` the largest index is I32's maximum; at`U=262145` it is`2147491839`. Direct potential/shared-table and supplied-factor indices now widen the **operands before multiplication/addition** when that domain or its scalar width requires I64. Normal widths retain I32.
- Byte raw coordinates can exceed I32 even for tiny tensors, hence their explicit I64 contract regardless of these address bounds.

### Exercised CPU regressions and next admission

One consolidated CPU build succeeded. **46 selected CPU tests passed**, including the previous42 plus:

1. An isolated process configures the CPU device's default integer dtype to I32 before creating any tensor, then runs the actual head path with raw coordinates beyond2^31. This reproduces the CUDA constructor precondition without touching process-global defaults in other tests.
2. Byte address bounds and large strides exercise the shared production selector without allocating large tensors.
3. Small logical shapes with strides`2^31+17` and`2^32+17`, a broadcast logical product of2^32, huge unused dimensions and checked-product overflow exercise the same selector.
4. Two-element coordinate tensors exercise the real flattening helper across the I32 boundary, without a giant source allocation.

Raw results and the build command are retained in`local://triplet-index-cpu-results.json`. No GPU test was rerun in this CPU-only fix. The existing failed CUDA byte gate now also checks an actual eight-float view with an unused-axis stride`2^32+17`, forcing U64 kernel metadata without a giant allocation.

The revised[GPU plan](triplet_warm_gpu_plan.md) uses fresh`warm-index-fix-20261030` output. It first invokes **only the previously failed byte admission**, requires inspection of an actual passing test result, then permits the CDF/shared-root admissions and remaining profiling/training. The earlier failed-window evidence stays untouched; CUDA success and throughput remain unclaimed.

## Categorical rank-contract fix after `7b0f2cc9`

The next authorized GPU attempt (`local://gpu-window-warm2-20261030.md`) passed the byte admission in **6.90 s**, then failed the categorical admission after **0.62 s** with `index out of bounds: the len is 1 but the index is 2`. The backtrace reached the rank-changing reshape at `circuit_sample.rs:128:54`; this was a runtime shape failure, not a numerical mismatch. Shared-root admission, imports, profiles and training were skipped: **zero triplet updates**. v10 was restored and saved checkpoint **9748**. Those observations are historical evidence; no GPU or live-service operation was performed for this correction.

The decision-only scan's unrequested residual had rank-one shape `[0]` in both Fusion metadata and the executed Cube backend, then the wrapper attempted to reshape it into `[B,Q,0]`. The zero-size rank-changing reshape failed in the Cube tensor implementation. The output contract is now native rank three everywhere: **`[B,Q,0]` without residuals and `[B,Q,1]` with residuals**. The wrapper directly imports that rank-three output; no empty reshape remains. Probability and uniform inputs remain FP32, choice remains I32, and validity uses the configured boolean storage. No scan arithmetic, draw keys or sampling semantics changed.

### Full fused CPU admission bodies

All three current CUDA admissions now share their entire body with an explicit **CPU CubeCL/LLVM Fusion** test. These are not NdArray substitutes or separate scalar numerical checks. Materializing the outputs traverses Fusion execution and the production Cube custom kernels; `FusionInspector` checks the **executed `OperationIr::Custom`** records after materialization/synchronization.

| CPU test (all in `dre-relations`) | Shared production-path coverage |
|---|---|
| `circuit_sample::tests::circuit_categorical_scan_cuda_admission_body_cpu` | Same `[7,6,C]` fixtures for C=1/3/64/769/942; contiguous, transposed/sliced and broadcast layouts; all uniform variants; both residual modes. Checks output rank/dtype and exact reference bits. Adds zero-batch/zero-query outputs, lazy guarded all-masked/sparse producers, and every nonempty subset of live outputs (including discarded residual). In total 110 cases; every nonempty live numerical scan requires executed `categorical_scan` IR. Empty dispatch or empty-only dead output may legitimately prune, but materialized shape/dtype/empty data are still checked. |
| `triplet_head::tests::fused_positive_byte_marginals_cuda_admission_body_cpu` | Unchanged C32/33/64 admission fixtures, masks/NONE/UTF-8/raw coordinates beyond I32 and actual tiny wide-stride view. Requires executed `byte_contract` and `wide_byte_view`; existing 5e-6 numerical tolerance and exact support checks remain. |
| `joint_circuit::tests::shared_root_tests::shared_root_cuda_admission_body_cpu` | Same FP64 oracle and layout/gradient body as CUDA, with actual fused `circuit_leaf`, `circuit_message` and `categorical_scan` execution required. |

The consolidated CPU build above succeeded. The first attempt exposed four helper-only `&&Device` constructor errors, corrected to the borrowed device. **All previous 46 targeted tests plus these three full admissions passed: 49 distinct CPU tests, zero outstanding failures.** The initial categorical run also exposed a test-oracle-only zero-extent `expand` rejection after the production empty outputs had already materialized successfully. The reference now constructs its vacuous empty result explicitly; the production operation and all fused-execution assertions are unchanged. Only that failed test was rebuilt/rerun after the correction. No full suite or full-model CPU run was used.

Build logs, exact selected names, backend choices, stdout, CPU-test elapsed times and the corrected oracle failure are retained in **`local://triplet-rank-cpu-results.json`**. CPU JIT/admission elapsed times are not GPU timing estimates. Current-candidate CUDA admission and throughput remain unmeasured.

The updated [warm GPU plan](triplet_warm_gpu_plan.md) supersedes the earlier single-byte-first sequence. It uses fresh **`/home/christos/dre-scratch/triplet-runs/warm-rank-fix-20261030/`** output and requires **both byte and categorical admissions first**, with actual named one-test passes inspected before a separate invocation may launch shared-root admission, imports, profiles or training. Its complete stop-to-restart bound remains 20 minutes: minute 14 ends GPU work, with six minutes reserved for cleanup/guarded v10 restart. The original B1/B2/B4 profile commands remain in [the initial profile plan](triplet_gpu_profile.md); the later warm plan measures B8/B16 and real saved updates only after admission.

## Real-update baseline at `bbf0e799`

The subsequent authorized window completed four real, saved triplet optimizer updates. Source evidence is `/home/christos/dre-scratch/triplet-runs/train-rate-20261030/{metrics.jsonl,phases.jsonl,training-summary.json}` and `local://gpu-window-train-rate-20261030.md`. The CPU-only follow-on copied these files read-only for analysis; it did not operate a GPU or live service.

| Update | Actual documents / valid tokens | Physical microbatches | Measured seconds/update | First-round mean wall s | Later-round mean wall s | Matching total wall s |
|---|---|---:|---:|---:|---:|---:|
| 1, priming | 15 / 8128 | 2 | 209.429297 | 33.114117 | 6.963731 | 38.795462 |
| 2 | 29 / 8170 | 4 | 143.777692 | 10.109390 | 2.577750 | 10.457834 |
| 3 | 29 / 8105 | 4 | 252.494211 | 30.288547 | 3.472501 | 89.751686 |
| 4 | 188 / 8188 | 24 | 600.551745 | 4.375531 | 2.226216 | 22.003444 |

These are token-capped updates, not fixed-128-document measurements. The 188-document update is genuine and must not be relabeled 128 documents. The allocator's **15,871,384,576-byte** committed/reserved high-water mark was sampled after updates and persisted across them; it is a process-lifetime maximum, not a separate reset peak for each physical shape. No nonfinite retry occurred.

### First-round attribution and the long event call

Matching runs only in round one because it fixes the gold-to-slot assignment reused in later rounds. Matching itself is required model work, not a redundant round that can be removed. Its measured wall time accounts for **58.6%, 25.9%, 74.1% and 21.0%** of the four updates' first-round totals respectively. The first-round excess is therefore strongly workload-dependent, not a universal fixed multiplier for every microbatch.

The six slowest `circuit.event_messages` records were **16.551355, 15.595788, 14.833657, 14.066132, 10.511090 and 5.627299 seconds**. Every one is nested inside `round.matching` in round one. Each records **zero wrapped host readbacks**. Thus the reported 14-second event call is matching event scoring, not advance/sampling and not a recorded per-slot host download. This does **not** prove 14 seconds of GPU kernel execution: `profile_phase_sync=false`, so durations include host graph construction, submission, any backend-internal waits/compilation/allocation, and do not independently isolate device work.

The existing trace did not record event-group counts, alternative counts or evaluation routes. It cannot retrospectively distinguish their contribution from backend shape specialization or implicit waits. Different examples also activate different alias/auxiliary workloads: update 3 spent **51.000703 s** in nested same-entity phases versus **0.676112 s** in update 2, despite both containing 29 documents. These phase sums overlap their parents and must not be added to update durations. A cache being warm for one shape is not evidence that every event/alias shape is compiled. The follow-on diagnostics and bounded GPU plan explicitly retain this attribution uncertainty rather than labeling the full variance a measured kernel regression.

### Token-and-query-budget packing

Normal execution now uses the planner's existing **conjunction of padded token and query-slot budgets**, without a separate configured documents-per-microbatch cap. The obsolete option and configured-cap replanning path are removed from active callers and option examples. The planner's ordering, padding, keyed RNG partition and packing-policy identity are unchanged. Strict option decoding rejects the removed key; changing either budget remains a resume-identity change. A genuine recorded allocation refusal still applies the existing durable, progressively smaller document split—this is failure recovery, not an unconditional packing cap.

The new trial options are `scripts/triplet-packing-options.json`: **`max_padded_tokens:4096`, `max_padded_slots:8192`**, row targets 512 tokens / 2048 queries, logical 8192-token batch policy, 10,000-step horizon, 212-step warmup, normal learning rate and checkpoint-every-update unchanged. Both budgets include padded power-of-two physical B; valid-token sums alone do not admit a plan.

Memory derivation is an **estimate conditioned on comparable byte/alias inventories**, not a static upper bound:

- Measured reference rectangle: B8/T768/Q512, `BTQ=3,145,728`, process-lifetime committed maximum **15.871384576 GB**.
- Under the new token budget and native maximum Q2048, `BTQ <= 4096×2048 = 8,388,608`, at most **8/3** of that rectangle. BQ is at most8192 versus reference4096; BT at most4096 versus reference6144.
- Scaling the **entire** measured high-water mark by8/3, including fixed model/optimizer state, gives **42.323692203 GB**. Adding the configured27GB reserve gives **69.323692203 GB**, below80GB. This deliberately coarse proxy is not a measurement or fit guarantee.
- Representative short-document shape B4/T512/Q2048 has4/3 of the reference BTQ, giving a similarly conditional **21.161846101 GB** whole-peak proxy. It can carry32 minimum-256-query documents, rather than eight. The synthetic188-document length44 replay needs six microbatches instead of24 under the removed cap; actual placements depend on real lengths and gold query counts.
- A token budget6144 was rejected: B2/T3072/Q2048 or B4/T1536/Q2048 obeys both6144/8192 budgets but has **4×** reference BTQ, yielding63.485538304GB plus27GB reserve—over80GB. Considering only a B1/T4096/Q2048 singleton would miss that counterexample.

Byte classes are selected from raw token widths, not fixed32; full event/alias score banks also remain data-dependent beyond an individual2048-row work tile. Terminal same-entity/duplicate features can grow with within-document mention/fact pairs, approximately quadratically in document query count; pair tiling bounds one work tile, not all logits/MLP autodiff ancestry retained until backward. These terms are not bounded by scaling BTQ alone. Consequently the runtime allocator budget, reserve and durable refusal/replay remain authoritative. The new plan measures these workloads and actual peaks rather than treating the rectangle proxy as admission evidence. Fewer microbatches remove repeated round/graph setup, but do not remove required per-token/per-query arithmetic; six versus24 is **not a predicted4× training speedup**.

### Removing first-round matching setup waste

Two unchanged-output redundancies are removed; matching, all gold alternatives and the Hungarian assignment remain:

1. **Canonicalize target aliases once, not once per candidate slot.** Previously each target×query `RawEvents::push` rebuilt the same ordered token-tuple `BTreeMap` and byte-alias `BTreeSet`. Matching now canonicalizes each target once and copies the already-canonical rows in the same target/query order. For a document with Q candidate slots, ordered-set construction falls from Q times per target to one. The necessary G candidate groups and A alternative rows are unchanged; no alias is clipped or discarded.
2. **Use host-known complete-event indices directly.** Matching supplies complete positive token tuples. The circuit already validates their host coordinates. For this fully-known path, unknown/outside masks are identically false and the unused-field mask is exactly the existing missing-query mask. It now builds flat potential/table indices from those validated host coordinates instead of constructing generic value/unknown/outside tensors and gathering them repeatedly per field/tile. Conditioning compatibility, missing queries, original compensated FP operations, union/reduction order, invalid-event behavior, partial-event fallback and wide-index handling remain. The transition work, full `[A,K]` score bank and required circuit mathematics are not claimed eliminated.

These changes reduce provable host construction and tiny index/mask work. Their CUDA latency benefit is **not yet measured**; neither one proves the historical14-second duration consisted entirely of this removable work.

Exact U64 workload counters now use the existing phase sink as `kind:"phase_counts"` records, without new tensor downloads or device resolution:

- `round.matching_workload`: documents, targets, groups, alternatives, byte aliases, canonicalizations before/after.
- `circuit.event_workload.direct`: groups, alternatives, distinct owners, row limit, tiles, scored rows, states and complete-target fast-path flag.
- `circuit.event_workload.rank`: groups, alternatives, distinct owners, row limit, tiles, scored rows and states.

The next window can correlate matching/event wall time with these counts and route rather than guessing event sizes from padded B/T/Q. Existing readback counters and optional default-off synchronization are unchanged.

### Combined signed-strength candidate

The packing/matching change is integrated on top of signed-strength revision `e20e603e4bb7707fe3c37ea6e7637b6b87eacf69`. That separately directed model change uses **`s=6*softsign(z−1)+3`**, SiLU strength networks with zero-initialized outputs, and38 fresh import tensors; it removes the scalar arm and `contextual_feedback` option. The new packing options also omit that retired option. Packing/matching equivalence is distinct from this intentional model update: subsequent GPU results compare a **combined candidate** against historical `bbf0e799`, so a measured change cannot be attributed exclusively to packing.

### Combined CPU verification and next measurement

The signed-strength parent and packing/matching changes were combined before compilation. One consolidated compile batch succeeded with:

```sh
CARGO_TARGET_DIR=/home/heefoo/build-targets/diffusion-relation-extractor \
CARGO_BUILD_JOBS=2 cargo test --locked --no-run --lib --bin prod_train \
  --test integration -p diffusion-relation-extractor -p dre-relations \
  -p dre-core --message-format=short
```

The first command named nonexistent `production_data`/`production_packing` targets and was rejected before compilation; this repository declares one named `integration` target, used by the corrected command. No parallel build was started.

**83 distinct, enumerated, exact CPU tests passed; zero failures:** 47 relations,29 root library,3 core,1 CLI and3 selected integration cases. This includes all previous49 tests (the signed-strength metric oracle is intentionally renamed from four downloads to three), **all19 signed-strength tests**, the six new packing budget cases, strict schema/resume identity, allocation-refusal replay/normalization/RNG preservation, matching canonical rows, complete-event fast-path values/all adjoints and integer workload telemetry. Overlapping selections ran once.

- Canonical matching rows, byte-alias sets and their ordering compare exactly with per-query canonicalization.
- Fully known host-index events run on actual CPU CubeCL/LLVM Fusion against the retained rank reference: plain/weighted/supplied modes, row limits1/3/8/2048, repeated owners/aliases, conditioning clashes, impossible groups and physically missing queries. Finite values and every available parameter/input adjoint agree within3e-6, the established compensated rank-vs-tiled FP32 tolerance; impossible values, gradient presence and clamp counts agree exactly. Invalid-coordinate and wrong-packed-document panic contracts also passed.
- All three complete CUDA-admission bodies ran through their actual CPU Fusion execution path, retaining categorical sparse/empty/liveness coverage and executed custom-IR checks.
- The188×length44 packing replay uses at most six physical microbatches with complete, untruncated inventories; padding-only token/query limits, native4096-token singleton and the rejected6144-budget counterexample passed. Durable refusal replay preserves the same documents, normalized gradients and keyed seeds.
- Exact U64 counters beyond FP32/FP64 integer precision require no device resolution or extra host readbacks.

Exact selectors, outputs, backend choices, elapsed CPU-test times and build provenance are retained in **`local://triplet-packing-cpu-results.json`**; measured raw-trace attribution and conditional memory arithmetic are in **`local://triplet-packing-analysis.json`**. These are targeted tests, not a full suite or full-model CPU training run.

The subsequently authorized measurement is preserved in [the historical packing record](triplet_packing_gpu_plan.md), `/home/christos/dre-scratch/triplet-runs/packing-20261030/`, and exact combined candidate `32e5c86e`. Its result follows below; that output is no longer fresh and must not be reused.

The operational plan was also checked CPU-side: assembled remote shell blocks pass `bash -n`, the observer and eight embedded Bun snippets parse, **eight checkpoint-observation fixtures** cover stable clocks, directory exchanges, exchange-time missing files and stable corruption, and **five cleanup-trap fixtures** verify one callback on success/failure/termination and refusal propagation. Those fixtures use controlled file responses/cleanup callbacks; they do not run any service/GPU command or prove a live restart. Evidence is `local://triplet-packing-plan-tests.json`. Archived native step4, optimizer clock4, finite metric steps1–4 and the manifest's `files:[{file,sha256}]` schema were checked against the real saved train-rate output. The plan hashes only the final stopped triplet bundle, avoiding a race across live `latest` directory exchanges.

For analysis, circuit workload records are attributed to matching by the enclosing `round.matching` time interval, not merely round1 context. `byte_aliases` means deduplicated coherent byte alternatives replicated across candidate groups, not globally unique byte points. Zero-group event calls return without a circuit-workload row; matching still emits its zero-group counter row.

## Combined candidate GPU result at `32e5c86e`

**Throughput target missed: three of six requested optimizer updates saved.**
Byte, categorical and shared-root CUDA admissions each passed their exact named
test. Import transferred628 tensors exactly, initialized38 and dropped91.
No saved loss, gradient norm or LR was nonfinite; no nonfinite retry or recorded
OOM/refusal/recovery occurred. Update4 was interrupted by the fixed runtime limit,
not a numerical failure. The stopped native bundle has checksum-valid optimizer
clock3. Source-rated quality remains unmeasured.

| Saved update | Actual docs / valid tokens | Physical microbatches | Seconds/update | Tokens/s |
|---|---|---:|---:|---:|
| 1, priming | 15 / 8128 | 4 | 317.971218 | 25.562 |
| 2 | 29 / 8170 | 4 | 133.044819 | 61.408 |
| 3 | 29 / 8105 | 4 | 237.166173 | 34.174 |

The4096 padded-token budget split the first update into four B4/T768/Q512
microbatches, versus two B8 rectangles previously. Updates2–3 retained four
B8/T512/Q256 microbatches and took7.46%/6.07% less wall time than the historical
run. Signed-strength weights also changed, and exact historical per-step batch
hashes are unavailable: this is not a causal packing-only comparison or a stable
throughput improvement. Sampled process-lifetime committed/reserved high-water
after saved updates was9,584,855,040B; partial4 later logged13,382,054,912B
committed, so the saved value is not the whole-window peak.

Short-document update4 reached B4/T512/Q2048,32 logical documents per objective.
Three complete objectives covered96 documents/5233tokens in139.370,102.028 and
110.914seconds; a fourth was interrupted. Do not count it as a completed
188-document update. In the partial update, completed sibling regions attributed
167.085seconds to backward and101.984seconds to advance, against23.000seconds
to matching. These are unsynchronized host-wall/readback intervals, not isolated
GPU kernel times. Fewer physical microbatches did not establish lower update time.

The24-minute allowance included223.376seconds draining v10,
100.577seconds of CUDA gates,9.087seconds importing,
688.182seconds at three saved-update boundaries and380.068seconds in unsaved4.
Triplet processes were stopped before minute24. Guarded restoration reused the
native9786 checkpoint with the installed previous pin9778; both v10 processes
matched the refusal-fix executable. First new checkpoint9787 was observed
1628.157seconds after the conservative pre-stop clock, inside1800seconds.

Recommendation: keep v10 training; do not switch production based on this run.
The next speed investigation must separate backward/advance device work from
submission/readback costs at the recorded short-document shape before another
packing increase. Matching still matters on annotation-heavy documents but is
not the dominant recorded region of partial4. No new GPU experiment is authorized
by this result.

Exact metrics, phase/count records, source/binary checksums and restoration logs:
`/home/christos/dre-scratch/triplet-runs/packing-20261030/`, including
`results.md`, `workload-summary.json`, and `train/phases.jsonl`.

## Exact backward and byte-feedback reductions

Follow-on source merges `d108f396` and `9d6dd438`. It retains the same model,
losses, packing, keyed M16 draws, ten rounds and progressive signed evidence.
All figures below are static estimates unless explicitly called measured.

### Candidate choice

| Candidate | Expected gain / evidence | Cost and effort | Decision |
|---|---|---|---|
| Reuse forward message normalization statistics | Removes two identical ordered score scans and one launch from each tracked backward message | Three FP32 scalars/state live from forward to backward; localized operator change | Selected; exact reused values, no changed reduction |
| Larger parallel message/VJP reduction | Potentially more parallel transition work; not measured | More scheduling code and cross-axis reduction-order risk | Not selected without a trace establishing sufficient return |
| Materialize leaf adjoints | Could avoid repeated leaf scalar calculations | Dense five-leaf BQVK storage about5.85GiB at B4/Q2048/T512 and3.92GiB at B8/Q512/T768 | Rejected memory cost |
| Split byte query/source projections | Selected-projection MACs could fall8.59B→0.570B at B4/Q2048 | Changes FP32 addition/reduction order and can change keyed draws | Rejected semantic risk |
| Download all byte probability tiles together | Removes repeated waits without changing the host CDF | Retains up to64MiB of probabilities at B4/Q2048 and keeps host sampling | Not selected |
| Compact on-device byte choices | Same FP32 probabilities and ascending FP64 CDF; one compact download | One scan launch per existing probability tile; small index/uniform uploads | Selected; exact draws and smaller transfers |

### Production-shape cost

K64, byte C32, M16. Message counts are **per tracked invocation**, with all
adjoints requested and finite support. Different event owner/rank dimensions
use their actual dimensions, not an extra Z16 or M16 multiplier.

| Work / storage | B4/T512/Q2048 | B8/T768/Q512 |
|---|---:|---:|
| Message quadratic domain N=BQK², unchanged | 33,554,432 | 16,777,216 |
| Message score evaluations, forward+backward, 5N→3N | 167,772,160→100,663,296 | 83,886,080→50,331,648 |
| Message exponential evaluations, 3N→2N | 100,663,296→67,108,864 | 50,331,648→33,554,432 |
| Extra retained forward statistics/message, 3BQK FP32 | 6MiB | 3MiB |
| Transition-VJP writes, unchanged BQK² FP32 | 128MiB | 64MiB |
| Conditional probability downloads before, depending on repeated tokens | 4–64MiB /8–128 calls | 2–32MiB /4–64 calls |
| Compact choices after, maximum / calls | 2MiB /1 call | 1MiB /1 call |
| New row-index/uniform uploads, maximum | 4MiB | 2MiB |
| New FP64 CDF additions, maximum C32 | 16,777,216 | 8,388,608 |

Forward-direction message launches change3→2; reverse/all-adjoint launches4→3.
Reverse normalizer reduction still reads N transition adjoints in the original
subtraction order. With requested input/transition/normalizer flags, let
`a=input || transition || (normalizer && !reverse)` and
`b=reverse && normalizer && !transition`; backward score work changes
`(2+a+b)N→(a+b)N`. Reverse input+normalizer without transition retains its
extra scalar-adjoint scan. No quadratic term is removed from the model.

Detached messages do not save statistics. Additional live tracked calls add
their statistics storage;6MiB is not a whole-round memory increase estimate.
The byte kernel adds no host synchronization except its single final download;
each existing probability tile gains one scan launch. It preserves strict
CDF crossing, last-positive fallback, subnormals and zero-mass errors.
At C64 the listed maximum CDF work doubles. GB10 FP64 cost is unmeasured.

### Exercised preflight and measurement contract

One consolidated targeted local build succeeded after four Cube macro
typing/borrow corrections. **88 selected checks passed**, comprising the
previous83 and five new exact-message/byte/feedback cases. They include CPU
references and local Vulkan CubeCL/Fusion execution, FP64 values/VJPs,
requested-gradient subsets, discarded/live outputs, masked/nonfinite/strided/
empty domains, CDF boundaries, I32/I64 indices, keyed draws and readback counts.
No full-model CPU run or full suite was used.

The four current CUDA admissions passed: cached-message full VJP, FP64 byte
choices, compact byte sampling, and shared-root execution. Two subsequent
full-size measurement attempts did not produce an old/new pair: one observer
failed to parse; the other stalled during Nsight report shutdown. Neither
establishes a speed result. Nsight and the full-size comparison were dropped.

The replacement comparison uses the same production ten-round rollout on a
small model: B1/T11/Q32, hidden64, K8, Z16, M16, two labels, frozen cached source.
It includes backward and a materialized global gradient norm, but no encoder
forward or optimizer step. Both arms use two warmups and three measured runs.
Initial local execution passed on baseline `32e5c86e` and optimized `055c9f3e`:
882,367 initial parameter values, 252,246 final gradient values, all losses,
and 1,550 round-metric values matched exactly. Loss was 39.22658920288086 and
gradient norm 114.72105690952075 in every run. The harness initially labeled
these results CPU, but called `gpu_device()`, which explicitly selects Vulkan
in this build and ignores `BURN_DEVICE=cpu`. Those CPU labels are invalid.
The corrected harness selects NdArray explicitly for CPU, asserts the actual
device type for both arms, and records runtime device identity.

The corrected pair then passed with both actual devices reported as
`NdArray(Cpu)` and GPU use false. All 882,367 initial values, 252,246 gradient
values, 1,550 round metrics, and every loss/norm matched exactly. CPU-reference
loss was39.144466400146484 and gradient norm106.9093968770987 in all five runs.
This checks the CPU reference path, not Cube kernel execution or GPU speed.

These are parity results, not production throughput evidence. The numeric
comparison JSONs also count tensor shape dimensions:481 initial dimensions
and210 gradient dimensions. The value counts above exclude those dimensions.

### Small CUDA comparison

Both pinned arms completed on actual `Cube(Cuda(Cuda(0)))`. Source revisions
and model shape are the same as above; the newer source-review fixes below
are excluded. Two warmups precede three measured rollouts in each process.

| Observation | Before `32e5c86e` | After `055c9f3e` |
|---|---:|---:|
| Measured rollout median | 1.663557s | 1.531385s |
| Measured rollout range | 1.509705–1.905548s | 1.495758–1.584126s |
| Sum of ten backward regions, median | 0.388735s | 0.354712s |
| Sum of ten advance regions, median | 0.527760s | 0.479748s |
| Tracked readbacks inside ten rounds | 101 | 71 |
| First warmup including cold JIT/autotune | 70.950371s | 48.465541s |

The observed median is7.95% lower, but the baseline continued warming and
the ranges overlap. Fixed before-then-after order and the shared driver cache
prevent a robust steady-state or cold-start speed conclusion from this pair.
Phase walls include host dispatch and device synchronization, not pure kernel
latency; the backward and advance rows are separate regions, not nested totals.

All882,367 initial values, all1,550 round metrics, five losses and five gradient
norms matched exactly between CUDA arms. Of252,246 gradient values, one differed
by9.5367431640625e-7; none exceeded the unchanged
`5e-5 * (1 + abs(reference))` tolerance. Shapes, missing-gradient positions and
recorded discrete/work counts matched. Direct tuple identities were not logged.
No GPU-versus-NdArray equality is asserted: their initial RNG outputs differ.

Native v10 resumed from9827; its first new checkpoint9828 was observed within
597seconds of the conservative pre-stop clock. Both native processes matched
the refusal-fix executable. A later ownership check found only the native child
on the GPU and all comparison units inactive.

Recommendation: retain the exact-work reductions and lower readback count,
but keep native v10 in production. This tiny frozen-source rollout does not
establish production optimizer throughput, full-size memory fit, or extraction
quality. No further GPU experiment is authorized by this result.


### Separate source-review corrections

Subsequent fixes are not part of the pinned `055c9f3e` speed comparison:

- Feedback still checks all M16 draws for validity, but only canonicalizes
  endpoints for the first valid draw. Subject/object alias lists for that
  chosen fact are each computed once when assembling its probability event.
- Training creates SameEntity pairs only for mentions with known entity IDs
  and duplicate pairs only for facts with known gold identities. The previous
  heads already discarded the other pairs; filtering before host features
  avoids work without turning unknown predictions into negative targets.
- Source-specific label judgement and compensated evidence/sampling fixes
  are documented in the source-data and joint-circuit references. Six focused
  cases failed against the original implementation and passed after correction;
  twelve additional related preservation cases passed. These checks do not
  establish CUDA performance or extraction quality.

### Gold relation exposure isolation

Training-only gold relation centers still condition the supervised circuit, but
draws, decision-only matching, persisted marginals, entropy and root history use
a separate detached circuit weighted only by the model's own evidence. Exposed
relation slots also detach their learned evidence strength: gold-centered rounds
must not teach the strength network to trust a signal unavailable at inference.
Ordinary own-draw rounds retain their strength gradients, signed evidence and
shared detached decision-message reuse. A focused NdArray regression compares
otherwise identical exposed/unexposed advances and checks strength gradients;
the original implementation fails that regression.


## Ordered linear token prefixes (19cdc0dc review)

`SameEntityLinker::mention_vectors` previously masked and cumulatively summed the
entire physical `[B, T, H]` tensor even when every selected mention had only one
or two tokens. Those mentions have empty interiors: their upper/lower prefix
indices are identical. The no-interior path now returns the same `[used, H]`
positive zeros without constructing the source mask, masked tensor, prefix, or
prefix selectors on the device. Endpoint selection and used-mention order are
unchanged; unselected long mentions do not activate the scan.

When an interior exists, the vendor Cube cumsum uses one thread per coordinate
outside the scan axis (one `(batch, hidden)` coordinate for `[B, T, H]` token
scans). That thread emits every prefix in increasing scan-coordinate order.
This is an ordered serial scan within each lane, not a parallel tree reduction.
Arbitrary scan axes, noncontiguous input strides and zero-stride expanded views
retain their logical ordering; output storage remains contiguous. Empty tensors
return their empty allocation without dispatch or division by a zero dimension.

### Exactness argument and admissions

The original vendor `cumulative_kernel<SumOp>` initialized **each** output to
`+0`, then performed `result = result + input[i]` for `i = 0..=output_index`.
The replacement initializes each lane to the same `+0` and performs those same
additions in that same order, storing the accumulator after every addition.
Induction on the scan coordinate gives the identical accumulator bits at every
output, without reassociation, chunk totals, a changed first-element shortcut,
or a changed dtype. This also preserves integer cumsum. Cumulative min, max and
product retain their previous implementations.

Burn's cumsum adjoint is `flip(cumsum(flip(cotangent)))`. Neither flip nor the
adjoint formula changes, so the same induction applies to every backward prefix.
For the no-interior pooling path the original mask selects **every** input to
positive zero, both selected prefix values are positive zero, and subtraction
and division by positive one give positive zero. The mask's source adjoint is
identically zero; the remaining endpoint paths are unchanged.

`same_entity::cumsum_tests` keeps the original quadratic FP32 Cube kernel as a
test-only oracle, with its original reverse-cumsum adjoint. Its admissions compare
`f32::to_bits`, not a tolerance, for forward outputs and full source gradients:

- scans of length 0, 1, 2, 17, 33, 513 and 769, all three axes, transposed/sliced
  and expanded inputs, signed zero and cancellation-sensitive FP32 sequences;
- masked and unmasked quiet NaNs (including a payload), positive/negative
  infinity, and zero non-scan dimensions;
- original unconditional-prefix mention pooling against the replacement, with
  one/two-token (zero-interior) and long mentions, unused long mentions,
  overlapping/disjoint interiors, repeated/reordered selectors, empty selections,
  poisoned unused tokens/rows, empty pair lists, and rejected zero-token spans;
- integer cumsum on a transposed input, since integers share the vendor kernel.

The ordinary pooling CPU admission selects `Device::ndarray().autodiff()`.
The vendor-kernel admissions explicitly select `Device::cpu().autodiff()`, the
existing circuit-message CubeCL/LLVM route; NdArray alone cannot exercise a
vendor Cube change. The CUDA admission is feature-gated, ignored by default, and
requires `DRE_TEST_GPU=1`. It must not be run while training occupies the GPU.

Exercised locally for this change: the prescribed locked no-run library build
for `diffusion-relation-extractor`, `dre-relations` and `dre-core` passed with
`CARGO_BUILD_JOBS=2` and the shared build target. Then
`cargo test --locked --lib -p dre-relations same_entity:: -- --test-threads=1 --nocapture`
passed **11 tests** (144 filtered out). This includes both original-kernel
CubeCL/LLVM admissions and the NdArray pooling admission, plus all eight existing
SameEntity tests. Thus the vendor forward and reverse-prefix kernels actually
executed on the CPU Cube route and matched the old kernel bit for bit on these
fixtures. No CUDA, Vulkan, remote run, or GPU measurement was performed.

### Static work estimates (estimated, not measured)

For one full-source scan the original performs `B * H * T * (T + 1) / 2`
additions and prefix reads. The replacement performs `B * H * T` additions and
input reads, preserving even the first `+0` addition. Both store `B * H * T`
output values. These are operation counts, **not** wall-time speedups:

| Physical shape | Original additions/reads (estimated) | Linear additions/reads (estimated) | Work ratio (estimated) |
|---|---:|---:|---:|
| B4/T512/H512 | 268,959,744 | 1,048,576 | 256.5x |
| B8/T768/H512 | 1,209,532,416 | 3,145,728 | 384.5x |

When all used mentions lack an interior, scan additions and reads are zero.
The skipped masked source and concatenated FP32 prefix alone account for
4,194,304 + 4,202,496 bytes at B4/T512/H512, or 12,582,912 + 12,599,296 bytes
at B8/T768/H512 (estimated logical tensor sizes, not measured peak savings).
The output interior zeros and endpoint selections still exist. Calls remain
per document, so counts multiply by the number of linker calls needing a scan;
this change does not claim cross-document source-cache reuse.

The caller search at this revision finds token-axis cumsum in SameEntity and
`span_prior::document_prefix`. The shared vendor change also accelerates the
latter without changing where packed-document prefixes restart. Pointer code
has no cumsum call. Circuit categorical/reference CDFs use the class axis;
their addition order and therefore boundary decisions remain unchanged too.
No GPU timing or production throughput measurement is claimed.

