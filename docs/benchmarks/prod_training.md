# Production relation training on DGX Spark

**Production launched2026-10-15 at11:57:15UTC** as `dre-prod-training.service`, after the feature and CUDA
indexing-fix acceptance checks and guarded v4 retuning. The first3600s observation passed: service active,
zero restarts, falling loss, periodic validation and latest rotation. Earlier failure sections are historical.
The measured schedule estimates completion2026-10-17 at11:56:18UTC; full evaluation/calibration can extend it.

## Runtime and data policy

`prod_train --config runs/prod/options.json` runs both training phases in one process. Phase1 trains the encoder,
pair encoder, baseline relation head and span proposer. Phase2 freezes encoder/pair features and trains the
annotation denoiser, categorical subject/object pointers, proposer and learned graph energy with its configured
full-chain defaults. AdamW uses FP32 master parameters/state, learning rate2e-4,
weight decay0.05, global-norm clipping1.0 and one warmup/cosine position across the run. `accumulation` combines
microbatch gradients before clipping and one optimizer update. CUDA is an optional feature; normal builds remain
Vulkan.

Input is the prepared JSONL under `~/data/dre/relations/prepared/SOURCE/LANGUAGE/train.jsonl`. Native source
labels remain namespaced, and the unchanged source record—including its licence—is retained during tokenization.
The production131072-piece SentencePiece config/model comes from `models/tokenizer/`; marked throughput trials
may use the fixture tokenizer while production tokenizer work finishes. Entity/evidence spans use dre-text's raw
UTF-8→NFC→token alignment, not string search.

**Long-document policy:** skip only documents whose tokenizer length exceeds the encoder limit (4096), with reason
`over_encoder_max_tokens`. No prefix truncation or fabricated evidence is used. This is the requested counted-skip
alternative to D5 window splitting; the skip rate and source/language realized mix are recorded in metrics/checkpoints.
`row_tokens` tunes short-document packing; rows expand for a valid longer document instead of silently skipping it.
Packing uses strict document layouts for every encoder operator and every relation read. Real unannotated pairs in
SREDFM/REDFM/LLM-checked silver remain unknown, WebRED exposes only rated candidates, and Re-DocRED's absent
directed entity pairs are explicit negatives. Multi-label pairs use cross-entropy against the uniform distribution
over all distinct annotated labels; no duplicated contradictory examples or dropped native labels.

The loader's initial silver warm-start uses unique SREDFM records, language weights proportional to count^0.3,
15% maximum per language and at most3M unique documents. For the measured ~48h run, the plan is **scaled down**:
phase1's measured token budget is divided **5:1** into SREDFM warm-start and all-source consolidation. Explicit
`warm_start_tokens` and `phase1_consolidation_tokens` record these smaller values; this is not completion of the
full500M+100M curriculum. Phase1 finishes both input budgets before freezing the encoder. Phase2 uses its separate
measured `phase2_consolidation_tokens` budget from a fresh all-source position. Consolidation token weights remain
35/20/20/15/10% (SREDFM/REDFM/Re-DocRED/KLUE/WebRED), with language-temperature balancing and at most20 passes over
small gold/validated shards. Missing/exhausted gold source budgets move to SREDFM. Token budgets stop at whole-document
boundaries, so the final document may overshoot a cap; no record is truncated. `steps`/`phase1_steps` estimate LR/run
length from measured throughput, while real production transitions/end follow token exhaustion. Explicit marked
trials retain fixed-step termination. Realized counts—not nominal weights—are included in `data_mix` metrics.
Multi-label pair counts and total candidate-pair counts are reported per phase/stage/source/language.

Native validation uses a deterministic fixed subset per native validation shard; its identity and the separately
selected LLM-checked subset are hashed and checked on restart. Phase-2 validation calls the extraction entry point
on each document: all ordered pairs over the provided or proposed entity bank, the configured fixed/adaptive
refinement, guidance and pointer decoding. `selection_mode` explicitly chooses `provided_entities`,
`proposed_entities` or `masked_pointer` (default). All three modes are reported separately; only the chosen mode's
native-validation micro triple F1, excluding NO_RELATION, selects deployable `best`.
Source-rated pairs are a separate scoring mask, never a candidate-graph restriction. Unknown reverse pairs remain
in the graph but are not negatives. Missing proposals and wrong/NONE pointer endpoints miss annotated positives;
duplicate extracted triples count once. Native multi-label targets retain every distinct positive label.
Phase-1 baseline best F1 is tracked separately and can never prevent a phase-2 checkpoint from becoming `best`.
The LLM-checked records originate from SREDFM **test**: they are diagnostic-only after a new native-validation best,
never used for selection or calibration. Results retain source/native-ontology/language/split slices.

Proposer losses average documents independently of physical packing. Gold boundary positives train on every
source, while unobserved boundary negatives train only on exhaustive Re-DocRED. Pointer targets use only the
loader's supervised candidate pairs; unknown silver and unrated WebRED pairs are never invented negatives.
Pointer CE keeps separate subject/object numerators and supervision masses. Each field is normalized by its actual
positive mass (including fractional mass below one), with explicit zero-mass output; production accumulates each
numerator against its full effective-batch field denominator. Independently observed endpoints therefore do not
couple the two denominators. Pointer evidence targets sample the preserved disjoint alternatives using the indexed
training RNG, just like ordinary annotation training.
`adaptive_refinement` records the same confidence update policy for full-chain training and inference, but defaults
to fixed updates until the paired native held-out A8 comparison passes. Energy ranking uses uniform gold label-set
distributions and plausible non-gold corruptions only on known pairs. Phase2 native-validation best and successful
end bundles fit calibration on native validation only, before the atomic directory commit. Checked test diagnostics
are excluded from calibration. Periodic/emergency snapshots remain explicitly uncalibrated rather than reusing a
fit from different weights.
Calibration format 2 binds each fit to both weight bytes and a SHA-256 fingerprint of the posterior policy:
refinement schedule/policy, guidance settings, embedded constraint definitions, proposal settings and candidate
policy. Extraction rechecks the fingerprint on every call, including after CLI or library overrides. Mismatches
produce raw scores only, no relation/pointer/span confidence, and `calibration_status: uncalibrated_policy_mismatch`
in JSON and reports; absent files report `uncalibrated_missing`. A matching policy with no fit for the requested
namespace/output fields reports `uncalibrated_missing_fit`; coverage of only some output fields reports
`partially_calibrated`, not fully calibrated confidence.

Production JSON options expose `masked_pointer_training` (defaulttrue), `pointer_loss_weight` (1),
`span_loss_weight` (1), `energy_rank_weight` (0.1), `energy_rank_margin` (1), and
`adaptive_refinement` (defaultfalse pending A8). `guidance` embeds all inference choices and pinned ontology
definitions. Set `energy_enabled`/`constraints_enabled` to false/false, true/false, false/true or true/true for
the four A9 modes; these options and loss weights cannot change during an exact restart.
Phase-2 mode metrics report measured proposed-span recall, gold/proposed/matched mention counts and target status.
The count scope is annotated mentions in the evaluated documents; unannotated mentions are not negative labels.
The configured recall target is not treated as measured recall. Step metrics separately report weighted
pointer/span/energy contributions.

## Exact restart and storage

Only `latest/` and `best/` are committed bundles. Each includes model/config/tokenizer/manifest, FP32 AdamW
optimizer moments, `resume.json` with next optimizer/LR step, loader committed byte offsets/pass/mix/RNG state,
self-conditioning history and planned schedule. Checksum coverage includes optimizer and resume files. Host and
device RNGs are deterministically indexed by saved base seed, optimizer step and microbatch; each microbatch
reseeds before its stochastic work. Burnpack preserves parameter IDs so loaded moments attach to the same weights.
Production and ordinary training use the same serializable self-conditioning schedule, including initial/final
fractions, plateau waiting, zero-length ramps, loss history and mid-ramp position. Resume format 4 records this
state plus baseline/deployable best scores and selection phase/mode. Earlier resume formats are explicitly
incompatible, rather than silently assigning new schedule or selection semantics.

The scaled curriculum's three token budgets live in loader configuration/state and are compared on restore.
`resume.token_budget_schedule` distinguishes real token-budget termination from marked fixed-step trials.
Old experimental pilot metadata requires an explicit migration with its original budgets and an updated resume
checksum; no silent defaults change an existing run's data order or curriculum.

Checkpoints are written to a sibling temporary directory and synced, then committed through Linux atomic
rename-exchange (or rename for the first write). Existing latest stays visible until the new bundle is complete.
The temporary directory containing the older bundle is deleted immediately after commit. `latest` is saved every
configured minutes, at phase boundaries and on completion/graceful SIGTERM. `best` is created/replaced only by a
phase-2 extraction evaluation with a higher selected-mode native-validation F1; its selection phase/mode are also
persisted in the manifest. Extraction rejects initialized or phase-1 bundles instead of running an untrained
denoiser. SIGTERM finishes the current optimizer step and saves latest. Restart uses latest automatically and
rejects changed schedule/batch/RNG/precision, validation identity or selection mode.

`scripts/remote.sh` excludes the entire `/runs/` tree from synchronization: it neither uploads local run files
nor deletes remote checkpoints/logs. The earlier `P /runs/` filter protected only the directory itself; a dry run
showed descendant checkpoints would be deleted during a sync. This was corrected before any production service
launch. The corrected dry run showed no run-file deletions. Historical remote tuning artifacts missing after
concurrent syncs are not usable as restart bundles; retained timing summaries are explicitly historical evidence.

## Commands

The production tokenizer and CUDA component checks are complete. Never start a second GPU executable on the Spark.
The user has disabled the former llama/GLiNER GPU services; do not restart them. The GPU is no longer shared, but
the 70GB aggregate CUDA allocation cap and 30GB system reserve remain mandatory.

The orchestrator selected **true FP32** for the production run: CUDA's validated BF16-mixed policy measured
23.706729 s versus 13.029763 s for FP32 encoder forward+backward at B=4, T=2048 (**1.82× slower**).
Mixed BF16 remains available, with FP32 fallbacks for components that failed their f64 checks, but using it would
work against the requested throughput goal. The FP32 matmul vendor patch prevents silent TF32 promotion.
Final production tuning uses the now-default **chunked GDN-2 scan**, after local Vulkan and Spark CUDA f64 checks,
not the earlier serial-scan timing. Trials record a synchronized per-stage encoder forward profile at the second
baseline step, plus synchronized encoder/relation/backward component timings for a representative step of each
phase. Stage timings exclude backward and synchronization can change fusion. Selection now uses **all observed
source batches**, including expensive Re-DocRED batches, rather than discarding the first two as warm-up.

The final v4 retune uses `throughput_only: true` **only in explicitly marked trials**: it measures the identical
encoder/proposer/pointer/energy training objective without repeating separately checked validation/calibration
work in every short trial. It still saves the resumable latest bundle. Production rejects this flag before any
device initialization and uses normal periodic extraction validation and calibration; a CPU regression checks
that restriction. Evaluation/checkpoint overhead is not mislabeled optimizer throughput.
Fresh kernel cache environment after the fusion-select index fix:
`CUBECL_ENVIRONMENT=dre-prod-v4-fusion-select-fix-k617-20261015`.

```sh
./scripts/remote.sh cargo build --release --features cuda --bin prod_train
./scripts/remote.sh python3 scripts/prod_tune.py --precision fp32 --rows 512 1024
# After the user releases the launch hold, and after new feature checks/retuning:
./scripts/remote.sh env CUBECL_ENVIRONMENT=dre-cuda-k6170-driver580-csrstride-v2-20261015 python3 scripts/prod_service.py install --config runs/prod/options.json
./scripts/remote.sh python3 scripts/prod_service.py start --no-probes
./scripts/remote.sh python3 scripts/prod_service.py watch --minutes 60 --no-probes
./scripts/remote.sh python3 scripts/prod_service.py status
./scripts/remote.sh python3 scripts/prod_service.py stop
```

Tuning runs are serial,
use real data and finish/kill each subprocess before the next trial. Every trial runs in a user systemd scope with
MemoryHigh=65G, MemoryMax=70G and MemorySwapMax=0; an external 250 ms MemAvailable watcher terminates only that
scope below **35 GB**. Per-trial logs record minimum system-available memory, kernel cgroup memory peak and process
RSS peak. Logs/checkpoints live under `runs/prod-tuning/`. `runs/prod/tuning.json` records chosen packing limits,
row length/document batch/accumulation, phase-specific measured tokens/s and planned run-step counts;
options are never replaced once production latest exists. The 48-hour estimate uses measured phase step/token
throughput plus 10% slack; actual evaluation/checkpoint time and data-length variation affect completion time.

Service: `dre-prod-training.service`, `systemd --user`, Restart=on-failure, Nice=10, CPUWeight=20, IOWeight=20,
MemoryHigh=65G/MemoryMax=70G, MemorySwapMax=0. Metrics JSONL, service output, options, tuning measurements and
service logs live in `runs/prod/`. GPU utilization uses nvidia-smi every30seconds; aggregate CUDA backing-page
current/peak counters refresh every optimizer step without a driver call. GB10's driver does not report
`memory.used/total`; system MemAvailable, process RSS/HWM and CPU scope peak remain separately named.
Use `--no-probes` while all former shared GPU services are disabled by the user; do not restart those services.

An in-process memory thread samples every second, requests a boundary checkpoint/stop below **35 GB**, and uses
a direct exit(75) below the **30 GB** reserve. The vendored CUDA allocator enforces an aggregate process backing-page
cap of **70 GB across all CUDA streams** and checks MemAvailable minus each requested allocation against 30 GB
**before calling CUDA**. Environment settings may only tighten these limits:
`DRE_CUDA_MEMORY_LIMIT_BYTES=70000000000`, `DRE_CUDA_MEMORY_RESERVE_BYTES=30000000000`. Allocation uses Sync, avoiding
unaccounted CUDA asynchronous-pool retention. The machine's existing low-memory reboot safeguard is unchanged.

Physical batches cap both padded B×T and B×M: defaults 8192 padded tokens, 2048 padded relation slots and 512 slots
per packed row. Rows are bucketed by token/candidate shape. Documents exceeding a row target remain whole in
one-document **rows**, but similar rows are grouped under the physical B×T/B×M caps. Only a document individually
exceeding a physical cap requires a standalone plan. No entity pair, label or document is truncated. Relation and
evidence loss denominators are accumulated separately across physical groups, then gradients are globally clipped
once before one optimizer update. Resume v3 stores all limits plus required policy `token_candidate_rows_v2`;
experimental checkpoints lacking the policy are rejected instead of changing their physical RNG partition silently.

## Preparation and checkpoint checks

- Real prepared corpus: 35,221,325,018 bytes; checked diagnostic directory: 11,491,166 bytes (`du -sb` on Spark).
- CPU-only inventory command:
  `./scripts/remote.sh timeout --kill-after 5 600 target/release/prod_train --prepare-data runs/prod-tuning/inventory-options.json`
  completed in **109.727818 s**, discovering **942 labels including NO_RELATION** and priming checksum-keyed metadata.
  This cold corpus scan is outside the timed GPU trials.
- Production tokenizer: **131072 pieces**, model SHA-256
  `84b3a1e92342bfc6792fed0b2caa601a6039765c7ac345ab80171e6381b24907`.
  TokenizerCorpus reported successful real training/runtime checks; model/config are installed in `models/tokenizer/`.
- Final v3 CUDA optimizer/atomic-checkpoint regression:
  `cargo test --release --features cuda --test production_checkpoint production_optimizer_and_atomic_bundles_resume_exactly -- --nocapture --test-threads=1`
  through `scripts/prod_tune.py::run_guarded` — **1 passed, 0 failed, 3.96 s** in the 70G/65G scope with the
  70 GB allocator cap, 30 GB reserve and active 35 GB stop watcher. Minimum available **111,876,886,528 bytes**;
  scope peak **5,885,014,016 bytes including the Cargo build**.
  The regression checks persisted parameter IDs/Adam moments, bit-identical next optimizer update, atomic latest
  replacement, retained best, exactly two committed bundle directories and optimizer-checksum corruption rejection.
  Primary output: `runs/prod-gates/checkpoint-final-v3.log` (local retained log).
- CPU checks exercised: production loader **8/8** (ProdData), physical packing/serde **13/13**, persistent
  self-conditioning **1/1**, safety/metric/weighted-supervision accounting **4/4**. Root production executable checks
  (default and CUDA features) and control-script syntax checks succeeded.
- Preparation health baselines: classifier HTTP 200 in **43.36 ms**, GLiNER HTTP 200 in **6.82 ms**, published
  vision-llama HTTP 200 in **3.793 ms**. The first attempted vision port 8080 was not published; Docker inspection
  found its actual host port **18080**. That historical baseline predates the user's shutdown of that service;
  current probes deliberately omit it.

## Tuning failure and corrected implementation

Initial FP32/chunked-scan trials are retained at `runs/prod-tuning/20261015T052934Z/`. Row-target512/documents8 and
16 finished, but the documents32 trial completed baseline step4 then exhausted unified memory before its first
denoiser step. Kernel NVRM NV_ERR_NO_MEMORY entries occurred at local07:33:35,07:41:37 and07:41:43; the existing
machine safeguard rebooted the Spark at07:48:11. No multi-day production service had been installed or launched.
Explicit cleanup targeted only this assistant's tuner/training trial processes; none survived the reboot.

The documents16 phase-2 trace identifies the problem: one batch with **5 Re-DocRED documents,1386 native candidate
pairs (1428 total),4391 tokens** took **91.361 s**, and available memory fell from **97.29 GB to47.23 GB**. Neighboring
20/48-slot batches took3.928/7.797 s. Its originally printed172.53 phase-2 tokens/s excluded the heavy batch as a
warm-up and is **not representative**; all four observed phase-2 batches give approximately **68.0 tokens/s**.
The production graph path gathered K/V into edge-by-channel arrays; batch M/degree padding and full-horizon8
autograd retention amplified that storage. Loader prefetch stores CPU record references and is not the source of
the tens-of-GB GPU expansion.

DenoiserFix replaced that path with exact CSR-neighbor attention retaining projected Q/K/V, indices and FP32 LSE,
and recomputing gradients rather than keeping expanded edge/channel arrays. Root training now uses the physical
token/slot planner, correctly weighted physical-gradient accumulation, hard allocation limits, independent memory
guards and scoped limits described above. Local root safety/accounting tests pass4/4 and the executable check
passes. The new CSR CUDA gates precede any fresh guarded tuning. No final safe throughput choice, planned end
time, service launch or first-hour observation is reported before those measurements actually exist.

## Guarded performance diagnosis

The first corrected CSR grid (`runs/prod-tuning/20261015T063329Z/`) completed all seven trials without a memory stop.
Its best observed row-target1024/documents32/accumulation2 setting measured **433.71 phase-1 tokens/s** and
**174.05 phase-2 tokens/s**, with **95,578,112,000 minimum available bytes**, **4,172,939,264 scope peak bytes** and
**1,811,451,904 process RSS-peak bytes**. Those are all-source measurements, not the discarded tiny-only warm subset.

A larger-cap trial completed at row-target512/documents64/accumulation1: **428.04 /285.56 phase-1/phase-2 tokens/s**,
minimum available **96,147,853,312 bytes**, scope peak **4,130,430,976 bytes**. The superseded remaining grid was
terminated through its own SIGTERM/scope cleanup while the final row-grouping correction landed.

A 15-second active NVML trace had fourteen idle GPU samples and one96% sample. CudaPort's brief read-only gdb
snapshot found the host fusion worker doing ReduceBroadcastedFuser/TraceOperationFuser analysis and FuseOp-vector
reallocation while the driver worker slept—not a sampled malloc or compilation stack. The old planner created
33 physical microbatches for long sparse rows544–704 tokens because every above-target document was forced into
its own plan. The final CPU regression preserves all33 documents but groups them into **6 physical batches**
under16K-token/8K-slot caps; the full planner suite passes **16/16**. `cubecl.toml` also enables compiled-kernel
persistence for cold starts/restarts; it does not pretend to remove warm host-fusion analysis.

The policy-tagged v3 CUDA checkpoint regression was repeated after that cutover: **1/1 passed in4.25s**,
minimum available **111,651,074,048 bytes**, scope peak **5,211,017,216 bytes including Cargo**. Retained log:
`runs/prod-gates/checkpoint-final-policy-v2.log`. Final grouped-row throughput measurements determine the launch
choice; no multi-day service has been started at the time of these diagnostic records.

## Kernel rollback check before the feature hold

Kernel `6.17.0-1032-nvidia`, driver `580.178.04`, restored `CmaTotal=128MB`, fresh
`CUBECL_ENVIRONMENT=dre-cuda-k6170-driver580-csrstride-v2-20261015`.
The guarded row512/docs64/accumulation1 trial reported exit0: phase1 **338.11 tokens/s**, phase2
**241.94 tokens/s**, minimum available memory **105.15GB**, cgroup CPU-memory peak **5.06GB**.
These include fresh-environment cache warm-up and are not directly comparable with the earlier warm-cache winner.
The docs128 trial reported exit0 but emitted no usable phase summary, so it is not a throughput candidate.
The remaining accumulation trial was stopped with SIGTERM after the user held launch; its scope and owned remote
training process were cleaned up, and the Spark GPU was released for feature acceptance checks.
CPU cgroup/RSS peaks do **not** measure unified CUDA backing allocations. New metrics expose allocator committed/
reserved current and peak bytes separately; the next feature-complete trials must record those peaks.

## Integrated checkpoint and curriculum checks

The guarded Spark CUDA atomic checkpoint regression passed **1/1 in8.85s** (18.55s build), with minimum
MemAvailable **120190963712 bytes**, CPU cgroup peak **5219999744 bytes**, and no guard stop. It covers exact
optimizer next-update equality, latest/best rotation, phase2 calibration checksums, rejection of test-split fitting
without replacing committed best, and removal of stale calibration on an uncalibrated replacement.
Evidence: `runs/prod-gates/calibrated-checkpoint.json` (local run evidence, deliberately not rsynced).
Local CPU loader tests passed14/14 after scaled-budget integration; packing passed16/16. The token-budget phase
regression passed1/1 and final root CUDA `cargo check --release --bins --tests` passed3.21s. Python scripts compiled.
These checks do not establish training stability: the separate real-slice feature pilot reported CUDA error700
at a guidance host-read synchronization after step64, under investigation by the feature owners. Production and
feature-complete throughput selection remain on hold; no multi-day start/end time is reported.

## Review-fix acceptance

The final guarded Spark CUDA review run passed the extraction/validation equivalence and full
pointer/proposer/energy resume regressions **2/2 in72.46s**, the pointer suite **10/10**, optimizer resume **1/1**,
calibration overrides/applicability **1/1**, CLI **1/1**, and checkpoint roundtrip **1/1**. The roundtrip compared
**425 parameter tensors bit-for-bit**, with identical in-process and fresh-process final distributions.
The resume regression saves after two real prepared-data updates, restores model/Adam/loader/schedule state,
and requires identical next-step component losses and every parameter. All encoder operators, including the
production-width512 GDN-2, remain in that fixture. Native validation mention IDs and guidance facts both use
`e{native_id}`; the regression exercises their checked ID/order contract.

CudaPort executed these GPU groups serially with fresh CubeCL environments, timeout600, and systemd user scopes
`MemoryHigh=65G`, `MemoryMax=70G`, `MemorySwapMax=0`. Xids remained **4→4**. The final root group recorded minimum
MemAvailable **120669134848 bytes**, cgroup peak **1391050752 bytes**, and no guard stop.
Evidence on the Spark: `runs/cuda-fusion-fault/review-root-review-final-result.json` and
`review-root-review-final.log`; the other passing groups are in `review-results.json` and `review-*.log`.
The final root report supersedes the earlier invalid-width/ID fixture attempts retained in those logs.

Local CPU review checks passed calibration10/10, checkpoint policy/schedule3/3, loader14/14, packing16/16,
loss-denominator/scoring2/2, pointer/evidence CPU3/3, ordinary schedule2/2 and dre-text6/6.
Default and CUDA-feature root test-target compile checks passed. These are correctness checks, not new
production-throughput or extraction-quality measurements.


## Final feature-complete v4 throughput selection

Current normal root binary, CUDA FP32, chunked scan and fusion enabled with the checked logical-index modulo
fix. All seven guarded trials completed successfully, eight optimizer steps each (four per phase), using real
production-tokenizer records and the full proposer/pointer/energy objective. Physical caps were16384 padded
tokens and8192 padded slots, with2048 slots per row. Every trial retained at least73.68GB MemAvailable.

| Row target | Documents | Accumulation | Phase1 tokens/s | Phase2 tokens/s | CUDA backing peak GB |
|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 1 | 48.90 | 33.67 | 4.76 |
| 512 | 16 | 1 | 359.85 | 115.46 | 4.01 |
| 512 | 32 | 1 | 555.80 | 112.60 | 22.91 |
| 512 | 64 | 1 | 664.15 | 320.64 | 24.85 |
| 512 | 64 | 2 | 693.63 | 372.51 | 47.12 |
| **512** | **128** | **1** | **759.73** | **430.87** | **40.56** |
| 1024 | 128 | 1 | 688.14 | 358.98 | 44.21 |

GB here means decimal bytes/1e9, not GiB. The first small trial includes fresh-environment compilation; no
heavy source batches were removed from any reported rate. Source draws and physical shapes vary by document
batch size, so these short measurements are not controlled quality comparisons. The two128-document row-length
trials have equal observed phase token counts;512 wins both phases and uses less memory.

**Selected:** row512,128 documents, accumulation1, six loader workers. Equal-token two-phase harmonic throughput
is549.88 tokens/s. Peak successful CUDA backing allocation was40557225472 bytes; minimum MemAvailable was
80614318080 bytes. CPU cgroup peak was3182997504 bytes and process peak RSS1574055936 bytes; these are separate
from CUDA allocations. The mandatory70GB cap and30GB reserve remain.

Measured48h schedule: phase1=42758607 tokens (35632172 silver warm-start +7126435 consolidation), phase2=42758607
all-source tokens. Estimated4248 optimizer steps, phase1 estimate1489, linear warmup212 steps, periodic evaluation
every47 steps and latest checkpoint every15minutes. This is the **scaled5:1 curriculum**, not500M+100M completed.
The estimate includes10% time slack, but complete extraction evaluation/calibration costs were not included in
the optimizer-only trials and can extend wall time.

Evidence directories: `runs/prod-tuning/20261015T112047Z/` and `runs/prod-tuning/20261015T114358Z/`.
The chosen normal production options are `runs/prod/options.json`; `throughput_only` defaultsfalse there.

## Launch and operations

Confirmed launch record:2026-10-15T11:57:15.757035+00:00. Estimated end:
2026-10-17T11:56:18.227539+00:00 (172742.47s measured schedule). The initial unit-file start attempt was rejected
before executing training because `WorkingDirectory=` incorrectly used command-token quotes; the writer now
uses the path-valued setting directly. The corrected unit passed `systemd-analyze --user verify` before start.
This was not a model-process crash or training restart.

```sh
./scripts/remote.sh env CUBECL_ENVIRONMENT=dre-prod-v4-fusion-select-fix-k617-20261015 python3 scripts/prod_service.py install --config runs/prod/options.json
./scripts/remote.sh python3 scripts/prod_service.py start --no-probes
./scripts/remote.sh python3 scripts/prod_service.py watch --minutes 60 --no-probes
./scripts/remote.sh python3 scripts/prod_service.py status
./scripts/remote.sh python3 scripts/prod_service.py stop
ssh dgx-christos 'journalctl --user -u dre-prod-training.service --no-pager'
```

Actual process output is `runs/prod/service.log`; metrics are `runs/prod/metrics.jsonl`, launch metadata
`runs/prod/launch.json`, and the completed observation will write `runs/prod/first_hour_report.json`.
The GPU is reserved for this service while active. Former shared GPU services remain user-disabled, so health
probes are explicitly skipped; none were restarted. Do not run acceptance tests alongside production.

### Initial diagnostic scheduling correction

The first live process logged one checked-test diagnostic at step0 from an obsolete initial-phase1 block,
despite the v4 rule that only a saved phase2 extraction best should trigger that diagnostic. It was explicitly
`selection:false`; no gradients, thresholds, stopping or checkpoint choices used its result. The block was
removed and the normal binary rebuilt for future starts. The already-running process had passed the block,
so no training restart was introduced; subsequent checked diagnostics remain under saved phase2-best selection.
The original metrics are retained, not rewritten to conceal this scheduling error.

## Completed first-hour observation

The watcher observed3600.027s and180 optimizer steps. Service PID252196 remained active/running with
**NRestarts=0**; a kernel-journal query since launch found no new NVRM Xid entries.
First10-step mean loss was8.40139; last10-step mean loss2.16180. Optimizer throughput was1018.57 non-padding
tokens/s; wall throughput including startup, validation and checkpointing was997.98 tokens/s.

| Native baseline evaluation step | Relation F1 excluding NO_RELATION | Gold-mention proposer recall |
|---:|---:|---:|
| 0 | 0.0006394 | 0.0027281 |
| 47 | 0.0466603 | 0.0051531 |
| 94 | 0.0536913 | 0.0115186 |
| 141 | 0.0645574 | 0.0184905 |

These are early phase1 diagnostics, not deployable phase2 scores or a claim of the99% proposer recall target.
The recall target is **not met**. Phase2 selection uses the configured masked-pointer extraction protocol;
baseline scores cannot create/replace the deployable best bundle.

`latest` committed at steps0,38,82,133, demonstrating15-minute rotation. There is no fabricated phase1 `best`:
the first deployable `best` will be saved only after phase2 native extraction evaluation under the v4 policy.
First-hour peak successful CUDA backing allocation was**63289304576 bytes (63.29GB)**—higher than the short
trial's40.56GB. Minimum system MemAvailable was**56748367872 bytes (56.75GB)**, above the35GB graceful-stop
threshold; the70GB allocator cap and30GB reserve were not hit. CPU service cgroup MemoryPeak was4095676416 bytes.

Full observation: remote `runs/prod/first_hour_report.json`; compact retained evidence:
local `runs/prod-gates/production-first-hour-summary.json`. Training continues as the persistent user service.
