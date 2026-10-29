# diffusion-relation-extractor

Burn 0.22.1 implementation of the source-anchored multilingual diffusion relation extractor specified in
[`docs/SPEC.md`](docs/SPEC.md). Vulkan remains the default for Intel GPUs; optional CUDA targets the DGX Spark.

- [`PLAN.md`](PLAN.md): implementation plan, platform measurements, open decisions, milestones.
- `cargo run --release --bin gpu_probe`: checks the Vulkan device, supported float types, and a forward +
  backward attention pass on the GPU.
- `cargo run --release --bin param_count`: parameter counts of the spec-dimension model (encoder breakdown and
  relation modules) at `V = 131072` and at the fixture tokenizer's `V = 4099`.
- `cargo run --release --bin train -- --phase 1 --steps N --batch B --max-tokens T --output DIR`: trains on the
  synthetic multilingual task (phase 1: encoder + baseline head; phase 2 with `--init <phase-1 bundle>`: the
  annotation denoiser and boundary pointer heads on the same objective as production training, with
  provided-entity and full-source-query documents) and writes a checkpoint bundle (`config.json`, `model.bpk`, tokenizer model + config,
  `manifest.json` with checksums) and `metrics.jsonl`. Documents are packed several per row (rows of
  `--packed-row-tokens`, default 256; documents stay separate through the batch layout); `--no-packing` puts one
  document per row.
- `cargo run --release --features cuda --bin extract -- --bundle DIR [--schema ID] [--entities MENTIONS.json] [--input FILE] [--report FILE] [--energy on|off]`:
  raw UTF-8 → spec §9 JSON. With no entity file, `proposed_entities` finds its own source mentions;
  supplied entities select the fixed-input `provided_entities` diagnostic. Source bytes and token IDs
  are checked after every refinement round. A phase-2 bundle must contain the current learned output
  policy and all of its heads; baseline-only or obsolete native bundles are rejected.
- [`docs/benchmarks/train_smoke.md`](docs/benchmarks/train_smoke.md): recorded train + extract run.
- `cargo run --release --bin prod_train -- --config runs/prod/options.json`: streaming real-data, two-phase
  training, resuming `runs/prod/latest/` automatically. Spark builds select `--features cuda`; Vulkan remains
  the default. `scripts/prod_tune.py` measures serial real-data trials before sizing the planned schedule;
  `scripts/prod_service.py install|start|status|stop|watch` controls the persistent user service. See
  [`docs/benchmarks/prod_training.md`](docs/benchmarks/prod_training.md) for the data policy, commands and
  measured run settings.
  The recorded service launches and benchmark results are historical. Prepared v10
  launches nothing; the current native-v9 trainer remains unchanged.

## Extraction and grounded outputs

The **PREPARED v10 KronLSTM + HOLA source encoder** retains WNet J4, compact
Lngram, the extraction-specific oHC wrapper, K64/AdamW/no EM, exact conditional
sampling and learned stopping. The running **native v9**, pinned to
`ba30ca3e337f28f8a5f2ad5eefebafffa434d240`, is untouched: no service restart,
checkpoint mutation or live binary swap is part of this preparation. The
focused mixer gate passed **16 CPU tests** (8 GPU tests ignored), and the
actual A5 packed forward/reverse/cache-gradient gate passed **1 CPU test**.
Local Vulkan gates passed for independent whole-layer f64 forward/gradients and
the actual capacity64/span256 distant-cache gradient case (**2 tests**).
The focused root cases passed **23 tests across two runs**; a standalone CPU
Adam update and grounded extraction also passed. An immutable ba30 v9 bundle
was explicitly imported and reloaded on CPU: 509 retained parameters, 208 fresh
parameters, two exact row subsets and 17 declared non-mixer drops; source
checksums, step/token/RNG state, retained LR and optimizer profile were preserved.
These results do not certify CUDA, native quality, full trainer startup or deployment.

The mixer code comes from the exact `delta-block-lm` source revision
`6231ba0ae9be3320fbe84b7888eed3b6fed6bc44`, not a tensor donor or a claim of
numerical certification. Each direction uses four heads with K32/V64 and ordinary
whole-document recurrence. Each packed document is independently reversed before
reverse convolution, scan and HOLA, then realigned; both directions have independent
parameters/state and reset at document boundaries. HOLA reads only clean source,
never annotations or refinement guesses. Its **64-position retained cache** and
**256-token document-relative logical span** are independent of the **16-token
numerical tile**. Native A5 is `LWNKFHWNKFKHHWNKFKHF`; Kron residual initialization
uses the actual schedule depth, 20 for A5. See the
[native mixer reference](docs/references/kron_hola.md) for the paper mathematics,
the user's bidirectional clean-source/diffusion adaptation and evidence boundary.

Encode once and run the query-independent mention head once. Each document learns
whether to continue source-span refinement or form its entity bank. The bank
combines head and retained proposals, links aliases, ranks components by learned
utility and chooses an alias by learned grounding utility. Retained provenance and
byte order no longer decide admission/grounding. Keep at most 32 predicted
components and 992 ordered non-self pairs per document; preserve other aliases as
metadata rather than expanding their Cartesian product.

After bank formation, each query learns whether to continue refining or commit its
exact sampled relation. A singleton's zero mathematical dependence is not a readiness
gate. Committed fields remain absorbing; before commitment, later calls may change
the proposal. Ten calls remain available, with pair evaluation reserved before
exhausting that resource limit. Forced completion is reported separately. Compatible
formation-call groups share cached source representations; no batch-wide readiness
vote changes another document's decision.
Action features and advantages remain detached. The live-v9 policy contract is
retained in full: use the complete eligible trajectory score sum times the existing
`refinement_action_loss_weight / D`, where `D` is the logical-document count.
Neither the realized action count nor an extra `horizon * 993` reference divides
that sum. Only baseline MSE averages eligible non-cap decisions within each owner
document, then applies `refinement_baseline_loss_weight / D`. No action-loss
gradient reaches encoder or denoiser/circuit parameters outside
`denoiser.refinement_actions`; unknown-owner and forced-cap-only records supply no
policy supervision. Continue/form-bank/commit decisions stay learned.

Supply an explicit `--schema ID` for a merged-schema bundle. Only a bundle declaring
one default schema can omit it; calibration `--namespace` is a separate setting.
The legal-label domain applies before normalization, targets, sampling, energy and
projection. Native evaluation never strips namespace prefixes. Incompatible
properties are not treated as aliases merely because their names resemble one another.

Proposal randomness uses source/schema identity and exact selected subject/object
spans, not bank rank or physical query ordinal. Source queries retain stable logical
slot identity. Global call, field and training update/occurrence are explicit;
learned action sampling has a separate replayable stream. Unrelated bank reordering,
packing and retries do not change an unchanged pair's variates. Proposals remain
exact conditional inverse-CDF samples, not sequential argmax.

Fact remains a trained validity decision. Duplicate handling uses learned admission
to relation-compatible assertion groups and learned representative utility; it no
longer applies unrestricted pairwise transitive closure or max-Fact-only selection.
Unary Duplicate representations and small admission weights are captured in batches;
sequential group decisions do not perform a GPU forward/readback per candidate.
Unknown annotation targets remain masked; no gold entity IDs enter inference.
Fact and representative utility receive the exact selected relation identity and
its posterior, independently of whichever relation has the maximum probability.
When all assertions are excluded or committed to NO_RELATION, selected-label
features retain zero rows; no placeholder fact or zero-sized broadcast is created.
Training Duplicate grouping includes retained committed assertions during the
document's executed window, not only its still-active rows.

Source bytes/token IDs stay immutable. Every output fact retains exact selected raw
spans and their membership in its entity groups. Mandatory frozen ontology rules
remain on; optional energy cannot disable them. Impossible evidence has zero mass,
not a fabricated posterior. Confidence uses the query's last executed conditional
circuit readout excluding its own committed R; a rejected label is not silently
replaced. Calibration from the old policy is not reused.

Executed calls retain direct conditional full/partial-event joint NLL with
supplied-only likelihood evidence and equal available-call weighting `/10D`.
The declared A5 training mix is one gold-bank or predicted-bank episode per input
document, with a deterministic 1:1 policy. Gold-bank training and provided-entity
inference share learned alias choice, one selected-alias pool and pair calls from
call zero. Missing predicted-bank entities therefore cannot remove all supervised
relation learning for a gold pair.

Action quality remains a source-known candidate-quality surrogate before
Fact/output projection, not emitted-graph F1. Provided/gold episodes preserve
supplied entity IDs, and TP/FP share the same semantic-triple deduplication.
The live-v9 dimension-weighted compute estimate and coefficient `0.01` remain;
this estimate is **not wall time**. Timing observations are diagnostic, not a
measured-common-time replacement objective. Unknown owners do not become
compute-only negative supervision. Candidate-score losses precede discrete
selection; gradients do not pass through top-K or argmax.

The preserved non-mixer repairs include stable graph-attention numerics,
known-identity graph edges, linked oHC controller normalization, production Lngram
optimizer groups, and the shared two-axis circuit with unrestricted leaves and
stable log-space computation. Terminal hybrid attention keeps source and relay K/V
but omits unused terminal relay Q/O. `--energy off` bypasses learned energy
features; no ineffective final-energy reranking or untrained soft-type channel
remains. Complete trusted types stay hard constraints. Selected-label conditioning,
committed-group training and empty-assertion zero-row handling remain intact.

Native replacement bundles require
`model="multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10"`,
`learned_output_policy="learned_output_heads_v10"` and
`mixer_policy="kron_hola_bidirectional_clean_source_v1"`. Commitment stays
`learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.
Ordinary resume rejects v9 and older identities; it never converts architecture.
The single explicit preparation route imports an immutable checksummed **live-ba30
v9** A5/K64/ten-call bundle into a new output, without launching training:

```sh
prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT_DIRECTORY
```

This is one extended migration, not a v6 import followed by a hidden conversion:

- **Exact copy:** every unchanged non-mixer tensor retains its name, shape, dtype,
  value bytes and parameter ID, plus its Adam moments and per-parameter clock.
  Loader/data/RNG/history, update/token clocks, effective retained learning rate
  and the saved Lngram optimizer-profile flag remain unchanged.
- **Drop:** all five `Gdn2` subtrees and their optimizer state; obsolete circuit
  edge-gate heads `gates.2..4.*` and inert `endpoints.0..3.bias`; terminal A5 stage
  18 relay-query/output weights and biases.
- **Exact row subset:** `energy.rule_weights` retains old rows `[1,2,3]`;
  `fact_output_decider.mlp.first.weight` removes old row `H+2R+20` (2416 at
  H512/R942). Both Adam moments take the identical row subsets, retaining IDs and
  clocks. The v9 donor already has selected-label inputs, so no rows are appended.
- **Fresh:** all five `KronHolaBidir` mixers, the shared circuit
  `transition_logits:[64,64]`, and shared group gate
  `gates.1.weight:[512,1024]` / `.bias:[1024]`. Fresh IDs are disjoint from all
  source IDs; Adam state is lazy zero/time0 until the first real gradient.
  No old mixer projection, memory, gate or moment is converted by shape alone.

The destination must be new and outside the immutable source. Every tensor must
be classified exactly once; missing or unexpected tensors are errors. Architecture-
invalid calibration and prior selection/quality scores are cleared. The migration
is deliberately **not function-preserving**, and does not promise unchanged F1.
See the [circuit reference](docs/references/joint_circuit.md) and
[implementation plan](PLAN.md#00-prepared-v10-kronlstm--hola-replacement--28-october-2026).

The **historical v7** import retained **101,079,201 parameters** and initialized **135,742**
across the three new modules, for **101,214,943 total**. In that historical migration,
existing Adam state, step 9,450 and 103,324,130 consumed tokens survived. Two real CUDA
production-path optimizer updates produced finite losses and gradients, including
nonzero gradients in each new module; both extraction modes passed grounding
checks. These are migration/runtime checks, not evidence of improved F1: the new
decision outputs still require joint training and native validation before use.
The original 54-document cohort completed in both modes with the migrated,
untrained v7 decision outputs. End-to-end counts were TP7/FP3/FN280 (F1 4.71%);
provided-entity counts were TP99/FP27/FN188 (F1 47.94%). These are pre-training
baselines, not evidence that the new decision outputs are ready to deploy.

**Historical v7 service record:** the old run was stopped at step 10,100 with its
checkpoint preserved. `dre-newv7-candidate-172c12ac.service` started from imported
best step 9,450, then converted its trained step 9,469 checkpoint to indefinite
training in the same output while preserving optimizer, loader and selection state.
That record used an 80 GB allocation limit, 27 GB reserve and 2 GB additional
margin. It is not a statement of the current v9 service identity or a v10 launch.

For subsequent training cutovers, use focused CUDA updates/extraction and a
representative high-memory document for startup proof. Full-cohort validation
measures model quality and should not become a redundant pre-training gate.

## Indefinite training

`train_indefinitely: true` removes the phase-2 token endpoint and per-source pass
limits. Silver and native sources keep cycling with the existing source/language
weights. Phase 1 remains finite. An entirely unusable input stream returns an
error rather than repeatedly scanning it forever.

To convert an existing trained run, keep its output and all training/data/validation
options unchanged, set `train_indefinitely` to `true`, and add
`indefinite_continuation` with `checkpoint` pointing to that output's current
`latest` bundle and a nonempty `reason`. Clear active `phase2_restart`,
`experiment_start` and `experiment_learning_rate_restart` requests, and set
`experiment_learning_rate_continue` to `false`. The conversion records their
previous values as history; it does not require a replacement token budget.

Conversion preserves weights, Adam state, steps, consumed tokens, pending data,
source cursors, RNG and same-cohort best-checkpoint selection. It captures the
current effective learning rate once and holds it constant, retaining the A5
initialized/imported parameter-group ratio. Ordinary resumes use the same
converted options and saved rate, not a fresh rate capture.

Periodic native validation and best-checkpoint saving continue. There is no
automatic F1 threshold, patience rule or epoch limit: the operator decides when
quality is sufficient and stops training. Memory protection, input errors and
manual stop remain effective. Metrics identify the indefinite policy and report
no planned endpoint; source pass counts are exposures, not a synchronized corpus
epoch.

The historical v7 candidate used this policy with captured imported-parameter
learning rate `8.22695164589204e-6` and a 10× initialized-group ratio. Its recorded
`TimeoutStopSec=infinity` allowed an operator stop to wait for the current update
and checkpoint. These values are history, not a v10 launch configuration.

## GPU allocation recovery

An allocation failure attributed to a training microbatch persists a smaller
physical document limit and exits the worker with status `70`. The supervisor
loads the last complete checkpoint in a fresh worker and applies that saved plan.
Failed GPU accumulators and deferred buffers are never reused. A single document
is excluded only after its own clean-process allocation failure.

Automatic replay requires durable recovery progress. An unchanged recovery plan
or fatal CUDA execution error stops with status `78`. An uninitialized-resource
failure without an attributed allocation refusal also stops rather than being
treated as an OOM. No model or optimizer checkpoint is serialized from a failed
GPU context.

## Fifteen-minute heartbeat

`scripts/training_heartbeat.ts` observes the training service without running the
model or changing it. It reports completed steps/tokens, checkpoint age, latest
validation F1, GPU activity and worker processes belonging to the service cgroup.
Zero utilization alone is not a failure. Missing progress alerts after 45 minutes;
scheduled validation is explicitly inferred and receives a 180-minute grace.
Neither alert stops or restarts training.

Run from the repository on the training host, with `RUN` pointing to the directory
containing `metrics.jsonl` and `latest/`:

```sh
bun scripts/training_heartbeat.ts --install --unit dre-newv7-candidate-172c12ac.service --run "$RUN" --output "$RUN/heartbeat"
systemctl --user daemon-reload
systemctl --user enable --now dre-training-heartbeat.timer
```

The timer starts with an immediate sample, then runs every 15 minutes. For an
immediate manual sample, use the same command with `--once` instead of `--install`.
`latest.json` contains current health; `heartbeat.jsonl` retains samples and
alerts. Alerts also appear in the heartbeat service journal. The observer reads
only new complete metrics records after its first sample, and never loads model,
optimizer or large resume contents.

### Active delivery to the assistant

The timer alone only records health; it does **not** notify an assistant. From the
assistant's machine, run `scripts/wait_training_alert.ts` as a session-owned
`bash` job with `async: true` and `timeout: 0`, using these command arguments
(`REPORT` is the remote observer's `latest.json`):

```sh
bun scripts/wait_training_alert.ts --host dgx-christos --report "$REPORT" --training-unit dre-newv7-candidate-172c12ac.service --refresh-unit dre-training-heartbeat.service --interval-seconds 900
```

Each check starts only the serialized observer oneshot and reads its fresh atomic
report. Healthy checks stay silent. Death, stalled progress, a broken observer,
SSH failure or stale/malformed report ends the job with a structured alert. The
native job manager delivers completion into the owning conversation, so the
assistant can investigate and act without another user message. Arm a new waiter
after handling each notice.

An inactive service produces a neutral stopped notice: inspect the user's intent
and journal before resuming it. Neither observer starts or stops the trainer.
Delivery requires the owning omp session to remain open; the independent remote
timer keeps logging if it closes, but cannot wake a closed session.


## Native validation

Production training sets its cohort size with the top-level `validation_per_shard` field in
`options.json` (default `8` per native shard). To use a smaller cohort, set it to a positive
integer such as `2` and supply a **new** `experiment_start` request with a separate copied
source checkpoint, a reason and the remaining token budget. An ordinary resume, an already
applied request, or `phase2_restart` alone cannot change this field. The restart records the
old/new values in `ScheduleChange.old_options.validation_per_shard` and
`ScheduleChange.new_options.validation_per_shard`, clears the old validation identity and
all cohort-dependent F1 selection state, and calculates the new identity at startup.
An existing `best/` from another cohort is not compared with the new results.
F1-bearing training, evaluation, best-checkpoint and completion records include
`native_validation_documents`, `validation_per_shard` and `validation_identity`; checked
diagnostic records separately include `checked_diagnostic_documents`. Compare F1 only
within the same cohort identity and native document count.

Documents can finish refinement after different numbers of calls. Cohort
per-round curves extend to the longest executed horizon and carry each finished
document's last TP/FP/FN snapshot forward; documents without readouts contribute
their final native counts. This preserves missed-gold FN without forcing extra
calls, zero-filling shorter curves or requiring equal lengths.

On the Spark, after reserving its sole GPU with the training owner:

```sh
target/release/eval_modes --bundle BUNDLE --documents 216 \
  --output REPORT.json --bootstrap 2000 --bootstrap-seed 20261016 --threads 4
```

For serial execution use `--threads 1`; it runs each document inline on the model's caller thread.
Production validation uses `DRE_VALIDATION_DOCUMENT_WORKERS` (default 4); set it explicitly to
`1` for the same caller-thread path without changing checkpoint options. Reports record the
actual worker count, execution path and measured wall time. This is an execution control, not
a correction to model scores or evidence that a backend concurrency fault is fixed.

Validation is the default; `--documents 1000` selects the larger fixed native-validation cohort.
Both modes report strict source-rated TP/FP/FN, precision, recall, F1, canonical-document bootstrap
95% intervals, decoded mention recall, relation-pair coverage, error partitions, source/language
slices and timing. Proposed-entity facts match gold through their selected raw
spans, not a learned group's alias union. Provided-entity facts instead use the
supplied native entity IDs. Both modes require valid selected-span/group grounding;
unknown/unmapped pairs are unscored rather than invented negatives.
The explicit frozen `--split test` action is not used for fitting or model selection.
Existing production checked sets use a separate, explicitly non-selection diagnostic route.
It uses the same worker control but never produces per-round gold curves or contributes to
native cohorts, calibration, fitting or champion selection. The native entry still rejects
non-validation split metadata; checked records are neither filtered nor relabelled as validation.

Validation can read actual cached call outputs without another encoder/denoiser pass.
Reports label the actual captured span/pair layout and global call index,
commitment provenance, zero-mass exclusions, learned decisions and forced-at-cap
completion. There is no inferred three-plus-seven split or automatic singleton
commitment in prepared v10. Throughput counts source tokens once and includes optional
downstream diagnostic readout work.

Use `compare_modes --control A.json --treatment B.json --output PAIRED.json` for CPU-only paired
document comparisons with matching evaluator, cohort and query-count rule. See the benchmark
documents for immutable historical measurements; results from an older output policy do not
describe the current heads.

## CPU checks and diagnostic tools

Development and test profiles keep filename/line-number debug information without full
type/variable debug data. Workspace code uses optimization level 1 and dependencies use
level 2; debug assertions and integer-overflow checks remain enabled. No manual
`CARGO_PROFILE_DEV_DEBUG` or `CARGO_PROFILE_TEST_DEBUG` settings are needed. The release
profile and production `prod_train`/`eval_modes` build settings are unchanged.
Stable Rust already uses bundled lld on local `x86_64-unknown-linux-gnu`; the separate
Spark aarch64 linker configuration is unchanged.

Root and `dre-relations` integration suites each use one `integration` binary. Former
target names are module filters, and exact test names include that module prefix:

```sh
cargo test --workspace --no-run
cargo test --lib a5_ -- --test-threads=1
cargo test -p diffusion-relation-extractor --test integration -- --test-threads=1
cargo test -p dre-relations --test integration -- --test-threads=1
cargo test --test integration production_data::
cargo test --test integration production_checkpoint::production_optimizer_and_atomic_bundles_resume_exactly -- --exact --test-threads=1
```

The former test source files and fixtures stay in place; `tests/integration/main.rs`
lists their modules explicitly. Crates with a single integration target keep it.
`.cargo/config.toml` keeps tests serial (`RUST_TEST_THREADS=1`) for process-global
environment/RNG behavior. CPU-default subprocess tests re-execute their exact
module-qualified name in the same merged binary.

Encoder configurations reject `max_tokens` above the shared attention rotary-table
length (4096). Training, calibration, and gradient replay require the tokenizer's
`<pad>` token; a missing token is an error rather than vocabulary ID zero.

Normal CPU tests use ndarray for backend-independent attention, encoder, KronLSTM + HOLA,
Lngram, oHC, wavelet and relation behavior. CUDA custom-op tests and CUDA oracle
twins are ignored with `Spark CUDA; requires DRE_TEST_GPU=1`; running them requires
both `--ignored` and `DRE_TEST_GPU=1`. `scripts/cuda_gates.sh` selects the ignored CUDA
tests separately from the ordinary CPU twins.

Native optimizer restore tests use isolated ndarray child processes: Burn 0.22 restores Adam
tensors on `Device::default()` and has no explicit restore-device argument. The helper sets
`BURN_DEVICE=ndarray` only for the child, leaving shell/other-test/device selection unchanged.
Suggested CPU import checks for Main, after all slices land:

```sh
CUBECL_ENVIRONMENT=local-import-cpu cargo test --lib production_import::
CUBECL_ENVIRONMENT=local-pair-freeze-cpu cargo test --lib pair_freeze_tests::
```

These commands use the default features, not CUDA, and are suggestions rather than results.
The supported replacement preparation is one extended explicit immutable live-ba30
v9→v10 import into a new output; it launches nothing. Ordinary resume never migrates architecture.

Training groups compatible formation-call windows and size-sorted pair rows within
each physical microbatch. Each group and the physical microbatch retain the limits
of `real + 128 * nonempty_rows` slots or `1.25 * real`.
Cached source banks keep original row order and use slice views for contiguous
groups; graph/source attention stays document-local. Losses preserve logical
document normalization and host RNG identity. Every document's retained-span age
uses its own formation call, not the slowest neighbor's call.
Fixed-bank head preparation is shared across executed pair calls. Training dropout
retains its Bernoulli law; grouping can change device-global dropout assignment,
so layout gradient oracles explicitly disable dropout and separately check seeded
active-dropout replay. The retained 1:1 gold/predicted bank mix is declared in v10
policy identity; no fixed seven-call chain or fixed form-bank round replaces learned actions.

```sh
CARGO_BUILD_JOBS=8 cargo test --lib exp004_a5_grouped_pair_rows_ -- --nocapture --test-threads=1
```

After each dependent refinement window has finished, auxiliary-head training packs
the actually executed span or fixed-bank pair calls into one compact row list
per head. It does **not** batch denoiser feedback calls. Boundary source projections
and fixed pair-chain preparation remain shared. Boundary union-event CE and binary
BCE/soft-F1 use document/round segment metadata, without separate neural loss graphs
or document-sized padded tensors. Each head still averages each document's **live**
rounds before summing documents; unknown/empty rounds never enter that denominator.
Fact unknowns and duplicate unknown pairs are removed before their neural forwards.
Fact inputs remain detached; duplicate query/source features and supervised boundary
source/query features retain gradients. Energy ranking keeps only the final pair
round's original proposal and source projection.
The cache regression backpropagates the actual ranking loss and compares energy/source
gradients and frozen pair/head isolation against the per-round reference; it does not
require the derived cache tensor to retain its own intermediate gradient.

This post-rollout packing does not redefine training dropout: it captures first/second
Bernoulli masks in the original per-round Fact→duplicate order and original execution
buckets, including padding. Span scoring likewise consumes the original known→prediction
mask sequence, although unused prediction-only neural scoring/decoding is omitted.
Captured real-row masks are then applied to the packed forwards; no new padding draws
are made. Training flags, p=0.1, model tensors, checkpoint identity and proposal-uniform
policy are unchanged. FP32 regrouping can change rounding, so gradient/value reference
checks use tolerances; discrete inverse-CDF identity near a tiny FP32 threshold is not
the distribution-correctness criterion.
Prediction-only boundary views fork deferred parameter state before disabling
gradients, preserving the original lazy initialization/draw position without freezing
the training parameters. An initially unsupervised call must not remove parameter
or source/query gradients from a later supervised call.

Focused integration-owner checks (suggested, not results):

```sh
cargo test -p dre-relations --lib a5_grouped_binary_ -- --nocapture --test-threads=1
cargo test -p dre-relations --lib a5_posthoc_dropout_ -- --nocapture --test-threads=1
cargo test -p dre-relations --lib a5_boundary_posthoc_ -- --nocapture --test-threads=1
cargo test -p dre-relations --lib a5_boundary_prediction_only_lazy_first_call_ -- --nocapture --test-threads=1
cargo test --lib a5_posthoc_ -- --nocapture --test-threads=1
cargo test --lib a5_grouped_boundary_ -- --nocapture --test-threads=1
```

`scripts/nan_repro.py run` requires stopped production for full-model replay.
Its small `regression` action instead requires an explicit GPU window and defaults
to a 2 GB allocation limit, without requiring the trainer to stop. It builds release
tests for the root package. `--source-root TREE` selects the source tree whose vendor
hashes are checked and recorded; `--target-dir` selects only build outputs.
Neither action should be run on a GPU without coordination with the training owner.
Multi-batch replay checks pending-failure identity on the first batch only; later
batches discard that failed batch's resume and physical-plan metadata.

Data downloaders remove files and partial downloads after size or checksum mismatch,
so a later invocation can download the pinned object again. Tokenizer corpus
diagnostics reserve Wikipedia documents by language partition and page ID, not page
ID alone. Query-distribution comparisons use the report's query floor and contain
computed measurements, not a fixed interpretation of an earlier experiment.
The tokenizer fragmentation report excludes an always-zero unknown-piece count:
unknown pieces are rejected during source validation.
Malformed relation-verdict entries are recorded in `verdict_audit.json` and prevent
checked-shard publication.

`pointer_cost` is a synthetic microbenchmark, not a full production training timer.
Its `training_round_seconds` uses an unpadded extraction-style pointer context;
production training uses `SourcePointerContext::new_padded` with byte classes.
Its optional `--source-model` parameter comparison reads the retired entity-pointer
and span-proposer architecture only; it does not describe current model totals.
