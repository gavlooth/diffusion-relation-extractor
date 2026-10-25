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
- `cargo run --release --features cuda --bin extract -- --bundle DIR [--entities MENTIONS.json] [--input FILE] [--report FILE] [--energy on|off]`:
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
  The recorded 15 October service launch is historical, not a v6 deployment. The Codpula
  cutover launches nothing; its verification, fresh import smoke and deployment await Main.

## Extraction and grounded outputs

Production A5 v6 encodes once and runs the query-independent mention head once. Calls **1–3**
jointly sample source endpoints using the K64 circuit with relation marginalized. Exact
absolute-dependence scores select endpointwise absorbing commitments (`δ < 0.05` nats);
if none qualifies one minimum commits, and the third-call cap commits all remaining endpoints.
Supplied/committed fields are hard-visible; deferred fields remain masked with no proposal leakage.
Each committed endpoint retains its legal UTF-8 byte argmax and actual writing round.
Incoherent complete roles do not become invented or repaired mentions.

After call 3, merge head proposals with complete coherent committed spans, link once, select
the existing maximum 32 predicted entities/document, and freeze the bank. Gold/provided banks
are not capped. Calls **4–10** use all ordered fixed-bank entity pairs with supplied endpoints.
Only R is active, so it commits immediately in call 4 and never revises; later calls remain for
recurrent deep supervision, evidence/output heads and current confidence. Genuine provided-entity
inference uses ten calls in one layout and commits R on its first call. The explicitly labelled
equal-eight-call diagnostic uses this same policy, not historical A3 remasking.

Proposal randomness is explicit and replayable by stable source/document, logical query,
global round and field, using `train.sampling_seed` at inference and persisted resume/update/
occurrence keys in training. Padding, packed rows, chunks and retries do not change proposal draws.
Proposals use exact circuit conditional inverse-CDF sampling, never sequential argmax.

The learned Fact head decides emission, duplicate links select representatives, and same-entity
links form groups. A sampled committed label may be rejected but not silently replaced.
Committed `NO_RELATION` stays no fact. Mandatory frozen ontology constraints remain on;
energy is optional but cannot disable those rules. Equal text alone does not link entities.
Every fact preserves selected exact raw byte spans and their membership in referenced groups.

`raw_score`, relation entropy/margin features, duplicate features, slot diagnostics and calibration
always use the **last-call circuit `P(R | exact selected endpoint tokens)`**, excluding R's own
commitment. The committed sampled label stays fixed even if that current distribution changes.
There is no writing-call raw posterior cache/override/fallback. `fact_probability` remains the
raw learned fact-correctness sigmoid; primary JSON stays `uncalibrated_fact_head` without a
fitted Fact-head confidence. Relation-temperature reports remain diagnostics, not changed labels.

Source bytes/token IDs stay immutable. Supplied endpoint token/byte choices stay exact, bypass
learned boundary generation/scoring, and retain their existing differentiable source pooling.
Impossible circuit evidence has zero mass: no fabricated one-hot/uniform posterior, commitment
or valid fact. Valid impossible supervised gold has infinite NLL, not zero loss; unknown/padded/
zero-weight supervision is excluded before gathers. Existing invalid/nonfinite handling remains.

All ten training calls optimize direct full/partial-event conditional joint NLL. Span matching
is fixed from the first call; known relation labels receive span-call gradients even though R is
inference-latent. Pair calls condition on supplied bank endpoints, not sampled R. Likelihood
evidence is supplied-only, deliberately distinct from commitment evidence. Neural potential
gradients of observed fields are masked before local normalization, while gates/tables remain
trainable. The joint component sums all calls with logical-batch **`/10D`** and within-document/
phase query/class weights. Policy `a5_uniform_round_joint_nll_v1` explicitly records equal-round
weighting as an adaptation, **not a continuous masking ELBO**.

Independent production relation/token CE, the old factorized correction, and all A3 learned
acceptance/replacement/keep/remask/exploration parameters/objectives are removed. Conditional
byte, evidence, mention (weight 0.2), circuit-marginal mention coverage, boundary/fact/duplicate/
linker/energy and phase-1 tasks retain their specified behavior. See the exact equations and
complete paper-deviation register in [joint_circuit.md](docs/references/joint_circuit.md), and
the [current A5 architecture/import](docs/references/a5_mentions_first.md).

Native production bundles require `learned_output_heads_v6`, model
`multilingual_diffusion_relation_extractor_exp004_a5_codpula`, posterior policy version 11,
K64/leaf c=8, threshold 0.05 and neural-potential temperature 1. Native v4/v5 loads are rejected.
The nongrown synthetic/baseline factory has a distinct `codpula_diagnostic` identity. It keeps
one full-source-query layout (up to five active fields, cap eight), or singleton R with supplied
endpoints. Its separately hashed layout is diagnostic, not production A5's three-plus-seven chain.

To import **without launching training**:

```sh
prod_train --import-v4 SOURCE_A4_STEP8700 NEW_OUTPUT_DIRECTORY
```

The destination must not exist and must be outside the immutable source. Both checksummed
`manifest.optimizer_steps` and `resume.next_step` must equal **8700**, with a recorded actual
phase-1 finish and no pending nonfinite record. The import-only A4 schema checks every original
tensor's name/shape/dtype/unique ID and Adam record, rather than loading A4 into the v6 module.
All source checksums, including discarded calibration, are verified.

Preserve compatible source parameter bytes/IDs/moments/counters and the original loader, token,
RNG/update and LR history, subject to the approved encoder remap. Remove decider/retained-marker
namespaces and states. Reinitialize the entire old circuit with fresh K64 IDs/lazy-zero Adam
states. Extend **only** the denoiser step embedding 8×512→10×512 (1,024 added weights), preserving
rows/ID/counter and appending row-7 copies with zero new moment rows. Keep approved A5 encoder/
mention initialization, training-only capacity inventory, bank curriculum and continuation LR.
The report separates retained, removed, reinitialized, extended and new-growth tensors and records
the source manifest checksum and policies. No superseded A5 weights/state/calibration are reused.
Earlier import routes precisely reject unsupported source architectures. Deployment/tests remain
pending until the integrating owner records actual results; historical run notes stay historical.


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
slices and timing. Each fact is matched to gold using its own selected byte spans, never the union of
its learned group's mentions. Unknown/unmapped pairs are unscored rather than invented negatives.
The explicit frozen `--split test` action is not used for fitting or model selection.
Existing production checked sets use a separate, explicitly non-selection diagnostic route.
It uses the same worker control but never produces per-round gold curves or contributes to
native cohorts, calibration, fitting or champion selection. The native entry still rejects
non-validation split metadata; checked records are neither filtered nor relabelled as validation.

Validation can read actual cached call outputs without another encoder/denoiser pass.
Reports must label the span/pair layout and global call index, endpointwise commitment/
provenance, zero-mass exclusions and current conditional confidence. A5 has three span and seven
pair calls, with immediate singleton relation commitment; these are not historical acceptance/
replacement/remask curves. Throughput counts source tokens once and includes optional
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

Normal CPU tests use ndarray for backend-independent attention, encoder, GDN-2,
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
The only supported historical production cutover is explicit A4 step-8700 to v6/K64 import.
Ordinary resume never migrates architecture or fills missing legacy fields.

A5 training groups size-sorted pair rows within each physical microbatch and runs
one shared seven-round chain per group. It minimizes group count, then padded
slot count; each group and the entire physical microbatch use at most
`real + 128 * nonempty_rows` slots or at most `1.25 * real`.
Cached source banks keep original row order and use slice views for contiguous groups;
graph/source attention remains document-local, and all losses and host RNG streams
retain their per-document normalization and draw order. Gold/provided banks remain
uncapped. Fixed pair-chain head preparation is shared across its seven rounds.
Training dropout remains active at p=0.1. Grouping changes device-global dropout
draw assignment, not the Bernoulli law; retries/resume replay the new layout from
the same step seed. The layout-equivalence CPU test uses dropout disabled and
compares three unequal pair rows, a packed multi-document row, round values/decisions,
exact host RNG, and FP32 source/model gradients.
A separate active-dropout test requires exact seeded batched replay.

```sh
CARGO_BUILD_JOBS=8 cargo test --lib exp004_a5_grouped_pair_rows_ -- --nocapture --test-threads=1
```

After each dependent refinement window has finished, auxiliary-head training packs
the three span rounds or seven fixed-bank pair rounds into one compact row list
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
