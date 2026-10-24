# diffusion-relation-extractor

Burn 0.22 implementation of the source-anchored multilingual diffusion relation extractor specified in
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
  Spark production started2026-10-15 at11:57UTC as `dre-prod-training.service`; do not start a second GPU process
  while it is active. Check it with `./scripts/remote.sh python3 scripts/prod_service.py status`.

## Extraction and grounded outputs

The default proposed mode refines length-scaled relation queries against the full source, not a
candidate entity shortlist. A learned joint scorer chooses a valid start/end pair or NONE from
65 options for each subject and object. In-piece UTF-8 byte offsets preserve exact raw boundaries.
Supplied boundaries and entity IDs remain observed and fixed in provided mode. Observed roles
skip candidate generation, learned byte prediction and boundary scoring: their downstream span
and byte probabilities are one, NONE probability and entropies zero (or NONE probability one
for an observed NONE). Their source-span pooling remains differentiable during training.

`RefinementDecider` runs eight real rounds on every query. It keeps an editable proposal separate
from a retained answer: acceptance/replacement chooses what to retain, while paired keep/remask
estimates choose whether hiding a field will improve the next proposal. Remasking hides retained
input without deleting its answer. Training explores alternative actions with independent 0.05
flips and learns only from the action taken; extraction is deterministic. Round eight still
accepts/replaces, but has no remasking action. There is no settled-slot freezing or early exit.
See [the refinement contract](docs/references/refinement.md).

The learned fact head's sigmoid decides whether to emit a fact. For an unretained relation,
a `NO_RELATION` posterior preference cannot independently discard a fact accepted by that head.
A retained positive label is fixed but may be rejected; retained `NO_RELATION` has no fact row.
Learned duplicate links form components whose highest-fact-probability representative survives; learned same-entity links form
proposed entity groups. Equal text or equal byte intervals do not themselves link or deduplicate
outputs. All valid boundary mentions remain in the entity inventory, including those belonging to
queries whose fact head declines to emit.
Final energy factors use compact document-local learned groups; group IDs from other source rows
or cached refinement rounds never become indices into that document's entity facts.

Mandatory frozen ontology rules are always enforced after learned grouping and duplicate selection.
They may choose another positive predicate only for an unretained label; a retained label may
be rejected but not silently changed. The configured limited search reports its hard-valid
priority fallback explicitly; it does not establish global infeasibility.
Energy can be switched on or off, but neither a CLI switch nor an external rule-file replacement can disable the bundled hard rules.

Energy reranking gives each source document its own stream initialized from `sampling_seed`.
That stream advances across candidates in query/label order, skipping forbidden retained labels.
Cached-round validation readouts therefore sample the same final candidates as single-document
extraction; earlier rounds and other documents cannot shift its draws.

Every relation carries its actual `subject_span` and `object_span` in raw bytes. Its entity-group
references are separate from those selected mentions; every group's `mentions` list preserves its
member intervals. Grounding checks UTF-8 boundaries and membership of each fact span in its
referenced group. `fact_probability` is the raw learned fact-correctness score; `raw_score` is the
selected predicate's relation probability (from its writing call when retained). No temperature is fitted to the output heads,
so primary JSON reports `calibration_status: "uncalibrated_fact_head"` and omits `confidence`.
Optional relation-temperature distributions are report diagnostics only.

`--report` includes query decisions, raw fact scores, selected boundary options, predicted duplicate
and entity links, group membership, hard repairs, actual six-field remask rates, exploration
flips, and four-field acceptance/replacement/retention counts across eight live calls. It observes
the same decisions as ordinary extraction. Runtime controls are `--energy on|off`; the retired `--guidance` and `--constraint-spec`
options are rejected.
Entries in `boundary_selected_options` are null for supplied roles and hold an actual 65-option
index only for learned roles; an observed span never gets a synthetic candidate index.
Probability-range failures are errors, never clamped scores. Learned-head errors identify the
head and first invalid value/index; invalid emitted relation scores identify the query and
predicate. Production validation captures the current model, Adam and loader state and stops
on the marked error instead of retrying inference or restarting past it.
Set `DRE_DEBUG_INVALID_FACT_INPUTS=1` to inspect the stored nine Fact feature groups at the
first invalid Fact output row. This debug-only path runs **after** the ordinary head has failed:
it reports group dimensions, nonfinite positions/values and query context without recomputing
feature producers or adding input-readback barriers to healthy inference.
It also records the actual token-probability rows and outside masks, host FP64 entropy
references, and fully-observed-role metadata; it does not replay the pointer producer.
Entropy selects zero mass before taking the log, without clamping positive probabilities.
Metadata-invalid token channels are selected to zero before arithmetic. Supplied pointer fields
have exact zero entropy from their observation flags, including partially observed roles;
unobserved fields use their actual terminal distributions and retain invalid values as errors.

If visible circuit evidence has zero probability mass, refinement and boundary candidate
normalization preserve the previous soft distribution rather than applying softmax to all `-inf`.
Chosen spans with zero circuit mass receive finite uniform relation features but no fact row,
so no arbitrary positive predicate can be emitted. `output_diagnostics.zero_mass_relation`
counts those omitted queries separately from retained `NO_RELATION` queries. Positive-mass
rows keep the same probability arithmetic.

Fully supplied pair-round endpoints reuse their differentiable point/byte query inputs across
the chain. Their remask factors use the supplied one-hot values and fixed summaries directly;
the dependency readout reuses the conditional relation probabilities. The path is selected
from host observations, retains raw token logits for circuit normalization, and preserves
zero-mass and padded-query handling without changing dropout draws or precision.

Debug builds check host-built gather/scatter indices against the physical source axis and GPU
`i32` range before upload, and verify cached-round batch/query padding metadata before stacking.
These checks do not introduce GPU index-value readbacks.

Native bundles require `learned_output_heads_v3`. To import a verified v2 bundle without training:

```sh
prod_train --import-v2 SOURCE_BUNDLE NEW_OUTPUT_DIRECTORY
```

The destination must be new and outside the source bundle. The importer writes `latest/` and
`refinement_import.json`, preserves compatible weights, Adam state, loader position and the token/LR
schedule, and initializes only the replacement decider and retained-context markers. It does not
restart a service or rewarm the learning rate. A pending v2 non-finite-gradient record moves into
`refinement_import.json` instead of the v3 resume state: the loader is unchanged, so the first v3
update recomputes that same batch with its own attempt and single retry. Cumulative counters are kept.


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

Validation also reports strict proposed F1 after each of the eight refinement rounds. The four
output heads read cached executed rounds in one batch; they never feed back into refinement or
trigger another encoder/denoiser pass. When the whole episode stops early, later curve points
reuse its final lightweight readout. Throughput counts source tokens once and includes this
validation-only readout time. Per-field remask rates divide actual visibility resets by active,
real, unobserved fields before that round; a round with no eligible execution has a null rate,
not zero. Mean settled round excludes censored slots, which are reported separately.

Use `compare_modes --control A.json --treatment B.json --output PAIRED.json` for CPU-only paired
document comparisons with matching evaluator, cohort and query-count rule. See the benchmark
documents for immutable historical measurements; results from an older output policy do not
describe the current heads.

## CPU checks and diagnostic tools

Encoder configurations reject `max_tokens` above the shared attention rotary-table
length (4096). Training, calibration, and gradient replay require the tokenizer's
`<pad>` token; a missing token is an error rather than vocabulary ID zero.

Normal CPU tests use ndarray for backend-independent attention, encoder, GDN-2,
Lngram, oHC, wavelet and relation behavior. CUDA custom-op tests and CUDA oracle
twins are ignored with `Spark CUDA; requires DRE_TEST_GPU=1`; running them requires
both `--ignored` and `DRE_TEST_GPU=1`. `scripts/cuda_gates.sh` selects the ignored CUDA
tests separately from the ordinary CPU twins.

Six native optimizer restore tests run their bodies in isolated ndarray child
processes: Burn 0.22 restores Adam tensors on `Device::default()` and has no explicit
restore-device argument. The helper sets `BURN_DEVICE=ndarray` only for the child,
leaving the calling shell, other tests, and `cargo run` device selection unchanged.
No environment variable is needed:

```sh
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
  CUBECL_ENVIRONMENT=local-import-cpu cargo test --lib production_import::
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
  CUBECL_ENVIRONMENT=local-pair-freeze-cpu cargo test --lib pair_freeze_tests::
```

These commands use the default feature set, not `--features cuda`; they do not run
the CUDA-only import regression. Existing explicit bundle imports remain supported
for immutable older source bundles. Their step and schema checks are intentional;
ordinary resume does not perform a migration.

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
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=8 \
  cargo test --lib exp004_a5_grouped_pair_rows_ -- --nocapture --test-threads=1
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
