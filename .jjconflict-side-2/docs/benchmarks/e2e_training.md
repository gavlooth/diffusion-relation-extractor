# End-to-end training experiments

> **Historical experiment and amendment record.** All pre-v6 controller/policy descriptions below belong to the dated runs. Current native A5 objective/import requirements are in [`../references/joint_circuit.md`](../references/joint_circuit.md); this page does not describe a supported alternative native architecture.

> **Historical record (pre-EXP-004).** The commands, options and runs below (proposer arms, span loss weights,
> 64/96 caps, bank-aware adaptation, masked-pointer episodes, the self-conditioning fraction ramp and resume
> format 4) describe the EXP-002 and EXP-003 work before EXP-004 (user approved, 18 October 2026). The current
> trainer does not accept those options: production options carry `source_queries {minimum: 64,
> density_numerator: 10, density_denominator: 29}`, `encoder_learning_rate: 1e-5` and
> `mention_boundary_loss_weight: 1`, and the strict resume format5 plus native architecture policy
> `learned_output_heads_v3`. A format-4 state is read only by the explicit immutable5250 experiment import.
> The20 October amendment retains all four output heads and adds retained-answer refinement with outcome-trained
> remasking over eight live calls. The existing production run is unchanged; see `PLAN.md` §3 EXP-004-A3
> and `docs/SPEC.md` §6.2.1–§6.2.3/§8.1; measured numbers below remain results of the earlier runs.

The production run is not an experiment workspace. Never modify `runs/prod/latest`, `best`, or preserved bundles. Copy the verified source bundle into a separate source directory under `runs/exp/` before starting an arm.

## Explicit objective boundary

`prod_train --config OPTIONS.json` accepts `experiment_start` in place of `phase2_restart`. Its fields are the same recorded boundary description: `checkpoint`, nonempty `reason`, positive `remaining_tokens`, and optional `trial_steps` for fixed-step trials. The two requests are mutually exclusive. Experiment output belongs under `runs/exp/`; an explicitly approved production cutover may instead use a named direct child such as `runs/prod/e2e-20261017`. The historical production root, `latest`, `best`, `preserved-*`, parent traversal and symlink escapes are rejected. Output must remain separate from the copied source bundle's parent. An identical recorded request resumes the run's own `latest`; changing the request loads its explicitly selected source again.

The experiment path loads and checksum-verifies the complete source bundle, preserves weights, Adam moments, loader positions/pending documents, RNG seed/step, phase-1 history and the current learning rate, then records old/new options in `resume.json` and `metrics.jsonl`. It permits changing `span_loss_weight` and `span_balance_exhaustive`; ordinary resume and the production `phase2_restart` still reject changed objectives. It also permits changing the experiment's deployment selection mode and resets the old selection champion. Other feature training, precision, optimizer, corpus and validation identity checks remain strict. No source checkpoint JSON is edited.

An approved production continuation may additionally set
`experiment_learning_rate_restart: {"peak_learning_rate":0.0002,"warmup_tokens":369277}`.
It requires `experiment_start`, a finite peak not below the optimizer floor, and a
positive warmup shorter than the remaining budget. Adam moments are retained. A typed
schedule records the source current LR and consumed-token origin, warms linearly to the
peak, then cosine-decays to the existing absolute floor over the recorded token budget.
Old schedules and ordinary resumes retain their original LR policy.

## Proposer arms

Use matched copied sources, token budget, seed, batching and schedule:

| Arm | `span_loss_weight` | `span_balance_exhaustive` |
|---|---:|---|
| Frozen control | 1 | false |
| Weight only | 2 | false |
| Balance only | 1 | true |

The balance flag is saved in the model configuration as `span_proposer.balance_exhaustive` (absent in legacy bundles means false). In exhaustive Re-DocRED documents only, each boundary's positive and negative classes receive half the document loss mass when both classes exist. If one class is absent, the present class retains all document mass. Partial inventories keep their existing positive-only supervision; unknown boundaries never become negatives. Start/end classes are normalized independently; logical-document weighting and packed-padding masks are unchanged. The weight arm does not enable balancing.

Predeclare proposed-entities F1 as the deployment primary, report provided and masked-pointer modes separately, and use the evaluator's complete fixed cohort and relation-pair availability diagnostics. Disable in-loop evaluation only in an explicitly marked `trial` with `throughput_only`; evaluate its final complete bundle with `eval_modes`. A roughly 2M-token arm at the existing 32,768-token logical batch ceiling is approximately 62 optimizer steps; record actual delivered tokens and compare logical batch hashes across arms rather than assuming exact equality from the ceiling.

## Sequencing and resource rules

Wait for the baseline evaluator's missed-entity / conditional-pointer / conditional-relation breakdown before launching training. Run the single arm targeting the largest measured error first. Bank-aware adaptation and phase-3 full fine-tuning are conditional follow-on experiments, not changes to this frozen-objective experiment. Cap 96 is an inference-only comparison after selecting the training configuration.

Only one Spark GPU process may run at once. Use a fresh `CUBECL_ENVIRONMENT`, FP32, `CARGO_BUILD_JOBS=12`, and a guarded user systemd scope with `MemoryHigh=74G`, `MemoryMax=80G`, and `MemorySwapMax=0`. Synchronize source using `scripts/remote.sh`, which excludes `runs/`.

## Regression commands

CPU-only coverage (no GPU initialization):

- `cargo test --release -p dre-relations --lib span_proposer::tests`
- `cargo test --release --lib experiment_request_selection_is_separate_and_exclusive_cpu`
- `cargo test --release --test integration production_data::exp004_phase2_reschedule_preserves_history_and_resets_same_mode_champion`

The existing GPU `packed_span_loss_equivalence` test exercises the unchanged unbalanced objective and its adjoints. Run it only in an exclusive guarded Spark scope when GPU verification is assigned.

## Recorded first-stage design

The source is the complete copied bundle `runs/exp/e2e-baseline-2428/bundle`, step 2428,
model SHA-256 `4f58f891f0c98e2a2941823e02e42bfd8f6c44a75c59eb3de453c04fa0f34f5a`.
The source has 46,647,043 consumed tokens and validation identity
`33fa94ef6c0eb9b5324564444bbe81dbf0cd5b20e9b464d29d27bf641c6c328f`.
Recorded configurations are `runs/exp/e2e-a-{weight2,control,balance}-2428/options.json`;
`runs/exp/e2e-a-design-2428.json` records the source optimizer/resume hashes and config hashes.
Prepared configurations do not imply their arms have run.

The fixed native-216 baseline gives proposed TP/FP/FN **44/74/1365**, F1 **0.05763**,
span recall **829/3299 (25.13%)**, and positive relation-pair coverage **289/1340 (21.57%)**.
Its proposed-mode FN buckets are **1070 missing endpoints / 295 wrong relations**. Of 2470
missing mentions, **1269** have no overlapping proposal, **1029** have boundary overlap,
**121** have an endpoint inside a canonical token piece, and **51** have the same text
at an unannotated occurrence. Edge punctuation/quote/article normalization adds only 19 matched
mentions and one TP; optimistic IoU matching raises span recall to 41.92% but still leaves most
mentions unavailable. This meets the orchestrator's gate for starting the proposer experiment,
rather than attributing the failure mainly to punctuation grounding. The matched weight-1
control is required from the same copied source, data order, RNG and token budget, so any
change can be compared against additional training alone. Later training arms remain conditional.

CPU verification observed: proposer host selector/config/balance suite **13 passed**;
packed tensor target/mask regression **1 passed** on the configured CPU ndarray backend;
experiment request/source/destination regression **1 passed**; loader/history/selection
experiment-boundary regression **1 passed**. The CUDA `prod_train` release build passed.
These are not GPU training or extraction-quality results.

## EXP-002: approved per-span scorer

`PLAN.md` records the user-approved §15.3 declaration (`APPROVED_BY_USER`). Spec §6.4
already describes pointer scoring against per-span `H_span`; it does not by itself prescribe
this proposer MLP. EXP-002 is the explicit approval for this separate head.

Enable `joint_span_scorer: {"width_features":16,"hidden":128,"hidden_layers":1,"dropout":0.1,"chunk_size":1024}` at
`experiment_start`. The verified legacy source is loaded first. Without an external head,
only the added module is initialized under a deterministic seed. To attach the selected
trained artifact, set `joint_span_warm_start: {"checkpoint":".../head.bpk","sha256":"..."}`.
Its checksum and complete parameter inventory must match; training gradients and configured
dropout are restored from the study's validation snapshot. Source weights/Adam moments,
loader state and step-indexed RNG are preserved; new head Adam moments start fresh.
The configuration is saved as `span_proposer.joint`; absent/`null` means the legacy model.
An identical request resumes its own checkpoint without reattaching the historical artifact.
External attachment cannot silently replace an already trained joint head.

Every canonical source span of at most 32 tokens is enumerated using exactly the existing
Unicode fallback/NFC grouping and whitespace grounding. Its representation concatenates
the start token, final token, mean interior, learned width16, boundary start/end logits,
raw length-prior value (zero if absent), token-edge start/end whitespace/other character
flags, approximate sentence crossing, and log1p(other canonical candidate overlaps).
The last six scalars describe token raw covers before canonical edge trimming; none is a
hard filter. Default width128/one ReLU hidden layer adds **200,577 parameters** at source
width512; the size study compares128/256/512 with one/two hidden layers and dropout0.1.
Prefix sums provide interior means; only 1,024 spans at a time are gathered/projected, with
no dense `[tokens,length,hidden]` activation. Sigmoid of the resulting joint logit is both
the ranking score and public mention confidence. Retention is top 64 after the configured
confidence threshold, without NMS or a second length-prior rerank. The prior is a learned
input in the joint head, and the old length-prior selector remains the disabled-head control.

The start/end auxiliary loss remains unchanged at span weight **1**. The added joint BCE
uses all observed positive mentions from every source, deduplicated by their source-token
representation. Positives beyond inference's length limit still receive training targets,
using the final width bin. Only Re-DocRED contributes non-gold candidate negatives: all
canonical candidates, including boundary near-misses, sub-spans and cross-mention spans.
Each document's positive and negative classes split its joint loss mass equally when
both exist; otherwise the present class retains the document mass. Unknown spans in other
sources are never negative targets or scored merely to manufacture a negative loss. Synthetic
training, if enabled with this head, likewise adds only known joint positives. Logical-document
normalization and padding masks are unchanged. Per-step `joint_span_training` records expose
the added head's loss contribution separately from the boundary auxiliary for learning-curve
assessment; these records do not add a second head forward pass.

The completed head-only study selected128x1 (200577 parameters); larger/deeper heads all
reduced selection784 recall. A same-policy cached native216 screen checked both models at
threshold0 and both at0.05. In both cases, learned recall was873/3299 and pair coverage367/1340,
versus legacy829/3299 and289/1340, with13824 retained spans each. No threshold was fitted.
The earlier unexecuted feasibility/cold-head configurations are not quality results.

The completed matched arms are
`runs/exp/exp002-matched-warm128-{joint,control}-2428/options.json`. Both restore copied2428,
use8192-token logical batches, a2M-token ceiling, span weight1, frozen encoder/pair features,
cap64 and **`proposal_min_confidence: 0`** (cap alone selects spans). Only the joint arm
attaches the selected study-trained head. Both use4096 padded slots and one-minute checkpointing
to bound memory/replay cost, the same frozen trainer/evaluator executables, and the same recovery
constraints. Joint runs first; its final journal is copied to control before that arm starts.
`runs/exp/exp002-matched-warm128-design.json` records hashes and head-pretraining provenance.
The go/no-go is strict proposed-mode F1 difference with paired document bootstrap, not bank coverage.

### Completed matched continuation

Both arms reached step2673 after **245 updates /1,977,934 added tokens**. Ordered committed
batch identities, token counts and physical shapes match exactly, with zero new recovery
splits or skipped documents. The common journal hash is
`844cc77af758158568928b45956edac161df62da149b6929bf4a210fc0b218a8`;
the batch-sequence hash is
`b911ad11e0c757a72dce18479c43f6f1d9337c919068ee0ba41b8d09ea950c94`.
The frozen trainer SHA256 is
`6239343b90bc1ae56c3dad930135f4829efa139df0c28a547b6b862c709c8408`;
the common evaluator SHA256 is
`e7ec2cfa3d5df92e299ba972343465a59070199408d9644ae8e3e9528b867534`.
The trained control model is `016bb13c2513db90e0cd7ccf368a3cf6d5eb7a2b945be9ff9649f18695be3e1a`;
the joint model is `93fb231533b57a9989e5ede62a6ebbce1c13b36b4b972d2550b45cfe7c88c69c`.

| Arm / native216 mode | TP / FP / FN | Strict F1 | Exact span recall | Positive pair coverage | Inference tok/s | Mode GPU h |
|---|---:|---:|---:|---:|---:|---:|
| Control / provided | 472 /686 /937 | .367744 | 1 | 1 | 217.0 | .0587 |
| Joint / provided | 472 /686 /937 | .367744 | 1 | 1 | 184.5 | .0691 |
| Control / proposed | 56 /68 /1353 | .073059 | 811/3299 = .245832 | 292/1340 = .217910 | 275.2 | .0463 |
| Joint / proposed | 77 /125 /1332 | .095593 | 835/3299 = .253107 | 314/1340 = .234328 | 224.3 | .0568 |
| Control / masked pointer | 47 /179 /1362 | .057492 | .245832 | .217910 | 190.1 | .0670 |
| Joint / masked pointer | 66 /264 /1343 | .075906 | .253107 | .234328 | 243.1 | .0524 |
| Control / gold-bank masked | 359 /609 /1050 | .302061 | 1 | 1 | 434.9 | .0293 |
| Joint / gold-bank masked | 363 /621 /1046 | .303385 | 1 | 1 | 405.8 | .0314 |

**Promotion gate: NO_GO.** Strict proposed F1 improves by **+.02253344**, but its paired
95% interval is **[-.00762937,+.05563142]**, so this experiment does not demonstrate a gain.
This is not evidence of equivalence. E2EEval's CPU artifact
`runs/exp/exp002-matched-warm128-referee/paired-proposed.json` uses2,000 paired resamples,
seed20261016, and213 canonical-document clusters preserving all216 exposures. Marginal
interval overlap is not the test. The full counts, latency, intervals and training identity
evidence are retained in the two reports and updated experiment design.

Joint adds21 TP and57 rated FP. Its available-endpoint wrong-relation FN are287 versus285
for control; missing-endpoint FN improve1068→1045. The head-only bank screen's873 mentions /
367 pairs fall to835 /314 after continuation; a falling training loss is not validation
improvement. The mean logged joint loss contribution falls from.024113 in the first25
updates to.012727 in the final25, so it was still learning at the end of the budget.
Head-only cached pretraining remains cheap, but this result does not justify simply
extending the joint objective unchanged.

Training reservation: control2,856.47s / .79346 GPU h at692.44 wall tok/s; joint3,170.67s /
.88074 GPU h at623.82 wall tok/s. Four-mode evaluation report wall times are729.931s and
759.765s respectively; the pair totals approximately **2.088 GPU-reservation hours**
including its enclosing evaluation scope overhead. This excludes the earlier head study
(approximately.698 process-wall GPU h), same-policy check (.006884h), old interrupted
weight arm, CPU builds and coordination.

The source-rated proposed outputs include799,724 unscored positive slots for control and
804,744 for joint. These are unknown, not fabricated false positives, but they preclude
treating rated precision as production precision. Absolute proposed F1 at cap64 remains below.1.
**Do not restart a full production run from either continuation as a demonstrated
scorer improvement.** E2EEval subsequently completed the inference-only cap96 comparison
below; bank-aware and phase3 GPU arms remain conditional, not completed results.
At the measured joint speed, another2M frozen-feature tokens would cost approximately.89h
before evaluation; **[INFERENCE]**100M tokens would take approximately44.5 training hours
if throughput stayed unchanged. Neither estimate establishes bank-adaptation or phase3
throughput, memory feasibility, or expected quality.

The earlier weight2 run was interrupted by oversized-batch memory refusals and was
deprioritized for this head study; its prepared weight1/balance controls are not completed
experiments. No weight-loss comparison or phase3 result is claimed. The scorer arm stays
at span weight1 and must not be presented as evidence for weight2.

### Completed inference-only cap96 comparison

E2EEval replayed the joint checkpoint with the same frozen evaluator, fixed native216
cohort and threshold-off policy, changing only the inference cap. No retraining occurred.

| Joint inference cap | TP / FP / FN | F1 | Span recall | Pair coverage | Extraction tok/s | Observed-pass wall GPU h |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 77 /125 /1332 | .095593 | 835/3299 = .253107 | 314/1340 = .234328 | 117.80 | .1115 |
| 96 | 99 /155 /1310 | .119062 | 1028/3299 = .311610 | 391/1340 = .291791 | 53.95 | .2427 |

Cap96 minus cap64 F1 is **+.02346914**, paired95% CI **[+.01280918,+.03581639]**.
This is a demonstrated quality gain for this checkpoint, at **2.183× extraction time**.
These single-stream observation timings include attribution capture and are not directly
comparable to the earlier four-thread standard evaluation throughput. Unknown positive
slots rise804,744→1,815,523; unknowns remain unscored rather than negative labels.

Spark artifact: `runs/exp/attribution/exp002-warm128-joint/cap-comparison.json`.
The experiment design records its hashes, counts, paired interval and latency.
Cap96 is preferred over64 for further quality diagnosis on this checkpoint if that
latency cost is acceptable; it does not establish superiority over a cap96 legacy control,
nor reverse the scorer-versus-control NO_GO. Do not silently change EXP-003 training:
its declared cap64 has4032 ordered slots, whereas96 has9120, exceeding the current4096
execution budget. Any training-cap change needs its own explicit matched design and
guarded memory/throughput pilot.

Scorer CPU regressions cover exact balanced target masks, exhaustive hard negatives,
all-source positives beyond candidate length, a numeric endpoint/interior mean oracle,
joint sigmoid ranking despite a conflicting legacy prior, Unicode/whitespace grounding,
finite nonzero adjoints for width/projection/output, loading the pre-scorer parameter
inventory, and complete scorer parameter roundtrip. Use
`cargo test --release -p dre-relations --lib joint_tests`.

The final size study is owned by `span_head_study`: cache continued training exposures from
the copied2428 loader, with all gold covering-token positives retained. Selection uses
the disjoint784 documents in native1000-minus-native216; native216 is reserved for the
chosen size and reference only. Report unique/exposure counts, each size's train/selection
recall and pair coverage, head loss trend, parameter counts, and GPU-hours before selecting
the production-arm size. Six-size parameter counts are200577/217089/400641/466433/800769/1063425
for128x1/128x2/256x1/256x2/512x1/512x2. These counts were checked by CPU regression.

## EXP-003: bank-aware frozen-feature adaptation

Set `bank_aware_adaptation: true` only in a recorded `experiment_start` from the selected
joint-scorer checkpoint. This requires cap64, positive proposer loss, unrolled masked-pointer
training and frozen encoder/pair encoder. The disabled option retains the original batch,
target and objective path; absence in older options deserializes to false.

Each source document deterministically selects a gold or proposed episode (approximately
half each, stable across physical packing). Both use all ordered non-self bank pairs as
graph context. Proposed spans match gold entities only through exact raw start/end equality
against every valid mention alternative; covering-token equality and repeated-string guesses
do not establish identity. Mention aliases become uniform pointer alternatives. A source
pair needs two distinct represented bank entries to count as covered.

`TargetEligibility` records independent relation, evidence, subject and object masks.
Partial sources supervise only their released rated pairs. Re-DocRED supervises all known
gold-entity pairs; unmatched proposal distractors and unrated same-entity aliases remain
unsupervised context, even there. An unknown alias cannot manufacture a negative. Missing
gold endpoints are unavailable, never a pointer NONE label; absent alternatives have zero
field weight and no target probability. Evidence has loss only when explicitly annotated.
Original source examples remain intact for proposer supervision.
The default is deliberately conservative: unrated or unmapped pairs have zero loss on
every field, even if one/both individual entities match annotations. Entity identity alone
does not establish that pair as a supervised relation slot. Partial pointer supervision on
such nodes is a separate future option only if evaluation demonstrates pointer starvation.

For each bank graph, relation/evidence losses average the existing observed-endpoint
deployment path and masked-pointer path equally. Masked-pointer numerator contributions
receive the same episode factor. Effective-batch eligible relation/evidence/pointer masses
are computed before backward, preserving normalization across physical microbatches.
Frozen source readouts are encoded once and retained until that physical graph is trained;
all-ordered slot tensors upload only then. This is not an extra encoder rollout.

Energy corruption remains relation-only and selects eligible relation fields only.
Unknown neighbors in positive/corrupt energy graphs receive detached model posterior
context, not default gold NO_RELATION. Evidence/pointer fields are not fabricated by
relation corruption. `None` eligibility keeps the original energy path.

Per-step `bank_training` records expose gold/proposed document counts, unavailable entity
targets, covered/total positive pairs, eligible masses and preparation time. Gradient
component replay uses the same bank construction and normalization as live training.

### Predeclared matched GPU design

The EXP-003 declaration in `PLAN.md` is **proposed, user approved the plan direction**;
the earlier `APPROVED_BY_USER` label lacked a separately recorded explicit decision.
The current assignment requests this matched experiment, not production training.
Before either arm runs, the primary gate is strict proposed-mode F1 at **cap64**:
treatment-minus-control paired canonical-document-bootstrap95% lower bound **>0**,
with2,000 resamples/seed20261016 on fixed native216. Direct positive pair coverage and
its paired interval are required, with a nonnegative point difference for GO. Native216
is used only for the final matched referee, not LR/cap/threshold/head selection.

Both arms load an immutable copy of joint warm128 step2673, model
`93fb231533b57a9989e5ede62a6ebbce1c13b36b4b972d2550b45cfe7c88c69c`,
including source Adam moments, loader/pending documents, RNG and the empty recovery
journal. Each runs245 updates (approximately2M tokens), with8,192-token logical
batches,16,384 padded tokens,4,096 padded slots, cap64 and threshold0. The treatment
sets `bank_aware_adaptation: true`; control preserves the original frozen-feature
objective. Physical graph shapes can differ because all-ordered bank graphs are the
experiment, but limits and ordered logical input batches must match. Treatment runs
first, and its final recovery journal is copied to control before control starts.

Both schedules preserve the source starting LR and Adam moments, linearly warm over
**20,000 actual tokens** to**2e-4**, then cosine-decay over the2M-token budget to the
existing absolute floor. This is an explicit identical token LR restart, not an
unrecorded attempt to continue at the source arm's exhausted cosine floor. Both are
marked `trial`/`throughput_only` to avoid fitting or selecting on in-loop referee
results; each final complete checkpoint is evaluated once by the same frozen evaluator.

Spark artifacts: `runs/exp/exp003-bank-aware-2673/{design.json,bank/options.json,control/options.json}`.
Frozen executable SHA256:

- Trainer: `d8d48d74d77cfc401dbd5e069b15ab156fbbb8ae5a01d7b81ba0234fcc5842a2`
- Evaluator: `558ac945b9b79fb4bfb4158cd525b4f7c51d57f073f0a9fbc1dc28bdc15f7529`
- Paired CPU comparison: `9c28f6665abb9f95a7d7fb8ba49e9663eaa80972481ae9554d3ee42c682e87f9`

All GPU commands run sequentially after the decision-head owner's explicit release,
with fresh CubeCL files, timeouts and the74G/80G/no-swap systemd scope. Production
bundles remain untouched.

### Cost diagnosis and predeclared feasibility amendment

The orchestrator stopped the original245-update attempt before **any quality evaluation**.
The first seven observed updates took129.98–687.77s for8,092–8,161 tokens. Their
graphs contained55,700–358,508 real slots and13.34M–88.79M graph edges across23–194
physical microbatches. The recovery journal remained empty: no allocation refusals,
new splits or document exclusions explain this slowdown. Frozen-source preparation,
including proposal inference, took5.21–53.10s; periodic snapshots added3.20–6.38s.
Consequently the dominant remaining cost is the all-ordered graph's denoising/loss
work, **not** an extra proposer forward or the checkpoint alone.

The planner unnecessarily treated every gold episode as64 entities, isolating even
two-entity gold documents into separate encoder calls. It now uses the same stable
episode selector as preparation: exact known gold-bank size for gold episodes, cap64
for proposed episodes. No graph node, relation target or unknown-context input is removed.
`checkpoint_steps: 25` replaces the elapsed-minute trigger for these experiments;
legacy options omit it and retain their original minute policy. Final and stop snapshots
remain unconditional. Targeted CPU planner and checkpoint-policy regressions passed
**1+1 tests**, with `RUST_TEST_THREADS=1`. A first exact-name test filter selected zero
tests; the corrected filters executed these two regressions.

Before looking at quality, the amended pair is predeclared at
`runs/exp/exp003-bank-aware-2673/pilot60/`: **60 updates each**, both freshly restoring
immutable joint step2673 rather than continuing the interrupted treatment. The shared
schedule now has491,520 remaining tokens, the same20,000-token warmup/2e-4 peak and
existing floor. All other logical-input, recovery, cap64, physical-limit and referee
requirements remain unchanged. The smaller pair is a feasibility/quality screen,
not a completed2M-token adaptation result. Measured cost per token must accompany its
paired F1/coverage decision; a demonstrated quality gain alone does not establish an
acceptable production cost.

### Final serial-episode attempt and stop rule

The first60-update attempt completed12 updates /96,811 tokens in2,645.70 logged
training seconds (36.59 tok/s), then failed during backward on update13 with a
2,057,306,112-byte device allocation refusal. Its new irreducible-document exclusion
is **not adopted**. No quality result was produced, and the25-update cadence left
the durable checkpoint at2673. Relative to the earlier roughly570 tok/s control
measurement, this is approximately15.6× seconds/token; that comparison is descriptive,
not the final same-start matched cost test.

The original bank objective retained both masked and observed endpoint autograd graphs
until a single backward. The final implementation runs masked backward and synchronizes
accumulated buffers before constructing observed forward/backward. It preserves the
half relation/evidence episode weights and half masked-pointer factor, counts proposer
and energy once, reuses detached encoder readouts, and applies one optimizer update
after both contributions. Projected pair/source caches are reconstructed per episode;
the full unknown-context graph and all supervision denominators remain unchanged.
Gradient diagnosis/replay uses the same serial episode sequence. A targeted CPU test
compares serial `GradientsAccumulator` weight/bias gradients with one combined loss,
using shared differentiable heads, field-specific zero masks, unequal denominators and
once-only auxiliary terms; it passed. This is a CPU accumulation-equivalence check,
not a CUDA full-denoiser gradient measurement.

The orchestrator allows **one final fresh60-update attempt**, recorded before any
quality evaluation at `runs/exp/exp003-bank-aware-2673/pilot60-serial/`, from immutable
step2673 with the unchanged ordered data and empty source journal. **Stop permanently
for this form if it OOMs again, or if observed training wall seconds/token are more
than5× the matched60-update control.** Record `INFEASIBLE_IN_THIS_FORM` / **NO_GO**;
do not exclude documents, replay the failed attempt or make another memory/cost change.
Only a pair passing this feasibility screen proceeds to its once-only native216 referee.

### Final result: NO_GO — infeasible in this form

The last allowed serial-episode attempt **OOMed again**, triggering the predeclared
stop rule. It completed13 optimizer updates in memory (through2686), consuming104,806
tokens, then failed during backward on the14th attempted update at2686. The refusal
was again **2,057,306,112 bytes**. No25-update snapshot had occurred, so its durable
`latest` remains the copied2673 boundary. The newly recorded exclusion
`7f6993ff92aa04713959d4aca185fedc32ce5963dff6719e7079bfef77a6ce39`
was **not used**; there was no replay, additional attempt, control run or quality
evaluation. Unknown examples were not removed to make the run finish.

| Final attempt measure | Observed value |
|---|---:|
| Completed in-memory updates / added tokens | 13 /104,806 |
| Logged optimizer-update time | 2,957.598s |
| Logged update throughput / seconds per token | 35.436 tok/s /0.028220s |
| Guarded training wall / GPU-reservation hours | 2,984.429s /0.829008h |
| Wall throughput / seconds per token | 35.118 tok/s /0.028476s |
| Completed-update time range | 90.960–588.177s |
| Last observed CUDA reserved / live allocator snapshot | 78,280,801,280 /58,788,991,008 bytes |
| Process RSS high-water / minimum system available | 2,719,961,088 /38,100,652,032 bytes |

CUDA reserved memory increased across these updates, reaching the reported78.28GB
snapshot before the refusal. This observation does not identify a particular retained
tensor as a leak, and the live/reserved snapshots are not measured peak activation memory.
Serial backward alone did not make this full bank graph feasible under the required
74G/80G/no-swap scope. There is no further memory/cost iteration in this experiment.

At the earlier approximately570 tok/s control observation, this attempt costs roughly
**16.1× logged /16.2× wall seconds per token**—plainly much more expensive than ordinary
production training, not merely a small proposer overhead. That reference was **not**
the same-start60-update control, which was never launched after the OOM stop; no
matched cost ratio is asserted. The OOM criterion independently determines the verdict.

**EXP-003: `INFEASIBLE_IN_THIS_FORM` / NO_GO.** Strict proposed F1, pair coverage and a
paired-bootstrap interval are **unavailable**, not silently narrowed or fabricated.
This is a feasibility rejection, **not** evidence that bank adaptation lowers F1.
The original strict cap64 quality gate remains untested.

Frozen final trainer:
`cf04dd2b0fa0c8f1925f40a26f2df998daf46edfd919f53594c6430e846d3900`.
The prepared evaluator and comparator remain
`558ac945b9b79fb4bfb4158cd525b4f7c51d57f073f0a9fbc1dc28bdc15f7529` and
`9c28f6665abb9f95a7d7fb8ba49e9663eaa80972481ae9554d3ee42c682e87f9`;
neither was used to invent a referee result.

Complete options, source/model/optimizer/RNG provenance, per-update graph/cost records,
failure log, journal hash and explicit stop verdict are retained under Spark
`runs/exp/exp003-bank-aware-2673/pilot60-serial/` in `design.json`, `result.json`,
`bank/metrics.jsonl` and `bank-train.log.stderr`. Earlier interrupted attempts remain
separate cost evidence in their original directories. The CPU planner, checkpoint-policy
and serial-gradient checks each passed one targeted test; CUDA trainer builds completed.
No full-denoiser CUDA gradient-equivalence measurement is asserted.

**GPU released:** the final process exited, and the compute-process query returned no
rows. No production bundle was modified and no production training was launched.

## CPU head/energy preparation candidate, 25 October 2026

This is an execution-only candidate for the current A5 trainer, not another architecture,
an experiment arm, or a deployment result. The already deployed head/circuit batching is
unchanged. No build, test, formatter, GPU run, remote action or CPU timing measurement was
performed for this change; the consolidated verification/deployment gate remains pending.
There is no measured speed-up or claim that the observed GPU idle time is removable.

### Design comparison and selected scope

The source-level comparison considered three concrete approaches:

| Design | Work it removes | Limitation |
|---|---|---|
| Reuse/stream the existing serialized cache-key buffer | Repeated key-buffer allocation | Still encodes every ontology declaration and document fact on every lookup. |
| Add a combined-solver entry to the existing process-wide compiled cache | Reassembly/deep cloning of combined hard rules | Still serializes the full immutable config for every new live graph, adds cache pressure, and leaves per-graph fact copies. |
| Prepare one immutable ontology identity/combined solver per pair chain; use borrowed facts and exact structured keys in the existing soft-template LRU | Repeated combined compilation/key encoding within a chain, document JSON encoding on hits, and temporary fact clones | Retains one combined solver/identity for the existing chain lifetime; cold factor construction is unchanged. **Selected.** |

For a chain with `G` distinct live graphs, combined hard-solver preparation and ontology-key
encoding now happen once rather than `G` times. Context-dependent hard positive-label checks
still run for every newly built live graph. The existing live-bitmask graph cache is reused;
no second graph cache or larger graph is introduced. Its immutable config/bank/plan scope is
unchanged.

The soft-template cache still has its **16-entry / 256 MiB** limits and the same hit promotion
and oldest-entry eviction policy. Its exact key covers serialized rule declarations and
labels/NO_RELATION, ordered document flats and endpoint slots, every entity fact field
(IDs, canonical IDs, types, provenance and completeness), physical shape and the same
device identity string as before. No hash-only equality, address-only identity, or namespace
shortcut is used. Documents/facts are compared without JSON encoding, and the resident key
is copied only on a miss.

Document constraint assembly and unknown-entity counts now visit each real slot once,
instead of rescanning the entire packed row for every document. Facts are borrowed while
building output graphs and ranking factors. Dynamic resolved-pair topology construction
still occurs on live-graph misses; per-spec cold soft-factor construction and its existing
lower-level cache are deliberately unchanged.

`energy_training_losses` previously constructed a full `GuidanceContext` but read only its
`topology` and `soft_factors`. Its replacement retains the same plan topology, unknown
entity identity semantics, ontology compilation/error checks and entity-index validation.
It does not evaluate/allocate the unused posterior hard mask, duplicate entity facts into
terminal storage, or retain a terminal solver/context. Actual guidance and output-head hard
mask consumers are unchanged. Dense gold/proposal/negative arrays, the corruption sampler,
its distribution/draw order, dropout, normalization, energy arithmetic and gradients are
not changed.

Publication hooks use the coordinated `dre_core::publish_pending_cuda_work` helper: before
pair-chain inventory preparation, before new output-graph CPU preparation (cache misses
only), and before dense energy target preparation. These are grouped boundaries, not
per-operation flushes. The helper is CUDA-specific, does not wait for GPU completion, and
is a no-op on other backends; its implementation/phase hooks are a separate coordinated
change.

### Retained memory and pending consumer checks

Additional chain-local retention is one combined hard solver (its namespace and compiled
rule/declaration payload) and one serialized ontology identity shared by `Arc`; neither
contains source text or model tensors. There is no new global cache. The existing global
soft-template cache now charges its structured key's boxed axes, entity structs, string
capacities, type-vector capacities and ontology/device payloads, plus a fixed reservation
for the maximum logical factor-index payload, against the same byte limit. A shared ontology
is conservatively charged in full to every entry. `index_bytes()` remains a current diagnostic;
cache admission/eviction uses the stable `max_index_bytes()` bound instead, including future
lazy incident-index growth through shared clones.

For `V` variables, `T` terms and `Q` terms whose right variable differs from the left variable,
lazy CSR needs at most `4 * (4V + 1 + 3T + Q)` bytes: offsets `4V+1`, occurrences `T+Q`,
and two destinations per term. No terms need no CSR allocation/reservation. This worst case
uses a hypothetical class count of one and covers every later supported positive class count,
including replacement of an already warm CSR. The reservation is computed during existing
endpoint assembly, with saturating/checked arithmetic, and allocates no additional GPU indices.
Eviction subtracts the original fixed reservation rather than a changing current footprint.

The bound deliberately does not assume the original class count stays fixed. It can therefore
be very conservative: `V=4,000,000` reserves about **64 MB** for offsets even when 1,000 actual
classes would require only about **64 KB**. Fewer entries may fit and cache-hit/performance
effects must be measured later; the 256 MiB cap is not raised to compensate. The byte policy
covers owned key payloads and logical index payloads, not backend allocator backing-page
rounding, transient caller-owned tensor graphs, or a claim of a process RSS/VRAM cap.

New CPU consumer coverage compares cached versus freshly assembled graph energy values,
input/parameter gradients and hard masks after changes to facts, canonical/native identity,
type provenance/completeness, rules/exceptions, label/NO_RELATION placement, endpoint
presence/topology and physical padding, including returning to the original key. Error
coverage retains invalid hard-declaration and missing fact/index errors. The budget regression
uses real unary/quadratic incident consumers through a shared cached clone, changes the class
count after warming, and checks that current payload remains within the original reservation.
A small local byte budget forces actual eviction independently of the 16-entry limit; empty
factors and the original entry-count bound are covered too.

Exact filters for the parent verifier, in existing binaries only:

- Root `--lib`:
  - `guidance::diagnostic_tests::prepared_soft_templates_match_fresh_energy_values_and_gradients_after_metadata_changes_cpu`
  - `guidance::diagnostic_tests::ranking_graph_keeps_guidance_configuration_and_fact_validation_cpu`
  - `guidance::diagnostic_tests::soft_template_budget_reserves_lazy_incident_growth_and_eviction_cpu`
  - `guidance::diagnostic_tests::categorical_energy_training_equals_dense_values_gradients_and_rng_cpu`
  - `learned_output::probability_error_tests::a5_prepared_pair_chain_matches_per_round_values_decisions_and_gradients_cpu`
- Existing `--test energy_batching` (independent f64 scalar/finite-difference/RNG oracles unchanged):
  - `exp004_batched_energy_matches_independent_document_values_gradients_and_rng`
  - `exp004_batched_energy_unknown_only_is_constant_zero_without_parameter_gradients_or_rng_draws`
  - `exp004_projected_categorical_energy_reuses_local_scores_with_changed_final_topology`

Run exact filters with `--exact`; no source/wiring echo checks or new test binaries.
Consolidated CPU/CUDA checks, real micro0, matched short/dense kernel+memcpy idle unions,
and one isolated update from a copied latest optimizer checkpoint are required before any
production cutover. Physical limits, production options, checkpoint identities and selection
phase remain unchanged.
