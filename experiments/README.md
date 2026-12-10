# Experiment protocol

Every model idea is tested as a pre-registered, falsifiable hypothesis. Decisions are computed by code from paired evaluations, not by judgement.

## Mandated implementation exception (2026-11-11)

The owner explicitly authorized completing the soft-masked diffusion refactor despite H016's `KILLED` result. This is implementation admission only: shared `FieldState`/`TripletDenoiser::step`, corrupted-gold detached/attached training, circuit-only extraction and explicit immutable-source checkpoint conversion. It is not an experiment verdict, new experiment, production cutover, deployment or long-training authorization. H016's failed graph signature, frozen ledger, reports, raw data and checkpoints remain unchanged; do not tune, extend or rerun that registered candidate.
H016's disposable synthetic training/report runner (`prepare-soft-diffusion-synthetic*.mjs`, `prepare-soft-diffusion-arithmetic.mjs`) and its fixture were removed once the exact-support regressions moved into the ordinary CUDA test surface; the historical runner, frozen reports and results remain reproducible from pinned commits `1c56acbb` and `cf3cebbe`.


On 2026-11-15 the owner said “ok implement the diffusion”, authorizing the [true soft diffusion design](../docs/true_soft_diffusion_design.md), not deployment or long training. The selected K12 Gaussian process uses one whole-document circuit draw per bridge, direct clean-joint NLL with canonical completion entropy and a separate detached own-prefix term. The pinned starting architecture already has width640 encoder and width512 head. This exception neither changes H016 nor establishes runtime, quality or cost improvement; D1–D10 remain binding.

On 2026-11-19 the owner suspended reverting until the architecture is stabilised (“if F1 is not improving treat it as a pathology, not as something to be reverted”, [Owner decisions](../docs/references/soft_diffusion.md#owner-decisions)): a flat or lower F1 after a diffusion-basis correction is diagnosed and fixed forward, the correction is neither reverted nor given a kill verdict, and its results are still reported in full (first and last call, with uncertainty and cost).

Future experiments still follow the cycle below. An owner-required implementation exception does not mark a killed result `SURVIVES`, change the decision tool, revive H016 or authorize optional enhancements.


## Cycle

1. **Register** an entry in `ledger/<id>.json` and commit it before any result exists. It states the claim, the mechanism, the predicted **signature** (metric, sources, direction, minimum effect), **guardrails**, known confounders and tiered tests. `tools/validate-entry.mjs` checks the schema and refuses entries that are uncommitted or edited after commit.
2. **Review**: an independent critic, using a different model from the author, checks that the signature follows from the mechanism, looks for measurement artifacts and confounders, and proposes a cheaper or stronger falsifier. The entry runs only with `review.status = approved`. A critic may reject an idea outright when existing data already falsifies it.
3. **Run the cheapest tier first** with `tools/runner.mjs` on the training host:
   - tier 1: offline analysis of existing reports, no GPU;
   - tier 2: fixed-checkpoint inference variants, batched into one training pause;
   - tier 3: paired training probes, where both arms resume from the same checkpoint with the same data order and run a few updates;
   - tier 4: full build and 216-document comparison.
   Each tier runs only if the previous one survived. GPU pauses are capped by a daily budget recorded in `budget.jsonl`.
4. **Measure** with `tools/decide.mjs`: paired document bootstrap of treatment minus control. A signature is real when its 95% interval excludes zero in the predicted direction; a guardrail fails on a clear move the wrong way. Keep `min_effect` at 0 unless the project owner sets a required effect. Results go to `results/<id>.json`.
5. **Decide by gain versus cost.** A real effect with no guardrail failure is kept when its gain is worth its incremental cost (compute, memory, latency, parameters, engineering, risk), and dropped when it is not; an effect indistinguishable from noise is dropped. Self-chosen effect thresholds are not a reason to keep or drop an idea. Record the measured effect, its uncertainty and the cost in the entry decision and in `PLAN.md`. Dropped ideas stay dropped unless a new mechanism is registered as a new entry.

## Rules for judging training changes

These rules bind every entry, critic and agent. They exist because single-checkpoint F1 comparisons were treated as verdicts and produced unsound kills.

1. **F1 is not monotone in training.** Training minimizes likelihood and ranking losses; F1 depends on discrete choices. A good change can lower F1 for a while, and unchanged training swings: the clean old-architecture continuation measured −0.041, +0.008 and −0.035 against 1823 within tens of updates. A dip at one point is never by itself a reason to kill.
2. **One checkpoint is one sample.** A paired document bootstrap covers document choice only, not where the checkpoint fell in its training swing. Compare arms by the trend over several checkpoints across a pre-registered window, or by weight-averaged models over that window, never by a single endpoint.
3. **Use the same baseline procedure for both arms.** Never compare a treatment checkpoint against a baseline chosen as the best of many on validation. Continue the baseline over the same window and summarize both arms the same way.
4. **Gains and losses use one standard.** The same evidence that would make an effect a regression makes the opposite effect an improvement. Do not call −x a regression while calling +x "not established".
5. **Measure each component's own signal first.** An architecture change states the intermediate quantity it targets (for example gold pair coverage of the pool, or selection of reachable gold), and is judged on that signal before F1. F1 follows only if the downstream parts adapt.
6. **Allow for adaptation.** A change that replaces or adds components (new heads, new inputs to an existing head, new losses) gets a pre-registered adaptation window before any F1 judgement; size it from the measured swing period, not from convenience. Short probes may detect breakage, not capability.
7. **Kill only on a real failure:** the targeted signal does not move, or after the full window the averaged F1 trend is below the continued baseline. Record which failure applied.
8. **Cost is attacked, not just counted.** An unusually high cost (for example 2× training time) is a defect to fix in its own right, whether or not the change it came with survives; a quality verdict never removes the need to attack it.
9. **Swing size sets the evidence needed.** Before testing a change whose expected effect is smaller than the measured swing, first reduce the swing (weight averaging, checkpoint selection on all 216 documents, schedule) or lengthen the window; otherwise the test cannot decide.
10. **Re-examine earlier verdicts under these rules.** A kill decided on a single checkpoint against a best-of baseline is recorded as "not tested fairly", not as falsified.

## Metrics

Computed from `eval_modes` reports (`--modes proposed`) per document and summed before taking ratios: `f1`, `precision` (among scored outputs), `recall`, `tp`, `fp`, `span_recall`, `pair_coverage`, loss stages as `stage:<field>` (rate per gold triple), and endpoint width shares `width_ge64:pool|chosen`.

Output diagnostics: `outputs_per_gold`, `endpoint_exact_share`, `endpoint_unannotated_share`, and `endpoint_cuts_word_share`. These are ratios of summed counts, not scored precision; inspect word cuts separately in `by_language` for `zh`/`ja`/`ko`.

Outputs whose spans or pairs have no annotation are not scored, even on exhaustive sources. A change that moves outputs off annotated entities lowers counted false positives without better decisions; pair a precision signature with a `span_recall` or `tp` guardrail.

### Diffusion measurements (D9/D10)

Every new diffusion validation report pairs first-step and last-step gold log-probability and F1 on the same documents. Keep per-document event/target identities and numerical deltas, not just win counts. A reveal diagnostic holds one target hidden and fixed while revealing other fields; a smaller target event is not better denoising. Report wrong-state recovery, a synthetic dependency check and another-slot perturbation separately from quality.

Report measured latency, throughput and peak-memory boundaries for each tested K budget, including detached training/matching work and end-to-end candidate/constraint costs. Preserve flat or harmful refinement and graph effects; document bootstrap covers document sampling, not checkpoint/seed uncertainty. No rule requires every individual intermediate step or noisy checkpoint to improve.


The selected K12 process uses 160 output proposals per slot over twelve calls; matching retains 40 independent proposals. Uniform time sampling applies the K-weighted direct bound with canonical completion entropy, while own-prefix likelihood is separate. Any comparison declares its mechanism, fixed targets, initialization and cost boundaries prospectively; unknown partial labels remain unknown, never EMPTY.

### Completion-target comparisons

`completion:direct_bound`, `completion:gold_ce` and diagnostic `completion:latent_surprisal` use explicit `dre-completion-diagnostic-1` reports, not fabricated extraction counts. Register both `tests[].completion_laws` and the exact `cohort_document_count`. Reports carry the usual model/evaluator/cohort identities, `cohort.document_count`, the declared `completion_law`, shared `completion_replicates: {pools, fresh_scores}` and `completion.documents`.

Each document records source/language/id/record hash, occurrence, matching/gold-event digests and every distinct `{pool, fresh, measurements}` replicate. Measurements are signed finite document values. The decision tool rejects missing/nonfinite values, incomplete/repeated replicates, changed target identities/cardinality/settings or unregistered laws. It averages replicates and repeated occurrences within each canonical document before the paired document bootstrap, giving each canonical document equal weight. Completion and extraction metrics cannot share a comparison. Selecting versus independently evaluated noise, forbidden-fact provenance, normalizers/acceptance, latent-positive counts, pool diversity and runtime/memory remain required raw evidence for H042; these are not F1 or adapted-quality evidence.

`tests[].diagnostics` may list additional completion metrics for the same paired estimates and intervals without adding a direction or verdict condition. H042 uses this for common-original-q latent surprisal: its interval is reported, but either direction may accompany a lower fresh direct expression.

`completion:unknown_empty_share` (exact EMPTY mass over a document's unlabelled slots divided by their count) and `completion:unknown_entropy` (one-draw marginal entropy of the unlabelled-slot group per unlabelled slot) measure drift of a trained model's own all-hidden completions. Trained checkpoints recompute matching, so a test with a `train_probe` arm may register `completion_matching: "per_checkpoint"`: documents then pair on occurrence and gold-event digest, which must still match, and matching digests may differ. `tools/drift-cohort-eval.mjs` produces these reports from the frozen completion-loop cohort (H043).
`completion:missing_count_rps` scores the predictive law for distinct annotated reference facts not yet covered; `completion:none_missing_brier` scores its probability of zero remaining. H068's `tools/h068-pressure.mjs materialize` fits both negative-binomial laws on choosing documents and refuses to overwrite its label-free prediction file. Raw facts are keyed by source-byte subject/object offsets and native predicate, with tuple counts checked against the archived step counter. Run `pin` to write the prediction payload digest into a separate manifest; commit that manifest unchanged, then supply both it and the independently recorded digest to `score`. Scoring requires the exact 20-record/four-step roster and writes both verified digests into each report. Synthetic tests cover label isolation, offset identity, pinned digest, roster checks, and no-overwrite behavior; these reports measure a fixed historical-state proxy, not learned stopping or extraction.
`completion:missing_count_nll` is a document's gold count NLL −log q(target) at its call-0 state; `completion:later_missing_count_nll` is the mean of that NLL over the document's labelled later-call states, so every document weighs the same (H114).



Current native identity is model `multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12`; H036 uses exact Eq.(9) only for intrinsic initial/transition weights, with alpha0.05/base-chain reach/no momentum, and keeps runtime neural generators on AdamW. Objective `document_k_complete_or_observed_ce_completion_entropy_one_lag_self_conditioning_v7` (2026-11-19, replacing `document_proper_clean_ce_k_completion_entropy_half_direct_own_v6`), RNG `document_occurrence_logical_slot_semantic_field_noise_purpose_v4`, readout `inclusion_probability_trajectory_mean_union_candidates_expected_f1_top_k_total160_v8` (2026-11-19, the expected-F1 output size, replacing the fixed-threshold `inclusion_probability_trajectory_mean_union_candidates_total160_v7`, which replaced `gpu_final_canonical_event_empty_log_odds_total160_v6`) and learned-output `text_conditioned_relation_definition_projection_v9`. A stopped v11 bundle enters v12, and a v7-readout v12 bundle the v8 readout, only through `convert_bundle current`. H033 defines Gaussian full-joint diffusion; H036's FP64 mathematical PASS is not Rust/CUDA update, migration, deployment or quality proof. Portable finite-noise identity remains in [SPEC](../docs/SPEC.md#checkpoint-boundary); H033's finite32-bit/f64 oracle remains historical.

Validation now retains actual-step selected-fact rows (`documents[].diffusion.rows`; production validation uses `document_readouts[].rows`): document/source/language/record hash, slot, step, exact subject/object bytes and native predicate, exact slot event probability, own-slot EMPTY probability, and deduplicated `judged_right`/`judged_wrong` native entity triples. Ambiguous aliases can produce a mixed row. Unknown endpoints or pairs remain unjudged, including on ReDocRED. Rows describe selected slots; distinct raw facts and distinct judged triples are separate counters.

`diffusion.per_step` and `diffusion.by_source` give emitting slots, distinct raw facts, unjudged/right/wrong/mixed slots, judged-only precision/recall/F1 and fixed-target gold log-probability. The target is the same complete gold-alternative event at its step-one-assigned slot at every step, never a shrinking target or a reselected best slot. `paired_first_last` gives paired canonical-document cluster-bootstrap differences; missing/nonfinite gold likelihood stays explicitly unavailable, not zero. Extra actual-step projection and gold diagnostics are included in mode wall time; measured gold diagnostic time is excluded from extraction-only document seconds.

Beside it, every per-step row and `paired_first_last` give `rematched_gold_log_p`: the same gold events at training's placement re-run on that step's frame, so a fact whose probability moves to another slot is not reported as lost. Since H120 (report policy `..._cost_matched_beside_v2`) that placement is the forward draw's own-trajectory rule: a slot whose shown values agree with a gold fact keeps one and the other slots take the uncovered facts in the document's keyed lifetime order, under a key of the document alone; the step-one slot is the first frame's placement. `cost_matched_gold_log_p` stands beside both: the same events at the detached one-to-one cost matching, which was training's placement and the re-matched number's definition in earlier reports. Compare reports across the conversion through it; the fixed-target and re-matched levels are not comparable across it. `counts.rematched_moved_targets` counts facts whose re-matched slot differs from the step-one slot. Per-step rows carry `fixed_target_gold_log_p_ci95`, `rematched_gold_log_p_ci95` and `cost_matched_gold_log_p_ci95` from the same canonical-document bootstrap.

For the frozen Step-0 ReDocRED cohort, run `bun experiments/tools/prepare-diffusion-cohort.mjs --output /absolute/cohort.json` on the training host with the explicitly pinned source and historical native216 id list. It freezes 20 choosing records (including those eight historical ids) and 20 report records outside that supplied list, without inspecting predictions. The source file and exact line hashes bind the manifest. `eval_modes --cohort /absolute/cohort.json --documents 40 --modes proposed ...` verifies those bytes, computes Rust `Record::sha256`, records both identities and refuses missing/overlength records instead of replacing them. Outside the supplied historical list does not mean globally unseen.

H017's probability-floor comparison is output-only post-selection rejection, not a pre-selection floor with replacement. Its committed registration/preparer and independent review precede threshold analysis; the choosing curve never supplies the held-out verdict. Partial-source EMPTY targets are not approved.

Registered attribution builds may use `--soft-evidence relation-only|none --first-step-reference CONTROL.json` or `--oracle-gold-proposals true --trajectory-reference CONTROL.json` on a frozen proposed-only validation cohort. These are diagnostic-only, not production policies: the former checks exact execution-device zero strengths and identical hidden first-step targets/counts; the latter adds gold only to the final inventory, explicitly skips unsupported owners and checks unchanged nonfinal outputs plus every fixed-target probability vector. Missing target likelihood, changed identities or failed parity aborts report publication. Neither diagnostic permits deployment; source/input/binary/cohort pins and approved committed entries are still required before running, and the switches are removed after freezing their results.

2026-11-12 Step0 evidence: `/home/christos/dre-scratch/improvement-eval-20261112` (local copy `/home/heefoo/dre-scratch/experiments/evidence/diffusion-step0-20261112-05fb3041`). The frozen40 cohort completes with no skips; paired F1 improves while judged-only precision and the same fixed-target likelihood decline. `PLAN.md` records counts and confidence intervals. Baseline same-input update3497→3498 took1104.518s synchronized; source-false exclusion/compaction alone631.675s. The flat batching implementation preserves masks and two-group/document normalizers; it still needs the controlled GPU test `batched_source_false_matches_reference_with_explicit_groups_padding_and_gradients_gpu` and a same-input after-profile before deployment. Atomic Float32 sums need tolerance-based scalar/adjoint comparison, not bit equality. The canonical original production was restored unchanged after the30.48255min managed window.




## Comparability

`decide.mjs` refuses a comparison unless both arms evaluated the same document multiset, with the same evaluator, model and recorded settings. A test may declare intended differences with `"differs": ["model", "evaluator", "settings"]`; training probes may differ in model automatically. Nothing else is exempted implicitly.

Tests may pre-register their own `signature` and `guardrails`; omitted fields inherit the entry criteria. A guardrail-only comparison uses `signature: []` and at least one guardrail. This supports an additional paired baseline without applying a different comparison's signature. `model_policy_fields` may name only `candidate_selection_policy` and `posterior_policy_sha256`, with `differs: ["model"]`: those declared model-policy fields may differ while every other recorded setting is still checked. Record both policy identities and evaluator hashes.

Report model/evaluator identities must be nonempty even when their difference is declared. `tests[].report_identities` pins the admitted control/treatment evaluator, model, cohort and policy values where known; declared policy differences still require nonempty values. A report action may pin its file `sha256`. A training action may pin `prod_train_sha256` and `bundle_manifest_sha256`. These checks do not exempt other settings.

A fixed-checkpoint action can register `model_from_test: {"test":0,"arm":"treatment"}` and explicitly list that earlier test in `requires_survival`. The runner verifies the surviving decision under this committed entry, hashes the bundle's actual `model.bpk` and checks its manifest before evaluation, then requires the resulting report to carry that exact model SHA256. This also applies to reused reports.

An explicitly registered `report_schema_compatibility: "native-v3-v4"` requires `differs: ["evaluator"]`. It accepts only report versions3/4, derives a missing historical `draws_per_round` from the recorded manifest's `joint_samples`, and ignores only the two added diagnostic descriptions `endpoint_validity`/`output_validity`. Shared scoring semantics and all runtime settings still have to match.

`bun tools/subset-report.mjs SOURCE_REPORT REFERENCE_REPORT NEW_OUTPUT` projects an existing report to the reference's exact document multiset without inference or metric-based selection. It rejects missing exposures, changed hashes and ambiguous hash-free loss stages, removes stale aggregates, and writes provenance beside the new report. Decisions still use `decide.mjs` on the projected per-document counts.

`average_weights OUTPUT INPUT INPUT [...]` accepts immutable native input bundles, averages floating parameters into a new checksummed bundle and writes **fresh optimizer state**. The newest input's cursor/RNG/schedule are preserved explicitly as an initialization policy, not exact Adam resume. Never describe averaged weights plus stale moments as exact resume. Inputs remain unchanged.

## Running

The ledger must be committed before a test runs. Mirror the repository to the training host, then start a batch there:

```sh
bun experiments/tools/sync-to-host.mjs                     # local: bundle HEAD and reset the host checkout
bun experiments/tools/runner.mjs --batch BATCH.json --dry-run   # on the host: plan, budget, commands
bun experiments/tools/runner.mjs --batch BATCH.json [--at-step N]
```

A batch lists `{"entries":[{"entry":"/abs/ledger/<id>.json","test":0}],"budget":{"daily_pause_minutes":240}}`. Offline tests run without pausing training. The rolling 24-hour GPU-pause budget refuses only batches that actually need GPU commands; report-only batches still run when the budget arithmetic exceeds the cap, even if a nonzero cost was declared. GPU tests share one guarded pause and the service is always restarted. Outputs go to `/home/christos/dre-scratch/experiments/<id>/test-<i>/`.

The runner supports tiers1–4. Every earlier lower-tier test is a prerequisite; `requires_survival: [0,1]` can additionally require earlier tests in the same tier. Before execution, each prerequisite must have a recorded `SURVIVES` decision under the same committed entry content and registration commit, with unchanged report bytes and matching report identities. A missing, killed, stale or altered prerequisite is refused across batches as well as within one batch. Selected prerequisites run before their dependants, even when a dependant is cheaper.

`runs_regardless_of: [1,2]` registers earlier comparisons whose `KILLED` verdicts must not skip this test in the same batch. Every killed comparison needs its own exemption; other kills still skip later work. Indices must be unique and earlier, and cannot overlap explicit or lower-tier survival prerequisites. Selected referenced tests run first, without requiring their survival. This never bypasses `requires_survival`, persisted report checks or the lower-tier gates.

H009's separately reviewed preparation tool is `bun experiments/tools/prepare-h009-confirmation.mjs ENTRY prepare --dry-run` (remove `--dry-run` only after approval and commit). It evaluates the two pinned native1000 bundles sequentially under the shared GPU lock with 16 GB allocation, projects their complete reports to the exact 784 disjoint identities using `subset-report.mjs`, and records byte/manifest/model/evaluator provenance. It shares the runner lock and rolling budget ledger but leaves production training running. Its 112-minute allowance covers preparation; report-only runner test0 adds zero GPU cost. After test0's decision is frozen, use `ENTRY reference216 --dry-run`, then `ENTRY reference216`, to project the admitted full1823 report onto the pinned historical native216 inventory for tests2/4. Draft dry runs display the plan without reading host inputs; execution verifies their hashes. The uncommitted H009 revision remains non-runnable until independent approval.

Committed-entry dry runs resolve the same registration commit/content SHA and enforce the same persisted prerequisite checks as execution. Draft dry runs may display an initial plan, but have no committed provenance and cannot admit persisted prerequisites.

`decide.mjs` records the entry content SHA256 and each report's byte SHA256, evaluator, model and cohort identities alongside the decision. Those records, not an optional shell check or the current process's memory, admit later tests.

A `train_probe` may register an absolute `paired_resume` path to its immutable matched endpoint and omit `updates` to derive its target from that record. An explicit update count must agree. Before evaluation the runner compares final step, seed, complete saved loader cursor, consumed tokens, packing, learning-rate schedule and recorded settings. Only managed output paths and the loader's output-derived tokenizer/recovery paths are excluded. Full-width integer cursors/RNG states are compared without double rounding; overshoot aborts rather than producing a verdict.

Probes launch the trainer with `--stop-at-step`, so the trainer itself stops after saving the exact target (the 1-second resume monitor remains only as a backstop). A `train_probe` without `guard_resumes` may register increasing `snapshot_steps` strictly between its start and target: the probe stops at each, keeps a verified `probe-*/snapshot-STEP` copy (`cp -a --reflink=auto`) and resumes, so an evaluator can measure several checkpoints of one run.

GPU training defaults to the runner's80GB allocation cap. A `train_probe` may pre-register `train_memory_limit_bytes` (an integer up to90000000000) to change only that command's `DRE_CUDA_MEMORY_LIMIT_BYTES`; reserve, cache, options and all paired-state checks remain unchanged. The trainer must independently support the registered ceiling. An action may register `eval_memory_limit_bytes` (for example16000000000) to match its frozen evaluator's allocation policy without changing training allocation. Each GPU command records the effective environment in its timing journal; compare intermediate recovery/admission records as well as final data cursors.

A `train_probe` may register `guard_resumes: {max_restarts: 15}` (maximum15). Exit1 or75 is accepted only with a new post-launch `finish.memory_guard=true`, a matching saved step/token cursor, verified model/optimizer/resume/configuration checksums, unchanged state/options and zero new recovery/exclusions. Any other failure stops. `guard-resumes.json` records each resume's step, MemAvailable and committed bytes; segment logs/timings remain separate. An explicitly pinned `continuation` may reuse a valid guarded checkpoint in that arm: directory, manifest SHA, previous unfinished action identity, finish SHA and frozen timing path/SHA are required. It counts toward the same bound. This is not split-replay admission and never relaxes the final paired endpoint checks.

## Train-only checked assertion collection

`select` verifies the fixed bundle's resume shard inventory against the decontamination conversion manifest, verifies full admitted REDFM/SREDFM train-shard bytes, and seeks seeded byte offsets through those same original shards. It takes the first two unique positive-bearing rows per eligible source/language stratum (at most64 draws, no fallback); the draw, byte offset and row hash are frozen. Byte-seek selection can favor rows following short lines and is not uniform over records. `collect_training_tuples` loads the bundle once and atomically writes ordered train-only outputs. `sample` validates frozen records and model/bundle/evaluator hashes, then samples at most600 unique exact assertions; repeated emissions are retained as occurrence and tuple-index provenance.

The H011 commands below document its frozen historical v6 collection, not instructions to load that bundle with the new binary or rerun H011. Current collection uses an explicitly current bundle and separately admitted cohort; historical hashes, samples and decisions remain preserved.


```sh
COLLECTION=/home/christos/dre-scratch/experiments/H011-checked-training-negatives/collection
BUNDLE=/home/christos/dre-scratch/experiments/H009-trajectory-weight-average/means/run-1823b-window-192
bun experiments/tools/collect-training-assertions.mjs select \
  --records-root /home/christos/data/dre/relations/prepared \
  --bundle "$BUNDLE" --conversion-manifest /home/christos/data/dre/relations/conversion_manifest.json \
  --output-dir "$COLLECTION" --seed H011-checked-training-negatives-v1
(cd rust && cargo build --release --bin collect_training_tuples)
(cd rust && target/release/collect_training_tuples --bundle "$BUNDLE" \
  --records "$COLLECTION/train-records.jsonl" --output "$COLLECTION/train-tuples.json")
bun experiments/tools/collect-training-assertions.mjs sample \
  --selection "$COLLECTION/selection.json" --records "$COLLECTION/train-records.jsonl" \
  --tuples "$COLLECTION/train-tuples.json" --bundle "$BUNDLE" \
  --binary rust/target/release/collect_training_tuples \
  --output "$COLLECTION/train-audit-items.jsonl"
```

The selector checks current train shard bytes, hashes and record counts against the bundle's frozen loader inventory and verifies the conversion/family-link decontamination provenance. The sampler excludes only exact native positive endpoint/predicate mappings. Other items carry existing baseline fact-target state: REDFM/SREDFM boundary-error negatives remain marked as such, and an unknown predicate on a partial source remains unknown, not false. Output is judge-ready JSONL; its `${output}.manifest.json` binds sample bytes, selected records, source shards, tuple output, bundle, evaluator and model. Audit candidates are not gold entity additions.

After independent double-order review has frozen its verdict JSONL, prepare the paired current-FactTarget availability reports. This is data-availability accounting, not a model-quality or training verdict:

```sh
ENTRY=experiments/ledger/H011-checked-training-negatives.json
VERDICTS_JSONL=/home/christos/dre-scratch/experiments/H011-checked-training-negatives/collection/train-verdicts.jsonl
bun experiments/tools/prepare-checked-training-reports.mjs "$ENTRY" \
  "$COLLECTION/selection.json" "$COLLECTION/train-records.jsonl" \
  "$COLLECTION/train-tuples.json" "$COLLECTION/train-audit-items.jsonl" \
  "$VERDICTS_JSONL" /home/christos/dre-scratch/experiments/H011-checked-training-negatives/reports
```

This writes `reports/checked-training-negatives.json` and the exact paired report files for the registered report-only runner action. It records current-FactTarget false-assertion coverage only; it is not a quality verdict and does not authorize training.

## Checked training negatives: historical saved checkpoint

H011 produced 449 new exact false assertions from 46 training-only documents. Training accepts an optional `checked_training_negatives: {"path":"/absolute/file.json","sha256":"..."}` descriptor. The hash and record identities are checked; existing positives, entities and other unknown assertions remain unchanged.

Both saved versions completed six updates at step 2021 with finite losses and gradients. The treatment loaded 449 negatives and used explicit negative supervision in all six updates. This establishes target use, not better extraction.

H012's 52-update quality comparison is **withdrawn** on ROI grounds. Its registration remains as historical protocol, not an instruction to continue. Withdrawn entries cannot execute through the runner. Preserve both saved models and original production training; do not create its five-checkpoint means or continue the long run.

H013 attempted the inference-only 54-document check with no new training or judging. Control inference completed, but a wrong tuple-sidecar filename in the scoring wrapper stopped execution before treatment. The pause was 5.7228 minutes; original training restarted and completed update2470. File handling is fixed and verified by CPU-only replay of the saved outputs. H013 is withdrawn without a paired quality verdict; no automatic retry or expansion is queued. Preserve both saved models and raw control evidence. Existing checked cases do not establish better predictions.

The existing audit/report tools bind populations, judgments and sampler/preparer source hashes. They must not turn unknown judgments into training negatives or interpret disappearing outputs alone as improved precision.

## Body probe

Diagnostic for whether the encoder body or the relation head limits decisions between gold entities. `export_entity_features` loads a bundle, runs only the source encoder on each record exactly as extraction tokenizes and encodes it (records over `config.encoder.max_tokens` are skipped and listed), and mean-pools the final encoder states over every token overlapping any mention of each gold entity. It writes `PREFIX.f32` (little-endian f32 rows, width `config.encoder.backbone.d_model`) and `PREFIX.json` (documents, entity rows, mention byte spans, gold relations, skip counts). The encoder runs on the GPU device, so run the exporter only while the GPU is free; build with `--features cuda` on CUDA hosts.

`fit.mjs` trains a frozen-feature probe on all ordered gold-entity pairs (`[s, o, s*o, |s-o|]`, one 256-wide SiLU layer, per-label sigmoid BCE, at most 3× no-relation pairs per training document, Adam, 10 epochs, seeds 20261107–20261109 run concurrently). Epoch and one global probability threshold are chosen on a fixed 10% of training documents. It reports micro P/R/F1 and TP/FP/FN over (subject, object, label) triples per seed, mean/min/max over seeds, and per closest subject–object mention byte-gap bucket `[0,1)`, `[1,100)`, `[100,300)`, `[300,1000)`, `[1000,inf)`, next to an entity-type-pair label-prior baseline. `--eval-ids` takes a JSON list of `{"source","language","id"}` and adds a second evaluation of each eval export restricted to those documents; listed documents the exporter skipped are reported with the skip reason.

```sh
BUNDLE=/path/to/bundle
PREPARED=/home/christos/data/dre/relations/prepared/redocred/en
OUT=/home/christos/dre-scratch/experiments/body-probe
(cd rust && cargo build --release --features cuda --bin export_entity_features)
(cd rust && target/release/export_entity_features --bundle "$BUNDLE" --records "$PREPARED/train.jsonl" --output "$OUT/train")
(cd rust && target/release/export_entity_features --bundle "$BUNDLE" --records "$PREPARED/validation.jsonl" --output "$OUT/validation")
bun experiments/tools/body-probe/fit.mjs --train "$OUT/train" --eval "$OUT/validation" \
  --eval-ids "$OUT/native216-redocred-ids.json" --output "$OUT/result.json"
```

`--max-documents N` and `--skip-documents N` limit the exporter to a slice of the records file. `fit.mjs --threads N` sets worker threads per seed (default: a third of the CPU threads minus one).


## Historical pre-2026-11-15 diffusion defaults

These retained settings describe the superseded K4 candidate, not current runtime instructions.

The candidate source has model `multilingual_semantic_relation_soft_diffusion_z16_v8`, objective `document_corrupted_gold_detached_prefix_denoising_v5`, RNG `document_occurrence_step_slot_sample_corruption_depth_v3` and selection `gpu_circuit_final_event_empty_log_odds_v5`. H022 adds four zero-initialized per-input-depth EMPTY unaries inside the normalized shared circuit; the fixed EMPTY loss coefficient is unchanged. The [binding contract](../docs/references/soft_diffusion.md) retains D1–D10. Finite arithmetic and implementation smoke evidence do not establish task usefulness, quality or runtime improvement; the separate early matching-based held-out likelihood screen controls candidate admission.
K4/draws40, `η=0.5`, `p_sm=0.5`, the0.15 all-hidden atom/uniform noise law, sharpness0.3..1, wrong-field0.1 and clean-target likelihood weight1 were historical versioned defaults, not measured optima. H033 supersedes that damping/corruption/objective law with the Gaussian full-joint K12 process described above; matching's retained40 proposals are separate from the160 output proposals spread over twelve calls. Any new comparison declares the changed mechanism and same target/initialization/cost boundaries prospectively. Unknown partial labels remain unknown, never EMPTY.
