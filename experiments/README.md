# Experiment protocol

The model is Python/PyTorch. The binding [diffusion contract](../docs/references/soft_diffusion.md) and [current port plan](../docs/pytorch_port_plan.md) describe it. Bun retains registration, runner/decision logic, cohort preparation and saved-report/trace analysis; Python extraction emits the same report and reveal-trace formats.

The previous Rust build, service, exporter and binary-specific execution instructions are preserved verbatim in [history](../docs/references/soft_diffusion.md#history-experiments-readme-md). Old ledger entries and results are immutable records, not authorization to rebuild or launch their retired trainer. The frozen H016 verdict and every later decision stay unchanged.

## Cycle

1. **Register** an entry in `ledger/<id>.json` and commit it before any result exists. It states the claim, the mechanism, the predicted **signature** (metric, sources, direction, minimum effect), **guardrails**, known confounders and tiered tests. `tools/validate-entry.mjs` checks the schema and refuses entries that are uncommitted or edited after commit.
2. **Review**: an independent critic, using a different model from the author, checks that the signature follows from the mechanism, looks for measurement artifacts and confounders, and proposes a cheaper or stronger falsifier. The entry runs only with `review.status = approved`. A critic may reject an idea outright when existing data already falsifies it.
3. **Run the cheapest tier first.** The tiers are kinds of evidence, each ending in saved reports:
   - tier 1: offline analysis of existing reports and saved outputs, no GPU;
   - tier 2: fixed-checkpoint variants: `python -m dre.extract.run` on one saved checkpoint, one report per arm;
   - tier 3: paired training probes: both arms resume `python -m dre.train.run` from the same checkpoint with the same data order for a few updates, then each arm's extraction report;
   - tier 4: full build and 216-document comparison.
   Each tier runs only if the previous one survived. Training and extraction for tiers 2–4 run by hand under the cost and launch rules of `AGENTS.md`. Their saved reports enter the ledger as report actions; `tools/runner.mjs` copies each pair beside its decision and scores it with `decide.mjs`, or runs a dedicated offline test's registered CPU command. The runner starts no training or evaluation, never stops or starts a service and keeps no pause budget. The `fixed_checkpoint` and `train_probe` actions of the retired Rust build still parse and are refused by the runner; their GPU settings, commands and pause budget are kept in [history](../docs/references/soft_diffusion.md#history-experiments-readme-md).
4. **Measure** with `tools/decide.mjs` using a paired document bootstrap of treatment minus control. A signature is real when its 95% interval excludes zero in the predicted direction. A guardrail fails on a clear move the wrong way. A comparison on one canonical document supplies a point estimate alone and leaves any decision that depends on its interval inconclusive. Keep `min_effect` at 0 unless the project owner sets a required effect. Results go to `results/<id>.json`.
5. **Decide by gain versus cost.** A real effect with no guardrail failure is kept when its gain is worth its incremental cost (compute, memory, latency, parameters, engineering, risk), and dropped when it is not; an effect indistinguishable from noise is dropped. Self-chosen effect thresholds are not a reason to keep or drop an idea. Record the measured effect, its uncertainty and the cost in the entry decision and in the ledger and the current model plan. Dropped ideas stay dropped unless a new mechanism is registered as a new entry.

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

The judge reads per-document values from `python -m dre.extract.run --modes proposed` and sums counts before taking ratios. Metrics include `f1`, `precision` (among scored outputs), `recall`, `tp`, `fp`, `span_recall`, `pair_coverage`, loss stages as `stage:<field>` (rate per gold triple), and endpoint width shares `width_ge64:pool|chosen`.

Output diagnostics: `outputs_per_gold`, `endpoint_exact_share`, `endpoint_unannotated_share`, and `endpoint_cuts_word_share`. These are ratios of summed counts, not scored precision; inspect word cuts separately in `by_language` for `zh`/`ja`/`ko`.

Outputs whose spans or pairs have no annotation are not scored, even on exhaustive sources. A change that moves outputs off annotated entities lowers counted false positives without better decisions; pair a precision signature with a `span_recall` or `tp` guardrail.

### Diffusion measurements (D9/D10)

Every new diffusion validation report pairs first-step and last-step gold log-probability and F1 on the same documents. Keep per-document event/target identities and numerical deltas, not just win counts. A reveal diagnostic holds one target hidden and fixed while revealing other fields; a smaller target event is not better denoising. Report wrong-state recovery, a synthetic dependency check and another-slot perturbation separately from quality.

Report measured latency, throughput and peak-memory boundaries for each tested K budget, including detached training/matching work and end-to-end candidate/constraint costs. Preserve flat or harmful refinement and graph effects; document bootstrap covers document sampling, not checkpoint/seed uncertainty. No rule requires every individual intermediate step or noisy checkpoint to improve.

## Current tools

- `tools/validate-entry.mjs`, `tools/runner.mjs` and `tools/decide.mjs` enforce committed registration, reviewed criteria and paired comparisons.
- Report actions consume saved Python reports without a build or production pause. Review a batch first with `bun experiments/tools/runner.mjs --batch BATCH.json --dry-run`, which lists each report copy and decision command.
- `tools/prepare-diffusion-cohort.mjs` freezes exact prepared-record identities without inspecting predictions.
- `tools/kept-fields.mjs`, `tools/held-fit.mjs`, `tools/last-call-facts.mjs` and `tools/trace-reference.mjs` score the Python extractor's reveal traces and tuple sidecars.
- `tools/subset-report.mjs`, the retained experiment-specific report readers, and numerical references analyse saved evidence; their historical source pins are not live Rust dependencies.
- Generic frozen-feature probes and assertion/cohort utilities remain for retained exports and annotations. The old Rust exporters and build/supervision commands are not current entrypoints.

Training and extraction entrypoints are `python -m dre.train.run` and `python -m dre.extract.run`. A model run still follows the repository's cost, resource and training-health rules; this protocol does not select or control a running service.

## Comparability

`decide.mjs` refuses a comparison unless both arms evaluated the same document multiset, with the same evaluator, model and recorded settings. A test may declare intended differences with `"differs": ["model", "evaluator", "settings"]`; a test of kind `train_probe` (tier-3 evidence) may differ in model automatically. Nothing else is exempted implicitly.

Tests may pre-register their own `signature` and `guardrails`; omitted fields inherit the entry criteria. A guardrail-only comparison uses `signature: []` and at least one guardrail. This supports an additional paired baseline without applying a different comparison's signature. `model_policy_fields` may name only `candidate_selection_policy` and `posterior_policy_sha256`, with `differs: ["model"]`: those declared model-policy fields may differ while every other recorded setting is still checked. Record both policy identities and evaluator hashes.

Report model/evaluator identities must be nonempty even when their difference is declared. `tests[].report_identities` pins the admitted control/treatment evaluator, model, cohort and policy values where known; declared policy differences still require nonempty values. A report action may pin its file `sha256`, which the runner checks before copying and scoring the report. Historical Rust training actions pinned `prod_train_sha256` and `bundle_manifest_sha256`; `validate-entry.mjs` still checks those pins so old entries parse. These checks do not exempt other settings.

Every validation pairs first-call and last-call F1 and fixed-target gold log probability on the same records, with rematched and growth-free measurements beside them (D9). Keep unavailable likelihoods explicit, unknown partial labels unknown, and measured cost/memory scopes visible (D10). Report absent or harmful refinement benefit with uncertainty rather than redefining diffusion from one checkpoint.

Detailed historical report identities, completion laws, action schemas, receipts and their requirements remain in [history](../docs/references/soft_diffusion.md#history-experiments-readme-md); ledger/results are retained unchanged.
