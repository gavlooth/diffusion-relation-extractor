# Validation-only confidence calibration

This implements validation-only relation diagnostics without changing training
precision or the ontology. Native v10 trains conditional union-event likelihood,
not the diagnostic fitter's uniform-label-set target. The small post-hoc
optimizer and metric reductions use CPU f64; model precision remains the saved
component policy. [Joint circuit](joint_circuit.md) defines current confidence.

**Current output contract.** `FactOutputDecider` supplies trained validity and its raw sigmoid is `fact_probability`; relation-compatible group admission and learned representative utility select grounded assertions before mandatory hard projection. No temperature is fitted for these learned decisions, and production saves new best checkpoints without calibration, selected by strict proposed-mode F1. `calibrate` remains an explicit diagnostic for `Relation` and `ProposedRelation` distributions. There is no pointer/span temperature or native final energy reranking.

## Fitting and data selection

Run `cargo run --release --bin calibrate -- --bundle runs/prod/best` (add Cargo `--features cuda` on the Spark). The command reads the production bundle's saved loader configuration and validation sample size. `--per-shard N` overrides that size with a positive number. Sampling uses the existing deterministic identity-hash selection, independently per native validation shard, with no class balancing or negative resampling. Therefore aggregate metrics describe that selected validation sample; per-source/language tables preserve its native candidate priors, not a resampled balanced prior.

`fixed_native_validation` opens native validation paths only, never native test or LLM-checked diagnostic paths. Every parsed native row, including rows outside the selected subset, must have `split: validation`. The numerical fitter separately rejects an entire collection if any row has another split or lacks native-validation metadata. No test-derived checked record participates in temperature fitting, language eligibility, threshold selection, or checkpoint selection. Phase-1-only bundles are refused: extraction uses the denoiser's final distribution, but phase1 has not trained that denoiser. Fitting runs only when `calibrate` is invoked explicitly; training never fits automatically. Document collection uses the shared eight-thread nice CPU pool, with ordered aggregation preserving every raw posterior and row order.

Source semantics remain those in `docs/relations_data.md`: SREDFM/REDFM only supply released annotated pairs; WebRED only supplies its human-rated candidates; KLUE only supplies its labelled pair; Re-DocRED supplies exhaustive directed-pair negatives. Unknown pairs never become negatives. Relation calibration computes the same full candidate graph as extraction but scores only known native candidates. Proposed-mention scoring matches **exact raw byte endpoints** against every native entity mention (the exact alias matcher). All matched mention alternatives are retained. Missing detections are not relabelled as negative relations: relation reliability on predicted mentions is conditional on a scored pair, and must be read alongside the separate mention recall measurements.

Calibration has two diagnostic fields, `Relation` (provided entities) and `ProposedRelation` (source-boundary queries, EXP-004). A field without fitting data is reported as uncalibrated, never given a stand-in confidence. There is no pointer, span or mention-confidence calibration, and no temperature for `FactOutputDecider`, `DuplicateFactDetector`, `SameEntityLinker` or `BoundaryPairScorer`.

Calibration episodes use the same native extraction/learned-head/mandatory-projection path as validation. Provided banks retain trusted canonical IDs without inventing complete types; proposed banks have unknown facts. Score exact selected raw spans, not alias unions. Relation readout excludes its own R commitment; hard rejection cannot replace the sampled predicate.

## Temperature and language rule

For a final categorical probability vector `p`, calibration is

`q_i = exp((log(p_i) - max_j log(p_j)) / T) / sum_j exp((log(p_j) - max_k log(p_k)) / T)`.

Exact zero probabilities stay zero. Fit one scalar per native ontology namespace and output field by minimizing mean categorical negative log likelihood. For a pair with a gold label set `G`, its target has mass `1 / |G|` at each label in `G`, so its loss is `-sum(log(q_g), g in G) / |G|`. Repeated evidence spans do not duplicate labels or weight a pair more heavily. The fitter searches `log(T)` between `log(0.01)` and `log(100)` using 96 golden-section iterations; identity is retained for flat objectives or if fitting fails to improve the objective. NLL reporting caps a zero-probability target's log loss at `-log(1e-300)`. The optimizer uses cached log probabilities and allocates no probability vector per objective evaluation.

Optional per-language fitting is enabled by default. Within a namespace and field, a language needs **at least 200 scored candidates, at least 20 top-label set hits and at least 20 top-label misses**. Otherwise it uses the namespace temperature. Eligibility uses native validation only. These counts are deliberately fixed before fitting; no test result chooses them. Missing or unknown inference language always uses the namespace temperature. The counts and temperatures are saved in `calibration.json`.

`CalibrationExample` holds split/native-validation metadata, namespace, language, script, source, field, probabilities and gold labels. `Calibration::apply` takes no mention confidence. Diagnostic temperatures never mutate model activations, refinement state or raw Fact decisions.

A namespace is input context, not guessed from whichever label won. `extract --namespace redocred --language en ...` selects it explicitly for a mixed-namespace bundle; a bundle with only one fitted namespace for the requested field can select it automatically. A field without validation calibration does not emit a calibrated confidence. Per-language calibration is optional at inference through `--language`; omitting language selects the namespace fit.

## Metrics and reliability tables

`calibration_report.json` contains raw and calibrated ECE, Brier, NLL and the full reliability bins, overall and by namespace, source, language, dominant Unicode script and output field. Script is counted from actual Unicode scalars, ignoring Common, Inherited and Unknown; ties use the first ISO 15924 code in lexical order. Text without a counted script is `Zyyy`. This is a **dominant-script** slice, not a language-to-script guess or a complete code-switching analysis.

ECE sorts candidates by top-label confidence and partitions them into `min(15, N)` equal-mass bins. Bin `i` spans sorted indices `floor(i*N/B)..floor((i+1)*N/B)`; sizes differ by at most one. Equal-confidence rows retain input order. Each bin reports candidate count, minimum and maximum confidence, mean confidence, top-label set-hit accuracy, and mean uniform-target mass. Primary `ece` is the candidate-weighted absolute difference between mean confidence and **uniform gold-target mass at the top label**. This matches the diagnostic fitting target, not the production union-event likelihood: `p=[0.5,0.5]` with both labels gold has zero primary ECE and Brier. Separately named `set_hit_ece` compares mean confidence with set-hit accuracy, where any gold co-label is a hit; this example has set-hit ECE 0.5. Another valid co-label is never treated as an incorrect class. Brier is the unnormalized multiclass sum of squared differences from the uniform gold-label-set target, averaged over candidates. Binary span Brier uses both Bernoulli classes under that same multiclass convention.

The fit report is labelled `native_validation_fit_in_sample`: it is a fitting diagnostic, not an unbiased held-out performance estimate. The metric API can report other splits without refitting, and records their actual split names. Different output fields have separate tables; pooled overall figures include every supplied scored field and are not a substitute for the relation-only tables.

## Bundle and JSON contract

`calibration.json` records format version **5** (earlier formats are rejected), fitting split/configuration, namespace/language/field temperatures, sample counts, NLL before/after and exact model-weight SHA-256. The writer seals calibration files in manifest checksums; the reader rejects malformed, altered or stale calibration rather than ignoring it. Saving new weights removes old calibration artifacts.

The posterior-policy fingerprint binds current native-v10 model/policy identity
and serialized config, including `guidance.energy_enabled`, exact K64 sampling,
actual layouts, source/schema identity, learned decisions, grounding and hard
constraints. Energy-on supplies local, bilinear and three supported structural
features to Fact; energy-off bypasses them. No soft-type coefficient or final
reranking remains. Energy toggles invalidate a fit; inference-only zeroing is not
retraining. Older-policy fits/checkpoints are never silently resumed/reused.
[Guidance](guidance.md) defines features and hard unknown-type handling.

In §9 relation JSON every EXP-004 fact carries `fact_probability` (the raw `FactOutputDecider` sigmoid), `raw_score` (the selected relation label's probability) and `calibration_status: uncalibrated_fact_head`; `confidence` is absent. Each fact also carries `subject_span` and `object_span`. Each entity group lists its member mentions under `mentions`, always present even for a single member, with the primary span first. The optional extraction report gives each slot `emitted`, `fact_probability`, `subject_span`, `object_span`, `boundary_selected_options` (subject and object: null for an observed role, the 65-option index for a learned role), `duplicate_representative`, `hard_constraint_repair`, the raw relation distribution and, when a diagnostic relation calibration exists, the calibrated one. Its optional `learned_heads` section lists the fact probabilities, the positive predicted duplicate and entity links, the mention groups, the duplicate representatives, and the hard repairs and limited-search queries. Source bytes and evidence offsets remain unchanged.

## Tests

Independent CPU checks cover analytic T=2 recovery, equal-mass ECE/Brier, multi-label diagnostic targets, strict split rejection, checksums/model identity, language fallback and policy binding. Malformed test/checked paths must never enter native-validation fitting.

Native inference assertions retain raw Fact/selected-label scores, absent JSON `confidence`, diagnostic-only temperatures, energy-policy invalidation and mandatory rejection without relabeling a committed sample. Temperature-only replay leaves emitted facts unchanged.

Energy off/on Fact sensitivity, disabled-rank gradients/RNG behavior and hard unknown/incomplete type regressions are described in [`guidance.md`](guidance.md). No fixed output threshold is fitted or tuned by calibration.

