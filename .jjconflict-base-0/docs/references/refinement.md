> **Historical A3 behavior, not the current native model.** The v6/K64 cutover removes
> `RefinementDecider`, retained markers, reversible actions, their objectives and the
> writing-call relation posterior. Current inference uses exact joint sampling and
> absorbing fieldwise commitment; see [joint_circuit.md](joint_circuit.md) and
> [a5_mentions_first.md](a5_mentions_first.md). The descriptions and results below are
> retained solely as history; old bundles cannot load as native v6.

# Retained answers and outcome-trained remasking

## Status and scope

EXP-004-A3 implements the user's 20 October 2026 direction: keep LED-style editable proposals and retained answers, but train remasking to predict whether hiding a field improves the next proposal. Native policy is `learned_output_heads_v3`. The existing production service/checkpoint has not been changed or restarted.

Every real slot receives **eight actual denoiser calls** in training, extraction and validation. The old settled head, frozen-slot computation and synthetic frozen-tail snapshots are removed. All four learned output heads remain. Source bytes, source-query coverage, encoder architecture, hard ontology rules and partial-label semantics are unchanged. This is a structured adaptation, not the published LED sampler, and no extraction-quality improvement has been demonstrated.

## What the papers establish

- [LED, arXiv:2610.23122v1](https://arxiv.org/pdf/2610.23122), §4 and Algorithms 1–2, separates an editable proposal from committed text. Its commitments are irreversible and use a fixed confidence sampler. Learned reversible acceptance here is an adaptation; extra lookahead passes are not imported as nested loops.
- [Diffusion Language Models as Open Quantum Systems, arXiv:2610.21672v1](https://arxiv.org/pdf/2610.21672), §4.2 and Appendices E.4/G, enables remasking from an onset until generation ends. Starting halfway through its 1,024-step unconditional generation gave tie-inclusive Qwen3-32B preference scores of 62.0%, 62.4% and 61.8% against the respective no-remasking runs. Early onset improved perplexity but increased repetition. These are not extraction accuracy measurements or evidence for starting at round four here.
- That remasking paper uses extra leave-one-out evaluations and no training. This implementation does not reproduce its sampler, onset constants or quantum formulation.

The former A2 head classified whether a field was wrong **now**. A round embedding did not turn those labels into evidence about action benefit. A3 instead learns next-call outcomes from the actions taken during training, including randomized alternatives.

## State and action order

The existing soft annotation/pointer proposal and normal convex updates remain. One rolling `RetainedAnswer` is separate from it:

| Tensor | Shape | Meaning |
|---|---|---|
| `filled` | `[B,M,4]` Boolean | Relation, subject span, object span or evidence has a retained value |
| `value` | `[B,M,11]` integer | Relation; four token/byte endpoint pairs; evidence start/end |
| `age` | `[B,M,4]` | Calls since acceptance/replacement, normalized by eight |
| `factor_stats` | `[B,M,72]` | Writing-call statistics selected by field |
| `relation_posterior` | `[B,M,R]` | Genuine writing-call relation distribution |

The 72 cached values are six fields × two factors × six statistics: top probability, top-two margin, entropy, NONE mass, probability L1 change and argmax change. Relation's second factor is zero. These supply real token/byte probabilities and entropies to retained boundary scoring and fact features; the earlier design's 18-value cache was insufficient. A compact snapshot omits the relation posterior. Per-round diagnostics reconstruct that posterior from the raw writing-call output rather than retaining eight copies.

Each call:

1. Read the current proposal, visible retained context and immutable supplied observations.
2. Run S1, fresh graph interaction, S2 and the raw heads on every real slot.
3. Run acceptance/replacement on pre-update retained features; apply the decisions.
4. After calls 1–7, rebuild features from the updated buffer and select keep/remask for the next call. Call 8 still accepts/replaces but has no outcome decision or remasking action.

Input priority is supplied observation, previous action's mask, retained value, ordinary soft proposal. A remask hides **both** the proposal field and any retained input for that field, without erasing the retained answer. The retained input becomes visible again unless remasked again. Four zero-initialized marker vectors `[4,H]` identify model-retained context; they never set external `observed` flags.

Subject/object/evidence retention is atomic over a complete span. Raw-byte ordering and UTF-8/owning-document legality are checked on device using source metadata built once; raw byte bounds share the `int(...)` index dtype (offsets beyond `i32` are rejected when the context is built). Supplied endpoints never become targets of an action.

- **Accept:** empty field, coherent choice, acceptance logit nonnegative.
- **Replace:** filled field, different coherent choice, replacement logit nonnegative.
- **Hold:** otherwise retain the value and its writing-call statistics.

There is no release/erase action. A wrong retained value can be hidden and replaced, but remains until a different proposal is accepted. Retention does not mean correctness or permission to stop computing.

## Learned module

`RefinementDecider` lives in `crates/dre-relations/src/remask.rs`; the root field is `refinement_decider`. Its shared trunk has two hidden layers of width 512, GELU, LayerNorm and dropout 0.1, plus eight round embeddings of width 512. Separate projections emit eight acceptance/replacement logits and twelve outcome logits, interleaved keep/remask for six fields.

The input contains the actual post-S2 query vector, round embedding and **112 features**:

- Existing 90 factor summaries, fact aggregates and observation flags.
- Six current visibilities.
- Four values for each retained field: filled, exact agreement, normalized age, current support for the retained value.

Relation support is its probability. Span/evidence support is the mean of endpoint token probabilities, not a joint span probability; exact agreement includes byte offsets. Acceptance sees pre-update features; outcomes see post-update features. That means **eight acceptance forwards and seven outcome forwards**, not one shared input reused incorrectly. Paired outcome rows start identically at zero, so an untrained greedy policy keeps. Acceptance uses ordinary initialization.

The module has `512H + 599060` parameters: 861,204 at H=512, plus `4H` retained-context markers in the denoiser. No extra hidden layer was added.

## Outcome objective and reproducible exploration

For each of relation, subject start/end, object start/end and evidence:

```text
q_keep(state, round, field)   = expected next-raw-proposal correctness after keep
q_remask(state, round, field) = expected next-raw-proposal correctness after hide
remask = q_remask > q_keep
```

Ties keep. Both arms predict the same next-call target. Neither is the current prediction's confidence, a final-F1 estimate or a guarantee of improvement.

Training independently flips each eligible action with probability **0.05** after calls 1–7. This is an engineering default, not a measured optimum or a paper-derived constant. Each arm has probability at least 0.05 conditional on the greedy decision. Independent flips avoid coupling one field's action to the absence of other exploratory actions. Extraction has no exploration.

`production_refinement_rng.rs` keys the separate stream by the persisted seed, update, logical example occurrence, document identity, local query slot, round and field. Physical padding/packing and evidence sampling do not consume it. Retry/resume reproduce actions. Config persists `refinement_exploration_probability`, `refinement_exploration_seed` and `refinement_exploration_seed_contract`; finite probabilities in `[0,0.5]` are accepted, including zero for greedy execution.

Only the **taken** action's logit gets BCE against the next raw proposal's correctness. The untaken arm has no fabricated label. Keep and remask each reduce over their own known weighted samples; an empty arm contributes zero. Retained final output is not the outcome target, because protection could conceal whether the raw proposal improved.

## Assignment, labels and gradients

Policy matching is computed from call 1, before the first action, and fixed for the episode. Content losses keep their existing call-8 assignment. Assignment disagreement is reported. This avoids choosing targets after observing an action's consequences, but a query that switches to another true fact may be wrong for its original target: these are assigned-target tracking labels, not whole-output factual correctness.

- Subject start/end share coherent whole-subject-span correctness; object start/end share whole-object-span correctness. Every valid raw-byte mention alternative counts. Never combine endpoints from different gold mentions.
- Evidence must match one complete annotated start/end pair.
- Acceptance uses current correctness. Replacement is positive when the new choice is correct and the retained one wrong, negative for the reverse, and unknown when both are right, both wrong or either unknown.
- Unknown/unrated fields and padding contribute exactly zero loss and gradient. Missing annotations are not negatives. Unmatched NO_RELATION supervision is limited to exhaustive Re-DocRED; explicitly rated negative pairs keep their existing supervision. Unknown role/evidence targets remain unknown even when relation absence is known.
- Raw content losses train all eight proposals, including proposals conditioned on incorrect retained values. Sampled actions and retained values/statistics are detached. Terminal source-feature paths remain differentiable.

The objective is a one-call, per-field expected outcome under the current acceptance and other-field action policies. Sparse labels, finite exploration, field interactions and changing policies limit its accuracy. Randomization supplies alternative-action evidence, not paired counterfactuals for each state or globally optimal timing.

## Protected final readout

A terminal head may **reject** a retained answer but cannot silently replace it.

- Empty fields use the final proposal and existing decoding.
- A retained subject/object remains an unobserved, scored role. In the existing 65-option layout, only its exact retained span and NONE are valid; retained NONE allows only NONE. The writing-call probabilities/entropies are genuine, not supplied-span constants. The scorer runs once at terminal training readout.
- Candidates must overlap at least one original source-token cover. Valid endpoint bytes can otherwise enclose only an uncovered gap, which has no source representation. Coverage intervals are merged once per candidate batch and queried without rescanning all tokens per candidate.
- Candidate loss marginalizes valid gold candidates. If none match a known gold span, loss is zero; a gold span outside the candidate set is **not** a NONE target.
- A retained positive relation fixes the fact label. `FactOutputDecider` consumes its stored relation posterior and may reject emission. Retained NO_RELATION has no fact row. Evidence retains its exact pair.
- Duplicate/entity heads and mandatory hard rules keep their jobs. Hard rules cannot relabel a retained positive fact; they may reject it. Supplied entity identities and offsets remain fixed.

The same assembled readout feeds training and extraction. All four output-head parameter sets remain trainable. Retained-vs-NONE and fact scores are not established as calibrated. Last-call acceptance can restrict a better unrestricted candidate combination. Writing-call statistics prevent fabricated certainty, but final hidden/source-query features still contain later context and are not independent evidence.

## Padding and numerical behavior

Inactive, invalid or fully hidden branches are selected to finite zeros **before** projections, matrix products, softmax, logarithms, entropy and losses. Boolean masks, not `0 × NaN`, remove invalid values. Real probabilities are not clamped to conceal a failure. Both source reads and graph interaction see fresh real slots; padded slots remain inactive. Coherence uses cached source metadata, with no per-round host readback for raw-offset ordering.

## Checkpoints and cost

Native loading requires `learned_output_heads_v3`. Explicit import is available through:

```sh
prod_train --import-v2 SOURCE_BUNDLE NEW_OUTPUT_DIRECTORY
```

The destination must be fresh and outside the immutable source bundle. The importer verifies the v2 manifest, preserves compatible module weights/parameter IDs, Adam tensors/scalars, loader position, token/LR schedule and recorded options, and writes `latest/` plus `refinement_import.json`. Only the replacement decider and retained-context markers are initialized; their optimizer states start fresh when gradients arrive. Ordinary v2 loading is rejected, not silently reinterpreted. There is no implicit warmup restart or training/service launch.

A pending v2 non-finite-gradient record is the one resume field that is not copied. It describes attempts by the retired architecture, and an exhausted record would stop v3 before its first update. The importer moves it to `refinement_import.json` (`source_pending_nonfinite_gradient`). The batch is not skipped: the unchanged loader makes the first v3 update recompute it with a fresh first attempt and one retry, and a second v3 failure still stops the run. Cumulative retry/failure counters stay in the resume state.

Additional retained storage is one `[B,M,R]` posterior and 91 per-slot Boolean/integer/float entries; it does not duplicate full source-token distributions. Training stores seven action masks and computes an extra first-call assignment. All-slot execution gives up early-exit savings, and the extra small-head forwards are real computation. CUDA throughput and extraction quality for A3 remain unmeasured.

## Verification — 20 October 2026

- Both affected packages and their test/CLI targets compile. The final focused CPU suite passed **217 tests**, with one GPU-specific case ignored and 67 other cases filtered. Two incidental architecture-count checks were removed; native import still exercises actual checkpoint compatibility.
- A standalone CPU run executed S1, the dense numerical graph oracle, S2, raw heads, the shared transition and terminal boundary scoring for eight calls. It observed seven outcome decisions, exercised a remasking intervention, preserved external observation flags and emitted no round-eight remask. It did not execute the encoder or the CUDA CSR kernel. The throwaway runner was removed afterwards.
- The actual `prod_train --import-v2` command imported a generated native v2 source into a fresh directory. It preserved step 77, 450,000 consumed tokens, the loader and schedule, and a learning rate of 0.00011394766236162749; retained 18 Adam tensors and 18 scalars; removed old-head state. The full-state regression additionally checks compatible weights/moments and the subsequent Adam update.
- Local Vulkan `extract` failed because the required plane/subgroup operations were unavailable. The local `gpu_probe` independently encountered the same backend capability limitation in reduction. No backend fallback was added.
- Spark CUDA: the first 5-update trial from the v3 import of production step 5726 failed before an update with an integer `DTypeMismatch` in `SourcePointerContext::coherent_choices` (I64 raw bounds mixed with backend index tensors; CPU ndarray tolerated it). Raw bounds now use the shared `int(...)` index dtype; offsets beyond `i32` are a construction error. `exp004_coherent_choices_accept_complete_argmax_spans_cpu` and the ignored `_cuda` variant pass (the CUDA variant failed before the fix). The repeated trial completed 5 finite CUDA updates, including the batch on which v2 had failed twice (norm 15.31, no retry), and a native validation (proposed F1 0.0622). Production training started from the same import; see `docs/benchmarks/prod_training.md`.

Implementation entry points: `remask.rs`, `diffusion_scheduler.rs`, `training_query_chain.rs`, retained paths in `denoiser.rs`/`pointer.rs`, `boundary_pair.rs`, root `production_remask_targets.rs`/`production_query.rs`, `learned_output.rs`, `extract/rounds.rs`, and `production_import.rs`.
