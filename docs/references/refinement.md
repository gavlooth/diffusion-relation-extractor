# Structured refinement: current implementation and planned changes

## Current implementation — EXP-004-A2

The 2026-10-19 approved amendment replaces the hand confidence-adaptive/regret/stopping policy with a jointly trained `RemaskDecider`. Production extraction, validation and joint training use an eight-round horizon. There is no `AdaptiveConfig`, `RefinementPolicy`, `StopTracker`, fixed delayed start, change threshold, margin threshold or consecutive-stability rule in this policy.

## Six fields and actual model inputs

Field order is **relation, subject start, subject end, object start, object end, evidence**. Every boundary has a whole-document token-plus-NONE distribution and an output-only local-byte distribution. Evidence has separate start/end distributions. Relation has one categorical distribution. The current inputs are probabilities from the actual round's raw heads; supplied boundary token values and raw-local byte offsets replace predicted values exactly. `NONE` mass is present for relation/NO_RELATION and source-token distributions, not for byte offset zero or evidence.

For each categorical factor, the head receives six FP32 statistics:

1. top probability;
2. top-two margin (the sole probability for a one-class domain);
3. Shannon entropy;
4. NONE mass where that factor has NONE, otherwise zero;
5. L1 change from the preceding round;
6. whether its argmax changed.

On the first round the last two statistics are zero: no earlier prediction exists. There is no special first-round stopping restriction or remasking delay. The round embedding supplies timing information, but the current wrong-now labels do not supervise whether remasking improves a later answer.

Supplied boundary factors select exact `[top probability 1, margin 1, entropy 0, NONE mass 0, L1 change 0, argmax change 0]` summaries before any fact-level reduction or controller input. Computed prediction summaries never contribute for those factors. Unobserved entropy uses the shared exact `-sum(p * log(p))` definition with zero-mass terms selected out: the logarithm sees one instead of zero only on the unused zero-mass branch, which also has zero gradient. Positive masses are not clipped, and invalid probabilities are not hidden.

The ordered layout is six fields × two factors × six statistics = **72 values**. Relation's unused second factor is zero. The other eleven factors are real distributions. Twelve cheap fact-level summaries are appended: product of top probabilities; minimum top probability and margin; mean/maximum entropy; maximum/summed NONE mass; mean/maximum L1 change; mean/maximum argmax-change indicator; observed-field fraction. Six observed-field flags complete a **90-value feature vector**. None of these features comes from `FactOutputDecider`, and no terminal output head is evaluated inside the refinement loop.

The shared trunk receives these 90 values, the actual post-S2 `head_norm` query hidden vector, and a learned **512-wide round embedding**. It uses the existing `LearnedOutputMlp`: two hidden layers of 512, GELU, LayerNorm and dropout 0.1. One linear projection produces six remask logits and one settled logit. Global row tiling/padding uses the shared `output_row_logits`; there is no neural forward per slot or document.

`RemaskDecider::new(H, 8, device)` has an input width of `H + 602` and exactly `512H + 581127` parameters (843271 at H=512). This includes the 8×512 embedding, both hidden biases and normalization scale/bias pairs, and all seven output biases.

## Decisions and normal updates

A logit at least zero is sigmoid probability at least 0.5. Remask decisions are masked out for supplied fields and inactive/padded queries. The normal convex update remains `Z' = (1-eta) Z + eta softmax(logits / temperature)` and normal visibility gain remains `1 / K_diff`. A chosen masked field's visibility is then set to zero; an unchosen field keeps the normal gain. Its distribution is not reset or hardened. The four supplied boundary distributions, their visibility of one and their observed byte offsets remain unchanged.

`advance_with_remask` is the shared normal-update/action controller used by training and extraction. It accepts the real active mask, makes only invalid rows finite **before** categorical normalization, then restores every inactive state value by boolean selection. It never merges masked logits arithmetically: `0 * -inf` would produce NaNs. Real-document source/UTF-8 masks are unchanged.

`RemaskFrame::from_output` and `RemaskDecider::evaluate_round` likewise zero invalid logits before softmax, and zero invalid probabilities afterwards. Invalid hidden rows are zeroed before the MLP. This matters especially for evidence, which has no NONE class and can have an entirely `-inf` padded row. Unknown targets are selected out before nonlinear BCE, not multiplied by zero after a NaN-producing operation.

## Training: all eight rounds, own decisions

`AnnotationDenoiser::joint_query_forward(inputs, schedule, config, decider, no_relation)` requires `schedule.steps == 8`. It runs every real slot through all eight actual denoiser/decider rounds, applies the decider's own remask decisions, and records settled logits without stopping. The retired `refinement_chain_steps` knob is removed. The existing `detach_between_steps` option applies both to the next annotation input and to previous-round posterior summaries.

When `detach_between_steps` is true on an autodiff device, the normal update and visibility resets run on native (non-autodiff) handles **before** the resulting next-state constants are lifted back to the autodiff device. This avoids registering an update graph that no training loss uses; detaching after the update would leave its unused tape entries until backend cleanup. Saved post-action state values, observed raw-byte offsets and padding are unchanged. Actual denoiser outputs, controller logits and feature tensors retain their original gradient paths for the eight-round losses. With the option false, the complete differentiable state transition remains unchanged; non-autodiff execution also keeps its original path. This is an unused-tape reduction, not a measured GPU-memory or throughput improvement.

Root supervision supplies separate remask and settled BCE terms:

- A matched, known field is remask-positive when its current categorical decision is wrong and negative when correct. The current implementation compares boundary endpoints separately against the first stored alternative; it does not implement the intended coherent-span/all-valid-mentions comparison. Evidence matches a complete annotated start/end pair. The planned change below replaces the boundary comparison and the wrong-now remasking objective.
- Supplied fields are not remask-supervised.
- Settled is positive only when every field is known correct now and remains known correct through round eight under this same rollout. A known wrong field makes the target negative; absent that, any unknown field makes the target unknown.
- Unknown/unmatched queries on partial sources contribute no invented negatives. Exhaustive unmatched Re-DocRED queries supply only the known NO_RELATION target; their boundary/evidence labels remain unknown.

The root training owner applies its document-level reduction and separate field/settled terms. `RemaskDecider::loss` is a flat seven-output known-weight BCE helper, with exact zero loss and no head gradients when every target is unknown.

## Extraction: active-only execution and exact freezing

`run_pointer_with_remask_hooks` gathers only active slots before query assembly, both global source reads, graph projections and output heads. The small remask MLP is called once over the global active-slot list, not separately per row. Original graph edges are retained; stopped neighbors provide their cached keys/values without new projections.

After a learned settled decision, the slot's complete annotation/pointer state and every last output are frozen, including the actual post-S2 normalized `PointerStepOutput.hidden`, relation/evidence logits, all token/byte logits and byte queries, observed offsets, feature summaries and categorical choices. `select_assign(Assign)` and boolean selections preserve masked `-inf` values exactly. There is no reconstructed hidden state or extra denoiser pass. The episode performs no more neural work after all real slots settle, and never exceeds eight rounds.

The returned `ScheduledPointerOutput` includes actual `slot_steps`, first learned `settled_rounds` (`None` when only the hard horizon ended execution), `average_steps`, final output and a `rounds` trajectory. `RefinementRound` retains raw output, post-action annotation/pointer state, remask logits, actual active/action masks, the exact 90 input features, observed flags, and eleven integer argmax choices. Integer order is R, SS token/byte, SE token/byte, OS token/byte, OE token/byte, evidence start/end. Stopped slots retain their last values; later readout-only snapshots have zero active/action masks.

The trajectory covers all eight readouts even if neural execution exits earlier: later snapshots reuse the unchanged state without another encoder, denoiser or remask forward. Validation can stack these snapshots across the batch/round axis and evaluate the four terminal learned output heads together. This supplies strict proposed F1 by round, remask rates by field/round and settlement telemetry from the same episode. Training still evaluates those terminal head graphs only at the final round.

The real non-production annotation-only primitive is `run_annotation_with_hooks`; it has normal updates and no learned stopping. It does not retain a deprecated policy enum or hand-adaptive branch.

## CPU acceptance

No owner build, test, formatter or GPU job was run for this amendment. The central EXP-004 gate subsequently passed all34 selected cases in `runs/exp/exp004-heads-20261019/cpu-dirty-padding.json`, including the additional inactive-value regressions below and the selected settled-state/eight-round/immutable-readout checks.

`remask::tests`:

- `exp004_remask_factor_summaries_match_f64_and_observed_layout_cpu`
- `exp004_remask_round_embedding_changes_output_and_receives_gradients_cpu`
- `exp004_remask_unknown_loss_has_no_head_gradients_cpu`
- `exp004_remask_padded_nan_and_masked_evidence_do_not_poison_known_gradients_cpu`
- `exp004_remask_provided_factor_constants_and_gradients_cpu`
- `exp004_cuda_remask_provided_onehot_features_and_controller_gradients_are_finite` (CUDA; authored for central Spark execution)

`diffusion_scheduler::tests`:

- `exp004_remask_resets_only_chosen_unobserved_fields_and_freezes_padding_cpu`
- `exp004_settled_slots_keep_entire_state_hidden_and_masked_outputs_cpu`
- `exp004_training_executes_all_eight_real_network_rounds_despite_settled_cpu`
- `exp004_round_readouts_are_immutable_and_hard_maximum_is_eight_cpu`

The chain tests use actual query assembly, S1, graph interaction, S2, normalization and output heads, not a mock iteration callback. Core CPU tests use a `cfg(test)`-only exact dense CSR attention oracle, including cached stopped-neighbor keys/values for active queries. Production remains on fused CSR attention. Fixtures include packed documents, an empty-query physical row, padded queries and genuine out-of-document `-inf` logits. No runtime CPU graph fallback is introduced.

## Historical evidence is not evidence for this head

The former A8 hand-adaptive pilot/report remains a historical pre-EXP-004 artifact at `runs/refinement-pilot-a8-report.json`: sixteen native KLUE/REDFM validation documents, zero true positives for either old policy, and an interrupted CUDA-700 training pilot. Those measurements and earlier seven-test GPU results do not test the learned RemaskDecider, its settlement target or the current eight-round trajectory. Current smoke/validation results are recorded by the central EXP-004 owner after the assembled implementation is verified.

## Padding selection and unused branches

Padding is selected out before projections, normalization, nonlinear features and weighted reductions; multiplying an ignored value by zero is not equivalent when that value is NaN or infinite. The denoiser removes invalid source positions before bank projection and zeros projected padded keys/values. Query assembly selects out padded pairs, padded state and zero-visibility distributions before their matrix products, uses step zero for padded embedding lookups, and zeros padded queries before graph interaction and padded head outputs afterwards. The supplied-pair baseline uses the same source/query selection rule. Exact visibility endpoints exclude the unused mask/expected-value branch before mixing.

The shared normal distribution update preserves the original convex formula for `0 < eta < 1`. At `eta = 1`, it returns the prediction without evaluating an unused old-state term. Its lower-level `eta = 0` endpoint returns the old distribution without normalizing unused logits; production schedule validation still requires `eta > 0`. Observed pointer predictions are selected out before posterior normalization, and remask/active/observed decisions use boolean conjunction rather than numeric mask products. Genuine real-field logits and supervised targets are not clamped.

The delegated encoder-mixer audit applies the same rule to local attention and source/relay inputs before projection and to RoPE padding before its pairwise products. GDN input/gate preparation removes padding before projection, and the actual causal short convolution selects inactive shifted values out before multiplying its learned weights. Padded recurrent results are removed before output normalization/projection. CPU attention tests use the existing tensor oracles under `cfg(test)` only; no production CPU scan or attention substitute is introduced.

Additional CPU regressions passed1/1 each in the central gate:

- `exp004_denoiser_nan_source_and_query_padding_preserves_eight_round_outputs_and_gradients_cpu`
- `exp004_zero_visibility_and_nan_query_state_padding_have_finite_actual_gradients_cpu`
- `exp004_baseline_nan_source_and_pair_padding_preserves_outputs_and_gradients_cpu`
- `exp004_normal_update_eta_endpoints_ignore_unused_nan_operands_and_gradients_cpu`
- `exp004_remask_observed_nan_predictions_and_padded_flags_have_finite_actual_gradients_cpu`
- `exp004_remask_onehot_zero_singleclass_and_change_features_have_finite_gradients_cpu`
- `local_attention_nan_padding_outputs_and_gradients_cpu`
- `relay_attention_nan_source_and_document_padding_outputs_and_gradients_cpu`
- `gdn2_causal_depthwise_nan_padding_preserves_values_and_actual_gradients_cpu`

The chain, baseline and attention fixtures compare clean and NaN-padded values and actual parameter/input gradients. The GDN CPU test exercises the production short-convolution tensor producer, including learned-weight/input gradients and an independent f64 value reference; it does not pretend to execute the GPU-only full recurrence. These repairs address concrete invalid-value propagation sites, not a demonstrated cause of the history-dependent native-validation failure. GPU memory, throughput and full-history validation effects require central measurements.

## Active-slot index contracts

Active host IDs and graph neighbours always index the original flattened `B * M` slot axis; compact denoiser rows have `K` slots only after gathering. Graph key/value caches retain all `B * M` rows. Before uploading active IDs or CSR arrays, host-only debug assertions check target ranges, signed-index representability, unique ordered assignments, per-row ownership and CSR offsets. Shape guards cover compact state/history scatter, cached-round views, source banks and training/inference layouts; host round IDs are checked against their embedding tables. Source-query subject/object IDs of `-1` are annotation sentinels, not gather indices: pointer-mode query assembly uses its boundary fields, while supplied-pair gathers use the separately constructed entity-index pairs. These checks add no tensor-data transfers or default GPU readbacks. The audit found no incorrect host index producer in these paths, so it adds no invented failure regression and makes no causal assertion about the illegal-address failure.

Training boundary losses begin with the original `4 * B * M` field-query axis and the `B * (T + 1)` source-token axis, then deduplicate the queried rows and remap boundary references into compact query/source axes. Host-only debug checks cover the pre-conversion signed-index limits, original and compact ranges, byte gathers, pointer document-field groups, mention boundary/group reductions and known relation/evidence selectors before device operations. The default zero pointer groups are never consumed when there are no loss documents. Per-document assignment caches retain query-major selected-score counts, unique ordered class IDs and matching context/query dimensions. They normalize over every model class before selecting annotated columns; full relation/token normalization can therefore require a large temporary even when host transfers are sparse. The score-readback allocation site alone does not identify a corrupting kernel. The training-only audit found no exact invalid producer here and introduces no query/key/loss reduction or probability suppression.

## Dense S1/S2 attention masks

Both sparse global reads use the shared `read_weights` factory. Its logical outside mask `[B, C, T]` is expanded and physically materialized as `[B, heads, C, T]` before `mask_fill` and softmax; flattening and restoring the shape removes zero-stride head broadcasts, as in relay attention. The same full mask is retained by autodiff for backward. This preserves every query and key, the exact mask values, FP32 scores and normalization; it is an explicitly requested layout safeguard, not an identified cause of the step-5438 training failure.

Authored targets: `exp004_s1_s2_eight_head_masks_are_dense_and_read_gradients_match_oracle_cpu` and `exp004_cuda_s1_s2_dense_masks_preserve_full_read_values_and_gradients`. They use eight heads of width 64 with different per-row/per-query document intervals, check full logical mask values and physical strides, and compare actual read outputs and all Q/K/V gradients against an independent dense-mask tensor oracle; values also have an independent f64 reference. The CUDA target checks resolved mask storage size and contiguity. No owner builds, tests or GPU jobs were run.

## Planned change — LED-style retained answers and outcome-trained remasking

Status: implementation plan, not current runtime behavior. The user requested LED-style refinement and then clarified that the proposal/retained-answer design should stay while remasking changes from detecting errors to predicting whether the action improves the next proposal. The running EXP-004 training job, checkpoints and configuration are unchanged.

### What the papers establish

- [LED, arXiv:2610.23122v1](https://arxiv.org/pdf/2610.23122), §4 and Algorithms 1–2, separates an editable proposal from committed text. Its commitments are irreversible and use a fixed confidence sampler; learned reversible acceptance is our structured adaptation, not the published algorithm. LED's extra lookahead passes are not imported as nested loops.
- [Diffusion Language Models as Open Quantum Systems, arXiv:2610.21672v1](https://arxiv.org/pdf/2610.21672), §4.2 and Appendices E.4/G, enables its remasking rule from an onset until generation ends. Starting halfway through its 1,024-step unconditional generation gave tie-inclusive Qwen3-32B preference scores of 62.0%, 62.4% and 61.8% against the respective no-remasking runs. Early onset improved perplexity but increased repetition. These are not extraction accuracy measurements or evidence for starting at round four here.
- That remasking paper uses extra leave-one-out evaluations and no training. We borrow the distinction between current confidence and the consequence of an edit, not its sampler, onset constants or quantum formulation.

The existing head answers “is this field wrong now?” A round embedding cannot turn those labels into evidence that remasking helps. The planned head compares expected next-proposal correctness after keeping versus hiding the field. It learns from actions actually taken during training, including randomized alternatives; it does not observe both outcomes for the same state or guarantee an optimal final eight-round answer.

### Remasking objective and action order

For editable field `f` after call `k`, estimate two probabilities:

```text
q_keep(state, k, f)   = P(next raw proposal is correct | keep visible)
q_remask(state, k, f) = P(next raw proposal is correct | hide for next call)
policy_remask        = q_remask > q_keep
```

Equal predictions choose keep. These are learned outcome estimates, not the current field's confidence. Both arms predict the same next-call target, so their difference estimates improvement relative to keeping. They do not estimate final relation F1 or the best action sequence.

The order within an episode is:

1. Run the denoiser on the current proposal, retained context and visibility.
2. Read the new raw proposal; acceptance/replacement may update retained values.
3. Build remasking features from that updated buffer and the current raw proposal.
4. After calls 1–7, select keep/remask; the action affects call `k+1`. After call 8, only acceptance/replacement and final readout remain.

Remasking hides both the provisional field and any retained value used as input for that field. It does **not** erase the retained answer or change external observations. Otherwise, remasking a retained field would do nothing. The raw next-call proposal supplies the outcome target; the protected output does not, because retention could hide whether the proposal improved.

The six action fields remain relation, subject start/end, object start/end and evidence. Each has a keep/remask pair of logits. Subject start/end share a coherent whole-subject-span outcome, and object start/end share a whole-object-span outcome; correctness never combines endpoints from different gold mentions. Evidence likewise uses a complete start/end pair. All valid raw-byte mention alternatives of the assigned entity count as correct. Supplied endpoints are fixed, not action targets.

### Learning from actions taken

- Training flips each eligible policy decision independently with probability **0.05** after calls 1–7. This is an explicit engineering default, not a value from LED or QIR and not a measured optimum. Each action therefore has probability at least 0.05 given the policy decision. Independent flips keep the distribution of the other sampled field actions the same for either arm; a single-flip-per-slot rule would couple them.
- Sampling uses a separate reproducible stream keyed by the recorded update/example occurrence, document, slot, round and field. Padding, packing order and unrelated evidence sampling must not consume this stream. Save the exploration setting and reproduce the taken actions on retry/resume. Extraction has no exploration.
- Record the policy action, taken action, flip flag, and the exact pre-action buffer/visibility features. Train BCE on **only the taken action's logit**, using the next raw proposal's known correctness. The untaken arm has no fabricated label. Reduce each arm over its own known weighted samples before combining the arm losses; an empty arm contributes zero.
- The target assignment for these outcome losses comes from call 1, before the first action, and remains fixed for the episode. Content losses retain their existing final-call assignment. This avoids selecting outcome targets based on the actions being judged, but introduces a query-identity limitation: a proposal that switches to another true fact can be wrong for its initially assigned target. Report this as target tracking, not whole-output factual correctness.
- Unknown/unrated fields and padding contribute exactly zero loss and gradient. A missing annotation is not a negative. Unmatched queries receive NO_RELATION supervision only on exhaustive Re-DocRED; explicitly rated negative pairs retain their existing negative supervision. Unknown role/evidence targets remain unknown even when the relation is known absent.
- Content losses continue to train every raw proposal, including proposals conditioned on an incorrect retained answer. Hard sampled decisions are detached; there is no invented gradient through an action or through gold target construction.

The estimand is a one-call, per-field expected outcome under the current acceptance and other-field action policies. Field and graph interactions, finite exploration, changing policies and sparse positive outcomes limit its accuracy. Randomization supplies alternative-action evidence, not paired counterfactuals for each state. No claim of globally optimal timing, final-F1 improvement or a learned equivalent of QIR's onset follows without observed results.

### Proposal and retained-answer state

Keep the existing soft annotation/pointer proposal and normal convex updates. Add one rolling `RetainedAnswer`, with four decision fields: relation, subject span, object span and evidence span.

| Tensor | Shape | Meaning |
|---|---|---|
| `filled` | `[B,M,4]` Boolean | A model-chosen value is retained |
| `value` | `[B,M,11]` integer | Relation; four token/byte endpoint pairs; evidence start/end |
| `age` | `[B,M,4]` | Calls since acceptance/replacement, normalized by eight |
| `factor_stats` | `[B,M,72]` | Writing-call factor statistics, selected by field when written |
| `relation_posterior` | `[B,M,R]` | Writing-call relation distribution, not an invented one-hot confidence |

An empty buffer contributes no input. Supplied boundaries remain separately observed and immutable. Filled fields supply gathered source/label embeddings and exact byte-offset features, plus four zero-initialized learned marker vectors `[4,H]` identifying model-retained context. They never set external `observed` flags. Input priority is: supplied observation; previous action's mask; retained value; ordinary soft proposal. A retained field hidden for one call becomes visible again on the next call unless remasked again.

Acceptance and replacement operate on complete subject/object/evidence spans. A role is eligible only when both endpoints are NONE or both describe an ordered valid span in the owning document. Ordering uses actual raw offsets and valid UTF-8 boundaries, not assumed token/byte lexicographic order.

- **Accept:** when empty, store the current coherent choice if its acceptance logit is nonnegative.
- **Replace:** when filled and the current coherent choice differs, replace only if its replacement logit is nonnegative.
- **Hold:** otherwise leave the value and its writing-call statistics unchanged.

Acceptance targets are current correctness against the fixed policy assignment. Replacement has a positive target when the new choice is correct and the retained choice wrong, a negative target for the reverse, and no target when both are correct, both wrong or either unknown. These are comparison labels, not causal action-benefit labels. A wrong retained value can be hidden and replaced; there is no additional release/erase action.

### Learned modules and execution

Replace `RemaskDecider` with `RefinementDecider`. Retain the existing two hidden layers of width 512, GELU, LayerNorm and dropout 0.1, plus eight round embeddings of width 512. Use two projections: eight acceptance/replacement logits and twelve keep/remask outcome logits.

The shared trunk receives the actual post-S2 query vector, the round embedding and **112 features**: the existing 90 summaries/observation flags; six current visibilities; and four values per retained field (`filled`, exact agreement, normalized age, current support for the retained value). Relation support is its probability; span/evidence support is the mean of the two endpoint token probabilities, explicitly not a joint span probability. Exact agreement includes the bytes.

Run the acceptance projection on the pre-update buffer features, apply its decisions, then run the outcome projection on features rebuilt from the updated buffer. Sharing weights does not mean pretending these are the same input. This requires **eight acceptance forwards and seven outcome forwards**, but still exactly **eight denoiser calls**. Initialize paired outcome rows identically at zero so the untrained policy ties and keeps; training exploration supplies both actions. Acceptance uses ordinary initialization, not a hand-biased acceptance threshold.

Derived module size is `512H + 599,060` parameters (861,204 at `H=512`), plus `4H` retained-context marker parameters. The hidden depth is unchanged; the new capacity is in the inputs and separate decision outputs, not another hidden layer.

One shared rollout serves training, extraction and validation. Every real slot receives both global source reads and fresh graph interaction in every call. Remove the settled head, frozen-slot execution, stale neighbour caches and synthetic frozen-tail readouts. Encoder/source banks are still computed once. “Retained” does not mean “correct” or “stop computing.”

Existing raw proposal/content losses remain on all eight calls. Terminal heads run on the final readout described below. Round-eight acceptance can retain or replace the last proposal; round-eight remasking has neither an action nor a loss.

### Final readout preserves the four learned output heads

The rule is: **a terminal head may reject a retained answer, but cannot silently replace it with another value.**

- Empty fields use the final proposal and existing decoding.
- A retained subject/object remains a *scored*, unobserved role. In the existing 65-option `BoundaryPairScorer` layout, only its exact retained span and NONE are valid; a retained NONE uses only the NONE option. Source pooling/width features are computed normally. Pointer probabilities and entropies come from the writing-call statistics, not fabricated supplied-span constants. The scorer still runs once per episode.
- Preserve the scorer's supervision rule: marginalize over valid gold candidates; if no candidate matches a known gold span, give zero candidate loss. A gold span outside this restricted candidate set is **not** a NONE target. The raw boundary losses and acceptance/replacement losses continue to teach the missing correction.
- A retained non-NO_RELATION label fixes the fact label. `FactOutputDecider` consumes its stored relation distribution and genuine candidate features, and may decline emission. It cannot select another relation. A retained NO_RELATION supplies no fact row; the proposal can still replace it in later calls.
- Retained evidence supplies its exact pair. `DuplicateFactDetector`, `SameEntityLinker` and hard ontology constraints retain their jobs. No source text or source offsets are generated or rewritten.

The same assembled readout feeds terminal training and extraction. All four output-head parameter sets remain trainable; model-retained spans never enter the externally supplied-span bypass. Retained values/statistics are detached, while ordinary terminal source-feature paths remain differentiable.

Readout limitations: the retained-span/NONE probability is not established as calibrated, especially because a wrong retained span with no gold candidate gets no boundary-scorer loss. Last-call acceptance can also lock in an argmax span where the unrestricted candidate scorer would have selected a better combination. Writing-call statistics prevent substituting fabricated certainty, but final hidden/source-query features still contain the later context; they are not independent evidence. Preserve these distinctions in reporting. Cached factor probabilities must use exactly the same document/UTF-8 masks and normalization as the terminal candidate producer.

### Cost, migration and implementation order

The additional retained storage is one rolling `[B,M,R]` relation posterior plus 91 per-slot Boolean/integer/float entries. It does not duplicate full source-token distributions. Compact per-round choices/actions/statistics support losses and readouts; do not retain eight copies of the relation-posterior cache. Training also stores the seven sampled action masks and performs the extra first-call target matching. The two small-head evaluations per decision are real additional work. Full-slot extraction gives up potential early-exit savings; neither paper establishes this adaptation's speed or quality.

Use policy marker `learned_output_heads_v3` for the implementation. Strict native loading must not silently reinterpret a v2 checkpoint. Provide an explicit manifest-verified import into a new output directory: preserve compatible encoder, pair, denoiser, pointer, energy and four output-head weights and Adam moments; remove the old remasking module/state; initialize the replacement module and marker vectors with fresh optimizer state. Preserve the source loader position, token/LR schedule and learning-rate groups. No implicit warmup restart. Persist the exploration setting and seed contract with the new policy and update calibration/checkpoint fingerprints.

Implementation order and owners in the code:

1. **State and common rollout:** `crates/dre-relations/src/{diffusion_scheduler,training_query_chain,denoiser,pointer,graph}.rs`. Introduce the retained input separately from observations, effective masking and eight live calls. Remove obsolete active-only/frozen-state paths after every caller moves.
2. **Decisions and labels:** replace `remask.rs`'s old head contract; update `src/train/{production_remask_targets,production_query}.rs`. Add acceptance/replacement, paired outcome logits, the independent action stream, first-call policy assignment and coherent all-mention targets. Record how often policy and content assignments differ.
3. **One terminal readout:** `crates/dre-relations/src/boundary_pair.rs`, `src/learned_output.rs`, `src/train/production_learned_heads.rs`, `src/extract.rs` and `src/extract/rounds.rs`. Preserve genuine confidence features, learned rejection, partial-label rules and immutable offsets.
4. **Complete the cutover:** model/configuration, import/checkpoint bundle, parameter inventory, gradient-loss diagnostics, guidance callers, calibration identity, validation reporting and existing behavior checks must use the new contract. Remove obsolete settled losses/metrics rather than keeping compatibility aliases. Update the runtime specification and reference documentation when implementation lands, not before.

Required observable invariants are eight actual calls, identical transition rules in training/extraction apart from dropout/exploration, untouched supplied observations, retained values changed only by acceptance/replacement, masks that really hide retained context, only taken-arm outcome supervision, zero unknown loss, and terminal rejection without unapproved substitution. This document records the design; no implementation, performance result or training restart is implied.
