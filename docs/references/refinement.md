# Learned remasking and settlement — EXP-004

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

On the first round the last two statistics are zero: no earlier prediction exists. There is no special first-round stopping restriction or remasking delay; the learned round embedding supplies timing information.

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

- A matched, known field is remask-positive when its current categorical decision is wrong and negative when correct. Boundary token and conditional-byte choices must identify the same coherent gold span; evidence must match one complete annotated start/end pair.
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
