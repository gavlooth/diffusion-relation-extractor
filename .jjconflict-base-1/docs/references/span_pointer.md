# Source-boundary pointers (M10, EXP-004)

> **Historical implementation record through A4.** Controller names, raw token losses and eight-call regression descriptions below record the earlier implementation. For current endpoint-wise absorbing commitment, conditional-byte-only pointer loss, joint token likelihood and A5 call layouts, use [`joint_circuit.md`](joint_circuit.md) and [`a5_mentions_first.md`](a5_mentions_first.md). Source/UTF-8 coordinate conventions remain unchanged.

Normative source: `docs/SPEC.md` v1.3 with the recorded deviation EXP-004 (§0.1 mode 2, §1.3, §5, §6.2, §6.2.1,
§6.4 D, §8.1); deviation record and acceptance tests: `PLAN.md` §3 EXP-004, M10 and §7 (`exp004_*`). This is the
spec's discriminative source-pointer adaptation, not a text-generation implementation. No backbone layer, text
decoder or second sparse-attention algorithm is introduced; the encoder and `SparseGlobalAttention1/2` are
unchanged.

EXP-004 (approved by the user, 18 October 2026) replaced the span proposer, its trainable joint scorer (EXP-002),
the 64/96 candidate cap and the old masked-pointer mode over a span bank. Those paths, options and tests no longer
exist; see "History" below. The provided-entities mode is unchanged.

## Documents and boundaries

`SourcePointerDocument { row, document, first_token, text, token_offsets }` describes one document of a packed
row: its first token position, its original UTF-8 text and the raw half-open byte offsets of each token piece.
`SourcePointerContext::new(plan, h_final, docs, none_embedding)` builds the pointer context once per batch:

- Token axis: every valid source token of the slot's document plus `NONE` at index `T` (`[B,M,T+1]`); positions of
  other packed documents and padding are masked.
- Byte axis: `L` = longest raw piece cover in bytes + 1, with no truncation. For a chosen piece, every raw UTF-8
  character boundary `0..=len` inside its cover is legal (including offset 0 of an empty byte-fallback piece);
  other classes are masked. `NONE` is token `T` with byte 0.
- The context exposes `compact(row, indices)` for the active-slot scheduler, `span_endpoints(row, doc, start, end)`
  (sorted, coherent exact token/byte alternatives of a gold mention) and endpoint → raw byte offset
  helper used by decoding. Every decoded offset slices the immutable source on a character boundary; surfaces are
  sliced from the source, never generated. Relays, padding and NFC views are never pointer targets.

## Heads

`PointerHead` has four token heads, indexed by `SUBJECT_START`, `SUBJECT_END`, `OBJECT_START`, `OBJECT_END`, and
four in-piece byte heads. Each token head scores the slot's post-`S2` query against every source token feature plus
`NONE`; every query scores the whole document (no window, no key sampling, no shortlist). The end query adds the
soft start embedding, so a span is scored start-then-end and never as a `T×T` matrix. Byte logits combine the byte
query and the chosen token's feature with sinusoidal per-offset features. `PointerLogits` carries
`token: [Tensor<3>; 4]` (`[B,M,T+1]`), `byte: [Tensor<3>; 4]` (`[B,M,L]`, conditioned on the token argmax) and
`byte_queries: [Tensor<3>; 4]`. `PointerHead::byte_logits` takes arbitrary query/index pairs `[B,K,h]`/`[B,K]`,
so training can score bytes conditioned on gold tokens independently of the slot plan.
For real queries, token logits outside the query's source document are `-inf`. Physically padded queries have
exactly zero token and byte logit rows. The full-source factorization reference checks both cases before its
value and gradient comparisons.

`PointerState` holds the four token distributions, visibility and observation flags `[B,M,4]` and the observed
byte offsets. Field inputs to the next refinement round are `(1-rho) E_MASK + rho Σ_t Z_t H_final[t]`
(`NONE` has its own embedding). Observed fields keep `rho = 1` and never change.

The provided-entities mode runs the same four fields, all observed and fixed to the token and in-piece offsets
of the first mention of each supplied entity; its pair features keep all-mention pooling, outputs keep the
supplied entity IDs and mention alternatives, and trusted entity facts and type masks apply in every round.
There is no separate entity-bank pointer branch.

## Queries

In the end-to-end mode slots are relation queries, not entity pairs. `SourceQueryConfig { minimum: 64,
density_numerator: 10, density_denominator: 29 }` (`denoiser.source_queries`, checked by `validate()`) gives
`count(T) = max(64, ceil(10·T/29))` per document with an exact integer ceiling and no upper cap: 177, 707 and
1413 queries at `T` = 512, 2048 and 4096. `10/29` is the measured 99.9th percentile of gold triples per token on
the training data (`PLAN.md` EXP-004 `query_count_rule`). `SlotPlan::queries(layout, counts)` builds the plan
(`is_source_query_plan()`); query slots have no entities (subject/object sentinels `usize::MAX`) and form a
same-document query graph. `source_pairs(plan)` gives each query a learned common vector plus a learned projection
of sin/cos query-index features, so no fixed-size query table limits the count.

## Training

`PointerTargets::new(context, alternatives, weights, device)` takes, per slot and field, the target endpoints
(`PointerEndpoint { token, byte_offset }`) and a weight; indices are uploaded once as sparse device tensors.
`PointerHead::loss_fields(logits, state, context, targets)` returns one `PointerFieldLoss` per field: token
cross-entropy plus byte cross-entropy conditioned on the gold token. Unknown or observed fields have weight 0.

Production training does not build targets per document. `joint_query_batch_loss`
(`crates/dre-relations/src/training_query_batch_loss.rs`, module `training::query_chain::batch_loss`) takes one
physical mode's outputs, a `QueryLossDocument` descriptor per document (assigned endpoints, mention alternatives,
row and query range) and one mutable, independently seeded RNG per document. It returns the sum of the exact
per-document-normalized relation, evidence, four-field pointer and mention terms; the root divides once by the
logical document count. Metadata and index buffers are prepared and uploaded once. Relation and evidence
cross-entropy select only the rows with positive weight before the log-softmax, so zero-mass, padded and fully
masked rows are skipped; evidence RNG sampling still runs over all slots as before. The pointer token log-softmax
runs once per unique referenced (field, query) pair over the full `T+1` axis; the referenced source tokens are
projected to offset features once per batch and the referenced query owners once per round. Mention records still
include every real query (no sampling). Token and gold-byte boundary NLL records are deduplicated and shared
between the pointer and mention terms, and the byte log-softmax runs in chunks of 65,536 records without a
`[records, h]` tensor. The mention term uses a stable segmented log-sum-exp (detached maximum) that keeps the alias
sum, the uniform `1/(2Q)` mixing and the per-document mean over available mentions. Per round the loss uses at
most one relation log-softmax, two evidence log-softmaxes, one combined pointer token log-softmax, one
query-to-offset matmul, one byte log-softmax per record chunk and one segmented mention log-sum-exp (absent terms
are skipped), with no per-document or per-mention autodiff subgraphs. The earlier per-document loss is kept only
as a test reference.

The matching (Hungarian on relation + token + gold-token-conditioned byte NLL, mention-coherent minimum over exact
alternatives, per document on detached final-round scores), the gold inventory, the Re-DocRED-only unmatched
`NO_RELATION` rule and the Re-DocRED mention-boundary loss are specified in spec §6.2.1/§8.1 and `PLAN.md`
EXP-004. No text-token reconstruction loss exists.

## Outputs

Final spans come from `BoundaryPairScorer` (below): the chosen option's start and end tokens and their byte argmax
give raw UTF-8 byte offsets, reversed and invalid spans are masked as candidates rather than repaired afterwards,
and `NONE` is an explicit answer. There is no clamping and no fallback span. The earlier independent start/end
argmax decoder and the unused `PointerHead::conditioned_byte_logits` helper have been removed.
Under EXP-004-A1 (spec §6.2.2) the final output decisions are learned: `BoundaryPairScorer` picks each span among
64 top-8 start × top-8 end candidates plus `NONE` (replacing independent start/end argmax and the dropping of
reversed spans), `FactOutputDecider` decides which facts are output, `DuplicateFactDetector` links duplicate
facts and keeps the one with the highest `FactOutputDecider` probability per linked group, and `SameEntityLinker`
groups output mentions into entity IDs while every mention keeps its own byte offsets. Identical surface text is
only an input feature of the linker, never a merge rule. Scoring maps mentions to gold entities with the exact
alias matcher; energy and ontology rules apply per output triple (`docs/references/guidance.md`).

### `BoundaryPairScorer` (`boundary_pair.rs`)

- **Candidates.** For each query and role, the top-8 source tokens of the start and of the end token softmax
  (masked to the query's document, never `NONE` or padding) give 64 spans; candidate index =
  `start_rank·8 + end_rank`, and `NONE` is index 64. The conditional byte heads run batched over `B×Q×8` chosen
  tokens per boundary, and the byte argmax gives the raw UTF-8 offsets of each candidate. Reversed,
  cross-document and invalid raw/UTF-8 spans are masked in the attention keys and outputs; `NONE` is always legal.
- **Features per candidate** (input width `4H + 37`): the final query hidden state (after `S2` and the head
  normalization), start-token, end-token and interior-mean hidden states (`4H`); a 32-wide width embedding from a
  `65×32` table (bucket 0 for `NONE`, otherwise `floor(log2(width)) + 1`); start and end token log-probabilities
  (2); start and end byte probabilities (2); and an is-`NONE` flag (1). The interior mean excludes both endpoints
  and is zero for widths ≤ 2. After the choice, the span feature passed on for each selected span (one per query
  and role, not per candidate) is the mean over the tokens whose raw byte cover overlaps the chosen raw interval
  (`plan::raw_covers_to_tokens(covers, start, end)`): a previous piece that ends exactly at the raw start (e.g. a
  whitespace piece) is excluded, and empty byte-fallback pieces at positions `start ≤ p < end` are included. The
  candidate inputs above are unchanged.
- **Network.** Two hidden layers of 512 (GELU, LayerNorm, dropout 0.1) per candidate, one 4-head width-512
  self-attention layer over the 65 candidates with a residual and LayerNorm, then the score projection. Query-role
  rows run in global tiles of 128; the last tile is padded to a power of two through feature pooling, the MLP and
  the attention, its dummy rows have only `NONE` legal, and their outputs are removed before use.
- **Loss.** Marginal cross-entropy of the gold-span event, `−log Σ p(option)` over every candidate that matches a raw
  gold span (computed stably), so any correct raw representation of the span suffices; zero loss when no candidate
  matches or the target is unknown. Observed (supplied) boundary roles skip candidate generation, top-8 selection,
  the byte heads and the scorer network: the supplied span enters with fixed one-hot values (option probability 1,
  `NONE` mass 0, byte probability 1, span and byte entropies 0; an observed `NONE` gets `NONE` mass 1) and its
  selected source features keep their original autodiff pooling, so no learned confidence exists for a supplied
  boundary. Only unobserved roles generate the 64 candidates plus `NONE`.
- **Layout.** `BoundaryCandidates.owners` has one entry per role (N); `scored_roles: Vec<usize>` maps the S scored
  roles to owners. `spans`, `valid` and the output `logits`/`probabilities` are `[S, 65]` and `selected_indices` is
  `[S]`; the chosen spans and every selected feature, confidence and entropy are full (N rows). The generic
  candidate builder handles mixed batches; `BoundaryCandidates::fixed(ctx, state, step)` requires every real role to
  be observed. With S = 0, `BoundaryCandidates::fixed_output()` is used and `BoundaryPairScorer::forward` is not
  called.
- **API and known mask.** `BoundaryPairScorer::forward(&candidates, score_gradients: &[bool])` takes one flag per
  scored role (length S); the former `score` convenience method is removed. `BoundaryTargets::new` takes full-N
  labels and weights and exposes `score_gradients: Vec<bool>` over the S scored roles, which the root passes in.
  Before any network work the scored roles are grouped into known roles (gradients recorded) and unknown roles
  that are still predicted so the other three heads can decode; each group runs in tiles of 128 roles, known first,
  on the same autodiff device with dropout 0.1 and the training RNG (not a validation, freeze or plain-backend
  path), and the unknown group records no score-network gradient. The original selected-span pooling and byte
  confidences and entropies stay attached for the other heads and the encoder. Some untracked operation and
  checkpointer registrations may remain, so no memory saving is stated until measured. The existing profile event
  records the actual supervised count. Root CPU regression:
  `exp004_root_zero_boundary_targets_keep_duplicate_encoder_span_gradients_without_score_gradients_cpu`
  (`src/train/production_learned_heads_tests.rs`; it detaches the query and relation fixture inputs so only the
  pooled-span route carries gradient).
- **Retained token probabilities.** `BoundaryCandidates` exposes `token_probabilities`, the exact distribution used
  for the top-8 selection: the softmax of the last step's token logits for unobserved fields and frozen one-hots
  for observed fields. Downstream token-`NONE`, entropy and pointer reports read these, not the smoothed final
  state, and no second softmax is applied. The three CPU tests check this agreement.
- **Tests.** CPU: `exp004_boundary_candidates_order_utf8_document_masks_and_fixed_spans_cpu`,
  `exp004_boundary_attention_ce_reaches_encoder_and_final_query_with_empty_rows_cpu`,
  `exp004_boundary_unknown_outside_top8_marginal_ce_and_gradients_f64_cpu` (includes a case where the gold
  probability is concentrated on one coordinate), `exp004_boundary_role_padding_preserves_values_and_gradients_cpu`
  (3 real roles against the same roles padded to 4, dropout off: attention and MLP outputs, logits, cross-entropy,
  input and weight gradients agree, and dummy rows get exactly zero input gradient),
  `exp004_boundary_selected_span_mean_uses_raw_cover_overlap_cpu` (packed "Alice Bob" with a previous whitespace
  endpoint and "李" with empty byte pieces: exact means and source gradients),
  `exp004_boundary_score_gradient_policy_preserves_dropout_rng_and_downstream_gradients_cpu` (a mixed batch of
  observed roles and S = 3 real scored roles with paired seeds: the no-gradient group gives exactly the same
  logits, choices, features and next RNG value as with gradients, the RNG advances compared with a run without the
  network, source, query and byte gradients match, and the original parameters' gradient flags stay set; on fresh
  graphs a probe on a valid logit gives a finite nonzero score-projection weight gradient on the tracked path and none
  on the untracked path, while the original source pooling gets a finite nonzero gradient on both), `exp004_boundary_observed_roles_bypass_poisoned_network_and_candidates_cpu` and
  `exp004_boundary_mixed_known_mask_matches_dense_known_loss_and_gradients_cpu`,
  `exp004_boundary_provided_onehot_features_and_gradients_are_finite_cpu` (fixed provided spans and `NONE` with the
  real remask features: the `p·log p` terms stay finite for one-hot and all-zero padded rows, token, byte and source
  gradients are finite, the byte derivative matches `f64`, and padded rows get zero gradient) and
  `exp004_boundary_zero_width_interiors_are_zero_with_finite_gradients_cpu` (same-token, adjacent and `NONE` spans
  have a strictly zero interior with denominator 1, non-empty interiors match the `f64` mean, an empty interior gives
  exactly zero source gradient, and with partly observed roles the real scorer cross-entropy and byte-entropy
  gradients are finite). These audit the existing feature producers, which already guard the token counts; no
  clamp was added to any feature, loss or report, and the production math is unchanged. GPU:
  `exp004_boundary_attention_ce_cuda` is marked `#[ignore]` ("Spark CUDA; requires DRE_TEST_GPU=1") and asserts
  `DRE_TEST_GPU=1` when run explicitly, so a CUDA-enabled CPU filter reports 10 passed and 1 ignored. Spark
  invocation: `--features cuda --lib
  boundary_pair::tests::exp004_boundary_attention_ce_cuda -- --ignored --exact --test-threads=1 --nocapture` with
  `DRE_TEST_GPU=1`, a fresh `CUBECL_ENVIRONMENT` and a 600-second timeout.
  The paired-seed boundary RNG tests run their exact test in a separate child process, isolating NdArray's global
  RNG from parallel library tests; serial execution of the whole library suite is not required.
- **Field observation flags.** `BoundaryCandidates.field_observed` (`Tensor<3>`, `[B, Q, 4]`, in the order subject
  start, subject end, object start, object end) shares the existing `state.observed` tensor, with no readback or
  upload, so the root can apply observed-field constants per field even when a scored role is only partly observed.
  The candidate-order and zero-width-interior tests check full and partial flags (passed in
  `runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`).
- **Entropy and log features.** The 65-option and byte entropies of unobserved roles use the shared
  `learned_output::probability_entropy` (zero entries selected out before the log). The candidate token log features
  replace zero or absent inputs by 1 before the log and then select the existing `log(1e-30)` value for them;
  positive probabilities, however small, keep their exact log, and real NaN or Inf stay invalid. Target losses and
  the fixed values of observed roles are unchanged. Tests (passed in `runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`):
  `exp004_boundary_log_features_select_zero_and_absent_before_log_f64_cpu`,
  `exp004_boundary_output_entropy_zero_underflow_and_tiny_positive_f64_cpu`; the one-hot finiteness test now
  expects the selected-zero derivatives.
- **Candidate attention mask layout.** The outside mask of the candidate self-attention is expanded from
  `[rows, 65]` to the full `[rows, 4, 65, 65]` and flattened and reshaped so it is stored densely before the
  attention's `mask_fill`, the same layout fix as the relay mask (`docs/references/relay_attention.md`). Keys,
  queries, losses and math are unchanged. This is not shown to cause the training illegal-address failure: this
  `mask_fill` path differs from the relay attention reader where the broadcast-mask out-of-bounds read was
  confirmed. Test (passed 1/1 in `runs/exp/exp004-heads-20261019/cpu-training-layout.json`):
  `boundary_pair::tests::exp004_boundary_attention_mask_is_dense_with_f64_values_and_gradients_cpu` (the logical
  mask, dense storage strides, and `f64` masked-softmax values and gradients over three differently masked rows,
  including a padded row where only `NONE` is allowed).
- **Dirty padding** (spec §6.6): physically padded source hidden states are set to 0 before any arithmetic,
  missing queries and ignored losses are selected out first, observed token values are gathered directly, and the
  strict-interior and selected-cover prefix sums exclude unused source positions (`source_union_missing`); non-finite
  values at real, used positions stay visible. Tests (`boundary_pair::dirty_tests`):
  `exp004_pointer_dirty_padding_preserves_real_outputs_and_gradients_cpu`,
  `exp004_pointer_inactive_visibility_and_observed_operands_are_selected_cpu`,
  `exp004_pointer_zero_weight_dirty_logits_have_zero_gradients_cpu`,
  `exp004_boundary_dirty_unused_source_prefixes_preserve_values_and_gradients_cpu`.

### Shared binary heads (`learned_output.rs`)

- **Network.** `FactOutputDecider`, `DuplicateFactDetector` and `SameEntityLinker` share one MLP shape: two hidden
  layers of `Linear → GELU → LayerNorm (affine) → Dropout 0.1` at width 512, then a `Linear 512 → 1` logit.
  `BoundaryPairScorer` uses the same hidden layers and adds its own candidate attention (above).
- **Execution.** `output_row_logits(&LearnedOutputMlp, &Linear, input: Tensor<2>) -> Tensor<2>` (`[N, K]`) runs
  over one flat global row list in tiles of 4096 rows; the last tile is zero-padded to a power of two before the MLP
  and the projection, and the padding is removed before the loss. `binary_output_logits` is the `K = 1` case;
  `RefinementDecider` uses separate `K = 8` acceptance/replacement and `K = 12` keep/remask outcome projections.
  `exp004_binary_execution_padding_preserves_values_and_input_parameter_gradients` checks the shared tiled operation.
- **Unknown targets.** Rows with unknown targets are selected out before any neural work. When every row of a head
  is unknown, its loss is a constant zero with no head gradient, so the optimizer's momentum and weight decay
  do not move that head's parameters.
- **Entropy.** `learned_output::probability_entropy` computes the exact entropy with no clamp or epsilon: entries
  with `p = 0` are replaced by 1 before the log, and their product terms are then set to 0, so a zero entry
  contributes value 0 and gradient 0. Every positive entry gives the exact `−p·log p`; entries below the former
  `1e-12` clamp therefore change from before. NaN or negative entries propagate NaN, which the later finite checks
  reject. No other `xlogx` or log feature
  is computed in production by the `FactOutputDecider`, `DuplicateFactDetector` or `SameEntityLinker` code. The
  denominator clamp in the BCE target loss is unchanged. Tests (passed in `runs/exp/exp004-heads-20261019/cpu-selected-entropy.json`):
  `exp004_probability_entropy_exact_zero_onehot_and_allzero_have_finite_gradients_cpu`,
  `exp004_probability_entropy_preserves_invalid_mass_errors_cpu`.
- **Linking.** A pair is linked when its sigmoid is at least 0.5; linked items form connected components
  (transitive and independent of input order), and each component keeps the item with the highest
  `FactOutputDecider` probability, ties to the lowest source index. Source byte intervals are never modified.
- **Tests.** `exp004_binary_unknown_rows_have_finite_zero_loss_and_gradients`,
  `exp004_binary_soft_f1_has_finite_nonzero_gradients` (against an `f64` value and gradient reference),
  `exp004_link_components_are_transitive_and_order_independent`,
  `exp004_binary_execution_padding_preserves_values_and_input_parameter_gradients`,
  `exp004_binary_bce_extreme_known_logits_and_zero_match_f64_values_and_gradients` (BCE forward and backward at
  logits ±1000 and 0 for both labels against an independent `f64` reference; the loss uses Burn 0.22's existing
  `softplus`, which masks the exponential above a threshold of 20 before it can overflow and uses `log1p`).

### `RefinementDecider` (`remask.rs`, EXP-004-A3)

`RefinementDecider::new(hidden, 8, device)` has an `8 × 512` round embedding, input width `H + 624`
(query hidden, embedding and 112 features), a shared two-layer width-512 MLP, and separate eight-output
acceptance/replacement and twelve-output keep/remask outcome projections. Parameter count:
`512H + 599060` (861,204 at H=512), with four retained-context markers adding `4H` in the denoiser.
Every real slot receives eight calls; acceptance runs after each, outcomes after calls one through seven.
There is no settled head or slot freezing. Full state, targets, exploration and import contracts:
[`refinement.md`](refinement.md).

Retained roles remain scored, not supplied: only their exact span and NONE are valid candidates.
Writing-call probabilities/entropies stay genuine, a missing gold candidate gives zero loss rather than
a NONE label, and source-token-gap spans are invalid. Retained relation/evidence may be rejected but
not silently replaced by terminal decisions or hard rules. All four output heads remain trainable.

### `FactOutputDecider` (`fact_output.rs`)

- **Inputs** (width `H + 2R + 27`, all detached), exactly the approved list: final query hidden state (`H`); full
  native relation probabilities (`R`); the actual local energy per native relation (`R`); and 27 scalars: chosen
  `BoundaryPairScorer` option probability (2, subject and object; 1 for a supplied boundary) and its `NONE` mass
  (2), chosen byte probability per boundary (4), entropies (11: relation 1, span option 2, token 4, byte 4), the
  real energy terms (5: incident
  energy and four weighted rule energies), and geometry (3: log subject byte width, log object byte width, signed
  log byte gap). There are no entity type IDs, constraint-status flags, chosen-token or token-`NONE` probabilities
  or document-length features; token information enters only through the token entropies. The two tests use
  fixtures with exactly these 27 scalars.
- **Loss.** BCE on known targets plus a per-batch soft-F1 term; unknown targets are removed before the MLP.
- **Tests.** `exp004_fact_loss_selects_unknown_before_mlp_and_detaches_all_inputs`,
  `exp004_fact_all_unknown_skips_nonfinite_neural_inputs`,
  `exp004_fact_provided_onehot_and_zero_features_have_finite_actual_head_gradients`,
  `exp004_fact_zero_layer_interiors_have_finite_actual_parameter_gradients`,
  `exp004_fact_zero_prediction_and_zero_positive_mass_have_finite_actual_head_gradients` and
  `exp004_fact_empty_rows_have_empty_outputs_and_no_parameter_gradients` (a numerical audit: the three non-empty
  cases backpropagate the real loss and require all ten parameter gradients to be finite for one-hot, zero and
  saturated (±1000) inputs and zero-mass batches; the empty-row case requires empty outputs, a constant zero loss
  and no head parameter gradients; all nine input groups stay detached; no runtime change).

### `DuplicateFactDetector` (`duplicate_fact.rs`)

- **Inputs.** Per fact a base vector of width `3H + R` (query hidden state, pooled subject and object span hidden
  states, relation probabilities). Per pair the symmetric concatenation `[a + b, |a − b|, a ⊙ b]` plus five
  geometry features: subject IoU, object IoU, normalized subject and object byte distance, and a same-relation flag.
- **Pairs.** Pair lists are grouped by global document ID first and reserved exactly within each document; there
  is no global all-pairs loop across documents and no dense `[Q, Q, F]` tensor.
- **Targets.** 1 when both outputs match the same gold triple, 0 when they match different known gold triples,
  otherwise weight 0; an unknown match never becomes a negative.
- **Tests.** `exp004_duplicate_features_and_inference_are_symmetric_cpu`,
  `exp004_duplicate_targets_never_turn_unknown_matches_into_negatives`,
  `exp004_duplicate_unknown_pairs_are_selected_before_neural_forward`,
  `exp004_duplicate_components_choose_highest_score_then_source_index`,
  `exp004_duplicate_all_unknown_keeps_parameters_out_of_optimizer_updates`,
  `exp004_duplicate_degenerate_geometry_and_gradients_are_finite_cpu`. The IoU and distance divisions are safe
  because `FactLocation::validate` rejects zero-length spans before any feature is computed. More detail on
  `SameEntityLinker`: `docs/references/relations.md`, last section.

### `SameEntityLinker` (`same_entity.rs`)

- **Inputs.** Per mention `a_m = [h_start; h_end; interior mean]` over the source hidden states (the interior mean
  excludes both endpoint tokens and is zero for mentions of one or two tokens). The interior mean is taken from a
  prefix sum over the row; before that sum, every position outside the union of the strict interiors of the
  mentions actually used is set to zero, so a NaN or Inf at an unrelated token cannot leak into another mention's
  interior through the prefix subtraction. The endpoint vectors are gathered separately and are unchanged. Per pair the symmetric
  concatenation `[a_i + a_j, |a_i − a_j|, a_i ⊙ a_j]`, then `4 + 14` host features (exact text match, match after
  Unicode full case folding (`caseless` 0.2.2, Unicode 16), Jaccard similarity of character 3-grams of the folded text
  (texts shorter than 3 characters match only when the folded texts are equal), an acronym/initials match,
  and a one-hot bucket of the token gap), then the same symmetric terms of optional entity-type probabilities.
  Input width `9H + 18 + 3·types`. Every term is exactly symmetric under swapping the two mentions.
- **Pairs.** `LinkBatch::within_documents` lists every unordered pair inside one document of the physical batch
  as one flat list, scored in fixed tiles; no pair crosses a document.
- **Decision.** A pair links when its sigmoid is at least 0.5; linked mentions form connected components that become
  entity IDs, and each mention keeps its original byte span. Lexical features are inputs only, never a merge rule.
- **Targets.** `link_targets` gives 1 for two mentions of the same known entity, 0 for different known entities and
  weight 0 when either identity is unknown.
- **Tests.** `exp004_same_entity_host_features_are_symmetric_and_unicode_aware`,
  `exp004_same_entity_pair_list_stays_inside_documents`, `exp004_same_entity_logits_are_exactly_swap_symmetric`,
  `exp004_same_entity_interior_mean_excludes_endpoint_tokens`,
  `exp004_same_entity_nonfinite_unused_tokens_preserve_real_head_values_and_gradients_cpu` (NaN and ±Inf at unused
  tokens leave the real head's outputs, loss and source, type and all ten parameter gradients equal to the clean run,
  including unknown-only mentions and types, a wholly unused row, and three known pairs padded to four),
  `exp004_same_entity_unknown_pairs_give_zero_loss_and_gradient`,
  `exp004_same_entity_groups_are_transitive_and_keep_byte_spans`.

## Packed endpoint gathers (provided-entities mode)

The phase-2 launch-reduction pass preserves the existing mathematics and parameter records. `SlotTensors.pair_entities [B*M,2]` stores interleaved subject/object entity indices, and `mention_boundaries [N_mentions,2]` stores interleaved first/last source-token indices. Both are assembled on the host and uploaded once per microbatch; the earlier separate endpoint tensors are removed rather than retained as duplicate indices.

`gather_pair_entities` selects both directed endpoint vectors in one entity-table gather. The pair encoder and provided-entity denoiser queries share this path. Mention encoding selects both boundaries once and directly reshapes them into the existing `[h_start;h_end]` feature order before appending attentive pooling. The active-slot scheduler gathers the interleaved index rows when compacting slots, preserving the original entity table and graph edges.

This removes one endpoint `select` invocation from each pair-encoding call and each provided-entity query assembly, one from mention encoding, and one from active-slot endpoint-index gathering. It does not change tensor values, output ordering, padding semantics, supervision, model parameters, or the number of refinement passes. These are source-level operation-count reductions, not measured timing results.

`relations::packed_gather_equivalence` checks host-plan index order, directed values against an independent f64 lookup, repeated-index input gradients against f64 accumulation, and mention forward/backward equivalence against the earlier independent two-gather implementation. Existing `mention_pool`, `denoiser_precision_reference`, byte-offset fixtures and scheduler active-slot equivalence tests cover the migrated callers.

**Tiled mention pooling (EXP-004-A2 memory fix).** `PairEncoder.mentions` (`entities.rs`) computes the span score
once over the source (`[B, T, 1]`), then gathers scores and hidden states, applies the softmax and pools in fixed
global tiles of 64 mentions. `SlotPlan::tensors` builds the padded tiles on the host (`mention_tile_tokens`,
`mention_tile_missing`): each dummy row keeps one finite key (token 0) and its output is removed afterwards. The
padding is never assembled on the device. On Spark CUDA, concatenating the uploaded mask with a device-computed
dummy mask gave non-finite pooled rows for some buffer placements (A3 step 5826); host-built tiles were finite in
every placement tested. The mechanism was not identified. Rows with no mentions take a fast path that does not project the source. Every mention is kept; the architecture,
parameters, endpoints, mention projection and mention score are unchanged. Tests: CPU
`exp004_mention_pool_tiles_match_dense_values_and_gradients_cpu` (131 overlapping mentions over 3 tiles in packed
documents, against an independent dense reference for values and for source, score and projection weight and bias
gradients, with zero gradient on padding) and `exp004_mention_pool_empty_rows_do_not_project_source_cpu`; GPU,
ignored unless run explicitly with `DRE_TEST_GPU=1`: `entities::exp004_tests::exp004_mention_pool_tiles_match_dense_values_and_gradients_cuda`.
The step-5826 shape (two single-token mentions, one partial tile, width 512) is covered by
`exp004_single_token_partial_mention_tile_matches_untiled_cpu` and, ignored unless `DRE_TEST_GPU=1`, the `_cuda` and
`_autodiff_cuda` variants, which repeat it under twelve buffer-placement shifts against the untiled expression.

## Execution padding and context reuse

These change tensor shapes only. Values and gradients of the real entries are unchanged apart from ordinary FP32
reduction-order rounding.

- `SlotPlan::with_slot_padding` pads only the physical query axis, to `query_axis_bucket(Q)`: 0 for `Q = 0`,
  otherwise the next power of two of `max(Q, 64)` (Q = 1, 64, 65, 1413 → 64, 64, 128, 2048). Real rows,
  per-document query counts and the query graph (CSR) are unchanged; padded slots are masked.
- `SourcePointerContext::new_padded(..., byte_classes)` widens the byte axis to `source_byte_bucket(L)`, the next
  power of two of `max(L, 32)` (L = 1, 32, 33, 514 → 32, 32, 64, 1024), where `L` is the number of byte classes
  (longest raw piece in bytes + 1, offsets `0..=len`). Every added class is masked. The sinusoidal offset features
  do not depend on `L`, so the real classes see the same features with or without padding.
- Both bucket functions use checked `usize` arithmetic and have no upper cap.
- `for_plan` reuses the encoded banks and byte metadata across the provided and source-query plans of the same
  physical layout; `slot_view` helpers keep every physical token position, `NONE` and the document coordinates.
- The root trainer runs the encoder once per physical microbatch, pads the token axis to a multiple of
  256, and runs at most two batched refinement chains (source queries, provided entities) over the whole
  microbatch. Per-document views of those chains keep the full token + `NONE` axis and the original document IDs
  for the per-document Hungarian matching; the losses of each mode are then one batched call (see Training).
  Padded tokens are masked keys, so every real source token and `NONE` stay scorable; real query counts follow
  the raw document token count.

In the provided-entities mode the pointer chain now builds its queries from the pooled subject/object entity
vectors, exactly like the ordinary provided queries; only source-query plans use the learned query features with
the boundary fields masked.

## Diagnostic profiling (opt-in)

Setting `DRE_EXP004_PROFILE=1` enables `dre_core::profile`. Each instrumented region prints a JSON
`exp004_profile_begin` / `exp004_profile_end` pair with `scope: core`, a unique id, the Unix start time, shapes
(`T`, `Q`, graph edges where relevant), and `host_seconds`, `resolve_seconds`, `gpu_wait_seconds` and
`total_seconds` (plus input resolve/wait times). Regions: the four pointer token heads, the selected byte heads
and the pointer loss; graph Q/K/V, CSR and FFN; `SparseGlobalAttention1/2` source projection, query, read and
output; the denoiser step and query-field assembly. Timing resolves the actual fusion/CubeCL input and output
buffers and synchronizes them, with no host readback of tensor values. It therefore flushes fusion and includes
JIT/autotune time, so profiled runs are diagnostics, not throughput measurements. With the variable unset no
tensor or device is cloned, resolved or synchronized and behavior is unchanged. Root-level records and their
analyzer live in the root package.

## Tests

`crates/dre-relations/tests/span_pointer.rs` has twelve CPU tests. Seven cover the pointer heads:
`exp004_query_formula_and_entity_independent_plan_cpu`, `exp004_unicode_inpiece_decode_and_none_cpu`,
`exp004_variable_piece_width_has_no_byte_cap_cpu`, `exp004_full_source_end_factorization_reference_and_gradient_cpu`,
`exp004_sparse_boundary_loss_unknowns_and_adjoints_cpu`, `exp004_partial_progress_and_context_detach_cpu` and
`exp004_full_document_heads_score_distant_tokens_cpu` (at `T=513`, all four heads give finite scores to a token
512 positions away, outside any ±128 window; perturbing it changes all four heads and gradients reach it).
Four cover the execution changes above: `exp004_provided_query_embeddings_parity_cpu`,
`exp004_execution_buckets_context_reuse_and_slot_views_cpu`,
`exp004_masked_byte_and_query_padding_value_gradient_equivalence_cpu` and
`exp004_source_token_padding_keeps_all_keys_and_none_cpu`. The twelfth,
`exp004_actual_tokenizer_reaches_every_raw_boundary_cpu`, encodes NFC-normalized inputs (including whitespace and
control characters) with the real SentencePiece fixture tokenizer and checks that every raw UTF-8 character
boundary of the original text is reachable as an endpoint, maps back to the same raw offset, and that every
adjacent pair of boundaries forms a span that can be supplied as an observed boundary.

`training::query_chain::packed_tests::
exp004_source_chain_slot_chunks_match_values_and_gradients` (`training_query_packed_tests.rs`) runs a source chain
with 65 real queries padded to 128, `T=256`, the real `RefinementDecider` (two 512-wide layers, `H`, 8 rounds) and all 8
rounds, and checks that slot chunk 64 (two tiles) and chunks 256/512/2048 (one tile) give the same outputs, losses,
RNG continuation and gradients, with zero gradients on padding. With the other two packed chain tests it captures
the actual acceptance/outcome logits, features, taken actions and argmax plus all categorical outputs, asserts that training runs 8
rounds with every real slot active (no early stop), and compares loss, leaf and network parameter gradients and RNG
with references. Only dropout is turned off in these equivalence fixtures. It is a correctness check, not
performance evidence.

The batched loss has four CPU tests in `training_query_batch_tests.rs`:
`exp004_batch_loss_matches_document_means_rng_and_sparse_gradients`,
`exp004_batch_loss_deduplicates_boundaries_and_prepares_rng_once`,
`exp004_batch_mention_segments_keep_stable_logsumexp_and_f64_gradients` and
`exp004_batch_zero_source_row_and_unknown_later_document_have_finite_zero_mass` (a physical row with no source
queries, an unknown later document and fully masked zero-weight rows give finite values and zero gradients). The
two packed parity tests compare the batched losses with independent per-document references and check that each
RNG continues exactly as before. The per-document `joint_query_loss`, `mention_boundary_loss` and
`QueryRefinement::slot_view` remain only as test references for those parity checks.

CPU acceptance tests carry `exp004` in their names (`PLAN.md` §7): valid raw byte offsets from start/end/byte
decoding across multi-byte scripts, byte-fallback pieces and in-piece boundaries; zero loss and no negatives for
unknown fields, non-exhaustive sources and gold beyond the query count; the query-count rule; Hungarian matching
and its loss gradients; the learned output heads of EXP-004-A1 (`BoundaryPairScorer`, `FactOutputDecider`,
`DuplicateFactDetector`, `SameEntityLinker`), which replace the earlier fixed rules such as exact byte-span plus
relation de-duplication (that rule and its test were removed); and the step-5250 source import with the
differential learning rates. They create no GPU device; the few GPU tests are marked `#[ignore]` and run only on
the Spark through `scripts/remote.sh`, one at a time, with a fresh `CUBECL_ENVIRONMENT` and an explicit timeout
chosen for that run; each benchmark record gives the exact invocation and its deadline.

## History

Before EXP-004 the end-to-end mode enumerated contiguous token spans up to 32 pieces from independent start/end
heads, kept at most 64 (inference 96) by confidence and a length prior, and pointed into that bank
(`[B,M,E+1]`). On the 216-document native-validation subset the step-2401 proposer kept 447/3,299 gold mentions at
cap 64 after the whitespace-grounding fix; 2,717 of the misses were ranking/cap misses, and 132 gold endpoints lay
inside indivisible pieces (e.g. Korean suffixes, Arabic prefixes), which the in-piece byte head now addresses. The
EXP-002 and EXP-003 records in `PLAN.md` §3 and `docs/benchmarks/veto_head.md` keep the measured history; this
note's earlier text and the diagnosis artifacts (`runs/prod/diagnosis/proposer-*.json` on the Spark) remain in
version control.
