# A5 Codpula: native source encoder, mentions first and ten calls

## Current native v10 policy

The native source target is
`multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10`,
`learned_output_heads_v10`, with mixer policy
`kron_hola_bidirectional_clean_source_v1`. All five source mixers are
bidirectional KronLSTM + HOLA, while retaining the K64 exact
circuit, schema domains, learned component/alias utilities, document layout/query
commitment actions, compatible group admission and learned representative utility.
The sampler remains exact; the selection decoder remains an explicit paper
adaptation. The user's WNet J4, compact Lngram, oHC-wrapper, K64 and no-EM
choices are unchanged.

This source description does not authorize a live restart or binary swap.
Pinned remote v10 is `fbfa23d0103aab7f5e1bed8ff78f84c6bef1c2f2`; audit child9c
is not deployed. Immutable v9 donor/rollback source is
`ba30ca3e337f28f8a5f2ad5eefebafffa434d240`, cleanly stopped at9520 and
103,890,599 tokens. Only
`prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT_DIRECTORY` prepares a new
v10 output; it launches nothing. Compatible values/IDs/Adam/clocks survive exactly;
replacement mixers are fresh and invalid calibration/selection clears.
Component checks do not establish workload admission or native-v10 recall.
The [source/recovery contract](../../PLAN.md#source-and-runtime-state) distinguishes
inherited exclusions, expected recovery and the operator's runtime decision.

Commitment policy remains
`learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.
Action inputs remain detached and stopping remains learned. Policy loss sums the
complete eligible trajectory scores with existing fixed
`refinement_action_loss_weight / logical_documents`, never a realized-action-count
divisor or an additional reference scale. Baseline MSE alone averages eligible
non-cap decisions per document with its existing document coefficient. The
source-known candidate-quality surrogate below retains the semantic-ID/dedup
correction. The existing dimension-weighted compute proxy, compute reward0.01,
unknown masking and cap exclusions are retained; no measured-second objective or
new scale/schedule is introduced. The production diagnostic label remains
`detached_policy_sum_document_baseline_mean`, while `original_attached_sum` is a
retained diagnostic control. Keep configured document limits separate from
one-document diagnostics. The declared1:1 gold/predicted mix uses the same learned
single-alias pool as provided inference.

See [PLAN](../../PLAN.md#extraction-and-learning-invariants) for current source,
recovery and acceptance boundaries and [README](../../README.md#extraction-and-grounded-outputs)
for execution/API details. The [joint-circuit reference](joint_circuit.md) retains
the probability equations and explicit immutable v9 import.

## Native twenty-stage source encoder

The A5 schedule is
`L W N K F | H W N K F | K H | H W N K F | K H F_2048`
(`LWNKFHWNKFKHHWNKFKHF`). Early source banks are read after block5 and final
source banks after block20. The first attention block remains local-only; H uses
width512, eight64-wide heads, radius128 and the same sixteen document-local
relays. The original three SwiGLUs retain inner width1024; only the final F has
inner width2048. Terminal H retains source and relay K/V but no unused relay Q/O.
Native descriptors serialize exact per-block dimensions.

Each K is a width512 bidirectional KronLSTM + HOLA operator, with independent
forward/reverse parameters/state and four heads/key32/value64 per direction.
Reverse each packed document before convolution, scan and cache selection, then
realign its finished features. Both directions scan ordinary clean source and
reset at document boundaries. Padding, other documents, annotations and temporary
refinement guesses never enter source memory.

HOLA uses separate learned RMSNorms of pre-floor Q/K and original pre-floor V.
Logical local span256 and cache capacity64 are independent of numerical tile16.
Reads combine earlier completed-chunk top-surprise memory with the current
directional chunk's causal prefix. Kron uses floor-normalized recurrent Q/K/V,
one query scale, learned affine erase/write/output biases and sigmoid output
gating before value-head RMSNorm. Residual output initialization uses actual
depth20. See the [mixer reference](kron_hola.md) for equations, initialization,
convolution coverage and explicit v9 import classification.

The papers provide component mathematics; ordinary bidirectional clean-source
encoding inside annotation-only diffusion is the user's extraction adaptation,
not a published integrated architecture. All five mixers initialize fresh in the
explicit v9 import, while compatible oHC/non-mixer state is retained. Replacement
does not preserve the old source function. Parameter inventories are derived from
the implemented per-block shapes and trainability boundaries; obsolete growth
envelopes are not current model totals or throughput forecasts.


## Once-per-document mention head and prior

Keep the chosen H2 configuration: one pre-normalized residual LocalAttention/SwiGLU block over cached H_final; source width512, eight heads64, radius128, feed-forward width1024, scorer width1024. It has its own parameters, not tied backbone blocks. Encode and run this head **once per source**, never once per query/call or again at the bank transition.

Enumerate all same-document token intervals up to measured width W, tiled rather than retaining full `[T,W,scorer_width]` activations. Features are start/end/interior-mean source vectors and a width embedding. Legal conditional UTF-8 byte heads produce exact raw offsets; no snapping to tokenizer edges. Initialize start/end mention-byte query projections from the respective means of imported subject/object start/end-byte projections. Preserve nested and overlapping spans; deduplicate exact raw intervals by best score with deterministic token-representation ties, not string equality.

The importer measures immutable **phase-2-eligible training shards only**, with the bundled exact tokenizer, source max-token rule, empty-pair Re-DocRED eligibility and saved allocator exclusions. It chooses the smallest W covering99.9% pooled mentions and99.5% per source/language; strata below1000 require all observed widths. Density rho is1.5 times training p99.9 unique mentions/token. Keep data/tokenizer fingerprints, quantile/tie rules, counts and skip reasons in config/report. No validation/test mentions determine W/rho and no missing corpus is replaced by a guessed default.

Checkpoint JSON parsing preserves finite floating-point values exactly (`serde_json`'s `float_roundtrip` feature), including measured rho and inventory quantiles. The saved in-memory policy hash must equal the hash recomputed after strict native config loading; neither rounding the policy nor dropping inventory provenance is permitted.

Threshold then choose length-scaled top-K `min(valid candidates,max(32,ceil(rho*T)))`. Conditional-byte alternatives and score thresholds retain their existing recorded settings. Build start/end soft token priors from **all** enumerated scores, not just top-K; add them to pointer neural logits before circuit normalization using the existing learned strengths. NONE and source-legality masks stay separate. The prior does not truncate full legal pointer support or make W a circuit endpoint limit.

Joint interval-plus-byte ranking uses that same budget and true token count T.
The source pointer stores inclusive `(first,last)` ranges, so T is `last+1-first`,
not `last-first`; e.g. T=74 and rho=0.45 give34 proposals/rivals, not33.
Ranking keeps all representable gold positives regardless of decode threshold/top-K
and draws only source-known rivals; the minimum32, density, width, byte alternatives
and score cutoff are unchanged.

Mention BCE/conditional-byte supervision stays at coefficient0.2. Re-DocRED supplies known negatives within its annotation inventory; released partial-source mentions are positives and unannotated spans remain unknown. Preserve deterministic negative sampling, alternative-byte weighting and once-per-document reduction. No new annotation completeness assumption or curriculum is introduced.

## Current detached selection-quality event

Controller quality is a **source-known candidate-quality surrogate**, evaluated
before Fact/group/representative/output projection, not emitted-output or native
evaluation F1. Gold/provided episodes preserve the supplied logical entity indices
used by pair supervision and provided evaluation, even when distinct entities
share an exact raw alias. These indices are training/evaluation metadata only;
they are not added to policy features. Predicted episodes still require an exact,
unambiguous source-alias match; ambiguous aliases and partial-source unrated pairs
remain unknown.

All known assertions use the same `(subject_entity,object_entity,relation)` set:
aliases of the same correct **or incorrect** semantic assertion count once.
Every released positive remains in the gold denominator, including a missing
bank endpoint. For exhaustive Re-DocRED only, unmatched or incoherent source
assertions retain a separately deduplicated raw-span penalty. With gold set G, known predicted
set P and unmatched exhaustive set U, quality is
`2*|P∩G|/(|G|+|P|+|U|)` (one when the denominator is zero).
U is an additional training-side penalty, not a native semantic-triple FP;
unmapped native outputs are unscored by the primary evaluator. Foreign-schema
relations contribute no known assertion or negative target.

## Learned two-layout chain

Predicted-bank episodes begin with the length-scaled source-query layout over the
full legal token domain. Only SS/SE/OS/OE are candidates; R is marginalized for
proposals, even when its source label is known. Every call samples the still-masked
fields jointly through exact chain-rule conditionals and indexed uniforms. Absolute
dependence is a detached action feature, not a commitment threshold.

The document-level learned action chooses continued span refinement or bank
formation. Formation writes the sampled endpoint tuple and its legal conditional
byte argmax, writing round and provenance. Incoherent/NONE roles do not invent a
replacement span. The span resource cap leaves at least one pair-evaluation call;
forced completion is reported separately, and its sampled cap choice trains
neither policy nor baseline. Detached first-call matching supplies the same
coherent partial-gold events to every actually executed supervised span call.

Union the mention-head candidates with coherent committed query-role spans,
deduplicate exact document/raw intervals, link once, and rank components/aliases
with the learned utilities. The predicted32-component cap does not truncate
supplied/gold inventories. Gold-bank episodes skip the span rollout and use the
same learned single-alias pooling as provided inference.

Documents form banks independently. Compatible pair buckets begin at each
document's actual global formation round, not a restarted local index or a fixed
round4. New pair rows receive exact supplied endpoints and an empty R commitment.
Singleton dependence remains zero, but does **not** force immediate R commitment:
the trained query action decides continue/commit. A committed sampled label never
changes; stopped queries retain their last actually executed features while their
neighbors may continue. The global horizon remains a hard resource cap, not a
learned schedule. No cached later-call counterfactual supplies the action return.

## Objective, evidence and available-call weighting

Likelihood evidence is supplied-only `E_loss=E_sup`; proposals use `E_commit=E_sup + prior commitments`. Generated values can affect recurrent hidden context but never become gold observations. The exact partial-event NLL is `log Z(E_sup)-log Σ_alternatives Z(E_sup ∧ supervised coordinates)`. Alternatives share one known mask and deduplicate on those coordinates. Unknown fields sum out; the joint likelihood adds no raw relation CE or independent token-endpoint CE. The separate discrete-action objective is defined below.

Within each document/phase normalize eligible query weights once (ordinary1, explicit all-NO_RELATION pair groups use the configured class weight, zero omitted). With logical batch D and configured horizon H (native10), the joint term is **the sum over actually executed calls divided by HD**. Empty documents remain in D; never separately average span and pair phases. The coefficient is fixed1. Metrics are `joint_nll`/`joint_known_queries`.

Every step reports `joint_rounds.rounds` in global call order. Each `joint_nll` is that call's already document/class/round-weighted contribution; their sum equals step `joint_nll`. `candidates`, `committed` and `deferred` are raw field counts over real queries, including those without gold supervision; padding never contributes, and `candidates = committed + deferred`. `forced_by_cap` counts actual forced layout-cap writes, and `cap_queries` counts queries receiving them. These metric reductions share the packed objective readback; the action compute penalty below is an arithmetic proxy, not elapsed-time telemetry.

For isolated cost attribution, `DRE_MEMORY_PHASES=1` emits `mention_coverage_joint_begin`/`mention_coverage_joint_end` around each local round's coverage-event circuit evaluation, including the event count and per-phase backing-memory high-water mark. The existing `a5_rounds_1_3_forward` and `a5_rounds_1_3_batch_loss` markers locate span execution. This opt-in diagnostic synchronizes device work and changes fusion, so measure ordinary update throughput separately without it.

Policy **`a5_uniform_round_joint_nll_v1`** explicitly means equal available-call weights. Appendix-E `α̇/(αρ)` assumes an independent continuous masking distribution absent here. Hard-mask fractions instead depend on the learned commitments, and changing layouts change populations. Those fractions determine neither α̇ norρ and cannot be inverted/clamped into a claimed ELBO weight. No extra corruption, teacher forcing or denoiser calls are added.

Retain conditional byte/evidence/mention-head/BoundaryPairScorer/fact/duplicate/linker tasks and their existing coefficients, reductions, intervals and detach rules. Current energy-ranking remains off, and removed energy/type-derived Fact features stay removed. Re-DocRED all-mention coverage uses the circuit's exact role-marginal probability times conditional byte probabilities in its existing query/role mixture, not a raw independent token product. Total training is deliberately multi-task rather than the paper's standalone objective. The full register of paper deviations is in [joint_circuit.md](joint_circuit.md#complete-remaining-deviation-register).

Observed neural field-logit gradients are masked before neural softmax/local normalization using the likelihood's actual evidence mask. Circuit tables/gates and unobserved fields stay trainable; no complete evidence-denominator detach. Empty support has zero mass. Impossible evidence is invalid/no commitment/no fact; known impossible gold is infinite NLL, not zero. Unknown/padding/zero-weight supervision is excluded before gathers, and illegal known coordinates are explicit construction errors.

### Terminal-return policy estimator and compute proxy

For a source-known owner d, let `Q_d` be the detached candidate-quality surrogate
above and `C_d` its accumulated dimension-weighted compute proxy over the actual
sampled trajectory. The return is `R_d=Q_d−compute_weight*C_d`. The production
policy term is
`−action_weight/D Σ_d Σ_{t∈eligible noncap(d)}
log π(a_dt|s_dt) [R_d−stop_gradient(b_dt)]`.
The existing action weight and logical-document denominator D are the only outer
policy scaling. Physical splitting/accumulation never replaces D; empty and
annotation-unknown logical documents remain in that denominator. There is no
additional horizon/bank-reference divisor and no per-trajectory decision mean.

Baseline regression alone uses
`action_weight*baseline_weight/D Σ_d
mean_{t∈eligible noncap(d)}(b_dt−R_d)^2`.
Policy scores include every eligible non-cap action across the owner's complete
actually executed trajectory. Averaging those scores by a sampled decision count
would change the terminal-return gradient and break action-independent
state-baseline cancellation. The score-sum identity follows the episodic
discussion after Theorem1/Eq.2 and §3 of
[Sutton et al., Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://www.cis.upenn.edu/~mkearns/finread/Sutton.pdf);
it does not assert that Codpula supplies this custom controller objective.

All action inputs and host-built returns stay detached from extractor/circuit/
encoder parameters, and policy advantage uses a detached learned baseline.
Unknown owners and terminal-cap choices train neither action head. Wholly
unknown/cap-only records are omitted from the action loss graph, so no spurious
AdamW decay/momentum entries arise from zero-multiplied tracked losses. Mixed
records retain known-owner masking. Eligible forced-cap execution still counts
toward that owner's cost even though the forced choice has no action loss.

The unchanged proxy accounts for four source reads, query projections, relation
output and the small action scorer. A physical call includes all padded token/
query axes and one extra query's launch work, divided among its eligible action
rows. Its dimension-weighted units use reference token width512, hidden512,
relation count942 and the declared992-query/configured-horizon budget. The horizon
normalizes this existing cost estimate, not the policy score sum. Each owner's
`ActionRecord.costs` accumulate into return `cost`; `penalty=compute_weight*cost`
and `net=quality−penalty`. `refinement_compute` sums eligible execution costs,
including cap work. This is neither measured wall seconds nor a shared physical-
trajectory penalty charged identically to every owner. Bank/layout overhead has
no separate timing charge. Existing `refinement_compute_weight=0.01` is unchanged,
not newly calibrated or threshold-tuned.

Actions/proposals retain their indexed RNG streams. No elapsed measurement,
timing barrier, timing capture/replay override or timing-derived action input is
part of this action objective. Fixed-weight diagnostics use the existing action
trace and detached return comparison to reject unmatched graph pairs, while
ordinary runtime/throughput measurements remain separate diagnostics.

## Current terminal confidence and replay policy

For the exact chosen endpoint token representation, confidence always uses the last-call circuit `P_last(R | endpoints)`, excluding R's own commitment. Preserve the committed sampled label; its probability, entropy/margin features, detached duplicate features, slots, calibration and diagnostics all use this current conditional. A committed NO_RELATION stays no fact. No raw writing-call posterior override or fallback remains.

Proposal policy remains **`codpula_joint_sample_document_query_round_field_v1`**, and native v10 retains the commitment identity stated above. Indexed uniforms use resume seed/update/occurrence/document/query/global-round/field during training and sampling seed/stable source-document/query/global-round/field at inference. Packed rows, chunk order, skipped branches, retries and wall time are not RNG identities. Inverse CDF follows ascending legal values; no backend-global randomness, best-of-N or argmax fallback. K64, horizon, objective weighting, confidence, compute-proxy semantics and observed-gradient semantics remain persisted/hashed; no historical dependence cutoff controls learned decisions.

## Immutable v9 donor contract

Only `--import-v9` prepares native v10; there is no historical growth/import
runtime route. The donor is the checksummed live-ba30 A5/K64/ten-call bundle,
not an A4 checkpoint or the LM code source. The destination must be new and
outside the immutable source. Every source/target tensor is classified exactly
once as retained, dropped, row-subset or fresh; undeclared tensors fail.
Preserve compatible values/IDs/moments/clocks and loader/RNG/token/LR state.
Drop old `Gdn2` subtrees/state, obsolete circuit heads and terminal relay Q/O;
initialize all five `KronHolaBidir` subtrees and the declared shared circuit
parameters with disjoint IDs and lazy-zero Adam state. Do not append selected-label
rows: the donor already contains them. The
[full migration contract](joint_circuit.md#extended-explicit-v9-to-v10-import-contract)
specifies the exact row subsets and fresh circuit shapes. No intermediate older
import, equivalent-F1 promise or old calibration reuse is allowed.

Native v10 retains deterministic1:1 gold/predicted episodes and shares learned
alias selection with provided inference.

## Verification and evaluation boundary

Required focused coverage includes independent Kron/HOLA forward/VJP references,
clean-document/cache isolation, exact circuit events and observed gradients,
deterministic indexed sampling, fieldwise bytes/provenance, learned singleton
deferral/commitment with last-active outputs, logical `/10D` joint reduction,
full-trajectory policy sum/baseline-only document means, detached actions,
unknown/cap exclusions, stable event denominators, empty groups and immutable
retained tensor/Adam/clock behavior. See [PLAN](../../PLAN.md#focused-verification-contract).

The historical native cohort has54 row occurrences,53 unique hashes and287 gold
relations, validation identity prefix `f1c5`. Baseline9450 is TP28/FP14/FN259.
The16 historical lost recoveries are exactly7 wrong-R,3 Duplicate,3 component-cap
and3 alias-choice losses. The four corresponding structural repairs remain;
these are not v10 recall measurements. Historical v6@9600 is not new v9 quality.
Immutable evidence remains at `~/.cache/dre-recall-trace/full54/`,
`followup866/` and `proposals027/`. Keep exact native/schema labels and selected
raw-span grounding, source unknowns and repeated-row weighting. Frozen test is
not fitting data; checked diagnostics and overlapping historical views are not
independent selection cohorts.
