# A5 Codpula: mentions first, encoder growth and ten calls

## Prepared v9 policy and historical v6 evidence

The corrected target, not deployed, is
`multilingual_diffusion_relation_extractor_exp004_a5_learned_selection_v9`,
`learned_output_heads_v9`. It keeps the encoder/K64
circuit and replaces fixed selection with explicit schema domains, learned
component/alias utilities, learned document layout/query commitment actions,
compatible group admission and learned representative utility. The exact circuit
and sampler remain; the selection decoder is an explicit paper adaptation.

The running v7 service and monitors are unchanged. The corrected retrain requires
explicit user approval and measured quality gates. An immutable v6 step-9450 import
preserves compatible tensor values/IDs/Adam state, zero-expands Fact inputs and
moments, and initializes new selection modules with zero new representative columns.
Old-policy calibration/selection values are not reused. Production action inputs
stay detached. The v9 policy score sums use one fixed **pre-action** reference scale,
not the random realized decision count; only baseline regression keeps a document
mean. The declared1:1 gold/predicted mix uses the same learned single-alias pool as
provided inference.

Historical fixed-weight CPU replay established input-gradient isolation for the
earlier detached controller, not verification of the v9 objective. The corrected
return is the source-known candidate-quality surrogate defined below minus measured
execution seconds. No v9 test, CUDA, training, quality or latency result is claimed
here. Integrated verification, launch approval, fresh training and native/held-out
quality comparisons remain pending.
See [`PLAN.md` section0.6](../../PLAN.md#06-execution-plan-remove-the-conflicting-policies)
for implementation and quality gates and [README](../../README.md#extraction-and-grounded-outputs)
for current execution/API details.

The measurements and A4-to-v6 cutover below are historical, not current v9
verification or instructions to restore three-plus-seven calls, dependence
cutoffs, retained-first admission, first-legal aliases or the old import route.
The complete native-54 diagnosis later explains why those rules were replaced.
The [joint-circuit reference](joint_circuit.md) retains the probability equations
and marks the historical selection/import/deviation sections explicitly.

## Verified cutover, 24 October 2026

The five previously failing CUDA checks now pass: full denoiser precision,
committed-label calibration, mandatory hard projection, fresh-process checkpoint
roundtrip and source immutability. The imported native-checkpoint check also
passes over ten calls, 90 real queries and 942 relation labels, with no invalid
probabilities or nonfinite logits. These were targeted checks, not another full
suite or a sanitizer run.

The import retained 84,125,615 source parameters and 950 Adam moment tensors.
It removed 14 obsolete controller/marker tensors and 21 old circuit tensors,
including their 35 optimizer IDs, and initialized the 372,224-parameter K64
circuit. All seven immutable A4 source files remained SHA256-identical.

| Completed smoke update | Joint NLL | Raw gradient norm | Update seconds | Source tokens/s |
|---:|---:|---:|---:|---:|
| 8701 | 2.039284 | 8.750391 | 473.479 | 17.234 |
| 8702 | 3.511836 | 13.928277 | 161.133 | 50.170 |
| 8703 | 3.283206 | 16.435026 | 97.972 | 82.748 |

All ten per-call NLLs were finite in every update, with valid commitment counts
and no new allocation or nonfinite failures. The aggregate raw rate was 33.240
source tokens/s, including first-use work; three updates do not establish
steady-state throughput or extraction quality. Peak CUDA backing pages reached
79,040,765,440 bytes against the 80,000,000,000-byte allocation limit, so the
existing retry/splitting path remains necessary.

Production run `runs/prod/exp004-codpula-final-20261024` was launched from the
completed step-8703 smoke checkpoint, retaining its 24,351 continuation tokens
and optimizer/RNG/loader state. Its remaining budget is 19,975,649 source tokens,
with the original endpoint 117,268,124, microbatch document limit 8, a checkpoint
every update, normal validation enabled and two validation documents per shard.
No v6 validation F1 is available yet; the historical v5 score is not a v6 result.

The pinned trainer SHA256 is
`48b6ff311951c7de87930a8c13b38d20c5870a8e32d4e541b4d6f1e909766db3`.
Spark evidence is under `runs/exp/codpula-final-20261024/`:
`gate-results.json`, `source/mentions_first_import.json`,
`smoke-inspection.json`, `policy-hash-reconstruction.json` and
`handoff-validation.json`. The production run records its own deployment
metadata and subsequent live observations.

## Retained architecture and encoder growth

The fifteen-block source sequence is `L W N D F | H W N D F | H W N D F`. Insert exactly two GDN-2, two LocalGlobalRelaySparse and one SwiGLU:

`L W N D F | H W N D F | D H | H W N D F | D H F_2048`.

New one-based positions are **11,12,18,19,20**. Original positions 1–10 stay; original 11–15 remap to 13–17. H_early remains after block 5 and the original final readout moves to the block-20 streams. Keep the original first LocalAttention, the original three 1024-wide SwiGLUs and all source/relay initialization/readout values. There are no new relay slots: all H blocks use the same sixteen document-local relays.

Each new H uses width512, eight64-wide heads and local radius128. Each new GDN-2 keeps4 heads/key32/value64 and the new F alone uses inner width2048. Native A5 serializes exact per-block dimensions. New H/D operators copy values from the nearest compatible **original** A4 operator in the grown schedule, with earlier-original tie breaking, fresh IDs and no old moments. New F is normally initialized. In v9 the terminal H (block19) omits task-unused relay Q/O; original A4 terminal block11 becomes intermediate block13 and gains fresh-ID Q/O copied from original block6. Inserted block12 also copies Q/O from that task-connected block6 donor.

For each new oHC wrapper only, set FP32 write scale to zero, mixer-output columns8..16 and mix bias to zero, and keep mix scale0.01. Read/write branches, stream norms and original stream initialization stay normally initialized/imported. Growth preserves the **source banks and task outputs** for finite FP32 inputs, not arbitrary BF16 bit patterns or the final task-unused relay sidecar. Operators still compute at zero write scale so first-update write-scale/mixer gradients exist; operator residual gradients start after the write scale changes. The terminal H only reads relay K/V and returns its unchanged input sidecar; intermediate H updates remain synchronous. Existing source identity/gradient tests remain required.

The historical encoder-body envelope (excluding token embedding/projection) was25,685,047 original +10,244,463 new =35,929,510. That is not a v9 parameter inventory: terminal relay Q/O alone remove525,312 parameters, and the corrected component profiles determine the current inventory. It is not a live checkpoint count or throughput prediction. The K64 circuit is separately described in [the circuit reference](joint_circuit.md); no decider or retained-marker count is implied here.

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

### Optional state circuit with provisional evidence

Under `learned_output_heads_v9_state2`, unresolved fields enter each call as state
marginals plus a few coherent tuple samples rather than bare `MASK` (see the
[circuit reference](joint_circuit.md#weighted-value-evidence-and-the-optional-state-circuit)).
Earlier draws are provisional evidence, never conditions: in A5 a commit is the stop
decision itself, written all-or-nothing for the query (pair windows) or the document's
queries (span windows) at the call whose learned action stops it, or at the cap. Values,
bytes, statistics and the writing call are stored together once; the query receives no
later call, and output, Fact, energy and rules read that commit. Active queries are
resampled every call from supplied evidence only. Span windows center on draws; pair
windows center R on gold in half the episodes. The state's own per-call gold likelihood
is added to the objective. There is no state controller and no extra action record.

## Objective, evidence and time weighting

Likelihood evidence is supplied-only `E_loss=E_sup`; proposals use `E_commit=E_sup + prior commitments`. Generated values can affect recurrent hidden context but never become gold observations. The exact partial-event NLL is `log Z(E_sup)-log Σ_alternatives Z(E_sup ∧ supervised coordinates)`. Alternatives share one known mask and deduplicate on those coordinates. Unknown fields sum out; the joint likelihood adds no raw relation CE or independent token-endpoint CE. The separate discrete-action objective is defined below.

Within each document/phase normalize eligible query weights once (ordinary1, explicit all-NO_RELATION pair groups use the configured class weight, zero omitted). With logical batch D and configured horizon H (native10), the joint term is **the sum over actually executed calls divided by HD**. Empty documents remain in D; never separately average span and pair phases. The coefficient is fixed1. Metrics are `joint_nll`/`joint_known_queries`.

Every step reports `joint_rounds.rounds` in global call order. Each `joint_nll` is that call's already document/class/round-weighted contribution; their sum equals step `joint_nll`. `candidates`, `committed` and `deferred` are raw field counts over real queries, including those without gold supervision; padding never contributes, and `candidates = committed + deferred`. `forced_by_cap` counts actual forced layout-cap writes, and `cap_queries` counts queries receiving them. These metric reductions share the packed objective readback; measured trajectory timing below separately synchronizes actual execution.

For isolated cost attribution, `DRE_MEMORY_PHASES=1` emits `mention_coverage_joint_begin`/`mention_coverage_joint_end` around each local round's coverage-event circuit evaluation, including the event count and per-phase backing-memory high-water mark. The existing `a5_rounds_1_3_forward` and `a5_rounds_1_3_batch_loss` markers locate span execution. This opt-in diagnostic synchronizes device work and changes fusion, so measure ordinary update throughput separately without it.

Policy **`a5_uniform_round_joint_nll_v1`** explicitly means equal available-call weights. Appendix-E `α̇/(αρ)` assumes an independent continuous masking distribution absent here. Hard-mask fractions instead depend on the learned commitments, and changing layouts change populations. Those fractions determine neither α̇ norρ and cannot be inverted/clamped into a claimed ELBO weight. No extra corruption, teacher forcing or denoiser calls are added.

Retain conditional byte/evidence/mention-head/BoundaryPairScorer/fact/duplicate/linker/energy tasks and all their existing coefficients, reductions, intervals and detach rules. Re-DocRED all-mention coverage uses the circuit's exact role-marginal probability times conditional byte probabilities in its existing query/role mixture, not a raw independent token product. Total training is deliberately multi-task rather than the paper's standalone objective. The full register of paper deviations is in [joint_circuit.md](joint_circuit.md#complete-remaining-deviation-register).

Observed neural field-logit gradients are masked before neural softmax/local normalization using the likelihood's actual evidence mask. Circuit tables/gates and unobserved fields stay trainable; no complete evidence-denominator detach. Empty support has zero mass. Impossible evidence is invalid/no commitment/no fact; known impossible gold is infinite NLL, not zero. Unknown/padding/zero-weight supervision is excluded before gathers, and illegal known coordinates are explicit construction errors.

### Terminal-return policy estimator and measured compute

For a source-known owner d, let `Q_d` be the detached candidate-quality surrogate
above, and let `T_phys` be the **total** measured seconds of the actual physical
trajectory, summed once across its source/pair calls and formation/layout overhead.
Every eligible owner's return is `R_d=Q_d−compute_weight*T_phys`. Per-owner cost
allocation is diagnostic only: using it as the policy penalty would miss effects
of one document's choices on another document's shared padded work.

All owners use the same fixed pre-action reference `C_ref=H(1+32*31)`, where H is
the configured horizon (native10). Reference32 is the approved predicted-bank
size used **only to scale the loss**, never a hard limit on supplied/gold banks.
The divisor never reads bank size, stop time, visited action count or padding.
The production policy term is
`−action_weight/(D*C_ref) Σ_d Σ_{t∈eligible noncap(d)}
log π(a_dt|s_dt) [Q_d−compute_weight*T_phys−stop_gradient(b_dt)]`.
For source-isolated quality, other documents' quality terms cancel in expectation
against a known owner's score. The common compute term retains shared-work
externalities among known owners. This is a **source-known-owner policy update**:
unknown-owner trajectories are treated as detached environment, not assigned
compute-only action supervision. Conditional on those trajectories, the known-owner
score estimator targets expected summed terminal quality minus total measured
physical-trajectory cost with one fixed scale and original logical-document
denominator D. It is not the full global-cost gradient through unknown owners
that share policy parameters. Other physical batches' independent costs are
baselines with respect to these actions; splitting/accumulation never replaces D.
This partial-label quality/forward-cost tradeoff is not an all-document
global-latency optimum.

All action features and host-built returns remain detached from extractor/circuit/
encoder parameters. The baseline fits this same common-cost-adjusted return; its
MSE alone uses the realized eligible-decision mean within d. Unknown owners train
neither action head. Wholly unknown/cap-only records are omitted from the action
loss graph rather than multiplied by zero, so they do not create action-parameter
optimizer entries that could trigger AdamW decay/momentum. Cap work still contributes
to the common cost although its forced choice trains neither head.

The alternatives are deliberately different: an unscaled full score sum estimates
the same terminal objective but recreates bank/horizon-sized gradient magnitudes;
dividing by random realized decision count instead differentiates a
normalized-return surrogate and breaks ordinary state-baseline cancellation when
the same random denominator divides the baseline. One fixed reference preserves
the requested document-scale control without random-denominator bias or unequal
actor-dependent scaling. Banks larger than the reference remain valid and are
never silently truncated. No empirical quality improvement is claimed.
The score-sum identity and action-independent state-baseline cancellation follow
the episodic discussion after Theorem1/Eq.2 and §3 of
[Sutton et al., Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://www.cis.upenn.edu/~mkearns/finread/Sutton.pdf);
they do not assert that Codpula supplies this custom controller objective.

`ActionRecord.costs` and return `cost` are allocated diagnostic **wall seconds**;
return `policy_cost` is the common total, `penalty` is its weighted penalty, and
`net` is the actual quality-minus-common-cost target. `refinement_compute` sums
measured intervals once, not `policy_cost` once per owner.
`refinement_compute_weight` is quality penalty per second (existing0.01 is kept,
not calibrated or threshold-tuned). Training drains the calling Burn fusion
stream/device before and after rollout preparation and every executed whole
padded forward/commit/feedback transition. Full physical token/query padding,
inactive padded neighbors and launch work therefore remain inside the measured
interval. For diagnostics, a whole call's seconds are shared equally among live
logical documents, then among that document's eligible action rows; allocation
never removes shared work or changes the common policy penalty.
Formation/link/selection and pair-layout/context/feature
construction have separate synchronized measured overhead intervals, including
zero-pair documents. No dimension-weighted FLOP constant or missing calibration
table is used. Cached once-per-source encoding/head work, supervised auxiliary
loss construction, backward and optimizer work are outside this action-dependent
forward-cost reference; this is not full update time or exclusive GPU kernel time.

Actions/proposals retain their existing indexed RNG streams. Measured times never
supply a seed, threshold, action input or proposal-selection rule.
Wall-time noise, first-use compilation and external contention remain measured
noise, not deterministic hardware-independent compute units. Inference does not
enable these training timing barriers. Explicit fixed-weight diagnostics can
capture actual measured intervals and replay **those** detached charges while
separately recording fresh elapsed times; replay rejects different joint proposals,
action decisions or timing-boundary counts and is never a production override.

## Current terminal confidence and replay policy

For the exact chosen endpoint token representation, confidence always uses the last-call circuit `P_last(R | endpoints)`, excluding R's own commitment. Preserve the committed sampled label; its probability, entropy/margin features, detached duplicate features, slots, calibration and diagnostics all use this current conditional. A committed NO_RELATION stays no fact. No raw writing-call posterior override or fallback remains.

Proposal policy remains **`codpula_joint_sample_document_query_round_field_v1`**; native commitment identity changes with v9's fixed-capacity terminal estimator and measured-second cost. Indexed uniforms use resume seed/update/occurrence/document/query/global-round/field during training and sampling seed/stable source-document/query/global-round/field at inference. Packed rows, chunk order, skipped branches, retries and wall time are not RNG identities. Inverse CDF follows ascending legal values; no backend-global randomness, best-of-N or argmax fallback. K64, horizon, objective weighting, confidence, cost units and observed-gradient semantics are persisted/hashed; no historical dependence cutoff controls learned decisions.

## Fresh import, not resume of the superseded A5 run

```sh
prod_train --import-v4 SOURCE_A4_STEP8700 NEW_OUTPUT_DIRECTORY
```

The destination must not exist and must be outside the immutable source. Verify every source checksum including discarded calibration, original v4 policy, exact A4 tensor shapes/dtypes/unique IDs and optimizer records. Both `manifest.optimizer_steps` and `resume.next_step` must be **8700**. Require phase2/actual phase1 finish and no pending nonfinite record. A latest symlink/directory name is not the counter. Native v4/v5 load is rejected; retained earlier import routes precisely reject unsupported architectures.

The import-only historical schema does not instantiate A3 or load old weights through the new native model. Compatible source tensor bytes/IDs and Adam moments/counters survive the declared encoder remap. Remove every `refinement_decider.*` and `denoiser.retained_markers` tensor/state. Discard/reinitialize the **entire old joint-circuit namespace** with fresh K64 IDs and lazy-zero Adam states; do not pad/copy32-state leaves/transitions or retain their moments.

Extend **only `denoiser.step_embedding.weight`** from8×512 to10×512: original rows0–7 and ID survive, rows8/9 are independent copies of row7, appended moment rows zero, original tensor counter unchanged. This adds **1,024 weights**. The removed decider has no embedding to widen. Initialize the approved five new encoder blocks and mention head as above, including copied mention-byte projections. Reports distinguish retained, removed decider/marker, reinitialized old circuit, one extended embedding and new A5 growth, with source manifest checksum/source-target K/objective/policies.

Historical v6 import preserved loader/clock/LR state and declared a50:50→25:75 curriculum. Its A5 fast path did not execute the declared gold episodes; this was a defect, not measured training coverage. Corrected v8 explicitly samples1:1 gold/predicted episodes, records actual counts/unavailable causes and shares learned alias selection with provided inference.

The historical endpoint arithmetic is97,268,124+20M=117,268,124 tokens, but source verification controls actual import values. Preserved historical metrics/selection records are history, not evidence that v6 is trained/calibrated/deployable. Rollback uses an untouched historical A4-compatible revision and its own policy; v6 does not silently reinterpret it.

## Verification and evaluation boundary

Main runs serial CPU mathematical/production/import tests once after all slices land, then only authorized real-K64 CUDA/sanitizer/import/training smoke. Required coverage includes exact enumeration/partial events/observed gradients/zero mass, candidate-subset absolute dependence and deterministic CDF, fieldwise bytes/provenance, singleton round4 commitment retained through10 while current confidence changes, logical-batch10D reduction, retained auxiliary gradients, optimized/general equivalence and strict source/Adam immutability. Encoder growth, mention enumeration/byte alignment, packed isolation, known-only partial sources, union/link/cap and existing LR regressions stay required.

Compare selected v6 with immutable final A4 only using clearly recorded matching cohorts/evaluator identities and actual execution policies. Native1000-row validation is for development/selection; historical216-row continuity is a separate view, not an independent test set. Open native test only after selection/threshold decisions. Preserve exact raw UTF-8 bytes, selected-span/group membership grounding, hard ontology constraints and unknown-output counts. Historical performance observations are not K64 forecasts; real memory/throughput must be measured without weakening mathematical correctness.

## Per-gold recall diagnosis, 26 October 2026

### Full native cohort and exact replay

The test-only root-library diagnostic
`train::production_loop::diagnosis::production_gold_pair_trace` consumes pinned
phase-2 bundles and existing captured inference decisions. `DRE_DIAG_COUNT=54`
selects all 54 native validation rows in original order, including the repeated
record: 53 unique hashes, 287 gold triples. Paired identity includes native row,
canonical record hash and occurrence; deduplicating by hash would change weighting.
The earlier eight-distinct-document, 33-gold diagnostic was exploratory and is
superseded by this complete cohort.

Environment inputs are `DRE_DIAG_WEIGHTS`, optional `DRE_DIAG_BASELINE_WEIGHTS`,
their corresponding `*_SHA256` model pins, and a new relative `DRE_DIAG_REPORT`
below ignored `runs/exp/`. Cohort settings come from the actual resume loader or
explicit `DRE_DIAG_OPTIONS`, not a replacement validation seed. CUDA needs
`DRE_TEST_GPU=1`; `DRE_DIAG_CPU=1` selects the plain CPU fallback.
Full-cohort mode rejects `DRE_DIAG_RECORD_HASHES`. Checkpoint, policy, tokenizer
and ordered cohort/shard identities are recorded.

Baseline 9450 ran first and exactly reproduced recorded `[TP,FP,FN]=[28,14,259]`.
The runner refuses the current comparison if that gate fails. The comparison is
against pinned **9786, not 9750**; exact 9750 weights were overwritten.

| Native exact metric | Best 9450 | Pinned 9786 |
|---|---:|---:|
| True positives | 28 | 19 |
| False positives | 14 | 13 |
| False negatives | 259 | 268 |
| Precision | 0.666667 | 0.593750 |
| Recall | 0.097561 | 0.066202 |
| F1 | 0.170213 | 0.119122 |

There are **16 lost**, **7 gained**, 12 persistently recovered and 252 persistently
missed gold triples. The lost recoveries partition into seven retained wrong
relations, three Duplicate losses, three inventory losses and three endpoint
representation losses (two lost before terminal, one never selected).

| Exclusive per-gold attribution | Best 9450 | Pinned 9786 |
|---|---:|---:|
| Recovered | 28 | 19 |
| Missing inventory endpoint | 158 | 141 |
| Endpoint pair never selected | 32 | 48 |
| Endpoint pair lost before terminal | 13 | 19 |
| Retained wrong positive relation | 37 | 37 |
| Retained NO_RELATION | 5 | 8 |
| Correct relation rejected by Fact | 7 | 7 |
| Correct relation removed by Duplicate representative | 7 | 8 |

Zero-mass and final projection/energy-loss buckets are zero in both. These are
earliest observed decisive categories with cross-query rescue, not additive counts
of every failed alternative. Independent endpoint/gate flags can overlap and need
not equal this partition. The old `wrong_boundary_or_no_answer` category uses
SlotReports, which omit retained-NR/zero-mass rows; it never proved physical pair
absence.

ReDocRED is a separate persistent failure: both native rows recover **0 of 58**
gold triples at either checkpoint. At 9786 its exclusive misses are 15 inventory,
29 never-selected pair, one lost-before-terminal pair, eight retained NO_RELATION,
three retained wrong positives and two Fact rejections. Inventory misses improve
from 26, but no relation is recovered; more head coverage alone is insufficient.
These cases are included in the bank/alias, learned commitment and source-valid
supervision requirements, not explained away by the 16 newly lost relations.
The trace identifies where these facts fail; it does not prove a separate
ReDocRED target-construction bug or isolate why its trained NR scores win.

### Proposal, bank and alias failures

Among 303 native entities participating in positive gold relations, exact head
coverage improves **194 to 216** and final inventory coverage improves **171 to
187**. Thus the relation regression is not an aggregate collapse of head coverage.

Component selection nevertheless has an unconditional retained-presence priority
over head score. Of 60 head-only positive-gold entities at 9450, only four survive;
of 64 at 9786, only eight survive. Both discard 56. All 54 documents select 32
components; the maximum positive-gold entity requirement is 22. This supports
learning which components enter the budget, not immediately raising the budget.
All three newly lost inventory cases still have an exact proposal in at least one
stream; cap selection removes it. In two, exact head scores actually increase.

Admission and endpoint choice are different decisions. At 9786, 62 of the 67 gold
triples in the never-selected/lost-before-terminal buckets have a kept exact alias
omitted by first-legal-member endpoint construction. Four have a cap-excluded
endpoint; one has both entities merged into a single component, whose self-pair
is excluded. These are current reachability failures, not 67 newly regressed facts.
The three newly lost representation cases preserve their exact head-proposed,
retained and kept aliases, but select shorter members instead:
`[130,144)` becomes `[130,142)` in row 25; `[70,76)` becomes `[70,75)` in row 41
(two facts). Correct aliases have higher head scores in both examples.

A CPU geometry probe using saved width **W=28** proves all 764 source-known aliases
have legal representations; the largest minimum width among positive-relevant
aliases is 16. An additional encoder/H2-only CUDA probe then runs the unchanged
public decoder once per document and reconciles every entity/alias exact-head flag
against the full extraction capture on all 108 exposures. It reads only targeted
gold interval scores for attribution; gold does not condition the forward/decode.

| H2 cause among positive-relevant entities absent from both streams | Best 9450 | Pinned 9786 |
|---|---:|---:|
| Above-cutoff legal alternative excluded by document top-K | 55 | 43 |
| Saved joint-score cutoff | 4 | 2 |
| Byte-alternative pruning | 0 | 0 |
| Illegal geometry / saved width | 0 | 0 |
| Total | 59 | 45 |

These are observed decoder decisions, not promised recoveries from changing K.
Train/audit the actual interval-plus-byte ranking and downstream component utility
under resource limits, preserving unknown-span masks. Do not lower the score
cutoff, sweep rho or enlarge W as a substitute.

### Commitments, schema competition and random identity

With fixed pair endpoints, relation R is the only unknown field; the paper's
dependence is exactly zero for that singleton. The current first relation call
(round 4) commits immediately and later calls cannot revise the label. Eight missed
gold triples at each checkpoint have a terminal gold argmax blocked by a retained
different label. First observed retention is not a reconstructed write timestamp,
and a later correct posterior is not proof that a different rollout would recover.

The model also competes over native namespace-qualified labels without a requested
output-schema domain. The lost `689985-0` director example retains/emits
`sredfm:director` instead of `redfm:director`, despite both mapping to P57.
Other similarly named labels are not interchangeable (country P17 versus country
of origin P495). Native evaluation must remain exact, not strip prefixes.

All seven newly lost wrong-relation cases preserve selected source spans but move
to different query indices. The current sampler seed includes query and bank
indices; reconstructed first-relation uniforms change in every case. Therefore
terminal posterior shifts alone cannot isolate learning from different draws or
context. No same-draw counterfactual was run. The next policy needs stable logical
pair identity, with an explicit seed-policy version, not argmax sampling.

### Duplicate grouping is a separate observed loss

An eight-extraction follow-up on four records preserves all original per-document
primary scores and exports captured duplicate components, link paths, predicted
entity IDs and prepared pre-projection relations. All three newly lost Duplicate
cases have direct links to different predicted subject groups with the same
prepared relation (probabilities approximately 0.959, 1.000 and 0.993).

A persistent Dutch place-of-death miss follows `302 → 54 → 240` at 9450:
both initial nodes retain place of death, while the representative retains date
of death. The two captured edges have probabilities 0.777 and 0.815; predicted
subject groups also differ. Current 9786 has the same kind of relation-crossing
path. This is not a reported-label/projection artifact or raw-argmax substitution.
Union-find transitivity and max-Fact representative selection need joint training
targets and consistency review. Gold native IDs are not deployment inputs;
predicted IDs can themselves split true aliases, so a hard ID-equality rule is
not automatically a sound repair.

### Verification and next model policy

Full-cohort attribution passed 22 focused CPU checks and 108 CUDA extractions.
The focused extension passed five additional CPU checks (four Duplicate, one
geometry), its geometry command and eight CUDA extractions. The H2 probe passed
three CPU ranking/alias checks and 108 encoder/head-only CUDA forwards, completing
in 131 seconds. No broad suite or new standalone test binary was queued.

Diagnostics used the existing root test binary and external build/kernel caches,
a strict 4 GB allocation cap and 27 GB reserve, with admission accounting for
training growth to 80 GB plus 2 GB margin. Training remained active with the same
PID and zero restarts; no active validation was interrupted. No model, optimizer,
threshold, training budget or service was changed. Timings are not controlled
performance comparisons.

`PLAN.md` section 0 is the single integrated correction: explicit schema domains,
trained layout/commitment actions, joint-score proposal ranking, learned bank and
alias selection, consistent Duplicate grouping/representative utility, and stable
logical-pair randomness. The fixed three-call transition and singleton commitment
are addressed together, not replaced by another hand-set round. This is a
versioned extraction-policy adaptation, not a claim of unchanged paper decoding.
No quality gain is measured until that policy is implemented and trained.

Complete local evidence is under `~/.cache/dre-recall-trace/`:
`full54/` (complete trace and per-gold lost/gained/persistent joins),
`followup866/` (geometry and Duplicate components), and `proposals027/`
(complete head probe, strict reconciliation and per-entity cause records).
