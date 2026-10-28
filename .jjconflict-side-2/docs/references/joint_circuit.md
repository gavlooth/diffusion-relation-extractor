# A5 joint probability circuit: K64 and v9 learned extraction selection

## Scope, sources and status

The normalized five-field circuit, exact conditional sampling, distinct evidence,
observed-gradient and zero-mass contracts below remain applicable to v9. Neural
relation logits additionally receive the explicitly requested legal-label domain
before normalization. The current learned selection decoder is specified in
[`PLAN.md` section0.6](../../PLAN.md#06-execution-plan-remove-the-conflicting-policies).

The fixed three-span/seven-pair rollout, dependence cutoff/minimum selection,
automatic singleton commitment, native v6 identities and A4 import below are
historical. They are not runtime alternatives in v9. The nongrown diagnostic uses
the same learned actions, exact sampler and explicit domains, with its own declared
resource limit.

Primary source: Shao et al., *Learning to Couple: Context-Adaptive Joint Denoising for Diffusion Language Models*, [arXiv:2610.25723v1](https://arxiv.org/html/2610.25723): [§3 Eq. 7](https://arxiv.org/html/2610.25723#S3.E7), [§4 Eqs. 10–11](https://arxiv.org/html/2610.25723#S4.E10), [§5 Eq. 12](https://arxiv.org/html/2610.25723#S5.E12), [Appendix D.1 Eq. 16](https://arxiv.org/html/2610.25723#A4.SS1), [Appendix E](https://arxiv.org/html/2610.25723#A5), and [shared training settings](https://arxiv.org/html/2610.25723#A1.SS1). [A5 architecture and import](a5_mentions_first.md) records the extraction-specific continuation contract. The complete remaining-deviation register is below; none is a quality or theoretical-equivalence claim.

**Status:** experimental v8 is still running unchanged; corrected v9 is prepared,
not launched. Historical v6 measurements remain historical. Focused verification
and trained quality must be recorded separately; implementation is not deployment
approval. V9 retains task-schema conditioning, learned phase/commit actions and
learned mention/group/representative selection. Its expected-terminal-return
correction keeps detached action inputs and sums the complete eligible trajectory
policy scores with the existing fixed action-loss coefficient divided by logical
documents. Only baseline MSE uses the per-document eligible-decision mean. Return,
compute coefficient0.01, unknown masks, cap exclusion and learned stopping are
unchanged; no fixed schedule or extra scale is introduced. These remain explicit
extraction adaptations relative to the paper, not probability-equivalent decoder
replacements. Current identities/import rules are in [the A5 reference](a5_mentions_first.md);
native v8/v7 resume is rejected in favor of explicit immutable-v6 fresh import.

## Five-field normalized joint model

Field IDs/order are `0=R, 1=SS, 2=SE, 3=OS, 4=OE`. R includes `NO_RELATION`. Endpoint values are inclusive absolute packed-source token coordinates belonging to the query's document, plus `context.none`. Raw byte spans retain exclusive end offsets; bytes and evidence are not extra circuit variables.

Let neural relation/pointer logits, including the cached mention prior and legality masks, be `ℓ_f`. Training uses `ψ_f=softmax(ℓ_f)`. Decode temperature `γ` divides **only the neural logits before local normalization**; production imports record `γ=1`. Transition probabilities and normalized circuit marginals are not tempered.

For state z and field f, the leaf is

`g_{f,z}(v) = ψ_f(v) exp(e_{f,z}(v)) / Σ_u ψ_f(u) exp(e_{f,z}(u))`.

The relation table and source-content endpoint projections produce log reweighting terms with `c=8`. Subtracting a statewise maximum changes the exponential to `exp(e-max)`; its range on supported values is `[exp(-16),1]`, not `[exp(-8),exp(8)]`. That numerical shift cancels in the local normalizer. It cannot create support for an empty leaf.

The joint distribution for one call/query is

`P(x)=Σ_{z₀…z₄} a(z₀) [Π_{e=0}³ T_e(z_e,z_{e+1})] [Π_{f=0}⁴ g_{f,z_f}(x_f)]`.

Initial and transition rows remain softmax-normalized, using destination-state context gates from that call's hidden vector. Endpoint tables are shared over the cached source across calls. All potentials, gates, supports and local normalizers stay frozen across evidence/conditional queries **within** a call: reconditioning does not rerun projections or the denoiser. Source-shared matrix multiplication normalizers avoid a `[batch,query,position,state]` allocation.

Normalization requires nonempty supported leaves and positive local normalizers. Conditioning additionally requires positive total evidence mass. An unknown empty-support leaf contributes `log_total_mass=-∞`, not log mass zero. Illegal known values have zero mass. Impossible conditioning leaves all conditional log probabilities at `-∞`; it does not fabricate a delta for a known field, a uniform posterior, or a raw-head fallback.

At H=512, R=942 and K=64 the circuit contains exactly

`K(R+9H+4K+10) = 372,224`

parameters (K32: 182,016). Transitions grow fourfold; leaf/router widths double. These are shape/count consequences, not measured memory or speed results. Initialization remains small-random leaves, uniform initial/transitions and zero gate logits.

### Fused transition messages

GPU circuit consumers use the same FP32 transition-step operation for attached likelihood/marginal messages, detached decisions/dependence, alternative-event scores, and sample-dependent forward updates:

- Forward: `a_next[j] = logsumexp_i((a[i] + emission[i]) + T[i,j])`.
- Backward: `b_prev[i] = logsumexp_j(T[i,j] + (emission[j] + b[j]))`.

Each step launches one kernel and allocates only its `[B,Q,K]` result, rather than materializing broadcast-add and exponential `[B,Q,K,K]` intermediates. A thread owns one output state and makes two stable-reduction passes; accumulation, maximum, exponential and logarithm are FP32. The implementation reads actual strides for inputs and outputs, including broadcast, sliced and transposed views, without contiguous copies. There is no fixed K64 cap, shared-memory matrix, probability cache or per-step workspace. An all-`-∞` reduction returns `-∞` and has exactly zero VJP support without evaluating `-∞ - -∞`. Empty query layouts return empty tensors without an empty-grid dispatch.

Empty batch/query candidate masks return before broadcast expansion, so sampling and dependence reads do not request an illegal zero-sized `expand`. Consumer edge checks retain zero-query coverage and also exercise zero-batch and jointly empty layouts.

Only an actual all-`-∞` reduction is classified as impossible: NaN scores propagate through the maximum and result instead of being mistaken for absent support, including rows containing only NaNs and `-∞`. Invalid `+∞` scores also remain nonfinite. CUDA regressions exercise these forward/VJP paths separately from legitimate zero-mass rows.

The custom first-order VJP uses one kernel: each reduced-input state owns its transition-gradient row (column in the backward-message direction) and sums its additive-input gradient. Message and emission gradients share one result buffer; transition gradients are allocated/written only when that parent is tracked, and unneeded vector gradients likewise have no full-sized allocation. It retains only the input handles and step output, not the broadcast scores or softmax probabilities. Evidence stop-gradient masks remain upstream and unchanged. Prepared evidence caches its identical final log mass for repeated proposal/dependence/conditional reads.

A whole-chain kernel would remove another three dependent launches, but would need multi-output/checkpoint differentiation and cannot incorporate the sample-dependent emissions before each categorical draw. The common transition step covers those consumers without a second chain framework. These are launch/storage consequences of the implementation, **not measured speed or memory results**; integration timing remains required. Reordering FP32 reductions may move a sample lying extremely close to a CDF threshold without changing the intended distribution, so mathematical distribution/gradient checks must not be replaced by an exact discrete-identity claim.

The existing relations library test binary contains independent scalar-FP64 forward/full-VJP checks at K1/K3/K32/K64, four-edge K64 chain gradients, strided/broadcast inputs and upstream gradients, all-impossible support, selective tracked parents, aliased additive inputs, detached decisions, and zero queries. Its K64 consumer checks cover both message directions, direct/prepared evidence, alternative-event loss, exact observed-neural-gradient masking, current relation confidence, general/fixed-endpoint sampling, singleton dependence, padding and empty layouts. These checks are added but unexecuted here; existing exhaustive small-state raw-parameter/finite-difference oracles remain independent.

## Distinct evidence sets

- `E_sup`: real externally supplied endpoints from `PointerState::circuit_evidence`; no known relation. Empty in span calls; four known endpoints in pair calls. Padding is never evidence.
- `E_commit`: supplied evidence plus fieldwise model commitments made **before** the call. Used for proposals/dependence; supplied values take priority and never change.
- `E_loss = E_sup`: the recurrent supervised likelihood conditions on supplied endpoints, not model commitments. Model-generated context still affects the hidden state and call's parameters.
- `E_out`: exact endpoint tokens selected for output, supplied endpoints taking priority and R unknown. Used for terminal relation confidence.

Thus training optimizes the exact conditional `P_{θ_r}(gold event | E_sup)` for each instantiated recurrent model. It is **not** the literal iid-corruption `p(x₀|xₜ)` when recurrent model commitments differ from gold. Promoting wrong sampled values to observations would make gold impossible; promoting a complete correct tuple would extinguish subsequent losses. Supplied-only conditioning is an explicit deep-supervision adaptation, not a proof of equivalence.

### Observed neural-potential gradients

Before neural log-softmax and local normalization, each observed field logit vector is replaced by its detached value with an exact-shape selection mask:

`ℓ_used = where(E_loss.known, stop_gradient(ℓ), ℓ)`.

Forward values do not change. The same masked potential feeds positive/conditioning passes and every differentiable conditional from that call. Detaching only gathered gold scores or the complete conditioning denominator is wrong. Circuit tables, gates, transitions and unobserved potentials retain gradients; observing a neural endpoint vector does not freeze every source-encoder contextual path. A separately differentiable commitment-conditioned readout must instantiate its matching evidence-gradient mask.

## Direct partial-event conditional likelihood

A group g has one supervised field mask `A_g`, mutually exclusive alternatives `V_g` on those coordinates, and positive finite query weight. Its event is `G_g = ⋃_{v∈V_g}{x:x[A_g]=v}`. The only optimized five-field objective is

`ℓ_{r,g}=log Z_r(E_loss,g) - log Σ_{v∈V_g} Z_r(E_loss,g ∧ x[A_g]=v)`.

Unknown fields are summed out exactly. Deduplicate alternatives on known coordinates, including byte aliases mapping to the same token event. All alternatives in one group share the same mask, so the union is disjoint. Subject endpoints come from one annotated mention and object endpoints from one annotated mention; starts/ends are not independently cross-producted. A multi-label target is `-log(p₁+p₂)`, not an average of per-label negative logs.

Unknown, padded and zero-weight queries are omitted **before** tensor normalization/gather. No groups returns graph-free scalar zero/count zero. A valid positive-weight event of zero probability has `+∞` NLL; an impossible conditioning event is explicitly invalid/nonfinite and follows existing nonfinite handling. Neither is silently dropped or clipped. Illegal known coordinates/ownership are target errors with query/group context; unknown coordinate placeholders are sanitized before any gather.

### Historical v6 rollout and available-call likelihood reduction

V7 uses variable executed calls and per-document formation windows, not the fixed
sequence described in the historical paragraphs below. Each executed joint term
retains equal available-call `/10D` weighting; learned-action and utility losses
are separate objectives. Missing calls do not receive invented likelihood terms.


Calls 1–3 reuse the **same first-call detached matching assignment**. Matched released triples preserve relation labels and coherent span alternatives. Relation remains latent during span inference but receives likelihood gradients when labelled. Unknown relation and one-role-only targets genuinely use partial-event marginalization; unmatched queries without any supervised coordinate have no joint term. Known-only all-mention supervision does not invent an unlabelled relation pair.

Calls 4–10 optimize the sum of known-label conditional probabilities `P(R∈L_q | supplied fixed bank endpoints)`. Endpoints are evidence in both passes, not additional endpoint targets. Entity identity eligibility remains the old known-relation eligibility; legal predicted-bank endpoints need not be an exact annotated mention. Labelled `NO_RELATION` is supervised; unresolved/unknown relation is absent.

Let D be the original logical batch document count. Within each document and phase, ordinary/positive group weight is 1 and explicit all-NO_RELATION pair groups use the existing `no_relation_weight`; zero means omitted. Normalize once to `v_g=a_g/Σ_h a_h`. The optimized joint term is

`L_joint=(1/(10D)) Σ_d [Σ_{r=1}³ Σ_{g∈span(d)}v_g ℓ_{r,g} + Σ_{r=4}¹⁰ Σ_{g∈pair(d)}v_g ℓ_{r,g}]`.

Empty documents contribute zero but remain in D. There is no independent `/3 + /7` phase average, alternative-count average, physical-row average, or optional joint coefficient. Metrics are `joint_nll` and `joint_known_queries`; any baseline relation diagnostic remains separate.

### Why equal-round weights are an adaptation

Appendix E assumes an independent absorbing corruption with differentiable increasing `α(t)` and timestep density `ρ(t)`, giving `w(t)=α̇(t)/(α(t)ρ(t))`. For independent linear `α(t)=t` and uniform sampling this is `1/t`; its result is an ELBO lower bound, not equality to marginal denoising losses.

A5 has no such corruption distribution. Before span call 1 its hard-mask fraction is 1; before calls 2/3 it is `(5-c_r)/5` for query-dependent committed endpoint count c. Before pair call 4 it is 1/5. Positive-mass pair queries commit singleton R immediately, so before calls 5–10 it is zero. Source/pair rows are different populations and the round-3/4 transition is not a single five-field sample path. Realized fractions define neither α̇ nor ρ.

Therefore use `w₁=…=w₁₀=1`, policy **`a5_uniform_round_joint_nll_v1`**, with the `/10D` reduction above. This is equal-round conditional likelihood, not Appendix-E weighting or a diffusion ELBO. Do not use inverse realized mask fractions, epsilon clamping, `10/r`, or an arbitrary pair factor five.

### Removed and retained tasks

Remove the factorized likelihood-ratio correction, independent production relation CE, independent token-endpoint CE, and every A3 acceptance/replacement/keep/remask/exploration objective and parameter. Neural relation/pointer heads remain trainable through joint likelihood.

Retain conditional byte NLL (without multiplying a raw token posterior), evidence CE and uncoupled soft evidence updates with terminal last-call evidence, query-independent mention BCE/byte loss/prior/top-K (`mention_head_loss_weight=0.2`), BoundaryPairScorer, fact, duplicate, linker, energy and baseline/phase-1 tasks. Preserve their existing coefficients, eligible-document/query reductions, phase intervals and detach behavior.

Re-DocRED mention coverage replaces the raw token product with the same circuit's exact partial-role probability:

`L_cov(m)=-log[(1/(2Q)) Σ_a P(X_role=(token_start,token_end)|E_sup) p_byte,start p_byte,end]`.

Preserve exact raw-span representations, query/role mixture, document normalization and coefficient; deduplicate token/byte representations. R and the other role are marginalized. This retained extraction auxiliary supplies real unknown-relation supervision and is not a second raw token CE.

## Exact sampling and historical v6 commitment selection

Exact sampling and the dependence formula remain. The cutoff/minimum and fixed
layout selection paragraphs below describe v6 only. V9 instead trains categorical
continue/form-bank and continue/commit actions; singleton zero dependence does not
force readiness. Resource-limit completion is reported separately.


Every real positive-mass query samples all still-uncommitted active fields from the current call's exact conditional. Sequential inverse-CDF categorical sampling in fixed field order is an exact joint sampler; sequential argmax is not. Span proposals integrate R out. Pair proposals sample R given supplied endpoints.

Use one explicit uniform in `[0,1)` per logical document/query/global-round/field. Training keys include resume RNG seed, update, occurrence and document identity; inference uses `train.sampling_seed` plus stable source/document identity. Padding, packed row, chunk order and retries are not identities. Consume each indexed variate regardless of skipped known/padded branches. Choose the first ascending legal value whose cumulative mass is strictly greater than the uniform, with last positive class only for final cumulative roundoff. No backend-global draw, retry, extra denoiser call, best-of-N or argmax fallback is allowed.

For candidate subset C and proposals held fixed, use

`δ_i=|log Z(E_commit∪C)-log Z(E_commit∪(C\{i}))-log Z(E_commit∪{i})+log Z(E_commit)|`.

Commit **simultaneously** every finite `δ_i<0.05` nats. Equality defers unless selected by the minimum or cap rule. If none qualifies, commit exactly one minimum, breaking ties by `R,SS,SE,OS,OE`. Do not update evidence/recompute dependence partway through a selection. A singleton commits immediately with δ=0 and no leave-one-out work; no candidates is a no-op. A final layout call commits all remaining active fields. Undefined zero-mass conditionals produce no commitment/fact and enter invalid-query handling, not the minimum rule.

The threshold is an operating point borrowed from the paper's deferral example, not a universal optimum. Candidate width is all remaining active fields: at most four for spans and one for pairs. The state is `commit.known:[B,Q,5]` / `commit.values:[B,Q,5]`. Supplied/committed fields are hard-visible with exact ordinary field embeddings; deferred fields use mask embeddings and visibility zero. No soft proposal leaks into a deferred field; no retained-marker parameter remains.

Calls 1–3 activate only SS/SE/OS/OE; relation/evidence inputs stay hidden. Each endpoint stores legal byte argmax at its sampled token when committed (NONE offset zero). Endpoints can commit on different rounds; a complete role's writing round is their maximum. Only coherent complete non-NONE raw roles enter the bank. Incoherent roles are not swapped, repaired, resampled or invented into a fallback mention. At round 3 the cap completes remaining endpoints, not R.

After round 3 merge the head and complete committed mention streams, link once, select the existing 32-entity predicted bank and freeze it. New pair rows get new empty R commitment. All endpoints are supplied; singleton **R commits in round 4 and never changes in 5–10**. Those later calls remain for approved recurrent deep supervision, evidence/output heads and terminal confidence, not seven dependence decisions. Genuine provided-entity inference uses its ten-call single layout and commits R on its first call. The explicitly labelled equal-eight-call diagnostic uses the same commitment rule.

## Current relation confidence, never a retained raw posterior

For exact output endpoint tokens `s_out`, read

`p_out(R=l)=P_last(R=l,s_out)/Σ_j P_last(R=j,s_out)`.

Ignore R commitment as conditioning evidence. The sampled committed label remains the label; confidence is its component in this **last-call current circuit conditional**, not a replacement argmax. Committed NO_RELATION stays no fact. This distribution feeds confidence, entropy/margin features, duplicate features with their existing detach, slot reports, calibration and diagnostics. Supplied endpoint token representations/bytes remain exact. No writing-call raw posterior cache or hidden fallback is retained.

Hard output projection receives committed labels as explicit per-fact domains, not as negative-infinity score sentinels. Both exact search and limited-search fallback may keep that positive label or reject the fact, never replace it with another positive label. Unfixed diagnostic projection retains its separate all-hard-allowed-label behavior, including underflowed scores. Replay comparisons must also preserve source identity: it is part of the deterministic proposal stream, alongside source bytes, seed, query, round and field.

## Historical v6 identities and A4 import

- `learned_output_policy="learned_output_heads_v6"`
- `model="multilingual_diffusion_relation_extractor_exp004_a5_codpula"`
- posterior policy `version=11`
- `candidate_policy="length_scaled_mentions_first_codpula_a5_20261024"`
- `joint_weighting_policy="a5_uniform_round_joint_nll_v1"`
- `commitment_policy="codpula_absolute_dependence_commit_v1"`
- `proposal_rng_policy="codpula_joint_sample_document_query_round_field_v1"`
- threshold 0.05 nats; neural-potential decode temperature 1.0; K64; leaf c=8.

The fingerprint binds model shape, identities, threshold, replay seed/indexing policies, both caps, current-conditional confidence and observed-gradient semantics. Native v4/v5↔v6 mismatches are errors; missing defaults or unmatched tensors cannot turn an old bundle into v6. No existing calibration attaches to the target.

Policy metadata separates proposed and provided modes explicitly: production `proposed_window_caps=[3,10]`, versus `provided_window_caps=[10]` with four supplied endpoints, only R active, and relation commitment on call1. Nongrown diagnostics record `[8]` for each mode. Assertions cover these payloads; they are added acceptance checks, not reported execution results.

Use `prod_train --import-v4 SOURCE_STEP8700 NEW_OUTPUT`. The destination must not exist and must be outside the immutable source. Verify checksums of **all** source members, including calibration that will be discarded, and verify `manifest.optimizer_steps == resume.next_step == 8700`. A directory name/latest symlink is not the persisted position. Pending nonfinite records fail. Earlier retained import entries precisely reject unsupported sources.

The immutable source manifest's `pointer_candidates` wire value is exactly `"any_source_byte_boundary"`, without a descriptive suffix. The import regression reads the captured step-8700 manifest fixture directly and checks every required historical policy value; an invented self-consistent test manifest is not evidence of compatibility with the real source.

The import-only A4 schema verifies policy, exact historical names/shapes/dtypes and unique parameter IDs without constructing a legacy controller or running legacy inference. Initialize a separate v6 target and apply only this exhaustive mapping:

1. Preserve compatible source encoder operators, pair/baseline/energy and relation/pointer/byte/evidence/boundary/fact/duplicate/linker parameters, IDs, bytes, moments and per-parameter Adam counters, subject only to the existing encoder name remap.
2. Remove every `refinement_decider.*` tensor/state and `denoiser.retained_markers` tensor/state.
3. Discard/reinitialize the **entire** old `denoiser.joint_circuit.*` namespace with fresh K64 IDs and lazy-zero Adam states. No padding, state duplication, moment carryover or prediction-preservation claim.
4. Extend **only** `denoiser.step_embedding.weight` from 8×512 to 10×512. Preserve ID/rows 0–7/counter/moments; append independent copies of row 7 and zero appended moment rows. This adds **1,024** learned weights, not 2,048.
5. Preserve the approved five-block A5 growth, identity wrapper initialization, training-only mention-capacity inventory and mention-byte initialization.

The report separates removed decider/marker, reinitialized old circuit, retained, extended embedding and new A5 growth. It records source/target K, objective/policies, source manifest checksum and counters. Preserve loader, source-token/RNG/update history, actual phase-1 finish and source fingerprints. `continuation_start_tokens` is the source persisted token count. Keep the existing A5 bank curriculum and continuation LR policy. The first resumed update follows the persisted production step convention; no zero reset or guessed off-by-one label. Import nothing from the superseded A5 run.

## Historical v6 remaining-deviation register

This was the v6 intended list relative to the paper's recipe. V7 additionally changes the selection policy as stated in the scope above; this historical table is not its exhaustive deviation register.

| Deviation | Why retained / exact limitation |
|---|---|
| Five heterogeneous annotation fields rather than 16/32 text positions; bytes/evidence outside the PC | Required source-anchored extraction representation. Exact five-field conditional likelihood is not a text-generation reproduction. |
| 64 latent states rather than 1,024 | User-approved capacity; no equivalent-capacity/quality claim. |
| Four edge-specific transitions rather than homogeneous position-shared transitions | Existing heterogeneous roles; changing tying is outside the cutover. Smoothness/decomposability remain intact. |
| Destination-only context gates rather than a general grouped 2-D gate grid | Existing compact router is valid but less expressive; it does not reproduce the full gate class. |
| Source-content endpoint leaves, c=8 log reweighting and small-random leaf initialization | Variable source domains and FP32 normalizer stability, not full-vocabulary categorical base leaves. Shifted exponentials range `[exp(-16),1]` on support and do not repair empty support. |
| Full legal relation/source support, no top-k neural-potential truncation | Manageable domains and existing recall contract. Exact support, not a top-k approximation; legality/padding masks stay. |
| AdamW over softmax parameters rather than dual-flow/Anemone EM | Explicit user decision. Maintains normalized nonnegative weights without Eq. 9 update equivalence, first-order result or optimization guarantees. |
| Existing full-module/backbone training and A4→A5 growth rather than the paper's LoRA/two-stage backbone recipe | Approved continuing architecture; optimizer/LR/data machinery stays except declared new/removed parameters. |
| Recurrent generated context, supplied-only likelihood evidence and repeated supervision after commitments complete | Necessary fixed A5 deep supervision without impossible wrong-commitment gold or extinguished late losses. Not literal iid corruption. |
| Equal-round `w_r=1` rather than Eq. 21 independent-mask weights | Adaptive changing-layout schedule defines neither α̇ nor ρ. Explicit `a5_uniform_round_joint_nll_v1`; no diffusion-ELBO claim. |
| Partial/alternative annotation events, known-only eligibility and document/class weighting | Real ambiguity/missing labels and existing balance. Unknowns exactly marginalized; multi-label union is not uniform-target CE. |
| Fixed 3+7 budget, immutable bank change; span inference integrates R even when R is supervised | Required A5 architecture; caps 3/10. Pair singleton commits immediately; later calls are not hidden remasking. |
| τ=0.05 and candidate width 4/1 | Borrowed example operating point and tiny application block; not universal optimum/tuning. Joint sampling/absolute dependence/deferral/minimum/cap otherwise follow the paper. |
| Deterministically seeded circuit sampling, byte argmax and separate coherence/output rejection | Reproducible extraction/byte grounding; these checks are outside the PC. No exact joint MAP or coherent-span-only normalization claim. |
| Detached Hungarian matching/mention mixture; byte/evidence/mention/boundary/fact/duplicate/linker/energy auxiliaries and hard constraints | Explicitly retained extraction tasks outside the pure five-field objective. Total training is multi-task, not standalone paper denoising. |
| Cached source encoder, batched messages, fixed-endpoint specialization and decision-only autodiff elision | Mathematically equivalent efficiency paths, not likelihood/gradient approximations. |
| Fresh K64 circuit and discarded A3 state at source step 8700 | Explicit cutover. Compatible backbone/head training resumes, not shape-incompatible circuit learning. |

Not remaining deviations: raw CE plus correction, zero loss for impossible gold, unit mass for an empty unknown leaf, unmasked observed potential gradients, greedy proposals, learned A3 acceptance/remasking, or retained raw relation confidence.

## Historical v6 acceptance checklist

The v9 focused verification and quality gates are in `PLAN.md` section0.6; do not
rerun this historical broad integration list before every change.


Run once after all implementation slices land, serially: independent FP64 enumeration over tuples/hidden paths and all evidence masks; direct union-event NLL and finite differences; observed-logit stop-gradient oracle; empty-support/impossible-evidence/gold/dirty-padding tests; deterministic CDF and candidate-subset absolute dependence selection; caps/singleton/fieldwise provenance/packing replay; all ten production likelihood calls and `/10D` reduction; retained auxiliary gradients and current-conditional confidence; fixed-endpoint optimized/general equivalence; strict step-8700 import/source-byte/Adam/identity safety and parameter inventory. Then, only with authorization, CUDA/sanitizer regressions and real-K64 import/training/performance smoke. No test result is claimed here.
