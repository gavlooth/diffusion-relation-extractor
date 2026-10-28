# A5 joint probability circuit: native v10 K64 homogeneous coupling

## Scope, sources and status

Native v10 retains the shared circuit repair: one shared base/contextual
transition across the four RE edges, full two-axis Eq. (11) group gates,
unrestricted learned leaf log-odds, and the stable high/residual arithmetic
described below. It does **not** restore the old c8 or destination-only gate
recipe. **K64 and AdamW/no EM are explicit user overrides**, not a claim to
reproduce the paper's 1,024-state/EM training recipe.

Learned continue/commit/form-bank decisions, exact categorical joint proposals,
supplied evidence, observed-neural-gradient masking, partial/union likelihoods,
and dynamic legal source-plus-NONE support remain. A requested schema constrains
relation logits before normalization. There is no fixed dependence threshold,
minimum-commit rule or automatic singleton readiness in the current decoder.
Selected-label Fact/representative inputs, committed-group training and ba30
zero-row empty-assertion guards remain part of the consumer contract.

Pinned remote native v10 is `fbfa23d0103aab7f5e1bed8ff78f84c6bef1c2f2`; audit
child9c is not deployed. The immutable v9 donor is
`ba30ca3e337f28f8a5f2ad5eefebafffa434d240`, cleanly stopped at9520/103,890,599 tokens.
The [bidirectional source mixer](kron_hola.md) and circuit share one explicit
import into a new output. Component checks do not establish workload admission;
native-v10 recall is unmeasured. Current recovery evidence and runtime decisions
are separate in the [source contract](../../PLAN.md#source-and-runtime-state).

The entire live-v9 action/timing contract is retained: detached features and
advantages, the complete eligible trajectory policy-score sum times
`refinement_action_loss_weight / logical_documents`, and baseline-only
per-owner eligible-decision means. No additional `horizon * 993` division or
measured-common-time reward replaces the live compute-estimate/coefficient.
Source-known quality identity and semantic deduplication remain; unknown owners
do not become compute-only negative supervision. These selection objectives are
explicit extraction adaptations, not probability-equivalent paper decoding.

Current identity/import and source recovery are specified in
[PLAN](../../PLAN.md#native-identity-import-and-strip-boundary);
the [learned-selection contract](a5_mentions_first.md) is an extraction adaptation,
not an alternate probability model.

Primary source: Shao et al., *Learning to Couple: Context-Adaptive Joint Denoising
for Diffusion Language Models*, [arXiv:2610.25723v1](https://arxiv.org/html/2610.25723v1):
[Eq. (10)](https://arxiv.org/html/2610.25723v1#S4.E10),
[Eq. (11)](https://arxiv.org/html/2610.25723v1#S4.E11), and the
[homogeneous HMM/shared-transition configuration and Table 5](https://arxiv.org/html/2610.25723v1#A1.SS1).
[A5 selection](a5_mentions_first.md) specifies the extraction adaptation.
Inherited historical restrictions do not define current mathematical deviations.

## Five-field normalized joint model

Field IDs/order are `0=R, 1=SS, 2=SE, 3=OS, 4=OE`. R includes `NO_RELATION`. Endpoint values are inclusive absolute packed-source token coordinates belonging to the query's document, plus `context.none`. Raw byte spans retain exclusive end offsets; bytes and evidence are not extra circuit variables.

Let neural relation/pointer logits, including cached mention priors and legality
masks, be `ℓ_f`. Mathematically `ψ_f=softmax(ℓ_f)`, but its field-wide normalizer
cancels from Eq. (10). The implementation therefore combines **raw** masked
neural and learned scores before normalization:
`log g_fz(v)=ℓ_f(v)+s_fz(v)-logsumexp_u(ℓ_f(u)+s_fz(u))`.
Decode temperature `γ` divides only neural energies before that combination;
transition probabilities and circuit marginals are not tempered.

For state z and field f, the leaf is

`g_{f,z}(v) = ψ_f(v) exp(e_{f,z}(v)) / Σ_u ψ_f(u) exp(e_{f,z}(u))`.

The relation table and four source-content endpoint projections produce
**unrestricted raw** learned log reweighting terms. Neither learned source tables
nor neural logits are pre-centered independently: a foreign packed token with
score1e8 must not erase legal source scores0 and1, and opposing raw neural/base
scores must cancel before their small differences are rounded away. There is no
tanh, fixed odds bound, epsilon floor, or clipped/saturated fallback.

The joint distribution for one call/query is

`P(x)=Σ_{z₀…z₄} a(z₀) [Π_{e=0}³ T(z_e,z_{e+1}|h)] [Π_{f=0}⁴ g_{f,z_f}(x_f)]`.

The single base parameter `transition_logits:[K,K]` is shared across all four
edges despite their heterogeneous emissions. One root head produces K gates.
One shared transition head produces an `n×n` log-gate grid, with group width
`b=2`, `n=ceil(K/2)`: K64 has exactly the paper's 32×32 grid. Generic odd-width
oracles use a final partial group rather than an arbitrary divisibility limit;
K1/K2 simply have a one-cell transition gate. For state indices i,j:

`log T(i,j|h)=log_softmax_j(base(i,j)+gate(floor(i/2),floor(j/2)|h))`.

This is Eq. (11)'s `RowNorm(W ⊙ (G ⊗ ones_(2×2)))` in log coordinates.
Rows in different source groups can respond differently to the same destination,
so context can change transition cross-odds. The same modulated transition is
reused on every edge. Zero gates recover the shared base; initial and transition
rows remain normalized.

Endpoint tables remain source-cached across calls. Potentials, gates, supports
and local normalizers remain frozen across evidence/conditional queries within
one call; reconditioning does not rerun projections or the denoiser.

Normalization requires nonempty supported leaves and positive local normalizers. Conditioning additionally requires positive total evidence mass. An unknown empty-support leaf contributes `log_total_mass=-∞`, not log mass zero. Illegal known values have zero mass. Impossible conditioning leaves all conditional log probabilities at `-∞`; it does not fabricate a delta for a known field, a uniform posterior, or a raw-head fallback.

At H=512, R=942, K=64 the circuit has **753,664 parameters**:

`RK + 4HK + K + K² + (HK+K) + (H+1)ceil(K/2)²`.

These are relation leaves, four bias-free endpoint projections, initial mixture,
one shared transition, root gate, and shared transition group gate. A per-state
endpoint bias cancels identically in Eq. (10), so the now-inert bias parameters
and additions are removed. The old four-transition/destination-gate circuit had
372,224; this is a model/schema change, not native-resume compatible. Leaves
initialize small-random; initial/base-transition/group-gate logits initialize zero.

### Stable unrestricted leaves

Local normalization and state-mixture marginalization use a fused rectangular
log-semiring operation, not products of independently exponentiated neural/base
tables. Raw additions use compensated two-FP32 high/residual coordinates, so
`1e8+1` is not prematurely rounded to `1e8` before a subsequent cancellation.
A local denominator retains a large maximum coordinate and its small residual
(maximum's low component plus shifted log-sum). Read a supported leaf by
combining raw neural/base coordinates, then subtracting both denominator
coordinates. State mixtures likewise retain paired state weights.

The normalizer's first-order adjoint is the full softmax adjoint, including both
neural and learned-base inputs. A detached coordinate offset does not discard
the denominator derivative: its small residual carries the full adjoint.
Fused reductions save maximum high/low and reciprocal shifted sum separately.
VJPs use `exp((score_hi-max_hi)+(score_lo-max_lo))/shifted_sum`, never
`exp(score-rounded_logsumexp)`. All-zero support returns `-∞` with zero adjoint
support; impossible rows are not repaired into uniform or neural-only leaves.

For V values and K states, forward and backward remain `O(BQVK)` arithmetic.
Normalizers allocate only `O(BQK)` outputs/statistics; marginal reads allocate
`O(BQV)` outputs/statistics. Source tables and their gradients remain `O(BVK)`,
neural gradients `O(BQV)`: no `[B,Q,V,K]` scores/probabilities or dense
query-specific endpoint table is materialized. GPU forward uses two stable
passes per output, and backward recomputes probabilities in owned reductions
without atomics. This trades tensor-core probability matmuls for unrestricted
stable log arithmetic without the prohibited huge allocation. It is a cost
description, **not measured timing**. The CPU oracle reduces one output column
at a time using independent tensor math.

Behavioral regressions query actual circuit partial events: a row-sensitive
group gate changes adjacent-field cross-odds from 1 to 16 equally on all four
edges, remains effective on a common base score1e8, and a single base
perturbation changes all four edge cross-odds to9. Opposing learned/neural scores
at ±80 and ±1e8 retain 1/2 leaves and unsaturated gradients. Packed foreign
content cannot erase legal0/1 scores; raw common1e8 neural scores still retain
learned0/1 odds. Regressions also cover zero-mass alternatives, impossible
conditioning and invalid sampling. Existing exhaustive raw-parameter FP64,
finite-difference, observed-mask, source/padding, sampler and K64 consumer
oracles are migrated. Execution results belong to the parent's integrated pass.

### Stable evidence and conditional-event normalization

Observed-field common offsets are removed only after combining raw scores,
before their small local residual enters the chain. This is **not sufficient by
itself**: an unlikely internal state can contain `-1e8+log(2)`, whose small
residual becomes decisive after the next opposing observation. The entire
five-field chain, root mixture, transition-energy addition/row normalization,
forward/backward messages, sample-dependent reconditioning, self-excluded
marginals, dependence ratios and event segment reductions therefore retain
compensated high/residual coordinates until cancellation/normalization.

Raw diagnostic `CircuitCall::log_evidence` restores field offsets and returns
the ordinary `[B,Q,1]` scalar. Likelihood consumers cache the explicit
`CircuitCall::loss_log_evidence` **`[B,Q,2]` high/residual payload** and pass it
to `joint_event_nll_prepared`, which asserts that contract. A raw scalar log mass
is not a valid loss denominator. Prepared events retain immutable conditioning
indices, not source-dense redundant tables, and cancel identical supplied-field
offsets in every alternative before normalization.

Target-only rare-event offsets are **not discarded**. Every field offset is
combined into a compensated total alternative offset **before** adding small
chain residuals. Paired segment maxima/log-sums retain unequal union
responsibilities even when different fields have anti-aligned offsets at1e8.
The final conditional difference is taken between paired numerator/denominator
coordinates before collapsing to its returned scalar. Detached coordinate
offsets cancel analytically; observed/unobserved and model derivatives remain.
Zero-mass alternatives and impossible conditioning retain their nonfinite/invalid
semantics.

Actual-circuit regressions cover packed foreign source scores, opposing raw
potentials, rare supplied and supervised endpoints, a three-path internal
rarity with posterior1/3 versus2/3, conditional NLL/sampling/dependence, and
anti-aligned unions with3/4 versus1/4 responsibilities. This targets the reported
finite1e8 witnesses and healthy-range FP64/finite-difference parity; it is **not**
an arbitrary-precision or universal exact-for-all-FP32-inputs claim.
Conditional-byte logits and token-specific byte normalizers remain outside the
PC and untouched (`pointer.rs` computes token scores and byte heads separately).


### Fused transition messages

GPU circuit consumers use the same FP32 transition-step operation for attached likelihood/marginal messages, detached decisions/dependence, alternative-event scores, and sample-dependent forward updates:

- Forward: `a_next[j] = logsumexp_i((a[i] + emission[i]) + T[i,j])`.
- Backward: `b_prev[i] = logsumexp_j(T[i,j] + (emission[j] + b[j]))`.

Each forward step launches one kernel and allocates only a packed `[B,Q,K,2]`
high/residual result, rather than broadcast/exponential `[B,Q,K,K]` score
intermediates. A thread owns one output state and makes two stable-reduction
passes with FP32 compensated addition. Root/contextual-transition energies and
their row normalizers retain both coordinates; the one shared transition pair
adds one coupling-sized `O(BQK²)` buffer, reused on all four edges. Message and
normalizer coordinates cost `O(BQK)`, never query×source×state storage. Packed
vector handles are reused without repacking/copying between chain steps.
Inputs/outputs use actual strides, including broadcast, sliced and transposed
views. There is no fixed K64 cap or forward per-step workspace. All-`-∞`
reductions retain zero support, and empty layouts avoid empty-grid launches.

Empty batch/query candidate masks return before broadcast expansion, so sampling and dependence reads do not request an illegal zero-sized `expand`. Consumer edge checks retain zero-query coverage and also exercise zero-batch and jointly empty layouts.

Only an actual all-`-∞` reduction is classified as impossible: NaN scores propagate through the maximum and result instead of being mistaken for absent support, including rows containing only NaNs and `-∞`. Invalid `+∞` scores also remain nonfinite. CUDA regressions exercise these forward/VJP paths separately from legitimate zero-mass rows.

The custom first-order VJP recomputes paired maxima and inverse shifted sums in
one packed `[B,Q,K,3]` statistics buffer. An owned input/transition-gradient
kernel uses `exp((term_hi-max_hi)+(term_lo-max_lo))/shifted_sum`, never the rounded
forward value; equal finite1e8 scores have adjoints1/2, not1. A row-normalizer
gradient kernel is launched only when needed. Each pass remains `O(BQK²)`,
without cubic per-input recomputation or atomics.

There are six tracked parents: packed message/emission, transition-energy
high/residual, and row-normalizer high/residual. The output high coordinate is a
coordinate offset; the low coordinate carries the complete scalar adjoint.
Message/emission gradients share one buffer, energy gradients share a matrix,
and normalizer gradients share a row vector; untracked parents avoid their
allocations. Only input handles are retained, not dense scores or step outputs.
Evidence stop-gradient masks remain upstream. Device-generic CPU/GPU regression
source covers the large-common-score VJP in both directions and actual rare-path
conditional consumers.

A whole-chain kernel would remove another three dependent launches, but would need multi-output/checkpoint differentiation and cannot incorporate the sample-dependent emissions before each categorical draw. The common transition step covers those consumers without a second chain framework. These are launch/storage consequences of the implementation, **not measured speed or memory results**; integration timing remains required. Reordering FP32 reductions may move a sample lying extremely close to a CDF threshold without changing the intended distribution, so mathematical distribution/gradient checks must not be replaced by an exact discrete-identity claim.

The existing relations library test binary contains independent scalar-FP64 forward/full-VJP checks at K1/K3/K32/K64, four-edge K64 chain gradients, strided/broadcast inputs and upstream gradients, all-impossible support, selective tracked parents, aliased additive inputs, detached decisions, and zero queries. Its K64 consumer checks cover both message directions, direct/prepared evidence, alternative-event loss, exact observed-neural-gradient masking, current relation confidence, general/fixed-endpoint sampling, singleton dependence, padding and empty layouts. These checks are added but unexecuted here; existing exhaustive small-state raw-parameter/finite-difference oracles remain independent.

## Distinct evidence sets

- `E_sup`: real externally supplied endpoints from `PointerState::circuit_evidence`; no known relation. Empty in span calls; four known endpoints in pair calls. Padding is never evidence.
- `E_commit`: supplied evidence plus fieldwise model commitments made **before** the call. Used for proposals/dependence; supplied values take priority and never change.
- `E_loss = E_sup`: the recurrent supervised likelihood conditions on supplied endpoints, not model commitments. Model-generated context still affects the hidden state and call's parameters.
- `E_out`: exact endpoint tokens selected for output, supplied endpoints taking priority and R unknown. Used for terminal relation confidence.

Thus training optimizes the exact conditional `P_{θ_r}(gold event | E_sup)` for each instantiated recurrent model. It is **not** the literal iid-corruption `p(x₀|xₜ)` when recurrent model commitments differ from gold. Promoting wrong sampled values to observations would make gold impossible; promoting a complete correct tuple would extinguish subsequent losses. Supplied-only conditioning is an explicit deep-supervision adaptation, not a proof of equivalence.

### Observed neural-potential gradients

Before combining raw neural energies with learned leaves and applying local
normalization, each observed field logit vector is replaced by its detached value:

`ℓ_used = where(E_loss.known, stop_gradient(ℓ), ℓ)`.

Forward values do not change. The same masked potential feeds positive/conditioning passes and every differentiable conditional from that call. Detaching only gathered gold scores or the complete conditioning denominator is wrong. Circuit tables, gates, transitions and unobserved potentials retain gradients; observing a neural endpoint vector does not freeze every source-encoder contextual path. A separately differentiable commitment-conditioned readout must instantiate its matching evidence-gradient mask.

## Direct partial-event conditional likelihood

A group g has one supervised field mask `A_g`, mutually exclusive alternatives `V_g` on those coordinates, and positive finite query weight. Its event is `G_g = ⋃_{v∈V_g}{x:x[A_g]=v}`. The only optimized five-field objective is

`ℓ_{r,g}=log Z_r(E_loss,g) - log Σ_{v∈V_g} Z_r(E_loss,g ∧ x[A_g]=v)`.

Unknown fields are summed out exactly. Deduplicate alternatives on known coordinates, including byte aliases mapping to the same token event. All alternatives in one group share the same mask, so the union is disjoint. Subject endpoints come from one annotated mention and object endpoints from one annotated mention; starts/ends are not independently cross-producted. A multi-label target is `-log(p₁+p₂)`, not an average of per-label negative logs.

Unknown, padded and zero-weight queries are omitted **before** tensor normalization/gather. No groups returns graph-free scalar zero/count zero. A valid positive-weight event of zero probability has `+∞` NLL; an impossible conditioning event is explicitly invalid/nonfinite and follows existing nonfinite handling. Neither is silently dropped or clipped. Illegal known coordinates/ownership are target errors with query/group context; unknown coordinate placeholders are sanitized before any gather.

### Available-call likelihood reduction

V10 uses variable executed calls and per-document formation windows. Each
executed joint term retains equal available-call `/10D` weighting, where D is
the original logical document count. Within each document/window, ordinary and
positive group weight is1; explicit all-NO_RELATION groups use the existing
`no_relation_weight`. Zero-weight groups are absent; normalize the remaining
weights once as `v_g=a_g/sum_h a_h`.

`L_joint=(1/(10D)) sum_d sum_(executed r) sum_g v_g * ell_(r,g)`.

Missing calls receive no invented term. Empty documents remain in D. There is no
independent phase average, alternative-count average, physical-row average or
optional joint coefficient. Metrics are `joint_nll` and `joint_known_queries`;
baseline relation diagnostics remain separate.

Equal weights are an explicit extraction adaptation, policy
`a5_uniform_round_joint_nll_v1`, not Appendix-E independent-mask weighting or a
diffusion ELBO. Learned changing layouts define neither independent corruption
alpha-dot nor timestep density; realized mask fractions are not substitutes.
No inverse-mask fraction, epsilon clamp, `10/r` or arbitrary pair factor is used.

### Removed and retained tasks

Remove the factorized likelihood-ratio correction, independent production relation CE, independent token-endpoint CE, and every A3 acceptance/replacement/keep/remask/exploration objective and parameter. Neural relation/pointer heads remain trainable through joint likelihood.

Retain conditional byte NLL (without multiplying a raw token posterior), evidence CE and uncoupled soft evidence updates with terminal last-call evidence, query-independent mention BCE/byte loss/prior/top-K (`mention_head_loss_weight=0.2`), BoundaryPairScorer, fact, duplicate, linker, energy and baseline/phase-1 tasks. Preserve their existing coefficients, eligible-document/query reductions, phase intervals and detach behavior.

Re-DocRED mention coverage replaces the raw token product with the same circuit's exact partial-role probability:

`L_cov(m)=-log[(1/(2Q)) Σ_a P(X_role=(token_start,token_end)|E_sup) p_byte,start p_byte,end]`.

Preserve exact raw-span representations, query/role mixture, document normalization and coefficient; deduplicate token/byte representations. R and the other role are marginalized. This retained extraction auxiliary supplies real unknown-relation supervision and is not a second raw token CE.

## Exact sampling and learned commitment

V10 trains categorical continue/form-bank and continue/commit actions. Singleton
zero dependence does not force readiness; resource-limit completion is reported
separately. Exact sampling and the dependence identity below remain unchanged.


Every real positive-mass query samples all still-uncommitted active fields from the current call's exact conditional. Sequential inverse-CDF categorical sampling in fixed field order is an exact joint sampler; sequential argmax is not. Span proposals integrate R out. Pair proposals sample R given supplied endpoints.

Use one explicit uniform in `[0,1)` per logical document/query/global-round/field. Training keys include resume RNG seed, update, occurrence and document identity; inference uses `train.sampling_seed` plus stable source/document identity. Padding, packed row, chunk order and retries are not identities. Consume each indexed variate regardless of skipped known/padded branches. Choose the first ascending legal value whose cumulative mass is strictly greater than the uniform, with last positive class only for final cumulative roundoff. No backend-global draw, retry, extra denoiser call, best-of-N or argmax fallback is allowed.

For candidate subset C and proposals held fixed, use

`δ_i=|log Z(E_commit∪C)-log Z(E_commit∪(C\{i}))-log Z(E_commit∪{i})+log Z(E_commit)|`.

Dependence is a detached action feature, not a fixed commitment cutoff or
minimum-commit rule. Supplied/committed fields stay hard-visible and absorbing;
deferred fields remain masked. Span proposals marginalize R and use full legal
source support. Each committed endpoint retains its exact token/byte provenance.
Only coherent complete non-NONE raw roles enter the bank: no swapping, repair,
resampling or invented fallback mention. Learned document formation freezes the
selected bank; new pair rows supply endpoints and begin with uncommitted R.
Provided banks use learned alias choice and pair calls from call zero.

## Current relation confidence, never a retained raw posterior

For exact output endpoint tokens `s_out`, read

`p_out(R=l)=P_last(R=l,s_out)/Σ_j P_last(R=j,s_out)`.

Ignore R commitment as conditioning evidence. The sampled committed label remains the label; confidence is its component in this **last-call current circuit conditional**, not a replacement argmax. Committed NO_RELATION stays no fact. This distribution feeds confidence, entropy/margin features, duplicate features with their existing detach, slot reports, calibration and diagnostics. Supplied endpoint token representations/bytes remain exact. No writing-call raw posterior cache or hidden fallback is retained.

Hard output projection receives committed labels as explicit per-fact domains, not as negative-infinity score sentinels. Both exact search and limited-search fallback may keep that positive label or reject the fact, never replace it with another positive label. Unfixed diagnostic projection retains its separate all-hard-allowed-label behavior, including underflowed scores. Replay comparisons must also preserve source identity: it is part of the deterministic proposal stream, alongside source bytes, seed, query, round and field.

## Extended explicit v9-to-v10 import contract

Native v10 model
`multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10` requires
`learned_output_heads_v10`,
`mixer_policy="kron_hola_bidirectional_clean_source_v1"` and
`circuit_policy="shared_hmm_group_width2_unrestricted_leaf_odds_v2"`.
Commitment stays
`learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.
Ordinary resume rejects v9/older identities. There is no legacy-math switch.

Use one extended `prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT` preparation,
not an intermediate old import plus silent conversion. The donor must validate the
exact live-ba30 native-v9 source-policy contract, not the measured-cost/H*993 branch.
It is immutable/checksummed; the destination must be new and outside it. This route
writes a separate target and report without launching training.

Under `denoiser.joint_circuit`, the target tensor contract is:

| Parameter | v10 shape | Explicit live-v9 import disposition |
|---|---|---|
| `relation_table` | `[R,K]` | Exact copy of compatible bytes/ID/moments/clock |
| `endpoints.0..3.weight` | `[H,K]` | Exact copy of compatible bytes/IDs/moments/clocks |
| old `endpoints.0..3.bias` | absent | Drop inert biases and optimizer state; they cancel in unrestricted normalized leaves |
| `initial_logits` | `[K]` | Exact copy |
| `gates.0.weight`, `.bias` | `[H,K]`, `[K]` | Exact copy of compatible root head/state |
| `transition_logits` | `[K,K]` | Fresh zero parameter/ID and lazy-zero Adam; never reshape/average old `[4,K,K]` or retain its moments |
| `gates.1.weight`, `.bias` | `[H,ceil(K/2)²]`, `[ceil(K/2)²]` | Fresh zero shared group head/IDs and lazy-zero Adam; no old destination-gate transfer |
| old `gates.2..4.*` | absent | Drop parameters and optimizer state |

This **same import** drops all five old `Gdn2` subtrees/state and initializes all
five `KronHolaBidir` mixers fresh. No old mixer projection, gate, memory or Adam state is
converted merely because a shape matches. It drops unused terminal stage18 relay
Q/O weights/biases/state, retains source/relay K/V, and makes these exact row subsets:

- `energy.rule_weights:[4]→[3]`: keep old rows `[1,2,3]`.
- `fact_output_decider.mlp.first.weight`: remove old row `H+2R+20` (2416 for
  H512/R942), `[3366,512]→[3365,512]`. The v9 donor already includes selected-label
  inputs; **append no rows**.

Apply identical row subsets to both Adam moments, retaining IDs and per-parameter
clocks. Every other unchanged tensor retains exact names/shapes/dtypes/bytes/IDs
and optimizer state. Fresh shared-circuit/mixer IDs are disjoint from **all** source
IDs; Adam is lazy zero/time0 before the first real gradient and time1 at first
update. Preserve loader/data/RNG/history, steps/tokens, effective retained LR and
the saved Lngram optimizer-profile flag. Classify every source/target tensor
exactly once; missing/unexpected subtrees are errors. Clear architecture-invalid
calibration and previous selection/quality scores.

`JointCircuitConfig.leaf_bound` and
`AnnotationDenoiserConfig.circuit_leaf_bound` are removed. Historical c8 metadata
is source-validation information only, never a target option or native ablation.
Fixtures use this same schema, not a compatibility branch.

Exact retained raw emission tensors are an initialization decision, **not function
preservation**: removing tanh changes probabilities/gradients, and no endpoint
weight/bias transform generally preserves the nonlinear old map. Shared transitions,
two-axis gates and new source mixers likewise preclude equivalent outputs/F1.
The report separates exact copy, row subset, drop and fresh state. Preserve the
explicit import and independent numerical/optimizer/reload checks. Current
verification requirements and separate unmeasured quality/resource boundaries
are in [PLAN](../../PLAN.md#focused-verification-contract); old imports and
historical fixed-layout selection are not supported runtime routes.
