# Production triplet diffusion: implementation design and frozen continuation experiment

## Decision

The production extraction head is **whole-triplet diffusion** with the retained source encoder. Every slot predicts a complete `(subject raw span, relation, object raw span)` or EMPTY throughout ten revisable rounds. Recurrence uses **continuous evidence**: a raw center and learned signed strength for each of nine fields, the preceding weighted circuit's exact field marginals, and one source-valid chosen tuple. There is one weighted Codpula with a shared document latent, not a second state circuit.

Final decisions now use one shared whole-triplet MLP: the existing `tuple_input`/SiLU representation feeds `scoring_output[H→1]`, alongside separate recurrent `tuple_output` and public `evidence_output`. The circuit remains the full-domain probabilistic proposer and gold-likelihood learner. Retained candidates plus EMPTY are rescored for training/matching/output; the former positive-total-mass versus EMPTY final decision is removed, not retained behind a switch. Candidate recall, rather than full-domain circuit support, bounds what final MLP selection can recover. Historical measurements below do not establish this new scorer's quality, speed or peak memory.

There is **no pre-decision mention top-K, entity inventory, 32-entity cap, all-ordered-pair expansion, separate relation-only phase, top-eight feedback list, probability-floor evidence formula or SLERP input**. Remasking is removed entirely: no energy head, subset sampler, ranking/comparison forks, warmup, exploration, cosine counts or visible/hidden tuple input. Positive evidence and all-round own-evidence gold likelihood provide the recovery path.

The sections below specify this replacement contract and its required checks. §1 separates the completed checkpoint168 native54 rescore from historical frozen continuation measurements of old-head weights. Larger-cohort quality, training latency and current peak memory remain **unmeasured**; only executed gates establish implementation acceptance.

The retained source architecture now has one forced local policy: `dre_attention::LOCAL_ATTENTION_RADIUS=24`, used by pure local attention, hybrid relay-local reads and the H2 span prior. A source query has at most49 same-document local keys; hybrid queries additionally normalize over all16 own-document relay keys. Tile32 halo overfetch does not enlarge that support: forward and all Q/K/V adjoints enforce exact per-query distance/document masks. Padding outputs and gradients remain zero with nonfinite physical padding.

Q/K/V/O projections, tensor shapes/IDs, eight heads of width64, rotary4096, mixed-precision boundaries, Kron/HOLA, schedule and tokenizer are unchanged. Radius24 nevertheless changes pretrained encoder/prior outputs: it is not an output-equivalent optimization. Historical radius128 checkpoint bundles require explicit native metadata conversion into preserved copies without resetting weights, optimizer, RNG, loader or training schedule. The checkpoint168 rescore below combines terminal-decoder and radius changes; it does not isolate their individual effects.

## 1. Evidence, provenance and measurement semantics

### Checkpoint168: combined exact-terminal and radius24 rescore

The real-GPU proposed-entity rescore completed **54/54 native validation documents, zero skips**, using preserved checkpoint168 weights and the same evaluation cohort. The combined exact-terminal/radius24 change recovered **three additional rated relations**, at the cost of **two additional rated false positives**:

| Checkpoint168 inference policy | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Previous decoder, radius128 | 28 | 2 | 259 | 93.33% | 9.76% | 17.67% |
| Exact terminal decoder, radius24 | 31 | 4 | 256 | 88.57% | 10.80% | 19.25% |

This is a same-weight, same-cohort comparison, **not a decoder-only or radius-only causal ablation**. Native scoring covers rated pairs: **9,627 of 9,662 emitted positive slots were unscored**, not false positives. There were 485 retained EMPTY decisions. The precision/F1 values therefore do not establish annotation-complete precision or broader-corpus quality.

With four parallel document streams, end-to-end wall time was **879.2556s**; summed document execution time was **2,960.2816s**. These are different concurrency measurements, not a before/after speed comparison or a training/peak-memory result.

Evidence: `/home/christos/dre-scratch/triplet-runs/exact-output-20261031/checkpoint-168-exact.json`, executed with source commit `fb0e4621`. Model SHA-256 is `9f7aec9615b82011327be53ee3ba52616efe87c6191139c660703a1d3a4f503e`; validation identity is `4e4999aa4fdf1b28681d4b6edea09f40758a1e43e583a6a9993dd653cb27dc68` (native-only evaluation; no checked documents scored).

### Historical forced-continuation experiment


The historical baseline source is `5a30a23b781812367a0455308e1bed3064832029`. Its provisional-inventory recommendation is superseded. That baseline's inventory decision removed every source query of a document from the active set; pair refinement subsequently had fixed endpoints. Continuing a source query advanced its round embedding but **did not feed deferred sampled endpoints/relation into the next call** (`diffusion_scheduler.rs:92–127,338–348` in the historical baseline). The experiment below therefore tests later calls with those weights and transitions, not trained continuous-evidence recurrence.

The frozen encoder/prior measurements in this historical section used radius128, not the current fixed24 policy; their reported values are unchanged and do not admit the new policy.


Historical live step-9600 native-54, supplied by the parent/ranking audit, is TP/FP/FN **14/8/273**, gold mentions **166/734**, ordered gold pairs **66/282**, with FN buckets **218 missing endpoint, 30 wrong boundary/NONE, 25 wrong relation/output**. Provided-entity output is **60/44/227**. The 60-versus-14 gap is an availability diagnostic, **not evidence that the proposed head recovers 46 facts**, and not a universal quality ceiling.

The actual experiment uses a frozen copy of latest at **resume step 9646**, not step 9600:

- copied bundle: `/home/christos/.cache/dre-triplet-diffusion/checkpoint`;
- model SHA-256: `02e20b8cd754d772fdf7a1a7a3f4df52aee5b6c5117f0c34e51feefe92993c29`;
- checkpoint validation identity: `f1c5eab7678be85f9b423a24c03ce74c0cbd46f458d20d0333862c0f5dc2a8d7`;
- loader seed 20261015, two bottom-hash examples per native validation shard, checkpoint max-token limit and production length/pair-count ordering;
- exclusive GB10: live unit confirmed inactive and nvidia-smi confirmed no compute process before allocation; live output untouched;
- CUDA allocator limit 80,000,000,000 bytes, reserve 27,000,000,000 bytes, own CubeCL environment, existing driver cache.

Native-only cohort identity is recorded in the machine-readable report separately from the checkpoint identity, which also includes its checked cohort. No checked/test labels train or tune anything here.

### What each diagnostic means

Force exactly k source calls and commit **only call k's endpoints**, then run the unchanged bank/alias/pair/output path. Intermediate proposals are not accumulated. k=1..9 stays within the existing ten-call horizon. **k=10 uses ten span calls plus a separate pair call at the final learned timestep: eleven actual calls**, explicitly diagnostic, not a changed production budget or invented eleventh embedding.

The old span phase marginalizes R. Consequently the proposal-triplet readout uses that call's sampled endpoint tokens, conditional byte argmax, and **conditional-MAP R given those sampled endpoint tokens**. This is not an R commitment, a joint tuple MAP, or an emitted fact. Exact match requires valid raw source spans matching annotated endpoint alternatives and the correct relation. NONE/incoherent spans cannot match.

Report proposal mention/pair/triplet coverage before union/linking/admission, separately from bank/output mention/pair coverage and end-to-end TP/FP/FN. Pair coverage means both gold identities occur somewhere; same-slot pair coverage is also saved. Slot change means a stable query ID changes either exact span or label, not merely a set permutation. Unknown/unmapped output pairs remain **unscored**, not false positives: these native TP/FP/FN do not establish annotation-complete precision.

Synchronize before the source window and after each call. Span timing excludes encoder/H2-prior work and includes cold/JIT work and diagnostic readback boundaries. GB10 nvidia-smi does not expose process memory; use CUDA backing/reservation and runtime-live accounting. The old rollout retains every round frame, so growing memory is not the new streaming head's peak.

### Exercised measurement checks

The release measurement binaries built with CUDA. The three forced-span tests ran with `DRE_TEST_GPU=1` on CUDA: **3 passed, 0 failed**, 220 filtered, 23.95 seconds test execution. They cover k1..10, terminal-only endpoint writes, actual-call hooks, unchanged source, equality with naturally deferred proposal feedback, rejection of training devices and rejection of relation windows. An initial source sync omitted embedded source-data directories and was corrected; an initial synthetic-shape invocation required an explicit schema and was corrected. Neither failure is reported as a successful measurement.

The reproducible measurement harness is retained in jj history (`0c47d4ae`, explicit shape-schema correction `1e8e002b`), not as a permanent alternative production model. Its baseline scheduler API was `89a7f731`.

### Measured native-54 results

Raw proposal denominators are **734 mentions, 282 ordered positive pairs, 287 triplets**. There are **5,151 real source slots** across 54 documents. “Exact triplets” is the conditional-R readout defined above. k1 has no preceding call, so its change count is N/A (the aggregate JSON stores zero).

| k | Raw mentions | Raw pairs | Same-slot pairs | Exact triplets in any slot | Changed slots | Bank/output mentions | Bank/output pairs | End-to-end TP / FP / FN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 201 | 78 | 12 | 4 | — | 169 | 66 | 16 / 11 / 271 |
| 2 | 199 | 72 | 17 | 4 | 4,803 | 166 | 62 | 15 / 11 / 272 |
| 3 | 212 | 74 | 13 | 6 | 4,784 | 167 | 65 | 15 / 9 / 272 |
| 4 | 219 | 79 | 14 | 4 | 4,798 | 168 | 63 | 14 / 11 / 273 |
| 5 | 215 | 87 | 15 | 8 | 4,734 | 174 | 74 | 12 / 12 / 275 |
| 6 | 221 | 74 | 15 | 6 | 4,729 | 170 | 76 | 15 / 13 / 272 |
| 7 | 205 | 71 | 14 | 6 | 4,762 | 164 | 64 | 14 / 13 / 273 |
| 8 | 220 | 79 | 11 | 5 | 4,778 | 172 | 71 | 13 / 11 / 274 |
| 9 | 220 | 81 | 15 | 8 | 4,740 | 168 | 64 | 13 / 14 / 274 |
| 10* | 226 | 85 | 15 | 7 | 4,742 | 170 | 73 | 14 / 13 / 273 |

*k10 is the eleven-total-call diagnostic. These are current-call coverage counts, not an accumulating union over history. The bank includes H2 proposals as well as terminal source endpoints, so raw-minus-bank counts are not a pure measure of one cap's rejected set.*

Additional frozen-weight rounds yield **+25 net raw gold mentions at k10** (201→226, +3.41 percentage points), **+9 net raw pairs at best k5** (78→87), and **+4 net exact proposal triplets at best k5/k9** (4→8). Coverage is nonmonotonic; these net differences do not identify all newly recovered versus subsequently lost gold identities. Roughly **91.8–93.2%** of slots change between calls. Different indexed sampling draws and round embeddings contribute to that churn; it is not evidence of learned recurrent correction.

**No end-to-end gain was observed:** later-call TP is 12–15 versus k1's 16; k1 F1 is 10.19%, the best later F1 is 9.65% at k3, and k10 is 8.92%. Best bank mention coverage is 174 (+5 net over k1); bank pair coverage peaks at 76 (+10 net). k10 still has **211 missing-endpoint FNs**. The historical 14/8/273 step-9600 result and the measured 16/11/271 k1 result use different frozen weights and must not be called a same-checkpoint regression.

The full ten-k native experiment took **1,017.58 seconds**. Mean synchronized *terminal source-call* seconds per document for k1..10 were **0.6872, 0.0874, 0.0801, 0.0760, 0.0632, 0.0643, 0.0592, 0.0658, 0.0613, 0.0565**. Cold compilation/cache warming makes those unsuitable as a fair algorithmic speedup comparison. The process-wide backing peak was 3,541,024,768 bytes (3.298 GiB), including other extraction work; raw per-document/call snapshots are archived.

### Measured B4 / T512 / Q256 cost

Synthetic text, explicit **klue** schema, existing full R942 tensor axes, FP32/K64, H2 priors; all ten old frames retained. Times are per batch call, not per slot or per document. “Live” is post-call runtime allocation; “backing” includes the allocator pool. This is inference only, not training or the redesigned head.

| Call | Seconds | Runtime live GiB | CUDA backing GiB |
|---:|---:|---:|---:|
| 1 (cold/JIT) | 6.3715 | 0.572 | 0.667 |
| 2 | 0.2050 | 0.687 | 0.793 |
| 3 | 0.1693 | 0.803 | 0.919 |
| 4 | 0.1568 | 0.918 | 1.045 |
| 5 | 0.1548 | 1.033 | 1.171 |
| 6 | 0.1564 | 1.149 | 1.297 |
| 7 | 0.1592 | 1.264 | 1.423 |
| 8 | 0.1578 | 1.379 | 1.549 |
| 9 | 0.1578 | 1.495 | 1.675 |
| 10 | 0.1805 | 1.610 | 1.675 |

Cold encoder: **6.1681 s**, after-encoder live 438,029,528 bytes; pre-call live 485,359,888 bytes. Ten calls total **7.8691 s**, of which 6.3715 s is the first cold call. Calls 2–10 mean **0.1664 s**, median **0.1578 s**. Final backing/reservation peak **1,798,638,080 bytes** (1.675 GiB); final live **1,728,951,320 bytes**. Approximately 118 MiB of live frame state is retained per extra call. Do not extrapolate that retained-history growth to a streaming rollout or claim a measured new-head training peak.

**Recommendation from the historical measurement:** do not deploy forced continuation as the correction. Those weights produced some extra raw endpoints/tuples, but no end-to-end recall/F1 gain or durable recurrence. The selected replacement trains full-domain gold likelihood every round under its own continuous evidence, with nonlinear tuple input and shared-root coupling. Its numerical quality gain is **unmeasured**; neither +25 raw mentions nor the historical provided-entity gap predicts a TP gain.

Raw artifacts:

- `benchmarks/triplet_forced_span_native54.json`, SHA-256 `2462260ea87687b6d8af9eed6ccd1c4b5728f188043d0b6b671e2a651fe7e1e9`;
- `benchmarks/triplet_source_shape_b4_t512_q256.json`, SHA-256 `82434d7f30716be308b1785c5b0c1020c29048e98115aad827a08e1520c2ec79`;
- `benchmarks/triplet_shared_root_fp64.json`, SHA-256 `31877d87f166fcbf6519b51bc7e00a9d36b3c1427d07c4b7226f174d95e5d68b`.

Native-only record identity: `efe25b6f76f41ab3b696ecf4b56e6ba970bf87433524b2d7e4993168c14274c8`. Reports contain every document's counts, each actual source call's timing/memory and final bank results. **The GPU is released**: processes exited, nvidia-smi showed no compute process afterward, and the live unit remained inactive. No service was started/stopped/edited and no live output was written.

## 2. Current production state and one round

### Persistent state

Each logical slot stores its chosen whole raw tuple or EMPTY; nine field
centers (relation, four endpoint tokens, four conditional byte offsets);
consecutive same-center repeat counts; and the latest detached exact weighted
field marginals needed by neural feedback. A missing center has zero strength.
There is no hard-visible flag or retained candidate list. The source bytes,
token IDs, schema, supplied observations and document boundaries are immutable.
Padding contributes no likelihood, loss, document latent or random identity.

Production compute choices are **Q256, M16 joint draws per round, local K64,
shared Z16, ten rounds, H512/R942**. For source length T, capacity is
`next_power_of_two(max(256,ceil(T/2)))`; capacity never depends on gold.
Multiple labels on an ordered pair consume different slots. An overflow is
reported as an error rather than silently dropping a positive.

### Full round, with no shortlist

1. Encode source once and cache document-local reads. Each slot receives its
   query identity/round and zero-gated neural feedback: exact previous weighted
   marginal embedding expectations plus a nonlinear representation of the
   chosen complete tuple. The current slot graph has self-edges only; it is a
   per-slot transform, **not neural communication between slots**. Source reads
   are shared context; the document circuit root supplies probabilistic coupling.
2. Score every schema relation and all four whole-source endpoint token
   domains, with conditional legal UTF-8 byte offsets. The retained H2 span
   encoder supplies all-source priors/features, not mention admission.
3. Build strictly positive continuous-evidence weights from previous centers and
   learned signed strengths, preserving unweighted leaf normalizers. Recompute the current
   weighted circuit from current neural potentials and those weights only;
   do not multiply the previous posterior into the circuit again.
4. During all ten training and inference rounds, draw M16 fresh joint document assignments: one document Z per draw, then local
   paths/fields conditional on that Z. Use indexed stratified uniforms
   `frac(u+m/M)` with replayable document/round/slot/channel identities.
   Share prepared transitions; do not recompute complete marginals per draw.
5. For each slot choose the **first source-valid draw in stratum order**,
   including EMPTY. Count invalid draws. If no draw is valid, keep an explicit
   invalid/no-choice state; do not fabricate a fact. Do not rank the sixteen
   draws or choose the highest-probability one: there is **no best-of-M** rule.
   Complete raw-event probabilities remain scores, not selection thresholds.
6. Set field centers from that draw, increment repeats for unchanged raw values,
   reset to one on a changed draw and to zero without a center. Cache the
   current weighted marginals detached for the next neural input. Continue all
   slots for ten rounds; none retires early.

Retain every valid drawn raw tuple per owner, deduplicated across rounds, plus initial/EMPTY candidates; never retain training-only gold candidates. Intermediate feedback still uses the first valid draw, not the highest shared score. Final inference also adds the exact full-circuit positive raw mode as a proposal and applies §5's shared-score selection. No arbitrary top-k truncates the retained episode pool, and no unused next-round feedback is persisted after round ten.

**EMPTY is the union R=NO_RELATION with all endpoints and bytes marginalized.**
It has no invented endpoints. Endpoint/token-byte evidence applies only when
R!=NO_RELATION in the partition, cavity/leave-one-slot messages, marginals,
event likelihood and sampler. Relation evidence applies to both branches.
Positive evidence therefore leaves the **unnormalized EMPTY branch mass**
unchanged, not its normalized probability: the shared denominator may change.
An incoherent positive draw is invalid, not an EMPTY training target.

## 3. One Codpula with soft evidence and permutation-equivariant coupling

### Narrow v9 port, not a branch merge

The historical narrow `state-circuit-v9` port (`e2859d4f`, based on v9) contributes `CircuitCall::weighted` and exact batched stratified tuple sampling to the single current circuit; accepted port `4b976f78234fa7376cabf1ebe050906feb4de521` had parent `5a30a23b`. Continuous evidence uses the same positive weighted-call mechanism. Do not restore the donor's separate state circuit or retain two Codpula implementations.

For a slot q, let
`W_q(x)=L_R(R)*[1(R=NO_RELATION)+1(R!=NO_RELATION)*product_endpoint/byte L_f(x_f)]`.
The current weighted distribution is
`P_L(X|E)=P_neural(X|E)*product_q W_q(X_q)/Z_L(E)`.
Endpoint weights are branch-specific; do not apply an unconditional product
of all nine field weights to EMPTY.

Add log L to leaf potentials, preserve the **unweighted normalizer**, and recompute evidence/conditional normalization. Renormalizing a weighted leaf as though it were an original emission would erase evidence information. Weights must survive views, detach, row concatenation and gradient reconstruction. Historical port checks recorded32CPU passes/one ignored GPU case, including FP64 mass/marginal/event/draw/gradient and all-one parity checks; those results do not certify the subsequent continuous-evidence or positive-branch changes.

### Continuous evidence and neural feedback

For each of nine fields f, let C_f contain every encoding of the same raw
center. Token domains include NONE; byte domains contain legal UTF-8 offsets.
Equivalent raw boundaries receive identical evidence.

`s_f = 6*softsign(z_f-1)+3 = 6*(z_f-1)/(1+|z_f-1|)+3`

`log L_f(v in C_f)=0`

`log L_f(v not in C_f)=-s_f`.

The bounds **-3 and +9 nats are fixed constants**, not parameters. The shifted
softsign has range (-3,9), s(0)=0 exactly, derivative 1.5 at zero and a continuous
first derivative everywhere (including z=1). Positive s favours the previous
draw; negative s pushes away. At the negative limit the previous value retains
exp(-3), about 1/20, of an alternative's likelihood: pushing away is exploration,
not exclusion. Every legal value retains positive weight, including at the
limiting bounds; domain masks alone make illegal values impossible.

Three small per-family networks (relation, four endpoint tokens, four bytes)
share parameters within a family: `(H+8)→32→1`, **SiLU** hidden activation,
exactly zero output weights and bias. The eight detached confidence inputs are
the field's uncapped consecutive same-raw-value repeat count, current round,
previous weighted-marginal maximum and entropy, chosen tuple probability,
previous root-posterior entropy and maximum, and ln(max(1,n_f-1)).
Current slot hidden is attached. A split affine projection evaluates the
H-dimensional hidden once per family, not four times for its endpoint fields.
At initialization every s is exactly zero, even with previous centers, so the
head starts as the no-circuit-evidence head. Gold likelihood gives the zero
output weights a live derivative through nonzero SiLU hidden features.

There is **no additive ln(n_f-1) penalty**, no softplus base/offset, no learned
repeat-level ramp and no scalar/context experiment switch. Domain-size-dependent
odds are intentional; cardinality is an input feature only. Byte-domain context
uses the mean log count over equivalent raw-center encodings (document maximum
without a center); the resulting signed strength is the same across legal
values, not recalibrated per token. Repeats count consecutive equal raw values,
reset on a changed center, and do not impose a separate monotonic trust rule.
No center or an exact supplied field disables predicted evidence. Training-only
relation-center exposure/corruption remains separate; supplied hard evidence is
unchanged. EMPTY centers R only. Endpoint/byte factors remain confined to the
positive-relation branch in every circuit path.

Neural feedback reads the **preceding weighted circuit's exact marginals**,
not sample frequencies, independent unweighted logits, a top-k approximation
or the new current-round posterior. Per-field embedding gates start exactly
at zero. The chosen gate starts at1 but its separate `tuple_output` projection
starts zero, preserving imported input parity without a dead zero×zero product.
A nonlinear tuple representation keeps joint
identity information that marginal expectations alone cannot distinguish.
Its denoising residual is separate from the public evidence representation:
training public evidence must not silently open the recurrent-input gate.
Public evidence now uses its own zero-initialized `evidence_output` weight
`[H,H]` and bias `[H]`; only recurrent feedback uses `tuple_output`. The
span/tuple encoder and ordinary slot hidden remain shared trainable features:
this separates the output transforms, not every evidence-loss gradient from
the backbone. An evidence-only update cannot open a still-zero recurrent output.

Span and tuple token geometry is document-local: subtract the owning document's
first physical token and divide by its actual token count, excluding padding
and preceding packed documents. Span width is the difference between those
local coordinates. Byte offsets retain their exact in-token byte units. NONE
uses the fixed token coordinate 1, independent of the physical NONE index;
its span width is zero when both endpoints are NONE. EMPTY tuple geometry is
eight zeros regardless of its unused token/byte addresses, and its span vectors
remain zero. H2 interval features already use document-reset prefix sums and
actual interval widths, not physical-axis normalization; that arithmetic stays
unchanged. Equality across layouts assumes identical source/slot features.
No SLERP or retained-mass confidence cap remains.

Relation input uses its full weighted marginal, including NO_RELATION.
Endpoint and byte input uses exact **positive-branch joint mass**
`P(R!=NO_RELATION, field=value)`. Each such vector sums to P(positive), not1:
do not include NO_RELATION's dummy endpoints and do not renormalize by
P(positive). EMPTY contributes zero endpoint/byte embedding. Context field
entropy/maximum includes a conceptual absent value with mass P(NO_RELATION),
so its uncertainty is not measured on a spuriously normalized positive slice.

Persistent marginals, centers and discrete samples are detached between
rounds. Reconstruct attached current-round embedding/gate/strength operations
where consumed; do not claim gradients through IDs, repeat decisions or old
posterior graphs. At call0 there are no predicted centers or posterior input.
Every later loss sees the model's own preceding evidence, including wrong
centers, so it can learn to preserve and restore the correct raw event.

### Shared document root instead of a 1,280-position chain

Slot hidden transforms use a self-only graph, so there is no cross-slot neural attention to credit. A chain over Q×5 fields would add arbitrary neighbor bias and roughly256times a five-field chain's sequential depth. Dense K64 transfer-matrix composition would change vector-message O(K²) work into O(K³) matrix work and allocate new temporaries. The shared document root below supplies all-slot probabilistic coupling without that chain.

Instead extend the **same Codpula** with one shared document latent Z and parallel slot factors. Let F_q(x,k) be the current five-field path likelihood conditional on its initial local state k, including its weighted value evidence. Let

`rho_q(k | z) = softmax_k(log rho_q,old(k) + delta_q(z,k))`.

The document density is

`P_L(X) = [sum_z pi_doc(z) product_q sum_k rho_q(k|z) F_q(X_q,k)] / Z_L`.

Compute each slot's local backward/evidence message m_q(k) using existing five-field kernels once. Then

`A_q(z) = sum_k rho_q(k|z) m_q(k)`,

`log Z_L = logsumexp_z(log pi_doc(z) + sum_q log A_q(z))`.

Hard supplied evidence and soft predicted likelihoods are separate inputs to those messages; predicted hypotheses are never clamped permanently. Gold event NLL is the difference between full weighted and gold-event log partitions, with unknown slots integrated out. Normalization terms are retained; no independent slot softmax substitutes for this joint document objective.

Sample one document z from its normalized posterior, then each local state/path and tuple conditional on that same z. Candidate tuple marginals sum all latent explanations with leave-one-slot/event messages; independent marginal argmax is not joint decoding, and Viterbi over hidden paths is not marginal MAP over tuples. The fixed state chain inside a triplet remains exact; the new shared root provides true **all-slot**, not just adjacent-slot, dependence.

Products/reductions over slots commute. Use a symmetric masked document summary and a slot-equivariant coupling transform. A permutation of complete slot records—including logical IDs, state and keyed RNG—must permute marginals/assignments and leave final set likelihood/output unchanged. Never sort by changing confidence or transplant state by physical rank. Learned query IDs identify latent slots like DETR queries; relabelling the model's query identities is different from physically reordering its records. The shared root has finite mixture capacity Z16, not arbitrary pairwise constraint capacity; increase/change it only with measured likelihood, influence and quality evidence. Graph-context sharing and terminal constraint/dedup projection remain useful, but cannot be cited as proof that the probabilistic root is used.

### Exact initialization parity and symmetry breaking

Initialize delta to zero. Then rho_q(k|z)=rho_q,old(k) for every z, and

`sum_z pi(z) product_q P_q(X_q) = product_q P_q(X_q)`.

The same equality holds with any positive soft likelihoods/supplied evidence and in every event partition. Thus the **joint distribution, all marginals, event NLL and derivatives with respect to every imported parameter/input** equal the independent-slot circuit; document-prior derivatives are zero. New coupling-parameter derivatives have no legacy counterpart and must be checked separately. An all-one weighted-call check alone does not prove this new-root identity.

An independent **FP64 enumerated mathematical reference was exercised**: two slots × five binary fields, two local states, sixteen document states, 1,024 assignments, 112 perturbed root/transition/leaf/soft-evidence/prior parameters. Maximum distribution error **8.67e-19**, marginal error **1.11e-16**, event-NLL error **0**, and central-difference gradient discrepancy **3.33e-11** at step 1e-5. Results are in `benchmarks/triplet_shared_root_fp64.json`. This proves the formula/reference at initialization, **not the future Rust kernel**. The implemented root must repeat the FP64 distribution/marginal/event/gradient oracle, including padding/multiple documents and all-one/partial/impossible limits, before acceptance.

Do not initialize every Z branch as an identical trainable table with symmetric gradients. Use fixed distinct non-centred latent codes (or distinct fixed nonlinear branch features), a shared zero-initialized final residual projection, and verify nonzero coupling gradients. Imported behavior is still exact at projection zero, while a first update can distinguish latent branches. Merely adding a latent tensor and leaving its effect at zero is not completion.

**Mandatory learned-use gate:** after a short actual training run, freeze the checkpoint, source encodings and per-slot neural logits. Perturb only a source-valid soft-evidence factor at slot j and recompute the circuit; slot i≠j's predictive distribution must measurably change. Report total-variation/KL influence by document/slot distance, root posterior change, and comparison with delta=0 ablation. Predeclare a numerical floor above oracle noise and require meaningful influence on nondegenerate frozen examples, not a single rounding difference. Also require source-rated quality/likelihood improvement or a documented tradeoff. If influence remains zero, Z is unused and the head has failed the joint-denoising gate, regardless of its nonzero parameter count.

### Bytes, legality and full support

Continuous raw-byte centers may have several equivalent token/offset encodings.
Apply identical raw-value evidence to **every** legal encoding, including both
sides of a token boundary; otherwise feedback depends on an incidental address.
Conditional byte evidence enters a token leaf through

`L_eff,f(t)=sum_b P_f(b|t)*L_f(t,b)`.

Draw token coordinates using these effective weights, then bytes from
`P(b|t)*L(t,b)/L_eff(t)`, retaining unweighted byte normalizers. Apply the
endpoint/byte factor only in the positive-relation branch everywhere it is
used. Exact marginal embedding expectations include bytes and use all legal
values, evaluated in tiles rather than a source×byte×state Cartesian tensor.
Compare this factored calculation, raw-boundary aliases and gradients with
independent FP64 enumeration.

The whole-source neural byte expectation contracts the additive byte score
as `(q+h_t)·offset = q·offset+h_t·offset`, caching source `[B,T,C]`
projections and four query `[B,Q,C]` projections before tiled softmax and
token-positive-joint-mass reduction to `[B,Q,4,C]`. This is an algebraic
factorization, not a new sampling distribution; the raw-event/sampler byte
head path stays unchanged. Supplied-span neural feedback instead scatters
exact **joint span probabilities** into sparse byte indices, without the
whole-source byte contraction.

At B4/T512/Q256/H512/C32, naive repeated byte projections imply about34.36G
MAC/round; the cached projection expression implies100.66M MAC/round plus
about67.11M reduction elements. These are arithmetic estimates, **not measured
speedups or GPU latency**. Owner blocks are64;
`tile_rows=clamp(262144/byte_classes,1,4096)` targets1MiB per FP32table.
One complete legal byte-domain row is the minimum unit: if byte_classes
exceeds262,144, that row exceeds the target rather than clipping the domain.
This is not an admission cap or an unconditional memory bound; multiple
buffers, saved graphs and the rest of the model determine actual memory.

Start≤end/coherent nonempty spans are checked in raw source coordinates. The expanded proposal domain can place mass on incoherent assignments; they emit no fact and are counted. Do not assert normalization over only coherent subject-span×relation×object-span tuples unless that factor and its partition are implemented. Gold raw tuples retain full-domain likelihood under positive evidence without candidate-list membership.

## 4. Supervision and gradient contract

### Matching and objectives

Targets are source-known gold triplets, preserving multiple relations per ordered pair and coherent exact alias alternatives. First-round detached matching uses a Hungarian unary initialization with the same `softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))` scorer term as training, then deterministic strictly improving assignment moves/swaps against the actual coupled positive/conditional-EMPTY document objective plus that relative scorer loss. Known-false comparisons use fixed candidate owners and scores, so their assignment-independent constant is omitted from both Hungarian costs and refinement trials. The four best unary alternate slots plus the current assigned slot form each gold's sparse refinement support; this is a local-search compute policy, not globally exact matching or proposal pruning. Root-event ratios and scorer values are batched/cached; trial assignments run on the CPU rather than rebuilding attached graphs. The resulting assignment remains fixed later in the episode. Gold aliases are passed only to the training scorer/loss and never enter inference proposals, candidate history or feedback.

Every round trains full-domain document gold-event NLL under the model's own
previous continuous evidence. Let P constrain matched positives, E constrain
source-known spare EMPTY slots, G be the positive count and U the supervised
spare count. The document contribution before averaging documents and ten rounds is
`NLL(P)/max(1,G) + empty_loss_weight*(NLL(P ∩ E)-NLL(P))/U` when U>0;
omit the second term when U=0. Both NLLs are coupled shared-Z document events,
not independent slot cross-entropies. Only ReDocRED supplies spare EMPTY targets.
Zero-positive exhaustive documents still learn the all-EMPTY event divided by U.
The positive and conditional-EMPTY terms retain their separate denominators;
adding independent spare slots does not multiply the EMPTY penalty by capacity.

Partial sources do **not** make every unmatched slot EMPTY. For an explicitly
rated-negative sampled raw tuple, train the complement `-log(1-P(tuple))`,
not EMPTY. Unrated tuples and unknown fields stay unconstrained. Exact
alias-event unions must not double count alternative byte encodings.

Keep source-known pointer/byte, full-source span coverage, shared candidate-score,
public evidence and SameEntity/Duplicate auxiliaries. Their fixed weights
are declared in §10, not learned from the same scalar objective. Duplicate
training and inference consume the same grounded-span, query-hidden,
exact weighted relation-marginal and geometry feature contract. At the
training detector call, detach the **whole duplicate base**, not only R:
duplicate BCE trains the fresh detector parameters only, with no gradient
into source span features, query hidden state or the relation head. The
shared feature helper can construct attached span/hidden features internally;
the caller detachment defines this auxiliary's gradient contract. Changed
feature semantics require fresh detector tensors, not an exact old transfer.

For each round/document, let `s_q(c)` be the shared scalar MLP energy for owner slot q, `q_g` the assigned owner of gold g, and `a_g=logmeanexp(s_q_g(alias))` over deduplicated raw aliases. The scorer loss is `mean_gold softplus(s_q_g(EMPTY)-a_g) + mean_known_false_history softplus(s_owner(c)(c)-s_owner(c)(EMPTY))`. The two means retain separate denominators: gold count and source-known false history count within the document. Empty groups contribute zero; a document without either group has graph-connected zero scorer loss, not an absolute EMPTY label. Multiply by `candidate_score_loss_weight` (0.1), average logical documents, and apply round weight 1/10. Only actual source-known false alternatives become negatives, including such alternatives on matched slots; unrated/other-known-positive history stays masked. There are no independent pointwise gold/false terms, matched-EMPTY labels or exhaustive spare-EMPTY scorer term. `empty_loss_weight` remains confined to the unchanged circuit conditional-EMPTY objective, and the partial-source circuit complement loss is unchanged. The relative loss is invariant to a common score shift across all labels of any owner; the shared scalar bias therefore has zero scorer gradient by construction. Gold-alias log-mean-exp pooling is unchanged and does not require every alias to beat EMPTY separately. Selection, candidate coverage, model tensors, encoder freeze state, optimizer/checkpoint state and learning-rate schedule are not changed by this loss repair. Score calls are unchanged; positive comparisons add a subtraction, known-false comparisons add an owner-EMPTY index gather and subtraction, while obsolete pointwise/spare scorer terms are removed. This fixes the supervised ordering mismatch with EMPTY-based selection without asserting an extraction-quality or runtime benchmark result.

### Training relation corruption

Gold-mode relation corruption is a training noise distribution, not an
inference controller. Alternate its half-document selection across updates,
using a dedicated replayable RNG channel. On matched relation fields, center
the first gold label; its exposure multiplier is zero with probability0.25,
otherwise `(u-0.25)/0.75`. Endpoint/byte centers remain the model's own draws.
Sample-mode episodes use learned signed strengths directly. Log the mode
rather than representing gold corruption as an inference confidence feature.

### No remasking

Recovery uses signed continuous evidence with positive support, revisable
centers and own-evidence supervision. Delete the energy module, unary DP, subset
sampling, ranking/comparison branches, exploration, warmup, cosine counts and
hard-visible tuple path with their configs, metrics and tests. There is no
optional runtime restoration. A repeated wrong center can still be sticky;
measure wrong-center recovery and learned strengths rather than asserting that
positive support guarantees useful recovery.

### Activation lifetime

Inference stores source cache, deduplicated raw candidate history and latest feedback. With detached
recurrence, backpropagate each round's attached loss, accumulate gradients,
then update once per logical batch. With an unfrozen encoder, accumulate
per-round source-output adjoints and backpropagate their sum through the
encoder once. Source-only prior projections follow the same discipline.
Compare the **actual production objective**, including every auxiliary, to
a tiny retained-all-round value/gradient oracle; a test-only copy of the
adjoint scheme is not acceptance. Discrete draws, matching, output dedup,
repeat changes and entity grouping have no assumed gradient.

## 5. Final triplets produce entities and aliases

After round ten, use the shared MLP to score each owner's complete retained pool plus EMPTY and the exact full-circuit highest-probability positive raw proposal. The positive-mode search still sums latent states and equivalent token/byte representations, but its output is only one more proposal; it no longer compares positive branch mass with EMPTY or decides final output. Full circuit support does not mean exhaustive MLP search: a valid tuple never proposed cannot be selected.

Filter raw/source/schema legality and trusted unary `allowed_positive_labels` **before** candidate competition. Maximize the sum of shared candidate energies with exactly one positive candidate or scored EMPTY per query, subject to document constraints and exact/learned duplicate exclusions. A legal runner-up can replace an illegal winner, and alternatives can resolve cross-query conflicts. Ties prefer EMPTY and then deterministic raw tuple identity. SameEntity groups/duplicate scores never invent a raw span, predicate or second relation pass.

First test the independent per-owner shared-score maximizer for feasibility. A feasible result attains the document's additive upper bound and therefore proves an exact optimum regardless of component size. Only conflicting selections enter finite enumeration within existing component/assignment budgets; otherwise report the size/assignment limit and run deterministic feasible coordinate improvements over every legal alternative, never claiming global MAP. Proposed-mode unobserved alias interactions conservatively form one component. SameEntity/Duplicate scores are evaluated lazily for actual trial assignments (at most Q facts/2Q distinct endpoints), not eagerly over the candidate-pool square. New raw spans are compared only with active mentions; alias grouping uses cached positive edges rather than rescanning cached negatives. Duplicate comparisons use actual relation/subject-group/object-group indices and reject exact duplicates before neural work. No arbitrary alternative pruning or dense `[Q,Q,C,C,H]` graph is introduced.

Derive the entity inventory only from selected grounded relation endpoints. Aliases may group exact source mentions but cannot rewrite the selected fact's own bytes. Isolated entities with no final relation are not emitted. Public evidence is projected only after an alternative is selected.

`raw_score` remains the complete raw-tuple union-event circuit probability, not the MLP energy or calibrated correctness; public `fact_probability` and calibrated `confidence` remain omitted. Diagnostic `SlotReport.candidate_score` separately reports uncalibrated shared MLP energy. Never infer a probability from a scalar energy without a defined calibration. JSON evidence and native scoring retain each fact's own exact grounding.

Extraction prepares the retained H2 all-source token priors and span-feature cache once from the immutable encoder output and reuses them across the ten rounds. These priors do not decode or admit mentions, restrict tuple support, or construct an entity inventory.

### Validation and checkpoint selection

Routine production validation executes proposed mode only, with a default interval
of 24 optimizer updates and the unchanged complete native selection. Standalone
provided diagnostics remain available but are not implicitly run during training.
Native resume accepts cadence and output-location changes while preserving optimizer, schedule, RNG and loader state; seed, encoder freeze state, learning rate and other experiment options stay strict. It records accepted options through native Rust serialization.
Manifests and reports identify `shared_mlp_triplet_candidate_projection_v1`.
When the saved candidate-selection policy differs or is absent, clear only best/latest F1 and
log the previous scores: new-policy validation must establish comparable selection
scores. Preserve historical best checkpoint weights separately before cutover.

### Remaining support and optimization limitations

- Candidate selection is exact only on retained inference-available alternatives when its budget permits. It cannot score the full source tuple domain exhaustively or guarantee optimal F1.
- Matching is a sparse deterministic improving local search against the coupled/scorer objective, not a globally optimal permutation search.
- Partial-source complement supervision still excludes rated raw events rather than an annotation-complete false-event union. Unknown assertions remain unknown.
- Conservative proposed-mode alias interactions can exceed the default component budget; reported approximate selection is expected, not hidden exactness.



## 6. Production-shape budget and cost

The shared scorer adds real compute. At H512, the unfactored `(5H+8)→H` trunk uses1,314,816 MAC per candidate. Q512 with162 retained candidates is about109G MAC for one full rescoring; growing histories rescored over ten training rounds can exceed0.6T MAC before backward, circuit/source work, matching and constraints. Chunking bounds temporary feature storage, not arithmetic; factor static source/tuple projections where valid and never retain attached graphs across optimizer steps. Scalar output alone adds513 parameters, but this does **not** make the consumed shared trunk free. No new GPU throughput or peak is claimed from this arithmetic.

The implemented scorer factors owner/source/relation projections once per scoring call, encodes repeated raw spans once within each512-candidate tile, and projects only the subject/object roles requested by those spans. It never materializes `[all_candidates,5H+8]`. Thus the naive MAC count above is a warning baseline, not the implemented algorithm's measured cost; distinct raw-span counts, alias reuse, source pooling, span transforms and backward determine the actual cost. Attached projections are local to the current call/round, never cached across optimizer updates.

For Q512/C162/H512 (82,944 candidates), factored tuple/scalar work is estimated at no more than44.25G MAC versus109.06G dense tuple work. Additional `span_input` work can reach131.14G MAC without span deduplication, plus span-prior/pooling costs. Feature-buffer arithmetic for a512-candidate/1024-span tile is about6.32MB versus about852MB for the dense full-pool tuple input. These estimates exclude whole-model peak, backward, other circuit/source work, matching and constraints; they are not observed timings/allocations or evidence of quality improvement.


The table is **FP32/i32 storage arithmetic, not observed allocations or a
training peak**. The B4/T768/Q512 column uses archived replay axes.
The B8/T768/Q512 column is an **ASSUMED extrapolation**; the original failing
eight-document batch's padded T/Q were not preserved, so those axes are not
reported as measured:

| Core buffer | B4/T512/Q256 target | B4/T768/Q512 replay axes | ASSUMED B8/T768/Q512 |
|---|---:|---:|---:|
| hidden `[B,Q,H]` | 2.000MiB | 4.000MiB | 8.000MiB |
| four endpoint distributions `[B,Q,T+1]` | 8.016MiB | 24.031MiB | 48.063MiB |
| relation distribution `[B,Q,R]` | 3.680MiB | 7.359MiB | 14.719MiB |
| nine i32 centers per slot | 0.035MiB | 0.070MiB | 0.141MiB |
| M16 coordinates `[B,Q,M,9]` | 0.563MiB | 1.125MiB | 2.250MiB |
| coupling `[B,Q,Z16,K64]` | 4.000MiB | 8.000MiB | 16.000MiB |
| local evidence `[B,Q,K64]` | 0.250MiB | 0.500MiB | 1.000MiB |
| document evidence `[B,Q,Z16]` | 0.063MiB | 0.125MiB | 0.250MiB |
| unique homogeneous K64² transition high+residual pair (four edge aliases) | 32.000MiB | 64.000MiB | 128.000MiB |
| **Sum of listed core buffers only** | **50.605MiB** | **109.211MiB** | **218.422MiB** |

`joint_circuit.rs:673–678` constructs one homogeneous transition `LogValue`
pair, then clones its handles for the four edges; normalizers are shared
likewise. Count that pair once, **not four allocated copies**. The table
assumes the other listed shapes are distinct buffers; further aliases may
reduce storage. It omits gradients, encoder/model/optimizer state, backward
tape, temporary projections, previous feedback and allocator reservation.
These are neither observed live bytes nor a prediction of total training
peak; logical four-edge work is not four-edge unique storage.

For the **assumed** B8/T768/H512 source, one source-shaped tensor is12MiB;
early+final source views are24MiB together, not another independent12MiB if
aliased. H2 transformed source and its prefix are12MiB/12.02MiB.
The closed `src/train/v10_tensor_inventory.json` records W28, scorer1024 and
width embedding32: `mention_head.first.weight[1568,1024]`,
`second.weight[1024,1024]`, `width_embedding.weight[28,32]`.
Full intervals number `8*(28*768-28*27/2)=169,008`. The H2 concatenation
`[169008,1568]` is1,010.912MiB and **each** scorer hidden
`[169008,1024]` is660.188MiB. The concatenation plus two such hidden buffers
alone sum2,331.287MiB at assumed B8, or1,165.644MiB at B4; this illustrative
buffer sum is not the whole graph or a measured concurrent live peak.
Saved activations/gradients, aliases and execution lifetime determine the
actual peak; no unsupported1.3–2.5GiB graph range is used. The source-prior
graph is built once, not ten times for ten rounds. Matching's host-consumed
costs run without an autodiff graph; no quantified peak saving follows from
that change alone.

Repeats, signed strengths, validity and previous weighted marginals add real storage;
do not quote center coordinates alone as total feedback memory. Exact byte
marginal expectations must be tiled. Do not replicate transitions per M16
candidate or allocate source×byte×state features. A copied K64² transition at
B4/Q256/L32 would already cost512MiB per coordinate.

The shared root adds O(BQZK) terms without Q-long recurrence; this does not
predict GPU latency. Full-source byte expectations, repeated event scoring,
matching and supplied-span preparation remain actual costs, not a free
consequence of circuit correctness.

The old forced-round measurements in §1 exclude this continuous-evidence
neural/circuit path. The checkpoint168 native54 inference wall time is recorded
separately in §1; **training latency and current live/backing/reserved peak memory
remain unmeasured**. The former2×warm-call allowance is not a benchmark or a performance promise.

The DGX limits remain80,000,000,000allocator bytes and27,000,000,000reserve
bytes. The next exclusive window must reproduce the reported eight-document
OOM, then retry four documents in a **new process**. Acceptance requires a
completed optimizer update, checkpoint save, and a resumed next update.
Record failures and full cold/warm B4/T512/Q256/K64/M16/Z16/ten-round inference
and training costs, longer-document shapes and 2Q-endpoint terminal stress.
Do not start this work beside live training or replace it with a smaller
undisclosed workload.
### Reported smoke failure, not a new performance result

Read-only archived evidence is under
`dgx-christos:/home/christos/dre-scratch/triplet-runs-failure-20261029/`.
`smoke-training-b.log:2–34` records an eight-document objective readback panic
whose allocator cause is **273,678,336bytes (261MiB)**. Lines35–36 record
`split_logical_batch_on_replay` from8to4 and `oom_process_replay`.
`smoke-9646-20261029b/current-batch.json` identifies the restarted process
3882802 at step0 with **B4/T768/Q512**, not the B4/T512/Q256 arithmetic
example above; `allocation-recovery.json` retains its exact batch hash/cause.

Line37 then reports `DTypeMismatch { expected: Bool(Native), actual: Bool(U8) }`.
The old `TripletDenoiser::advance` called
`draws.valid.to_data().try_to_vec::<bool>()`, which requires native Boolean
storage. CUDA returned U8 Boolean storage. This is a backend readback contract
error reached after restart, **not evidence that process recovery corrupted
state**; any CUDA path reaching that strict conversion could fail. The repair
must use the converting Boolean readback and exercise real-checkpoint
`advance`. The log establishes neither a completed optimizer update nor a
saved/resumed current-head checkpoint, and it reports no current-head GPU peak.

`scripts/triplet-smoke-options.json` recommends maximum4documents and a fresh
`/home/christos/dre-scratch/triplet-runs/continuous-9646-20261029` output.
Its `row_tokens:512` is not a maximum observed sequence length: the archived
actual replay padded to768tokens. The next window first attempts the genuine
eight-document workload; if it no longer OOMs, a **real tightened allocator
cap** may test the failure path, with the cap and induced status explicitly
reported rather than presented as a natural OOM. Then a fresh process at four
documents must complete update→save→native resume→next update.

The existing fused `circuit_leaf` path avoids materializing a complete
`[B,Q,V,K]` leaf tensor. No such allocation is inferred as the261MiB root
cause. The table above is analytical storage arithmetic, not allocator
attribution or a measured memory saving.


## 7. File layout, tensor migration and one-model cutover

First describe a neutral, immutable jj restore commit identifying current source, frozen checkpoint and measurements; no push. Restore old behavior from history, **not dormant source branches**. The replacement lives in the normal production entrypoints, not a feature flag.

| Location | Responsibility |
|---|---|
| `src/model.rs` | current encoder + TripletDenoiser only; live tensor inventory |
| `crates/dre-relations/src/triplet.rs` and `triplet_head.rs` | raw centers/repeats, continuous evidence, exact marginal and chosen-tuple neural inputs, current draws |
| existing `joint_circuit.rs`, log/message kernels | the ONE Codpula: weighted evidence + shared document root + indexed multi-candidate events |
| retained `pointer.rs` and span encoders | full-source token/byte domains, legal grounding, tuple features; obsolete absorbing/pair APIs removed |
| `src/train/production_triplet.rs` and current packing/RNG/checkpoint drivers | matching, source-known joint losses, actual self-feedback, bounded backward and current shape contract |
| `src/extract.rs` | encode once → ten tuple rounds → final triplets/entities/alias/dedup |
| `src/config.rs`, bundle/resume manifest | current Q/M/Z/precision and objective identity; reject obsolete controls and historical native resume |
| `src/eval/*` | current model set/endpoint/candidate/influence/cost metrics, no dormant two-phase branch |

Delete `src/mentions_first.rs`, `src/mention_selection.rs`, `src/train/production_mentions_first.rs` and obsolete tests/configs/docs; bank/cap/pair-phase interfaces; `CommitState`, form-bank/commit policies and their baseline losses; phase1/baseline/pair encoder branches unused by the current head; obsolete output-selection/calibration paths and every newly unreferenced helper. Move actually reused span pooling/grounding/loss code into current modules before removing old containers. Mention scoring survives only as consumed full-source prior/loss; **its top-K decoder does not survive**. SameEntity/Duplicate survive only where terminal grouping/dedup calls them. Preserve a required public evidence field with an implemented current tuple-conditioned path rather than silently narrowing output scope.

### Exact checkpoint transfer

- **Encoder kept exactly:** tokenizer/ontology/schema IDs and every encoder tensor, including Kron/Hola/Lngram. The real-checkpoint gate compares fixed-source encoder output against an independently loaded source encoder; a changed width cannot partial-load.
- **Warm-start unchanged meanings/shapes:** source query/position/round embeddings, document reads/graph mixer, token/byte pointer parameters, relation embeddings/projection, and the local five-field circuit. These weights are initialization, not evidence that continuous recurrent denoising is already learned.
- **Consumed source features:** retain H2 all-source span scoring, attention/interior/width features, `mention_head.span_to_byte`, the original subject start/end prior strengths, and the unchanged SameEntity module. No mention decoder, inventory top-K, admission threshold or bank state survives.
- **New current-model parameters:** tuple/span transforms, three signed-strength family networks, continuous field/chosen gates and their contextual residuals, shared-root residual/prior, the two additional object-role prior strengths, and a newly trained duplicate detector. There is no SLERP-confidence tensor or remask energy.
- **Drop:** all old pair/baseline, bank/component/alias-selection, stop/commit/baseline, unused energy/output-selection branches, and both old mention byte queries. The complete old duplicate module also drops: its feature contract changed, so neither old weights nor old moments transfer.

The explicit Rust API is
`train::triplet_import::import_v10(source, &mut target, &optimizer_config, scratch)`.
It reads the expected native v10 envelope and raw Burnpack tensors without
linking the historical model/config deserializer. Source weights and optimizer
are read-only. The caller writes a **new experiment**, not a transparent resume
of the old training run.

The closed `src/train/v10_tensor_inventory.json` lists every one of the source's
**719 named, shaped, typed tensors exactly once: 628 exact transfers and 91
drops**. The current target has **42 newly initialized tensors**:

| Component | Exact fresh parameter paths/count | Initialization |
|---|---|---|
| tuple/root/span/public evidence | weight+bias for `denoiser.{tuple_input,tuple_output,evidence_output,root_input,root_output,root_prior,span_input}`: 14 | current constructors; `tuple_output`, `evidence_output`, `root_output`, `root_prior` outputs zero |
| shared whole-triplet score | `denoiser.scoring_output.weight[H,1]` and `.bias[1]`: 2 | exactly zero; shared existing `tuple_input`/SiLU trunk, fresh IDs/lazy Adam |
| contextual neural-input gates | `denoiser.feedback_context_input` weight `[H+40,32]` and bias `[32]`; `feedback_context_output` weight `[32,10]` and bias `[10]`: 4 | unchanged SiLU gate path; input ordinary, output zero |
| signed evidence networks | weight+bias for `denoiser.{relation_strength,token_strength,byte_strength}.{input,output}`: 12 | input `[H+8,32]` ordinary; output `[32,1]` weight and `[1]` bias exactly zero; no old strength tensors/moments transfer |
| continuous global gates | `denoiser.field_gates[9]`, `chosen_gate[1]`: 2 | zero and one respectively |
| object H2 strengths | `mention_head.object_start_prior_strength[1]`, `object_end_prior_strength[1]`: 2 | byte-exact values from imported `start_prior_strength` / `end_prior_strength`, but fresh IDs/state |
| duplicate detector | weight+bias for `duplicate_fact_detector.{unary,pair,output}`: 6 | `[3H+R,64]` unary, `[197,128]` pair; zero `[128,1]` output and bias |

The three new strength networks start fresh with exactly zero output layers.
The fixed bounds do not enter the parameter/optimizer inventory. The neural
field/chosen gate computations are retained, including their contextual inputs;
only obsolete strength outputs are removed from that context network.
The chosen residual uses a nonzero chosen gate with a zero tuple output,
not a dead product of two zero gates. The original two H2 strengths remain
the actual subject scalars;
the two object scalars copy their **trained source values**, not a hardcoded
default. This preserves the original four endpoint token priors initially.

**Every exact transfer keeps its original ParamId, both Adam moments, rank and
local time.** Every dropped source tensor loses all state. Every fresh tensor,
including the source-value-initialized object strengths and changed-contract
duplicate output, keeps a fresh ID and native lazy Adam state: no record until
its first gradient, then time 1. A same-name replacement is explicitly two
manifest entries (source dropped / target new); a name never implies inherited
weights or moments. Exact transfers without prior gradients remain lazy too.
Source optimizer records, even dropped records, are validated before filtering;
native reconstruction and all applied tensor payloads are checked byte-exact.
Changed/missing/extra names, shapes, dtypes, reused fresh IDs, or nonzero declared
zero outputs reject.

### Explicit shared-scorer continuation migration

`migrate_triplet_scorer --source IMMUTABLE_PRE_SCORER_BUNDLE --output NEW_ROOT/latest` is a different operation from v10 import: it continues the same triplet experiment rather than resetting clocks. It accepts only the exact pre-scorer whole-triplet config/manifest policy, verifies a flat checksummed closed bundle and valid optimizer identities/ranks/local times, and requires precisely the two scalar scorer tensors to be absent from the current architecture. Existing original tensors cannot be dropped, reshaped or silently reinitialized. New score weight/bias are F32 zeros with fresh IDs not present in the old model or optimizer. `shared_scorer_conversion.json` records source hashes and fresh IDs.

Normal release builds explicitly include Burn's existing ndarray backend for this one-time CPU operation. Schema inspection reuses `dre_encoder::parameter_shapes` and lazy parameter shapes from the real current architecture, not a second handwritten inventory or a GPU device. It avoids `collect()/val()` materialization of every old parameter merely for metadata; CPU constructor constants and checkpoint/optimizer payload handling still consume one-time host memory. Only the two new scalar-output payloads are synthesized as zero bytes.

Every original model tensor's bytes/ParamId survive; optimizer, resume, tokenizer and original transfer payloads are copied byte-for-byte. This preserves all u64 counters/seeds, RNG/loader state, elapsed/global/local clocks, shared2e-4 cosine schedule and the existing unfrozen encoder setting without a second model/optimizer identity. Only the config's learned-output policy and old tuple-ranking weight key change; the numeric weight survives as `candidate_score_loss_weight`. First native resume clears incomparable best/latest F1 because the migration intentionally does not claim current candidate-selection history. Subsequent current-policy saves/resumes preserve new best/latest scores.

`migrate_triplet_scorer --write-resume-options NEW_ROOT/latest --output-root NEW_ROOT --options NEW_OPTIONS.json` exports saved options with native Rust serde and changes only artifact location. Do not roundtrip `resume.json` or saved options through JavaScript Numbers. Outputs must be new; migration never changes a running service. Keep historical radius conversion: it changes only attention metadata/behavior and retains pre-scorer identity, so historical radius128 triplet bundles can explicitly convert radius first and scorer second. Native loading is now strict, including evidence/scorer outputs; the previous implicit missing-evidence initializer is removed.


The returned `TensorTransferManifest` is persisted as `tensor_transfer.json`
and included in the native bundle's checksummed files. Historical global
counters stay provenance; new experiment counters reset. Source text/tokenizer,
encoder, ontology and schema IDs are copied without reinterpretation.
The current native envelope is `dre-triplet-checkpoint-bundle-1`; historical
`dre-checkpoint-bundle-1` bundles are accepted only by the explicit v10 importer.
Native metadata records continuous feedback, not a top-k budget, noise schedule,
or nonexistent `train.precision` field.

Native triplet checkpoints written before the separate public-evidence output
can resume mid-training. Loading accepts either the complete current inventory
or exactly the missing pair `denoiser.evidence_output.{weight,bias}`; any other
missing/extra tensor, shape or dtype mismatch still rejects. The missing pair
starts deterministically at zero with fresh IDs and lazy Adam state; every
saved tensor/ID, existing Adam moment/local clock, loader state and global
training counter is retained. Subsequent saves contain both new tensors.
This is an intentional model update, not bit-exact continuation: document-local
geometry changes the old physical-axis features, and public evidence no longer
borrows a trained recurrent output. Previously learned recurrent weights are
retained rather than retroactively disentangled. Re-evaluate extraction and
calibration after resume; CPU compatibility tests do not establish GPU quality.

The original read-only live-header check on 2026-10-29 covered all 719 source
names/shapes/dtypes without extras or omissions at
`dgx-christos:/home/christos/dre-scratch/burn0221-run/runs/exp/v10-kron-hola-9450-20261028/latest/model.bpk`.
Header plus CBOR metadata SHA-256 was
`71ca54b6219a3c5dccf355c78d7531a677dc3645fbc5db2753e0ac8ddd06c75a`.
The current 628/91 disposition split reclassifies the old duplicate module as
dropped; it does not change that source header list. The separately read live
manifest reported step 9648, not an asserted atomic weight snapshot because
the writer was not paused. No live output, service or GPU was changed.
The ignored frozen-step-9646 CUDA gate additionally requires independent
encoder/initial-call parity, initial `advance`, a complete continuous-feedback
round and the next `advance`; writing that gate is not evidence it has run.

Train the replacement initially with a frozen encoder, full-domain gold likelihood, source-known EMPTY/unknown semantics and actual ten-round continuous feedback. Verify wrong-center recovery and cross-slot influence; unfreeze the encoder only after gradient/memory checks. Native validation is a referee, not training data. Substantial head retraining is necessary; frozen old-head measurements establish no numerical gain for this model.

Remove obsolete head/inventory/pair and remasking code/configs/tests/metrics, retaining provenance in jj history rather than dormant runtime branches. There is one signed-strength model: no scalar-offset arm, learned repeat-level ramp, or contextual-feedback switch remains.

## 8. Acceptance gates

1. **Raw source:** UTF-8/in-token boundaries and all equivalent encodings,
   repeated surfaces, coherent spans, immutable IDs/source, packed-document
   separation, schema domains, padding, empty/no-positive documents and
   multiple labels per pair. Unknown native pairs never become negatives.
2. **Weighted circuit:** independent FP64 mass/marginal/event/sampling/gradient
   enumeration; all-one/exact/impossible limits; factored token-byte parity.
   Use relation-only evidence on one slot and endpoint evidence on another.
   Assert unchanged **raw EMPTY mass** and the correct normalized formula,
   not false invariance of normalized P(EMPTY).
3. **Shared root:** zero-residual distribution/imported-gradient parity;
   K>1 fixtures with a strictly nonzero root gradient assertion, not only
   gradient presence. Slot permutation equivariance and document isolation.
4. **Learned use:** freeze trained neural features, intervene on another
   slot's evidence, report meaningful TV/KL/root-posterior change against
   zero-coupling control and source-rated quality/likelihood tradeoffs.
5. **Continuous feedback:** repeat agreement/reset/missing-center transitions,
   signed-strength gradients, exact previous weighted token/byte/relation
   expectations, zero-gate parity, raw token-boundary aliases,
   correlation-distinguishing chosen-tuple input and intermediate first-valid M16.
   Positive raw-mode proposals must match exhaustive raw-event oracles. Shared scorer
   tests cover changing choices, retained alternatives, EMPTY ties, legal runner-ups and conflicts.
   Demonstrate recovery from wrong centers without gold injection.
6. **Supervision:** actual `objective()` streamed-versus-retained gradient
   equivalence including auxiliaries; finite full-domain gradients for missed
   positives; exact partial-negative complements; explicit EMPTY weighting;
   no hidden positive drops; all unknowns marginalized.
7. **Numerical failure path:** `advance` on P(EMPTY) near1, tolerance-sized
   negative-NLL accounting and larger-error rejection; the real step9646
   checkpoint must call `advance`, not only an all-one first forward.
8. **Output:** final triplets derive entities beyond32, own-span grounding,
   deterministic exact dedup, matched duplicate feature contracts, calibrated
   decision thresholds with closure effects reported, no new pair phase.
9. **Production cost:** eight-document OOM then fresh-process four-document
   update/save/resume-next-update; synchronized cold/warm production-shape
   training/inference and memory, longer shapes and terminal stress.
10. **Quality:** frozen native54 and larger native validation, exact TP/FP/FN,
    rated/unrated output, endpoint/pair/tuple coverage, later rescues/losses,
    duplicate/repair effects and trained one-versus-ten-round comparisons.
    No quality conclusion from the historical provided/proposed gap.
11. **Cutover:** exact encoder/optimizer transfer manifest and native resume;
    no old input policy, remasking code/configs/tests/metrics, unused model
    branches or dead document links. Neutral described jj changes, no push.

## 9. What remains assumed

Trained extraction quality, production latency/peak memory, longer-shape fit and the rate of recovery from strong wrong centers remain **unmeasured**. Q256/Z16/M16 capacity and ten rounds are declared compute choices, not tuned quality optima. Positive support allows recovery but does not prove it occurs. The historical mathematical/frozen-head reports remain evidence only for their recorded formulas and weights. The integrator must report the new executed CPU/GPU gates, real-checkpoint failure diagnosis and exclusive-window update/save/resume result separately; no assumption waives an acceptance gate.

## 10. Fixed versus learned values

This is the disposition of the fixed-value audit for the **current**
continuous-evidence path, not a list of tunable legacy controls.
`R/` below means `crates/dre-relations/src/`.
Learned quantities must receive gradients through their consuming loss and
appear in training metrics; a registered tensor with a permanently zero
gradient is not a learned replacement.

### Learned values and initialization

| File | Learned value | Initialization / consuming signal |
|---|---|---|
| `R/triplet_head.rs` | Three `EvidenceStrength` family MLPs | `(H+8)→32→1`, SiLU; output weights/bias exactly zero give s=0. Weighted gold NLL trains signed trust from detached confidence features and attached slot hidden. |
| `R/triplet_head.rs` | Nine field gates plus contextual residuals | Global gates and context output start zero. The next-round NLL trains exact previous weighted marginal embedding input. |
| `R/triplet_head.rs` | `chosen_gate[1]` and chosen-tuple residual | Scalar starts1, contextual residual0, `tuple_output` weights/bias zero. The whole path starts zero without a dead zero×zero product; the next-round NLL trains it. |
| `R/triplet_head.rs` | `feedback_context_input/output` | `(H+40)→32→10`, SiLU, final output zero. Nine field-gate deltas and one chosen-gate delta; the denoiser soft-input path and its gates are unchanged. |
| `R/span_prior.rs`, `src/model.rs` | Four positive H2 prior strengths: subject/object × start/end | Fresh-model softplus strengths start0.1. Subject start/end keep imported strengths; object start/end are fresh parameters initialized from the corresponding imported value, not fresh0.1 over trained weights. Endpoint likelihood/coverage trains all four. |
| `R/triplet_head.rs` | Nonlinear chosen-tuple encoder and separate public-evidence transform | Existing span/tuple feature projections are trainable; zero `tuple_output` preserves closed-input parity. Independent zero-initialized `evidence_output` consumes public evidence loss without training the recurrent output directly. |
| `R/triplet_head.rs` | Shared-root contextual coupling and document prior | Distinct fixed latent codes with zero root-output/prior projections preserve initial imported distribution. NLL trains contextual coupling; test K>1 nonzero coupling gradients. |
| `R/duplicate_fact.rs` | Fresh unary/pair/output duplicate MLP | Grounded-span/weighted-relation/geometry features; unary64, pair128, zero output weights/bias give initial probability0.5. Source-known BCE trains it; no old detector final layers transfer. |

Neural-gate context retains its 40 metadata values: nine normalized repeat
counts, nine previous maxima, nine previous entropies, nine log-domain counts,
normalized round, chosen-event probability and previous root entropy/maximum.
Input feedback uses previous hidden state. Signed-strength networks use current
hidden and eight per-field metadata values described in §3; their repeat/round
inputs are raw counts, not a clipped level schedule. Confidence features are
detached; neither input uses gold outcomes as confidence context.
Round metrics report effective signed `feedback_strengths`, field/chosen gates
and H2 strengths, not obsolete levels or offsets.

### Metric semantics

The nine-field order is R, SS_token, SE_token, OS_token, OE_token, SS_byte,
SE_byte, OS_byte, OE_byte. Per-round records include `joint_nll`,
`known_targets`, `invalid_draws`, `total_draws`, `coverage_loss`,
`candidate_score_loss`, `negative_tuple_complement_loss`, `same_entity_loss`,
`duplicate_loss`, `evidence_loss`, `executed_query_rows`,
`feedback_strengths[9]`, `feedback_field_gates[9]`,
scalar `feedback_chosen_gate` and `draw_probability_roundoff_clamps`.
Signed strength and effective gate summaries use actual executed query-row
weights across physical microbatches, not an unweighted mean of differently
sized microbatch means.

`feedback_strengths` records the actual applied signed strength, including
zero for absent centers and exact supplied fields. Byte strengths are shared
across the field's legal values; there is no token-dependent base correction.
The packed per-round metric width is 31 after removing nine level summaries.

Step records expose global `feedback_field_gates[9]`,
`feedback_chosen_gate[1]` and `h2_endpoint_prior_strengths[4]` in SS/SE/OS/OE
order. These parameters differ from applied contextual gate/strength means;
MLP weights remain ordinary model parameters rather than individual metrics.
`seconds` is read after `finish_optimizer` synchronization.
`cuda_memory.{committed,peak_committed,reserved,peak_reserved}_bytes` comes
from atomic allocator counters without an additional GPU barrier; host RSS
is reported separately. These runtime allocation/high-water counters are
not physical-device residency measurements or, by themselves, proof of a
per-step peak reset. No current-head GPU peak is asserted before a real run.


### Fixed values with a reason

| File | Value / policy retained | Reason it is fixed rather than learned |
|---|---|---|
| `R/triplet_head.rs::query_count` | `next_power_of_two(max(256,ceil(T/2)))` | Source-derived compute/capacity contract; gold overflow is explicit. |
| `R/triplet_head.rs` | Ten rounds, M16 draws, Z16 document states; default K64 | Execution budget and latent capacity, not differentiable value scales. |
| `R/triplet_head.rs` | Nine fields; raw consecutive repeat counts | Coordinate/state representation and detached confidence features, not a learned or fixed repeat-level ramp. |
| `R/triplet_head.rs` | Default H512, eight heads ×64, graph width512, slot chunks64 | Model dimensions and execution tiling; imported shapes/config identify them. |
| `R/triplet_head.rs` | Byte owner blocks64; rows `clamp(262144/byte_classes,1,4096)` | Execution-memory target1MiB per FP32table, not a hard domain cap. A single legal row larger than262,144classes exceeds the target without truncation; total peak remains separate. |
| `R/triplet_head.rs` | Strength family hidden width32, eight metadata inputs, one output; gate context width32, metadata40, output10 | Small explicit MLP budgets and feature schemas, not a second model arm. |
| `R/triplet_head.rs` | Positive cap9 nats, negative cap3 nats; `s=6*softsign(z-1)+3` | Fixed bounds provide positive support and exact zero initialization. Favour a stable draw by at most exp(9); pushing away is exploration, not exclusion, retaining exp(-3) relative weight. The shifted map avoids a slope jump at zero. |
| `R/triplet_head.rs` | Gate-context round normalization and repeat saturation3 | Retained neural soft-input feature normalization only; strength networks receive uncapped repeat/round counts. |
| `R/triplet_head.rs` | Latent code `one_hot(z)*(1+z/Z)` | Fixed distinct symmetry-breaking inputs; the consuming projection is learned. |
| `R/triplet_head.rs`, `R/pointer.rs` | Raw geometry/normalized positions; embedding initialization std0.02 where retained | Features and initialization conventions, not frozen decision scales; learned projections/embeddings consume them. |
| `R/triplet_head.rs`, `R/joint_circuit.rs` | Exact posterior sampling temperature1, stratified shift m/M | Preserve the trained normalized posterior. NLL cannot identify a separate sampling temperature. |
| `R/triplet_head.rs`, `R/terminal_decode.rs`, `src/extract.rs` | Intermediate first-valid M16 feedback; all-round retained alternatives; exact positive raw mode proposal; final shared-score constraint selection | No probability-branch final decision or legacy switch. Candidate-level exactness depends on available support and reported solver budget. |
| `R/joint_circuit.rs` | `EVENT_NLL_ROUNDOFF_TOLERANCE=1e-5` | Only tolerance-sized negative NLLs may map to probability1; count corrections and reject larger errors. This is numerical error handling, not fitted confidence. |
| `R/joint_circuit.rs` | Residual uniforms clipped to `[0,1-f32::EPSILON]` | Keeps inverse-CDF sampling inside its finite-precision domain. |
| `R/joint_circuit.rs`, `R/circuit_leaf.rs` | Five circuit fields; gate grouping width2; impossible values `-infinity`; 0/1 validity masks | Circuit factorization, parameter layout and exact domain semantics, not tunable extraction thresholds. Existing numerical-reference tolerances are unchanged. |
| `R/span_prior.rs`, `dre-attention` | Prior max width28, scorer1024, width embedding32, span chunks4096, fixed attention radius24, feedforward1024 | Prior geometry is retained except the explicit shared radius24 policy (at most49 local keys); width clamping is not an endpoint-admission limit. Radius128 is historical, not a runtime option. |
| `src/train/production_triplet.rs` | Match once at round0; matching/event chunks64 | Stable episode target assignment and execution memory, not a learned output decision. |
| `src/train/production_triplet.rs` | First gold label for training relation corruption | Defined corruption target in matched training slots only; no inference gold injection. |
| `src/train/production_triplet.rs` | Alternate half-document gold mode; full-mask probability0.25; otherwise `(u-.25)/.75` | Training noise distribution and replay protocol, not differentiable model parameters. |
| `src/train/production_triplet.rs` | Equal round weights1/10; positive NLL and negative-complement coefficient1 | Defines the objective and workload; minimizing the same loss over its weights would collapse them to zero. |
| `src/config.rs::TrainConfig` | `empty_loss_weight=1`, pointer weight1; evidence/coverage/candidate-score/alias/duplicate weights0.1 | Explicit objective tradeoffs. Do not learn same-loss multipliers that can mute supervision. |
| `src/train/production_triplet.rs` | Relative scorer: `mean_gold softplus(ownEMPTY-logmeanexp(gold_alias)) + mean_known_false softplus(false-ownEMPTY)`; positive circuit NLL divided by `max(1,G)`, conditional EMPTY circuit NLL by supervised spare count U | Separate scorer-group and circuit-event denominators. No absolute scorer EMPTY labels; omit conditional circuit EMPTY when U=0 and retain circuit EMPTY learning when G=0. |
| `src/train/production_triplet.rs::tuple_complement_nll` | Numerical split at `ln(2)`; factors2 and1 in `tanh(x/2)` / `2t/(1+t)` | Derived stable identity for `1-exp(-x)`, not an extraction threshold or learned scale. Use `-log1p(-exp(-x))` on the large-x branch and mask inactive branches; no epsilon floor changes the complement objective. |
| `src/train/production_triplet.rs` | Exhaustive EMPTY semantics for `redocred`; unknowns marginalized elsewhere | Annotation semantics; a source rating is not a learnable truth label. |
| `src/config.rs::OptimizerConfig` | LR2e-4, warmup100, final fraction0.1, Adam betas0.9/0.999, epsilon1e-8, weight decay0.05, clip1 | Optimizer protocol. Explicit smoke options override warmup to212; these are recorded run settings, not value-scaling components of the posterior. |
| `src/config.rs` | Lngram table LR multiplier5, table weight decay0 | Retained optimizer/reference rule, not a triplet inference scale. |
| `src/config.rs`, `src/train/production_triplet.rs` | Sampling seed3 by default; smoke loader seed20261015; dedicated corruption channel | Replay identity; seeds/stream keys cannot be learned from NLL. |
| `src/extract/terminal.rs`, `src/extract.rs` | Shared MLP score selects compatible alternatives, including duplicates; EMPTY then raw key/query breaks ties | Probability and uncalibrated energy are separate. Source-grounded representatives cannot invent spans/labels. |
| `R/same_entity.rs`, `src/extract/terminal.rs` | Link/duplicate probability threshold0.5 | BCE-calibrated binary decisions. Connected-component closure lowers the effective pairwise threshold; report transitive merges. |
| `src/extract.rs` | Terminal duplicate pair tiles256; source-grounded evidence/output validity | Execution memory and public-output legality, not admission confidence. |
| `src/config.rs::GuidanceConfig`, `src/extract.rs` | Component slots10; assignments65,536 per component/document | Solver work budget. Approximate/fallback status and dropped facts are reported. |
| `src/bin/triplet_influence.rs`, `R/triplet_influence.rs` | Influence floor at least1e-5; explicit positive `--strength-nats` | Predeclared evaluation settings above numerical noise, not model parameters. A fixed intervention remains meaningful when learned feedback starts at zero or becomes negative; the command reports both strengths separately. |
| `src/eval/boundaries.rs`, `src/eval/final_test.rs` | Relaxed-IoU0.5, bootstrap confidence0.95, configured sample counts/seeds/deadlines | Evaluation definitions; they must not be fitted to the referee outcomes. Strict raw-span scoring remains separate. |
| `scripts/triplet-smoke-options.json` | 50steps, maximum4documents, checkpoint every1step, proposed-only validation every24steps; allocator80GB/reserve27GB | Execution/recovery protocol, not a measured fit or quality optimum. Actual padded shapes must be logged. |

Removed audit items have **no learned or scheduled replacement**: epsilon0.05,
the p/max exponent, top-eight aggregate temperature, SLERP caps and numerical
branches, retained-list confidence, remask energy, exploration0.1, warmup100,
cosine counts, DP, rotated comparison masks, remask-rank weight and branch
tie threshold. Signed evidence strengths replace the old strength/level
mechanism; remasking itself is deleted.

## 11. Learned-component return versus cost

The comparisons below are **analytical engineering choices**, not trained
quality or GPU latency measurements. All gains are assumptions unless tied
to an explicit correctness constraint. Shape is B4/T512/Q256/H512/R942,
ten rounds; one multiply-accumulate is one MAC, excluding nonlinearities,
backward, source encoding, sampling, transfers and optimizer work. Common
work cancels only within a row's alternatives, not across components.

| Component | Real candidates | Choice, expected return and analytical cost |
|---|---|---|
| Evidence strengths | Three small family MLPs; all-slot neural attention | Choose three `(H+8)→32→1` SiLU networks, zero output layers and fixed smooth (-3,9) map. Confidence-dependent signed evidence can reverse an unreliable draw without excluding it. At B8/T768/Q512/H512: 50,115 parameters, 423,886,848 GEMM FLOPs per round; see accounting below. Attention adds Q² work and a new communication contract without evidence of return. Quality return is unmeasured. |
| Neural field/chosen gates | Retained scalar gates with context32; H-wide vector gates | Keep existing gate inputs/semantics. Removing obsolete strength outputs changes the context output from19 to10, evaluated once for neural input; no scalar comparison arm survives. Vector gates have no measured justification. |
| H2 strengths | Two shared start/end scalars; four independent endpoint scalars; per-slot512→32→4strength network | Choose four positive scalars: only two extra scalar parameters, initialized from corresponding imported strengths. A contextual network adds about169.08M MAC/ten rounds before common endpoint-prior work; no evidence justifies it. The four roles have different boundary statistics, an **assumed** reason to avoid sharing. |
| Duplicate detector | Fresh old7439→512→512→1pair MLP; selected cached2478→64unary plus197→128→1pair MLP; richer unary128/pair256 | Choose unary64/pair128, six fresh tensors,184,129parameters and zero output init. Symmetric pair features are192unary values plus5geometry values. At130,560within-document pairs/round, estimates are34.71G MAC/ten rounds selected,5.316T old,133.60G richer. Cached unary work is included; source/model work is not. The selected nonlinear capacity is **assumed** sufficient; richer quality is unmeasured. Tile pairs instead of allocating dense all-pair features. |
| Chosen-tuple encoding | Linear/additive field sum; retained nonlinear whole-tuple MLP; tuple attention | Retain the nonlinear MLP: additive marginal sums provably cannot distinguish tuples with the same field marginals, while the chosen tuple carries correlation. The512-wide `(5H+8)→H→H` path is about16.15G MAC/ten rounds with one tuple/slot, excluding span encoding. Tuple attention adds machinery without measured return and is not needed to preserve whole-tuple identity. Zero output gives imported input parity. |
| Document coupling | Independent slots/no coupling; shared Z16root; Q-long chain or slot attention | Keep the previously approved exact shared root, not an architecture rewrite. Independent slots fail the required cross-slot distribution; a Q-long chain changes order/depth, and neural slot attention is not equivalent to exact document coupling. Root message reduction is O(BQZK), but its retained1040→512→64neural context runs for each Z and costs about92.61G MAC/ten rounds: do not mislabel it as just5.79G by omitting Z16. A narrower32hidden root would be about5.79G but has unmeasured capacity/quality and is outside this repair. Existing correctness motivates retention, not a proved speed optimum. |

### Signed-strength round cost

Analytical forward cost at **B8/T768/Q512, H512, K64, Z16**, counting a MAC
as two FLOPs: `2*4096*(3*512*32 + 9*8*32 + 9*32)` =
**423,886,848 GEMM FLOPs**, plus fewer than 8 million scalar operations.
The split hidden projection avoids redundant per-endpoint H-wide work.
The unchanged neural-gate path now costs 147,324,928 GEMM FLOPs; the former
two context evaluations cost 299,368,448, so the net replacement adds
**271,843,328 GEMM FLOPs/round**, not two full strength evaluations.

New parameters occupy **200,460 FP32 bytes**. Confidence/enabling uploads total
**1,179,648 bytes/round** (seven host features plus enable per field); cardinality
already exists on device. Three hidden projections read **25,165,824 bytes**.
Explicit family-base buffers total 1,572,864 bytes and each complete
field-hidden stage 4,718,592 bytes. An analytical allowance of **32 MiB** for
new forward intermediates and **192 MiB** of traffic covers the unfused
source-level graph; these are estimates, not allocator/DRAM measurements.
Existing slot hidden, circuit evidence tables and backend workspace are excluded.
The graph has **9 GEMMs**, plus at most **55 pointwise/copy launch groups**
and six small host uploads in an unfused lowering; fusion can reduce that
number. This is a source-level analytical launch bound, **not a measured GPU
kernel count**; views/allocator operations are backend-dependent.

For scale, just the current circuit group/root projections cost
**13,153,337,344 FLOPs/round**, before leaf reductions, weighted events,
marginals or sampling. The net added GEMM work is **2.07% of that lower bound**
(the strength network alone is3.22%). A single FP32 `[BQ,K,R+4*(T+1)]`
leaf plane is **4,213,178,368 bytes**, versus the32MiB intermediate allowance
(0.80%). Thus this is negligible next to the full circuit's compute/storage,
not a throughput measurement or evidence of production fit.
Quality, seconds/update and allocator peaks still require real training and
native evaluation; no GPU performance or quality gain is claimed here.

## 12. Exercised continuous-evidence CPU acceptance

Historical pre-signed-strength acceptance: the integrated CUDA-feature library and binary test targets built successfully
with `CARGO_TARGET_DIR=/home/heefoo/build-targets/diffusion-relation-extractor`.
Execution used `BURN_DEVICE=ndarray`, serialized tests and tiny source/model
fixtures only: **80 distinct CPU tests passed, zero failed; four CUDA gates
were ignored**. No GPU, full-model CPU run or full test suite was used.

| Focused selection | Passed | Ignored |
|---|---:|---:|
| `triplet_head::tests` | 18 | 0 |
| `shared_root_tests` | 10 | 3 |
| `triplet::tests` | 7 | 0 |
| `duplicate_fact::tests` | 6 | 0 |
| Actual production triplet objective | 11 | 0 |
| Extraction/terminal behavior | 13 | 0 |
| Tensor import/optimizer migration | 7 | 0 |
| Configuration conversion and independent imported-prefix arithmetic | 2 | 1 |
| Durable allocation split and fresh-process supervisor replay | 3 | 0 |
| Retained binary-loss and plan-padding checks | 3 | 0 |

These checks exercise actual `advance` near an FP64-implied
`P(EMPTY)=1-1e-8`, real Bool(U8) host data (including proof that the former
strict bool decoder fails), an incoherent first stratum followed by a valid
EMPTY choice, all-one endpoint/byte likelihoods after EMPTY, boundary aliases,
the then-current repeat/strength/gate behavior, conditioned interventions through
weights/marginals/draws, and gold-supervised correction of wrong positive centers.
The actual production rollout matches its retained full-objective/source-gradient
reference and trains four source-prior strengths with a frozen encoder. K>1
root gradients have nonzero magnitude; mixed-slot FP64 enumeration covers
positive-only endpoint evidence and unchanged raw EMPTY branch mass.

The tiny CPU trained-root intervention measured cross-slot TV about0.364825,
with zero-coupling TV0. This is a toy correctness/learned-use check, **not**
evidence of trained production quality or real-checkpoint influence. Real CUDA
training/recovery, checkpoint save/native resume, throughput and peak memory
remain the exclusive GPU-window gates above. These historical counts do not
certify the replacement signed-strength tests.


### Signed-strength replacement acceptance

**19 distinct targeted CPU tests passed, zero failed.** Execution used
`BURN_DEVICE=ndarray`, serialized tiny head/circuit fixtures and the shared
Cargo target directory. The `signed_strength`
selection covers exact zero initialization, partition/marginal/event parity
(FP32 tolerance2e-6), identical keyed draws, the smooth map and derivative,
nonzero first-update output-weight gradients, finite near-bound gold gradients,
repeat/confidence interventions through actual head weights→marginals→draws,
and recovery from a negative strength using the real gold likelihood.
The mixed-slot FP64 oracle exercises the exact -3/+9 limiting weights
(mass/log-loss/marginal tolerance3e-5), raw EMPTY mass, shared-root cavities
and conditioned sampler identity. Legal values retain positive weight.

The focused regression selection also covers neural gate parity/gradients,
supplied exact fields, raw-boundary equivalent encodings, nonzero byte-factor
FP64 decomposition, EMPTY-only relation centering, physical permutation,
the signed fused-byte contraction reference, packed metric readbacks,
ten-round document loss against FP64, the38-fresh-tensor manifest and
phase-metric serialization. No GPU, full-model CPU run or full suite is used.

### Public evidence separation and document geometry acceptance

Three new NdArray regressions were first run against the original `19cdc0dc`
head arithmetic and failed: `evidence_only_loss_does_not_train_recurrent_tuple_projection_cpu`,
`evidence_only_update_preserves_closed_recurrent_input_cpu`, and
`document_local_span_and_tuple_values_and_gradients_ignore_padding_and_packing_cpu`.
The first found a recurrent-output gradient from evidence-only cross-entropy;
the second observed hidden values `0.33712426` versus `0.33287007` after that
update; the third observed span values `0.4806727` versus `0.5960064` when
physical padding changed.

After the repair, **77 distinct targeted CPU tests passed, zero failed**:

| Binary/package | Selector | Passed |
|---|---|---:|
| `dre-relations` | `triplet_head::tests::`, skipping `cuda_admission_body_cpu` | 39 |
| `dre-relations` | `span_prior::tests::` | 5 |
| root library | `train::production_loop::source_training::triplet::tests::` | 19 |
| root library | `train::triplet_import::tests::` | 7 |
| root library | `train::triplet_conversion::tests::` | 2 |
| root library | `train::checkpoint_bundle::triplet_identity_tests::` | 4 |
| root library | `train::production_checkpoint::tests::` | 1 |

All selections ran serialized (`--test-threads=1`), using explicit
`Device::ndarray()` fixtures. The conversion selector left its real-checkpoint
CUDA test ignored, and the head selector excluded its two LLVM custom-kernel
admission tests. An initial, incorrect root selector
`train::production_triplet::tests::` selected zero tests and is not counted.
The successful production selector includes streaming-versus-retained rollout
objective/source/parameter-gradient equality; head tests include actual
`advance`. The new geometry test uses nonzero span/tuple/output weights,
compares standalone, T256-padded and second-packed-document values and
adjoints, and exercises both direct pooling and H2 spans plus NONE/EMPTY.
The H2 regression separately checks interval logits, wide span representations
and source/projection gradients across those layouts.

The historical native-weight upgrade test previously checked a missing evidence-output pair. That implicit upgrade is no longer current behavior: native loads reject missing outputs, and the explicit scorer migration acceptance tests check complete old tensor bytes/IDs, exact optimizer/resume payload preservation, full-width u64 RNG/loader clocks, unfrozen encoder retention, fresh zero scorer identities and failure/one-way behavior. These new acceptance tests are prepared, not reported as executed here. The current v10 fresh import count is42, superseding historical40/38-tensor measurements. Tiny CPU tests cannot establish real-checkpoint CUDA resume, throughput, extraction quality or calibration equivalence.
