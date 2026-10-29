# Production triplet diffusion: implementation design and frozen continuation experiment

## Decision

Replace the production extraction head with **whole-triplet diffusion**, keeping the encoder. Every slot predicts a complete `(subject raw span, relation, object raw span)` or EMPTY and is revisable throughout a ten-round episode. Every round retains complete top-k tuple candidates with probabilities; those candidates become next-round neural input **and soft evidence in the same Codpula circuit**. Extend that circuit with one shared document latent to couple slots without imposing an arbitrary slot-neighbour chain. Entities, aliases and duplicate representatives are derived from final triplets.

There is **no pre-decision mention top-K, entity bank, 32-entity cap, all-ordered-pair expansion, or separate relation-only phase**. Top-k is bounded feedback, not a restricted output vocabulary. Missing gold values must retain finite likelihood and a route to re-enter later rounds.

This is a design for the replacement production head, not a claim that it has been trained or implemented. The frozen experiment changes the old stop decision only: no new proposal feedback, circuit coupling or training. Its gains cannot be attributed to the proposed head.

## 1. Evidence, provenance and measurement semantics

The baseline source is `5a30a23b781812367a0455308e1bed3064832029`. The earlier `~/.cache/dre-late-candidates/docs/late_candidate_design.md` was read for its stopping-path analysis; its provisional-bank recommendation is superseded. The current form-bank decision removes every source query of a document from the active set; pair refinement subsequently has fixed endpoints. Continuing a source query currently advances the round embedding but **does not feed its deferred sampled endpoints/relation into the next call** (`diffusion_scheduler.rs:92-127,338-348` in the baseline). Thus this experiment tests whether later calls with the present weights and state transition help; it does not test trained triplet recurrence.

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

**Recommendation from the measurement:** do not deploy forced continuation as the correction. Present weights produce some extra raw endpoints/tuples, but no end-to-end recall/F1 gain and no durable recurrence. Proceed with the requested production triplet-denoiser replacement and retraining: full-domain gold likelihood every round under its own soft feedback, whole-tuple candidate input, shared-root coupling and remasking directly address what the intervention does not change. The numerical quality gain of that replacement is **unmeasured**; neither +25 raw mentions nor the historical provided-entity gap is a predicted TP gain.

Raw artifacts:

- `benchmarks/triplet_forced_span_native54.json`, SHA-256 `2462260ea87687b6d8af9eed6ccd1c4b5728f188043d0b6b671e2a651fe7e1e9`;
- `benchmarks/triplet_source_shape_b4_t512_q256.json`, SHA-256 `82434d7f30716be308b1785c5b0c1020c29048e98115aad827a08e1520c2ec79`;
- `benchmarks/triplet_shared_root_fp64.json`, SHA-256 `31877d87f166fcbf6519b51bc7e00a9d36b3c1427d07c4b7226f174d95e5d68b`.

Native-only record identity: `efe25b6f76f41ab3b696ecf4b56e6ba970bf87433524b2d7e4993168c14274c8`. Reports contain every document's counts, each actual source call's timing/memory and final bank results. **The GPU is released**: processes exited, nvidia-smi showed no compute process afterward, and the live unit remained inactive. No service was started/stopped/edited and no live output was written.

## 2. Current production state and one round

### Concrete state

```rust
enum TripletValue {
    Empty,
    Fact { subject: RawSpan, relation: RelationId, object: RawSpan },
}
struct TripletFeedback {
    // Exact tuple identities, not independent field top-k lists.
    coordinates: IntTensor4,    // [B,Q,k,9]: R + 4 tokens + 4 in-token offsets
    probability: FloatTensor3, // unrenormalized joint tuple marginal, [B,Q,k]
    weight: FloatTensor3,      // normalized retained mass, [B,Q,k]
    valid: BoolTensor3,
    entropy: FloatTensor2,
    retained_mass: FloatTensor2,
}
struct TripletState {
    chosen: TripletAssignments, // provisional complete tuple per slot
    hard_visible: BoolTensor2, // provisional input view, never immutable evidence
    feedback: TripletFeedback,
    round: usize,
}
```

Keep document-local raw-byte identity and canonical token/byte addressing together. Source bytes, token IDs, schema, supplied observations and document boundaries are immutable. Padding has no likelihood, candidate, loss, document latent, or RNG identity. Model predictions are never written into supplied evidence.

Initial declared production choices: **Q256, k8, M16 batched joint samples per round, local circuit K64, shared document states Z16, ten rounds**, H512/R942. Z16 is an assumption to test, not a truth about extraction. Q256 applies through T512; for longer documents declare `next_power_of_two(max(256,ceil(T/2)))` and reduce physical batch size to the row/token/slot budget. Record gold-triplet capacity overflow and fail the acceptance gate rather than silently dropping positives. Multiple labels on one ordered pair consume distinct triplet slots. Never choose inference capacity using gold.

### Full round, with no shortlist

1. Encode the document once and cache source features. Each slot receives its query identity/round, provisional hard tuple or MASK, and the complete weighted tuple feedback. Use current document-local source reads and graph mixer to share contextual information across slots.
2. Score relation labels over the schema and four endpoint tokens over the **whole source**, plus conditional legal in-token byte offsets. Reuse current pointer/byte heads, span encoders and the five-field Codpula. Mention scoring, if retained, supplies all-source priors and an auxiliary loss—not decoded mention admission.
3. Build strictly positive soft per-value likelihoods from the previous complete tuples and apply `CircuitCall::weighted`; retain unweighted local normalizers. The shared document root connects all slot factors. Compute normalized evidence mass, field/tuple readouts and gold-event likelihood using that weighted circuit.
4. Draw M=16 **joint document assignments**: first shared document Z, then each slot's local latent/path and fields conditional on Z and soft evidence. Reuse the batched stratified sampling machinery, with `frac(u+m/M)` from indexed round variates. One draw's document Z is shared by its slots; independently calling the old slot sampler would not implement the new joint distribution. Batch M and share local tables/transitions; do not loop through full marginal recomputation M times.
5. Produce legal source-grounded tuples with exact offsets. Deduplicate exact tuple values per slot, score their **complete event probabilities** under the current weighted circuit, and retain top k by those probabilities. Sampling frequency, candidate rank and k-best latent paths are not tuple probabilities. Fewer than k distinct legal samples is valid; mask unused records. Invalid/incoherent draws are counted and discarded, never replaced by a fabricated fact. The full-domain circuit remains available next round even if its sampled feedback list missed every gold value.
   This is top-k **among M exact joint draws**, not a claim to enumerate the globally most probable k raw triplets. Retained mass is the sum of their exact disjoint tuple-event probabilities. For confidence, label normalized retained-list entropy separately from full-distribution uncertainty; use exact field entropies and, if useful, `-mean(log P(tuple_sample))` over all M draws as a finite-sample tuple-entropy estimate. Do not call entropy of the eight retained candidates the entropy of the full source-triplet distribution. Keep invalid draws in the expanded-domain uncertainty accounting even though they cannot be emitted.
6. Keep latest feedback only, choose the next whole-slot remask set, and repeat. Finalize after round ten; no form-bank/commit action retires slots. All Q slots still provide circuit/neural context even when their hard input is unmasked.

The tuple candidate list approximates feedback representation, **not the circuit support or gold likelihood**. There is no gold injection into inference, no previous-candidate legality mask, and no earlier entity inventory. Define **EMPTY as the union event R=NO_RELATION with all endpoint/byte fields marginalized**, so the existing relation vocabulary transfers unchanged. Every such draw maps to one canonical Empty record; its score is P(R=NO_RELATION), not one arbitrarily chosen endpoint assignment. Empty contributes only relation evidence; endpoint feedback is computed from positive tuples, or all-one if there are none. Train empty targets on R only. A positive relation with an incoherent/NONE endpoint is an invalid proposal, not a positive fact and not a fabricated Empty target. Report that probability/miss separately.

## 3. One Codpula with soft evidence and permutation-equivariant coupling

### Narrow v9 port, not a branch merge

Port only the named components from historical `state-circuit-v9` (`e2859d4f`, based on old v9), onto the v10 line: **`CircuitCall::weighted` with its FP64 tests and exact batched stratified joint-triplet sampler**. The accepted narrow commit is `4b976f78234fa7376cabf1ebe050906feb4de521`, direct parent `5a30a23b`. Do not merge the branch, port its separate state circuit, tuple-attention module or repeat-count rule, or retain two Codpula implementations.

Its API accepts log likelihood tensors per value and forms

`P_L(x | E) = P(x | E) * product_f L_f(x_f) / Z_L(E)`.

Add log L to leaf potentials, preserve the **unweighted normalizer**, and recompute evidence/conditional normalization. Renormalizing a weighted leaf as if it were the original emission would erase soft-evidence information. Evidence weights survive gradient-mask reconstruction, views, detach and row concatenation. v10 has a Tensor leaf mass rather than the branch's LogValue; adapt to that representation and use its existing compensated/fused log arithmetic rather than replacing the whole circuit. The port's existing joint-circuit CPU suite ran **32 passed, 0 failed, 1 GPU test ignored**; four weighted tests cover FP64 mass/marginals/events/draws/gradients, all-one/exact/impossible limits and all-one parity with current model/input gradients. These are port tests, not tests of the as-yet-unimplemented shared root.

### How complete top-k candidates become soft evidence

For each field value, accumulate probability mass from the **whole tuple** posterior list, but never set unlisted legal values to zero. One explicit bounded choice is

`L_f(v) = epsilon + (1-epsilon) * min(1, p_retained,f(v) / max(p_retained,f))`, with epsilon=0.05 initially.

Handle a zero retained list as all-one evidence. Domain-illegal values remain illegal; positive floors apply only inside the legal domain. Duplicate tuple records are merged before accumulating mass. EMPTY uses its explicit event representation rather than four invented endpoint offsets. Store the original tuple correlations separately: per-value likelihood factors alone cannot distinguish two tuple distributions with the same field marginals.

Therefore the **neural input** also uses a nonlinear tuple encoder of subject-span representation, relation embedding, object-span representation, geometry and slot/source context before probability-weighted aggregation. An additive `e(s)+e(r)+e(o)` average is not sufficient. Adapt normalized top-k/retained-mass and learned entropy-confidence ideas from delta-block-lm `crates/experiment/src/soft.rs:15-48,70-162,183-248,418-501` (read-only). DRE currently has pointer/annotation soft state and Boundary top-eight machinery, not a complete-tuple recurrent top-k implementation; that missing mechanism must be implemented rather than claimed to exist.

Blend the old/input mask direction and candidate direction using **SLERP**, as requested (arXiv [2608.06529](https://arxiv.org/abs/2608.06529)), with learned entropy/retained-mass confidence. Separate norm from direction; stable near-parallel, zero-vector and antipodal handling must be explicit and tested. For nearly equal directions use the analytic small-angle limit; for a zero norm use the nonzero direction/mask convention; for antipodal vectors use a deterministic orthogonal direction derived from tuple/slot identity, not NaNs or an unreported linear fallback. Remasking removes the hard tuple view and lowers the candidate confidence cap; it does not delete stored soft candidates. No quality gain from SLERP is measured here.

Current-round tuple probabilities/entropy are detached when saved between rounds, following delta's actual soft-state behavior. Rebuild current-round embedding/confidence transforms after restoring detached feedback. The new input path is zero-residual initialized for checkpoint compatibility, not left a no-op in the completed model.

### Shared document root instead of a 1,280-position chain

Current DRE `[B,Q,...]` five-field circuits are probabilistically independent between slots, despite graph-conditioned hidden states. A chain over Q×5 fields would introduce arbitrary neighbour bias and roughly 256 times the sequential message depth of a five-field call. A generic associative scan is possible mathematically, but composing dense K64 transfer matrices changes vector-message work O(K²) to matrix-composition work O(K³), adds many temporary matrices and needs a new measured kernel; it is not a free parallelization. Do not choose that chain without evidence it is worth its order and latency cost.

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

The narrow weighted/sampler port concerns R and four token coordinates. A full raw-span design must not pretend that token-joint draws plus byte argmax are exact draws of complete raw tuples. Retain current legal UTF-8 conditional byte heads. Either sample bytes conditionally after token draws, or absorb sparse byte-feedback effects into token leaves:

`L_eff,f(t) = sum_b P_f(b|t) L_f(t,b)`.

Draw token fields from the weighted circuit using L_eff, then bytes from `P(b|t)*L(t,b)/L_eff(t)`. When unlisted byte values have baseline likelihood one, only feedback-mentioned tokens/offsets need the correction; compute them in bounded tiles using the existing conditional byte head. Keep the unweighted byte normalizer. This gives exact token/byte weighting without allocating `[B,Q,T,byte_classes,K]`. The implementation gate must compare this factored calculation to FP64 enumeration.

Start≤end/coherent nonempty spans are still checked in raw source coordinates; the existing proposal domain may put mass on incoherent assignments. Such assignments receive no positive output and their mass is reported. Do not silently assert exact normalization over only legal subject-span×relation×object-span tuples unless that legality factor and its partition have actually been implemented. Positive gold raw tuples have finite weighted likelihood independent of top-k membership.

## 4. Supervision, remasking and gradient contract

### Matching and objectives

Targets are source-known **gold triplets**, preserving multiple labels on one pair and annotated exact mention alternatives. Reuse the Hungarian solver, source-known masking, pointer/byte targets and `JointGoldEvents`, but replace old sum-of-marginal matching cost with detached complete-event/byte cost. Establish one assignment from the initial round and keep it through that episode. Final evaluation is set/permutation invariant. This is a matching surrogate, not an exact sum over all set permutations.

At every round train the circuit on gold under the soft evidence generated from **its own wrong previous draws**. Gold enters loss construction only, never feedback, masks, candidate selection or neural features. No training-only gold candidate injection is necessary because soft weights preserve full support. The loss is a document-normalized weighted combination of:

1. **Joint document event NLL** from the shared-root weighted Codpula, with matched tuple/alias events and full evidence denominator. Do not replace it with independent field marginal CEs.
2. **Exact conditional byte/span loss**, with complete coherent alias alternatives and no duplicated raw events. Keep a full-domain likelihood path even when a gold endpoint never appears in feedback.
3. **EMPTY/existence supervision** on unmatched slots only where the source annotation semantics establish a negative. Unknown/unannotated partial-source pairs/spans remain unknown, including inside joint event construction. Exhaustive positive/empty targets and unknown unconstrained slots are different cases.
4. **All-source span and tuple-score coverage/ranking auxiliaries** before discrete top-k. Mention scoring is allowed as an auxiliary/prior, not admission. Fact representations may score existence **inside** the current tuple model, not become a later fixed-pair phase.
5. **SameEntity/Duplicate auxiliary supervision** for final tuple endpoint aliases/representatives, using the existing source-known masks. They cannot select a bank before tuple decisions or create labels for unknown pairs.
6. **Remask-energy ranking** from actually evaluated equal-work branches, described below.

Average the ten actual round losses with fixed weights (initially 1/10 each), and normalize by known documents/targets, not emitted/surviving rows. No missing-bank gold is removed from denominators, and no shorter stopped trajectory can reduce the number of supervised tuple rounds. Remove the old quality-minus-compute form-bank/commit policy. A5 currently dispatches to mentions-first (`production_query.rs:325-326`), whose source learned-head objective returns after Boundary loss (`production_learned_heads.rs:179-189`): changing the inference loop alone does not train this head.

**No gradient is assumed through** top-k IDs, exact draws, Hungarian assignment, remask set sampling, output deduplication or entity grouping. Full-domain event NLL supplies gradients to scores **before** selection even for absent candidates. Gathered current-round scores remain differentiable; that is not a straight-through estimator for index membership. Persistent feedback is detached between rounds; current-round tuple encoders, likelihood/confidence transforms and circuit parameters train through their actual attached uses. Do not claim unrolled gradients through old detached probability records.

### Whole-slot learned remasking

Use ten actual rounds initially, without learned early termination. At input round r=0..9, hard-remask exactly `ceil(Q*cos(pi*r/20))` slots; at Q256 the counts are **256,253,244,229,208,182,151,117,80,41**. A remask clears the provisional hard subject/relation/object view together, never one endpoint permanently, and keeps retained candidate records for soft input. Every unfinalized slot is eligible, including confident but wrong tuples.

Adapt delta-block-lm's learned unary fixed-cardinality sampler: 0.1 uniform / 0.9 learned energy mixture, stable f64 suffix DP, no exponential pairwise enumeration. Its current `mask_energy.rs:18` caps eligibility at 16; explicitly lift that restriction for the polynomial unary DP (`:218-269`) and test Q256 cardinality. Unary features can include shared-root messages, neighbor/duplicate summaries, endpoint uncertainty, entropy, retained mass and remaining rounds, all detached inference-available features.

Train selection using equal-work forks: identical provisional state, same future mask counts and number of calls, shared indexed random identities, different equal-cardinality masks. Score source-known joint/event/set outcomes and train lower energy for the better branch. Only evaluated outcomes create labels; unknown outcomes stay masked. This reuses delta `remask.rs:743-817` and `mask_energy.rs:107-115,490-569`, not a claimed gradient through sampling. Warm-start with uniform masks, then fit and validate learned remasking on training data; no untrained selector ships. The LM's marginal-argmax decoder and repeat-count rule are not imported.

Slot masks control input corruption, not proportional CUDA work: all Q slots still participate. RNG is keyed by document/occurrence/round/logical slot/sample/decision channel, not mutable stream consumption. For stratified candidates the document-Z draw channel is shared by slots and the field channels retain replayable identities.

### Activation lifetime

Inference stores only source cache and current/next tuple feedback/circuit state. For training with detached recurrence, backpropagate each round's head loss before discarding its graph, accumulate parameter gradients, and update the optimizer once per logical batch. With a frozen encoder this is direct. After unfreezing, use per-round detached leaves for cached encoder outputs, accumulate their output gradients, then backpropagate the summed output-gradient surrogate through the encoder once. Recompute round-local source projections rather than reuse freed attached graphs. A tiny all-round-retained value/gradient oracle must establish equivalence before claiming that memory saving. No per-round optimizer steps or hidden truncation of source gradients.

## 5. Final triplets produce entities and aliases

After round ten take one joint assignment. Drop EMPTY, deterministically deduplicate exact `(document,subject raw span,relation,object raw span)` keys, then derive the mention/entity inventory from surviving tuple endpoints. Exact source offsets identify mentions. Optional learned SameEntity grouping derives aliases afterward; every relation keeps its selected exact subject/object spans. A mistaken group cannot lend another alias's identity to a relation grounded on the wrong span.

Reuse Duplicate representations only to choose representatives of semantically equivalent grounded final tuples; exact identical keys do not need a learned decision. Grouping/representative selection cannot invent endpoints/labels or launch new all-pairs relation queries. Preserve existing explicit schema/hard-constraint repair reporting and public evidence-output requirements where applicable. Stream linker/duplicate scoring in bounded tiles: at most 2Q distinct endpoint mentions per document before aliases, **not 32**. No `[mentions,mentions,H]` or `[Q,Q,k,k,H]` dense features, alias Cartesian expansion or second relation pass.

Isolated entities with no final relation are not emitted by this head. Distinguish all-gold-mention recall from coverage of relation-participating endpoints; improving relation recall does not imply recovering every isolated mention.

The current terminal serializer uses the first complete joint document draw from round ten, never a relation-marginal argmax. `raw_score` is that complete raw-tuple event probability; public `fact_probability` and calibrated `confidence` are omitted because this probability is not a learned correctness calibration. EMPTY and invalid draws have no output endpoints. Exact tuple-key ties choose the lowest logical query ID; learned duplicate components choose the highest complete-event probability, then source-byte key and query ID. Duplicate comparisons are restricted to an equal selected relation and equal learned subject/object groups. Hard constraints may discard a representative but cannot substitute a new predicate or endpoint. The JSON relation retains its own exact subject/object byte spans and tuple-conditioned source evidence, independently of its alias group's first mention. Native evaluation continues to score those selected spans rather than borrowing identities from other group members.

Extraction prepares the retained H2 all-source token priors and span-feature cache once from the immutable encoder output and reuses them across the ten rounds. These priors do not decode or admit mentions, restrict tuple support, or construct an entity inventory.


## 6. Production-shape budget and cost

At B4/T512/Q256/H512/R942/K64/k8/Z16, these are **single-buffer arithmetic estimates**, not a peak-memory measurement of the new head:

| Buffer | FP32/i32 size |
|---|---:|
| one `[B,Q,H]` hidden tensor | 2.000 MiB |
| four `[B,Q,T+1]` endpoint distributions | 8.016 MiB |
| `[B,Q,R]` relation distribution | 3.680 MiB |
| k8 tuple coordinates + one probability (`9 i32 + f32`) | 0.313 MiB |
| additional normalized k8 weights | 0.031 MiB |
| M16 sampled tuple coordinates + one probability | 0.625 MiB |
| one `[B,Q,Z16,K64]` shared-root coupling tensor | 4.000 MiB |
| local backward/evidence `[B,Q,K64]` message | 0.250 MiB |
| document-root per-slot evidence `[B,Q,Z16]` | 0.063 MiB |
| one old local `[B,Q,K64,K64]` transition coordinate | 16.000 MiB |
| materialized `[B,Q,k8,H]` tuple embeddings (avoid by tiling) | 16.000 MiB |

Thus the feedback records preserve **k × slots × five token fields plus four byte fields**, not four full-source distributions per candidate. Double-buffer records/weights, entropy, masks and assignments remain modest. A 64-slot×8-candidate×H tuple-embedding tile is 1 MiB; accumulate one 2 MiB slot representation. Share candidate-message transitions by original query index.

**Critical allocation trap:** naively calling existing `joint_event_nll_prepared` for M/L candidates can gather one K64×K64 transition for every candidate (`joint_circuit.rs:898-902` baseline). At B4/Q256/L32 that is **512 MiB per FP32 coordinate per edge**, approximately 1 GiB for high/residual before other intermediates. Implement indexed candidate/event message evaluation or shared-prefix batching, not replicated transition tensors. Batching M must not secretly materialize `[B,Q,M,K,K]`. Likewise do not construct `[B,Q,T,byte_classes,K]` for sparse byte feedback.

The new root reduction adds O(BQZK) arithmetic, about **1.05 million root terms** per forward root pass, versus roughly **16.8 million K² terms** for the current four local transitions, before leaf scoring. It adds no Q-long recurrence: five-field chains run in parallel across slots, then a masked sum/log-sum-exp reduction across Q with logarithmic parallel depth. This is the chosen alternative to a 1,280-position chain, not a claim of arbitrary factor-graph expressivity. M16 sampling/event scoring and byte feedback add real work; GPU latency of that implementation is **not measured yet** and cannot be inferred from the root arithmetic ratio or the v9 CPU observation that three sequential draws cost about two marginal passes. Measure batched M16 separately.

The empirical production-shape probe uses the existing source-triplet neural/circuit path plus H2 priors at B4/T512/**256 actual queries per row**, synthetic cost-only text, ten forced calls and all old frames retained. It excludes the new root, top-k/SLERP, byte feedback and learned remasking. Its measured time/memory is a baseline/proxy, not the replacement head's result. Cold encoder/JIT and per-call peaks must be distinguished.

For capacity planning only, assume **2× the measured 0.1664 s warm source call**, approximately **0.33 s per B4 round / 3.3 s for ten head rounds**, excluding encoder. This is an explicit unverified engineering allowance for weighted feedback, M16 batched draws, tuple scoring and the shared root—not a benchmark or promised bound. The candidate-transition allocation trap can invalidate it completely. Replace it with measured component and end-to-end timings before a performance recommendation; no gain/cost claim depends on meeting this estimate.

Hard DGX gates remain allocator limit **80,000,000,000 bytes** and reserve **27,000,000,000 bytes**. Establish actual new inference and training peaks including model/encoder/gradients/optimizer and reservation accounting before production. Longer document shapes need separately measured buckets and smaller physical batches. Unary remask DP uses O(Q*r) host memory; two f64 `(Q+1)^2` arrays are about 1.008 MiB at Q256, not an exponential subset table.

## 7. File layout, tensor migration and one-model cutover

First describe a neutral, immutable jj restore commit identifying current source, frozen checkpoint and measurements; no push. Restore old behavior from history, **not dormant source branches**. The replacement lives in the normal production entrypoints, not a feature flag.

| Location | Responsibility |
|---|---|
| `src/model.rs` | current encoder + TripletDenoiser only; live tensor inventory |
| `crates/dre-relations/src/triplet.rs` with focused state/feedback/remask/rollout/loss modules | complete tuple state, SLERP input, positive likelihood construction, joint samples, remasking and losses |
| existing `joint_circuit.rs`, log/message kernels | the ONE Codpula: weighted evidence + shared document root + indexed multi-candidate events |
| retained `pointer.rs` and span encoders | full-source token/byte domains, legal grounding, tuple features; obsolete absorbing/pair APIs removed |
| `src/train/production_triplet.rs` and current packing/RNG/checkpoint drivers | matching, source-known joint losses, actual self-feedback, bounded backward and current shape contract |
| `src/extract.rs` | encode once → ten tuple rounds → final triplets/entities/alias/dedup |
| `src/config.rs`, bundle/resume manifest | one new model/policy identity, Q/k/M/Z/noise schedule/precision; explicit old-bundle rejection |
| `src/eval/*` | current model set/endpoint/candidate/influence/cost metrics, no dormant two-phase branch |

Delete `src/mentions_first.rs`, `src/mention_selection.rs`, `src/train/production_mentions_first.rs` and obsolete tests/configs/docs; bank/cap/pair-phase interfaces; `CommitState`, form-bank/commit policies and their baseline losses; phase1/baseline/pair encoder branches unused by the current head; obsolete output-selection/calibration paths and every newly unreferenced helper. Move actually reused span pooling/grounding/loss code into current modules before removing old containers. Mention scoring survives only as consumed full-source prior/loss; **its top-K decoder does not survive**. SameEntity/Duplicate survive only where terminal grouping/dedup calls them. Preserve a required public evidence field with an implemented current tuple-conditioned path rather than silently narrowing output scope.

### Exact checkpoint transfer

- **Encoder kept exactly:** tokenizer/ontology/schema IDs and every encoder tensor, including Kron/Hola/Lngram/etc. Verify fixed-source encoder output parity before training. Do not silently partial-load changed widths.
- **Warm-start unchanged meanings/shapes:** source query/position/round embeddings, document reads/graph mixer, four token/byte pointer parameters, relation embeddings/projection, local five-field circuit relation/endpoint/gate parameters. These weights are initialization, not evidence that recurrent tuple denoising is already learned.
- **Reuse feature components where actually consumed:** Boundary span attention/interior/width representations, Fact existence features, SameEntity/Duplicate representations. Retrain their new uses and drop final layers whose feature/target contract changes. All-source mention scoring may remain, but bank/component/alias-admission heads do not.
- **New tensors:** nonlinear joint tuple encoder/SLERP confidence, positive evidence transforms, shared-root contextual residual and distinct latent codes/document prior, EMPTY/existence output as needed, remask energy. Zero-initialize residual output projections to preserve imported behavior, while verifying symmetry-breaking coupling gradients and the learned-use gate.
- **Drop:** old baseline/pair encoder, bank/component/alias utility and selection heads, stop/commit heads and baselines, absorbing metadata, stale threshold/calibration and unused energy/output-selection/evidence branches. List every tensor copied, reinitialized or dropped in a shape/name-checked conversion manifest.

Use the historical loader for a one-time tensor export/conversion and preserve its command/manifest in the restore commit; remove the converter/old loader from the current tree once conversion is complete. Start new head/remask optimizers and a new experiment identity, not a transparent resume of old bank-policy moments. Encoder optimizer moments may transfer only with exact ID mapping and a tested migration; keeping encoder **weights** does not require carrying stale head optimizer state.

The explicit Rust import API is `train::triplet_import::import_v10(source, &mut target,
&optimizer_config, scratch)`. Its source-only contract is the checked-in
`src/train/v10_tensor_inventory.json`: every one of the production v10 source's
719 named, shaped, typed tensors is declared exactly once (638 exact transfers,
81 drops). All-source H2 span scoring, token-prior strengths and the consumed
`mention_head.span_to_byte` representation transfer exactly; only that module's
unused `start_byte_query.weight` and `end_byte_query.weight` drop. No mention
decoder, inventory top-K, admission threshold or bank state survives.
The target adds 16 tensors: weights and biases for `denoiser`'s
`tuple_input`, `tuple_output`, `confidence`, `root_input`, `root_output`,
`root_prior`, `remask_energy`, and `span_input`. `tuple_output`, `root_output`,
`root_prior`, and `remask_energy` must have zero weights and biases; nonzero residuals, extra or
missing tensors, changed shapes/dtypes, duplicate parameter IDs, and undeclared
target parameters reject before transfer.

For this import the explicit optimizer contract is stronger than the optional
encoder-only transfer above: **every exact transfer keeps its original ParamId,
both Adam moments, rank, and per-parameter time**. Every dropped tensor loses
all state. Every new tensor starts with native lazy Adam state (no record until
its first gradient, then time 1); exact transfers that never had a gradient
remain lazy too. Source optimizer records, including dropped records, are
validated before filtering. Native reconstruction is checked byte-for-byte.
The caller starts a new experiment/global training clock and preserves the
returned source resume/config only as provenance. The returned exhaustive
`TensorTransferManifest` belongs in `tensor_transfer.json` and the new bundle's
checksummed files. Source text/tokenizer, encoder, ontology and schema IDs must
be copied without reinterpretation when constructing the new configuration.
The current native envelope is `dre-triplet-checkpoint-bundle-1`; the historical
`dre-checkpoint-bundle-1` envelope is accepted only by the explicit v10 importer,
never native resume. There is no historical model deserializer in the importer.

A read-only live tensor-list check on 2026-10-29 read the Burnpack header and
metadata from
`dgx-christos:/home/christos/dre-scratch/burn0221-run/runs/exp/v10-kron-hola-9450-20261028/latest/model.bpk`.
All 719 names/shapes/dtypes matched the closed source inventory with no extras
or omissions; the 638/81 transfer/drop split (including 28 consumed span-prior tensors) covered the whole source. Header
plus CBOR metadata SHA-256 was
`71ca54b6219a3c5dccf355c78d7531a677dc3645fbc5db2753e0ac8ddd06c75a`.
The separately read live manifest reported optimizer step 9648; since the live
writer was not paused, that counter is not asserted to identify the same weight
snapshot. No live weights, optimizer state, output, service, or GPU were changed.

Train the replacement head initially with frozen encoder, full-domain gold likelihood, EMPTY/unknown masks, uniform whole-slot corruption and actual ten-round self-feedback. Then fit/validate learned remasking on training outcomes, verify cross-slot influence and candidate recovery, and unfreeze encoder only after gradient/memory gates. Native validation is a referee, not policy-training data. Substantial head retraining is necessary; no frozen-weight experiment establishes a numerical gain for the new head.

During the same production cutover remove old head/bank/cap/pair code, configs, tests/docs and unused functions. Measurement-only forced-span APIs/binaries also live only in jj history after use; measured reports/design remain. Final reference search must prove one current model, no obsolete paths/shims/reexports, and no experimental model flag retaining dead implementations.

## 8. Acceptance gates

1. **Raw-source correctness:** multi-byte/in-token UTF-8 boundaries, repeated surfaces, coherent spans, source/ID immutability, no packed-document leakage, schema domains, padding, empty/no-positive documents and multiple labels per pair. Unknown native pairs never become negative labels.
2. **Weighted circuit:** port FP64 mass/marginal/event/draw/gradient and all-one/exact/impossible tests; v10 unweighted parity. Byte factored-weighting oracle matches explicit token×offset enumeration. No zero support from feedback truncation.
3. **Shared-root initialization:** implemented Rust FP64 oracle reproduces the current independent-slot distribution, marginals, event NLL and imported-parameter/input gradients at zero residual; new coupling gradients finite/nonzero where expected. Mathematical reference above is necessary, not sufficient.
4. **Actual cross-slot use:** after short training freeze neural features, intervene only on another slot's soft evidence, measure nonzero meaningful TV/KL/root-posterior influence relative to zero-residual ablation, and report quality/likelihood tradeoff. A perpetually unused Z fails completion. Test physical slot permutation equivariance and document separation.
5. **Tuple feedback:** stable top-k/ties, true complete-event probabilities, normalization/retained mass, correlation-distinguishing nonlinear tuple input, SLERP zero/parallel/antipodal cases, exact tuple remap after reorder, no stale graph, no gradient claimed through IDs. A tuple absent from previous feedback must be proposed and selected later without gold input.
6. **Supervision:** missed endpoint/relation has nonzero pre-selection full-domain gradient; gold remains in all denominators; alias/event unions do not double count; unknown slots integrate out; capacity overflow explicit; matching/set semantics consistent. Tiny retained-all-round versus local-backward gradients/values agree.
7. **Remasking:** exact whole-slot counts/eligibility at Q256; no absorbing wrong endpoint; equal-work learned/uniform comparison; small-Q enumeration matches DP distribution; rank labels come from real branch outcomes; later-round rescues and meaningful learned choices observed, not just reachable in code.
8. **Output projection:** final triplets produce all entities, >32 entities allowed, aliases cannot rewrite fact grounding, exact dedup deterministic, learned representatives preserve truth, no alias Cartesian/pair-phase re-evaluation. Required public fields remain implemented.
9. **Production cost:** synchronized cold/warm B4/T512/Q256 inference **and training**, k8/M16/Z16/ten rounds; live/backing/reserved peaks, model/encoder/head/optimizer scope, allocation failures and calls/second. No replicated candidate transitions or source×byte×state Cartesian tensor; no growing history across documents. Measure longer shape buckets and 2Q-endpoint linker/dedup stress cases.
10. **Quality:** frozen native-54 plus larger native validation; exact TP/FP/FN, rated/unrated outputs, endpoint/pair/triplet coverage before/after feedback truncation, slotwise and permutation-invariant changes, later rescues/losses, false merges/duplicates. Compare trained one-round versus trained multi-round and learned-versus-uniform remasking at equal work. Do not infer the new head's gain from the historical provided/proposed gap.
11. **Cutover:** encoder transfer, copied/dropped/new manifest, old-bundle rejection and current resume round trip; no unused legacy model branches/callers/config/tests/docs. Neutral restore commit, no push, final obsolete-name/reference search.

## 9. What remains assumed

The numeric benefit of a **trained replacement head**, its actual inference/training peak and its M16 batched sampling latency are unmeasured. Z16 mixture capacity, Q256 sufficiency at T512, k8/M16 feedback quality, epsilon=0.05, the cosine mask counts, SLERP's quality benefit and the 2× warm-call planning allowance are initial design assumptions. Exact zero-residual parity is proved algebraically and in an FP64 mathematical reference, but still needs the implemented Rust oracle; actual learned cross-slot influence still requires a short training run. The frozen measurement establishes net per-call coverage and terminal output, not identities of every newly found/later lost gold tuple, annotation-complete precision, or a retraining-quality estimate. No assumption is a waived acceptance gate.
