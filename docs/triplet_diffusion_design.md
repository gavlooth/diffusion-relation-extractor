# Soft-masked triplet diffusion and historical measurements

> **Status (2026-11-15).** The owner said “ok implement the diffusion”, authorizing the [true soft diffusion design](true_soft_diffusion_design.md), not deployment or long training. No new runtime or quality result is implied. H016's `KILLED` result and frozen evidence remain unchanged.

## Decision

Use true soft diffusion over annotation fields of immutable source text with the single normalized Codpula circuit. The binding [sources and D1–D10](references/soft_diffusion.md) retain S0's original task, S1's soft masking/two-pass denoising and S2's joint conditional model. The pinned baseline already uses encoder width640 and head width512; preserve its established capacity and unrelated learned parameters.


Free fields use centered Gaussian coordinates and full-support canonical log-simplex observations. Twelve time-conditioned calls start at information-free erasure; each nonfinal call draws a whole-document circuit assignment and samples the analytic bridge, while the final circuit supplies discrete reconstruction and output scores. Direct corrupted-completion NLL with canonical completion entropy is the bound term; detached own-prefix observed-event likelihood is a separate addition. Unknown partial labels remain integrated.

This is the H033 Gaussian full-joint K12 process, not K4 marginal damping repeated twelve times. The current model identity is `multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12` (2026-11-19: exact Gaussian evidence, self-conditioning projections, count network; earlier v11, frozen source `multilingual_semantic_relation_soft_diffusion_z16_v9`). All retain encoder640/head512. Only intrinsic initial/transition weights use exact Eq.(9), alpha0.05/base-chain reach/no momentum; neural generators stay AdamW. The objective is `document_k_complete_or_observed_ce_completion_entropy_one_lag_self_conditioning_v7`, random keys `document_occurrence_logical_slot_semantic_field_noise_purpose_v4`, candidate selection `inclusion_probability_trajectory_mean_union_candidates_expected_f1_top_k_total160_v8` and learned-output policy `text_conditioned_relation_definition_projection_v9`. [SPEC](SPEC.md#checkpoint-boundary) records current identities; H033's finite32-bit/f64 oracle is not the portable open23-bit/f32 device RNG. No optimizer quality improvement is inferred.

Historical measurements and transfer evidence retain their original policies and are not acceptance results for the new process. The failed H016 graph signature is not erased by implementing the owner-required communication path.

The retained source encoder uses fixed `dre_attention::LOCAL_ATTENTION_RADIUS=24`, up to49 same-document local keys plus16 relay keys at hybrid reads, ten heads of width64, rotary4096 and the existing width640/512 residual bank map. Radius24's historical change was not output-equivalent to radius128; historical rescores must retain that distinction.


## 1. Historical evidence, provenance and measurement semantics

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

## 2. Current state and shared step

### Runtime semantic inventory

`OntologyConfig` carries ordered canonical labels and matching nonempty relation `id`, `name` and `description`. Explicit NO_RELATION has the stable definition “No relationship is asserted between the directed subject and object.” IDs/namespaces are metadata, not definition text.

The audited `audited-directed-637-v2` inventory has637 non-EMPTY canonical identities plus EMPTY and1,078 native predicate aliases. Only reviewed equivalent identities share definitions; source-native P17/P450 exceptions and29 KLUE identities stay distinct. Native schemas retain explicit alias mappings, and shared encoding never widens a document's native competition domain:

| Native schema | Classes including NO_RELATION |
|---|---:|
| KLUE | 30 |
| REDFM | 33 |
| Re-DocRED | 97 |
| SREDFM | 401 |
| WebRED | 522 |

WebRED discovery includes `metadata.candidate_label` on rated-negative NO_RELATION records. Its137 negative-only aliases cover2,480 released training ratings:29 reuse canonical identities and108 add definitions. They are not positive gold or negatives for other predicates/pairs. Inventory cache format2 rejects positive-only format1. SREDFM/REDFM unrated facts remain unknown; KLUE judges its released pair and WebRED only its exact rated candidate. Re-DocRED's exhaustive annotations justify its separate EMPTY targets. See [relation data](relations_data.md#production-training-loader).

The shared encoder processes `name+"\n"+description` in isolated packed documents once per physical batch/extraction. Mean pooling and RMS0.02 normalization precede learned bias-free H→H projection A (fresh identity), without post-projection normalization. All circuit/state/evidence/duplicate consumers use the same vectors. The biased H→H relation head and bias-free H→K circuit projection keep inventory-independent shapes; encoder freezing includes A. Named schemas and supplied ontologies use the same neural path, reject conflicting configured meanings and emit the requested aliases/IDs.


### Current field state and shared step

`FieldState` carries centered coordinates, canonical full legal log distributions, exact supplied constraints and actual per-field times. Positive NONE and inactive EMPTY are distinct; finite observations retain full support and terminal erasure is uniform with zero visibility. The shared time-conditioned step mixes mask and value embeddings, reads other slots within the same document, and applies soft evidence once to the fresh normalized circuit. No source bytes or token IDs are diffused.

## 3. One Codpula with soft evidence and document coupling

### Weighted evidence and normalization

Retain one Codpula, its shared document Z16 and exact weighted raw-event queries. The historical narrow port (`e2859d4f`, accepted `4b976f78234fa7376cabf1ebe050906feb4de521`) supplied weighted calls; its donor is not a second supported circuit.


For relation values, use `κρ[Z_R(r)−1]`; for endpoint positive raw boundaries use `κρ[Z_f(v)−Z_f(⊥)]`, with positive `κ` and identical factors for all legal aliases. Integrate byte evidence before normalization. Apply evidence once to each fresh circuit; never multiply past posteriors. Canonical event probabilities sum aliases, shared-root explanations and unobserved fields without conflating NONE and inactive.

### Local supporting text and public evidence

Tuple features are retained only for `evidence_for_candidates`; there is no `scoring_output` or scorer replay/VJP. The H-dimensional public evidence representation still combines span/role/geometry/relation features and cached local text. Its gradients remain attached to valid evidence targets, independently of denoising targets.

Use attached final source states, not another encoder. In physical mention order concatenate means over24 tokens left of the earlier mention, the full exclusive gap, and24 tokens right of the later mention. Clamp all ranges to one packed document. Overlap, adjacency and containment have zero gap; EMPTY/invalid pairs have zero summaries. Role-specific features retain subject/object direction even when physical-order context is shared.

`TripletSourceCache` constructs document-reset GPU prefixes lazily; unique compact span-ID pairs reuse pooling and the bias-free local projection. Exact raw geometry remains distinct from token identity and enters endpoint features before SiLU. Raw-byte aliases that change geometry cannot share endpoint activations just because token edges agree. Native public evidence uses the same source/endpoint math; caches never retain consumed autodiff graphs.

Partial-negative event evaluation keeps complete alias groups and exact supplied membership; source/owner/index grouping and legal-domain kernels are execution choices, not probability pruning. Direct GPU categorical reads retain full legal support, keyed uniforms, strict CDF crossing and mathematical zero-support behavior. A zero-support row is not NaN and must never create a fake valid proposal.

### Shared document root instead of a 1,280-position chain

Complete document-local neural graph messages complement, rather than replace, the circuit's shared document latent. A Q×5 field chain would add arbitrary slot-neighbor order and unnecessary sequential depth; retain parallel five-field slot factors and their symmetric document root.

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

### Historical root initialization mathematics and required learned-use checks

Initialize delta to zero. Then rho_q(k|z)=rho_q,old(k) for every z, and

`sum_z pi(z) product_q P_q(X_q) = product_q P_q(X_q)`.

The same equality holds with any positive soft likelihoods/supplied evidence and in every event partition. Thus the **joint distribution, all marginals, event NLL and derivatives with respect to every imported parameter/input** equal the independent-slot circuit; document-prior derivatives are zero. New coupling-parameter derivatives have no legacy counterpart and must be checked separately. An all-one weighted-call check alone does not prove this new-root identity.

An independent **FP64 enumerated mathematical reference was exercised**: two slots × five binary fields, two local states, sixteen document states, 1,024 assignments, 112 perturbed root/transition/leaf/soft-evidence/prior parameters. Maximum distribution error **8.67e-19**, marginal error **1.11e-16**, event-NLL error **0**, and central-difference gradient discrepancy **3.33e-11** at step 1e-5. Results are in `benchmarks/triplet_shared_root_fp64.json`. This proves the formula/reference at initialization, **not the future Rust kernel**. The implemented root must repeat the FP64 distribution/marginal/event/gradient oracle, including padding/multiple documents and all-one/partial/impossible limits, before acceptance.

Do not initialize every Z branch as an identical trainable table with symmetric gradients. Use fixed distinct non-centred latent codes (or distinct fixed nonlinear branch features), a shared zero-initialized final residual projection, and verify nonzero coupling gradients. Imported behavior is still exact at projection zero, while a first update can distinguish latent branches. Merely adding a latent tensor and leaving its effect at zero is not completion.

**Required learned-use measurement:** freeze source, target slot and legal support; perturb another slot's source-valid soft state and compare the fixed target distribution, with graph interaction disabled as a separate comparison. Report influence and root changes above numerical noise, not merely nonzero parameter counts. D9 also requires paired first/last gold likelihood/F1, a fixed hidden-target reveal test and synthetic dependency/recovery checks. These are requirements, not new measured results. H016's registered incremental graph contrast failed and remains `KILLED`.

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

Every grounded role uses start-token ≤ end-token and a strictly increasing raw source interval. Proposal validation, host coherence and supplied-span preparation reject reversed token pairs, including overlapping covers; exact raw-event scoring sums the same ordered alias union. The expanded proposal domain can place mass on incoherent assignments; they emit no fact and are counted. Do not assert normalization over only coherent subject-span×relation×object-span tuples unless that factor and its partition are implemented. Gold raw tuples retain full-domain likelihood under positive evidence without candidate-list membership.

The ordered-address repair changes only rejection: sampled/modal reversed-token roles are invalid, and a supplied inventory containing a reversed-token role is rejected rather than repaired. Validity counts and retained pointer encodings can change for overlapping covers. With starts and ends non-decreasing along token index: (a) non-overlapping covers retain exactly the old accepted-address set; (b) overlapping covers retain exactly the old accepted raw-span set per role, removing only reversed-token addresses. For (b), an old reversed address from token j to i<j has raw boundaries s<e both inside token i; its ordered (i,i) alias is legal because every UTF-8 boundary inside a cover is an allowed byte offset. The exhaustive CPU `monotone_*_proposal_support_cpu` regressions check both invariants, including multibyte boundaries and empty covers.

Production training and extraction use `TokenizedSource::new` → NFC alignment → SentencePiece encoding; both copy the resulting token covers in order into `SourcePointerDocument`. SentencePiece emits source-order spans (including byte-fallback zero-width pieces), and `NormalizedText::map` maps starts and ends through non-decreasing segment maps. Thus these supported production paths do not produce out-of-order covers. NFC widening can map several pieces onto identical/overlapping raw covers, so both (a) and (b) are reachable; `production_tokenizer_covers_are_monotone_and_can_overlap_cpu` exercises the tracked production model. Real-data overlap frequency is unmeasured. `SourcePointerContext` does not itself validate cover order; arbitrary out-of-order caller metadata is outside both invariants and is not newly rejected here except for reversed-token role addresses.

The exact scorer and EMPTY log odds for a fixed raw event, soft-state updates, denoiser, training target/loss definitions and duplicate threshold do not change. `gpu_nonoverlapping_proposal_support_scores_and_empty_odds_stay_unchanged` checks old/new address support under the explicit monotone/non-overlapping precondition, circuit/EMPTY scores and soft-state advancement; the overlapping-cover and supplied-inventory regressions cover the changed rejection behavior. On supported production covers this repair changes proposal sampling only where covers overlap; no raw role span loses all its legal encodings.

## 4. Corrupted-state supervision and gradients

### Gold slots and known targets

Gold facts take the prefix slots in a fixed source order (true_soft_diffusion_design §24.1); no model read enters the assignment. An all-hidden detached pass supplies only the candidate/negative inventory of the auxiliaries. Source length alone sets capacity; gold overflow is an error. Exact aliases form coherent union events without double-counting equivalent byte encodings.

Uniformly sample time `j=1..12`. An exhaustive document draws a frozen canonical completion over its gold alternatives with its canonical `log r(X)` and contributes `K·NLL(X|S_j)+log r(X)`; a partial document draws nothing, shows only its labelled slots and contributes the observed-event term `K·NLL(B|S_j)` (§24.2 there). Half of the documents read the previous call's marginals from a detached call at `S_{j+1}` (one-lag self-conditioning). Average by logical document; unknown partial fields are integrated, and only justified exhaustive spare slots are EMPTY.

### Auxiliary targets and lifetime

Retain negative, coverage, pointer/byte, evidence-span, alias and duplicate objectives only where their own target masks are valid. A shown-triple mask cannot disable unrelated supervision. No candidate-score/pool-score loss, scorer matching or relation-only gold curriculum remains.

Former `source_false_masks` supervise exact normalized circuit tuple complements via `source_false_tuple_loss`, replacing their removed scorer use. Preserve rated/checked false assertions, wrong-boundary facts and exhaustive-source false facts; exclude positives, ambiguous aliases, native-illegal candidates and unknowns. Deduplicate raw facts per owner. Mean real-entity false and other false groups separately, then mean documents. Existing `partial_negative_tuple_loss` stays; exclude its exact owner/raw events from the source-false term to avoid charging explicit partial negatives twice. This is the same known-false supervision applied to circuit probabilities, without a new knob or expanded annotation assumptions.

Linker labels use known unambiguous aliases; canonical Wikidata IDs can group REDFM/SREDFM mentions without widening relation ratings. Duplicate labels use the sparse known-fact/alias cover. Duplicate subject/object source means use the same raw-mention content-token covers as `LinkMention::from_raw_span`, not the retained boundary-pointer alias; the two directed roles remain separate. At its detector training call the complete duplicate base detaches, so duplicate BCE trains detector parameters only; unknown identities are masked.

This content-cover correction changes the inputs received by an already-trained duplicate detector without changing its parameter shapes, circuit scores or duplicate threshold. A continuation from an earlier checkpoint must train the detector on the corrected features and revalidate duplicate decisions and extraction selection before deployment; loading the old weights is not evidence that the new inputs are calibrated. Preserve the checkpoint and optimizer/loader/RNG state as the explicit continuation baseline, rather than resetting unrelated training state.

Only the duplicate auxiliary's source inputs change: boundary aliases no longer include preceding non-content tokens, so duplicate logits, vetoes and selected facts may change with existing weights. Circuit event logP and EMPTY-relative odds for identical inputs, the denoiser and revisable soft-state update, and positive/EMPTY, coverage, evidence, linker, partial-negative and source-false losses must remain unchanged. `duplicate_raw_aliases_share_training_and_extraction_features_cpu` checks the shared caller features; `duplicate_content_features_preserve_circuit_state_and_other_losses_gpu` compares those scores, state updates and other loss terms before and after corrected duplicate-feature construction. No flags, fallback or alternate production feature path are retained.

Detached all-hidden and corrupted passes retain no head tape. The single attached denoising pass owns its source/context/evidence caches. Accumulate required source, prior and definition adjoints into the shared encoder backward, and perform one optimizer update per logical batch. Encoder freeze suppresses both source/definition encoder and definition-projection gradients. Discrete matching/proposals have no assumed gradient. Do not reuse a consumed cache graph or retain a legacy ten-round tape.


## 5. Final triplets, probabilities and aliases


Extraction starts free fields at erasure and runs K=12 actual circuit calls. Each of the first eleven calls samples one unrestricted whole-document clean joint and analytically bridges to the next observation; call twelve supplies final reconstruction. Separately draw 160 positive output proposals per slot over the trajectory (13 on calls1–8, 14 on calls9–12). Invalid output proposals never truncate the reverse law.

At the last step add each slot's tuple of marginal modes only if legal and coherent. Its exact event is scored like every sample; it is not necessarily the joint MAP. Final candidates are all evaluated under the last circuit, never their stale discovery-step probabilities. Full likelihood support is larger than this sampled/modal inventory, so proposal coverage still limits output.

Each candidate fact (the union of legal proposals over calls and the independent trajectories) is read out by its inclusion probability \(1-\sum_{z,C}P(z,C\mid s)\prod_{i<C}[1-p_i(g\mid z,s)]\) under the final circuit with its count node, averaged over the trajectories in probability space; the legal facts in that order are cut at the output size of largest expected F1 under the count law ([true_soft_diffusion_design.md §24.3](true_soft_diffusion_design.md)). Nothing is summed across repeated proposals. `raw_score` is that inclusion probability under the model, not calibrated correctness.

Filter raw/source/schema legality before candidate competition. Preserve supplied-span factors inside the circuit, not independent endpoint masks or post-hoc replacement. Supplied observations stay exact and do not assert relation existence; empty supplied support admits only EMPTY. Incoherent positives are invalid, not relabeled EMPTY.

The low-level supplied-span circuit also accepts a zero-width rank axis. It selects no endpoint leaves and constructs empty rank-weight/readout tensors without zero-dimension broadcasts or reshapes, returning absent positive support through the same remaining contraction. Every nonempty rank axis keeps the previous leaf-selection, weight and readout path unchanged. Current `TripletDenoiser::prepare_supplied_spans` allocates at least one padding rank even for empty inventories; production training passes no supplied inventory, so this zero-width case is presently reachable through direct circuit callers, including the numerical regression, not those production entry points.

Document selection keeps every compatible legal fact of the expected-F1 top k (within a binding component, the feasible subset with the largest Σ(p − F*/2)), source-grounded endpoints, exact/learned duplicate checks and deterministic raw-identity ties. A feasible independent decision proves an optimum over the available candidates; conflict resolution uses the existing component/assignment budgets and reports approximation when exhausted. This is not full-source MAP or a quality guarantee. SameEntity pair preparation is lazy for actual trials, and alias connectivity uses only selected mentions, so an unselected mention cannot connect output entities. Cached GPU lexical/span features and duplicate results do not invent new tuples.

Derive entities only from selected relation endpoints; isolated entities are not emitted. Aliases cannot change a selected fact's own grounding. Project tuple-conditioned public evidence only for selected candidates and keep it out of fact scoring/state feedback.

### Validation and limits

Routine validation remains proposed mode on the native cohort at the recorded cadence; provided-entity diagnostics are separate and report ambiguous supplied-ID skips. Human-labeled REDFM/Re-DocRED micro F1 supplies checkpoint `selection_score`; partial-source unknowns never become counted negative labels merely because the ontology is shared.

D9 reporting pairs first/last-step F1 and fixed gold-event logP on the same documents, records fixed-target reveal/recovery and cross-slot perturbation effects, and preserves per-document deltas. D10 adds time, throughput and peak-memory boundaries for each tested step budget. Missing/harmful refinement is reported, not hidden or redefined from one checkpoint. K=12 is the selected grid, not a measured deployment optimum.


Strict native identities cover the new process, solver/grid hash, objective, RNG and reporting policy. The explicit converter verifies the actual immutable source identity and shapes and creates a new destination; preserved moments and cursor make this a warm start, not old-objective continuation.

## 6. Measurement boundaries

No integrated runtime, memory or extraction-quality result for the new process is asserted here. Historical costs in §1, §12, [the head-cost report](benchmarks/triplet_head_cost.md) and [PLAN](../PLAN.md) describe their recorded source, weights and policies only. Scorer-only timings exclude source/definition encoding and old pool capture; allocator backing includes reserve and is not physical whole-training peak.

H016's exact shared synthetic CUDA slice passed its correctness checks but officially failed its graph-communication signature. Its `KILLED` verdict, checkpoints, raw data, frozen ledger and uncertainty remain unchanged. Descriptive refinement improvements do not replace that failed signature or establish real-data quality. The owner authorized implementation despite this result, not deployment, production cutover, a new experiment, longer training or a retry.

Archived allocation/readback failures remain evidence, not permission to repeat an unchanged expensive workload. Correctness requirements and measured model utility are distinct. Fewer attached passes and arithmetic graph estimates do not establish throughput savings.

## 7. File layout and explicit conversion

| Location | Responsibility |
|---|---|
| `src/model.rs`, ontology/schema modules | shared source/definition encoder, semantic projection, native domains |
| `crates/dre-relations/src/field_state.rs` | full legal state, constraints, ignorance references, visibility/evidence |
| `triplet_head.rs`, `graph.rs`, `plan.rs` in that crate | one state-conditioned step, complete document graph, circuit predictions |
| `joint_circuit.rs` and leaf/message/sampling kernels | exact normalized weighted circuit and source-legal events/draws |
| `gpu_pool.rs`, `pair_context.rs`, span features | circuit proposal pool and evidence-only tuple representation |
| `src/train/production_triplet.rs` | detached matching/corruption and one attached clean-target pass |
| `src/extract.rs`, selection/terminal modules | shared reverse process, final circuit odds and grounded constraints |
| `src/bin/migrate_soft_diffusion.rs`, checkpoint conversion | separate immutable-source architecture migration |
| dataset-label converter and checkpoint/resume modules | metadata conversion, strict native identity and saved state |

### Architecture conversion


Conversion preserves compatible source/encoder/graph/circuit/pointer/auxiliary tensors, IDs, moments and clocks; slices retained gate coordinates and their moments, removes EMPTY-depth entries, initializes new parameters with zero moments and clock zero, and preserves full-width cursor/RNG/schedule. Selection values reset under the new identity and retain provenance. Source and destination must differ; source bytes remain unchanged.

The supported process boundary is verified frozen sourcev9→current Gaussian modelv10, with encoder640/head512 unchanged; historical depth-only or capacity-growth commands below are provenance, not a second migration/runtime path.

### Separate dataset-label conversion

`migrate_dataset_labels` remains a filesystem/metadata operation for the audited inventory, not an architecture compatibility reader. It updates ontology/output-schema metadata and `resume.loader.labels`, preserving other resume values and compatible model/Adam/tokenizer payloads. Unsafe or existing destinations, malformed/checksum-mismatched sources and incompatible identities reject. Its output-only options export preserves full-width values through native serialization. Historical v6 metadata-only conversions and their measurements below do not substitute for current Gaussian modelv10 architecture conversion or authorize deployment.

### Historical transfer evidence

The original read-only live-header check on2026-10-29 covered all719source names/shapes/dtypes without extras or omissions at `dgx-christos:/home/christos/dre-scratch/burn0221-run/runs/exp/v10-kron-hola-9450-20261028/latest/model.bpk`. Header plus CBOR metadata SHA-256 was `71ca54b6219a3c5dccf355c78d7531a677dc3645fbc5db2753e0ac8ddd06c75a`. The separately read live manifest reported step9648, not an atomic weight snapshot because the writer was not paused. No live output, service or GPU was changed by that inspection.

The historical v10 disposition was628exact transfers and91drops; the then-new duplicate detector was not an exact transfer. These counts and the archived import test results in §12 are evidence about the retired importer, not a current tensor inventory or supported command. The completed packing experiment's628/38/91 transfer/initialize/drop counts remain in [its historical record](benchmarks/triplet_packing_gpu_plan.md).

## 8. Required implementation acceptance

These checks are requirements, not assertions of new executions:

1. Verify centered direct/bridge moments and composition, canonical alias normalization, whole-document correlated sampling and completion entropy against independent references.
2. Verify full-support state, positive NONE versus inactive, supplied constraints, finite evidence, shared actual time inputs, graph isolation and cross-slot response.
3. Verify one attached direct or own branch with correct weighting and unknown integration; retain valid auxiliary and encoder gradients.
4. Verify twelve actual calls, 160 output proposal draws and capacity162, the final inclusion-probability readout averaged over trajectories and paired fixed-target first/last reports.
5. Verify strict new identities and immutable-source migration with preserved compatible payloads, optimizer moments/clocks and cursor, initialized state and selection reset.
6. Verify dynamic relation inventories, definitions, schema aliases, packing and public evidence without a separate final scorer.
7. Real-checkpoint [integration checks](integration_suite.md) exercise actual source/gold/negative objectives, extraction, optimizer updates, settings parity and allocator growth. D9/D10 measurements report first/last quality and likelihood, fixed-target reveal/recovery/interaction and actual cost separately from correctness.

No deployment, production cutover, new experiment or long training follows from this checklist. H016 remains killed. The refactor does not establish that the graph, legal-pair evidence, modal candidate or selected step budget improves real extraction.

## 9. What remains unmeasured

Useful refinement, real-data graph benefit, calibration, pool gold coverage and end-to-end training/extraction time and peak memory require independent measured evidence. Full support permits revision but does not prove recovery. A mean over checkpoints is not an optimizer state, and document bootstrap does not estimate checkpoint/seed uncertainty. Retain honest harmful/flat results and select deployment K only from paired gain versus cost.

## 10. Fixed and learned values

| Component | Learned quantities / initialization |
|---|---|
| Visibility | Relation/endpoint family scales, slopes and centers; effective initial `(0.9,8,0.5)` and known schedule progress |
| Evidence | Positive family strengths starting at ln 2 (raw value 0 under `κ=9·sigmoid(raw−c)`) and raw-boundary-centered legal factors |
| Step input | Constant query bias and actual `(j/K,a,σ)` for five fields through a shared time MLP |
| Slot graph | `graph_interaction` interpolates self/full document messages; nonzero useful interaction must be measured |
| Semantic model | Shared definition projection (fresh identity), biased H→H relation head, H→K circuit projection |
| Public evidence | Retained tuple/span/geometry and local-context features, not a scalar fact scorer |
| Source priors / duplicate model | Retained source-derived priors and separately valid detector losses |

| Fixed choice | Reason / boundary |
|---|---|
| `next_power_of_two(max(256,ceil(T/2)))` slots | Source-derived capacity, never gold-derived |
| K12, 160 output proposals, document Z16 | Eleven Gaussian bridges and one discrete reconstruction; output proposals remain separate |
| Uniform time and equal direct/own branches | Weight `2K` for complete direct NLL, canonical entropy retained; own observed-event loss separately weighted2 |
| Five circuit variables / five semantic field times | Relation plus four canonical raw-boundary endpoints |
| Legal support and `−infinity` impossibility | Annotation/source/schema semantics, not learned probability pruning |
| Radius24 local reads / full exclusive gap | Shared source context and evidence-only pair means; no new crop encoder |
| Link/duplicate threshold0.5; existing component/assignment budgets | Separate trained binary relations and reported selector work limits |
| Native optimizer/loader options and random keys | Explicit saved protocol; strict resume, not learned posterior scales |

Training records distinguish actual field times, self-conditioned documents, completion entropy (exhaustive documents), complete and observed losses and independent losses from validation calls and optimizer updates. Event logP, normalized probability and inclusion probability remain distinct.

## 11. Cost reporting boundary

Only executed, shape/policy-pinned measurements establish cost. Count all detached matching/corruption work, attached pass and auxiliary/backward work; count source/definition encoding, graph edges, proposals, event evaluation and document selection in extraction. Report warm/cold timing and measured allocator/live/device-memory boundaries separately. Historical scorer tables and old ten-round costs are not current Gaussian modelv10 throughput or quality.

## 12. Historical continuous-evidence CPU acceptance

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

Historical missing-evidence-output repair and all historical converter commands are unsupported. The acceptance counts above preserve executed evidence for their recorded policies, including deleted import/conversion modules. They do not establish current semantic-model/pair-context acceptance, actual CUDA resume, throughput or extraction quality; current requirements are in §8.

## Historical pre-2026-11-15 soft-marginal recurrence

The following preserved descriptions and formulas concern the superseded K4 implementation, not the approved current process.

### Prior decision

`FieldState` carries full legal distributions, inactive mass, absent markers and the number of actually executed own-prediction advances per slot. `TripletDenoiser::step` uses that input depth0..3 to gather one of four trainable zero-initialized EMPTY corrections, added to the relation unary before shared-root normalization. Hidden matching and corrupted-origin inputs start at0; selective training advances preserve disabled documents' previous depths. No event emission or visibility condition controls the count. The graph, legal-pair-centered soft evidence, four steps/draws40 and final circuit-only output remain unchanged. This depth input is an H022 calibration adaptation, not a learned loss coefficient or output rejection.

Training includes detached all-hidden matching/inventory, corrupted gold, detached own predictions and one attached clean-target likelihood pass. Unknown partial-source facts are not EMPTY. Remove the old episode/history recurrence, signed strength networks, contextual field gates, relation-only gold curriculum, final scorer/loss/replay and ten-row time table; retain tuple features only for public evidence.
### Prior state and shared step

### FieldState and FieldReference

`FieldState` stores `Z_R[B,Q,R]`, four `Z_tok[B,Q,T+1]` arrays, `Z_byte[B,Q,4,C]` and per-field absent markers. These are nine input components representing five annotation variables. Let `e=Z_R(EMPTY)`: relation mass sums to1, each endpoint/byte component holds positive-branch joint mass summing to `1−e`. Positive NONE remains its legal endpoint entry; inactive mass `e` is read separately, never merged into NONE.

`FieldReference` caches each document's legal positive token/byte-pair ignorance joint marginals `U_tok`, `U_byte`, complete within-document graph edges, position/source data and relation support. Token and byte ignorance need not be individually uniform. Construct immutable references/context once outside iterative calls, never duplicate document references into every slot state.

Hidden fields hold legal ignorance with exactly zero visibility through their absent markers. Supplied exact fields stay fixed with visibility1. Unsupplied fields remain revisable over their full legal support; there is no top-k input truncation, absorbing prediction or source-text mutation.

Visibility is `ρ_f=ω_s·sigmoid(ω_a(c_f−ω_b))`, with `c_f=max_v Z_f(v)` including inactive mass for endpoints/bytes. Scale is in `[0,1]`, slope positive, initial effective values `(0.9,8,0.5)`. Maximum probability, not normalized entropy, lets conflicting later predictions lower visibility. A single-value legal support needs no entropy division.

### Shared denoising step

`TripletDenoiser::step(plan,slots,cache,context,relations,domains,state,reference,supplied)` is shared by training and extraction. It has no time/noise input. `step_bias` replaces the old time table and architecture conversion copies row0 into it.

The relation input is `(1−ρ_R)mask_R+ρ_RΣ_r Z_R(r)E_R(r)`. Endpoint input includes `(1−ρ_f)mask_f+ρ_f[Σ_v Z_f(v)E_f(v)+eE_NONE]` and byte expectations; subject/object projections average start/end components as in the hidden query. Tuple evidence features do not feed this state path.

Every slot reads other slots' current state through `GraphMixer` on complete within-document edges. `graph_interaction` interpolates self and full messages, `v_self+γ(v_full−v_self)`, initially γ=0.1 for new heads and newly introduced conversion parameters. Native resume preserves learned γ and its Adam state. Zero γ remains a mathematical self-only regression, not the default. Test cross-slot output sensitivity, query/key gradients and document isolation separately; an active path alone does not establish useful refinement. The probabilistic shared document latent remains.

`predicted_state` exposes circuit marginals. Between extraction steps use `FieldState::advance(...,η=0.5)` and recompute visibility. Training uses `from_shown`, exact constraints, first hidden-field `advance_hidden` and then sampled full revisable advances on that same representation. State and every prefix prediction detach; exactly one denoising pass carries gradients.
### Prior evidence

For relation values, `log L_R(r)=κ_Rρ_R[Z_R(r)−1]`. For token/byte components, `log L_f(v)=κ_fρ_f[Z_f(v)−(1−e)U_f(v)]`, where both references are marginals of the same uniform legal token/byte-pair joint. Positive strength `κ=9·sigmoid(raw−c)`, `c=ln(9/ln 2−1)`, starts at ln 2 ≈ 0.69 (raw value 0), the value softplus(0) takes; the cap of 9 keeps soft evidence from growing until it excludes. This H015 reference centering supersedes the historical offsets1 and `1−e`; neither signed strengths nor the old contextual strength networks remain.

For a slot q, `W_q(x)=L_R(R)[1(R=EMPTY)+1(R≠EMPTY)Π_endpoint/byte L_f(x_f)]`. Thus `P_L(X|source)∝P_neural(X|source)Π_q W_q(X_q)`, with the exact corresponding weighted partition. Endpoint evidence vanishes at ignorance, at exact EMPTY and at zero visibility. Endpoint factors apply only on the positive branch; relation evidence still decides EMPTY against facts.

Apply evidence once to each fresh unweighted step call. Do not recursively multiply past posteriors or erase evidence by renormalizing leaves independently of the circuit partition. Exact event probabilities sum equivalent token/byte encodings, local states and document-root explanations. Finite legal evidence retains revision support; that alone does not prove useful recovery.

The host raw-event APIs (`raw_event_nll`, `document_raw_event_nll`, `raw_event_root_log_ratios`) accept supplied-inventory events only when all four endpoint fields are known or all four are unknown (relation-only, including EMPTY). A shared assertion rejects partially known endpoints before circuit preparation or inventory matching, with an explicit unsupported-event error; canonical unknown-coordinate zeros never become observations. The existing scalar byte-factor ratio cancels the inventory union only for fixed endpoint tokens. Supporting partial supplied raw events would instead require applying their predicates inside the span contraction, so this interface refuses them rather than changing the circuit measure. Complete raw events, relation-only events and partial events without supplied inventories retain their existing likelihoods.
### Prior supervision

Known positive event NLL and exhaustive spare-EMPTY likelihood retain their separate target counts/denominators. Partial sources do not make unmatched slots EMPTY. Explicit rated-negative tuples train their exact complement `−log(1−P(tuple))`; unannotated fields/predicates remain marginalized. Source-rated and boundary-error truth rules do not invent new positive facts. Only exactly supplied correct fields may leave the denoising target; soft correct and wrong shown states remain targets.

### Frozen corruption policy

1. Draw an update-level all-hidden atom with probability0.15; otherwise draw document-indexed `t~U(0,1]`. The shared atom preserves each document's noise law and reuses the all-hidden prediction for a whole update. Continuous noise and slot/field draws remain replayable indexed streams.
2. Independently show each field with probability `1−t`. Shown fields use `a·onehot(value)+(1−a)·legal_ignorance`, `a~U(0.3,1)`. With probability0.1 choose a legal non-gold detached prediction alternative when available; never manufacture an invalid alternative.
3. Construct endpoint token/byte components on the same legal-pair support with shared positive mass. Shown flags sample corruption; the model consumes soft state, not binary input masks.
4. Each document takes the own-prediction branch with `p_sm=0.5`, independently drawing input depth `d~Uniform{1,…,K−1}` from a dedicated document-indexed stream. The first detached prediction advances sampled-hidden fields with `η=0.5`, reusing matching's all-hidden prediction when inputs match. Further prefixes invoke the shared detached `step` and full revisable `advance(...,0.5)`; softly shown and wrong fields may change, exact supplied fields remain fixed. Completed documents keep their state without disconnecting active document slots. Other documents retain corrupted input.
5. One attached pass optimizes clean known target likelihood with weight1, plus independently valid auxiliary losses.

Because all unsupplied known targets remain scored at every `t`, their target set does not shrink as `tN`. `1/t` would have infinite expectation under uniform `t` and is not used. The 15% all-hidden atom deliberately emphasizes the first extraction step; task-specific rates and kernel are engineering defaults, not paper-mandated optima.
### Prior proposal rollout

Extraction starts unsupplied fields hidden and runs K=4 shared steps. Each step draws40 positive-conditioned proposals per slot via shared document Z16 followed by legal local token/byte paths. These proposal draws prevent EMPTY starvation but are not a sample-path probability feature or exact positive raw-marginal promise. Pool every distinct valid raw tuple and EMPTY; no gold, independent-field hard commitment or early score pruning enters the state.

### Prior identity, conversion and acceptance

Native identity is model `multilingual_semantic_relation_soft_diffusion_z16_v8`, learned output `text_conditioned_relation_definition_projection_v9`, selection `gpu_circuit_final_event_empty_log_odds_v5`, objective `document_corrupted_gold_detached_prefix_denoising_v5` and RNG `document_occurrence_step_slot_sample_corruption_depth_v3`. Native v7 imports require immutable-output `--source-kind empty-depth-bias`, retaining old parameter IDs/payloads, Adam moments/local clocks and complete resume bytes while adding only four zero parameters and zero moments. Historical prefix-policy conversion is superseded, not an alternate native loading path.
```sh
migrate_soft_diffusion --source V6_RAW_BUNDLE --output NEW_V7_BUNDLE --source-kind raw-resume
migrate_soft_diffusion --source V6_AVERAGE --output NEW_V7_INITIALIZATION --source-kind averaged-initialization
```

Input bundles remain immutable; output must be a separate new directory. Copy semantically compatible parameters and valid raw-resume moments; row0 of the old step table becomes `step_bias`. Initialize visibility/evidence/graph parameters explicitly and omit removed scorer/history/strength tensors and moments. Record exact source kind and optimizer treatment in migration provenance.

Averaged weights are initialization, not exact optimizer resume: use explicit fresh optimizer state rather than stale copied moments. Preserve applicable data cursor, RNG and schedule values, with source-kind semantics stated. No converter starts a service or training run. First-step equivalence requires a source-matched numerical check and is not asserted here.
1. Full-support state normalization, legal token/byte-pair marginals, separate inactive/positive NONE mass, exact-zero absent visibility and finite learned visibility/evidence gradients.
2. Supplied exact fields stay fixed while wrong unsupplied states remain revisable; endpoint ignorance/EMPTY sends no evidence; fresh weighted partitions match independent finite enumeration.
3. Training and extraction call the same state/step path without time input. Complete graph messages respect document boundaries; perturbing another slot changes the intended conditional when interaction is active. Initialization alone is not completion.
4. Detached all-hidden matching/inventory, corrupted gold and detached own-prediction hidden-field advance feed one attached clean-target likelihood with weight1. Softened/wrong targets remain included, partial unknowns are not EMPTY, and valid auxiliary masks/encoder gradients remain.
5. Four-step40-draw pooling plus legal final modal candidates, last-circuit event scoring, EMPTY competition, winning-slot maximum odds/probability semantics and duplicate invariance. Impossible supplied draws must not produce NaN or fabricated positives.
6. Dynamic relation inventories, isolated definition encoding, permutation/packing and native schema aliases retain their actual value/gradient paths. Freeze includes source/definition encoding and its projection. Public evidence stays separate from state and fact scoring.
7. Strict v7/objective/RNG loading and explicit separate-output migration: compatible raw parameters/moments retained, new/removed state recorded, row0 bias conversion, fresh optimizer for averaged initialization and immutable source evidence.
| K4, draws40, document Z16, default circuit states64 | Initial execution/capacity choices, not measured quality optima |
| `η=0.5`, `p_sm=0.5` | Shared damped reverse update and hidden-field own-prediction exposure |
| `P(t=1)=0.15`, otherwise uniform `t`; shown `1−t`; sharpness0.3..1; wrong0.1 | Versioned corruption law, not binary model-state masks |
| Denoising weight1 | All known unsupplied target events remain scored; no hidden-share `1/t` compensation |
| Five circuit variables / nine input components | Relation plus four token/byte endpoint representations, not extra independent fields |
