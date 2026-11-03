# Production text-conditioned triplet diffusion and historical measurements

## Decision

The production extraction head is **GPU sampled-pool whole-triplet diffusion with runtime text-conditioned relations**, using the retained encoder for both source text and relation definitions. Every slot proposes complete `(subject raw span, relation, object raw span)` values throughout ten revisable rounds. Relation identities are graph/data metadata, not learned classifier rows; every round consumes the same current-call semantic vectors `[R,H]`. Persistent GPU tensors retain all distinct valid tuples plus one EMPTY per owner. Recurrence uses detached own-circuit signed field evidence only; the whole-triplet MLP scores retained history only after the final proposals. There is one weighted Codpula with a shared document latent, not a second state circuit or a CPU proposal/feedback implementation.

Final decisions use running `(5H+9)→4H→H→1`, with two SiLUs and cached local context before the first. At H512: **2569→2048→512→1**, bias-free pair projection **1536→2048**, native public evidence **H512**. Endpoint reuse/comparison/migration/focused gates/real CLI and **actual saved 923/924 plus independent four-parameter learning proof passed**. **Keep 2048 running and measure F1 first. Current expressivity is likely enough in the user's judgment; future 4096→1024→512→1 replaces historical 3500→1024→512→1, remains unauthorized and is not automatic.** Width/admission alone prove no quality gain. The circuit remains full-domain proposer/all-round likelihood learner; only final alternatives plus EMPTY receive MLP scores.

There is **no pre-decision mention top-K, entity inventory, 32-entity cap, all-ordered-pair expansion, separate relation-only phase, top-eight feedback list, probability-floor evidence formula or SLERP input**. Remasking is removed entirely: no energy head, subset sampler, ranking/comparison forks, warmup, exploration, cosine counts or visible/hidden tuple input. Positive evidence and all-round own-evidence gold likelihood provide the recovery path.

The sections below specify this replacement contract and its required checks. §1 separates the completed checkpoint168 native54 rescore from historical frozen continuation measurements of old-head weights. Larger-cohort quality, training latency and current peak memory remain **unmeasured**; only executed gates establish implementation acceptance.

The retained source architecture now has one forced local policy: `dre_attention::LOCAL_ATTENTION_RADIUS=24`, used by pure local attention, hybrid relay-local reads and the H2 span prior. A source query has at most49 same-document local keys; hybrid queries additionally normalize over all16 own-document relay keys. Tile32 halo overfetch does not enlarge that support: forward and all Q/K/V adjoints enforce exact per-query distance/document masks. Padding outputs and gradients remain zero with nonfinite physical padding.

Q/K/V/O projections, tensor shapes/IDs, eight heads of width64, rotary4096, mixed-precision boundaries, Kron/HOLA, schedule and tokenizer are unchanged. Radius24 nevertheless changes pretrained encoder/prior outputs: it is not output-equivalent. Historical radius128 bundles are invalid for native loading and the sole selected-width converter; their procedures are no longer shipped. Checkpoint168 measurements below predate semantic conditioning and combine terminal-decoder/radius changes rather than isolating them.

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

### Runtime semantic inventory

`OntologyConfig` carries ordered canonical `labels`, `no_relation` and `relations: Vec<RelationDefinition>`. Each definition has `id`, `name` and `description`; IDs are unique/nonempty and match `labels` exactly in order. Names and descriptions are nonempty. NO_RELATION is explicit, with stable name “No relation” and description “No relationship is asserted between the directed subject and object.” Its index identifies the circuit's EMPTY branch, but it has no special learned row.

The tracked audited ontology at `data/ontology_constraints/canonical_relations.json` contains529positive canonical identities plus EMPTY and941native positive aliases. Approved same-property merges share canonical definitions; source-native P17/P450 exceptions and29KLUE identities remain distinct. Native source names and canonical IDs never enter the neural definition text. `OutputSchemaConfig.labels` stays native and `label_mapping` explicitly maps every alias, including NO_RELATION, to a canonical ID. Missing mappings, duplicate canonical targets within one schema, wrong source aliases and conflicts with audited metadata reject. Raw gold/evaluation records remain native; current model indices are resolved only at the model boundary and named-schema outputs return native aliases. Canonicalization does not create negative supervision for unrated assertions.

`RelationExtractor::encode_relations` tokenizes `name + "\n" + description` with the existing tokenizer and encodes each definition as its own isolated document. Packing may share physical rows but not attention/document context. Masked mean pooling of final valid token states followed by attached per-vector RMS normalization to0.02 yields `[R,H]`. Definitions exceeding the existing encoder token limit reject rather than truncate. There is no new pretrained encoder, label-ID token, detached training cache or learned table indexed by relation identity.

Definition encoding runs once per physical training batch or extraction call and is reused by all ten rounds and the final scorer. Runtime R comes from these vectors, not `TripletDenoiserConfig.labels` or `JointCircuitConfig.relations`. A bias-free shared `[H,H]` relation compatibility projection gives `logits(q,r) = project(hidden_q) · relations_r / sqrt(H)`. A bias-free shared `[H,K]` circuit projection supplies relation/state leaf weights. Previous relation marginals enter neural feedback as `p(R) @ relations`. The final tuple MLP consumes the selected semantic vector in its existing relation-feature block; `tuple_input[5H+9,2H]` and the separate H-dimensional public-evidence head remain unchanged by the new additive local-text projection. Duplicate unary features concatenate hidden, subject, object and `p(R) @ relations`, giving4H rather than a label-wide feature.

Named native schemas and `Extractor::extract_mode_with_ontology` use one prepared-ontology/extraction path. CLI `--ontology FILE` supplies the same `OntologyConfig` JSON and is mutually exclusive with `--schema`. A supplied inventory can change R or introduce unseen directed relation definitions without replacing weights or changing learned shapes. It includes the stable EMPTY definition, emits its supplied IDs, rejects conflicting redefinitions of configured IDs/native aliases, and does not infer native graph constraints from arbitrary caller-chosen IDs. Definition order sets transient current-call indices only; equivalent names/descriptions produce the same semantic encoding independently of alias/namespace.


### Persistent state

Each logical owner retains a GPU candidate tensor containing raw coordinates, token/byte encodings, relation and validity. Sixteen complete positive-conditioned proposals per round give at most160 positive tuples over ten rounds; EMPTY is present once, for at most161 distinct candidates per owner. Deduplicate by full raw tuple identity within the owner, not by individual fields. Invalid/padded/cross-document proposals do not enter the pool.

Previous weighted relation marginals, positive-branch endpoint/byte joint marginals, uncertainty statistics and temporal marginal overlap stay on GPU, detached between rounds. There is no tuple mixture, chosen tuple, integer repeat-center state, per-round candidate download, host scorer or host recurrence state. Immutable source metadata may be precomputed once on CPU and uploaded.

Allocation-metadata exceptions permit GPU whole-pool span grouping and compact span-ID pair grouping to return their unique-count scalars to size CUDA tensors. Candidate coordinates/raw spans, scores, marginals and feedback records remain on GPU; these scalars are not a host candidate source or a CPU scoring/recurrence path.

Production capacity is `next_power_of_two(max(256,ceil(T/2)))`, independent of gold. M16, shared Z16 and ten rounds remain fixed execution choices. Multiple labels on an ordered pair consume different slots; gold capacity overflow is an error.

Pointer and evidence query–source scores and source-valued feedback expectations
execute as one document-grouped GPU operation with an exact VJP. Source-context
integer maps group the existing queries by owning document and token-length
bucket, pack operands on GPU, call the existing native batched GEMM, and scatter
back to the unchanged physical axes. Original masks and query-missing behavior
still apply; NONE remains globally indexed and shared once per physical row.
The source adjoint reduces NONE over the full row rather than summing BF16
document-local partials. No host candidate copy, per-document neural dispatch,
learned tensor change or alternative numerical precision policy is introduced.

### Full round

1. Encode source and isolated relation definitions once and cache document-local reads/priors. Reuse the resulting `[R,H]` inventory for ten rounds and final scoring. Construct the round input from current slot/query identity and previous GPU field expectations. The self-only graph is not neural cross-slot communication; the shared root provides probabilistic coupling.
2. Score the supplied runtime inventory through shared semantic projections, applying the requested native schema's domain when present, and score all whole-source endpoint/conditional legal byte domains. Source, document, schema and supplied-span masks remain authoritative.
3. Build continuous soft evidence from the detached previous weighted marginal probabilities and learned bounded signed strengths; recompute the current weighted circuit without multiplying the previous posterior into it again.
4. Draw sixteen complete proposals as `q(Z|e) p(tuple|Z,e,R!=EMPTY)`, followed by legal conditional bytes and invalid-proposal rejection, with replayable document-occurrence/round/logical-slot/sample/channel keys. This prevents EMPTY starvation but is not exact positive raw marginal sampling; EMPTY remains in the scored pool and full-domain likelihood.
5. Canonicalize and validate raw UTF-8 spans on GPU. Append every distinct valid complete tuple to its owner's persistent pool; never inject training-only gold or truncate retained alternatives by their current score.
6. Only at round ten, evaluate retained raw events' final own-circuit log probabilities on GPU, summing equivalent token/byte encodings, local states and document-root explanations. Detach the probability branch **before** evaluation and append the unchanged scalar to the final tuple MLP. Score all retained candidates and EMPTY; never prune by earlier scores.
7. Intermediate rounds detach only circuit marginal/statistic/byte-evidence tensors. Continue every slot through all ten rounds. Source-known labels remain immutable uploaded supervision, never proposal/history/recurrence inputs.

After round ten, materialize the final retained inventory once for document-constraint selection. There is no exhaustive positive raw-tuple mode search, including at the last round, and no legacy exact-mode switch. A valid tuple never sampled cannot be selected.

EMPTY means `R=NO_RELATION` with endpoints and bytes marginalized; incoherent positive proposals are invalid, not fabricated EMPTY targets. Endpoint evidence applies only to the positive branch. Full-domain circuit gold likelihood and own-EMPTY-relative candidate score supervision remain separate from the sampled inference support.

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

The existing signed-strength map remains `s=6*softsign(z-1)+3`, with fixed range `(-3,9)` and zero output at initialization. The three `(H+8)→32→1` family networks and all serialized tensors/ParamIDs are reused. Continuous field evidence is now `log L_f(v)=s_f*(p_previous,f(v)-1)`, using detached exact previous own-circuit marginals rather than one chosen center. Positive strength favors prior probability mass; negative strength encourages alternatives without turning legal values into hard exclusions.

The eight metadata inputs retain their shapes: GPU temporal marginal overlap, round, previous marginal maximum/entropy, circuit certainty, document-root entropy/maximum and log domain size. Circuit certainty is the mean of the existing nine field-marginal maxima, not joint-event probability, calibrated correctness or MLP confidence. Strength networks remain contextual through hidden state and circuit field embeddings; no MLP score/tuple mixture enters those inputs. Equivalent raw boundaries and supplied observations retain legality semantics. Byte evidence and conditional integration stay on GPU.

Relation input includes NO_RELATION and uses the semantic expectation `p(R) @ relations`, not a learned label table. Endpoint/byte inputs use positive-branch **joint** mass `P(R!=NO_RELATION, field=value)`, not conditionally renormalized mass or dummy EMPTY endpoints. Their absent-value uncertainty includes EMPTY. Endpoint evidence is applied only on the positive branch, so it cannot change unnormalized EMPTY mass.

The nonlinear tuple representation preserves complete joint identity for final scoring and public evidence. It is not a recurrent mixture: `tuple_output`, `chosen_gate` and its tenth contextual output are removed. Signed soft masking and exact circuit field expectations provide the only previous-round evidence/input paths.

Fresh-model field gates/context outputs start zero. Selected tuple input is `[5H+9,4H]`, bias `[4H]`; its final scalar row consumes final own-circuit complete raw-event logP and its relation block the selected runtime semantic vector. First preactivation is `z=tuple_input(x)+pair_context_input(c)` for tuple features x/local summary c; the feature is `SiLU(tuple_hidden(SiLU(z)))`, hidden weight `[4H,H]`, bias `[H]`. This H-dimensional feature feeds `scoring_output[H,1]` and separate `evidence_output[H,H]`, preserving native H512 evidence. Existing nine-output contextual gates and document-local exact-byte geometry/zero EMPTY geometry remain. §7 specifies the explicit preserving learned2H→4Htransform; no output head is widened.

### Local supporting text and shared pair computation

The local input uses existing attached final source states `h_final`, not another encoder or a replacement for whole-document context. Order the two inclusive token spans physically, irrespective of subject/object role. Concatenate three H-dimensional means: up to24tokens before the earlier mention, the full exclusive gap between disjoint mentions, and up to24tokens after the later mention. The flanks reuse `dre_attention::LOCAL_ATTENTION_RADIUS=24`; there is no new radius setting or gap truncation.

More precisely, for document token bounds `[d0,d1]` and inclusive mention spans `[ss,se]`, `[os,oe]`, let `left=min(ss,os)` and `right=max(se,oe)+1`. The half-open intervals are `[max(d0,left-24),left)`, `[min(se,oe)+1,max(ss,os))`, and `[right,min(d1+1,right+24))`. A gap with upper bound no greater than its lower bound is empty, so adjacency, overlap and containment give zero gap. Any empty interval gives a literal zero mean. Both spans must belong to the same packed document; EMPTY, invalid and cross-document pairs give all-zero summaries without leaking invalid negative addresses or nonfinite padding through gathers. Subject/object direction still comes from existing role-specific features; swapping the roles reuses the same physical-order context.

`TripletSourceCache` lazily builds a document-reset GPU prefix from its attached source states when a tuple scorer or public-evidence consumer needs it. Each document starts a fresh sum, avoiding cancellation against another packed document's prefix. Indexed prefix differences compute the range means. Streaming training reconstructs this cache from each round's detached `require_grad` source leaves, never sharing an attached prefix or consumed graph across separate backwards. This adds no source encoding pass.

For the final scoring union, GPU sort/group/inverse maps key each physical-order pair by sorted compact source-span IDs, not a fourth-power global-token key. Pooling and bias-free `[3H,4H]` projection run once per unique pair, with zero summaries for EMPTY/invalid records. Integer pair IDs restore results across owners, relations, swapped roles and replay tiles; directed tuple identity and raw geometry remain distinct. Native public evidence also projects the complete record union once before tiling. Local text affects scoring/evidence only, not recurrence, masking, proposals or annotation semantics.

On **fresh models**, `pair_context_input.weight` starts exactly zero and can receive a nonzero weight gradient immediately; its own source adjoint starts zero. The selected checkpoint migration is different: it duplicates the **trained, nonzero** source pair projection, never zeroes it. Source-gradient/function-preservation checks must therefore include learned nonzero pair weights; zero-init parity alone is insufficient.

The raw-event logP feature is numerically current but read-only to autodiff. Stop-gradient belongs before the GPU raw-event evaluator so the feature branch does not record a duplicate raw-message tape; detaching only the evaluator output would retain the unwanted construction cost. The appended MLP input row remains trainable with respect to its weights. Full-domain likelihood continues to train circuit/encoder parameters, and ordinary MLP source/tuple-feature paths remain attached. This is a gradient-lifetime decision, not a new tensor layout, migration or measured performance claim.

At final scoring, GPU validity selection packs live records before event likelihoods or neural scoring. Owner/raw-tuple grouping shares one retained/supervised inventory, with inverse maps excluding gold-only records from inference. Canonical `(source row, token start, token end)` grouping shares span encoding/source projection. Endpoint identity then includes compact span ID and **exact float bits of every representation-changing geometry field**. Geometry enters **before SiLU**, so token-identical raw-byte aliases with differing geometry must not share an endpoint activation. GPU exact grouping—not lossy float-to-int casts or hash-only merging—builds one shared native endpoint-feature bank. Subject/object projections use their distinct weights and only their own unique endpoint subsets.

Union-wide replay gathers role projections, pair projections, slots, document/relation projections and numeric features; tiles recompute only remaining tuple/scalar work. The VJP scatters/sums role/pair adjoints into the same caches across **all** `MAX_REPLAY_ROWS=8192` tiles, followed by one native attached-cache backward through endpoint SiLU/geometry, role weights, span network and local pooling/projection. The superseded per-record endpoint activation/projection/VJP and per-record wide projected-context bank are removed. Native public evidence shares endpoint/local-feature math and remains H512. Source/definition adjoints join the existing one-encoder backward; attached graphs are round-local, never reused after consumption. Only allocation-sizing unique counts return to the host, not candidates/scores/grouping values. Assignment uses detached scores, supervised gathers retain gradients, and logP stays read-only.

Partial-negative membership selects complete event groups on GPU before computing their probabilities. Excluded groups do not build likelihood graphs. Selected raw events retain every equivalent alias. Indexed event leaves, owner-transition message steps, byte-point factors and alias reductions use batched GPU operations with grouped source/owner adjoints rather than per-event transition copies or chains of host-submitted scalar operations.

Byte factors select live point requests before sorting, then group by `(owner, field, token)` on GPU before record tiling. Each unique conditional distribution is normalized once; point probabilities return to their original positions, with invalid requests remaining -inf. Grouped backward writes query/source adjoints without a unique-condition-by-class temporary bank. Raw role evaluation contracts each end alias once, then forms coherent start/end pairs for cheap addition and reduction; it never repeats the K² contraction per pair. Non-Cartesian supplied membership and endpoint ordering remain exact. Initial circuit matching and final scoring share the same raw-event evaluator and immutable annotation inventory; initial matching requests root ratios only, without MLP/SP2 preparation. Final matching reuses the scorer's ratios, summing distinct raw aliases with log-sum-exp. Token-only pointer weighting remains separate when its coefficient differs from one.

Known-positive supervised event tiles omit the impossible EMPTY contraction; known-EMPTY tiles omit the positive contraction. Unconstrained EMPTY endpoint messages reuse prepared source messages. Partial or mixed branch observations retain both required contractions. When transition adjoints are requested, the indexed-message normalizer adjoint reduces that existing result instead of recomputing every transition score.

Circuit leaf normalizers, marginals and grouped gradients traverse immutable hard domains: schema-allowed relation IDs, owning-document tokens plus NONE, and NONE-only missing queries. These CSR layouts keep global coordinate IDs and dense external output shapes, and never filter by probability size. Own and supervised circuits share endpoint leaves and prepared endpoint/EMPTY messages within one round; relation weights, relation emissions, slot/root masses and cavities remain distinct. Supervised zero-exposure relation replacement is preserved. Decisions use untracked views of prepared values rather than recomputing the same circuit. Hard-domain caches contain only integer layouts; prepared autodiff graphs remain round-local.

Leaf sampling reads selected state/class scores directly from detached source banks. A plane-parallel GPU pass computes each draw's compensated normalizer into `[BQ,S,2]`; a second pass rereads classes and selects by ascending FP32 cumulative probability. A source/state-major table preparation keeps class reads contiguous without expanding the table across queries and draws. Relation draws add the selected EMPTY/positive backward bias after supplied-coordinate masking; endpoint draws select the appropriate branch inside the reader. The old per-draw gathered tables, full-class score/probability banks and class-expanded masks are removed. State/root/span draws still use the generic categorical operation because their score inputs are already materialized.

The direct normalizer changes the reduction schedule, not the score formula, full support, signed evidence, random keys or number of draws. The user explicitly accepted FP32 rounding differences at cumulative-probability boundaries; sampled tuples and subsequent training need not be bit-identical to the old autotuned reduction. Per-class compensated additions, strict `CDF > uniform`, last-positive fallback, unsupported-row handling and upstream within-bin residuals remain unchanged.

Packed-layout metadata is shared among encoder layers: wavelet tap/inverse tables and Kron reversal indices are constructed once per required layout form. Lngram addresses and counterfactual surrogate values/adjoints are batched GPU operations. The layout cache contains immutable device data, not consumed autodiff graphs. Stable gradient-norm checks and GPU Adam remain unchanged; the unused gradient table-splitting path is removed.

Fusion integer-range creation is a direct native GPU operation with runtime integer start/step values and fixed-size thread blocks. It no longer constructs a range through fill, cumulative sum and affine operations, or materializes range values on the host. Mathematical prefix sums used for compaction remain intact.

Compaction and inverse maps write unique destinations in parallel rather than using the backend's serial rank-one scatter. Masked entries do not read or write a destination. Live byte restoration also writes unique original positions directly; its backward gathers the upstream gradient at those positions, without a scatter reduction or sort. Owner offsets use the already sorted owner inventory.

Metadata prefix sums use a work-efficient integer block scan, recurse only over block totals, and add those offsets on GPU. They preserve exact signed-I32 sums and support partial blocks and strided inputs. Floating-point source-prefix addition order is unchanged.

Indexed reverse messages share a fixed32-by32 transition tile across four event/choice rows per thread block. Contiguous cooperative loads replace strided state-lane reads when rows share the cached owner; rows with another owner read their own transition bank. Each row also prepares32 message-plus-emission pairs once per input tile/pass and shares them across its32 output-state lanes. This adds1KiB shared memory without another launch, global temporary or barrier. Both maximum and exponential-sum passes retain ascending input order and compensated arithmetic. Partial tiles keep every thread at shared-memory barriers; no state-square event copy is allocated.

Local-normalizer backward computes each legal point/state coefficient and upstream product once when both input and table gradients need it. A fused producer computes the input gradient and writes its already-rounded adjoint terms into a temporary tile of at most64MiB; the table gradient consumes those terms in original owner order, without repeated owner, support-statistic or upstream lookups. Absent states store literal zero without multiplying the upstream, whereas supported zero coefficients still multiply NaN or infinite upstreams. Tiles are processed in order, without floating atomics or sums of partial sums. Only requested gradients are computed, and no full-domain state tensor is retained.

Each producer thread owns one legal point and sums states in ascending order. A padded shared-memory transpose writes32-state tiles with adjacent threads writing adjacent adjoint terms, without assigning an entire warp to one point's serial sum. Partial point/state tiles keep all threads at barriers. High-only gradients allocate neither the shared transpose nor adjoint-term scratch.

CUDA generic elementwise operations and matrix multiplication use native GPU kernels. Fresh production compiler records contained hundreds of genuinely different small fused programs, not document sizes baked into addresses; reducing the fusion-operation limit would leave most of that compilation work. Subsequent real updates also spent substantial first-seen time compiling and tuning compound matrix graphs with different operation and output-buffer counts, even at identical matrix geometry. Native matrix autotuning keeps its existing shape/layout/dtype keys, supported candidates, cache namespace and precision; only graph-dependent compound fusion is removed. Reduction, broadcast-reduction, NHWC relayout and custom circuit fusion remain enabled, and Vulkan's providers are unchanged. Native execution can increase launches and intermediate memory traffic. Production-update timing, not compiler-record counts alone, determines acceptance.

Circuit marginal/statistic/byte state and discrete candidate IDs detach between rounds; field embedding/gate paths remain trainable where consumed. Final scorer operations remain attached only to final loss. Gold never enters inference history or own recurrence. Scheduled relation-gold conditioning stays in the supervised circuit fork; the own circuit supplies proposals, marginals, recurrence, final logP and scorer matching.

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
Targets are source-known gold triplets, preserving multiple relations per ordered pair and coherent exact alias alternatives. Initial detached Hungarian matching and deterministic improving moves/swaps use only the coupled circuit positive/conditional-EMPTY objective. This assignment stays fixed for all ten rounds of circuit/evidence/auxiliary loss and scheduled supervised relation conditioning. At round ten a separate scorer assignment uses the final own circuit plus the own-EMPTY-relative scorer term, with circuit1/10 versus once-only scorer weighting. `without_autodiff()` selects the gold-free own circuit; final rematching never retargets the old gold-conditioned circuit fork. Known-false comparisons are assignment-independent. Four best unary alternate slots plus the current assigned slot form sparse local refinement support, not inference proposal pruning or globally exact matching. Gold aliases remain ephemeral training-only candidates.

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
semantic expectation `p(R) @ relations` and geometry feature contract. Its unary
input is4H: hidden, subject, object and semantic relation expectation. At the
training detector call, detach the **whole duplicate base**, not only R:
duplicate BCE trains detector parameters only, with no gradient into source
span features, query hidden state, relation vectors or the shared encoder.
The caller detachment defines this auxiliary's gradient contract. Pair-context
conversion preserves the entire duplicate detector and its optimizer state.

Only at round ten, let `s_q(c)` be final MLP energy for owner q and `a_g=logmeanexp(s_q_g(alias))` over deduplicated gold aliases under the separate final scorer assignment. Scorer loss is `mean_gold softplus(s_q_g(EMPTY)-a_g) + mean_known_false_history softplus(s_owner(c)(c)-s_owner(c)(EMPTY))`, with separate denominators and connected zero for empty groups. Multiply by `candidate_score_loss_weight` (0.1) and average logical documents once, **without1/10**. Unknown/other-known positives stay masked, including on matched owners. There are no absolute EMPTY labels or exhaustive spare-EMPTY scorer terms; `empty_loss_weight` remains circuit-only. Ownerwise score shifts cancel. Gold aliases remain training-only, and final own-circuit logP never uses the supervised relation-gold fork. Earlier scorer loss metrics are exactly zero.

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

Inference stores source cache, one encoded runtime relation inventory,
deduplicated raw candidate history and latest feedback. With detached recurrence,
backpropagate each round's attached loss, accumulate gradients, then update once
per logical batch. Each round uses fresh detached `require_grad` relation leaves;
accumulate their adjoints across every consumer, then perform one surrogate
backward through the attached definition-encoder graph. Source-output and
source-only prior adjoints follow the same discipline. The shared encoder
receives both source and definition gradients when unfrozen, and neither path
trains it when frozen. Do not retain ten encoder graphs or repeatedly backward
through one consumed graph. Compare the actual production objective, including
every auxiliary, to the retained-all-round value/gradient oracle. Discrete draws,
matching, output dedup and entity grouping have no assumed gradient.

The lazy source prefix and projected pair cache belong to the current round's
source leaves. Replay scatters shared pair/span adjoints into one native cache
backward; accumulate the resulting source-output adjoints with the other
round-local consumers before the one source-encoder surrogate backward. Public
evidence uses the same local summaries and contributes attached source/pair-weight
gradients without retaining a previous round's graph.

## 5. Final triplets produce entities and aliases

After round ten, use the shared MLP scores over each owner's complete retained GPU pool plus EMPTY. Materialize that final inventory only once for the existing host document-constraint selector. No exact full-source positive-mode proposal is added. Full circuit likelihood support does not mean exhaustive MLP search: a valid tuple never proposed cannot be selected.

Filter raw/source/schema legality and trusted unary `allowed_positive_labels` **before** candidate competition. Maximize the sum of shared candidate energies with exactly one positive candidate or scored EMPTY per query, subject to document constraints and exact/learned duplicate exclusions. A legal runner-up can replace an illegal winner, and alternatives can resolve cross-query conflicts. Ties prefer EMPTY and then deterministic raw tuple identity. SameEntity groups/duplicate scores never invent a raw span, predicate or second relation pass.

First test the independent per-owner shared-score maximizer for feasibility. A feasible result attains the document's additive upper bound and therefore proves an exact optimum regardless of component size. Only conflicting selections enter finite enumeration within existing component/assignment budgets; otherwise report the size/assignment limit and run deterministic feasible coordinate improvements over every legal alternative, never claiming global MAP. Proposed-mode unobserved alias interactions conservatively form one component. SameEntity/Duplicate scores are evaluated lazily for actual trial assignments (at most Q facts/2Q distinct endpoints), not eagerly over the candidate-pool square. New raw spans are compared only with active mentions; alias grouping uses cached positive edges rather than rescanning cached negatives. Duplicate comparisons use actual relation/subject-group/object-group indices and reject exact duplicates before neural work. No arbitrary alternative pruning or dense `[Q,Q,C,C,H]` graph is introduced.

Prepare source-span vectors and normalized Unicode metadata once per mention. Intern exact, casefold and acronym identities once; retain sorted Unicode-scalar trigram sets as compact GPU rows. Requested pair features use GPU comparisons and set intersection with the same lexical definitions as training. Do not construct a CPU feature row for every pair of spans in the retained inventory. Cache duplicate unary projections only for facts touched by requested duplicate checks. A selection trial may submit newly needed pair work, but cached pairs are never rescored and unselected intermediate mentions cannot connect the selected alias graph.

When extraction diagnostics are requested, expose the already-materialized retained facts, unary legality, own EMPTY scores and selected pool indices without rerunning the model. Fixed-checkpoint diagnosis can distinguish absent exact proposals, unary rejection, own-EMPTY ranking, within-owner competition and final projection losses. This diagnostic does not change candidate admission or selection thresholds.

Derive the entity inventory only from selected grounded relation endpoints. Aliases may group exact source mentions but cannot rewrite the selected fact's own bytes. Isolated entities with no final relation are not emitted. Public evidence is projected only after an alternative is selected.

`raw_score` remains the complete raw-tuple union-event circuit probability, not the MLP energy or calibrated correctness; public `fact_probability` and calibrated `confidence` remain omitted. Diagnostic `SlotReport.candidate_score` separately reports uncalibrated shared MLP energy. Never infer a probability from a scalar energy without a defined calibration. JSON evidence and native scoring retain each fact's own exact grounding.

Extraction prepares the retained H2 all-source token priors and span-feature cache once from the immutable encoder output and reuses them across the ten rounds. These priors do not decode or admit mentions, restrict tuple support, or construct an entity inventory.

### Validation and checkpoint selection

Routine production validation executes proposed mode only, with a default interval
of 24 optimizer updates and the unchanged complete native selection. Standalone
provided diagnostics remain available but are not implicitly run during training.
Native resume accepts cadence and output-location changes while preserving optimizer, schedule, RNG and loader state; seed, encoder freeze state, learning rate and other experiment options stay strict. It records accepted options through native Rust serialization.
Selected manifests identify model `multilingual_semantic_relation_triplet_diffusion_z16_v5`, learned-output `text_conditioned_relation_cached_endpoint_scorer_v8`, selection `gpu_retained_tuple_pool_semantic_relation_final_mlp_v4`, objective `document_joint_all_rounds_final_relative_scorer_v3` and feedback `circuit_signed_field_evidence_only_v3`.
Selected-width conversion leaves candidate policy unchanged and copies resume JSON byte-for-byte, including best/latest F1. Native resume retains metrics when its existing policy comparison permits; changed model/learned-output identity alone does not reset them. The general native rule still clears only best/latest F1, logging previous scores, if candidate policy differs or is absent. Historical best weights stay immutable.

### Remaining support and optimization limitations

- Candidate selection is exact only on retained inference-available alternatives when its budget permits. It cannot score the full source tuple domain exhaustively or guarantee optimal F1.
- Matching is a sparse deterministic improving local search against the coupled/scorer objective, not a globally optimal permutation search.
- Partial-source complement supervision still excludes rated raw events rather than an annotation-complete false-event union. Unknown assertions remain unknown.
- Conservative proposed-mode alias interactions can exceed the default component budget; reported approximate selection is expected, not hidden exactness.



## 6. Measured costs and unmeasured current behavior

The scorer-only comparison below establishes synchronized cache/forward/backward cost on real retained pools, not full-training throughput, encoder/capture cost, whole-process peak or quality. Complete work still includes encoding, ten-round proposals/circuit likelihood, final event aliases, scoring and document constraints; deleting intermediate scoring alone is not a measured end-to-end speedup.

Executed historical costs remain in §1 and [the historical head-cost report](benchmarks/triplet_head_cost.md). The checkpoint168 exact-terminal/radius24 native54 inference took879.2556s wall time with four document streams; those weights/decoder are not this candidate-pool policy. Historical packing results do not establish current fit or throughput.

Archived failure evidence under `dgx-christos:/home/christos/dre-scratch/triplet-runs-failure-20261029/` records a273,678,336-byte (261MiB) allocation failure for an eight-document objective, followed by a B4/T768/Q512 replay and a strict native-vs-U8 Boolean readback mismatch. That log establishes neither a saved current-policy update nor a current peak. It is provenance, not permission to rerun the failed workload or a54-document rescore for this cutover.

### Completed real retained-pool GPU comparison

Same trained checkpoint922, source/geometry/retained records per variant; two warmups and three synchronized measured repetitions per shape. Total is warmed median **cache construction + forward + all source/weight backward**. Cache work includes span/endpoint/role/pair/slot/relation/document construction, not just the last matmul. Source/definition encoding and ten-round pool capture are excluded.

| Real case | 1024→512→1 | **2048→512→1 selected** | 3500→1024→512→1 |
|---|---:|---:|---:|
| Small:261tokens /17,417records | 0.401037s /1,104MiB | **0.499026s /1,104MiB** | 0.919481s /1,652MiB |
| Medium:550tokens /36,881records | 0.892300s /1,652MiB | **1.471638s /2,200MiB** | 1.991947s /2,748MiB |
| Long:2,188tokens /93,361records | 2.660473s /7,132MiB | **3.513375s /8,497MiB** | 5.980660s /11,428MiB |

Cells are total seconds / maximum reset **allocator-backing MiB** across measured repetitions. Backing includes preexisting baseline and reusable reserve: not live-used bytes, incremental scorer allocation, external process/device memory or physical whole-training peak. No full-training fit or quality result follows. Cache/forward/backward component timings are in [PLAN](../PLAN.md#completed-real-pool-capacity-comparison); evidence is `.agents/endpoint-scorer-20261103/capacity-summary.json`.

| Case | Unique token spans | Exact endpoints (union) | Subject endpoints | Object endpoints | Unique pairs | Slots |
|---|---:|---:|---:|---:|---:|---:|
| Small | 2,271 | 2,924 | 1,567 | 1,981 | 6,831 | 256 |
| Medium | 6,609 | 7,445 | 2,798 | 5,880 | 18,436 | 512 |
| Long | 59,406 | 63,995 | 20,579 | 47,177 | 83,446 | 2,048 |

Each pool is one document/batch with 530 relations including EMPTY; unique caches include the zero sentinel. Role subsets overlap and raw geometry makes endpoint/token-span counts differ. The earlier blanket **1.3× expanded-cost** claim was invalid. 2048 is deployed; the 3500 shape/results above are retained **only as historical comparison**, not the future capacity option.

Historical 3500-minus-2048 scorer-pool cost is **0.420454s small / 0.520309s medium / 2.467285s long**, establishing no whole-update slowdown/doubling or superior overall return from 2048. **Keep 2048→512→1 running and measure F1 before considering 4096→1024→512→1.** The user expects current expressivity is likely enough; that is a judgment awaiting F1, not a measured conclusion. A possible preserving design duplicates 2048 first-layer/input-pair channels to 4096 (8H, divisible by 128), then adds a 1024-wide paired `[V,-V]` layer and `[I;-I]` map to 512. `SiLU(z)-SiLU(-z)=z` recovers the original preactivation before its existing SiLU, keeping the final 512 feature and native evidence interface. This needs its own authorized strict conversion/admission; no current command/flag offers it. **Cost is unmeasured**; expected above the measured 3500 variant because the first layer is wider, but that remains a reasoned estimate, not GPU evidence. No automatic expansion.

Five actual-CUDA endpoint-cache gates passed: independent native/byte-alias/backward **12.458s**; geometry bits/role gradients **2.500s**; EMPTY/invalid/bounds **2.629s**; rectangular 3H first width **8.872s**; streamed pair/definition/source adjoints **70.358s**. Endpoint build 390.713s, probe 640.646s. Selected H4/H512 gate **20.965s**, native/replay **15.664s**, checkpoint 922 migration **12.783s**, options export **2.993s** and four-class/21-token CLI **52.779s** passed. Independent verifier confirmed **664 unchanged model tensors/1,328 Adam moments**, exact retained IDs/payloads/scalars/clocks, four fresh resized IDs and byte-identical resume. **Saved 923/924 completed** in 317.090094/286.473029s, 8,156/8,113 tokens, 2/5 microbatches, finite losses/gradients, encoder unfrozen and advancing model/Adam. Independent saved 924 proof found all four resized parameters changed from initialized selected payloads with same IDs/both Adam moments. [PLAN](../PLAN.md#selected-width-deployment-evidence) records full update statistics and execution/accuracy/timing boundaries. Source 922 is preserved; 2048 training remains running, next validation 936. Variable batches/restart costs establish no controlled runtime delta; F1 before any 4096 decision.

## 7. File layout, tensor migration and one-model cutover

Normal production entrypoints implement one selected architecture, without a width flag. The sole converter is `migrate_scorer_width`; superseded pair-context, semantic, importer, radius, scorer and GPU-pool converters are removed. Historical behavior belongs in version history, not dormant branches.

| Location | Responsibility |
|---|---|
| `src/model.rs` | shared source/definition encoder, isolated definition pooling/RMS normalization and live tensor inventory |
| `src/ontology.rs`, `src/schema_domain.rs`, `data/ontology_constraints/canonical_relations.json` | audited definitions, native-to-canonical mappings, source domains and validation |
| `crates/dre-relations/src/triplet.rs`, `triplet_head.rs`, `pair_context.rs`, `gpu_pool.rs`, `gpu_byte_evidence.rs`, `gpu_scorer_replay.rs` | raw identities, runtime semantic compatibility/feedback, lazy source prefixes/shared pair projection, GPU tuple pool, final-only own-logP/MLP scoring and exact replay/VJP |
| `crates/dre-relations/src/joint_circuit.rs`, leaf/message kernels | one Codpula, shared semantic relation/state projection, weighted evidence, shared document root and indexed events |
| `pointer.rs` and span encoders | full-source token/byte domains, legal grounding and tuple features |
| `src/train/production_triplet.rs` and packing/RNG/checkpoint drivers | native supervision boundary, matching/losses and streamed source/definition/prior adjoint replay |
| `src/extract.rs`, `src/extract/terminal.rs`, `src/bin/extract.rs` | one prepared native/supplied ontology path, ten rounds, terminal triplets/entities/alias/dedup |
| `src/train/scorer_width_conversion.rs`, `src/bin/migrate_scorer_width.rs` | sole preserving learned2H→4Hconversion and native saved-options export |
| `src/config.rs`, native bundle/resume modules | current semantic model/policy, definitions/mappings and strict tensor/objective/RNG identity |

### Sole supported conversion

`migrate_scorer_width` accepts only native pair-context v4 `multilingual_semantic_relation_triplet_diffusion_z16_v4` / `text_conditioned_relation_pair_context_scorer_v7`, phase2 and uniform relation prior. Its learned first width is2H; the source already has runtime definitions/mappings, fixed radius24, trained local context, final-only scoring, detached own-circuit logP and circuit-only recurrence. Older semantic/fixed-label/radius128/pre-final-only bundles are not accepted and no conversion chain is shipped.

```sh
BURN_DEVICE=cuda cargo run --release --features cuda --bin migrate_scorer_width -- \
  --source PRESERVED_PAIR_CONTEXT_V4_BUNDLE --output NEW_RUN_ROOT/latest
cargo run --release --bin migrate_scorer_width -- \
  --write-resume-options NEW_RUN_ROOT/latest \
  --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json
```

Source is immutable, output a new directory outside it. Flat, self-contained checksummed regular-file bundles are required; nonregular/unchecksummed members reject. Validate tokenizer, policies, complete tensor inventory, Adam shapes/IDs/rank/local clocks and saved resume/manifest clock/freeze agreement. CUDA performs the numerical transform; no CPU model run, implicit repair or service activation/control is added.

| Parameter | Preserving selected-width transform (`w=2H`) |
|---|---|
| `denoiser.tuple_input.weight` | `[5H+9,w]→[5H+9,2w]`, concatenate learned columns `[W,W]` |
| `denoiser.tuple_input.bias` | `[w]→[2w]`, concatenate `[b,b]` |
| `denoiser.pair_context_input.weight` | `[3H,w]→[3H,2w]`, concatenate **trained** `[P,P]`, not zeros |
| `denoiser.tuple_hidden.weight` | `[w,H]→[2w,H]`, vertical `[0.5V+E;0.5V-E]` |
| Hidden bias, scalar output, native evidence output and all other parameters | Exact payloads/shapes/ParamIDs retained |

Duplicated first preactivations give duplicated SiLU activations. Balanced outgoing rows sum to the learned V, preserving final H512 features, nonzero scalar scores, evidence and source/input gradients within tested FP tolerance. E is deterministic/nonzero, varied-direction and scaled about1%of old RMS using CUDA operations; it breaks identical-channel gradient symmetry without consuming/resetting resume RNG. It is not a new loss/activation or a promise of identical future optimizer trajectories.

**Fresh ParamIDs/no inherited Adam only for the four changed-shape parameters above.** Remove only their four old states; retain every other model payload/ID and optimizer moment/scalar/local-clock byte value exactly. This includes hidden bias, both output heads, semantic projections, duplicate/SameEntity modules, field gates, encoder, priors and root coupling. The optimizer archive as a whole is **not** byte-identical. Actual H512 parameters were independently verified as **92,920,051→97,648,883** (+4,728,832).

Entire resume JSON is copied byte-for-byte, including full-width RNG/counters, loader labels/cursors, schedule, step, learning rate, options/freeze and best/latest F1. Candidate policy stays `gpu_retained_tuple_pool_semantic_relation_final_mlp_v4`; no F1/ontology/loader rewrite occurs. Native saved-options export exclusively creates a file changing only `output`; never roundtrip resume counters through JavaScript Numbers. Source checksums and transform/preservation metadata accompany the new bundle.

Target model `multilingual_semantic_relation_triplet_diffusion_z16_v5`, learned-output `text_conditioned_relation_cached_endpoint_scorer_v8`. Strict loading requires complete tensors/definitions/mappings/precision/objective/RNG identity; missing/unknown tensors or changed shape/dtype/policy rejects. Migration/focused CUDA gates/independent state verifier/real CLI/**saved 923/924 and independent four-parameter learning proof** passed. Training remains running at 2048, next validation 936. Keep 2048 running and measure F1 before considering 4096→1024→512→1; no automatic expansion. 3500 is historical comparison only.

### Historical transfer evidence

The original read-only live-header check on2026-10-29 covered all719source names/shapes/dtypes without extras or omissions at `dgx-christos:/home/christos/dre-scratch/burn0221-run/runs/exp/v10-kron-hola-9450-20261028/latest/model.bpk`. Header plus CBOR metadata SHA-256 was `71ca54b6219a3c5dccf355c78d7531a677dc3645fbc5db2753e0ac8ddd06c75a`. The separately read live manifest reported step9648, not an atomic weight snapshot because the writer was not paused. No live output, service or GPU was changed by that inspection.

The historical v10 disposition was628exact transfers and91drops; the then-new duplicate detector was not an exact transfer. These counts and the archived import test results in §12 are evidence about the retired importer, not a current tensor inventory or supported command. The completed packing experiment's628/38/91 transfer/initialize/drop counts remain in [its historical record](benchmarks/triplet_packing_gpu_plan.md).

## 8. Semantic model, exact endpoint reuse and selected-width acceptance

Acceptance uses serialized CUDA integration checks and the actual training/extraction path, not a full-model CPU run. Required evidence is:

1. Dynamic relation-count and permutation value/gradient checks across slot compatibility, circuit leaves, recurrence, final tuple scorer/replay and duplicate semantic features. EMPTY's branch identity follows its supplied index, not an assumed learned row.
2. Definition encoding isolation/packing/permutation checks, identical semantic text across native aliases and attached gradients reaching the shared definition encoder.
3. Actual ten-round streamed-versus-retained objective/gradient checks, including summed definition adjoints, final scorer and circuit projection gradients; frozen encoder receives neither source nor definition gradients.
4. Native positive/rated-negative/unknown supervision and output-alias preservation; missing, duplicate, foreign and conflicting mappings/definitions reject explicitly.
5. Real CUDA extraction through both named native schemas and supplied ontology CLI/API, with the same loaded weights accepting unseen definitions and a changed runtime R without shape reload.
6. Actual preserved-copy selected-width CUDA conversion at H4/H512 with learned nonzero pair weights: feature/nonzero-score/evidence and corresponding input/source-gradient preservation within FP tolerance; exactly four fresh IDs/no inherited states; every unaffected payload/ID and retained Adam moment/scalar/local clock exact; byte-identical resume including RNG/data/schedule/freeze/options/best/latest F1. Prove nontrivial duplicate-channel gradient symmetry breaking from E and learning of all four replacements, not just nonempty gradients. Check strict bundle rejection and native output-only options export.
7. Exact endpoint cache versus independent native oracle: raw-byte aliases, full float-bit geometry, separate role gradients, EMPTY/invalid/packed-document bounds, rectangular first width and real streamed pair/definition/source adjoints. Preserve existing physical-order/full-gap local-context/public-evidence behavior and H512 interface; replay uses one union-wide cache VJP and unchanged8192tile bound with read-only logP/circuit-only masking. The five endpoint-cache gates and real-pool benchmark in §6 are complete; they do not substitute for selected-width migration gates.
8. Real selected migrated-checkpoint CLI extraction and **two actual saved updates** with finite losses/gradients, advancing clocks and changed model/optimizer payloads, independently checking preservation and learning of all four replacements. Record startup/JIT, update costs and memory separately; no quality/speed promise or automatic restoration of obsolete paths.

Full-domain likelihood, own-EMPTY-relative scorer loss, supervised-only gold-relation curriculum, exact supplied spans and document constraints remain correctness requirements. Prepared checks and historical fixed-label results do not prove semantic cutover acceptance. Record actual test names/results, CLI outputs and saved updates separately; production continuation remains explicitly controlled.

## 9. What remains assumed

Semantic relation conditioning changes the learned representation and requires training. Trained extraction quality, current latency/peak memory, longer-shape fit and recovery rates are not established by historical fixed-label results, a successful conversion or tiny correctness checks. Q/Z/M and ten rounds are declared compute choices, not tuned quality optima. Positive support and retained alternatives permit revision but do not prove learned recovery.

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
| `R/triplet_head.rs` | `feedback_context_input/output` | `(H+40)→32→9`, SiLU, final output zero on fresh models. Selected-width conversion retains these tensors/moments exactly. |
| `R/span_prior.rs`, `src/model.rs` | Four positive H2 prior strengths: subject/object × start/end | Fresh softplus strengths start0.1; preserve trained scalars/moments. Endpoint likelihood/coverage trains them. |
| `R/triplet_head.rs` | Selected complete-tuple encoder and separate public evidence | `(5H+9)→4H→H`, two SiLUs; final H512 feature feeds scalar/evidence heads. Only input W/b and hidden W change shape/state; hidden bias and output heads are exact. Fresh logP-row initialization remains zero. |
| `R/triplet_head.rs`, `R/pair_context.rs` | Bias-free local supporting-text projection | `[3H,4H]`, zero only on fresh models. Migration duplicates learned P, never zeroes it. Full-gap/flank means pool/project once per compact span-ID pair; score/evidence losses train projection/source. |
| `R/triplet_head.rs` | Shared-root contextual coupling and document prior | Distinct fixed latent codes and zero fresh output/prior projections; NLL trains coupling. Preserve trained tensors/moments. |
| `R/duplicate_fact.rs` | Unary/pair/output duplicate MLP | 4H grounded/semantic input, unary64/pair128, fresh output zero; retain trained tensors/IDs/moments. Detached source-known BCE trains it. |
| `src/model.rs`, `R/triplet_head.rs`, `R/joint_circuit.rs` | Shared definition encoder and `[H,H]` / `[H,K]` semantic projections | Source encoder produces mean-pooled RMS0.02 vectors; trained projections are unchanged. Circuit/scorer/feedback losses accumulate definition adjoints; no learned relation-ID rows/bias remain. |

Neural-gate context retains40 metadata inputs for GPU temporal marginal overlap, previous maxima/entropies, domain counts, round, circuit certainty and root statistics. Signed-strength networks retain eight metadata inputs per field. Neither direct MLP confidence nor previous MLP-weighted hidden input is present. Statistics detach and never use gold outcomes as confidence context.

### Metric semantics

The nine-field order is R, SS_token, SE_token, OS_token, OE_token, SS_byte,
SE_byte, OS_byte, OE_byte. Per-round records include `joint_nll`,
`known_targets`, `invalid_draws`, `total_draws`, `coverage_loss`,
`candidate_score_loss`, `negative_tuple_complement_loss`, `same_entity_loss`,
`duplicate_loss`, `evidence_loss`, `executed_query_rows`,
`feedback_strengths[9]`, `feedback_field_gates[9]`,
and `draw_probability_roundoff_clamps`. `candidate_score_loss` is exactly zero in rounds one through nine and separately document-normalized only in round ten.
Signed strength and effective gate summaries use actual executed query-row
weights across physical microbatches, not an unweighted mean of differently
sized microbatch means.

`feedback_strengths` records applied signed strength, with exact supplied-field/padding masks. Byte evidence is integrated on GPU from previous weighted probabilities; there are no chosen-center uploads or token-dependent confidence fallbacks. Historical metric names/counts are not a reason to restore obsolete host recurrence.

Step records expose global `feedback_field_gates[9]` and
`h2_endpoint_prior_strengths[4]` in SS/SE/OS/OE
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
| `R/triplet_head.rs` | Strength family hidden width32/eight metadata inputs/one output; gate context width32/metadata40/nine outputs | Small explicit MLP budgets and feature schemas, not a second model arm. |
| `R/triplet_head.rs` | Positive cap9 nats, negative cap3 nats; `s=6*softsign(z-1)+3` | Fixed bounds provide positive support and exact zero initialization. Favour a stable draw by at most exp(9); pushing away is exploration, not exclusion, retaining exp(-3) relative weight. The shifted map avoids a slope jump at zero. |
| `R/triplet_head.rs` | Gate-context round normalization and repeat saturation3 | Retained neural soft-input feature normalization only; strength networks receive uncapped repeat/round counts. |
| `R/triplet_head.rs` | Latent code `one_hot(z)*(1+z/Z)` | Fixed distinct symmetry-breaking inputs; the consuming projection is learned. |
| `R/triplet_head.rs`, `R/pointer.rs` | Raw geometry/normalized positions; embedding initialization std0.02 where retained | Features and initialization conventions, not frozen decision scales; learned projections/embeddings consume them. |
| `R/triplet_head.rs`, `R/joint_circuit.rs` | Exact posterior sampling temperature1, stratified shift m/M | Preserve the trained normalized posterior. NLL cannot identify a separate sampling temperature. |
| `R/triplet_head.rs`, `R/gpu_pool.rs`, `src/extract.rs` | M16 proposals, at most161 retained candidates including EMPTY, circuit-only signed recurrence, final-only MLP/host constraint selection | No exhaustive raw mode, tuple mixture, chosen winner, CPU feedback or legacy exact switch. Selection remains limited by sampled support and solver budget. |
| `R/joint_circuit.rs` | `EVENT_NLL_ROUNDOFF_TOLERANCE=1e-5` | Only tolerance-sized negative NLLs may map to probability1; count corrections and reject larger errors. This is numerical error handling, not fitted confidence. |
| `R/joint_circuit.rs` | Residual uniforms clipped to `[0,1-f32::EPSILON]` | Keeps inverse-CDF sampling inside its finite-precision domain. |
| `R/joint_circuit.rs`, `R/circuit_leaf_domain.rs` | Five circuit fields; gate grouping width2; impossible values `-infinity`; 0/1 validity masks | Circuit factorization, parameter layout and exact domain semantics, not tunable extraction thresholds. Existing numerical-reference tolerances are unchanged. |
| `R/span_prior.rs`, `dre-attention` | Prior max width28, scorer1024, width embedding32, span chunks4096, fixed attention radius24, feedforward1024 | Prior geometry is retained except the explicit shared radius24 policy (at most49 local keys); width clamping is not an endpoint-admission limit. Radius128 is historical, not a runtime option. |
| `R/pair_context.rs`, `dre-attention` | Physical-order local means:24-token left/right flanks and full exclusive gap | Reuse `LOCAL_ATTENTION_RADIUS=24`, clamp to one packed document, zero empty intervals/EMPTY/invalid pairs; do not truncate gap or replace whole-document features. |
| `R/gpu_scorer_replay.rs` | `MAX_REPLAY_ROWS=8192` | Unchanged tuple replay tile bound; shared span/pair caches and integer IDs avoid per-record projected-context storage. |
| `src/train/production_triplet.rs` | Circuit-only first assignment fixed across rounds; separate final own-circuit/scorer assignment | Preserve scheduled supervised relation conditioning and streaming backward without intermediate MLP calls or conflicting circuit retargeting. |
| `src/train/production_triplet.rs` | First gold label for training relation corruption | Defined corruption target in matched training slots only; no inference gold injection. |
| `src/train/production_triplet.rs` | Alternate half-document gold mode; full-mask probability0.25; otherwise `(u-.25)/.75` | Training noise distribution and replay protocol, not differentiable model parameters. |
| `src/train/production_triplet.rs` | Circuit/auxiliary round weights1/10; final-only scorer once/document | Defines objective/workload; scorer weight is not divided by ten after removing intermediate scorer loss. |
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

## 11. Cost reporting boundary

Only executed, shape/policy-pinned measurements are evidence. §6 reports scorer cache/forward/backward on actual retained pools and reset allocator-backing peaks, excluding encoding and ten-round capture. Those peaks include baseline/reserve and are not live/incremental memory or whole-training physical peaks. Historical tuple-mixture/all-round costs do not establish selected-model throughput or quality; keep historical identities distinct from current runtime options.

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
