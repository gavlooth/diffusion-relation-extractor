# Production triplet diffusion: implementation design and frozen continuation experiment

## Decision

The production extraction head is **GPU sampled-pool whole-triplet diffusion** with the retained source encoder. Every slot proposes complete `(subject raw span, relation, object raw span)` values throughout ten revisable rounds. Persistent GPU tensors retain all distinct valid tuples plus one EMPTY per owner. Recurrence uses detached own-circuit signed field evidence only; the whole-triplet MLP scores retained history only after the final proposals. There is one weighted Codpula with a shared document latent, not a second state circuit or a CPU proposal/feedback implementation.

Final decisions use the existing `tuple_input`/SiLU representation and `scoring_output[H→1]`, with separate public `evidence_output`. Obsolete recurrent `tuple_output`, `chosen_gate` and its contextual output column are deleted. The circuit remains the full-domain proposer and all-round gold-likelihood learner. Final retained candidates plus EMPTY are scored for final matching/loss/output; no intermediate MLP energies or retained-history logP features are evaluated. Candidate recall bounds final selection; historical measurements do not establish this policy's quality, speed or peak memory.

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

Each logical owner retains a GPU candidate tensor containing raw coordinates, token/byte encodings, relation and validity. Sixteen complete positive-conditioned proposals per round give at most160 positive tuples over ten rounds; EMPTY is present once, for at most161 distinct candidates per owner. Deduplicate by full raw tuple identity within the owner, not by individual fields. Invalid/padded/cross-document proposals do not enter the pool.

Previous weighted relation marginals, positive-branch endpoint/byte joint marginals, uncertainty statistics and temporal marginal overlap stay on GPU, detached between rounds. There is no tuple mixture, chosen tuple, integer repeat-center state, per-round candidate download, host scorer or host recurrence state. Immutable source metadata may be precomputed once on CPU and uploaded.

One allocation-metadata exception is permitted: GPU whole-pool span deduplication may return a single unique-count scalar to size CUDA tensors. Candidate coordinates/raw spans, scores, marginals and feedback records remain on GPU; this scalar is not a host candidate source or a CPU scoring/recurrence path.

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

1. Encode source once and cache document-local reads/priors. Construct the round input from current slot/query identity and previous GPU field expectations. The self-only graph is not neural cross-slot communication; the shared root provides probabilistic coupling.
2. Score every schema relation and all whole-source endpoint/conditional legal byte domains. Source, document, schema and supplied-span masks remain authoritative.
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

Relation input includes NO_RELATION. Endpoint/byte inputs use positive-branch **joint** mass `P(R!=NO_RELATION, field=value)`, not conditionally renormalized mass or dummy EMPTY endpoints. Their absent-value uncertainty includes EMPTY. Endpoint evidence is applied only on the positive branch, so it cannot change unnormalized EMPTY mass.

The nonlinear tuple representation preserves complete joint identity for final scoring and public evidence. It is not a recurrent mixture: `tuple_output`, `chosen_gate` and its tenth contextual output are removed. Signed soft masking and exact circuit field expectations provide the only previous-round evidence/input paths.

Fresh-model field gates/context outputs start zero. Tuple input remains `[5H+9,H]`, with its final scalar row consuming final own-circuit complete raw-event logP. Continuation preserves that trained row/bias/ParamID; explicit migration removes obsolete tuple-feedback tensors and slices contextual gates to nine outputs. Public `evidence_output` remains separate. Span/tuple geometry stays document-local with exact byte units and zero EMPTY geometry.

The raw-event logP feature is numerically current but read-only to autodiff. Stop-gradient belongs before the GPU raw-event evaluator so the feature branch does not record a duplicate raw-message tape; detaching only the evaluator output would retain the unwanted construction cost. The appended MLP input row remains trainable with respect to its weights. Full-domain likelihood continues to train circuit/encoder parameters, and ordinary MLP source/tuple-feature paths remain attached. This is a gradient-lifetime decision, not a new tensor layout, migration or measured performance claim.

At final scoring, GPU validity selection packs live records before event likelihoods or neural scoring. Owner/raw-tuple grouping creates one record inventory for retained candidates and supervised matching, with inverse maps keeping gold-only records outside inference support. Canonical `(source row, token start, token end)` spans are grouped across both roles and all score tiles; native autodiff computes each span encoding and source projection once. Each record adds its own raw geometry before SiLU. Aggregate live/unique counts may size CUDA allocations; candidate values remain on GPU until final materialization. Pool, matching and supervised loss use the same scorer. Detached score views serve assignment search; assigned loss gathers keep source/MLP gradients attached. Tuple-only backward replay scatters cached-base adjoints on GPU and invokes native span-cache backward once; logP stays read-only.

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
exact weighted relation-marginal and geometry feature contract. At the
training detector call, detach the **whole duplicate base**, not only R:
duplicate BCE trains the fresh detector parameters only, with no gradient
into source span features, query hidden state or the relation head. The
shared feature helper can construct attached span/hidden features internally;
the caller detachment defines this auxiliary's gradient contract. Changed
feature semantics require fresh detector tensors, not an exact old transfer.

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
Manifests identify selection `gpu_retained_tuple_pool_final_mlp_v3`, learned-output `whole_triplet_ten_round_gpu_pool_final_scorer_v4`, objective `document_joint_all_rounds_final_relative_scorer_v3` and feedback `circuit_signed_field_evidence_only_v3`.
When the saved candidate-selection policy differs or is absent, clear only best/latest F1 and
log the previous scores: new-policy validation must establish comparable selection
scores. Preserve historical best checkpoint weights separately before cutover.

### Remaining support and optimization limitations

- Candidate selection is exact only on retained inference-available alternatives when its budget permits. It cannot score the full source tuple domain exhaustively or guarantee optimal F1.
- Matching is a sparse deterministic improving local search against the coupled/scorer objective, not a globally optimal permutation search.
- Partial-source complement supervision still excludes rated raw events rather than an annotation-complete false-event union. Unknown assertions remain unknown.
- Conservative proposed-mode alias interactions can exceed the default component budget; reported approximate selection is expected, not hidden exactness.



## 6. Measured costs and unmeasured current behavior

No latency, throughput, peak-memory or quality result is established for final-only MLP scoring with circuit-only signed recurrence. Work includes all retained proposals, final raw-event aliases/scoring, all-round circuit likelihood/backward and final document constraints. Removing intermediate scoring is not itself a measured speedup or output-equivalent optimization.

Executed historical costs remain in §1 and [the historical head-cost report](benchmarks/triplet_head_cost.md). The checkpoint168 exact-terminal/radius24 native54 inference took879.2556s wall time with four document streams; those weights/decoder are not this candidate-pool policy. Historical packing results do not establish current fit or throughput.

Archived failure evidence under `dgx-christos:/home/christos/dre-scratch/triplet-runs-failure-20261029/` records a273,678,336-byte (261MiB) allocation failure for an eight-document objective, followed by a B4/T768/Q512 replay and a strict native-vs-U8 Boolean readback mismatch. That log establishes neither a saved current-policy update nor a current peak. It is provenance, not permission to rerun the failed workload or a54-document rescore for this cutover.

The current narrow admission is the tiny real-CUDA smoke plus one saved active-checkpoint update described in §8. Parent controls the exclusive window and existing allocator/headroom settings. Do not infer timing, memory savings or quality from operation-count/storage estimates or old decoder measurements.

## 7. File layout, tensor migration and one-model cutover

First describe a neutral, immutable jj restore commit identifying current source, frozen checkpoint and measurements; no push. Restore old behavior from history, **not dormant source branches**. The replacement lives in the normal production entrypoints, not a feature flag.

| Location | Responsibility |
|---|---|
| `src/model.rs` | current encoder + TripletDenoiser only; live tensor inventory |
| `crates/dre-relations/src/triplet.rs`, `triplet_head.rs`, `gpu_pool.rs`, `gpu_byte_evidence.rs` | raw identities, source-known supervision, persistent full GPU pool, final-only own-circuit logP/MLP scoring and signed marginal/byte evidence |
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
drops**. The current target has **39 newly initialized tensors**:

| Component | Exact fresh parameter paths/count | Initialization |
|---|---|---|
| tuple/root/span/public evidence | weight+bias for `denoiser.{tuple_input,evidence_output,root_input,root_output,root_prior,span_input}`: 12 | current constructors; `evidence_output`, `root_output`, `root_prior` outputs zero |
| shared whole-triplet score | `denoiser.scoring_output.weight[H,1]` and `.bias[1]`: 2 | exactly zero; shared existing `tuple_input`/SiLU trunk, fresh IDs/lazy Adam |
| contextual neural-input gates | `feedback_context_input` weight `[H+40,32]`/bias `[32]`; output weight `[32,9]`/bias `[9]`: 4 | SiLU, input ordinary, output zero; only nine field deltas |
| signed evidence networks | weight+bias for `denoiser.{relation_strength,token_strength,byte_strength}.{input,output}`: 12 | input `[H+8,32]` ordinary; output `[32,1]` weight and `[1]` bias exactly zero; no old strength tensors/moments transfer |
| continuous global gates | `denoiser.field_gates[9]`: 1 | zero initialization |
| object H2 strengths | `mention_head.object_start_prior_strength[1]`, `object_end_prior_strength[1]`: 2 | byte-exact values from imported `start_prior_strength` / `end_prior_strength`, but fresh IDs/state |
| duplicate detector | weight+bias for `duplicate_fact_detector.{unary,pair,output}`: 6 | `[3H+R,64]` unary, `[197,128]` pair; zero `[128,1]` output and bias |

The three new strength networks start fresh with exactly zero output layers.
The fixed bounds do not enter the parameter/optimizer inventory. The neural
field gate computations retain their contextual inputs; obsolete chosen/tuple
feedback parameters are removed and contextual outputs contain nine field deltas.
The original two H2 strengths remain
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
### Explicit GPU-pool to final-only scorer continuation

`migrate_triplet_gpu_pool --source IMMUTABLE_GPU_POOL_V3_BUNDLE --output NEW_GPU_POOL_COPY` accepts only exact native fixed24 GPU-pool v3 scorer/objective/RNG policies. It initializes no model/backend. Remove `denoiser.tuple_output.{weight,bias}` and `denoiser.chosen_gate` with their Adam records; retain columns0–8 of `feedback_context_output.weight` and bias/moments under the same ParamIDs/local clocks. Retained payloads, including trained `[5H+9,H]` tuple input/logP row, remain unchanged. Optimizer scalars, unrelated metadata, tokenizer/transfer/resume bytes and full-width RNG/loader/schedule/freeze survive. Checksummed `gpu_pool_conversion.json` records exact deletions/slices/source hashes; activation verifies against an independent preserved original. No CPU model initialization or silent shape repair is permitted.


The source candidate-selection marker remains until native resume resets only incomparable best/latest F1. Optimizer moments/local times, global step, total schedule, full-width RNG/loader state, counters and `freeze_encoder=false` remain inherited. `--activate CONVERTED_COPY --replace STOPPED_OUTPUT/latest --backup INDEPENDENT_ORIGINAL` requires both stopped latest and the independent preserved backup to match the exact conversion source before atomic exchange. Keep the existing `shared-scorer-20261101` output/options to avoid loader relocation; only pinned executable/source/guard artifacts move to the new artifact root. Preserve historical best independently.

The ignored Bun helpers `.agents/gpu-pool-{build,guard,smoke,deploy}.mjs` are parent-run tools, not executed evidence. Guard checks pinned source/binary hashes and an already stopped trainer/idle GPU. Deployment requires matching CUDA smoke proof, preserves an independent original and activates the policy copy; it never starts/stops services or rewrites options. After one real saved update, native `--observe-update CURRENT_LATEST --baseline PRESERVED_ORIGINAL --options EXISTING_OPTIONS.json` checks unchanged inherited options/freeze=false and advancing clocks plus changed model/optimizer hashes without JS counter conversion or quality evaluation.

### Explicit shared-scorer continuation migration

`migrate_triplet_scorer --source IMMUTABLE_PRE_SCORER_BUNDLE --output NEW_ROOT/latest` remains narrowly identified: it accepts the original pre-scorer source, adds zero scalar score weight/bias with fresh IDs/lazy Adam and a zero tuple-input/logP row with matching moment rows. It then applies the same obsolete tuple-feedback model/Adam deletions and nine-column contextual-gate/moment slices as the final-only converter. Retained identities/values/local clocks, tokenizer/transfer/resume bytes, full-width RNG/loader/schedule/freeze and the old numeric scorer-loss weight survive. `shared_scorer_conversion.json` records additions, removals, slices and source hashes; it is not a generic fallback for arbitrary old bundles.

Schema inspection uses the existing lazy current-architecture shape visitor on the established offline ndarray backend; it is not a CPU implementation of the runtime sampler/scorer/feedback. No migration executes training or initializes a GPU. Native loading remains strict and cannot repair a partial/missing tensor inventory.

`migrate_triplet_scorer --write-resume-options NEW_ROOT/latest --output-root NEW_ROOT --options NEW_OPTIONS.json` exports saved options with native Rust serde and changes only artifact location. Do not roundtrip `resume.json` or saved options through JavaScript Numbers. Outputs must be new; migration never changes a running service. Keep historical radius conversion: it changes only attention metadata/behavior and retains pre-scorer identity, so historical radius128 triplet bundles can explicitly convert radius first and scorer second. Native loading is now strict, including evidence/scorer outputs; the previous implicit missing-evidence initializer is removed.


The returned `TensorTransferManifest` is persisted as `tensor_transfer.json`
and included in the native bundle's checksummed files. Historical global
counters stay provenance; new experiment counters reset. Source text/tokenizer,
encoder, ontology and schema IDs are copied without reinterpretation.
The current native envelope is `dre-triplet-checkpoint-bundle-1`; historical
`dre-checkpoint-bundle-1` bundles are accepted only by the explicit v10 importer.

Native loads require the complete current tensor inventory and explicit GPU sampled-pool policy. Missing public-evidence/scorer tensors, undeclared fields, unsupported policies or changed shapes/dtypes reject. Historical missing-output compatibility is not a runtime path; use the exact explicit import/migration for its declared source identity.
Native metadata records final-only MLP scoring and circuit-derived signed field evidence, not tuple-mixture feedback, a top-k budget, noise schedule or nonexistent `train.precision` field.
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

Continue the current jointly trained encoder/head with the inherited `freeze_encoder=false` and learning-rate schedule. Do not restart frozen-head warmup or reset weights/optimizer/RNG/loader. Native validation remains a referee, not training data; no54-document rescore is required for this narrow CUDA cutover.

Remove obsolete head/inventory/pair and remasking code/configs/tests/metrics, retaining provenance in jj history rather than dormant runtime branches. There is one signed-strength model: no scalar-offset arm, learned repeat-level ramp, or contextual-feedback switch remains.

## 8. Cutover acceptance

The parent performs one serialized CUDA integration build batch after all slices land, five tiny ignored **real CUDA** tests and one saved update from the migrated active checkpoint. Implementation agents do not run CPU builds/tests, GPU/service commands, formatters or linters.

1. `joint_circuit::positive_proposal_gpu_smoke::gpu_positive_proposals_share_root_and_preserve_joint_support`: shared Z, positive support despite near-certain EMPTY, complete correlated fields, supplied support and replay.
2. `gpu_sampling::tests::gpu_raw_proposal_support_masks_and_aliases`: legal UTF-8/raw boundaries, aliases, source/document/NONE/padding/uniform masks and supplied coordinates.
3. `triplet_head::tests::gpu_sampled_pool_cuda_smoke`: actual GPU deduplication/EMPTY/retained alternatives; scorer-weight interventions cannot alter intermediate circuit/hidden/proposal state; signed evidence values/gradients and final own-logP/EMPTY sensitivity.
4. `train::production_loop::source_training::triplet::tests::gpu_sampled_pool_real_rollout_and_extraction`: tiny actual ten-round training/extraction; all-round circuit loss, zero intermediate scorer loss, final scorer/tuple/circuit head and real encoder gradients, source/gold isolation and final-only inventory materialization.
5. `triplet_head::gpu_scorer_replay::tests::gpu_scorer_replay_matches_native_autodiff`: tiny exact GPU scorer replay values/VJPs against native autodiff.
6. Migrate/resume the stopped checkpoint with only the declared obsolete model/Adam deletions and contextual-gate slices, preserving retained values/ParamIDs/local clocks, inherited RNG/loader/schedule/output and `freeze_encoder=false`; reset only incomparable F1 and preserve the exact original generation.
7. Observe one real saved update: inherited options remain unchanged, clocks advance and model/optimizer hashes change. Leave the jointly trained continuation running under parent control. No54-document quality rescore, full suite, seed retry hunting or production-shape benchmark is part of this narrow admission.

Full-domain likelihood, own-EMPTY-relative scorer loss, supervised-only gold-relation curriculum, supplied/source semantics and document constraints remain correctness requirements. Prepared tests and historical results are not evidence that this cutover passed. No exhaustive raw-mode implementation remains as a fallback.

## 9. What remains assumed

Trained extraction quality, current latency/peak memory, longer-shape fit and recovery rates remain **unmeasured**. Q/Z/M and ten rounds are declared compute choices, not tuned quality optima. Positive support and retained alternatives permit revision but do not prove trained recovery. Historical reports cover only their recorded weights/formulas. Report the five actual CUDA smoke outcomes and real saved-update evidence separately; no quality claim follows from writing a test or a migration.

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
| `R/triplet_head.rs` | `feedback_context_input/output` | `(H+40)→32→9`, SiLU, final output zero. Nine field-gate deltas; migration slices the obsolete tenth column/bias and corresponding Adam moments. |
| `R/span_prior.rs`, `src/model.rs` | Four positive H2 prior strengths: subject/object × start/end | Fresh-model softplus strengths start0.1. Subject start/end keep imported strengths; object start/end are fresh parameters initialized from the corresponding imported value, not fresh0.1 over trained weights. Endpoint likelihood/coverage trains all four. |
| `R/triplet_head.rs` | Nonlinear complete-tuple encoder and separate public-evidence transform | Trainable span/tuple projections feed final-only scoring and public `evidence_output`; no recurrent tuple mixture. |
| `R/triplet_head.rs` | Shared-root contextual coupling and document prior | Distinct fixed latent codes with zero root-output/prior projections preserve initial imported distribution. NLL trains contextual coupling; test K>1 nonzero coupling gradients. |
| `R/duplicate_fact.rs` | Fresh unary/pair/output duplicate MLP | Grounded-span/weighted-relation/geometry features; unary64, pair128, zero output weights/bias give initial probability0.5. Source-known BCE trains it; no old detector final layers transfer. |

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

Only executed, shape/policy-pinned measurements are performance evidence. Historical costs for tuple-mixture/all-round scoring do not establish final-only scorer speed, whole-process peak or quality. Preserve earlier results under their historical identities, not as current runtime options.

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

Historical missing-evidence-output repair is unsupported. Current prepared migration checks cover exact source policy, obsolete model/Adam deletions, byte-exact retained payloads, same-ID contextual-gate/moment slices, full-width clocks/RNG/loader counters, unfrozen encoder and preserved resume bytes, plus guarded activation/failure behavior. No prepared test is reported executed. File/tensor fixtures do not establish actual CUDA resume, throughput or extraction quality.
