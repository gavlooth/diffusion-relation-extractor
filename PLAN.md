# Relation-function recovery with the retained 2048 scorer

## Decision and current state

Current code is model `multilingual_semantic_relation_triplet_diffusion_z16_v6`, learned-output `text_conditioned_relation_definition_projection_v9`: shared definition vectors gain a learned bias-free H→H projection, and the shared H→H relation head gains a bias. The **2569→2048→512→1** scorer, cached **1536→2048** local input, exact endpoint reuse and native public evidence **H512** are unchanged. No capacity expansion is authorized.

## Recovery status and baseline

Baseline v5/v8 validation936 was F1 **3.62%**, followed by clean saved937 stop. Six CUDA gates, corrected migration/independent byte proof, real CLI and saved updates938/939 passed. Immediate validation938 was F1 **2.55%** on the same54 documents. **The fit did not restore quality.** Final deployment verified source/binary identity and active joint training at saved940. Continue at2048 with normal `eval_interval=24`, next960; no more recovery fits, width changes or automatic rollback. The next work is verifying dataset-specific labels and targets before sustained training.

The actual 942→530 fit remains approximate, not function-preserving. Retain 2048→512→1 and continue the authorized joint run; no more width changes. Earlier 4096→1024→512→1 discussion is hypothetical/unmeasured, not the current recommendation. [Design](docs/triplet_diffusion_design.md), [SPEC](docs/SPEC.md) and [the sole warm-start CLI](README.md#checkpoint-boundary-and-relation-warm-start) specify current code; old width/converter recipes remain removed.

### Completed recovery migration evidence

Corrected actual CUDA migration passed in **69.32s**, at **21:04:40 UTC on2026-11-03**, using current saved **937** and fixed-label donor **852**. Independent verification confirmed **665 unchanged current model tensors and1,330retained Adam moment tensors**, exact retained IDs/payloads/scalars/local clocks, byte-identical resume and native output-only saved options with lossless full-width counters. Actual parameters changed **97,648,883→97,911,539**, with530canonical classes.

| Fitted target | Relative L2 residual |
|---|---:|
| Definition projection | 0.3994018357392203 |
| Relation-head weight | 0.2315893001355273 |
| Relation-head bias | 0.13920273395879948 |
| Circuit relation projection | 0.19440319425449387 |
| Duplicate relation-input block | 0.3580886119587143 |

These are **imperfect matrix-fit residuals, not extraction quality metrics**. Actual post-fit quality is reported separately below and did not improve over the measured baseline.

### Completed recovery runtime and quality results

Real custom four-class/21-token CUDA extraction passed in **48.832s**, executing all ten rounds and source/token/label invariants, with **12,424 retained candidates and 256 relations**. This is runtime evidence, not accuracy.

Actual **update 938** took **191.585152325s**, loss **12.001280784606934**, gradient norm **407.09878638360004**, learning rate **0.00019757428507707032**; all were finite. Saved 938 inspection confirmed that **all five fitted/new tensors changed**, retained their selected IDs and had both Adam moments.

Update939 took **240.849049176s**, loss **8.260820537805557**, gradient norm **126.85798069347076**, LR **0.00019756761916147627**, 8,158tokens/five microbatches. Independent saved-update proof confirmed model and Adam advancement with encoder unfrozen.

| Native validation | F1 | TP | FP | FN | Documents | Validation wall seconds |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 936 (v5/v8) | 0.03616636528028933 | 10 | 256 | 277 | 54 | Not reported here |
| Immediate 938 (v6/v9) | 0.025500910746812388 | 7 | 255 | 280 | 54 | 529.232529096 |

**The fitted migration did not restore quality.** Immediate F1 was below baseline despite successful runtime/state/learning checks. This comparison includes migration and update 938; do not invent a restored-F1 claim or controlled runtime improvement.

Normal `eval_interval=24` was restored after validation938. The final loader-guidance cleanup was installed after graceful saved940; joint training resumed at **21:24:53 UTC**. At21:25UTC all **1,740 source hashes and six executable hashes** matched the build manifest and the service was active. Post-build documentation-only changes do not change executable behavior. Continue sustained joint training; no further fit/width experiments or automatic rollback.


## Retained local-context choice

| Design | Benefit | Cost and decision |
|---|---|---|
| Re-encode a pair crop | Pair-specific contextualization | Repeated encoder work; not selected |
| Per-candidate source attention | Learned token weighting | Repeats token work across owners/relations; not selected |
| **Cached left/gap/right source means and pair projection** | Explicit supporting text without another encoder pass | Reused per unique pair; measurements below isolate scorer work, not quality or whole-training throughput |

### Shared relation representation and recovery

The shared encoder still processes isolated packed definitions once per physical batch/extraction call. Mean pooling and RMS0.02 normalization precede a new learned bias-free `[H,H]` projection, initialized as identity on fresh models; there is no post-projection normalization. Every circuit/scorer/feedback/duplicate consumer uses the resulting vectors. A separate encoder or learned relation-ID table is not introduced. The encoder freeze setting also freezes this definition projection. Historical definition/cache/width measurements below do not establish recovery quality or runtime.

## Completed implementation

### Canonical identity and native schema boundaries

- The audited inventory contains **529 positive canonical directed identities plus EMPTY**, covering **941 positive native aliases**. Only reviewed equivalent predicates share identities. Source-native P17/P450 exceptions and 29 KLUE relations remain distinct.
- `OntologyConfig` records ordered canonical `labels`, `no_relation`, `relations` with explicit `id`/`name`/`description`, and `version`. Supplied JSON must include `version`; constructor defaults do not make the JSON field optional.
- Each `OutputSchemaConfig` keeps native labels and an explicit native-to-canonical `label_mapping`, including EMPTY. Mapping completeness, known targets and unique canonical targets within each schema are validated.
- Native annotation/evaluation records and emitted named-schema aliases remain native. Canonical sharing does not expand rated facts, turn unknown partial-source annotations into negatives or merge source-specific unresolved meanings.

### Shared definition encoding and dynamic relation consumers

- Encode `name + "\n" + description` with the current shared source encoder in isolated packed documents. IDs/namespaces are not input. Mean-pool and normalize each vector to RMS0.02, then apply learned `relation_definition_projection.weight[H,H]` without a bias or second normalization.
- All ten rounds and final scoring reuse those projected vectors. Fresh projection is identity; training keeps its graph attached, and `freeze_encoder` freezes it together with the definition encoder.
- Shared `relation_head` is a **biased** H→H Linear: `(hidden W+c)·L̂/sqrt(H)`. Fresh bias is zero, weight initialization unchanged. The bias supplies a semantic per-relation prior without an R-wide parameter table.
- Circuit H→K projection, tuple relation feature and feedback/duplicate `p(R) @ L̂` all consume the same projected vectors; fixed-label functions are warm-start targets only.
- Training accumulates relation-vector adjoints across round-local backwards and backpropagates once through projection/definition encoding. The ordinary source encoder remains shared and current weights remain authoritative.
- EMPTY is encoded through its stable explicit definition while retaining its existing circuit semantics. Relation order supplies transient call-local indices, not learned row identity.

### Extraction and unchanged triplet contract

- `--ontology FILE` supplies a per-call ontology using already-loaded weights; `--schema NAME` selects native output. The options are mutually exclusive and use the same prepared-ontology and neural path. Supplied extraction emits supplied IDs and accepts unseen definitions without model-shape reload.
- Supplied inventories require ordered matching IDs, nonempty text, uniqueness and the exact stable `NO_RELATION` definition. Collisions with configured canonical IDs or native aliases must retain the configured semantic text.
- Ten rounds, source-derived slot capacity, full legal endpoint/byte support, sixteen positive-conditioned proposals per slot/round, distinct retained candidates and EMPTY remain unchanged. Definition encoding does not replace or restrict source encoding.
- Circuit-only signed soft evidence and marginal feedback remain independent of MLP scores. The final MLP runs only for terminal scoring; current own-circuit raw-event logP remains a read-only numeric feature.
- Native partial-negative/unknown supervision, supplied spans, raw alias unions, source/UTF-8 legality, document-root coupling, final scorer matching and correct-versus-own-EMPTY/known-false supervision retain their existing contracts. No new absolute threshold, candidate pruning or gold leakage is introduced.
- Exact request-driven entity/duplicate pair preparation and the single GPU production scorer remain in use. No CPU model fallback or alternate fixed-label runtime remains.

### Selected tuple input and exact endpoint reuse

- `tuple_input.weight[5H+9,4H]`, bias `[4H]`, and `tuple_hidden.weight[4H,H]`, bias `[H]`, implement the selected first width. Bias-free `pair_context_input.weight[3H,4H]` adds local context before the first SiLU. Scalar `scoring_output[H,1]` and native public `evidence_output[H,H]` still consume H512.
- Local context remains up to 24 tokens left of the earlier mention, the full exclusive gap, and up to 24 tokens right of the later mention, using attached source states and the shared radius24 constant. Prefix means clamp to one document; overlap/adjacency gives zero gap; EMPTY/invalid pairs give zero summaries. There is no extra encoder or truncated gap.
- Group token spans across the complete scoring union, then group endpoints by compact span ID and **exact float bits of all representation-changing geometry**. Token-identical raw-byte aliases must remain distinct when geometry differs. Geometry is added **before SiLU**, so token-only activation reuse would be wrong. Share each native endpoint feature, then project each subject/object role's unique endpoint subset with that role's weights.
- Compact span-ID pairs share physical-order local projection across owners, relations, swapped roles and tiles. Union-wide GPU replay gathers role/pair projections, replays remaining tuple math, scatters/sums adjoints and executes one attached native cache backward. Superseded per-record endpoint activation/projection/VJP is removed, not a fallback. `MAX_REPLAY_ROWS=8192` remains unchanged.
- Only allocation-sizing unique counts return to the host. Native public evidence uses the same endpoint/local-feature math. Streaming rounds recreate attached caches; source/definition adjoints join the shared encoder backward. Detached logP, losses, proposals, ten rounds, data/RNG/schedule/freeze remain unchanged.

### Explicit approximate relation-function recovery

- Sole implementation: `src/train/relation_warm_start_conversion.rs` / `src/bin/migrate_relation_warm_start.rs`. Inputs are immutable current v5/v8semantic state and preserved fixed-label v1weights, each flat/closed/checksummed; output is a new bundle outside both. Target is v6/v9; scorer/candidate/objective/feedback policies remain unchanged.
- The actual preserved fixed-label donor manifest records **optimizer step 852**. CLI examples use `PRESERVED_FIXED_LABEL_BUNDLE`, not a guessed checkpoint number.
- CUDA encodes530current definitions with the **current** encoder. The small relation matrices are downloaded for host-f64 normal-equation/Cholesky ridge fits, with `lambda=1e-3 * mean(diag(AᵀA))`: identity prior for the definition projection, zero priors for all other fits. This is a one-time migration fit, not CPU model inference or a host production scorer.
- Audited native mappings merge942fixed labels into530canonical identities including NO_RELATION. Label vectors, head weights, circuit rows and duplicate relation rows use canonical means; old classifier biases merge by log-sum-exp. The projection fits current normalized definitions to merged old label vectors; other fits use the projected vectors. This merge/fitting is **approximate** and changes current semantic inputs/predictions; it promises neither exact old outputs nor restored F1.
- Exactly five tensors get fresh IDs/no inherited Adam: new `relation_definition_projection.weight[H,H]`, replaced `denoiser.relation_head.weight[H,H]`, new `denoiser.relation_head.bias[H]`, replaced `denoiser.joint_circuit.relation_projection.weight[H,K]`, replaced `duplicate_fact_detector.unary.weight[4H,D]`. Duplicate first3Hrows retain current values and only its relation block is fitted, but its whole tensor gets a new ID.
- Source v5has neither the definition projection nor head bias: **two new tensors, three replacements**. Remove only the three replaced source Adam states; retain every other current tensor payload/ID and optimizer moment/scalar/local clock exactly, including **all2048tuple/pair/scalar/evidence weights**. Do not import the fixed bundle's encoder, optimizer, loader or resume.
- Entire current resume JSON is byte-identical: full-width RNG, loader labels/cursors, schedule, step, options, learning rate, freeze and best/latest F1. Tokenizer/ontology/candidate policy/historical best are unchanged, with no metric reset. Native output-only options export exclusively creates a file. `relation_warm_start_conversion.json` records both sources/checksums, canonical membership, relative ridge, solver, residuals and changed/new IDs.
- Actual migration/state proof, real CLI, saved938/939, five-parameter learning proof and final source/binary verification passed. Immediate validation did not restore quality; historical width checks are not quality evidence.

## Completed endpoint-cache GPU gates

| Actual-CUDA gate | Result | Recorded wall time |
|---|---|---:|
| Independent native oracle, raw-byte aliases and backward | Passed | 12.458s |
| Full geometry-bit identity and role gradients | Passed | 2.500s |
| EMPTY/invalid records and packed-document bounds | Passed | 2.629s |
| Rectangular 3H first-width replay, no 2H assumption | Passed | 8.872s |
| Real streamed pair/definition/source adjoints | Passed | 70.358s |

The corrected endpoint-cache build took **390.713s** after an explicit `Tensor<2,Int>` rank fix. These five gates certify endpoint reuse, not extraction quality; selected-width deployment evidence is recorded separately below.

## Completed real-pool capacity comparison

Same trained checkpoint 922 and real native retained records across variants; two warmups followed by three synchronized measured repetitions per shape. Total is the warmed median of cache + forward + all source/weight backward. Component timing columns report the cache/forward/backward phases and need not sum to the median total. Source/definition encoding and ten-round pool capture are excluded from timing. Cache work includes spans, exact endpoints/role projections, pairs, slots, relations and documents—not just the last matmul or precomputed caches.

| Case | Scorer shape | Cache (s) | Forward (s) | Backward (s) | Median total (s) | Max reset backing (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Small | 1024→512→1 | 0.225627 | 0.031844 | 0.142608 | 0.401037 | 1,104 |
| Small | **2048→512→1 selected** | 0.226205 | 0.058547 | 0.214609 | **0.499026** | **1,104** |
| Small | 3500→1024→512→1 | 0.267210 | 0.192975 | 0.458263 | 0.919481 | 1,652 |
| Medium | 1024→512→1 | 0.401947 | 0.164606 | 0.324309 | 0.892300 | 1,652 |
| Medium | **2048→512→1 selected** | 0.731811 | 0.126450 | 0.547950 | **1.471638** | **2,200** |
| Medium | 3500→1024→512→1 | 0.578890 | 0.398253 | 1.015656 | 1.991947 | 2,748 |
| Long | 1024→512→1 | 0.991028 | 0.165931 | 1.503070 | 2.660473 | 7,132 |
| Long | **2048→512→1 selected** | 1.104680 | 0.306172 | 2.095361 | **3.513375** | **8,497** |
| Long | 3500→1024→512→1 | 1.415619 | 0.757099 | 3.774868 | 5.980660 | 11,428 |

| Case | Tokens | Records N | Unique token spans | Exact endpoints (union) | Subject endpoints | Object endpoints | Unique pairs | Slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 261 | 17,417 | 2,271 | 2,924 | 1,567 | 1,981 | 6,831 | 256 |
| Medium | 550 | 36,881 | 6,609 | 7,445 | 2,798 | 5,880 | 18,436 | 512 |
| Long | 2,188 | 93,361 | 59,406 | 63,995 | 20,579 | 47,177 | 83,446 | 2,048 |

Each pool is one document/batch with 530 relations including EMPTY; cache unique counts include the zero sentinel. Role subsets overlap, so their sum is not the endpoint union count. Raw geometry makes endpoint and token-span counts differ.

Memory is the maximum reset **allocator-backing** high-water mark across measured repetitions, including preexisting baseline and reusable reserve. It is not live-used bytes, incremental scorer bytes, external process/device memory or physical whole-training peak. Encoding and capture operations are outside the **timed** window; their retained allocations can still contribute to the backing baseline. No full-training fit or quality gain follows. Probe wall execution was 640.646s. Evidence: `.agents/endpoint-scorer-20261103/capacity-summary.json`. These results replace the invalid 1.3× claim; 3500 was measured and **not selected**, not promised for later deployment.

The historical 3500-minus-2048 scorer cost is **0.420454s small / 0.520309s medium / 2.467285s long** per captured pool. Multiple pools per update accumulate the difference; these numbers establish neither whole-update slowdown nor doubling of minutes-long updates. 2048 is conservative, not an established superior overall return. 3500 is now retained **only as a historical measured comparison**, not the future larger candidate.

**Current recommendation: continue authorized joint training at 2048→512→1; no further width changes.** Immediate 938 F1 did not establish quality recovery. Earlier 4096→1024→512→1 remains hypothetical/unmeasured, not authorized; its possible paired-SiLU preserving design is not an option in this converter. Historical 3500 costs establish neither its fit nor a controlled whole-update speed claim.

## Historical selected-width deployment evidence

The six-artifact selected CUDA build completed in **156.250s**. A test-only autodiff fixture was corrected to use `.autodiff()` rather than assuming `.to_device()` attaches autodiff; test artifacts rebuilt in **36.527s**, with production bytes unchanged. Corrected actual-CUDA gates passed: `scorer_width_preserves_function_source_gradients_and_retained_state_gpu` at H4/H512 **20.965s**, and selected-width `gpu_endpoint_cache_replay_matches_independent_native_autodiff` **15.664s**.

Real checkpoint922CUDA migration took **12.783s**; native options export **2.993s**. The independent verifier confirmed **664 unchanged model tensors and1,328unchanged Adam moment tensors**, exact retained IDs/payloads/scalars/clocks, exactly four fresh resized IDs, byte-identical resume and output-only options. Actual parameters are **92,920,051→97,648,883**.

Real custom four-class/21-token migrated-bundle CLI extraction took **52.779s**, with all ten rounds and source/token/label invariants passing. It produced10,946retained candidates and207relations: execution evidence, **not accuracy**. Temporary probe sources/executables were removed; no production three-variant mode remains.

The 2048 trainer resumed at **19:49:16 UTC on 2026-11-03**, from 922, and completed **saved 923/924**, with encoder unfrozen, model/Adam changed and no stop/revert:

| Saved update | Update wall seconds | Source tokens | Physical microbatches | Loss | Gradient norm | Learning rate |
|---|---:|---:|---:|---:|---:|---:|
| 923 | 317.090094 | 8,156 | 2 | 11.861508 | 26.260630 | 0.00019767319082453889 |
| 924 | 286.473029 | 8,113 | 5 | 6.620607 | 13.976155 | 0.00019766666030604084 |

Independent saved924inspection compared against the initialized selected bundle and confirmed that **all four resized parameters changed**, kept their selected IDs and had **both Adam moments**: `tuple_input.weight[2569,2048]`, `tuple_input.bias[2048]`, `tuple_hidden.weight[2048,512]` and `pair_context_input.weight[1536,2048]`. This is actual saved learning, not merely service startup or nonempty fixture gradients.

These historical variable batches/restart costs establish **no controlled runtime delta**. The v5 run later reached baseline 936 and cleanly saved 937 before relation recovery. Current migration/CLI/update 938 passed, but immediate 938 F1 was below baseline 936; continue authorized joint training at 2048 without further width changes or automatic rollback.

## Historical pair-context checks

| Focused check | Result | Recorded wall time |
|---|---|---:|
| Packed-source boundaries, direct/cached values and source gradients | Passed on CUDA | 2.149s |
| Unique-pair reuse over 32,769 repeated owner/relation records, including swapped roles | Passed on CUDA | 1.776s |
| Zero-init preservation, projection learning and local-text intervention with old features fixed | Passed on CUDA | 4.218s |
| Native public-evidence local-context values and gradients | Passed on CUDA | 15.311s |
| Replay/native forward and VJP with nonzero pair projection | Passed on CUDA | 11.876s |
| Additive converter and preservation of all old parameter/Adam state | Passed on CUDA | 10.821s |
| Streamed source/definition adjoints | Passed on CUDA | 69.107s |
| Real ten-round rollout, backward and extraction fixture | Passed on CUDA | 109.430s |
| Closed-bundle metadata rejection | Passed | 0.063s |

These are **eight actual-CUDA checks and one metadata check**. The corrected integrated CUDA build took **370.72s**. Real preserved-copy migration from897 then passed in **11.266s**; verification confirmed **667 unchanged model tensors and 1,334 Adam moment tensors**, byte-identical entire optimizer and resume files, and only the new zero pair projection. Actual parameters increased **91,347,187→92,920,051**, exactly **1,572,864**.

Real migrated-bundle CLI extraction passed with a custom four-class ontology and a 21-token source in **49.359s**, completing all ten rounds and source/label invariant checks. Real updates **898/899** then completed in **217.422/224.393s**, for **3/5** physical microbatches and **8,154/8,155** tokens. Both had finite losses/gradient norms, and saved model/Adam payloads advanced. An independent saved-checkpoint inspection confirmed the `[1536,1024]` pair-context matrix no longer matches its zero initialization and has two Adam moment tensors. This proves the added input learns, not improved quality or a controlled runtime comparison.

## Historical wide/deep capacity-cutover evidence

The previous width/depth cutover passed four actual-CUDA checks: replay/native forward/VJP **12.278s**, function-preserving features/scores/evidence/gradients **5.703s**, real ten-round rollout/backward/extraction fixture **110.498s**, and CUDA converter at H4/H512 **15.068s**, plus metadata rejection **0.063s**. Its integrated build took **365.148s**.

Its migration from884 took **21.482s**, retaining **663 unchanged model tensors and 1,326 Adam moment tensors byte-for-byte**, with byte-identical resume JSON and output-only options changes. Parameters increased **89,506,547→91,347,187**. The former paired-sign capacity transform is historical, not part of the additive pair-context migration.

That migrated bundle passed real CLI extraction with a custom four-class ontology and 21-token source in **48.066s**, completing ten rounds and source/label invariant checks. This is historical execution evidence, not a pair-context smoke, quality measurement or controlled timing comparison.

## Historical semantic-cutover evidence

Before the wide/deep capacity upgrade, the semantic cutover completed **12 focused actual-CUDA tests** and **8 metadata/contract checks**. Coverage included dynamic relation count/permutation and semantic consumers, definition-encoder/projection/scorer gradient participation, native mapping and output contracts, and unseen supplied relations with the same model shapes.

That earlier migration preserved **662 unchanged model tensors and 1,324 Adam moment tensors byte-for-byte** and introduced three replacement/shared parameter matrices. Parameter count changed from **90,264,993 to 89,506,547**. These are historical semantic-conversion counts, not pair-context-conversion counts; preservation applied to unchanged state, not newly initialized semantic parameters or their eventual predictions.

Both real CUDA CLI smokes passed against migrated checkpoint852 on the same 21-token source. Supplied extraction with four classes completed in **49.452s**; native SREDFM extraction with 401 allowed classes completed in **81.846s**, encoding all 530 configured definitions. Both executed all ten rounds and passed source/label invariant checks. Fresh semantic projections emitted 220 and 255 relations respectively; this establishes execution, not accuracy. These end-to-end wall times neither isolate definition-encoding cost nor establish production training throughput.

## Production continuation

One integration owner controls builds, CUDA windows, checkpoint artifacts, services and final proof updates. Do not run parallel independent GPU verification or replay broad historical suites. Preserve original checkpoints and historical best weights; do not automatically roll back source or saved progress on a performance or quality miss.

The earlier semantic run resumed from852 and reached saved858 at **15:52:47 UTC on 2026-11-03**. Six real updates853–858 completed with finite losses/gradients, an unfrozen encoder and advancing model/Adam payloads. Update times were155.355,324.872,121.699,168.820,181.248 and341.635seconds for2,6,3,5,5 and7physical microbatches respectively; each contained7,791–8,189source tokens. These are actual loader-through-optimizer wall times, excluding validation/checkpoint work, not a controlled speed comparison. Definition encoding adds work, but its isolated cost and peak memory were not measured.

The narrow/wide/pair-context sources and historical best remain immutable. The current fit passed migration, runtime and saved-learning checks but did not restore quality at validation938. Training is active with encoder unfrozen, `eval_interval=24`, next960. Verify dataset-specific labels/targets, then continue sustained training at2048 without further recovery fits, automatic rollback or width changes.
