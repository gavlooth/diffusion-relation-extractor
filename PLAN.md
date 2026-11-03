# Exact endpoint reuse and selected scorer capacity

## Decision and current state

The selected whole-triplet scorer is **2569→2048 SiLU→512 SiLU→1**, first width **4H** at H512, with cached bias-free **1536→2048** local pair context added before the first SiLU. Native public evidence stays **H512**. Endpoint reuse itself changes no parameters; the width increase requires an explicit preserving migration.

**Five actual-CUDA endpoint-cache gates and the three-case/three-shape GPU comparison are complete.** The corrected build took 390.713s and the real-pool probe 640.646s. The selection is **2048→512→1**, not 3500→1024→512→1. The earlier blanket 1.3× expanded-cost assertion was invalid; actual shape-specific measurements replace it. No loss, activation, proposal, recurrence, ontology, soft-mask or encoder change accompanies this selection.

The source is **saved 922**, immutably preserved under `endpoint-scorer-20261103/preserved-pair-scorer`; its old trainer was gracefully paused. CUDA conversion, independent state/parameter verification, preservation/replay gates and real CLI passed. 2048 training resumed from 922 at **19:49:16 UTC on 2026-11-03** and reached **saved 924**, with actual saved 923/924 and independent four-parameter learning proof passed. **Keep 2048 running and measure F1 first; current expressivity is likely sufficient in the user's judgment, not yet a quality measurement. Future 4096→1024→512→1 replaces historical 3500→1024→512→1, with no automatic expansion.** Training remains running; next validation 936.

Contracts: [design](docs/triplet_diffusion_design.md), [SPEC](docs/SPEC.md), and [the sole `migrate_scorer_width` CLI](README.md#checkpoint-boundary-and-selected-width-migration). The old pair-context converter and conversion chain are removed. Relation definitions, **529-positive canonical identities** and candidate-selection policy remain unchanged.

## Retained local-context choice

| Design | Benefit | Cost and decision |
|---|---|---|
| Re-encode a pair crop | Pair-specific contextualization | Repeated encoder work; not selected |
| Per-candidate source attention | Learned token weighting | Repeats token work across owners/relations; not selected |
| **Cached left/gap/right source means and pair projection** | Explicit supporting text without another encoder pass | Reused per unique pair; measurements below isolate scorer work, not quality or whole-training throughput |

### Unchanged relation-representation decision

The existing shared source encoder processes document-isolated packed definitions once per physical batch or extraction call and reuses them across all ten rounds and final scoring. Fixed learned rows were replaced because they close the schema; a separate definition encoder adds a model/dependency, while bag-of-words loses contextual modeling. Packed shared-encoder definitions remain the chosen representation, with real forward/backward cost rather than a free lookup. Their historical measurements below are not new pair-context-cutover results.

## Completed implementation

### Canonical identity and native schema boundaries

- The audited inventory contains **529 positive canonical directed identities plus EMPTY**, covering **941 positive native aliases**. Only reviewed equivalent predicates share identities. Source-native P17/P450 exceptions and 29 KLUE relations remain distinct.
- `OntologyConfig` records ordered canonical `labels`, `no_relation`, `relations` with explicit `id`/`name`/`description`, and `version`. Supplied JSON must include `version`; constructor defaults do not make the JSON field optional.
- Each `OutputSchemaConfig` keeps native labels and an explicit native-to-canonical `label_mapping`, including EMPTY. Mapping completeness, known targets and unique canonical targets within each schema are validated.
- Native annotation/evaluation records and emitted named-schema aliases remain native. Canonical sharing does not expand rated facts, turn unknown partial-source annotations into negatives or merge source-specific unresolved meanings.

### Shared definition encoding and dynamic relation consumers

- Each `name + "\n" + description` is encoded by the existing source encoder as a separate isolated document. IDs and source namespaces do not enter the relation text. Definitions are packed, masked-mean pooled and normalized to per-vector RMS 0.02.
- Definition encoding runs once per physical training batch or extraction call. All ten rounds and final scoring reuse the resulting relation vectors. There is no detached/static definition cache during training.
- A shared H→H projection and scaled slot/relation dot product replace fixed label embeddings and the label-wide classifier/bias. A shared H→K relation-vector projection replaces the circuit relation table.
- The final whole-triplet MLP receives the same relation vectors. Duplicate features use the relation-marginal expectation of those vectors, replacing an R-wide input with a fixed-width semantic feature.
- Training streams relation-vector adjoints across round-local backward calls, then backpropagates through the one shared definition-encoder graph. The encoder freeze setting governs both source and definition encoding.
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

### Explicit selected-width checkpoint cutover

- Target model `multilingual_semantic_relation_triplet_diffusion_z16_v5`, learned-output `text_conditioned_relation_cached_endpoint_scorer_v8`; selection stays `gpu_retained_tuple_pool_semantic_relation_final_mlp_v4`.
- Sole converter: `src/train/scorer_width_conversion.rs` / `src/bin/migrate_scorer_width.rs`. Source is native pair-context v4 / `text_conditioned_relation_pair_context_scorer_v7`, fixed radius24, learned 2H first width and trained pair projection. No alternate-width flag or old conversion chain remains.
- For source width `w=2H`, CUDA duplicates tuple-input columns/bias and **learned pair-weight columns**. Hidden weight V becomes `[0.5V+E; 0.5V-E]`, with deterministic nonzero varied-direction E at 1% of old RMS (RMS floor `1e-8`). Balanced outgoing sums preserve features/scores/evidence within FP tolerance while breaking duplicate-channel training symmetry. No resume RNG is consumed/reset.
- **Only four fresh ParamIDs/no inherited Adam:** `tuple_input.weight`, `tuple_input.bias`, `tuple_hidden.weight`, `pair_context_input.weight`. Preserve every other payload/ID exactly, including hidden bias and both output heads. Remove only those four old optimizer states; retained moments/scalars/local clocks stay byte-value identical. The entire optimizer archive is therefore **not** byte-identical.
- Entire saved resume JSON is **byte-for-byte** unchanged, including recorded options, loader labels/cursors, RNG, schedule, learning rate, freeze and best/latest F1. Preserve tokenizer, ontology, historical best and candidate policy; no F1 reset.
- Source is immutable/flat/checksummed; destination is a new bundle outside it. Native `--write-resume-options BUNDLE --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json` exclusively creates options changing only output, without service control or JavaScript full-width-counter roundtrips.
- Actual migrated parameters verified: **92,920,051→97,648,883** (+4,728,832). CUDA H4/H512 preservation/symmetry, selected native/replay, independent retained-state verification and real CLI passed. **Saved 923/924** and independent saved 924 learning proof also passed: every resized parameter changed from the initialized selected bundle, retained its ID and had both Adam moments.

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

**Current decision: keep 2048→512→1 running and measure F1 before considering 4096→1024→512→1.** The user expects current expressivity is likely sufficient; F1 decides, not width alone. Future first width 4096 is 8H at H512 and divisible by 128. A possible preserving migration duplicates 2048 first-layer/input-pair channels to 4096, then introduces a 1024-wide paired `[V,-V]` layer and a `[I;-I]` map back to 512: `SiLU(z)-SiLU(-z)=z` preserves the original preactivation before the existing final SiLU. The final 512 feature and public-evidence interface can stay unchanged. This is a reasoned design, not an implemented conversion; any future authorization needs its own strict migration/admission, not the current v4→v5 command. **Cost is unmeasured**; expected above measured 3500 because the first layer is wider, but that is an estimate rather than GPU evidence. Historical 3500 remains comparison only. No expansion is authorized or automatic.

## Selected-width deployment evidence

The six-artifact selected CUDA build completed in **156.250s**. A test-only autodiff fixture was corrected to use `.autodiff()` rather than assuming `.to_device()` attaches autodiff; test artifacts rebuilt in **36.527s**, with production bytes unchanged. Corrected actual-CUDA gates passed: `scorer_width_preserves_function_source_gradients_and_retained_state_gpu` at H4/H512 **20.965s**, and selected-width `gpu_endpoint_cache_replay_matches_independent_native_autodiff` **15.664s**.

Real checkpoint922CUDA migration took **12.783s**; native options export **2.993s**. The independent verifier confirmed **664 unchanged model tensors and1,328unchanged Adam moment tensors**, exact retained IDs/payloads/scalars/clocks, exactly four fresh resized IDs, byte-identical resume and output-only options. Actual parameters are **92,920,051→97,648,883**.

Real custom four-class/21-token migrated-bundle CLI extraction took **52.779s**, with all ten rounds and source/token/label invariants passing. It produced10,946retained candidates and207relations: execution evidence, **not accuracy**. Temporary probe sources/executables were removed; no production three-variant mode remains.

The 2048 trainer resumed at **19:49:16 UTC on 2026-11-03**, from 922, and completed **saved 923/924**, with encoder unfrozen, model/Adam changed and no stop/revert:

| Saved update | Update wall seconds | Source tokens | Physical microbatches | Loss | Gradient norm | Learning rate |
|---|---:|---:|---:|---:|---:|---:|
| 923 | 317.090094 | 8,156 | 2 | 11.861508 | 26.260630 | 0.00019767319082453889 |
| 924 | 286.473029 | 8,113 | 5 | 6.620607 | 13.976155 | 0.00019766666030604084 |

Independent saved924inspection compared against the initialized selected bundle and confirmed that **all four resized parameters changed**, kept their selected IDs and had **both Adam moments**: `tuple_input.weight[2569,2048]`, `tuple_input.bias[2048]`, `tuple_hidden.weight[2048,512]` and `pair_context_input.weight[1536,2048]`. This is actual saved learning, not merely service startup or nonempty fixture gradients.

These differing batches and restart costs establish **no controlled runtime delta**. Training remains running, with next scheduled validation **936**. Keep 2048 running and measure F1 before considering 4096→1024→512→1; no automatic expansion or rollback.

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

The narrow run reached saved 884 before the earlier capacity cutover; source/best remain immutable under `wide-scorer-20261103/preserved-narrow-scorer`. Wide/deep updates 885/886 took 311.000/99.186s for 5/2 physical microbatches and 8,166/7,738 tokens, finite losses/gradients, encoder unfrozen; saved 886 was observed at 17:16:19 UTC. These historical variable-batch timings are not controlled speed evidence. That run reached 897 and was preserved under `pair-context-20261103/preserved-wide-scorer`; pair-context continuation reached 922. Selected 2048 migration/CLI/focused gates and actual saved 923/924 passed, with independent proof all four resized parameters learned. Learning rate/schedule/freeze/data/RNG were inherited, and training remains running. Keep 2048 running and measure F1 before considering 4096→1024→512→1; 3500 is historical only. No automatic expansion/rollback/historical-best overwrite.
