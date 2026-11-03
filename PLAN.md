# Local supporting-text pair-context cutover

## Decision and current state

The approved change adds dedicated local supporting text to the existing wide/deep final whole-triplet scorer. Its first preactivation is the **sum of the unchanged 2569-feature projection and a cached `3H→2H` pair-context projection**, followed by **1024 SiLU→512 SiLU→1** at production H512. The old `tuple_input` matrix itself is not widened or replaced. Whole-document context and the existing five H-dimensional features plus nine numeric features remain present.

Implementation, **eight focused actual-CUDA checks and one metadata check** are complete. The corrected CUDA build took **370.72s** after two compile-integration fixes. The old wide/deep run was gracefully saved at **897** and preserved under `pair-context-20261103/preserved-wide-scorer`. Real preserved-copy migration passed in **11.266s**, including byte-preservation and actual parameter-count verification; a real migrated-bundle CLI smoke passed in **49.359s**. Joint training resumed from 897 and reached **saved 899 at 18:08:36 UTC on 2026-11-03**, with finite losses/gradients and encoder unfrozen. The new pair-context weights changed from zero and acquired both Adam moments.

The current specifications are [the triplet design](docs/triplet_diffusion_design.md) and [SPEC](docs/SPEC.md). [README](README.md#commands) documents the actual CLI, supplied-ontology JSON and sole supported converter, `migrate_pair_context`. Superseded scorer-capacity conversion instructions and implementation are removed; earlier implementations remain recoverable from commits, not selectable runtime paths. The existing text-conditioned relation representation and **529-positive canonical ontology** do not change.

## Approved local-context choice and alternatives

| Design | Benefit | Cost and decision |
|---|---|---|
| Re-encode a pair crop | Directly contextualizes a pair-specific text window | Expensive repeated encoder work; not selected |
| Per-candidate source attention | Learned token weighting for each candidate | Repeats token work across owners/relation variants; not selected |
| **Chosen: GPU-cached left/gap/right means and projection per unique pair** | Explicit local supporting text using existing `h_final`, without another encoder pass | Pooling/projection work is reused; actual quality, latency and memory effects still require measurement |

This local-information input is not a new width search or loss change. The larger **3500-wide** proposal remains deferred. No quality or speed improvement is promised. The MLP still runs only for terminal scoring, not recurrent evidence updates.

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

### Additive tuple input and GPU backward

- `denoiser.tuple_input.weight[5H+9,2H]`, its bias and existing `tuple_hidden[2H,H]` stay unchanged. Add only bias-free `denoiser.pair_context_input.weight[3H,2H]`, initialized to zero.
- The feature is `SiLU(tuple_hidden(SiLU(tuple_input(old_features) + pair_context_input(local_means))))`. Existing `scoring_output[H,1]` and public `evidence_output[H,H]` keep their weights and H-dimensional input.
- Concatenate three H-dimensional means from existing source `h_final`: up to **24 tokens left of the earlier mention**, the **full exclusive gap**, and up to **24 tokens right of the later mention**. Flanks reuse `dre_attention::LOCAL_ATTENTION_RADIUS=24`, not a new configuration option. No extra encoder pass, truncated gap or replacement of document context is introduced.
- Inclusive mention endpoints are converted to document-clamped pooling intervals. Document-reset GPU prefix sums prevent packed-document leakage. Overlap/adjacency gives a zero gap; empty intervals give zero, and EMPTY/invalid pairs have all-zero local input. Physical left/gap/right order can be shared by reversed roles; the existing role-specific features retain subject/object direction.
- GPU sorting/grouping uses compact canonical span IDs, not overflow-prone global-token fourth-power keys. Pooling and projection run once per unique pair in each scoring union, reused across owners and relation variants. Only unique-count scalars are read for allocation sizing; no candidate/span/score downloads are introduced.
- GPU replay propagates score VJPs through the existing hidden layers and new pair projection, scattering shared pair/span adjoints into one attached native cache backward. `MAX_REPLAY_ROWS=8192` remains unchanged. Public evidence uses the same local summaries. Round-local caches are recreated, never reused across independent backwards; source and definition adjoints feed their existing shared encoder backward paths.
- Zero projection preserves existing scores/public evidence while allowing a nonzero projection-weight gradient. Source-gradient proof uses nonzero projection weights, since the new source branch is zero at initialization.
- Final own-circuit logP stays detached. Circuit-only soft evidence, proposals, all ten rounds, native labels/partial-negative supervision, selection policy, losses, final-only scorer scheduling, RNG, data and freeze state remain unchanged. No CPU numerical fallback is added.

### Explicit checkpoint cutover

- Native loading requires model `multilingual_semantic_relation_triplet_diffusion_z16_v4` and learned-output policy `text_conditioned_relation_pair_context_scorer_v7`. The selector remains `gpu_retained_tuple_pool_semantic_relation_final_mlp_v4`.
- `src/train/pair_context_conversion.rs` and `src/bin/migrate_pair_context.rs` provide the sole current converter. It accepts a preserved wide/deep semantic v3 model with `text_conditioned_relation_wide_deep_scorer_v6`; the superseded scorer-capacity converter is removed rather than retained as a chain or fallback.
- Conversion requires CUDA and writes a new flat, checksummed bundle outside the preserved source. It never replaces a live latest directory or changes a service. `pair_context_conversion.json` records source checksums and the sole added zero matrix.
- Only `denoiser.pair_context_input.weight[3H,2H]` gets a fresh ParamID and no initial Adam state. **Every existing model payload and ParamID is retained**, including all old scorer weights. The **entire Adam file** is copied byte-for-byte: no removed/reinitialized moments or clocks.
- Resume JSON is copied byte-for-byte, including options, RNG, loader labels/cursors/data, schedule, learning rate, freeze state and best/latest F1. Tokenizer and ontology are unchanged. There is **no selection-policy or F1 reset**; native resume retains existing policy-identity checks.
- `--write-resume-options BUNDLE --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json` uses native serialization and exclusive file creation, changing only recorded `output`. It preserves full-width counters without JavaScript Number roundtrips and does not launch training.
- At H512, `[1536,1024]` adds **1,572,864 parameters**. The actual real-bundle verifier confirmed the expected **91,347,187→92,920,051** count.

## Completed pair-context checks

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

The narrow run reached saved 884 before the earlier capacity cutover; that preserved source and historical best weights remain immutable under `wide-scorer-20261103/preserved-narrow-scorer`. Wide/deep resumed updates 885/886 took **311.000/99.186s** for **5/2** physical microbatches and **8,166/7,738** tokens, with finite losses/gradient norms and an unfrozen encoder; saved 886 was observed at **17:16:19 UTC**. Those historical variable-batch times are not a controlled speed comparison. The wide/deep run subsequently reached **saved 897** and was gracefully preserved under `pair-context-20261103/preserved-wide-scorer`. Pair-context migration, real extraction and saved learning checks passed; joint training remains running after **saved 899**. Continue with unchanged learning rate, schedule, encoder freeze state, data and RNG; no extra full-cohort replay, threshold tuning, selection-history reset or automatic rollback. The larger 3500-wide head and loss changes remain deferred.
