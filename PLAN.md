# Wide/deep final-scorer capacity cutover

## Decision and current state

The approved change widens and deepens the final whole-triplet scorer from `(5H+9)→H→1` to `(5H+9)→2H→H→1`, with SiLU after both hidden layers: **2569→1024→512→1** at production H512. Implementation, four focused actual-CUDA checks, one metadata check, preserved-copy migration, real migrated-bundle CLI extraction and two saved finite joint-training updates are complete. The narrow run was gracefully saved at **884** and preserved under `wide-scorer-20261103/preserved-narrow-scorer`. The wide/deep run reached **saved886 at17:16:19UTC on2026-11-03**, with encoder unfrozen and advancing model/Adam payloads.

The current specifications are [the triplet design](docs/triplet_diffusion_design.md) and [SPEC](docs/SPEC.md). [README](README.md#commands) documents the actual CLI, supplied-ontology JSON and the sole supported converter, `migrate_scorer_capacity`. Superseded semantic-converter instructions are removed; old implementations are recoverable from commits, not selectable runtime paths. The existing text-conditioned relation representation and **529-positive canonical ontology** do not change in this capacity upgrade.

## Approved capacity choice and alternatives

| Design | Benefit | Cost and decision |
|---|---|---|
| Width only: `(5H+9)→2H→1` | More first-layer channels without another nonlinear hidden layer | Does not add depth and changes the feature width seen by the H-dimensional public-evidence head; not selected |
| Depth only: `(5H+9)→H→H→1` | Another learned nonlinear layer while keeping H-dimensional features | Leaves the first hidden width at H; a naive identity middle layer followed by another SiLU does not preserve the old `SiLU(z)` feature; not selected |
| **Chosen: combined width and depth, `(5H+9)→2H→H→1`** | More channels plus another learned nonlinear layer, while retaining H-dimensional score/evidence inputs | Adds affine/activation and backward work; the paired-sign transform below preserves the old initial function without changing the evidence head |

The combined design is already approved, not an open width search. Added capacity is not evidence of improved quality or speed; no measured speed gain is claimed. The larger scorer still runs only in round ten, not during recurrent evidence updates.

### Unchanged relation-representation decision

The existing shared source encoder processes document-isolated packed definitions once per physical batch or extraction call and reuses them across all ten rounds and final scoring. Fixed learned rows were replaced because they close the schema; a separate definition encoder adds a model/dependency, while bag-of-words loses contextual modeling. Packed shared-encoder definitions remain the chosen representation, with real forward/backward cost rather than a free lookup. Their historical measurements below are not new capacity-cutover results.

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

### Wide/deep tuple feature and GPU backward

- `denoiser.tuple_input` keeps its name but now has weight `[5H+9,2H]` and bias `[2H]`. New `denoiser.tuple_hidden` has weight `[2H,H]` and bias `[H]`.
- The feature is `SiLU(tuple_hidden(SiLU(tuple_input(features))))`. Existing `scoring_output` `[H,1]` and public `evidence_output` `[H,H]` keep their weights and H-dimensional input.
- GPU replay recomputes both affine/SiLU layers and propagates the score VJP through `tuple_hidden`, `tuple_input` and the existing source/tuple paths. The unique source-span cache and its single native backward remain shared; `MAX_REPLAY_ROWS=8192` is unchanged for forward and backward.
- Final own-circuit logP remains a detached numeric input. Circuit-only soft evidence, proposals, ten-round recurrence, selection policy, losses and final-only scorer scheduling are unchanged; no CPU numerical path is added.

### Explicit checkpoint cutover

- Native loading requires model `multilingual_semantic_relation_triplet_diffusion_z16_v3` and learned-output policy `text_conditioned_relation_wide_deep_scorer_v6`. The candidate-selection policy remains `gpu_retained_tuple_pool_semantic_relation_final_mlp_v4`; changing scorer capacity does not change the selector.
- `src/train/scorer_capacity_conversion.rs` and `src/bin/migrate_scorer_capacity.rs` provide the sole current converter. It accepts the narrow semantic v2 model and `text_conditioned_relation_ten_round_gpu_pool_final_scorer_v5`, not a fixed-label source or a chained legacy migration.
- Conversion requires CUDA and writes a new flat, checksummed bundle outside the preserved source. It never replaces a live latest directory or changes a service. All source checksums and exact parameter changes are recorded in `scorer_capacity_conversion.json`.
- For old `z=xW+b`, widen `tuple_input` to `[W,-W]` and `[b,-b]`; initialize `tuple_hidden` to the vertical stack `[I;-I]` with zero bias. `SiLU(z)-SiLU(-z)=z`, so the second SiLU recovers the old H-dimensional `SiLU(z)` feature, up to floating-point arithmetic. Thus the unchanged score/evidence heads initially preserve their outputs; future optimizer trajectories need not be identical.
- Only the replaced `tuple_input` weight/bias and new `tuple_hidden` weight/bias have fresh ParamIDs and fresh, lazily created Adam state. Old `tuple_input` Adam records are removed. Every other model payload, ParamID, Adam moment and clock—including both output heads—is retained.
- Resume JSON is copied byte-for-byte, including options, RNG, loader labels/cursors/data, schedule, learning rate, freeze state and best/latest F1. The canonical ontology is not rewritten. There is **no capacity-driven selection-policy or F1 reset**; native resume retains its existing policy-identity checks.
- `--write-resume-options BUNDLE --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json` uses native serialization and exclusive file creation, changing only recorded `output`. It preserves full-width counters without JavaScript Number roundtrips and does not launch training.

## Completed capacity checks

| Focused check | Result | Recorded wall time |
|---|---|---:|
| Actual-CUDA scorer replay/native forward and VJP | Passed | 12.278s |
| Function-preserving features, scores, evidence and gradients | Passed | 5.703s |
| Real ten-round rollout, backward and extraction fixture | Passed | 110.498s |
| Actual CUDA converter transform at H4/H512 with parameter/Adam preservation | Passed | 15.068s |
| Closed-bundle metadata rejection | Passed | 0.063s |

These are **four actual-CUDA checks and one metadata check**. The integrated CUDA build completed in **365.148s**. The real preserved-copy migration from884 then completed on CUDA in **21.482s**: **663 unchanged model tensors and 1,326 Adam moment tensors** were retained byte-for-byte, resume JSON was byte-identical, and exported options changed only managed output. Parameter count increased from **89,506,547 to 91,347,187**.

Real migrated-bundle CLI extraction with a custom four-class ontology on a 21-token source passed in **48.066s**, completing all ten rounds and source/label invariant checks. This is actual production extraction execution, distinct from the rollout fixture; it is not a quality measurement or a controlled comparison with historical CLI times. No measured speed gain is claimed.

## Historical semantic-cutover evidence

Before the capacity upgrade, the semantic cutover completed **12 focused actual-CUDA tests** and **8 metadata/contract checks**. Coverage included dynamic relation count/permutation and semantic consumers, definition-encoder/projection/scorer gradient participation, native mapping and output contracts, and unseen supplied relations with the same model shapes.

That earlier migration preserved **662 unchanged model tensors and 1,324 Adam moment tensors byte-for-byte** and introduced three replacement/shared parameter matrices. Parameter count changed from **90,264,993 to 89,506,547**. These are historical semantic-conversion counts, not capacity-conversion counts; preservation applied to unchanged state, not newly initialized semantic parameters or their eventual predictions.

Both real CUDA CLI smokes passed against migrated checkpoint852 on the same 21-token source. Supplied extraction with four classes completed in **49.452s**; native SREDFM extraction with 401 allowed classes completed in **81.846s**, encoding all 530 configured definitions. Both executed all ten rounds and passed source/label invariant checks. Fresh semantic projections emitted 220 and 255 relations respectively; this establishes execution, not accuracy. These end-to-end wall times neither isolate definition-encoding cost nor establish production training throughput.

## Production continuation

One integration owner controls builds, CUDA windows, checkpoint artifacts, services and final proof updates. Do not run parallel independent GPU verification or replay broad historical suites. Preserve original checkpoints and historical best weights; do not automatically roll back source or saved progress on a performance or quality miss.

The earlier semantic run resumed from852 and reached saved858 at **15:52:47 UTC on 2026-11-03**. Six real updates853–858 completed with finite losses/gradients, an unfrozen encoder and advancing model/Adam payloads. Update times were155.355,324.872,121.699,168.820,181.248 and341.635seconds for2,6,3,5,5 and7physical microbatches respectively; each contained7,791–8,189source tokens. These are actual loader-through-optimizer wall times, excluding validation/checkpoint work, not a controlled speed comparison. Definition encoding adds work, but its isolated cost and peak memory were not measured.

The narrow run reached saved 884 before the graceful capacity cutover. Its preserved source and historical best weights remain immutable. Resumed updates 885/886 completed in 311.000/99.186 seconds for 5/2 physical microbatches and 8166/7738 tokens, with finite loss and gradient norm. Saved 886 was observed at 17:16:19 UTC. These different batches, including restart work, are not a controlled speed comparison. Continue joint training with unchanged learning rate, schedule, encoder freeze state, data and RNG; no extra full-cohort replay, threshold tuning, selection-history reset or automatic rollback. The larger 3500-wide proposal is deferred by the user unless further capacity is needed.
