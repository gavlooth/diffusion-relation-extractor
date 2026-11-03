# Text-conditioned relation cutover

## Decision and current state

The production model now conditions relation scores on supplied names and definitions, rather than fixed learned label rows. Implementation, focused CUDA/metadata checks, preserved-copy migration, both real CLI extraction smokes and six saved finite joint-training updates are complete. Training resumed from852 and reached saved858 at **15:52:47 UTC on 2026-11-03**, with the encoder unfrozen and model/Adam payloads advancing. Training remains running; no rollback or schedule reset was performed.

The current specifications are [the triplet design](docs/triplet_diffusion_design.md) and [SPEC](docs/SPEC.md). [README](README.md#commands) documents the actual CLI, required supplied-ontology JSON fields and the single supported semantic migration. The old GPU execution work plan is superseded, not another pending implementation or selectable runtime.

## Design alternatives

| Design | Benefit | Cost and decision |
|---|---|---|
| Fixed learned relation rows and label-wide output parameters | Cheap indexed relation lookup | Closed schema; unseen relations require learned rows and parameter-shape changes; replaced |
| Separate definition encoder or bag-of-words text features | Relation text without using the source encoder | Separate encoder adds a model/dependency and training workload; bag-of-words weakens contextual definition modeling; not selected |
| Shared existing encoder, document-isolated packed definitions encoded once | Contextual relation meanings, shared learned weights and per-call inventories without weight reload | Extra definition-token forward/backward cost, reused across all ten rounds and the final scorer; selected |

Packing and reuse avoid repeating definition encoding across rounds; they do not establish a measured speedup. The model change requires new training and quality evaluation, not equivalence with fixed-label checkpoints.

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

### Explicit checkpoint cutover

- Native loading requires `multilingual_semantic_relation_triplet_diffusion_z16_v2` and `text_conditioned_relation_ten_round_gpu_pool_final_scorer_v5`; fixed-label bundles are rejected rather than silently initialized or reinterpreted.
- `src/train/semantic_conversion.rs` and `src/bin/migrate_semantic_relations.rs` provide the sole current converter. The former importer/radius/scorer/GPU-pool converters, binaries and their helper instructions are removed, not retained as dormant migration paths.
- Conversion accepts the declared native fixed-relation final-scorer source policy and writes a new flat, checksummed bundle outside the preserved source. It never replaces a live latest directory or changes a service.
- Unchanged tensor payloads, ParamIDs, Adam moments/clocks, tokenizer, RNG, data cursors, schedule and freeze state are preserved. Superseded relation parameters and their optimizer records are removed; new shared projections and the changed duplicate relation-feature block are honestly initialized. The duplicate source/subject/object rows are copied into a fresh replacement parameter with fresh optimizer state.
- Only the saved loader label inventory changes to canonical IDs. `semantic_relation_conversion.json` records the source checksums and exact tensor changes. Incomparable F1 selection history is cleared on native resume, not used to claim equivalence.
- `--write-resume-options BUNDLE --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json` uses native serialization and exclusive file creation, changing only recorded `output`. It preserves full-width counters without JavaScript Number roundtrips and does not launch training.

## Completed checks and migration evidence

The completed integration checks are **12 focused actual-CUDA tests** and **8 metadata/contract checks**. Coverage includes dynamic relation count/permutation and semantic consumers, definition-encoder/projection/scorer gradient participation, native mapping and output contracts, and unseen supplied relations with the same model shapes.

The completed migration preserved **662 unchanged model tensors and 1,324 Adam moment tensors byte-for-byte** and introduced three replacement/shared parameter matrices. Parameter count changed from **90,264,993 to 89,506,547**. Preservation applies to unchanged state, not to newly initialized semantic parameters or their eventual predictions. Conversion success alone is not training, throughput or quality evidence.

Both real CUDA CLI smokes passed against migrated checkpoint852 on the same 21-token source. Supplied extraction with four classes completed in **49.452s**; native SREDFM extraction with 401 allowed classes completed in **81.846s**, encoding all 530 configured definitions. Both executed all ten rounds and passed source/label invariant checks. Fresh semantic projections emitted 220 and 255 relations respectively; this establishes execution, not accuracy. These end-to-end wall times neither isolate definition-encoding cost nor establish production training throughput.

## Production continuation

One integration owner controls builds, CUDA windows, checkpoint artifacts, services and final proof updates. Do not run parallel independent GPU verification or replay broad historical suites. Preserve original checkpoints and historical best weights; do not automatically roll back source or saved progress on a performance or quality miss.

Six real updates853–858 completed with finite losses/gradients and were saved. Update times were155.355,324.872,121.699,168.820,181.248 and341.635seconds for2,6,3,5,5 and7physical microbatches respectively; each contained7,791–8,189source tokens. These are actual loader-through-optimizer wall times, excluding validation/checkpoint work, not a controlled speed comparison. Definition encoding adds work, but its isolated cost and peak memory were not measured.

Continue the existing joint run and scheduled validation; no extra full-cohort replay, threshold tuning or automatic rollback is requested. Historical fixed-label F1 does not establish semantic-model quality after initializing the new projections. No semantic-cutover quality improvement or speedup is asserted.
