# Soft-masked diffusion relation extraction

The extractor predicts source-grounded triplets from runtime relation definitions. The approved [true soft diffusion design](docs/true_soft_diffusion_design.md) uses a centered Gaussian process on annotation fields and a normalized joint circuit; the binding [diffusion contract](docs/references/soft_diffusion.md) records D1–D10 and their sources. The owner said “ok implement the diffusion” on 2026-11-15; this authorizes implementation, not deployment or long training.

**Correctness is not a quality result.** H016's `KILLED` verdict and frozen evidence remain unchanged. Prior v8/v9 deployment and capacity observations below describe their historical mechanisms, not the new diffusion implementation. Twelve calls do not establish quality, latency or refinement benefit.

The2026-11-13 capacity cutover built source `6c30b3ea` once in283.38s using the stable CUDA cache, migrated fresh saved5258→5258 with no lost completed updates, and resumed ordinary saved5259–5261. Native proof checked657 model/1314 Adam tensor maps;407 unchanged model/814 Adam tensors and the entire learned head/EMPTY state were exact, with raw resume/clocks retained. Small actual-CUDA module fixtures measured maximum bank/head-interface drift2.384e−7, source/relay drift1.192e−7, and0/256 known-margin route-symbol changes; this was not a paired full-circuit output comparison.

The first three normal updates took261.055s/71.030s/79.638s for8187/8108/8101tokens,9728/9472/13056total slots across2/2/3microbatches and38/37/51documents. First-update cold shape/cache effects and changing packing preclude a warmed-throughput claim; timing excludes validation/checkpoint. Added encoder/FFN moments were live at the first save, and the bank's initially zero gradient became nonzero by its third ordinary update. Production remains indefinite with native54 every24 and scheduled40 every240; no post-growth F1 superiority claim follows. Detailed evidence is under `/home/christos/dre-scratch/experiments/H023-combined-capacity-growth/`.
The preceding capacity observations are historical, not verification of the new diffusion process.


## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoints/bytes marginalized. Incoherent positive proposals are invalid, never fabricated EMPTY labels. Capacity is `next_power_of_two(max(256,ceil(T/2)))` per document, determined by source length, not gold or entity count. Source bytes, token IDs, packed-document boundaries and supplied observations are immutable.


The state retains centered master coordinates and full legal log distributions over the relation and four canonical raw-boundary endpoint supports. Positive NONE is distinct from inactive EMPTY. Free fields begin at the information-free erasure with uniform legal probabilities and zero visibility; genuinely supplied values remain fixed. Each time-conditioned denoiser call reads the soft mask/value mixture, exchanges states across document slots and applies evidence to a fresh normalized shared-root circuit.

Extraction runs K=12 calls. Each nonfinal call draws a single unrestricted clean document assignment and uses the analytic Gaussian bridge to produce the next revisable state; the last call provides discrete clean reconstruction. Separately, 160 positive output proposals per slot are allocated as 13 on calls 1–8 and 14 on calls 9–12, alongside EMPTY and a legal final modal tuple. Output validity filtering never changes the reverse distribution.

All pooled candidates are evaluated under the **last** circuit. Ranking/abstention use event logP minus the same slot's EMPTY logP. A fact's rank is the maximum of those log odds across slots; its reported probability is that winning slot's normalized event probability. Repeated proposals never add probability. There is no learned final scorer, scorer loss/replay, episode/history feedback or predicted absorbing commitment. Gold-only diagnostic events do not enter the inference pool.

Tuple features and cached physical-order left/gap/right source means remain only for `evidence_for_candidates`, not fact ranking or state feedback. The 24-token flanks reuse `dre_attention::LOCAL_ATTENTION_RADIUS=24`; the entire exclusive gap is retained, document boundaries are respected, and overlapping/empty intervals contribute zero. The existing H2 prior supplies full-source start/end priors without decoding or admitting mentions.

All source-local attention, including hybrid relay-local reads and the H2 prior, uses fixed radius24: at most49 own-document local keys, plus16 own-document relay keys in hybrid attention. Historical radius128 measurements do not measure this implementation. Encoder components and definition encoding remain shared.

The pinned source already has the 20-block width640 encoder and head width512, with ten attention heads of width64, ten wavelet groups of width64, SwiGLU1536 at blocks5/10/17 and3072 at block20. Token lookup width256, four streams, sixteen relays and Kron internals remain. Both raw640-wide banks use the existing residual map `h_head=h_raw[:512]+h_raw[512:] @ encoder_bank_projection.weight[128,512]`; unrelated encoder geometry and learned payloads are preserved. The old four EMPTY-depth biases are removed by this diffusion change.

The current H033/H036 implementation identity is model `multilingual_semantic_relation_gaussian_soft_diffusion_z16_v11`, not the frozen source's `multilingual_semantic_relation_soft_diffusion_z16_v9`. Both use encoder640/head512; version10 introduced the Gaussian process and version11 replaces intrinsic circuit AdamW with exact paper Eq.(9), not capacity growth. Only normalized initial/transition weights use dual-flow with base-chain reach scaling, alpha0.05 and no momentum; runtime leaf/gate/document-root generators remain neural AdamW. Its objective remains `document_proper_clean_ce_k_completion_entropy_half_direct_own_v6`, random-key policy `document_occurrence_logical_slot_semantic_field_noise_purpose_v4` and candidate selection `gpu_final_canonical_event_empty_log_odds_total160_v6`. The retained learned-output policy remains `text_conditioned_relation_definition_projection_v9`; that suffix is not the model version. Exact identities and intentional circuit-tensor migration are listed in [SPEC](docs/SPEC.md#checkpoint-boundary). Implementation identity alone is not runtime or quality proof.

### Text-conditioned relations

The audited training inventory `audited-directed-637-v2` has **637 non-EMPTY canonical directed identities plus EMPTY**, mapped from **1,078 non-EMPTY native aliases**, including rated-negative-only predicates. Canonical IDs identify directed predicates, not source namespaces. Only reviewed equivalent predicates share an identity; source-native P17/P450 exceptions and the 29 KLUE relations remain distinct.

| Native dataset | Classes including `NO_RELATION` |
|---|---:|
| KLUE | 30 |
| REDFM | 33 |
| Re-DocRED | 97 |
| SREDFM | 401 |
| WebRED | 522 |

WebRED discovery previously omitted **137 predicates with no positive training annotations**, losing the vocabulary needed to represent **2,480 explicit negative candidate ratings**. Discovery now reads `metadata.candidate_label` on `NO_RELATION` records as well as positive annotations. Of those aliases, 29 map to existing reviewed canonical identities and 108 require new definitions. These are known-false judgments about the exact rated directed pair and candidate predicate, not new positive gold or negatives for other labels/pairs. Inventory cache format 2 invalidates the old positive-only discovery cache.

The definition audit also replaces all 29 KLUE descriptions with their directed native semantics, corrects four source-native P17 descriptions and defines the two source-native P450 meanings from primary native examples. Native annotation records and evaluation labels stay native: each output schema has native `labels` and an explicit `label_mapping`, including `NO_RELATION` to itself. Missing mappings, foreign/unknown identities and duplicate canonical targets within a schema are rejected. Named-schema extraction emits that schema's native aliases. Existing per-document relation masks and source-specific loss/truth-table algorithms remain unchanged and correct: shared definition encoding does not make every dataset compete over all 638 identities. See [relation data](docs/relations_data.md#production-training-loader).

The shared source encoder processes each relation's `name + "\n" + description` in an isolated packed document. The shared residual bank map first produces512-wide vectors; mean pooling and RMS0.02 normalization then precede a learned bias-free H→H `relation_definition_projection`, with fresh identity initialization and no second normalization. Circuit, soft-state expectations, evidence and duplicate features share these vectors. Definitions run once per physical batch/extraction call; encoder freezing also freezes both projections.

The biased shared H→H relation head computes `(hidden W+c)·L̂_j/sqrt(H)` without inventory-sized learned rows. The bias-free H→K circuit projection and marginal expectation `p(R) @ L̂` retain inventory-independent shapes; unseen definitions use the same loaded weights.

| Design | Benefit | Tradeoff |
|---|---|---|
| Fixed learned relation rows | Cheap indexed lookup | Closed schema; unseen relations require new learned rows and shape changes |
| Separate text encoder or bag-of-words definitions | Independent relation representation | A separate encoder adds a model/dependency and training cost; bag-of-words loses contextual definition modeling |
| **Chosen: shared existing encoder, packed once and reused** | Contextual definitions, shared weights and arbitrary per-call inventories | Extra definition-token encoding and its training backward; cost and quality must be measured |

### Supplied spans

Provided-entity evaluation uses the same slots and rollout. Exact supplied spans constrain each positive endpoint jointly through a sparse factor inside the circuit, before normalization, sampling and likelihood. Independent endpoint masks and post-hoc discard are not equivalent. EMPTY remains unconstrained on endpoints, and an empty supplied inventory admits only EMPTY. No entity-pair expansion occurs.

Distinct provided entity IDs cannot share an exact raw mention interval: direct provided extraction rejects that ambiguity rather than overwriting membership. Explicit standalone provided diagnostics report skipped invalid inputs and their failures; backend, numerical and internal extraction errors still fail. Routine production validation executes proposed mode only on the complete native cohort, every 24 updates. It does not run or fabricate provided-mode results. Validation reports pooled `f1`, per-source `by_source` metrics and `selection_score`: micro F1 over the human-labeled sources REDFM and ReDocRED only. The best checkpoint is chosen by `selection_score`, because silver SREDFM supplies most validation gold but cannot measure precision. A resume state lacking the current `selection_score_identity` resets the stored best once, preserving every other resume field.

Full multi-identity provided diagnostics are not part of this change. Local checked diagnostic data contain shared spans in 695/2,200 documents (31.6%; 1,649 shared intervals), which is material for diagnostics, not evidence about the frozen native-validation cohort. Per-run native skip counts make that cohort's frequency measurable before deciding whether multi-identity support is worth adding. Provided mode is not used for production checkpoint selection.

### Terminal output

Final inference reads every candidate fact (the union of the legal facts proposed by any of the `readout_trajectories` independent reverse trajectories) by its inclusion probability: the probability that the canonical fact occurs anywhere in the document under the final circuit with its count node, averaged over the trajectories in probability space ([design §24.3](docs/true_soft_diffusion_design.md)). A fact is emitted when that probability exceeds `inclusion_threshold` (0.5, to be re-measured), subject to source/schema legality and document constraints; when constraints bind, the feasible set with the largest summed margin over the threshold is chosen. Exact and learned SameEntity/Duplicate checks do not invent labels or spans; repeated proposals do not add probability; ties keep the smaller raw fact. Solver limits and approximation are reported; exactness is over the available candidates, not the full source tuple domain. Public `raw_score` and `fact_probability` are the inclusion probability under the model, not calibrated correctness. Tuple-conditioned evidence is separate from state feedback.

Training and proposed extraction build SameEntity mentions from the same raw-span overlap convention, not from a pointer's interchangeable token-edge representation. A nonempty token cover must overlap the mention strictly; all normalization-overlapping covers are included. Empty byte-fallback covers inside the mention (including its start, excluding its end) are included as part of the character's token sequence. Thus `b` at `[1,2)` in `ab` with covers `[(0,1),(1,2)]` uses token interval `[1,2)`, never the preceding token.

## Training

An all-hidden detached circuit pass supplies gold-to-slot matching and candidate/negative inventory. Hungarian initialization and deterministic improving moves/swaps retain the existing sparse assignment search; it is not globally exact permutation matching or inference pruning.


Matching uses the detached all-hidden circuit; the observed event is fixed once, with exhaustive spare slots EMPTY and unknown partial-source slots integrated. A frozen conditional circuit supplies one canonical whole-document completion and its log probability. Uniformly sample time `j=1..K`: with equal branch probabilities use direct loss `2[K·NLL(X|S_j)+log r(X)]` on Gaussian-corrupted completion, or a separate `2·NLL(B|S_j^own)` on a detached reverse prefix. One attached pass is averaged by logical document; separately valid auxiliary losses remain. The entropy term belongs to the direct bound, while own exposure is an extra objective rather than a replacement.

Former scorer source-false masks now train normalized circuit tuple complements through `source_false_tuple_loss`: rated/checked false facts, wrong boundaries and exhaustive negatives, excluding positives, ambiguous aliases, native-illegal facts and unknowns. Deduplicate raw facts per owner; mean real-entity false and other false groups separately, then mean documents. Keep `partial_negative_tuple_loss` and exclude its exact owner/raw events from the source-false term so explicit partial negatives are not charged twice. This changes the probability loss, not the available supervision or a new loss knob.

REDFM/SREDFM linker supervision treats entries with the same canonical Wikidata entity ID as aliases, independently of local relation-annotation IDs. Bare QIDs and the standard HTTP/HTTPS Wikidata entity URIs identify the same entity; missing IDs, literal values, and other sources retain local cluster identity. This applies across languages. Exact raw-span matching and ambiguous-span handling remain unchanged, and no canonical alias expands mention-level relation ratings, partial-source negatives, or evaluation triples. WebRED role groups, KLUE endpoints, and Re-DocRED clusters currently have no canonical entity `source_id` in their converters.

Linker supervision uses unambiguous raw aliases and known same/different-entity labels. Duplicate supervision retains a sparse cover of known source facts and aliases; unknown identities are masked. These auxiliary targets never enter inference proposals or state feedback.

Detached matching/corruption passes retain no head tape. The attached denoising pass accumulates source/definition/prior adjoints for the shared encoder backward and one optimizer update per logical batch. Its actual runtime and memory require measurement; fewer attached passes alone do not establish a speedup.

## Commands

```sh
cargo run --release --bin prod_train -- --prepare-data OPTIONS.json
cargo run --release --bin prod_train -- --config OPTIONS.json
cargo run --release --bin extract -- --bundle runs/cached-endpoint/latest --schema redfm --input document.txt --report report.json
cargo run --release --bin extract -- --bundle runs/cached-endpoint/latest --schema redfm --entities mentions.json --input document.txt
cargo run --release --bin extract -- --bundle runs/cached-endpoint/latest --ontology ontology.json --input document.txt
```

The extraction input is raw UTF-8 from a file or stdin. `--schema` selects a declared native schema; it may be omitted only when the bundle records a default. `--ontology` supplies a per-call inventory using the same loaded weights and is mutually exclusive with `--schema`. Unseen IDs with explicit definitions need no weight reload. Supplied extraction emits the supplied positive IDs, not guessed native aliases.

`ontology.json` is an `OntologyConfig` object. **`version` is required in the JSON**, even though the Rust constructor has a default. Use a version for your supplied inventory, not the reserved audited-inventory version:

```json
{
  "version": "my-directed-relations-v1",
  "labels": ["NO_RELATION", "custom:mentors"],
  "no_relation": "NO_RELATION",
  "relations": [
    {
      "id": "NO_RELATION",
      "name": "No relation",
      "description": "No relationship is asserted between the directed subject and object."
    },
    {
      "id": "custom:mentors",
      "name": "Mentors",
      "description": "The subject person mentors or provides sustained professional guidance to the object person."
    }
  ]
}
```

`labels` must exactly match the ordered `relations[].id` list. IDs must be unique; IDs, names and descriptions must be nonempty. Include `NO_RELATION` with exactly the stable name and description shown above and set `no_relation` to `NO_RELATION`. A supplied ID that collides with a configured canonical ID or native alias must retain that configured relation's exact name and description.

`mentions.json` uses document-local raw byte intervals:

```json
{"entities":[{"id":"e1","mentions":[{"start_byte":0,"end_byte":5}]}]}
```

Without `--entities`, extraction defaults to `proposed_entities`; with it, extraction defaults to `provided_entities`. `--mode provided_entities|proposed_entities` makes the choice explicit. Every public surface is a slice of the original source; nothing is generated from the vocabulary.

Native validation with `eval_modes --modes proposed` skips the supplied-gold-entity diagnostic; `--modes all` is the default. Evaluation prints completed document counts, elapsed time and estimated remaining time, and shares unchanged encoded relation definitions across validation documents. Every standard validation batch writes `REPORT.proposed-tuples.json` beside the chosen `REPORT.json`; the separate explicit frozen `--split test` action remains unchanged. The sidecar's versioned manifest pins the bundle-manifest, model and evaluator hashes plus the exact ordered cohort identity, while each document records its source, language, canonical ID/hash and emitted tuples (entity IDs, source-byte spans and predicate). It is assembled from the same proposed extraction without another model load or forward, atomically finalized by same-directory rename, and retained as evaluation evidence—not a permanent source of labels. The report JSON schema is unchanged; if sidecar finalization fails, the report remains available and the command returns an error.

The previously measured Spark CUDA behavior and native54 F1/log-likelihood belong to the prior K4 mechanism, not this diffusion implementation. See [cost and verification evidence](docs/benchmarks/triplet_head_cost.md) for historical cohort identities and limitations. No new runtime or quality result is asserted here.

### Historical production continuation (2026-11-12)

The USER unit `dre-shared-scorer-20261101.service` now runs pinned commit `2c239a690442e714852c529cf22d211c74ed825c` from `/home/christos/dre-scratch/triplet-runs/soft-diffusion-20261112-2c239a69/source`, with the sibling `bin/prod_train` and mutable `run/`. Initialization is the separate immutable `initial-bundle/`, converted from the **live** `dataset-labels-20261103/run-1823b/latest` saved at step3417, not the raw2074 verification copy.

Compatible weights/Adam, full-u64 loader/RNG/cursor/schedule and counters were preserved. New model/objective/RNG identities are v7/v5/v3; new gamma initializes0.1. Production128document/8192token limits,512token/2048query row targets, FP32, unfrozen encoder, indefinite training, validation every24updates and checkpoint everyupdate are unchanged. The old pinned source, binary/options/checkpoint and unit backup remain available.

First new update3418 completed and saved:5documents/8082tokens,242.600251s, finite loss10.19317162 and gradient norm89.69452553, backing peak57,838,414,848B (not peak live). Gamma became0.09984279; depth0/1/2/3 exposure counts1/2/1/1 and six physical detached passes were recorded. Same idle-GPU/old-trainer/source-identity checks, fast-core affinity and parent/child supervision remain; `dre-soft-diffusion-heartbeat-20261112.timer` observes the new run and reported healthy. These are execution checks, not a quality improvement claim.

Evidence is under that root's `evidence/`, especially `summary.json`, `first-update.json`, `resume-preservation.json`, `final-live-state.json` and `cutover-pause.json`. Roll back only explicitly, using the retained old step3417 run (new-head progress cannot be loaded by the old architecture):

```sh
R=/home/christos/dre-scratch/triplet-runs/soft-diffusion-20261112-2c239a69
systemctl --user stop dre-soft-diffusion-heartbeat-20261112.timer dre-shared-scorer-20261101.service
cp "$R/rollback/dre-shared-scorer-20261101.service" "$HOME/.config/systemd/user/dre-shared-scorer-20261101.service"
systemctl --user daemon-reload
systemctl --user start dre-shared-scorer-20261101.service
```

### Historical checkpoint boundary and dataset label conversion

The following v8→v9 capacity-conversion details are historical. True-diffusion conversion instead validates actual source identity and tensor shapes, writes a new destination, preserves compatible model/Adam/cursor state and resets incomparable selection scores; it is a warm start under a new objective, not exact old-objective continuation.

The native-loading sentence and capacity-converter command below describe only that historical v9 source. They do not load or create current Gaussian modelv10; current conversion verifies the frozen sourcev9 and writes a separate modelv10 destination without widening encoder640/head512.

Historical v9 native loading was strict: model `multilingual_semantic_relation_soft_diffusion_z16_v9`, learned-output policy `text_conditioned_relation_definition_projection_v9`, objective `document_corrupted_gold_detached_prefix_denoising_v5`, RNG `document_occurrence_step_slot_sample_corruption_depth_v3` and selection `gpu_circuit_final_event_empty_log_odds_v5`. The head policy was already v9 in the width512 v8 model and did not change with encoder growth.

The explicit capacity converter writes a separate bundle outside the immutable native v8 source:

```sh
cargo run --release --features cuda --bin migrate_soft_diffusion -- \
  --source V8_BUNDLE --output NEW_V9_BUNDLE --source-kind capacity-growth
```

Old encoder submatrices retain their coordinates, except the declared normalization/gate rescaling and wavelet band-major scatter. Unchanged tensors, the learned head/EMPTY biases, IDs, loader/RNG/schedule and raw resume remain exact. Scaled coordinates carry covector Adam moments `m/c`, `v/c²`; added coordinates have zero moments with inherited tensor clocks, while the new residual-bank parameter starts at clock0. This preserves the initial function in real arithmetic, not bit-identical CUDA reductions or future AdamW trajectories. Native payload/reload and small actual-CUDA checks are separate from quality. Historical v6/v7 converters and their evidence describe earlier migrations; they are not width640 continuation instructions.

The separate dataset-label metadata converter, `migrate_dataset_labels`, changes audited ontology/output-schema metadata and `resume.loader.labels` in a new bundle, preserving compatible learned payloads and every other resume value. It is not an architecture compatibility reader or a replacement for `migrate_soft_diffusion`. Historical v6 dataset-conversion commands and measurements do not authorize continuation of this new model.


### Training and native resume

Training input uses a single `training_tokens` budget, or `train_indefinitely`; there is no silver-only warm start or curriculum transition. Version-3 loader snapshots retain sampled and emitted counters separately, pending immutable source references, source/language mixture counts, shard pass state and deterministic RNG state. Whole documents may cross the finite token endpoint; they are never truncated. Allocation-rejected documents do not consume the source budget. Unknown partial-source annotations remain unknown; exhaustive documents without entity pairs remain valid EMPTY supervision.

Each completed optimizer step returns unused allocator backing pages while preserving live model parameters and Adam moments. Step timing includes this cleanup before validation or checkpoint work.

Native resume keeps seed, freeze, optimizer schedule and loader identity strict while allowing managed output relocation and validation/profiling changes. Recovery journals must reconcile exactly; relocation never clears existing exclusions or pending records. Architecture conversion and averaged-weight initialization are explicit operations, not native-resume exceptions.

## Verification and GPU discipline

Production document-product and rollout value/gradient regressions are opt-in CUDA tests (`DRE_TEST_GPU=1`, `--ignored`, one test thread), not CPU tensor tests. Independent FP64 arithmetic and metadata checks remain on CPU. The uploaded source-truth regression seeds the backend with `20261015`.

The [real-checkpoint integration suite](docs/integration_suite.md), driven by `bun scripts/integration_suite.mjs`, uses explicit current bundle/options paths. Its shared update sequence checks overfit, final circuit event readout and allocator growth; separate checks compare trainer/evaluator settings and reject retired experiment code. Required checks are not evidence that they have run.

### Implementation and historical evidence

This source cutover does not itself establish successful integrated verification. H016 remains `KILLED`: the registered graph contrast moved in the wrong direction despite passing its correctness checks. The owner's implementation exception changes neither that verdict nor the frozen ledger/results and grants no deployment or long-training permission. See [PLAN](PLAN.md) for that dated decision and historical deployment evidence.

### Historical endpoint-cache and capacity measurements


Exact endpoint reuse has passed **five focused actual-CUDA gates**:

| Check | Recorded wall time |
|---|---:|
| Independent native oracle, raw-byte aliases and backward | 12.458s |
| Full geometry-bit identity and role gradients | 2.500s |
| EMPTY, invalid records and packed-document bounds | 2.629s |
| Rectangular first width 3H (not an assumed 2H) | 8.872s |
| Real streamed pair/definition/source adjoints | 70.358s |

The historical corrected CUDA build took **390.713s** after an explicit rank fix. The real retained-pool capacity comparison completed (temporary probe execution **640.646s**); **2048→512→1 was the historical selection**. The scalar scorer is now removed; these timings describe the old scorer, not current evidence-only tuple features or v7 throughput:

| Real source / retained records | 1024→512→1 | **2048→512→1 selected** | Historical 3500→1024→512→1 |
|---|---:|---:|---:|
| Small: 261 tokens / 17,417 | 0.401037s / 1,104 MiB | **0.499026s / 1,104 MiB** | 0.919481s / 1,652 MiB |
| Medium: 550 tokens / 36,881 | 0.892300s / 1,652 MiB | **1.471638s / 2,200 MiB** | 1.991947s / 2,748 MiB |
| Long: 2,188 tokens / 93,361 | 2.660473s / 7,132 MiB | **3.513375s / 8,497 MiB** | 5.980660s / 11,428 MiB |

Cells show synchronized warmed median total seconds / maximum reset allocator-backing MiB, with two warmups/three measured repetitions per shape on checkpoint 922 records. Total includes cache/forward/all source-and-weight backward, excluding encoding/ten-round capture. Backing includes baseline/reserve, not live/incremental bytes or whole-training physical peak. [PLAN](PLAN.md#historical-completed-real-pool-capacity-comparison) gives component timings/counts; evidence is `.agents/endpoint-scorer-20261103/capacity-summary.json`. The blanket 1.3× claim was invalid. Historical 3500-minus-2048 cost was **0.420454s / 0.520309s / 2.467285s** per small/medium/long pool; accumulation establishes no whole-update slowdown or superior overall return from 2048. The earlier 4096 discussion was unmeasured and is not a current recommendation. No further head/width experiments are authorized.

Historical selected-width admission used immutable checkpoint922 under `endpoint-scorer-20261103/preserved-pair-scorer`, resuming2048 training at19:49:16UTC on2026-11-03. Migration preserved664 model tensors/1,328 Adam moments, exact retained state, four fresh resized IDs and byte-identical resume. CUDA conversion12.783s, options export2.993s, CLI52.779s, H4/H512 gate20.965s and selected native/replay15.664s passed. Saved923/924 took317.090094/286.473029s for8,156/8,113tokens and2/5microbatches; all four resized parameters learned with stable IDs/both moments. These are historical width results, not relation-recovery quality. That run later reached validation936 and stopped cleanly at937. Variable batches/restart costs establish no controlled runtime delta.

#### Historical pair-context cutover

The earlier additive pair-context cutover passed eight actual-CUDA checks and one metadata check; its build took **370.72s**. Migration from 897 took **11.266s**, preserving 667 existing model tensors, 1,334 Adam moment tensors and the entire optimizer/resume bytes, adding only the zero `[1536,1024]` projection. Parameters grew 91,347,187→92,920,051. Its real four-class/21-token CLI smoke took 49.359s; saved updates 898/899 took 217.422/224.393s for 3/5 physical microbatches, with finite losses/gradients, encoder unfrozen and learned pair weights acquiring both moments. These are historical additive-conversion/learning results, not proof of selected-width migration or controlled throughput.

#### Historical wide/deep capacity-cutover measurements

The preceding capacity cutover passed four actual-CUDA checks: replay/native forward/VJP **12.278s**, function preservation **5.703s**, real ten-round rollout/backward/extraction fixture **110.498s**, and CUDA converter **15.068s**, plus a metadata check **0.063s**. Its integrated build took **365.148s**. Migration from saved **884** took **21.482s**, retaining **663 unchanged model tensors and 1,326 Adam moment tensors byte-for-byte**, with byte-identical resume JSON and output-only options changes. Parameters increased from **89,506,547 to 91,347,187**. These are historical capacity-conversion results, not pair-context migration results.

That migrated bundle passed a real custom four-class, 21-token CLI extraction in **48.066s**, with all ten rounds and source/label invariant checks. The narrow source remains preserved under `wide-scorer-20261103/preserved-narrow-scorer`. Its wide/deep continuation reached **saved 886 at 17:16:19 UTC on 2026-11-03**: two finite-loss/gradient updates, encoder unfrozen and advancing model/Adam payloads, taking **311.000s/99.186s** for **5/2** physical microbatches. These are historical execution results, not pair-context admission or a controlled speed comparison.

#### Historical semantic-cutover measurements

Before the wide/deep capacity change, the semantic cutover completed **12 focused actual-CUDA tests** and **8 metadata/contract checks**. Its preserved-copy migration retained **662 unchanged model tensors and 1,324 Adam moment tensors byte-for-byte**, adding three replacement/shared parameter matrices; parameter count changed from **90,264,993 to 89,506,547**. These counts describe the earlier semantic conversion, not the current pair-context conversion.

Both real CUDA CLI extraction smokes passed against semantic checkpoint852 on the same 21-token source: a supplied four-class ontology took **49.452s**, and native SREDFM extraction with 401 allowed classes took **81.846s** (encoding all 530 configured definitions). Both completed all ten rounds and source/label invariant checks. Fresh semantic projections emitted 220 and 255 relations respectively; these are execution results, **not accuracy evidence**, and the wall times do not isolate definition-encoding cost.

That narrow-model joint run resumed from checkpoint852 and reached **saved858 at 15:52:47 UTC on 2026-11-03**. Its six updates had finite losses/gradients, the encoder remained unfrozen, and model/Adam payloads advanced. Actual update times ranged **121.699–341.635s**, with2–7physical microbatches per update. These are historical measurements, not evidence of pair-context production continuation.

One integration owner controls builds, CUDA windows and services; do not run concurrent independent GPU checks. Measure definition-encoding cost, pair-context/scorer cost, peak memory and quality separately. Variable batches and added local input do not establish a controlled speedup. Older fixed-label checkpoint measurements cannot establish quality after the earlier semantic initialization. See [historical measured costs](docs/benchmarks/triplet_head_cost.md) and [PLAN.md](PLAN.md). The document selector may report approximation over the retained pool; no exhaustive raw-tuple search mode is retained.

## References

- [Current specification](docs/SPEC.md), [relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [data manifest](docs/data_manifest.md)
- [Binding soft-diffusion sources and D1–D10](docs/references/soft_diffusion.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)

## Historical pre-2026-11-15 diffusion recurrence

The following text describes the superseded K4 mechanism, not current execution.

`FieldState` stores the full legal relation distribution, four endpoint token marginals and four byte marginals, plus per-field absent markers. Endpoint/byte arrays hold positive-branch joint mass summing to `1−e`, where `e=Z_R(EMPTY)` is separate inactive mass; positive NONE is not EMPTY. `FieldReference` caches legal token/byte-pair ignorance marginals and a complete within-document slot graph. An absent field has exactly zero visibility; supplied exact fields stay fixed.

The shared `TripletDenoiser::step` reads `(1−ρ)·mask + ρ·ΣZ·E`, including inactive endpoint mass in the NONE embedding. Visibility is learned from the largest state probability, including inactive mass, and can decrease when the answer changes. A single `step_bias` replaces the old time embedding; there is no timestep/noise-level input. Slots exchange current state through the complete document graph, with learned `graph_interaction` interpolating self-only and full graph messages; the shared circuit document latent remains. Initialization alone does not establish useful communication.

Each step applies soft evidence to a fresh encoder-conditioned Codpula call. Evidence strengths are positive `κ=9·sigmoid(raw)`, initially 3. Relation evidence is `κρ[Z_R−1]`; endpoint/byte evidence is `κρ[Z_f−(1−e)U_f]`, where `U` comes from the same uniform legal-pair joint. Ignorance and exact EMPTY send no endpoint evidence. Readouts use the corresponding weighted normalizer, never an accumulated product of earlier posteriors.

Extraction starts unsupplied fields hidden, runs four shared steps, and advances revisable state with `η=0.5` between steps. Each step draws 40 positive-conditioned circuit proposals per slot, using shared document Z16 and legal token/UTF-8 byte paths. Distinct valid raw tuples stay in the GPU pool, with EMPTY once per owner. The final legal, coherent tuple of marginal modes is an additional candidate, not a joint MAP guarantee. Supplied constraints, source/schema legality and full circuit support remain in force.
Training corrupts assigned clean fields with `P(t=1)=0.15`, otherwise `t~U(0,1]`; independently show each field with probability `1−t`. Shown states mix a selected value with legal ignorance at sharpness `a~U(0.3,1)`. With probability0.1 use the most probable legal non-gold detached alternative when it has positive support. These are soft inputs, not supplied exact observations. Each document takes the own-prediction branch with `p_sm=0.5`, selecting input depth uniformly1..K−1 on a dedicated document-indexed stream. First advance hidden fields at `η=0.5`, reusing the all-hidden matching prediction where inputs match; later detached shared steps fully revise unsupplied fields. Completed documents keep their state, exact supplied values stay fixed, and only the final denoiser carries gradients.

One attached pass optimizes clean-target event likelihood with weight1, plus independently valid negative, coverage, evidence, alias and duplicate losses. Softened or wrong shown fields still need denoising. Unknown partial-source assertions are not EMPTY; only annotation-justified negatives and exhaustive unmatched slots have negative/EMPTY targets. No final scorer assignment, scorer loss or relation-only gold curriculum remains.
