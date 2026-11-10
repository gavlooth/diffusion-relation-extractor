# Whole-triplet diffusion relation extraction

The extractor predicts grounded triplets from runtime relation definitions. The current correction repairs dataset label discovery and directed relation definitions with a **metadata-only bundle conversion** to `audited-directed-637-v2`. Model v6/policy v9, **97,911,539 parameters**, the **2569→2048→512→1** scorer, cached **1536→2048** pair context and public evidence **H512** remain unchanged. Preserve learned state and the existing learning rate, then continue sustained joint training with normal 24-update validation; no further recovery fits, head/width experiments or automatic rollback. [PLAN](PLAN.md#deployment-results) is the single location for current deployment evidence; its historical fit results are not measurements of this correction.

## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoint/byte fields marginalized. Positive relations with incoherent endpoints are invalid proposals, never fabricated EMPTY labels.

Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Ten actual rounds score schema labels, four endpoint tokens over the entire source, and conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations remain immutable. The retained H2 span encoder supplies all-source start/end priors; it has no decoder, admission threshold or inventory output.

All source-local attention, including hybrid relay-local reads and the H2 span prior, uses the single fixed `dre_attention::LOCAL_ATTENTION_RADIUS=24`: up to49 same-document source keys per query. Hybrids additionally retain all16 own-document relay keys in the same softmax. Radius is not a runtime option. Q/K/V/O projections, parameter tensors, eight heads of width64 and document-local rotary4096 remain unchanged; the smaller support changes pretrained encoder/prior outputs and is not an equivalent speedup. Quality, latency and memory effects require new measurements.

Every round draws sixteen complete proposals per slot using a shared document Z16 draw followed by positive-conditioned local paths, so near-certain EMPTY does not starve positive exploration. This is `q(Z|e) p(tuple|Z,e,R!=EMPTY)`, not an exact positive raw marginal or a sample-path probability feature. Source legality, UTF-8 boundaries, schema and supplied observations still apply. Persistent GPU tensors retain all distinct valid raw tuples across ten rounds, with EMPTY stored once: at most161 candidates per owner. There is no exhaustive positive raw-mode search, CPU pool/scorer, first-valid winner or per-round argmax.

Only round ten scores the retained pool with the whole-triplet MLP. Rounds one through nine append proposals and update circuit-derived field evidence without evaluating retained-history raw-event logP, MLP energies or tuple mixtures. Every retained alternative remains available for final selection. The obsolete `tuple_output`, `chosen_gate` and last contextual gate column are removed, not disabled behind a flag. Gold labels never enter the inference pool or recurrence.

The previous weighted relation marginals and positive-branch token/byte joint marginals, uncertainty statistics and byte evidence remain detached GPU tensors between rounds. Continuous evidence uses `strength * (previous_probability - 1)`, with the existing bounded signed-strength networks; temporal marginal overlap replaces discrete chosen-center repeat counts. Endpoint evidence applies only to positive relations, so its raw EMPTY branch is unchanged. No candidate or feedback state is downloaded between rounds.

Mask-strength and feedback-context metadata receive **circuit certainty**, defined as the mean of the existing nine field-marginal maxima, not MLP confidence. This summary is neither a joint-event probability nor calibrated correctness. Strength networks remain contextual through hidden state and circuit-derived field embeddings; no previous MLP score or tuple mixture enters those inputs.

The shared tuple representation is `SiLU(tuple_hidden(SiLU(tuple_input(features) + pair_context_input(local_means))))`, followed by `scoring_output` `H→1`. The selected `(5H+9)→4H→H→1` path is **2569→2048 SiLU→512 SiLU→1** at production `H=512`, with bias-free `pair_context_input.weight[3H,4H]`. Its final H-dimensional feature also feeds the unchanged public `evidence_output` `H→H`; neither public evidence nor the second hidden width is widened. The final numeric input remains the **current own-circuit complete raw-event log probability**, summed over equivalent token/byte encodings, local states and document-root explanations, not the sampled path probability. Scheduled training-gold relation exposure stays in the supervised circuit fork and never supplies this feature, proposals or recurrence.

The logP scalar is a **read-only numerical feature**: stop-gradient is applied to the probability-evaluation branch **before** the GPU raw-event evaluator, preserving its numerical value without recording a duplicate raw-message autodiff tape. The MLP can learn how to use that scalar, but scorer gradients do not train the circuit through the logP-feature branch. All-round full-domain likelihood still trains the circuit and encoder, and the final MLP's ordinary source/tuple-feature paths remain trainable.

The final GPU pool scorer groups canonical `(source row, token start, token end)` spans across the complete scoring union, including a zero sentinel. It then groups endpoints by compact source-span ID **and the exact float bits of all representation-changing raw geometry**. Token-identical raw-byte aliases remain distinct when their geometry differs; token identity alone is not an endpoint-feature key. Native autodiff computes each shared endpoint feature `SiLU(source_base + geometry_projection)` once, then applies the distinct subject/object projection only to that role's unique endpoint subset. Local context is pooled/projected once per unique token-span pair, reused across owners, relations and swapped roles without erasing direction. The union-wide GPU VJP gathers these caches, replays only remaining tuple work in `MAX_REPLAY_ROWS=8192` tiles, scatters/sums all role/pair/source adjoints and runs one attached native cache backward. The superseded per-record endpoint activation/projection/VJP is removed. Only allocation-sizing unique counts return to the host; candidates, scores and grouping remain on GPU. Gold scoring and native public evidence use the same endpoint/local-feature math and H-dimensional output. Attached graphs are recreated per streaming round, never reused across separate backwards.

Local input concatenates three H-dimensional means of the already-computed source `h_final`: up to **24 tokens before the earlier mention**, the **full exclusive gap** between non-overlapping mentions, and up to **24 tokens after the later mention**. The flanks reuse `dre_attention::LOCAL_ATTENTION_RADIUS=24`, not a new option. Document-reset GPU prefix sums provide range means; inclusive mention endpoints are converted to ranges clamped to the same packed document. Overlapping or adjacent mentions have a zero gap; empty intervals are zero, and EMPTY/invalid pairs have an all-zero local input. No gap truncation, extra encoder pass or replacement of whole-document context occurs.

| Local supporting-text design | Cost and decision |
|---|---|
| Re-encode a crop for every pair | Adds expensive repeated encoder work; not selected |
| Per-candidate attention over source tokens | Repeats token work across owners and relation variants; not selected |
| **Chosen: GPU-cached left/gap/right means and pair projection** | Explicit local information with pooling/projection reused per unique pair, without another encoder pass; actual quality, latency and memory effects still require measurement |


After round ten, all retained alternatives and EMPTY are scored once with final own-circuit raw-event logP features. One final candidate inventory can then be materialized for the host document-constraint selector; public selected event probabilities remain separate from uncalibrated MLP energies. No per-round pool download or CPU raw-tuple search is used.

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

The existing source encoder processes each relation's `name + "\n" + description` in an isolated packed document. Masked mean pooling and per-vector RMS0.02 normalization produce raw definition vectors R. A **learned bias-free H→H `relation_definition_projection`** then produces `L̂=R A`; there is no second normalization after projection. A starts as identity on fresh models. All relation consumers use L̂, not an ID-indexed table: circuit, feedback, final tuple scorer and duplicate features share it. Definition encoding runs once per physical batch/extraction call, with attached gradients; the encoder freeze setting freezes both definition encoding **and this projection**.

The shared `relation_head` is a **biased H→H Linear**: `logit(q,j)=(hidden_q W+c)·L̂_j/sqrt(H)`. Its fresh weight initializer is unchanged and its fresh bias starts zero. The shared bias vector supplies the per-relation prior `c·L̂_j/sqrt(H)` without an R-wide learned bias table. The bias-free H→K circuit projection, relation-feature block in the final scorer, and marginal expectation `p(R) @ L̂` for feedback/duplicates retain inventory-independent shapes. New definitions and inventory permutations use the same loaded weights, without a fixed-row inference fallback.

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

Final inference scores retained inference-available alternatives and EMPTY with the shared scalar MLP, filters trusted unary/source/schema legality before selection, and jointly selects compatible candidates under document constraints. A legal runner-up can replace an illegal or conflicting winner. Exact duplicates and learned SameEntity/Duplicate exclusions participate in selection; they do not invent labels or raw spans. Deterministic ties prefer EMPTY, then raw tuple identity. The existing component/assignment work budget can make projection approximate, and that status is reported. Exactness is only over the available candidate pool, never a claim of globally maximizing the MLP over all full-source triplets. The probabilistic circuit still has full-domain proposal/gold-likelihood support; candidate recall limits final scorer recall. Public `raw_score` remains uncalibrated raw circuit event probability, while diagnostic `candidate_score` is the separate uncalibrated MLP energy. Public tuple-conditioned evidence remains separate from recurrent feedback.

Training and proposed extraction build SameEntity mentions from the same raw-span overlap convention, not from a pointer's interchangeable token-edge representation. A nonempty token cover must overlap the mention strictly; all normalization-overlapping covers are included. Empty byte-fallback covers inside the mention (including its start, excluding its end) are included as part of the character's token sequence. Thus `b` at `[1,2)` in `ab` with covers `[(0,1),(1,2)]` uses token interval `[1,2)`, never the preceding token.

## Training

Initial detached matching uses only the coupled circuit positive/conditional-EMPTY objective. Hungarian initialization is refined by deterministic strictly improving moves/swaps, with the four best unary alternate slots plus the current assignment per gold; this sparse supervision search does not prune inference proposals or claim globally exact matching. That assignment stays fixed for all ten rounds of circuit/evidence/auxiliary supervision and scheduled loss-only gold-relation conditioning. Round ten computes a **separate scorer assignment** from the own circuit plus `softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))`, respecting the circuit's1/10 round coefficient versus the once-only scorer coefficient. The conditioned circuit is never retargeted to conflicting final owners. Positive joint NLL is divided by gold count; exhaustive conditional EMPTY likelihood is separately divided by spare-slot count. Zero-positive exhaustive documents still learn circuit EMPTY; partial-source rated negatives train their exact complement, never EMPTY. Unknowns are marginalized and capacity overflow remains an error.

The **final round only** trains two separately averaged scorer groups: gold aliases use `mean_gold softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))`, and source-known false retained candidates use `mean_false softplus(s(false)-s(EMPTY_owner))`. False candidates compare with their own slot's EMPTY, including matched slots. Unknown/other-known positives are masked, empty groups contribute connected zero, and gold aliases never enter inference history or feedback. Apply `candidate_score_loss_weight` (0.1) and average logical documents **once**, without a1/10 scorer factor. Earlier `candidate_score_loss` metrics are exactly zero. There are no absolute scorer EMPTY labels; `empty_loss_weight` applies only to the all-round circuit objective. Common owner-score shifts cancel, and both retained/gold scorer features use own-circuit logP.

Source-known false candidates include **boundary errors** on partially labeled sources (SREDFM, REDFM, KLUE, WebRED). An endpoint is a boundary error when it is not an exact annotated mention but contains extra bytes around, or crosses an edge of, a mention of an entity with at least one positive gold relation in the document. Any Fact candidate with such an endpoint is false for every schema label. Exact mentions, including ambiguous aliases, take precedence; spans strictly inside a mention, touching spans and overlaps with entities without positive relations stay unknown. ReDocRED keeps its exhaustive rule. Host targets and the GPU retained-pool mask apply the same rule; partial negative circuit events still enumerate only annotated tuples.

REDFM/SREDFM linker supervision treats entries with the same canonical Wikidata entity ID as aliases, independently of local relation-annotation IDs. Bare QIDs and the standard HTTP/HTTPS Wikidata entity URIs identify the same entity; missing IDs, literal values, and other sources retain local cluster identity. This applies across languages. Exact raw-span matching and ambiguous-span handling remain unchanged, and no canonical alias expands mention-level relation ratings, partial-source negatives, or evaluation triples. WebRED role groups, KLUE endpoints, and Re-DocRED clusters currently have no canonical entity `source_id` in their converters.

Linker supervision uses annotated unambiguous raw aliases with native tiled known same/different-entity labels. Duplicate supervision uses a sparse linear source-fact cover: connect each known fact's anchor to its aliases for positives and adjacent distinct known-fact anchors for safe negatives, rather than enumerating all fact pairs. Unknown identities are masked; all known facts/aliases remain covered. This separate training inventory never enters proposals, continuous evidence or recurrent feedback. Optional round readouts are final-only selected export readouts, not per-round candidate downloads.

Round-local backward accumulates gradients for one optimizer update per logical batch. When the encoder is unfrozen, detached per-round source-output adjoints are summed and backpropagated through the encoder once. Source-only prior projections use the same cached-output/adjoint discipline. The focused real-CUDA rollout fixture checks circuit supervision every round, scorer loss only in round ten, final scorer/tuple-head gradients and nonzero real encoder gradients. Historical CPU lifetime-oracle tests are not the admission gate for this cutover.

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

### Checkpoint boundary and dataset label conversion

Current native identity remains model `multilingual_semantic_relation_triplet_diffusion_z16_v6`, learned-output policy `text_conditioned_relation_definition_projection_v9`. The objective, signed circuit-only feedback, fixed radius24 and candidate policy `gpu_retained_tuple_pool_semantic_relation_final_mlp_v4` are unchanged. Native loading rejects obsolete audited inventories; the sole converter accepts a current v6/v9 bundle with the previous `audited-directed-529-v1` inventory.

```sh
cargo run --release --bin migrate_dataset_labels -- \
  --source CURRENT_V6_BUNDLE --output NEW_RUN_ROOT/latest

cargo run --release --bin migrate_dataset_labels -- \
  --write-resume-options NEW_RUN_ROOT/latest --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json

# After converted-bundle admission:
BURN_DEVICE=cuda cargo run --release --bin prod_train -- --config NEW_OPTIONS.json
```

Create the destination parent first; output must be a new directory outside the preserved flat, checksummed regular-file source bundle. The implementation is `src/train/dataset_label_conversion.rs`; conversion is CPU filesystem/metadata work, with **no model math, fit, tensor initialization or service control**. Changed-training verification and resumed training use CUDA, not a CPU model substitute.

The converter copies **all model, optimizer and tokenizer payload bytes unchanged**, preserving parameter IDs, optimizer moments and clocks. It refreshes only config ontology/output-schema metadata and the resume value `loader.labels`; the manifest and `dataset_label_conversion.json` record the new checksums and conversion provenance. Resume JSON is not byte-identical, but every other resume value is preserved: step, loader cursors/pending references, RNG, schedule, learning rate, freeze/options, and best/latest metrics are not reset or rewound. The options helper creates a new file and changes only the managed output root. The model retains **97,911,539 parameters**; no new head or scorer weights are introduced, although corrected semantic inputs can change predictions.

The former relation warm-start and width converters are removed, not supported migration chains. Prior fit measurements are [historical evidence](PLAN.md#historical-fit-runtime-and-quality-results), not a recipe or promised F1 gain for this correction.


### Training and native resume

Training input uses a single `training_tokens` budget, or `train_indefinitely`; there is no silver-only warm start or curriculum transition. Version-3 loader snapshots retain sampled and emitted counters separately, pending immutable source references, source/language mixture counts, shard pass state and deterministic RNG state. Whole documents may cross the finite token endpoint; they are never truncated. Allocation-rejected documents do not consume the source budget. Unknown partial-source annotations remain unknown; exhaustive documents without entity pairs remain valid EMPTY supervision.

Each completed optimizer step returns unused allocator backing pages while preserving live model parameters and Adam moments. Step timing includes this cleanup before validation or checkpoint work.

Native resume permits managed output relocation and validation-cadence/profiling changes, not a new seed, freeze setting, learning rate, schedule or loader configuration. The migration options helper deliberately changes only output. Output relocation remaps the bundled tokenizer and managed `allocation-recovery.json` path before strict loader restore. If an old recovery journal exists, its exact bytes are copied into an absent new journal; an existing new journal must be byte-identical or resume stops for explicit reconciliation. A missing old journal never clears an existing target. Embedded exclusions, pending references, RNG and counters retain native loader restore semantics.

## Verification and GPU discipline

Production document-product and rollout value/gradient regressions are opt-in CUDA tests (`DRE_TEST_GPU=1`, `--ignored`, one test thread), not CPU tensor tests. Independent FP64 arithmetic and metadata checks remain on CPU. The uploaded source-truth regression seeds the backend with `20261015`.

Before deployment, run the [real-checkpoint integration suite](docs/integration_suite.md) with `bun scripts/integration_suite.mjs`. One five-update CUDA sequence checks overfit, scorer/circuit consistency and allocator growth; separate checks compare trainer/evaluator settings and reject killed experiment code.

### Current deployment evidence

Current converter admission, CUDA checks, state-preservation proof and saved-update results belong only in [PLAN](PLAN.md#deployment-results). Keep normal 24-update validation; do not request an extra immediate F1 run or infer a quality gain from corrected labels.

### Historical endpoint-cache and capacity measurements


Exact endpoint reuse has passed **five focused actual-CUDA gates**:

| Check | Recorded wall time |
|---|---:|
| Independent native oracle, raw-byte aliases and backward | 12.458s |
| Full geometry-bit identity and role gradients | 2.500s |
| EMPTY, invalid records and packed-document bounds | 2.629s |
| Rectangular first width 3H (not an assumed 2H) | 8.872s |
| Real streamed pair/definition/source adjoints | 70.358s |

The historical corrected CUDA build took **390.713s** after an explicit rank fix. The real retained-pool capacity comparison completed (temporary probe execution **640.646s**); **2048→512→1** remains selected. The measured 3500 variant below is retained **only as a historical comparison**, not a future capacity candidate:

| Real source / retained records | 1024→512→1 | **2048→512→1 selected** | Historical 3500→1024→512→1 |
|---|---:|---:|---:|
| Small: 261 tokens / 17,417 | 0.401037s / 1,104 MiB | **0.499026s / 1,104 MiB** | 0.919481s / 1,652 MiB |
| Medium: 550 tokens / 36,881 | 0.892300s / 1,652 MiB | **1.471638s / 2,200 MiB** | 1.991947s / 2,748 MiB |
| Long: 2,188 tokens / 93,361 | 2.660473s / 7,132 MiB | **3.513375s / 8,497 MiB** | 5.980660s / 11,428 MiB |

Cells show synchronized warmed median total seconds / maximum reset allocator-backing MiB, with two warmups/three measured repetitions per shape on checkpoint 922 records. Total includes cache/forward/all source-and-weight backward, excluding encoding/ten-round capture. Backing includes baseline/reserve, not live/incremental bytes or whole-training physical peak. [PLAN](PLAN.md#completed-real-pool-capacity-comparison) gives component timings/counts; evidence is `.agents/endpoint-scorer-20261103/capacity-summary.json`. The blanket 1.3× claim was invalid. Historical 3500-minus-2048 cost was **0.420454s / 0.520309s / 2.467285s** per small/medium/long pool; accumulation establishes no whole-update slowdown or superior overall return from 2048. The earlier 4096 discussion was unmeasured and is not a current recommendation. No further head/width experiments are authorized.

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
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
