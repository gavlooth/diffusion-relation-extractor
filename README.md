# Whole-triplet diffusion relation extraction

The production extractor keeps the source encoder and predicts complete grounded triplets conditioned on supplied relation names and definitions. There is one head and one weighted Codpula circuit, not a selectable historical model. The final scorer now widens and deepens to `2569→1024→512→1` at production hidden size512. The architecture and acceptance gates are in [the approved design](docs/triplet_diffusion_design.md); [PLAN.md](PLAN.md) records the capacity cutover, historical measurements and current runtime admission boundary.

## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoint/byte fields marginalized. Positive relations with incoherent endpoints are invalid proposals, never fabricated EMPTY labels.

Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Ten actual rounds score schema labels, four endpoint tokens over the entire source, and conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations remain immutable. The retained H2 span encoder supplies all-source start/end priors; it has no decoder, admission threshold or inventory output.

All source-local attention, including hybrid relay-local reads and the H2 span prior, uses the single fixed `dre_attention::LOCAL_ATTENTION_RADIUS=24`: up to49 same-document source keys per query. Hybrids additionally retain all16 own-document relay keys in the same softmax. Radius is not a runtime option. Q/K/V/O projections, parameter tensors, eight heads of width64 and document-local rotary4096 remain unchanged; the smaller support changes pretrained encoder/prior outputs and is not an equivalent speedup. Quality, latency and memory effects require new measurements.

Every round draws sixteen complete proposals per slot using a shared document Z16 draw followed by positive-conditioned local paths, so near-certain EMPTY does not starve positive exploration. This is `q(Z|e) p(tuple|Z,e,R!=EMPTY)`, not an exact positive raw marginal or a sample-path probability feature. Source legality, UTF-8 boundaries, schema and supplied observations still apply. Persistent GPU tensors retain all distinct valid raw tuples across ten rounds, with EMPTY stored once: at most161 candidates per owner. There is no exhaustive positive raw-mode search, CPU pool/scorer, first-valid winner or per-round argmax.

Only round ten scores the retained pool with the whole-triplet MLP. Rounds one through nine append proposals and update circuit-derived field evidence without evaluating retained-history raw-event logP, MLP energies or tuple mixtures. Every retained alternative remains available for final selection. The obsolete `tuple_output`, `chosen_gate` and last contextual gate column are removed, not disabled behind a flag. Gold labels never enter the inference pool or recurrence.

The previous weighted relation marginals and positive-branch token/byte joint marginals, uncertainty statistics and byte evidence remain detached GPU tensors between rounds. Continuous evidence uses `strength * (previous_probability - 1)`, with the existing bounded signed-strength networks; temporal marginal overlap replaces discrete chosen-center repeat counts. Endpoint evidence applies only to positive relations, so its raw EMPTY branch is unchanged. No candidate or feedback state is downloaded between rounds.

Mask-strength and feedback-context metadata receive **circuit certainty**, defined as the mean of the existing nine field-marginal maxima, not MLP confidence. This summary is neither a joint-event probability nor calibrated correctness. Strength networks remain contextual through hidden state and circuit-derived field embeddings; no previous MLP score or tuple mixture enters those inputs.

The shared tuple representation is `SiLU(tuple_hidden(SiLU(tuple_input(features))))`: `(5H+9)→2H→H`, followed by `scoring_output` `H→1`. At production `H=512`, this is `2569→1024→512→1`, with SiLU after both hidden affine layers. The H-dimensional feature also feeds the unchanged public `evidence_output` `H→H`. `tuple_input.weight` is `[5H+9,2H]`; the new `tuple_hidden.weight` is `[2H,H]`, and both hidden layers have biases. Its final numeric input remains the **current own-circuit complete raw-event log probability**, summed over equivalent token/byte encodings, local states and document-root explanations, not the sampled path probability. Scheduled training-gold relation exposure remains isolated in the supervised circuit fork; it never supplies this feature, proposals or recurrence. There is no epsilon-floor formula, SLERP, hard-visible state, remasking or legacy exact-decoder option.

The logP scalar is a **read-only numerical feature**: stop-gradient is applied to the probability-evaluation branch **before** the GPU raw-event evaluator, preserving its numerical value without recording a duplicate raw-message autodiff tape. The MLP can learn how to use that scalar, but scorer gradients do not train the circuit through the logP-feature branch. All-round full-domain likelihood still trains the circuit and encoder, and the final MLP's ordinary source/tuple-feature paths remain trainable.

The final GPU pool scorer groups canonical `(source row, token start, token end)` spans across all owners/roles, including a zero sentinel. Native autodiff runs the span encoder and source projection once per unique span, while each record adds its eight raw-geometry features before SiLU. One unique-count scalar may size CUDA allocations; candidate coordinates/spans/scores stay on GPU until final materialization. Tuple-only replay/VJP recomputes both hidden affine layers and SiLUs on GPU, differentiates through `scoring_output`, `tuple_hidden` and `tuple_input`, scatters cached-base adjoints on GPU and invokes native span-cache backward once. Outer scoring and inner backward retain `MAX_REPLAY_ROWS=8192`. Gold scoring retains native span deduplication with the same weights/math; public evidence uses the same H-dimensional feature. No nested autodiff, per-record span-network VJP, CPU numerical fallback or proposal reduction is introduced; learned source/MLP/encoder paths remain attached and logP remains read-only. Unique caches, parameter/source banks and transient work remain costs, not measured savings.

After round ten, all retained alternatives and EMPTY are scored once with final own-circuit raw-event logP features. One final candidate inventory can then be materialized for the host document-constraint selector; public selected event probabilities remain separate from uncalibrated MLP energies. No per-round pool download or CPU raw-tuple search is used.

### Text-conditioned relations

The audited training inventory has **529 positive canonical identities plus EMPTY**, mapped from **941 positive native aliases**. Canonical IDs identify directed predicates, not source namespaces. Only reviewed equivalent predicates share an identity; source-native P17/P450 exceptions and the 29 KLUE relations remain distinct. Native annotation records and evaluation labels stay native: each declared output schema has native `labels` and an explicit `label_mapping` from every native alias to a canonical ID, including `NO_RELATION` to itself. Missing mappings, foreign/unknown identities and duplicate canonical targets within a schema are rejected. Named-schema extraction emits that schema's native aliases. Canonical sharing does not turn unknown partial-source facts into negatives or expand native ratings.

The existing source encoder also encodes each relation's `name + "\n" + description`; IDs and namespaces are not encoder input. Definitions are packed as separate, document-isolated sequences, masked-mean pooled and normalized to per-vector RMS 0.02. This adds a real definition-encoding workload once per physical training batch or extraction call, reused across all ten rounds and the final scorer—not ten encoder passes, a free lookup, or a detached training cache. Each definition must fit the encoder's token limit. Training accumulates relation-vector adjoints and backpropagates through the shared definition encoding once; the encoder freeze setting applies to both source and definitions.

Dynamic relation vectors replace learned label rows and the label-wide classifier/bias: a shared H→H projection supplies scaled slot/relation dot products, and a shared H→K projection supplies circuit relation parameters. The final whole-triplet MLP uses the same vectors in its relation-feature position. Duplicate features use the relation-marginal expectation over these vectors instead of an R-wide input. EMPTY has an explicit, stable text definition but retains its distinct circuit semantics. Changing the supplied inventory or its order changes current-call indices, not model parameter shapes. Circuit-only soft evidence and the final-only MLP policy remain unchanged.

| Design | Benefit | Tradeoff |
|---|---|---|
| Fixed learned relation rows | Cheap indexed lookup | Closed schema; unseen relations require new learned rows and shape changes |
| Separate text encoder or bag-of-words definitions | Independent relation representation | A separate encoder adds a model/dependency and training cost; bag-of-words loses contextual definition modeling |
| **Chosen: shared existing encoder, packed once and reused** | Contextual definitions, shared weights and arbitrary per-call inventories | Extra definition-token encoding and its training backward; cost and quality must be measured |

### Supplied spans

Provided-entity evaluation uses the same slots and rollout. Exact supplied spans constrain each positive endpoint jointly through a sparse factor inside the circuit, before normalization, sampling and likelihood. Independent endpoint masks and post-hoc discard are not equivalent. EMPTY remains unconstrained on endpoints, and an empty supplied inventory admits only EMPTY. No entity-pair expansion occurs.

Distinct provided entity IDs cannot share an exact raw mention interval: direct provided extraction rejects that ambiguity rather than overwriting membership. Explicit standalone provided diagnostics report skipped invalid inputs and their failures; backend, numerical and internal extraction errors still fail. Routine production validation executes proposed mode only on the complete native cohort, every 24 updates. It does not run or fabricate provided-mode results.

Full multi-identity provided diagnostics are not part of this change. Local checked diagnostic data contain shared spans in 695/2,200 documents (31.6%; 1,649 shared intervals), which is material for diagnostics, not evidence about the frozen native-validation cohort. Per-run native skip counts make that cohort's frequency measurable before deciding whether multi-identity support is worth adding. Provided mode is not used for production checkpoint selection.

### Terminal output

Final inference scores retained inference-available alternatives and EMPTY with the shared scalar MLP, filters trusted unary/source/schema legality before selection, and jointly selects compatible candidates under document constraints. A legal runner-up can replace an illegal or conflicting winner. Exact duplicates and learned SameEntity/Duplicate exclusions participate in selection; they do not invent labels or raw spans. Deterministic ties prefer EMPTY, then raw tuple identity. The existing component/assignment work budget can make projection approximate, and that status is reported. Exactness is only over the available candidate pool, never a claim of globally maximizing the MLP over all full-source triplets. The probabilistic circuit still has full-domain proposal/gold-likelihood support; candidate recall limits final scorer recall. Public `raw_score` remains uncalibrated raw circuit event probability, while diagnostic `candidate_score` is the separate uncalibrated MLP energy. Public tuple-conditioned evidence remains separate from recurrent feedback.

Training and proposed extraction build SameEntity mentions from the same raw-span overlap convention, not from a pointer's interchangeable token-edge representation. A nonempty token cover must overlap the mention strictly; all normalization-overlapping covers are included. Empty byte-fallback covers inside the mention (including its start, excluding its end) are included as part of the character's token sequence. Thus `b` at `[1,2)` in `ab` with covers `[(0,1),(1,2)]` uses token interval `[1,2)`, never the preceding token.

## Training

Initial detached matching uses only the coupled circuit positive/conditional-EMPTY objective. Hungarian initialization is refined by deterministic strictly improving moves/swaps, with the four best unary alternate slots plus the current assignment per gold; this sparse supervision search does not prune inference proposals or claim globally exact matching. That assignment stays fixed for all ten rounds of circuit/evidence/auxiliary supervision and scheduled loss-only gold-relation conditioning. Round ten computes a **separate scorer assignment** from the own circuit plus `softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))`, respecting the circuit's1/10 round coefficient versus the once-only scorer coefficient. The conditioned circuit is never retargeted to conflicting final owners. Positive joint NLL is divided by gold count; exhaustive conditional EMPTY likelihood is separately divided by spare-slot count. Zero-positive exhaustive documents still learn circuit EMPTY; partial-source rated negatives train their exact complement, never EMPTY. Unknowns are marginalized and capacity overflow remains an error.

The **final round only** trains two separately averaged scorer groups: gold aliases use `mean_gold softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))`, and source-known false retained candidates use `mean_false softplus(s(false)-s(EMPTY_owner))`. False candidates compare with their own slot's EMPTY, including matched slots. Unknown/other-known positives are masked, empty groups contribute connected zero, and gold aliases never enter inference history or feedback. Apply `candidate_score_loss_weight` (0.1) and average logical documents **once**, without a1/10 scorer factor. Earlier `candidate_score_loss` metrics are exactly zero. There are no absolute scorer EMPTY labels; `empty_loss_weight` applies only to the all-round circuit objective. Common owner-score shifts cancel, and both retained/gold scorer features use own-circuit logP.

REDFM/SREDFM linker supervision treats entries with the same canonical Wikidata entity ID as aliases, independently of local relation-annotation IDs. Bare QIDs and the standard HTTP/HTTPS Wikidata entity URIs identify the same entity; missing IDs, literal values, and other sources retain local cluster identity. This applies across languages. Exact raw-span matching and ambiguous-span handling remain unchanged, and no canonical alias expands mention-level relation ratings, partial-source negatives, or evaluation triples. WebRED role groups, KLUE endpoints, and Re-DocRED clusters currently have no canonical entity `source_id` in their converters.

Linker supervision uses annotated unambiguous raw aliases with native tiled known same/different-entity labels. Duplicate supervision uses a sparse linear source-fact cover: connect each known fact's anchor to its aliases for positives and adjacent distinct known-fact anchors for safe negatives, rather than enumerating all fact pairs. Unknown identities are masked; all known facts/aliases remain covered. This separate training inventory never enters proposals, continuous evidence or recurrent feedback. Optional round readouts are final-only selected export readouts, not per-round candidate downloads.

Round-local backward accumulates gradients for one optimizer update per logical batch. When the encoder is unfrozen, detached per-round source-output adjoints are summed and backpropagated through the encoder once. Source-only prior projections use the same cached-output/adjoint discipline. The focused real-CUDA rollout fixture checks circuit supervision every round, scorer loss only in round ten, final scorer/tuple-head gradients and nonzero real encoder gradients. Historical CPU lifetime-oracle tests are not the admission gate for this cutover.

## Commands

```sh
cargo run --release --bin prod_train -- --prepare-data OPTIONS.json
cargo run --release --bin prod_train -- --config OPTIONS.json
cargo run --release --bin extract -- --bundle runs/wide-scorer/latest --schema redfm --input document.txt --report report.json
cargo run --release --bin extract -- --bundle runs/wide-scorer/latest --schema redfm --entities mentions.json --input document.txt
cargo run --release --bin extract -- --bundle runs/wide-scorer/latest --ontology ontology.json --input document.txt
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

### Checkpoint boundary and scorer-capacity migration

Native bundles require model `multilingual_semantic_relation_triplet_diffusion_z16_v3`, output policy `text_conditioned_relation_wide_deep_scorer_v6`, objective `document_joint_all_rounds_final_relative_scorer_v3`, circuit-only feedback and explicit fixed radius24 metadata. Loading is strict: narrow semantic v2 weights require explicit conversion, and missing tensors are not randomly filled. The candidate-selection policy remains `gpu_retained_tuple_pool_semantic_relation_final_mlp_v4`; the wider scorer does not change the selection algorithm.

The only current checkpoint converter is `migrate_scorer_capacity`, implemented by `src/train/scorer_capacity_conversion.rs`. It accepts a preserved native narrow semantic bundle (`multilingual_semantic_relation_triplet_diffusion_z16_v2`, output policy `text_conditioned_relation_ten_round_gpu_pool_final_scorer_v5`) and writes a new wide/deep bundle:

```sh
BURN_DEVICE=cuda cargo run --release --bin migrate_scorer_capacity -- \
  --source PRESERVED_SEMANTIC_V2_BUNDLE --output NEW_RUN_ROOT/latest

cargo run --release --bin migrate_scorer_capacity -- \
  --write-resume-options NEW_RUN_ROOT/latest --output-root NEW_RUN_ROOT --options NEW_OPTIONS.json

# Only after the coordinator completes runtime admission:
BURN_DEVICE=cuda cargo run --release --bin prod_train -- --config NEW_OPTIONS.json
```

Create the destination parent first; the destination bundle must not exist and must be outside the preserved source bundle. Bundles must be flat and self-contained, with regular checksummed members only; symlinks, FIFOs and unchecksummed extras are rejected. Keep originals and historical best weights immutable. Superseded semantic and earlier converters are removed; historical implementations remain in commits, not as fallback commands or a supported conversion chain.

The CUDA transform preserves the old scorer's initial function. For old preactivation `z=xW+b`, it sets the widened input weight to `[W,-W]`, its bias to `[b,-b]`, the new hidden weight to the vertical stack `[I;-I]` and hidden bias to zero. Because `SiLU(z)-SiLU(-z)=z`, the second SiLU returns the old feature `SiLU(z)`, up to floating-point arithmetic. The existing score and public-evidence heads therefore receive the same H-dimensional feature initially; this is not a claim about identical future optimizer trajectories.

Only `tuple_input` weight/bias and the new `tuple_hidden` weight/bias receive fresh ParamIDs and fresh, lazily created Adam state. The old `tuple_input` Adam records are removed. Every other model payload, ParamID, Adam moment and clock—including `scoring_output` and `evidence_output`—is retained. Tokenizer, the **529-positive canonical ontology**, loader labels/data cursors, RNG, schedule, learning rate and encoder freeze state are unchanged. Resume JSON is copied byte-for-byte, including recorded options and best/latest F1; `scorer_capacity_conversion.json` records source checksums and exact parameter changes. There is **no capacity-driven selection-policy or F1 reset**; native resume still applies its existing policy-identity checks.

`--write-resume-options` verifies the bundle and writes a **new** options file from its recorded options using native serialization, changing only `output`. It does not activate a checkpoint or start a service. Do not roundtrip resume JSON or full-width counters through JavaScript Numbers. Function preservation and conversion checks do not establish successful real-bundle CLI extraction, resumed training, improved quality or a speed gain.

### Training and native resume

Training input uses a single `training_tokens` budget, or `train_indefinitely`; there is no silver-only warm start or curriculum transition. Version-3 loader snapshots retain sampled and emitted counters separately, pending immutable source references, source/language mixture counts, shard pass state and deterministic RNG state. Whole documents may cross the finite token endpoint; they are never truncated. Allocation-rejected documents do not consume the source budget. Unknown partial-source annotations remain unknown; exhaustive documents without entity pairs remain valid EMPTY supervision.

Native resume permits managed output relocation and validation-cadence/profiling changes, not a new seed, freeze setting, learning rate, schedule or loader configuration. The migration options helper deliberately changes only output. Output relocation remaps the bundled tokenizer and managed `allocation-recovery.json` path before strict loader restore. If an old recovery journal exists, its exact bytes are copied into an absent new journal; an existing new journal must be byte-identical or resume stops for explicit reconciliation. A missing old journal never clears an existing target. Embedded exclusions, pending references, RNG and counters retain native loader restore semantics.

## Verification and GPU discipline

The capacity cutover has passed **four focused actual-CUDA checks and one metadata check**:

| Check | Recorded wall time |
|---|---:|
| GPU replay versus native forward/VJP, including both hidden layers | 12.278s |
| Function-preserving tuple features, scores, public evidence and gradients | 5.703s |
| Real ten-round rollout, backward and extraction fixture | 110.498s |
| Actual CUDA migration transform at H4 and production H512, including retained parameter/Adam state | 15.068s |
| Closed-bundle metadata rejection | 0.063s |

The integrated CUDA build completed in **365.148s**. The real preserved-copy migration from saved **884** completed on CUDA in **21.482s**, retaining **663 unchanged model tensors and 1,326 Adam moment tensors byte-for-byte**. Resume JSON remained byte-identical, and exported options changed only managed output. Parameter count increased from **89,506,547 to 91,347,187**.

Real migrated-bundle CLI extraction passed with a custom four-class ontology on a 21-token source in **48.066s**, completing all ten rounds and source/label invariant checks. This proves execution, not accuracy or speed equivalence. The narrow source remains preserved under `wide-scorer-20261103/preserved-narrow-scorer`. Joint training resumed from 884 and reached **saved 886 at 17:16:19 UTC on 2026-11-03**. Both updates had finite losses/gradients, the encoder remained unfrozen, and model/Adam payloads advanced. Times were 311.000s and 99.186s for 5 and 2 physical microbatches respectively; these are not a controlled speed comparison.

#### Historical semantic-cutover measurements

Before this capacity change, the semantic cutover completed **12 focused actual-CUDA tests** and **8 metadata/contract checks**. Its preserved-copy migration retained **662 unchanged model tensors and 1,324 Adam moment tensors byte-for-byte**, adding three replacement/shared parameter matrices; parameter count changed from **90,264,993 to 89,506,547**. These counts describe the earlier semantic conversion, not the current capacity conversion.

Both real CUDA CLI extraction smokes passed against semantic checkpoint852 on the same 21-token source: a supplied four-class ontology took **49.452s**, and native SREDFM extraction with 401 allowed classes took **81.846s** (encoding all 530 configured definitions). Both completed all ten rounds and source/label invariant checks. Fresh semantic projections emitted 220 and 255 relations respectively; these are execution results, **not accuracy evidence**, and the wall times do not isolate definition-encoding cost.

That narrow-model joint run resumed from checkpoint852 and reached **saved858 at 15:52:47 UTC on 2026-11-03**. Its six updates had finite losses/gradients, the encoder remained unfrozen, and model/Adam payloads advanced. Actual update times ranged **121.699–341.635s**, with2–7physical microbatches per update. These are historical measurements, not evidence of wide/deep production continuation.

One integration owner controls builds, CUDA windows and services; do not run concurrent independent GPU checks. Measure definition-encoding cost, scorer cost, peak memory and quality separately. Variable batches and the larger scorer do not establish a controlled speedup. Older fixed-label checkpoint measurements cannot establish quality after the earlier semantic initialization. See [historical measured costs](docs/benchmarks/triplet_head_cost.md) and [PLAN.md](PLAN.md). The document selector may report approximation over the retained pool; no exhaustive raw-tuple search mode is retained.

## References

- [Current specification](docs/SPEC.md), [relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [data manifest](docs/data_manifest.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
