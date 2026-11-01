# Whole-triplet diffusion relation extraction

The production extractor keeps the source encoder and predicts complete grounded triplets. There is one head and one weighted Codpula circuit, not a selectable historical model. The architecture and all acceptance gates are in [the approved design](docs/triplet_diffusion_design.md).

## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoint/byte fields marginalized. Positive relations with incoherent endpoints are invalid proposals, never fabricated EMPTY labels.

Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Ten actual rounds score schema labels, four endpoint tokens over the entire source, and conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations remain immutable. The retained H2 span encoder supplies all-source start/end priors; it has no decoder, admission threshold or inventory output.

All source-local attention, including hybrid relay-local reads and the H2 span prior, uses the single fixed `dre_attention::LOCAL_ATTENTION_RADIUS=24`: up to49 same-document source keys per query. Hybrids additionally retain all16 own-document relay keys in the same softmax. Radius is not a runtime option. Q/K/V/O projections, parameter tensors, eight heads of width64 and document-local rotary4096 remain unchanged; the smaller support changes pretrained encoder/prior outputs and is not an equivalent speedup. Quality, latency and memory effects require new measurements.

All ten rounds draw sixteen fresh exact joint document assignments through shared Z16. Each intermediate slot takes the first source-valid draw in stratum order, including EMPTY; feedback is not best-of-sixteen. Every valid drawn raw tuple is retained per slot across the episode and may be reconsidered. Round ten also adds the exact highest-probability positive raw tuple as a proposal, not a fallback decision. Final selection uses the shared whole-triplet MLP score over this retained pool plus EMPTY, not the circuit's total positive mass.

Retained alternatives carry `TripletCandidate.probability=None`: shared MLP scores do not require circuit event probabilities. Exact raw probabilities are contracted only for each slot's selected recurrent-feedback tuple and for final selected public output, then stored as `Some(probability)`. An unevaluated alternative is never reported as probability zero. This avoids contracting every retained proposal without dropping any draws, history alternatives, or scorer supervision.

Continuous evidence stores centers/repeats for nine relation/token/byte fields. Learned signed strengths use `6*softsign(z-1)+3`, range `(-3,9)`, and start exactly at zero. Positive strengths favor previous centers; negative strengths push away without excluding alternatives. Changed raw centers reset repeats. Endpoint evidence applies only to positive relations: raw EMPTY mass is unchanged, while its normalized probability may change.

Neural recurrence uses exact previous weighted relation/token/byte marginal embeddings and a nonlinear chosen-tuple representation. Field gates start zero; the chosen gate starts1 but its separate output projection starts zero. Latest feedback is detached. The same `tuple_input` + SiLU representation feeds recurrent `tuple_output`, separate `evidence_output`, and the new scalar `scoring_output`; there is no second candidate-MLP trunk. There is no epsilon-floor formula, SLERP, hard-visible state, remask energy/DP/sampler, or legacy final-decision switch. The self-only slot graph is not neural communication; the shared document root supplies probabilistic coupling.

Relation feedback includes EMPTY. Endpoint/byte embedding weights are exact
previous weighted **joint** masses `P(positive relation, field=value)`, summing
to P(positive), not a renormalized conditional posterior or dummy EMPTY
endpoints. EMPTY contributes zero endpoint/byte embedding; context uncertainty
accounts for its absent-value mass.

### Supplied spans

Provided-entity evaluation uses the same slots and rollout. Exact supplied spans constrain each positive endpoint jointly through a sparse factor inside the circuit, before normalization, sampling and likelihood. Independent endpoint masks and post-hoc discard are not equivalent. EMPTY remains unconstrained on endpoints, and an empty supplied inventory admits only EMPTY. No entity-pair expansion occurs.

Distinct provided entity IDs cannot share an exact raw mention interval: direct provided extraction rejects that ambiguity rather than overwriting membership. Explicit standalone provided diagnostics report skipped invalid inputs and their failures; backend, numerical and internal extraction errors still fail. Routine production validation executes proposed mode only on the complete native cohort, every 24 updates. It does not run or fabricate provided-mode results.

Full multi-identity provided diagnostics are not part of this change. Local checked diagnostic data contain shared spans in 695/2,200 documents (31.6%; 1,649 shared intervals), which is material for diagnostics, not evidence about the frozen native-validation cohort. Per-run native skip counts make that cohort's frequency measurable before deciding whether multi-identity support is worth adding. Provided mode is not used for production checkpoint selection.

### Terminal output

Final inference scores retained inference-available alternatives and EMPTY with the shared scalar MLP, filters trusted unary/source/schema legality before selection, and jointly selects compatible candidates under document constraints. A legal runner-up can replace an illegal or conflicting winner. Exact duplicates and learned SameEntity/Duplicate exclusions participate in selection; they do not invent labels or raw spans. Deterministic ties prefer EMPTY, then raw tuple identity. The existing component/assignment work budget can make projection approximate, and that status is reported. Exactness is only over the available candidate pool, never a claim of globally maximizing the MLP over all full-source triplets. The probabilistic circuit still has full-domain proposal/gold-likelihood support; candidate recall limits final scorer recall. Public `raw_score` remains uncalibrated raw circuit event probability, while diagnostic `candidate_score` is the separate uncalibrated MLP energy. Public tuple-conditioned evidence remains separate from recurrent feedback.

Training and proposed extraction build SameEntity mentions from the same raw-span overlap convention, not from a pointer's interchangeable token-edge representation. A nonempty token cover must overlap the mention strictly; all normalization-overlapping covers are included. Empty byte-fallback covers inside the mention (including its start, excluding its end) are included as part of the character's token sequence. Thus `b` at `[1,2)` in `ab` with covers `[(0,1),(1,2)]` uses token interval `[1,2)`, never the preceding token.

## Training

Initial detached matching uses the same `softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))` scorer term as training, alongside circuit event likelihood. Hungarian initialization is refined by deterministic strictly improving moves/swaps against the coupled document positive/conditional-EMPTY objective plus that relative scorer loss, with the four best unary alternate slots plus the current assignment per gold. Known-false scorer comparisons are assignment-independent and cancel from matching trials. This sparse local search is not globally exact matching and does not prune inference proposals. Assignment remains fixed later in the episode. All ten rounds retain full-domain document gold-event likelihood under their own previous evidence. Positive joint NLL is divided by `max(1,positive_gold_count)`. ReDocRED's conditional EMPTY NLL—full joint NLL minus positive-only joint NLL—is separately divided by the number of supervised spare slots and multiplied by `empty_loss_weight`. No spare slots means no circuit EMPTY term; zero-positive exhaustive documents still learn circuit EMPTY. A rated-negative tuple in a partial source trains its exact complement, not EMPTY; unknown annotations never become negatives. Capacity overflow remains an error.

Each round's shared scorer sums two separately averaged groups: gold aliases use `mean_gold softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))`, and source-known false history uses `mean_false softplus(s(false)-s(EMPTY_owner))`. Alias scores retain deduplicated raw-alias log-mean-exp pooling. Each false candidate compares with its own slot's EMPTY, including on matched slots. Empty groups contribute zero; documents without either group have graph-connected zero scorer loss. Multiply by `candidate_score_loss_weight` (0.1), average logical documents, and apply round weight 1/10. There are no absolute scorer EMPTY labels or scorer spare-EMPTY term; `empty_loss_weight` applies only to the unchanged circuit objective. Adding a common score shift to every label of an owner leaves the scorer loss unchanged, so the scalar output bias is intentionally unanchored. Unknown/other-known-positive histories are masked. Gold aliases never enter inference history, proposal draws, or recurrent feedback. Source-known span coverage, public evidence and aliases/duplicates retain their separate consuming losses. Score calls and candidate support are unchanged; owner-index gathers and score subtraction add no model tensors. This objective aligns supervised comparisons with EMPTY-based selection, not a claim of improved measured extraction quality.

REDFM/SREDFM linker supervision treats entries with the same canonical Wikidata entity ID as aliases, independently of local relation-annotation IDs. Bare QIDs and the standard HTTP/HTTPS Wikidata entity URIs identify the same entity; missing IDs, literal values, and other sources retain local cluster identity. This applies across languages. Exact raw-span matching and ambiguous-span handling remain unchanged, and no canonical alias expands mention-level relation ratings, partial-source negatives, or evaluation triples. WebRED role groups, KLUE endpoints, and Re-DocRED clusters currently have no canonical entity `source_id` in their converters.

Round-local backward accumulates gradients for one optimizer update per logical batch. When the encoder is unfrozen, detached per-round source-output adjoints are summed and backpropagated through the encoder once. Source-only prior projections use the same cached-output/adjoint discipline. A retained-all-round CPU oracle checks this lifetime transformation separately from production GPU memory measurements.

## Commands

```sh
cargo run --release --bin prod_train -- --prepare-data OPTIONS.json
cargo run --release --bin prod_train -- --config OPTIONS.json
cargo run --release --bin extract -- --bundle runs/triplet/latest --schema redfm --input document.txt --report report.json
cargo run --release --bin extract -- --bundle runs/triplet/latest --schema redfm --entities mentions.json --input document.txt
```

The extraction input is raw UTF-8 from a file or stdin. `mentions.json` uses document-local raw byte intervals:

```json
{"entities":[{"id":"e1","mentions":[{"start_byte":0,"end_byte":5}]}]}
```

A schema is required unless the bundle records a default. Every public surface is a slice of the original source; nothing is generated from the vocabulary.

### Checkpoint boundary

Native bundles use the shared-scorer whole-triplet identity and explicit fixed radius24 metadata. Native loading is strict: no missing output tensor is silently initialized. Explicit v10 import checks every tensor name, shape and dtype and includes the fresh scalar scorer. A checksummed `tensor_transfer.json` lists reused, new and dropped tensors and optimizer clocks. Exact reused encoder/source/prior tensors retain their state; new tensors start fresh. Fixed distinct non-centred document codes permit symmetry-breaking coupling gradients.

```sh
cargo run --release --bin import_triplet -- --source IMMUTABLE_V10_BUNDLE --config OPTIONS.json
```

The destination must not exist. Import starts a separate experiment rather than a transparent old-head resume. The immutable restore lineage and frozen checkpoint/measurement identities are recorded in the approved design and jj history, not dormant source branches.

Existing radius128 triplet bundles still require explicit native `migrate_triplet_radius24` conversion into a new preserved copy before fixed24 execution. That independent conversion retains the original scorer identity and model/optimizer/resume payload bytes; pre-scorer bundles then require the scorer migration below. Keep originals immutable. Do not silently reinterpret bundles or rewrite `resume.json` with JavaScript.

```sh
cargo run --release --bin migrate_triplet_radius24 -- --source IMMUTABLE_RADIUS128_BUNDLE --output NEW_RADIUS24_BUNDLE
```

Conversion, activation, and rollback require flat, self-contained checksummed bundles. Nonregular members (including symlinks and FIFOs) are rejected before payload hashing, and unchecksummed extras are rejected rather than silently omitted or removed. Keep unrelated artifacts outside checkpoint bundle directories.

Pre-scorer fixed24 triplet bundles require an explicit CPU-only preserved-copy migration:

```sh
mkdir NEW_SHARED_RUN_ROOT
cargo run --release --bin migrate_triplet_scorer -- --source IMMUTABLE_PRE_SCORER_BUNDLE --output NEW_SHARED_RUN_ROOT/latest
cargo run --release --bin migrate_triplet_scorer -- --write-resume-options NEW_SHARED_RUN_ROOT/latest --output-root NEW_SHARED_RUN_ROOT --options NEW_SHARED_OPTIONS.json
```

The output bundle must be new and outside the source. Migration verifies that exactly `denoiser.scoring_output.weight[H,1]` and `.bias[1]` are absent, adds them as zero F32 tensors with fresh ParamIds and no Adam state, and preserves every old tensor's bytes/ID. Optimizer, tokenizer, transfer provenance and **resume payload bytes** remain unchanged, including exact u64 seeds/counters, RNG/loader clocks, schedule and the encoder's existing frozen/unfrozen setting. It renames only the old loss-weight config key while retaining its numeric value. `shared_scorer_conversion.json` records source hashes and fresh identities. The options-export subcommand uses native Rust serde, preserves full-width integers, and changes only the run output location; no JS number roundtrip is safe for native resume state.

After the coordinator's CPU/build admission and exclusive GPU window, use the actual production entrypoints for smoke work:

```sh
cargo run --release --features cuda --bin prod_train -- --config NEW_SHARED_OPTIONS.json
# Stop gracefully through the coordinator after real saved updates, then resume the same command.
cargo run --release --features cuda --bin extract -- --bundle NEW_SHARED_RUN_ROOT/latest --schema redfm --input document.txt --report shared-scorer-report.json
```

Initial zero scores tie to EMPTY; that is expected, not a calibrated quality result. Inspect saved scorer parameter changes and actual extraction after learning. The first migrated resume resets incomparable best/latest F1 only; subsequent same-policy resumes retain new selection scores. No automatic service cutover or checkpoint overwrite is performed by migration.

**Current operation: frozen-encoder scorer warmup, not a frozen head.** This explicitly approved state requires `config.train.freeze_encoder`, `resume.recorded_options.freeze_encoder` and runtime `options.json` to agree on `true`; changing only a runtime flag is not a valid cutover. Migration zero-initializes only the new scalar scoring output and reuses the existing shared tuple MLP, starting from preserved prior model/optimizer identities, data/RNG state and learning-rate schedule. The new selection policy establishes fresh validation history. After two real updates, initial overprediction was observed; it is a warm-start observation, not a guarantee or evidence of extraction quality. The head remains trainable, and there is **no automatic unfreeze** or schedule reset.


Training input uses a single `training_tokens` budget, or `train_indefinitely`; there is no loader phase,
silver-only warm-start stage, or curriculum transition. Version-3 loader snapshots retain sampled and emitted
counters separately, pending immutable source references, source/language mixture counts, shard pass state
and deterministic RNG state. Whole documents may cross the finite token endpoint; they are never truncated.
Native resume requires the same loader configuration, while allocation-rejected documents do not consume
the source budget. Unknown partial-source annotations remain unknown; exhaustive documents without entity
pairs remain valid EMPTY supervision.

Native resume may change output location and validation cadence without changing optimizer, RNG, loader or training schedule; seed, encoder freeze state and learning-rate changes remain rejected. Manifests record candidate-selection and fixed local-attention policies. A missing/different selection policy clears only incomparable best/latest F1 and logs previous scores. Preserve historical best weights separately.

Output relocation also remaps the bundled tokenizer and the managed `allocation-recovery.json` path before strict loader restore. If the old run has a journal, native resume copies its exact bytes into an absent new journal; an existing new journal must be byte-identical or resume stops for explicit reconciliation. A missing old journal never clears an existing target. Embedded checkpoint exclusions, pending source references, RNG and counters retain the loader's existing restore semantics; unrelated loader-setting differences are still rejected.

## Verification and GPU discipline

Required CPU gates cover centers/repeats, signed evidence gradients, exact previous weighted marginals, closed-gate parity, first-valid M16 feedback, positive raw-mode proposals, retained-pool rescoring and gradients, gold isolation/unknown-label masking, objective-aware alias/multilabel matching, legal runner-ups/conflict alternatives, UTF-8 aliases, full-domain circuit/conditional EMPTY adjoints, explicit migration identity/failure behavior and native update/resume/extraction. They are acceptance requirements, not a statement that these gates were newly run.

After the coordinator opens an exclusive DGX window, the current exact gates are:

```sh
DRE_GPU_WINDOW=1 DRE_V10_BUNDLE=/home/christos/.cache/dre-triplet-diffusion/checkpoint bash scripts/cuda_gates.sh
cargo run --release --features cuda --bin triplet_influence -- --bundle runs/triplet/latest --input gate-source.txt --schema redfm --strength-nats 1 --floor 0.00001
```

The real-checkpoint gate is ignored by default and refuses a full-model CPU fallback. The influence command requires a positive, finite intervention strength in nats, independent of the model's signed feedback strength; both values are reported. It reports per-slot distance, TV/KL, root change and zero-coupling comparisons, exiting unsuccessfully below the floor. Source-rated quality/likelihood tradeoffs require a separate native evaluation; this source-only command does not invent them.

GPU correctness, trained quality, latency and peak memory are separate checks. Do not run beside live training. The combined packing candidate passed three CUDA admissions but saved only three of six requested updates before its deadline; throughput acceptance remains incomplete. See [measured costs](docs/benchmarks/triplet_head_cost.md#combined-candidate-gpu-result-at-32e5c86e). The [packing window procedure](docs/benchmarks/triplet_packing_gpu_plan.md) is a consumed experiment record, not permission to stop v10 or reuse its output.

New-scorer latency and peak memory are not measured by earlier triplet-head results. At Q512/C162/H512 there are82,944 candidates: estimated factored tuple/scalar work is at most44.25G MAC versus109.06G for the dense tuple projection; additional `span_input` work can reach131.14G MAC without span deduplication, plus span-prior/pooling work. The implementation factors owner/source/relation projections once per call and deduplicates raw-span encodings/requested-role projections within512-candidate tiles. A512-candidate/1024-span tile has about6.32MB of these feature buffers versus about852MB for a dense full-pool tuple input; neither figure is a whole-process peak. Growing pools, backward, matching and constraint search add substantial work. These are arithmetic/storage estimates, not observed latency/memory or quality results. Export saved options for migrated joint-encoder continuation; historical smoke options are not continuation settings.

Preserved checkpoint168 now has a completed **54/54-document native GPU rescore, with no skips**: rated-pair TP/FP/FN improved from **28/2/259 to31/4/256**, F1 from **17.67% to19.25%**, and recall from **9.76% to10.80%**, while precision fell from **93.33% to88.57%**. Weights and cohort were unchanged, but exact terminal decoding and radius24 changed together; this does not isolate either change's effect. Four document streams took **879.256s wall time**.

Of 9,662 emitted positive slots, **9,627 were unscored**, not measured false positives; partial native annotations do not establish annotation-complete precision. Larger-cohort quality, training latency and current peak memory remain unmeasured. See the [checkpoint168 result and provenance](docs/triplet_diffusion_design.md#checkpoint168-combined-exact-terminal-and-radius24-rescore); older frozen `triplet_*.json` reports retain their historical scope.

## References

- [Current specification](docs/SPEC.md), [relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [data manifest](docs/data_manifest.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
