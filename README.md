# Whole-triplet diffusion relation extraction

The production extractor keeps the source encoder and predicts complete grounded triplets. There is one head and one weighted Codpula circuit, not a selectable historical model. The architecture and all acceptance gates are in [the approved design](docs/triplet_diffusion_design.md).

## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoint/byte fields marginalized. Positive relations with incoherent endpoints are invalid proposals, never fabricated EMPTY labels.

Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Ten actual rounds score schema labels, four endpoint tokens over the entire source, and conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations remain immutable. The retained H2 span encoder supplies all-source start/end priors; it has no decoder, admission threshold or inventory output.

All source-local attention, including hybrid relay-local reads and the H2 span prior, uses the single fixed `dre_attention::LOCAL_ATTENTION_RADIUS=24`: up to49 same-document source keys per query. Hybrids additionally retain all16 own-document relay keys in the same softmax. Radius is not a runtime option. Q/K/V/O projections, parameter tensors, eight heads of width64 and document-local rotary4096 remain unchanged; the smaller support changes pretrained encoder/prior outputs and is not an equivalent speedup. Quality, latency and memory effects require new measurements.

Every round draws sixteen complete proposals per slot using a shared document Z16 draw followed by positive-conditioned local paths, so near-certain EMPTY does not starve positive exploration. This is `q(Z|e) p(tuple|Z,e,R!=EMPTY)`, not an exact positive raw marginal or a sample-path probability feature. Source legality, UTF-8 boundaries, schema and supplied observations still apply. Persistent GPU tensors retain all distinct valid raw tuples across ten rounds, with EMPTY stored once: at most161 candidates per owner. There is no exhaustive positive raw-mode search, CPU pool/scorer, first-valid winner or per-round argmax.

Each round rescores the entire retained pool with the same whole-triplet MLP. Masked softmax weights mix **complete tuple embeddings**, including EMPTY, through the reused `tuple_output`; the serialized `chosen_gate` name is retained only to preserve trained parameter/optimizer identity. Mixing independent fields into a synthetic tuple would lose joint identity and is not used. Alternatives remain available for later score revisions. Gold labels never enter this inference pool or its feedback.

The previous weighted relation marginals and positive-branch token/byte joint marginals, uncertainty statistics, byte evidence and recurrent mixture all remain detached GPU tensors between rounds. Continuous evidence uses `strength * (previous_probability - 1)`, with the existing bounded signed-strength networks; temporal marginal overlap replaces discrete chosen-center repeat counts. Endpoint evidence applies only to positive relations, so its raw EMPTY branch is unchanged. No candidate or feedback state is downloaded between rounds.

Mask-strength and feedback-context metadata receive **circuit certainty**, defined as the mean of the existing nine field-marginal maxima, not MLP pool confidence. This summary is neither a joint-event probability nor calibrated correctness. The MLP weights complete-candidate feedback and final selection and consumes own-circuit raw-event logP; it has no additional direct confidence-scalar path into mask-strength/context metadata. Strength networks remain contextual: their hidden inputs can still carry the preceding MLP-weighted tuple mixture indirectly.

The shared `tuple_input` + SiLU representation feeds candidate `scoring_output`, recurrent `tuple_output`, and separate public `evidence_output`. Its final numeric input is the **current own-circuit complete raw-event log probability**, summed over equivalent token/byte encodings, local states and document-root explanations, not the sampled path probability. Training gold never supplies this feature. One input row is appended to `tuple_input.weight`; old rows/bias/ParamID survive and the new row starts zero. Field gates and contextual projections retain trained identities. There is no epsilon-floor formula, SLERP, hard-visible state, remasking or legacy exact-decoder option.

The logP scalar is a **read-only numerical feature**: stop-gradient is applied to the probability-evaluation branch **before** the GPU raw-event evaluator, preserving its current numerical value without recording a duplicate raw-message autodiff tape. The MLP can learn how to use that scalar, but scorer gradients do not train the circuit through the logP-feature branch. Full-domain likelihood still trains the circuit and encoder, and the MLP's ordinary source/tuple-feature paths remain trainable. This changes neither tensor shapes nor the explicit migration.

The GPU pool scorer sort/groups canonical `(source row, token start, token end)` spans across **all owners and roles in the current-round pool**, including a zero sentinel. Ordinary native autodiff runs the span encoder and source projection once per unique span. The cached span base includes `span_input` bias and its first3H source-feature contributions; each record adds its own eight raw-geometry contributions **before SiLU**, so raw aliases are not collapsed. Exactly one **unique-count scalar** is read back for CUDA allocation sizing; candidate coordinates, spans, scores and feedback stay on GPU. Tuple-only replay/VJP uses the single shared `MAX_REPLAY_ROWS=8192` transient-record limit for outer scoring and inner backward blocks, scatters `dCachedBase` on GPU, then invokes native span-cache backward once—no manual per-record span-network VJP, nested autodiff, cross-round attached-cache reuse or Q/pool reduction. Unique-cache/native-backward state, metadata, parameter banks, source buffers and block work remain costs; no measured peak or speedup is claimed. The separate gold scorer keeps native unique-span deduplication with the same weights/math. Learned MLP/span/source/encoder gradient paths remain intact and logP stays read-only. No CPU scorer, new mode, parameter/shape/policy change or migration is introduced; native memory/update proof remains parent verification.

After round ten, one final candidate inventory can be materialized for the host document-constraint selector. Current raw-event log probabilities are evaluated on GPU for MLP features, rescoring retained alternatives every round; public selected event probabilities remain separate from uncalibrated MLP energies. No per-round pool download or CPU raw-tuple search is used.

### Supplied spans

Provided-entity evaluation uses the same slots and rollout. Exact supplied spans constrain each positive endpoint jointly through a sparse factor inside the circuit, before normalization, sampling and likelihood. Independent endpoint masks and post-hoc discard are not equivalent. EMPTY remains unconstrained on endpoints, and an empty supplied inventory admits only EMPTY. No entity-pair expansion occurs.

Distinct provided entity IDs cannot share an exact raw mention interval: direct provided extraction rejects that ambiguity rather than overwriting membership. Explicit standalone provided diagnostics report skipped invalid inputs and their failures; backend, numerical and internal extraction errors still fail. Routine production validation executes proposed mode only on the complete native cohort, every 24 updates. It does not run or fabricate provided-mode results.

Full multi-identity provided diagnostics are not part of this change. Local checked diagnostic data contain shared spans in 695/2,200 documents (31.6%; 1,649 shared intervals), which is material for diagnostics, not evidence about the frozen native-validation cohort. Per-run native skip counts make that cohort's frequency measurable before deciding whether multi-identity support is worth adding. Provided mode is not used for production checkpoint selection.

### Terminal output

Final inference scores retained inference-available alternatives and EMPTY with the shared scalar MLP, filters trusted unary/source/schema legality before selection, and jointly selects compatible candidates under document constraints. A legal runner-up can replace an illegal or conflicting winner. Exact duplicates and learned SameEntity/Duplicate exclusions participate in selection; they do not invent labels or raw spans. Deterministic ties prefer EMPTY, then raw tuple identity. The existing component/assignment work budget can make projection approximate, and that status is reported. Exactness is only over the available candidate pool, never a claim of globally maximizing the MLP over all full-source triplets. The probabilistic circuit still has full-domain proposal/gold-likelihood support; candidate recall limits final scorer recall. Public `raw_score` remains uncalibrated raw circuit event probability, while diagnostic `candidate_score` is the separate uncalibrated MLP energy. Public tuple-conditioned evidence remains separate from recurrent feedback.

Training and proposed extraction build SameEntity mentions from the same raw-span overlap convention, not from a pointer's interchangeable token-edge representation. A nonempty token cover must overlap the mention strictly; all normalization-overlapping covers are included. Empty byte-fallback covers inside the mention (including its start, excluding its end) are included as part of the character's token sequence. Thus `b` at `[1,2)` in `ab` with covers `[(0,1),(1,2)]` uses token interval `[1,2)`, never the preceding token.

## Training

Initial detached matching uses the same `softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))` scorer term as training, alongside circuit event likelihood. Hungarian initialization is refined by deterministic strictly improving moves/swaps against the coupled document positive/conditional-EMPTY objective plus that relative scorer loss, with the four best unary alternate slots plus the current assignment per gold. Known-false scorer comparisons are assignment-independent and cancel from matching trials. This sparse local search is not globally exact matching and does not prune inference proposals. Assignment remains fixed later in the episode. All ten rounds retain full-domain document gold-event likelihood under their own previous evidence. Positive joint NLL is divided by `max(1,positive_gold_count)`. ReDocRED's conditional EMPTY NLL—full joint NLL minus positive-only joint NLL—is separately divided by the number of supervised spare slots and multiplied by `empty_loss_weight`. No spare slots means no circuit EMPTY term; zero-positive exhaustive documents still learn circuit EMPTY. A rated-negative tuple in a partial source trains its exact complement, not EMPTY; unknown annotations never become negatives. Capacity overflow remains an error.

Each round's shared scorer keeps the two separately averaged groups: gold aliases use `mean_gold softplus(s(EMPTY_owner)-logmeanexp(s(gold_alias)))`, and source-known false candidates use `mean_false softplus(s(false)-s(EMPTY_owner))`. False candidates compare with their own slot's EMPTY, including matched slots. Unknown/other-known positives are masked, empty groups contribute connected zero, and gold aliases never enter the inference pool/feedback. Apply `candidate_score_loss_weight` (0.1), average logical documents and weight rounds by1/10. There are no absolute scorer EMPTY labels; `empty_loss_weight` applies only to the circuit objective. Common owner-score shifts cancel. Current complete raw-event logP features come from the own circuit for both retained candidates and separate gold scorer calls, not the supervised gold-conditioned circuit. The scheduled gold-relation curriculum remains confined to supervised likelihood, never proposal/marginal/tuple feedback. These are objective semantics, not measured quality gains.

REDFM/SREDFM linker supervision treats entries with the same canonical Wikidata entity ID as aliases, independently of local relation-annotation IDs. Bare QIDs and the standard HTTP/HTTPS Wikidata entity URIs identify the same entity; missing IDs, literal values, and other sources retain local cluster identity. This applies across languages. Exact raw-span matching and ambiguous-span handling remain unchanged, and no canonical alias expands mention-level relation ratings, partial-source negatives, or evaluation triples. WebRED role groups, KLUE endpoints, and Re-DocRED clusters currently have no canonical entity `source_id` in their converters.

Linker supervision uses annotated unambiguous raw aliases with native tiled known same/different-entity labels. Duplicate supervision uses a sparse linear source-fact cover: connect each known fact's anchor to its aliases for positives and adjacent distinct known-fact anchors for safe negatives, rather than enumerating all fact pairs. Unknown identities are masked; all known facts/aliases remain covered. This separate training inventory never enters proposals, continuous evidence or recurrent feedback. Optional round readouts are final-only selected export readouts, not per-round candidate downloads.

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

Native bundles require `whole_triplet_ten_round_gpu_sampled_pool_softfeedback_v3` and explicit fixed radius24 metadata. Native loading is strict: no old policy is silently reinterpreted and no missing tensor is initialized. Explicit v10 import checks every tensor name, shape and dtype and includes the scalar scorer. A checksummed `tensor_transfer.json` lists reused, new and dropped tensors and optimizer clocks. Exact reused encoder/source/prior tensors retain their state; new tensors start fresh.

```sh
cargo run --release --bin import_triplet -- --source IMMUTABLE_V10_BUNDLE --config OPTIONS.json
```

The destination must not exist. Import starts a separate experiment rather than a transparent old-head resume. The immutable restore lineage and frozen checkpoint/measurement identities are recorded in the approved design and jj history, not dormant source branches.

Existing radius128 triplet bundles still require explicit native `migrate_triplet_radius24` conversion into a new preserved copy before fixed24 execution. That independent conversion retains the original scorer identity and model/optimizer/resume payload bytes; pre-scorer bundles then require the scorer migration below. Keep originals immutable. Do not silently reinterpret bundles or rewrite `resume.json` with JavaScript.

```sh
cargo run --release --bin migrate_triplet_radius24 -- --source IMMUTABLE_RADIUS128_BUNDLE --output NEW_RADIUS24_BUNDLE
```

Conversion, activation, and rollback require flat, self-contained checksummed bundles. Nonregular members (including symlinks and FIFOs) are rejected before payload hashing, and unchecksummed extras are rejected rather than silently omitted or removed. Keep unrelated artifacts outside checkpoint bundle directories.

Current fixed24 shared-scorer v2 checkpoints require the backend-free explicit policy migration:

```sh
GPU_POOL_BIN/migrate_triplet_gpu_pool --source STOPPED_OUTPUT/latest --output NEW_GPU_POOL_COPY
GPU_POOL_BIN/migrate_triplet_gpu_pool --activate NEW_GPU_POOL_COPY --replace STOPPED_OUTPUT/latest --backup INDEPENDENT_PRESERVED_ORIGINAL
```

The converter accepts only the declared v2 scorer, objective/RNG and fixed24 policies. It changes learned-output/feedback identities and appends a zero row to `denoiser.tuple_input.weight`, from `[5H+8,H]` to `[5H+9,H]`, with the **same ParamID and byte-exact old prefix/bias**. Existing Adam moment1/moment2 records for that ID gain matching zero rows, preserving local time; absent state stays lazy. Every other tensor ID/payload, optimizer scalar/metadata, tokenizer, transfer and resume bytes remain unchanged. Model/optimizer archive hashes therefore change; they are not byte-identical files. Checksummed `gpu_pool_conversion.json` records source hashes and exact expansion. The old selection-policy marker remains until first native resume clears only incomparable best/latest F1; schedule, RNG/loader, counters and freeze remain intact. Activation verifies prefix/zero-row/other-payload invariants against the independent original before atomic exchange.

For the current continuation, retain the existing `shared-scorer-20261101` output/options and `freeze_encoder=false`; replace only the pinned executable/source/guard artifact and latest checkpoint policy. The artifact root may be new without relocating the loader. Do not roundtrip native resume JSON or full-width saved counters through JavaScript Numbers.

Pre-scorer fixed24 triplet bundles require an explicit CPU-only preserved-copy migration:

```sh
mkdir NEW_SHARED_RUN_ROOT
cargo run --release --bin migrate_triplet_scorer -- --source IMMUTABLE_PRE_SCORER_BUNDLE --output NEW_SHARED_RUN_ROOT/latest
cargo run --release --bin migrate_triplet_scorer -- --write-resume-options NEW_SHARED_RUN_ROOT/latest --output-root NEW_SHARED_RUN_ROOT --options NEW_SHARED_OPTIONS.json
```

The historical pre-scorer migration adds exactly the absent scalar `scoring_output` weight/bias with fresh IDs/lazy Adam and applies the same zero logP-input/moment-row expansion while retaining old tensor prefixes and IDs. It preserves tokenizer, transfer and resume bytes, full-width counters/RNG/loader, optimizer clocks, schedule and freeze setting; the old ranking-loss numeric weight survives its config-key rename. It does not claim byte-identical model/optimizer archives. Native Rust options export changes only output location, without a JS number roundtrip.

Historical pre-scorer migration still accepts only the original pre-scorer source, not arbitrary old policies. Existing trained v2 scorer checkpoints use `migrate_triplet_gpu_pool`, with no new parameter identity or weight reset.

Migration never changes a service, restarts a schedule, freezes/unfreezes an encoder, or claims quality equivalence. Runtime options, saved config and recorded options must agree on the preserved freeze setting. Use actual CUDA smoke and a real saved production update before admitting the new executable.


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

For this cutover the coordinator builds the CUDA targets once in a serialized integration batch, runs five ignored tiny **actual CUDA** tests, then observes one real saved update from the migrated checkpoint. The added scorer-replay oracle compares values and gradients with native autodiff. No CPU mock execution, full suite, automatic seed retries or54-document rescore is part of this admission.

The ignored `.agents/gpu-pool-{build,guard,smoke,deploy}.mjs` Bun helpers prepare pinned binaries, verify source/binary hashes plus a stopped trainer/idle GPU, run the five exact ignored tests, and perform guarded checkpoint activation without editing runtime options or starting/stopping services:

```sh
bun .agents/gpu-pool-build.mjs --root ARTIFACT_ROOT --target-dir CUDA_TARGET_DIR
DRE_GPU_WINDOW=1 bun .agents/gpu-pool-smoke.mjs --root ARTIFACT_ROOT --unit dre-shared-scorer-20261101.service
DRE_GPU_WINDOW=1 bun .agents/gpu-pool-deploy.mjs --root ARTIFACT_ROOT --output /home/christos/dre-scratch/triplet-runs/shared-scorer-20261101 --unit dre-shared-scorer-20261101.service
```

The parent prepares `ARTIFACT_ROOT/source` and a checksummed `source-manifest.json` first. Build may run while the old trainer is active; smoke/deployment require the parent's exclusive window. Tests cover GPU proposal support/masking/deduplication, retained alternatives, late score revisions, complete-tuple mixture, real finite gradients, and a tiny full-ten-round training/extraction path. A prepared test/runner is not evidence it passed.

After a saved production update, use the backend-free native observer; it checks inherited options/output/freeze=false, advancing clocks and changed model/optimizer hashes without running evaluation:

The baseline may be either the exact original v2 shared-scorer checkpoint or a fully validated current-v3 GPU checkpoint captured before a same-policy replay update. Other policies reject. A current-v3 baseline is validated as-is: observation performs no migration, row padding, weight loading or GPU work, and all inherited-options/clock/loader/hash checks still apply.

```sh
ARTIFACT_ROOT/bin/migrate_triplet_gpu_pool --observe-update /home/christos/dre-scratch/triplet-runs/shared-scorer-20261101/latest --baseline ARTIFACT_ROOT/preserved-original-latest --options /home/christos/dre-scratch/triplet-runs/shared-scorer-20261101/options.json
```

GPU correctness, trained quality, latency and peak memory are separate claims. Earlier head/packing measurements are historical only; no sampled-pool CUDA latency, throughput, peak-memory or quality result is claimed before measurement. See [measured historical costs](docs/benchmarks/triplet_head_cost.md), not extrapolated speedups. The production constraint solver may report approximation over the retained pool; there is no retained exhaustive raw-tuple search mode.

Preserved checkpoint168 now has a completed **54/54-document native GPU rescore, with no skips**: rated-pair TP/FP/FN improved from **28/2/259 to31/4/256**, F1 from **17.67% to19.25%**, and recall from **9.76% to10.80%**, while precision fell from **93.33% to88.57%**. Weights and cohort were unchanged, but exact terminal decoding and radius24 changed together; this does not isolate either change's effect. Four document streams took **879.256s wall time**.

Of 9,662 emitted positive slots, **9,627 were unscored**, not measured false positives; partial native annotations do not establish annotation-complete precision. Larger-cohort quality, training latency and current peak memory remain unmeasured. See the [checkpoint168 result and provenance](docs/triplet_diffusion_design.md#checkpoint168-combined-exact-terminal-and-radius24-rescore); older frozen `triplet_*.json` reports retain their historical scope.

## References

- [Current specification](docs/SPEC.md), [relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [data manifest](docs/data_manifest.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
