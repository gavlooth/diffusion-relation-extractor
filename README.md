# Whole-triplet diffusion relation extraction

The production extractor keeps the source encoder and predicts complete grounded triplets. There is one head and one weighted Codpula circuit, not a selectable historical model. The architecture and all acceptance gates are in [the approved design](docs/triplet_diffusion_design.md).

## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoint/byte fields marginalized. Positive relations with incoherent endpoints are invalid proposals, never fabricated EMPTY labels.

Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Ten actual rounds score schema labels, four endpoint tokens over the entire source, and conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations remain immutable. The retained H2 span encoder supplies all-source start/end priors; it has no decoder, admission threshold or inventory output.

All source-local attention, including hybrid relay-local reads and the H2 span prior, uses the single fixed `dre_attention::LOCAL_ATTENTION_RADIUS=24`: up to49 same-document source keys per query. Hybrids additionally retain all16 own-document relay keys in the same softmax. Radius is not a runtime option. Q/K/V/O projections, parameter tensors, eight heads of width64 and document-local rotary4096 remain unchanged; the smaller support changes pretrained encoder/prior outputs and is not an equivalent speedup. Quality, latency and memory effects require new measurements.

Training rounds and inference rounds one through nine draw sixteen exact joint document assignments through shared Z16. Each slot takes the first source-valid draw in stratum order, including EMPTY; it is not best-of-sixteen. Final inference instead compares total coherent-positive probability with EMPTY, then selects the exact most-probable positive raw tuple if the positive branch wins. No final draw or unused next-round feedback is computed.

Continuous evidence stores centers/repeats for nine relation/token/byte fields. Learned signed strengths use `6*softsign(z-1)+3`, range `(-3,9)`, and start exactly at zero. Positive strengths favor previous centers; negative strengths push away without excluding alternatives. Changed raw centers reset repeats. Endpoint evidence applies only to positive relations: raw EMPTY mass is unchanged, while its normalized probability may change.

Neural recurrence uses exact previous weighted relation/token/byte marginal embeddings and a nonlinear chosen-tuple representation. Field gates start zero; the chosen gate starts1 but its separate output projection starts zero. Latest feedback is detached. There is no epsilon-floor formula, SLERP, hard-visible state, remask energy/DP/sampler, ranking fork, exploration or remask warmup. The self-only slot graph is not neural communication; the shared document root supplies probabilistic coupling.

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

Final inference compares the summed probability of all coherent, source-valid positive tuples with marginalized EMPTY; ties choose EMPTY. If positive wins, an exact search selects its most-probable raw tuple, summing latent states and equivalent token/byte representations. It is neither best-of-sixteen nor whole-document MAP, and does not guarantee optimal F1. Exact duplicates retain their highest-probability occurrence, with query ID breaking equal-score ties. Surviving endpoints derive the entity inventory without an entity-count cap. Tiled SameEntity/Duplicate scoring can group aliases and choose representatives, but cannot rewrite selected fact spans or launch another relation pass. Public evidence is tuple-conditioned; complete-event probability is uncalibrated. Downstream ontology repairs can remove selected tuples.

Training and proposed extraction build SameEntity mentions from the same raw-span overlap convention, not from a pointer's interchangeable token-edge representation. A nonempty token cover must overlap the mention strictly; all normalization-overlapping covers are included. Empty byte-fallback covers inside the mention (including its start, excluding its end) are included as part of the character's token sequence. Thus `b` at `[1,2)` in `ab` with covers `[(0,1),(1,2)]` uses token interval `[1,2)`, never the preceding token.

## Training

An initial detached complete-event Hungarian match remains fixed through the episode. All ten rounds train full-domain document gold-event likelihood under their own previous evidence, including wrong centers. Coherent raw aliases form unions without duplicate events. Positive joint NLL is divided by `max(1,positive_gold_count)`. ReDocRED's conditional EMPTY NLL—full joint NLL minus positive-only joint NLL—is separately divided by the number of supervised spare slots, then multiplied by `empty_loss_weight`. No spare slots means no EMPTY term; zero-positive exhaustive documents still learn EMPTY. Average logical documents and rounds. A rated-negative tuple in a partial source trains its exact complement, not EMPTY; unrated annotations remain unknown. Capacity overflow is an error.

Source-known auxiliaries cover full-source spans/tuple scores, public evidence and terminal aliases/duplicates. Gold relation corruption is training-only with a dedicated RNG; endpoints remain sampled. Signed-strength networks, neural feedback gates and four H2 endpoint-prior strengths train through their consuming losses. The [fixed-versus-learned inventory](docs/triplet_diffusion_design.md#10-fixed-versus-learned-values) distinguishes learned values from policy constants.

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

Native bundles use the whole-triplet identity and explicit fixed radius24 metadata, and reject historical extraction heads or undeclared/legacy attention policies. Explicit v10 import checks every tensor name, shape and dtype. A checksummed `tensor_transfer.json` lists reused, new and dropped tensors and optimizer clocks. Exact reused encoder/source/prior tensors retain their state; new tensors start fresh. Zero residual outputs preserve the imported head's initial arithmetic for fixed source features, not full radius128 encoder output parity. Fixed distinct non-centred document codes permit symmetry-breaking coupling gradients.

```sh
cargo run --release --bin import_triplet -- --source IMMUTABLE_V10_BUNDLE --config OPTIONS.json
```

The destination must not exist. Import starts a separate experiment rather than a transparent old-head resume. The immutable restore lineage and frozen checkpoint/measurement identities are recorded in the approved design and jj history, not dormant source branches.

Existing radius128 triplet bundles require explicit native `migrate_triplet_radius24` conversion into a new preserved copy before radius24 execution. The conversion changes configuration/identity, not model weights, optimizer moments, resume/RNG/loader state or schedule. Keep the original bundle immutable; do not silently reinterpret it or rewrite `resume.json` with JavaScript. Decoder-plus-radius24 rescoring is a changed-model evaluation, not a decoder-only comparison.

```sh
cargo run --release --bin migrate_triplet_radius24 -- --source IMMUTABLE_RADIUS128_BUNDLE --output NEW_RADIUS24_BUNDLE
```

Conversion, activation, and rollback require flat, self-contained checksummed bundles. Nonregular members (including symlinks and FIFOs) are rejected before payload hashing, and unchecksummed extras are rejected rather than silently omitted or removed. Keep unrelated artifacts outside checkpoint bundle directories.

Training input uses a single `training_tokens` budget, or `train_indefinitely`; there is no loader phase,
silver-only warm-start stage, or curriculum transition. Version-3 loader snapshots retain sampled and emitted
counters separately, pending immutable source references, source/language mixture counts, shard pass state
and deterministic RNG state. Whole documents may cross the finite token endpoint; they are never truncated.
Native resume requires the same loader configuration, while allocation-rejected documents do not consume
the source budget. Unknown partial-source annotations remain unknown; exhaustive documents without entity
pairs remain valid EMPTY supervision.

Native resume may change validation cadence without changing optimizer, RNG, loader or training schedule. Checkpoint manifests record terminal-decision and fixed local-attention policies; a missing or different selection policy clears only incomparable best/latest F1 values and logs the previous scores. Subsequent validation establishes selection scores under the new decoder and attention support. Preserve historical best weights separately when changing either policy.

## Verification and GPU discipline

Required CPU gates cover centers/repeats, signed evidence gradients, exact previous weighted marginal inputs, closed-gate parity, intermediate first-valid M16 sampling, exhaustive-reference terminal branch masses and tuple choices, UTF-8 raw-boundary aliases, full-domain matching, FP64 circuit/EMPTY/event checks, conditional EMPTY adjoints, native resume and tiny update/extraction. They are acceptance requirements, not a statement that every gate was newly run. The trained influence gate freezes neural features and perturbs another slot's evidence, reporting relation TV/KL and root-posterior change against zero coupling.

After the coordinator opens an exclusive DGX window, the current exact gates are:

```sh
DRE_GPU_WINDOW=1 DRE_V10_BUNDLE=/home/christos/.cache/dre-triplet-diffusion/checkpoint bash scripts/cuda_gates.sh
cargo run --release --features cuda --bin triplet_influence -- --bundle runs/triplet/latest --input gate-source.txt --schema redfm --strength-nats 1 --floor 0.00001
```

The real-checkpoint gate is ignored by default and refuses a full-model CPU fallback. The influence command requires a positive, finite intervention strength in nats, independent of the model's signed feedback strength; both values are reported. It reports per-slot distance, TV/KL, root change and zero-coupling comparisons, exiting unsuccessfully below the floor. Source-rated quality/likelihood tradeoffs require a separate native evaluation; this source-only command does not invent them.

GPU correctness, trained quality, latency and peak memory are separate checks. Do not run beside live training. The combined packing candidate passed three CUDA admissions but saved only three of six requested updates before its deadline; throughput acceptance remains incomplete. See [measured costs](docs/benchmarks/triplet_head_cost.md#combined-candidate-gpu-result-at-32e5c86e). The [packing window procedure](docs/benchmarks/triplet_packing_gpu_plan.md) is a consumed experiment record, not permission to stop v10 or reuse its output.

The recommended smoke options are `scripts/triplet-smoke-options.json`, with maximum4documents and a fresh `continuous-9646-20261029` output. This recommendation is not a measured peak/fit guarantee. Production probes also cover cold/warm B4/T512/Q256/K64/M16/Z16 inference/training, longer shapes and2Q-endpoint terminal stress. Allocator/reserve limits remain80,000,000,000/27,000,000,000bytes. Local display-GPU fixtures stay small and serialized.

Preserved checkpoint168 now has a completed **54/54-document native GPU rescore, with no skips**: rated-pair TP/FP/FN improved from **28/2/259 to31/4/256**, F1 from **17.67% to19.25%**, and recall from **9.76% to10.80%**, while precision fell from **93.33% to88.57%**. Weights and cohort were unchanged, but exact terminal decoding and radius24 changed together; this does not isolate either change's effect. Four document streams took **879.256s wall time**.

Of 9,662 emitted positive slots, **9,627 were unscored**, not measured false positives; partial native annotations do not establish annotation-complete precision. Larger-cohort quality, training latency and current peak memory remain unmeasured. See the [checkpoint168 result and provenance](docs/triplet_diffusion_design.md#checkpoint168-combined-exact-terminal-and-radius24-rescore); older frozen `triplet_*.json` reports retain their historical scope.

## References

- [Current specification](docs/SPEC.md), [relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [data manifest](docs/data_manifest.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
