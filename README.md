# Whole-triplet diffusion relation extraction

The production extractor keeps the source encoder and predicts complete grounded triplets. There is one head and one weighted Codpula circuit, not a selectable historical model. The architecture and all acceptance gates are in [the approved design](docs/triplet_diffusion_design.md).

## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoint/byte fields marginalized. Positive relations with incoherent endpoints are invalid proposals, never fabricated EMPTY labels.

Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Ten actual rounds score schema labels, four endpoint tokens over the entire source, and conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations remain immutable. The retained H2 span encoder supplies all-source start/end priors; it has no decoder, admission threshold or inventory output.

Each round draws sixteen exact joint document assignments through shared Z16. Each slot takes the first source-valid draw in stratum order, including EMPTY; it is not best-of-sixteen. Invalid draws are counted, and no valid draw means no invented fact. There is no top-eight feedback list.

Continuous evidence stores centers/repeats for nine relation/token/byte fields. Total strengths are `softplus(inverse_softplus(9+max(0,ln(n-1)))+learned_offset+context_residual)`, with zero offsets/residuals initially; strength approaching0 turns the **whole** predicted penalty off. Learned monotone levels start at1/3,2/3,1 for repeats1,2,>=3. Changed raw centers reset repeats. Endpoint evidence applies only to positive relations: raw EMPTY mass is unchanged, while its normalized probability may change.

Neural recurrence uses exact previous weighted relation/token/byte marginal embeddings and a nonlinear chosen-tuple representation. Field gates start zero; the chosen gate starts1 but its separate output projection starts zero. Latest feedback is detached. There is no epsilon-floor formula, SLERP, hard-visible state, remask energy/DP/sampler, ranking fork, exploration or remask warmup. The self-only slot graph is not neural communication; the shared document root supplies probabilistic coupling.

Relation feedback includes EMPTY. Endpoint/byte embedding weights are exact
previous weighted **joint** masses `P(positive relation, field=value)`, summing
to P(positive), not a renormalized conditional posterior or dummy EMPTY
endpoints. EMPTY contributes zero endpoint/byte embedding; context uncertainty
accounts for its absent-value mass.

### Supplied spans

Provided-entity evaluation uses the same slots and rollout. Exact supplied spans constrain each positive endpoint jointly through a sparse factor inside the circuit, before normalization, sampling and likelihood. Independent endpoint masks and post-hoc discard are not equivalent. EMPTY remains unconstrained on endpoints, and an empty supplied inventory admits only EMPTY. No entity-pair expansion occurs.

Distinct provided entity IDs cannot share an exact raw mention interval: the current terminal output needs one identity per endpoint, so direct provided extraction rejects that ambiguity rather than overwriting membership. Dual-mode validation skips invalid supplied-entity inputs explicitly, reporting `status`, `documents_total`, `documents_evaluated`, `documents_skipped`, and per-document/mode `failures` in the JSON logged by training. Backend, numerical, and internal extraction errors still fail either mode. Provided metrics describe only successful documents; an entirely skipped mode has null metrics. Proposed-mode checkpoint selection remains strict over the full cohort and is not aborted by optional provided input diagnostics. Selecting provided mode requires a complete provided cohort.

Full multi-identity provided diagnostics are not part of this change. Local checked diagnostic data contain shared spans in 695/2,200 documents (31.6%; 1,649 shared intervals), which is material for diagnostics, not evidence about the frozen native-validation cohort. Per-run native skip counts make that cohort's frequency measurable before deciding whether multi-identity support is worth adding. Provided mode is not used for production checkpoint selection.

### Terminal output

Only final-round first-valid tuples determine output. Exact tuples are deduplicated, then their endpoint mentions derive the entity inventory without an entity-count cap. Tiled SameEntity/Duplicate scoring can group aliases and choose equivalent representatives, but cannot rewrite selected fact spans or launch another relation pass. Isolated entities are not emitted. Public evidence is tuple-conditioned, complete-event probability is a raw model score rather than calibrated correctness, and ontology repairs are reported.

Training and proposed extraction build SameEntity mentions from the same raw-span overlap convention, not from a pointer's interchangeable token-edge representation. A nonempty token cover must overlap the mention strictly; all normalization-overlapping covers are included. Empty byte-fallback covers inside the mention (including its start, excluding its end) are included as part of the character's token sequence. Thus `b` at `[1,2)` in `ab` with covers `[(0,1),(1,2)]` uses token interval `[1,2)`, never the preceding token.

## Training

An initial detached complete-event Hungarian match remains fixed through the episode. All ten rounds train full-domain document gold-event likelihood under their own previous evidence, including wrong centers. Coherent raw aliases form unions without duplicate events. Normalize each document by `max(1,positive_gold_count)` and average logical documents/rounds; exhaustive spare EMPTY events have explicit weight. A rated-negative tuple in a partial source trains its exact complement, not EMPTY. Unrated annotations remain unknown; capacity overflow is an error.

Source-known auxiliaries cover full-source spans/tuple scores, public evidence and terminal aliases/duplicates. Gold relation corruption is training-only with a dedicated RNG; endpoints remain sampled. Caps, repeat levels, gates and four H2 endpoint-prior strengths train through their consuming losses and are logged. The [fixed-versus-learned inventory](docs/triplet_diffusion_design.md#10-fixed-versus-learned-values) explains every retained policy constant.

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

Native bundles use the whole-triplet identity and reject historical extraction heads. Explicit v10 import checks every tensor name, shape and dtype. A checksummed `tensor_transfer.json` lists reused, new and dropped tensors and optimizer clocks. Exact reused encoder/source/prior tensors retain their state; new tensors start fresh. Zero residual outputs preserve imported behavior, while fixed distinct non-centred document codes permit symmetry-breaking coupling gradients.

```sh
cargo run --release --bin import_triplet -- --source IMMUTABLE_V10_BUNDLE --config OPTIONS.json
```

The destination must not exist. Import starts a separate experiment rather than a transparent old-head resume. The immutable restore lineage and frozen checkpoint/measurement identities are recorded in the approved design and jj history, not dormant source branches.

Training input uses a single `training_tokens` budget, or `train_indefinitely`; there is no loader phase,
silver-only warm-start stage, or curriculum transition. Version-3 loader snapshots retain sampled and emitted
counters separately, pending immutable source references, source/language mixture counts, shard pass state
and deterministic RNG state. Whole documents may cross the finite token endpoint; they are never truncated.
Native resume requires the same loader configuration, while allocation-rejected documents do not consume
the source budget. Unknown partial-source annotations remain unknown; exhaustive documents without entity
pairs remain valid EMPTY supervision.

## Verification and GPU discipline

Required CPU gates cover centers/repeats, learned evidence gradients, exact previous weighted marginal inputs, closed-gate parity, first-valid M16, UTF-8 raw-boundary aliases, full-domain matching, FP64 circuit/EMPTY/event checks, actual objective gradient equivalence, migration and tiny update/extraction. They are acceptance requirements, not newly run results. The trained influence gate freezes neural features and perturbs another slot's evidence, reporting relation TV/KL and root-posterior change against zero coupling.

After the coordinator opens an exclusive DGX window, the current exact gates are:

```sh
DRE_GPU_WINDOW=1 DRE_V10_BUNDLE=/home/christos/.cache/dre-triplet-diffusion/checkpoint bash scripts/cuda_gates.sh
cargo run --release --features cuda --bin triplet_influence -- --bundle runs/triplet/latest --input gate-source.txt --schema redfm --strength-nats 1 --floor 0.00001
```

The real-checkpoint gate is ignored by default and refuses a full-model CPU fallback. The influence command requires a positive, finite intervention strength in nats, independent of the model's signed feedback strength; both values are reported. It reports per-slot distance, TV/KL, root change and zero-coupling comparisons, exiting unsuccessfully below the floor. Source-rated quality/likelihood tradeoffs require a separate native evaluation; this source-only command does not invent them.

GPU correctness, trained quality, latency and peak memory are separate checks. Do not run beside live training. The combined packing candidate passed three CUDA admissions but saved only three of six requested updates before its deadline; throughput acceptance remains incomplete. See [measured costs](docs/benchmarks/triplet_head_cost.md#combined-candidate-gpu-result-at-32e5c86e). The [packing window procedure](docs/benchmarks/triplet_packing_gpu_plan.md) is a consumed experiment record, not permission to stop v10 or reuse its output.

The recommended smoke options are `scripts/triplet-smoke-options.json`, with maximum4documents and a fresh `continuous-9646-20261029` output. This recommendation is not a measured peak/fit guarantee. Production probes also cover cold/warm B4/T512/Q256/K64/M16/Z16 inference/training, longer shapes and2Q-endpoint terminal stress. Allocator/reserve limits remain80,000,000,000/27,000,000,000bytes. Local display-GPU fixtures stay small and serialized.

Current extraction quality, GPU latency and peak memory are **unmeasured**. Frozen reports in `docs/benchmarks/triplet_*.json` describe old-head weights only.

## References

- [Current specification](docs/SPEC.md), [relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [data manifest](docs/data_manifest.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
