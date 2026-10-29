# Whole-triplet diffusion relation extraction

The production extractor keeps the source encoder and predicts complete grounded triplets. There is one head and one weighted Codpula circuit, not a selectable historical model. The architecture and all acceptance gates are in [the approved design](docs/triplet_diffusion_design.md).

## Source and model contract

A latent slot is `(subject raw span, relation, object raw span)` or EMPTY. EMPTY is `R=NO_RELATION` with endpoint/byte fields marginalized. Positive relations with incoherent endpoints are invalid proposals, never fabricated EMPTY labels.

Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Ten actual rounds score schema labels, four endpoint tokens over the entire source, and conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations remain immutable. The retained H2 span encoder supplies all-source start/end priors; it has no decoder, admission threshold or inventory output.

Each round draws sixteen exact joint document assignments through shared Z16. It scores complete raw-tuple union events, deduplicates identities and retains at most eight candidates per slot. Original event probabilities, normalized retained weights, retained mass and explicitly retained-list entropy feed the next call. This list is feedback, not a restriction of circuit support: missing gold values retain positive likelihood and a route to re-enter.

Predicted likelihoods have a 0.05 floor. Byte likelihoods are factored into token evidence and exact conditional byte draws, without a source × byte × state Cartesian tensor. A nonlinear joint tuple encoder, learned entropy/mass confidence and spherical interpolation provide neural feedback in bounded tiles. Latest feedback is detached; no old round graph is retained as persistent state.

The unary fixed-cardinality remask sampler uses the ten-round cosine counts, then a 0.1 uniform / 0.9 learned mixture after warm start. Remasking hides the whole provisional hard tuple but retains its soft candidates. Slots never retire early.

### Supplied spans

Provided-entity evaluation uses the same slots and rollout. Exact supplied spans constrain each positive endpoint jointly through a sparse factor inside the circuit, before normalization, sampling and likelihood. Independent endpoint masks and post-hoc discard are not equivalent. EMPTY remains unconstrained on endpoints, and an empty supplied inventory admits only EMPTY. No entity-pair expansion occurs.

### Terminal output

Only the final joint assignment determines output. Exact triplets are deduplicated, then their endpoint mentions derive the entity inventory without an entity-count cap. Tiled SameEntity/Duplicate scoring can group aliases and select equivalent representatives; it cannot rewrite selected exact fact spans or launch another relation pass. Isolated entities are not emitted. Public evidence is tuple-conditioned, complete-event probability is a raw model score rather than calibrated correctness, and mandatory ontology repairs are reported.

## Training

An initial detached complete-event Hungarian match remains fixed through the episode. All ten rounds train full-domain document gold-event likelihood under the model's own previous wrong feedback. Coherent raw alias alternatives are unions without duplicate raw events. Unknown annotations remain unconstrained; only source-known negatives supervise unmatched EMPTY slots. Capacity overflow is an error, not a denominator adjustment.

Source-known auxiliaries cover full-source spans/tuple scores, evidence, terminal aliases/duplicates and remasking. Remask rank labels come only from evaluated equal-work branches with shared indexed random identities. Warm start freezes the encoder and uses uniform corruption; native validation never trains the selector.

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

Targeted CPU gates cover feedback/evidence, UTF-8 grounding, SLERP values/gradients, matching, Q256 remask cardinality, FP64 circuit parity, raw-event unions, supplied inventories, migration manifests, terminal output, bounded gradients and a tiny update/extraction episode. The learned-use gate freezes neural features and perturbs only another slot's circuit evidence, reporting relation TV/KL and root-posterior change against zero-coupling ablation.

After the coordinator opens an exclusive DGX window, the current exact gates are:

```sh
DRE_GPU_WINDOW=1 DRE_V10_BUNDLE=/home/christos/.cache/dre-triplet-diffusion/checkpoint bash scripts/cuda_gates.sh
cargo run --release --features cuda --bin triplet_influence -- --bundle runs/triplet/latest --input gate-source.txt --schema redfm --floor 0.00001
```

The real-checkpoint gate is ignored by default and refuses a full-model CPU fallback. The influence command reports per-slot distance, TV/KL, root change and zero-coupling controls, exiting unsuccessfully below the floor. Source-rated quality/likelihood tradeoffs require a separate native evaluation; this source-only command does not invent them.

GPU correctness, trained quality, latency and peak memory are separate acceptance gates. The DGX GPU requires an explicitly released window and must never run beside live training. Local display-GPU fixtures stay small and serialized with `flock /tmp/delta-block-lm-gpu.lock`. Production probes are B4/T512/Q256/K64/k8/M16/Z16/ten rounds, cold/warm inference and training, live/backing/reserved peaks, longer buckets and 2Q-endpoint terminal stress. Hard allocator/reserve limits are 80,000,000,000 and 27,000,000,000 bytes.

No extraction-quality gain or GPU performance claim follows from the architecture alone. Historical frozen continuation reports under `docs/benchmarks/triplet_*.json` describe the old head, not this replacement.

## References

- [Current specification](docs/SPEC.md), [relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [data manifest](docs/data_manifest.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- Encoder components: [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
