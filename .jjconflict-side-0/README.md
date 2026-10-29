# Whole-triplet diffusion relation extraction

The production extractor keeps the source encoder and predicts a set of complete grounded triplets. There is one extraction head and one weighted Codpula circuit. The architecture and acceptance contract are in [the approved design](docs/triplet_diffusion_design.md).

## Model and source contract

A latent slot is `(subject raw span, relation, object raw span)` or `EMPTY`. EMPTY is the event `R=NO_RELATION`, with endpoints marginalized. Positive relations with incoherent endpoints are invalid proposals, not EMPTY labels.

The head runs ten actual rounds. Capacity is `next_power_of_two(max(256, ceil(T/2)))` per document, chosen from source length alone. Every round scores the schema's relation labels and four endpoint tokens over the entire source, with conditional legal UTF-8 byte offsets. Source bytes, token IDs, packed-document boundaries and supplied observations are immutable.

Each round draws sixteen exact joint document assignments: one shared document latent Z16 and slot-local paths conditional on it. It scores complete raw-tuple union events, deduplicates sampled tuple identities and retains at most eight candidates per slot. Their original event probabilities, normalized retained weights, retained mass and explicitly retained-list entropy feed the next round. This list is feedback, never an output-support restriction. The source domain remains available even when every retained candidate is wrong.

Predicted likelihood factors have a positive floor of 0.05. Byte likelihoods are factored into token evidence and exact conditional byte draws; no source-token × byte-offset × latent-state Cartesian tensor is created. Neural feedback uses a nonlinear subject/relation/object/context encoder, weighted aggregation in bounded tiles, learned entropy/mass confidence and spherical interpolation. Current feedback is detached between rounds; old round graphs are not stored as recurrent state.

A whole-slot unary fixed-cardinality remask sampler uses the ten-round cosine counts, with a 0.1 uniform / 0.9 learned mixture after warm start. Remasking hides the whole provisional hard tuple while retaining its soft candidates. No slot retires early.

### Supplied spans

Provided-entity evaluation uses the same slots and ten-round rollout. Exact supplied spans constrain each positive endpoint jointly through a sparse span factor inside the same circuit, before normalization, sampling and event likelihood. Independent endpoint masks or post-hoc discard are not equivalent. EMPTY remains unconstrained on endpoints; an empty supplied inventory admits only EMPTY. No entity-pair expansion is performed.

### Terminal output

Only the final joint assignment determines output. Exact triplets are deduplicated first. The endpoint mention inventory is then derived from surviving grounded facts, without an entity-count cap. Tiled SameEntity and Duplicate scoring can group endpoint aliases and choose equivalent representatives; it cannot rewrite a fact's selected exact spans or invent another relation query. Isolated entities are not emitted by this head.

Public evidence is tuple-conditioned. Raw complete-event probability is a model score, not calibrated correctness. Mandatory ontology projection and visible hard-repair reports remain supported.

## Training

The production objective establishes one detached complete-event Hungarian match on the first round and retains it through the episode. All ten rounds train full-domain gold-event likelihood under the model's own previous feedback. Raw alias alternatives are coherent unions, with duplicate raw events removed. Unknown source annotations remain unconstrained; only source-known negatives supervise unmatched EMPTY slots. Capacity overflow is an error, not a reason to remove positives from a denominator.

Additional source-known losses cover full-source spans/tuple scores, evidence, terminal aliases/duplicates and learned remasking. Remask rank labels come only from actually evaluated equal-work branches with shared indexed random identities. Training initially freezes the encoder and uses uniform corruption; native validation does not train the selector.

Detached recurrence allows round-local backward and one optimizer update per logical batch. With an unfrozen encoder, per-round source-output adjoints are accumulated and backpropagated through the encoder once. CPU tests contain the retained-all-round comparison; production GPU memory and latency must be measured separately.

## Commands

```sh
cargo run --release --bin prod_train -- --prepare-data OPTIONS.json
cargo run --release --bin prod_train -- --config OPTIONS.json
cargo run --release --bin extract -- --bundle runs/triplet/latest --schema redfm --input document.txt --report report.json
cargo run --release --bin extract -- --bundle runs/triplet/latest --schema redfm --entities mentions.json --input document.txt
```

`mentions.json` contains exact document-local raw byte intervals:

```json
{"entities":[{"id":"e1","mentions":[{"start_byte":0,"end_byte":5}]}]}
```

An explicit schema is required unless the bundle records a default. Extraction can read UTF-8 from stdin. Public source strings are slices of the original bytes; nothing is generated from the tokenizer vocabulary.

### Checkpoint boundary

Native bundles use a new whole-triplet identity and reject historical heads. A one-time explicit v10 import checks every tensor name, shape and dtype, preserving encoder/source-head weights and the exact transferred parameter optimizer state. A checksummed `tensor_transfer.json` lists reused, new and dropped tensors and clocks. New residual outputs start at zero; fixed distinct non-centred document codes allow coupling gradients to distinguish Z branches. Import starts a separate experiment, not a transparent historical-head resume.

```sh
cargo run --release --bin import_triplet -- --source IMMUTABLE_V10_BUNDLE --config OPTIONS.json
```

The immutable pre-cutover model and frozen measurements remain in jj history. The approved design records the original source commit, frozen checkpoint hashes and measurement report identities. There is no dormant historical model switch in the current tree.

## Verification and GPU discipline

Targeted CPU gates cover feedback/evidence math, UTF-8 grounding, SLERP edge cases and gradients, matching, Q256 remask cardinality, circuit FP64 parity, exact raw-event unions, supplied inventories, migration manifests, terminal projection, gradient lifetime and a tiny update/extraction episode. The learned-use gate freezes neural features and perturbs only another slot's circuit evidence, measuring relation TV/KL and root-posterior changes against zero-coupling ablation.

GPU measurements are separate acceptance gates, not implied by CPU correctness. The DGX GPU may be used only in an explicitly released window; never run beside live training. Local display-GPU fixtures must remain small and serialized with `flock /tmp/delta-block-lm-gpu.lock`. Required production-shape probes are B4/T512/Q256/K64/k8/M16/Z16/ten rounds, cold and warm inference and training, live/backing/reserved memory, longer buckets and 2Q-endpoint terminal stress cases. The hard allocator/reserve limits are 80,000,000,000 and 27,000,000,000 bytes.

No numerical extraction-quality improvement or GPU memory/latency claim follows from the architecture change alone. The frozen continuation reports in `docs/benchmarks/triplet_*.json` describe the historical head, not the replacement.

## Source and encoder references

- [Relation data](docs/relations_data.md), [source provenance](docs/data_sources.md), [manifest](docs/data_manifest.md)
- [Tokenizer corpus](docs/tokenizer_corpus.md)
- [Kron-HOLA](docs/references/kron_hola.md), [Lngram](docs/references/lngram.md), [local attention](docs/references/local_attention.md), [relay attention](docs/references/relay_attention.md), [OHC](docs/references/ohc.md), [wavelet](docs/references/wavelet.md)
