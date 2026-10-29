# diffusion-relation-extractor

Source-grounded multilingual whole-triplet diffusion in Rust/Burn. The implementation contract is
[`docs/triplet_diffusion_design.md`](docs/triplet_diffusion_design.md). The encoder is retained; the production
extraction head predicts complete subject-span/relation/object-span tuples or EMPTY for ten rounds.

## Current workflow

- `cargo run --release --bin prod_train -- --prepare-data OPTIONS.json` inventories prepared native data without
  initializing a model or GPU.
- `cargo run --release --bin prod_train -- --config OPTIONS.json` trains on prepared native sources and resumes
  `output/latest` automatically. CUDA builds explicitly select `--features cuda`; do not run GPU workloads
  alongside the live training service. A fresh experiment uses a separate output directory.
- `cargo run --release --bin extract -- --bundle BUNDLE --schema SCHEMA --input TEXT` runs the current triplet
  extractor. Supplied entities constrain endpoint source spans; they do not create an entity-bank/pair phase.
- `cargo run --release --bin param_count` reports the current model's parameter inventory.

The former synthetic `--bin train --phase 1|2` workflow and its baseline head are removed. Historical workflows
and implementations remain available in version history, not as alternative production branches. Old bundles
are not native triplet checkpoints; use the explicit v10 tensor migration path rather than ordinary resume.

## Training contract

A logical batch has one optimizer update. Each document uses
`next_power_of_two(max(256, ceil(tokens / 2)))` latent slots, independent of its labels. Matching uses detached
complete raw-event likelihood (including byte offsets) from round one and remains fixed throughout the episode.
Multiple relation labels on one ordered entity pair consume different slots. Gold-capacity overflow and gold
spans without exact source representations are errors, never silently omitted positives.

Every round supervises the full weighted shared-root document circuit, including coherent alias unions and
conditional UTF-8 byte probabilities. Gold likelihood is not restricted to sampled feedback candidates. The
model feeds back its own detached complete-tuple draws; gold never enters recurrent state, remask selection,
retained candidates or neural features. EMPTY constrains only the relation to NO_RELATION. Unmatched slots are
EMPTY targets for an exhaustive inventory or a source-rated incorrect sampled spare tuple; partial-source
unrated/ambiguous pairs remain marginalized. Negative masks affect loss only, never recurrent input.

Round losses have fixed weight `1/10`. Joint document NLL is normalized by source-known targets and known
documents, not surviving predictions. All-source token coverage, full-event positive-versus-EMPTY ranking,
tuple-conditioned evidence, source-known final endpoint linking/duplicate losses and evaluated equal-work
remask-energy ranking use the configured auxiliary weights. Remask labels compare actually evaluated,
equal-cardinality one-call branches; no gradient is claimed through discrete mask sampling.

The encoder runs once and starts frozen. The retained H2 source transforms and strength-weighted all-source
span priors also run once, without decoding or admission. Each head round consumes detached prior/source
leaves, rebuilds its attached projections and backpropagates immediately. Prior-output and H2-source
adjoints accumulate into one prior backward; prior parameters therefore train even with a frozen encoder.
If explicitly unfrozen after acceptance gates, all encoder-output adjoints (including the prior path) feed
one final encoder surrogate backward. Only the encoder/source-prior graphs survive across rounds; no
round-head graph or attached recurrent feedback does.

## Production options and checkpoints

`ProductionOptions` in `src/train/production_loop.rs` is the JSON schema (`deny_unknown_fields`). It declares
input/output paths, finite steps or indefinite training, source-token budget, logical document/token batching,
physical token/slot budgets, optional physical document cap, precision, optimizer rate/warmup, encoder freezing,
uniform-remask warm start, validation cadence, checkpoints and memory reserve. There is no phase-1 objective,
mention-bank curriculum, fixed-pair extraction objective or learned early termination.

Native bundles contain model/config/tokenizer checksums, AdamW state and version-1 triplet resume state.
Latest/best replacement is atomic. A migrated experiment additionally stores the immutable tensor transfer
manifest as checksummed `tensor_transfer.json`; native resume preserves it and all per-parameter optimizer
clocks. A native resume requires the same recorded experiment options. Validation selects best only through
current proposed-triplet extraction; checked diagnostic labels never select a checkpoint.

Allocation recovery keeps logical document identity while reducing physical grouping. The production launcher
retains its fresh-process CUDA-failure supervisor and shutdown forwarding. Numeric retry, when explicitly
enabled, recomputes the same logical batch without an optimizer step on the failed attempt.

No trained triplet quality, GPU latency, or training-memory improvement is asserted by this source change.
The frozen old-head measurements and the distinction between measured facts and planning assumptions are
recorded in the design document. GPU acceptance and learned shared-root/remask-use gates require a separately
admitted measurement window.
