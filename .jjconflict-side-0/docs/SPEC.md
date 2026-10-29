# Current production specification

The production model is **whole-triplet diffusion**, with the unchanged source encoder and one weighted Codpula extended by a shared document root. The authoritative architecture and acceptance contract is [triplet_diffusion_design.md](triplet_diffusion_design.md). Historical source and measurements named there are provenance, not alternative executable models.

## Current implementation map

- `src/model.rs`: source encoder, TripletDenoiser, terminal SameEntity and Duplicate modules.
- `crates/dre-relations/src/triplet.rs`: exact raw identities, detached latest feedback, positive evidence reference, Hungarian matching, unary fixed-cardinality corruption and indexed random identities.
- `crates/dre-relations/src/triplet_head.rs`: full-source neural scores, tiled nonlinear tuple input, confidence/SLERP, exact conditional UTF-8 bytes, ten-round feedback and tuple-conditioned public evidence.
- `crates/dre-relations/src/joint_circuit.rs`: the single weighted five-field circuit, shared document Z16, document event partitions and exact batched joint draws; exact supplied-span union factors are evaluation observations.
- `src/train/production_triplet.rs`: fixed initial matching, source-known alias-union targets, all-round own-feedback event supervision, evaluated remask forks and bounded backward lifetime.
- `src/extract.rs` and `src/extract/terminal.rs`: one source encoding and ten tuple rounds; final triplets derive grounded entities, aliases and deterministic exact deduplication.
- `src/train/triplet_import.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`: explicit historical tensor transfer and native current save/resume.

The native model identity, objective, schema, tensor shapes and RNG policy are checked at bundle load. A historical bundle is import-only. There is no hidden legacy extraction switch.

## Encoder

The tokenizer, embedding, backbone, early/final source reads and document separation are retained. Component descriptions remain in `references/{tokenizer,ohc,local_attention,relay_attention,lngram,kron_hola,wavelet}.md`. Exact tensor/source parity, not an informal architectural similarity, is required at migration.

## Public behavior

Source bytes and token IDs are immutable. Every emitted subject, object and evidence interval must slice the original UTF-8 document. Positive tuple endpoints are complete raw spans; EMPTY means relation NO_RELATION with all endpoints marginalized. Supplied entity spans are hard observations in the same circuit before sampling and likelihood. Unknown annotations are not negatives. Output capacity follows source length, never gold or a supplied entity count.

The head does not output isolated entities. Learned alias grouping cannot change a relation's selected grounding. Exact tuple score is an event probability, not calibrated correctness. Mandatory ontology repair is reported explicitly.

## Acceptance and measurements

All eleven gates in the approved design remain required. Targeted CPU correctness is not a measurement of trained quality, production GPU latency or peak memory. Local display-GPU checks use only small serialized fixtures; DGX work requires an exclusive window. Historical forced-continuation reports retained under `benchmarks/triplet_*.json` describe the old frozen weights only.
