# Current production specification

The one current extraction model is whole-triplet diffusion with the retained source encoder. The architecture and all acceptance gates are specified in [triplet_diffusion_design.md](triplet_diffusion_design.md). Historical source/measurements named there are provenance, not executable model options.

## Implementation map

- `src/model.rs`: source encoder, all-source prior/span encoder, TripletDenoiser and terminal SameEntity/Duplicate modules.
- `crates/dre-relations/src/triplet.rs`: raw identities, detached latest feedback, positive evidence reference, matching, unary remasking and logical random identities.
- `crates/dre-relations/src/span_prior.rs`: retained H2 source transform and full-source token priors, with no decoder/admission policy; reused span representations for tuple input.
- `crates/dre-relations/src/triplet_head.rs`: full-source relation/token/byte scoring, tiled nonlinear tuple input, confidence/SLERP, current soft evidence, ten actual rounds and tuple-conditioned public evidence.
- `crates/dre-relations/src/joint_circuit.rs`: the single weighted five-field Codpula, shared document Z16, exact event partitions/batched draws and exact supplied-span union observations.
- `src/train/production_triplet.rs`: fixed first-round matching, source-known alias unions, all-round own-feedback losses, evaluated equal-work remask forks and bounded backward.
- `src/extract.rs` and `src/extract/terminal.rs`: encode once, ten tuple rounds, final grounded triplets deriving entities, aliases and deduplication.
- `src/train/triplet_import.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`: explicit historical tensor transfer and current native save/resume.

Native identity, objective, schema, tensor shapes and random identity are checked at load. Historical bundles are import-only. There is no dormant old extraction switch.

## Retained source encoder

Tokenizer, embedding, backbone and early/final document-local reads are retained. Component descriptions remain in `references/{tokenizer,ohc,local_attention,relay_attention,lngram,kron_hola,wavelet}.md`. Exact tensor and fixed-source output parity, not architectural resemblance, is required at migration.

## Public behavior

Source bytes and IDs are immutable. Every emitted endpoint/evidence interval slices the original UTF-8 document. EMPTY means NO_RELATION with all endpoints marginalized. Supplied spans are hard observations inside the same normalized circuit. Unknown annotations do not become negative labels. Capacity follows source length, never gold or an entity count.

Only final triplet endpoints produce entities; isolated entities are not emitted. Alias grouping cannot change a relation's selected grounding. Raw event probability is a model score, not calibrated correctness. Mandatory ontology repair is reported.

## Verification and measurements

All eleven approved gates remain required. Targeted CPU correctness is not a measurement of trained quality, production GPU latency or peak memory. Local display-GPU fixtures must be small and serialized. DGX work requires an exclusive window. Frozen continuation reports retained under `benchmarks/triplet_*.json` describe historical weights only.
