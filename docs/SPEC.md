# Current production specification

The one current extraction model is whole-triplet diffusion with the retained source encoder. The architecture and all acceptance gates are specified in [triplet_diffusion_design.md](triplet_diffusion_design.md). Historical source/measurements named there are provenance, not executable model options.

## Implementation map

- `src/model.rs`: source encoder, all-source prior/span encoder, TripletDenoiser and terminal SameEntity/Duplicate modules.
- `crates/dre-relations/src/triplet.rs`: raw centers/repeats, continuous-evidence state, matching and logical random identities.
- `crates/dre-relations/src/span_prior.rs`: retained H2 source transform and full-source token priors, with no decoder/admission policy; reused span representations for tuple input.
- `crates/dre-relations/src/triplet_head.rs`: full-source relation/token/byte scoring, exact previous weighted marginal inputs, zero-gated chosen-tuple residual, learned caps/levels, ten rounds and tuple-conditioned public evidence.
- `crates/dre-relations/src/joint_circuit.rs`: the single weighted five-field Codpula, shared document Z16, exact event partitions/batched draws and exact supplied-span union observations.
- `src/train/production_triplet.rs`: first-round matching, source-known alias unions, all-round own-evidence losses, partial-negative complements and round-local backward.
- `src/extract.rs` and `src/extract/terminal.rs`: encode once, ten tuple rounds, final grounded triplets deriving entities, aliases and deduplication.
- `src/train/triplet_import.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`: explicit historical tensor transfer and current native save/resume.

Native identity, objective, schema, tensor shapes and random identity are checked at load. Historical bundles are import-only. There is no dormant old extraction switch.

Remasking, top-eight feedback, epsilon-floor evidence and SLERP are removed,
not optional policies. The self-only slot graph does not communicate between
slots; document-root circuit coupling does. Each slot selects its first valid
M16 draw in stratum order, not best-of-M. Learned/fixed constants and required
checks are listed in the design.

## Retained source encoder

Tokenizer, embedding, backbone schedule, early/final document-local reads and parameter tensors are retained. Every local source-attention path, including hybrid relay-local attention and the H2 span prior, uses `dre_attention::LOCAL_ATTENTION_RADIUS=24`, not a configurable radius: each source query sees at most49 own-document source keys, plus all16 own-document relays at hybrid stages in one softmax. Exact per-query distance and document masks apply in forward and Q/K/V backward, including tile32 halos; physical padding has zero outputs/gradients even when its stored values are nonfinite.

Source/relay projections, eight heads of width64, rotary4096 and mixed-precision boundaries are unchanged. Radius24 deliberately changes pretrained encoder/prior outputs relative to radius128; fixed-source head arithmetic checks do not establish full-model output parity. Legacy radius128 checkpoints must undergo explicit native metadata conversion into preserved copies, with weights, optimizer, RNG, loader and schedule state unchanged. Combined decoder-plus-radius rescoring must be identified as such. No quality, latency or memory gain is asserted without new measurements.

Component descriptions remain in `references/{tokenizer,ohc,local_attention,relay_attention,lngram,kron_hola,wavelet}.md`; historical radius128 measurements are provenance, not current runtime alternatives.

## Public behavior

Source bytes and IDs are immutable. Every emitted endpoint/evidence interval slices the original UTF-8 document. EMPTY means NO_RELATION with all endpoints marginalized. Supplied spans are hard observations inside the same normalized circuit. Unknown annotations do not become negative labels. Capacity follows source length, never gold or an entity count.

Only final triplet endpoints produce entities; isolated entities are not emitted. Alias grouping cannot change a relation's selected grounding. Raw event probability is a model score, not calibrated correctness. Mandatory ontology repair is reported.

## Verification and measurements

All eleven approved gates remain required. Targeted CPU correctness is not a measurement of trained quality, production GPU latency or peak memory. Local display-GPU fixtures must be small and serialized. DGX work requires an exclusive window. Frozen continuation reports retained under `benchmarks/triplet_*.json` describe historical weights only.
