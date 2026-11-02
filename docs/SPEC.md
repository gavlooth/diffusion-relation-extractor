# Current production specification

The one current extraction model is whole-triplet diffusion with the retained source encoder. The architecture and all acceptance gates are specified in [triplet_diffusion_design.md](triplet_diffusion_design.md). Historical source/measurements named there are provenance, not executable model options.

## Implementation map

- `src/model.rs`: source encoder, all-source prior/span encoder, TripletDenoiser and terminal SameEntity/Duplicate modules.
- `crates/dre-relations/src/triplet.rs`: raw tuple identity, matching, source-known supervision and logical random identities.
- `crates/dre-relations/src/span_prior.rs`: retained H2 source transform and full-source token priors, with no decoder/admission policy; reused span representations for tuple input.
- `crates/dre-relations/src/triplet_head.rs`, `gpu_pool.rs`, `gpu_byte_evidence.rs`, `gpu_scorer_replay.rs`: GPU retained complete-tuple pools, all-round shared-MLP rescoring, read-only current raw-event logP feature, complete-tuple soft recurrence, GPU marginal/byte evidence and exact tiled GPU scorer replay/VJP.
- `crates/dre-relations/src/joint_circuit.rs`: the single weighted five-field Codpula, shared document Z16, exact event partitions/batched draws and exact supplied-span union observations.
- `src/train/production_triplet.rs`: first-round matching, source-known alias unions, all-round own-evidence losses, partial-negative complements and round-local backward.
- `src/extract.rs` and `src/extract/terminal.rs`: encode once, ten tuple rounds, final grounded triplets deriving entities, aliases and deduplication.
- `src/train/triplet_import.rs`, `gpu_pool_conversion.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`: explicit historical tensor transfer, v2 scorer-to-GPU-pool zero-row shape migration and strict native save/resume.

Native identity, objective, schema, tensor shapes and random identity are checked at load. Historical bundles are import-only. There is no dormant old extraction switch.

Remasking, top-eight feedback, epsilon-floor evidence, SLERP, exhaustive raw-tuple search and single chosen-tuple feedback are removed, not optional policies. The self-only graph does not communicate between slots; document-root circuit coupling does. Each round samples sixteen complete positive-conditioned proposals through a shared document-root draw, retains distinct valid tuples on GPU (EMPTY once, at most161 per owner), rescores the entire pool, and mixes complete tuple embeddings with masked softmax weights. No per-round candidate/marginal/feedback download, per-round argmax or independent-field synthetic tuple is used.

The shared tuple MLP receives the current own-circuit complete raw-event log probability summed across equivalent encodings, local states and roots, not a proposal-path probability. The explicit migration appends a zero `[1,H]` row to `tuple_input.weight` and existing Adam moments under the same ParamID; old rows/bias, all other tensor payloads, optimizer clocks, RNG/loader/schedule and freeze setting survive. Native loading rejects old policy/shape identities; no implicit initialization occurs.

The logP feature is read-only: detach the probability-evaluation branch before the GPU raw-event evaluator, not merely its output afterward. Current event values remain unchanged; no gradient or duplicate raw-message tape flows through that feature branch. The MLP's feature projection remains learnable, full likelihood still trains the circuit/encoder, and ordinary MLP source-feature gradients remain attached. No additional policy/shape migration is required.

The GPU pool scorer sort/groups canonical `(source row, token start, token end)` spans across all owners/roles in the current round, including a zero sentinel. Ordinary native autodiff computes span encoding and the first3H source-dependent `span_input` contributions plus bias once per unique span; each record adds its eight raw-geometry contributions before SiLU, preserving raw-alias distinctions. One unique-count scalar is read back solely for CUDA allocation sizing, never candidate/span/score records. Outer scoring and tuple-only inner replay share `MAX_REPLAY_ROWS=8192` as a transient record limit. Native-GPU blocks/analytic VJPs scatter `dCachedBase`, then invoke native span-cache backward once; there is no manual per-record span-network VJP, nested autodiff or cross-round attached-cache reuse. Unique-cache/native-backward state, metadata/source/parameter banks and block work remain costs, not measured savings. Gold scoring retains its native unique-span path, learned source/MLP/encoder gradients remain supported, and logP stays read-only. Q/pool support, weights, shapes, IDs, policy and migration do not change; native memory/update proof remains parent verification.

Mask-strength and feedback-context metadata use the mean of the existing nine circuit field-marginal maxima as a certainty summary, not direct MLP confidence or joint-event probability. The MLP weights complete-tuple feedback/final selection and consumes own-circuit logP. Strength networks remain contextual through hidden state, which may contain previous MLP-weighted tuple feedback; only the additional direct MLP-confidence metadata path is absent. Metadata tensor shapes and the explicit one-row logP migration remain unchanged.

## Retained source encoder

Tokenizer, embedding, backbone schedule, early/final document-local reads and parameter tensors are retained. Every local source-attention path, including hybrid relay-local attention and the H2 span prior, uses `dre_attention::LOCAL_ATTENTION_RADIUS=24`, not a configurable radius: each source query sees at most49 own-document source keys, plus all16 own-document relays at hybrid stages in one softmax. Exact per-query distance and document masks apply in forward and Q/K/V backward, including tile32 halos; physical padding has zero outputs/gradients even when its stored values are nonfinite.

Source/relay projections, eight heads of width64, rotary4096 and mixed-precision boundaries are unchanged. Radius24 deliberately changes pretrained encoder/prior outputs relative to radius128; fixed-source head arithmetic checks do not establish full-model output parity. Legacy radius128 checkpoints must undergo explicit native metadata conversion into preserved copies, with weights, optimizer, RNG, loader and schedule state unchanged. Combined decoder-plus-radius rescoring must be identified as such. No quality, latency or memory gain is asserted without new measurements.

Component descriptions remain in `references/{tokenizer,ohc,local_attention,relay_attention,lngram,kron_hola,wavelet}.md`; historical radius128 measurements are provenance, not current runtime alternatives.

## Public behavior

Source bytes and IDs are immutable. Every emitted endpoint/evidence interval slices the original UTF-8 document. EMPTY means NO_RELATION with all endpoints marginalized. Supplied spans are hard observations inside the same normalized circuit. Unknown annotations do not become negative labels. Capacity follows source length, never gold or an entity count.

Only final triplet endpoints produce entities; isolated entities are not emitted. Alias grouping cannot change a relation's selected grounding. Raw event probability is a model score, not calibrated correctness. Mandatory ontology repair is reported.

## Verification and measurements

This cutover's parent-run admission is one serialized CUDA build batch, five ignored tiny real-CUDA support/boundary/pool/scorer-replay/gradient/ten-round training+extraction tests, and one actual saved update preserving the inherited joint `freeze_encoder=false` continuation. No CPU mock, full suite or54-document rescore is required. No prepared check is reported as executed. CUDA correctness, quality, latency and peak memory are separate claims; earlier `benchmarks/triplet_*.json` results describe only their historical weights/policies.
