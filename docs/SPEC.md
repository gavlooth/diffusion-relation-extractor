# Current production specification

The one current extraction model is whole-triplet diffusion with the retained source encoder. The architecture and all acceptance gates are specified in [triplet_diffusion_design.md](triplet_diffusion_design.md). Historical source/measurements named there are provenance, not executable model options.

## Implementation map

- `src/model.rs`: source encoder, all-source prior/span encoder, TripletDenoiser and terminal SameEntity/Duplicate modules.
- `crates/dre-relations/src/triplet.rs`: raw tuple identity, matching, source-known supervision and logical random identities.
- `crates/dre-relations/src/span_prior.rs`: retained H2 source transform and full-source token priors, with no decoder/admission policy; reused span representations for tuple input.
- `crates/dre-relations/src/triplet_head.rs`, `gpu_pool.rs`, `gpu_byte_evidence.rs`, `gpu_scorer_replay.rs`: GPU retained complete-tuple pools, final-only shared-MLP scoring, read-only final own-circuit logP feature, signed field-evidence recurrence and exact tiled GPU scorer replay/VJP.
- `crates/dre-relations/src/joint_circuit.rs`: the single weighted five-field Codpula, shared document Z16, exact event partitions/batched draws and exact supplied-span union observations.
- `src/train/production_triplet.rs`: circuit-only first assignment fixed for all-round circuit/evidence/auxiliary supervision; separate final scorer assignment and own-EMPTY-relative scorer loss; source-known alias unions, partial-negative complements and round-local backward.
- `src/extract.rs` and `src/extract/terminal.rs`: encode once, ten tuple rounds, final grounded triplets deriving entities, aliases and deduplication.
- `src/train/triplet_import.rs`, `gpu_pool_conversion.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`: explicit historical tensor transfer, GPU-pool v3 to final-only scorer migration with obsolete parameter/Adam removal and contextual-gate slicing, and strict native save/resume.

Native identity, objective, schema, tensor shapes and random identity are checked at load. Historical bundles are import-only. There is no dormant old extraction switch.

Remasking, top-eight feedback, epsilon-floor evidence, SLERP, exhaustive raw-tuple search and MLP-weighted tuple recurrence are removed, not optional policies. The self-only graph does not communicate between slots; document-root circuit coupling does. Each round samples sixteen complete positive-conditioned proposals through a shared document-root draw and retains distinct valid tuples on GPU (EMPTY once, at most161 per owner). Only round ten evaluates retained-history raw-event logP and scores the complete pool. No per-round candidate/marginal/feedback download, per-round argmax, proposal pruning or independent-field synthetic tuple is used.

The final tuple MLP receives the current own-circuit complete raw-event log probability summed across equivalent encodings, local states and roots, not a proposal-path probability. The explicit migration removes `tuple_output` and `chosen_gate` model/Adam entries and slices `feedback_context_output` to nine columns/biases/moments under the same ParamIDs/clocks. Trained `[5H+9,H]` tuple-input values, all retained tensor values, optimizer clocks, RNG/loader/schedule and freeze setting survive. Native loading rejects old policy/shape identities; no CPU model initialization or implicit tensor repair occurs.

The logP feature remains read-only: detach the probability-evaluation branch before the GPU raw-event evaluator, not merely its output afterward. No gradient or duplicate raw-message tape flows through that feature branch. The MLP's feature projection remains learnable, all-round likelihood still trains the circuit/encoder, and final MLP source-feature gradients remain attached.

At final scoring, GPU span grouping deduplicates canonical `(source row, token start, token end)` spans across owners/roles, including a zero sentinel. Native autodiff computes span encoding/source projection once per unique span; each record adds raw geometry before SiLU. One unique-count scalar may size CUDA allocations, never candidate/span/score records. Outer scoring and tuple-only replay share `MAX_REPLAY_ROWS=8192`, scatter cached-base adjoints on GPU and invoke native span-cache backward once. Gold scoring retains native unique-span deduplication with the same weights/math. No nested autodiff or per-record span-network VJP is used. Learned source/MLP/encoder gradients remain attached and logP read-only; retained caches/banks/transient work remain unmeasured costs.

Mask-strength and feedback-context metadata use the mean of the existing nine circuit field-marginal maxima as certainty, not MLP confidence or joint-event probability. Signed evidence strengths and contextual field gates remain trainable. Recurrence uses circuit-derived detached probabilities/byte evidence and hidden state only; no prior MLP score or tuple mixture enters hidden state. Scheduled gold-relation conditioning stays in the supervised fork; proposals, recurrence, final logP and scorer matching use the own circuit. Circuit assignment remains fixed, avoiding conflicts between old conditioned owners and final scorer rematching. Final scorer loss averages gold/known-false groups against each owner's EMPTY once per logical document, without the all-round1/10 coefficient; intermediate scorer-loss metrics are zero and unknown annotations remain masked.

## Retained source encoder

Tokenizer, embedding, backbone schedule, early/final document-local reads and parameter tensors are retained. Every local source-attention path, including hybrid relay-local attention and the H2 span prior, uses `dre_attention::LOCAL_ATTENTION_RADIUS=24`, not a configurable radius: each source query sees at most49 own-document source keys, plus all16 own-document relays at hybrid stages in one softmax. Exact per-query distance and document masks apply in forward and Q/K/V backward, including tile32 halos; physical padding has zero outputs/gradients even when its stored values are nonfinite.

Source/relay projections, eight heads of width64, rotary4096 and mixed-precision boundaries are unchanged. Radius24 deliberately changes pretrained encoder/prior outputs relative to radius128; fixed-source head arithmetic checks do not establish full-model output parity. Legacy radius128 checkpoints must undergo explicit native metadata conversion into preserved copies, with weights, optimizer, RNG, loader and schedule state unchanged. Combined decoder-plus-radius rescoring must be identified as such. No quality, latency or memory gain is asserted without new measurements.

Component descriptions remain in `references/{tokenizer,ohc,local_attention,relay_attention,lngram,kron_hola,wavelet}.md`; historical radius128 measurements are provenance, not current runtime alternatives.

## Public behavior

Source bytes and IDs are immutable. Every emitted endpoint/evidence interval slices the original UTF-8 document. EMPTY means NO_RELATION with all endpoints marginalized. Supplied spans are hard observations inside the same normalized circuit. Unknown annotations do not become negative labels. Capacity follows source length, never gold or an entity count.

Only final triplet endpoints produce entities; isolated entities are not emitted. Alias grouping cannot change a relation's selected grounding. Raw event probability is a model score, not calibrated correctness. Mandatory ontology repair is reported.

## Verification and measurements

This cutover's parent-run admission is one serialized CUDA build batch, five ignored tiny real-CUDA support/boundary/pool/scorer-replay/gradient/ten-round training+extraction tests, and one actual saved update preserving the inherited joint `freeze_encoder=false` continuation. No CPU mock, full suite or54-document rescore is required. No prepared check is reported as executed. CUDA correctness, quality, latency and peak memory are separate claims; earlier `benchmarks/triplet_*.json` results describe only their historical weights/policies.
