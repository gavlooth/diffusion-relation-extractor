# One denoiser call through head norm

`dre/head/denoiser.py` implements the shared core, not the pointer scores or circuit.
It reads five annotation fields, reads the source twice, mixes slots twice, and returns normalized slot vectors.

## Inputs and outputs

`B` is physical rows, `Q` physical slots, `T` row token positions, `H` head width, `C` byte classes, and `D` documents.
A document can share a row with other documents. Slot document IDs are **row-local**; `SlotLayout.document_index` is the separate batch-global index.

1. Construct `SlotLayout.from_rows(rows, batch_layout)`. Each row contains `(document, logical_slot_id)` pairs. Padding slots are separate from logical IDs; changing physical placement does not change the position embedding.
2. Construct `SourceSupport.from_layout(batch_layout, token_offsets, byte_classes, valid_offsets=...)` once. Covers and legal offsets are row-shaped; use UTF-8 character boundaries, not all interior bytes. Canonical endpoints are sorted unique raw boundaries, then NONE at `boundary_counts[d]`, then inactive at `boundary_counts[d] + 1`.
3. Cache `banks = model.prepare(h_early, h_final, relays_final, batch_layout)`. Both token banks are already projected to head width `[B,T,H]`; relay streams are `[D,relay_positions,relay_streams,encoder_width]`. This cache has no slot-count-dependent masks, so it survives slot births and remapping.
4. Call `model(state, slots, banks, support, relations, source_values, offset_features, pointer_masks, no_relation)`. Source values are `[B,T+1,H]`, with NONE at `T`; relations `[R,H]`, byte offsets `[C,H]`, pointer mask embeddings `[4,H]`.

`FieldState.values` is `[B,Q,5]`: relation, subject start/end, object start/end. Hidden is `-1`; endpoints otherwise use canonical IDs. `supplied` marks fixed user constraints, not predictions. Exact currently revealed values and supplied values share the embedding path. Extraction must keep unsupplied predictions revisable through its state updates.

`state.soft` is optional `SoftMask` feedback. `SoftMask.from_marginals` accepts relation log laws `[B,Q,R]`, endpoint alias log laws `[B,Q,4,T+1,C]` (or without the NONE token), and full canonical log laws `[B,Q,4,M]`, including inactive. It detaches previous-call feedback, computes entropy and token/byte interaction moments, and normalizes positive canonical evidence. `present` is `[B,Q,5]`, independently per field; new fields have no feedback.

`DenoiserCall.slot_vectors` is `[B,Q,H]`, zero at padding. The call also returns the field input, query, both text reads and slot mixers for inspection. Pointer scoring consumes `start_embeddings`, `start_revealed`, and `start_token_revealed` (subject and object start, in that order). Decision networks consume `slot_vectors` together with their own document/state inputs; this core makes no extraction decisions.

Training calls the same interface. Rebuild source banks for each differentiable forward graph; an extraction cache may be reused across calls under `no_grad`. Empty slot sets are accepted. Width, head count, head dimension, graph width, relay width and stream count are constructor arguments.

## Soft evidence into the circuit

Call `model.evidence_factors(state, call, relation_legal, endpoint_legal, no_relation)`.
Legal masks are `[B,Q,R]` and `[B,Q,4,M]`; endpoint legality includes positive NONE but excludes inactive and padding.
The results are relation factors `[B,Q,R]` and canonical endpoint factors `[4,B,Q,M]`, or `(None,None)` without feedback.
Pass them as `HeadOutputs.relation_soft` and `HeadOutputs.canonical`. Pass `support.boundary_alias(width)` as the circuit's document-local `[D,width,C]` map, where `width = longest_document_tokens + 1`. NONE is the last token coordinate, byte zero. `support.byte_outside(batch_layout)` gives the row-shaped byte legality mask.

For visibility `lambda` and learned positive multiplier `kappa = softplus(raw)`, let `alpha = lambda * kappa`.
The relation's positive identities use `alpha * log(m_r) - c`, where `c` is the change in log partition of the conditional positive law under multiplication by `1 + alpha`. EMPTY receives just `alpha * log(m_EMPTY)`.
Each endpoint uses the same partition-change subtraction on its positive canonical law. This prevents four extra presence penalties.

Legal exact zeros get `min_finite_log_mass - log(2)` so they remain revisable. Illegal values, absent feedback and revealed fields get zero factors. Invalid legal laws remain nonfinite rather than silently becoming neutral evidence.

## What is inherited rather than changed

- S1 defines soft token embeddings. Five fields, source pointers, NONE/inactive, a three-layer field MLP, source/offset interaction moments, logical-slot positions and document contrast are task/architectural adaptations, kept from the trained model.
- The entropy-dependent strength is S1 Eq. (3). The positive evidence multiplier, finite floor, presence correction and factors applied **after** S2 Eq. (10)'s leaf normalization are existing extra adaptations (H146/H156 and R15), not the paper's locally normalized leaf alone.
- Rust excludes NONE from **soft** byte moments but includes byte-offset zero for **exact revealed** NONE. Consequently hard NONE and degenerate soft NONE have different byte embeddings. This disagrees with a literal single-embedding expectation in S1/D3; it is preserved for the trained warm start, not silently repaired.
- Rust's modules called sparse/global attention are ordinary document-masked cross-attention here. Both document-local slot attention mixers and their gated feedforward updates remain. There is no neighbor truncation.
- The slot Grassmann layer is deliberately absent. The recorded reference has its output weights zero. No other trained core formula is intentionally changed; float64 is retained for gradient checks instead of Rust's unconditional float32 casts.

`python -m dre.testing.head_report` prints each part on its recorded inputs and the chain from the call inputs, for calls 0, 12 and 25. The dump lacks unprojected early source and relay streams, so those projections cannot be replayed independently; their parameters still load with shape checks. It also lacks separate supplied flags and relation-domain masks: the reporter reads those input quantities from the recorded field input and masked relation potential.

`python -m dre.testing.head_timing` measures source preparation and one core forward/backward on growing shapes. It does not time the encoder, pointer heads, circuit, optimizer or extraction loop.
