# One denoiser call through head norm

[`dre/head/denoiser.py`](../../dre/head/denoiser.py) implements the shared core, not the pointer scores or circuit.
It reads five annotation fields, reads source tokens twice, mixes slots twice, and returns normalized slot vectors. Both text reads use source tokens only; there are no relay inputs.

## Inputs and outputs

`B` is physical rows, `Q` physical slots, `T` row token positions, `H` head width, `C` byte classes, and `D` documents.
A document can share a row with other documents. Slot document IDs are **row-local**; `SlotLayout.document_index` is the separate batch-global index.

1. Construct `SlotLayout.from_rows(rows, batch_layout)`. Each row contains `(document, logical_slot_id)` pairs. Padding slots are separate from logical IDs; changing physical placement does not change the position embedding.
2. Construct `SourceSupport.from_layout(batch_layout, token_offsets, byte_classes, valid_offsets=...)` once. Covers and legal offsets are row-shaped; use UTF-8 character boundaries, not all interior bytes. Canonical endpoints are sorted unique raw boundaries, then NONE at `boundary_counts[d]`, then inactive at `boundary_counts[d] + 1`.
3. Cache `banks = denoiser.prepare(h_early, h_final, batch_layout)`. Both source banks are already projected to head width `[B,T,H]`; `TextBanks.early` and `.final` each hold projected attention keys and values. This cache has no slot-count-dependent masks, so it survives slot births and remapping.
4. Call `denoiser(state, slots, banks, support, relations, source_values, offset_features, pointer_masks, no_relation=0)`. Source values are `[B,T+1,H]`, with NONE at `T`; relations `[R,H]`, byte offsets `[C,H]`, pointer mask embeddings `[4,H]`.

`FieldState.values` is `[B,Q,5]`: relation, subject start/end, object start/end. Hidden is `-1`; endpoints otherwise use canonical IDs. `supplied` marks fixed user constraints, not predictions. Exact currently revealed values and supplied values share the embedding path. Extraction must keep unsupplied predictions revisable through its state updates.

`state.soft` is optional `SoftMask` feedback. `SoftMask.from_marginals` accepts relation log laws `[B,Q,R]`, endpoint alias log laws `[B,Q,4,T+1,C]` (or without the NONE token), and full canonical log laws `[B,Q,4,M]`, including inactive. It detaches previous-call feedback, computes entropy and token/byte interaction moments, and normalizes positive canonical evidence. `present` is `[B,Q,5]`, independently per field; new fields have no feedback.

`DenoiserCall.slot_vectors` is `[B,Q,H]`, zero at padding. The call also returns the field input, query, both text reads and slot mixers for inspection. Pointer scoring consumes `start_embeddings` and `start_revealed` (subject and object start, in that order). Decision networks consume `slot_vectors` together with their own document/state inputs. This core makes no extraction decisions.

Training calls the same interface. Rebuild source banks for each differentiable forward graph; an extraction cache may be reused across calls under `no_grad`. Empty slot sets are accepted. The constructor is `Denoiser(hidden, heads, head_dim, graph_hidden)`.

The direct role-pointer loss (H152, an extra adaptation) scores the exact gold mention pairs in the circuit's clean target. When forward corruption reveals one side, only mentions that share that side can teach the other side. Supplied fields are also fixed; the model's own guesses are still scored and revisable. The joint diffusion likelihood is unchanged.

At the full-model level, [`RelationExtractor`](../../dre/model.py) exposes `encode(input_ids, layout, support, relations)` and `denoise(encoded, state, slots, relation_legal)`. `encode` prepares the two banks, source values, span priors and document pools. `denoise` adds pointer/relation scores and circuit gates to the core output, then returns a `ModelCall` containing the exact circuit. `prepare_encoded(h_early, h_final, layout, support, relations)` accepts already projected banks, including rows unpacked by the training reader.

## Learned reads around the core

| Part | Current interface and reference |
|---|---|
| Field query, H174 | [`FieldQuery`](field_query.md) reads each of the five D3 mixtures at its own learned scale and widens scalar kinds separately. The trained read is embedded at warm load. |
| Count and document memory, parts 1–2 | [`DocumentMemory` and `CountNetwork`](document_memory.md) read pooled source/slot vectors and state observations. The document/trajectory GRU gives the missing-count law used to score openings. `model.document_memory` is `model.count.document_memory`. |
| Initial slots, later actions and level clock, H188 | The count mode opens the first slots. Once slots exist, [`ActionValues` and `LevelClock`](level_clock_and_stop.md) use document memory to choose finish, refine or add slots. The clock reads the selected count to choose a positive lower level. |
| Held-value choice, part 5 | [`RevisionNetwork`](held_value_choice.md) reads held and returned content, slot keep memory and `PreparedCall.document_memory`. It chooses a legal group to release; the circuit draws replacements and compares their event probabilities. |
| Same-entity linker, H176 | [`SameEntityLinker`](linker_inputs.md) reads mention blocks at their own learned scales and widens lexical kinds separately. It groups mentions after the circuit; it does not choose facts or scores. |

These are merged implementations, not proposed replacements. Document and slot memories do not enter the denoiser's field query or circuit. Training and extraction share the state reads; the last call still uses circuit revision and forced completion. The linked notes distinguish component fits from extraction-quality evidence.

## Soft evidence into the circuit

Call `denoiser.evidence_factors(state, call, relation_legal, endpoint_legal, no_relation=0)`.
Legal masks are `[B,Q,R]` and `[B,Q,4,M]`; endpoint legality includes positive NONE but excludes inactive and padding.
The results are relation factors `[B,Q,R]` and canonical endpoint factors `[4,B,Q,M]`, or `(None,None)` without feedback.
Pass them as `HeadOutputs.relation_soft` and `HeadOutputs.canonical`. Pass `support.boundary_alias(width)` as the circuit's document-local `[D,width,C]` map, where `width = longest_document_tokens + 1`. NONE is the last token coordinate, byte zero. `support.byte_outside(batch_layout)` gives the row-shaped byte legality mask. The full-model `denoise` method assembles these inputs; see [the circuit in Python](circuit_in_python.md).

For visibility `lambda` and learned positive multiplier `kappa = softplus(raw)`, let `alpha = lambda * kappa`.
The relation's positive identities use `alpha * log(m_r) - c`, where `c` is the change in log partition of the conditional positive law under multiplication by `1 + alpha`. EMPTY receives just `alpha * log(m_EMPTY)`.
Each endpoint uses the same partition-change subtraction on its positive canonical law. This prevents four extra presence penalties.

Legal exact zeros get `min_finite_log_mass - log(2)` so they remain revisable. Illegal values, absent feedback and revealed fields get zero factors. Invalid legal laws remain nonfinite rather than silently becoming neutral evidence.

## What is inherited rather than changed

- S1 defines soft token embeddings. Five fields, source pointers, NONE/inactive, the H174 field network, source/offset interaction moments, logical-slot positions and document contrast are task/architectural adaptations. See [soft diffusion](soft_diffusion.md) for S1, S2 and D1–D10.
- The entropy-dependent strength is S1 Eq. (3). The positive evidence multiplier, finite floor, presence correction and factors applied **after** S2 Eq. (10)'s leaf normalization are existing extra adaptations (H146/H156 and R15), not the paper's locally normalized leaf alone.
- Historically, Rust excluded NONE from **soft** byte moments while including byte-offset zero for **exact revealed** NONE, and the initial Python warm start preserved that discrepancy against S1/D3. Since H200, `SoftMask.from_marginals` includes positive NONE mass in `byte[..., 0]` on both `T` and `T+1` inputs (and scales keyed-end `none_mass` by `positive_log.exp()` on the `T` path), while keeping `endpoint_interactions` over source tokens `:tokens` (`0` for NONE) to match `FieldState.revealed_inputs`.
- Rust's modules called sparse/global attention are ordinary document-masked cross-attention here. Both document-local slot attention mixers and their gated feedforward updates remain. There is no neighbor truncation.
- The slot Grassmann layer is deliberately absent. The recorded reference has its output weights zero. H174 widens the field read while preserving its warm-loaded function; float64 is retained for gradient checks instead of Rust's unconditional float32 casts.

`python -m dre.testing.field_query_report --rows 8` replays recorded calls 0, 12 and 25 for the field-query comparison and scalar attribution. Its direct Rust comparison excludes the retired summary-token text read; it is not an extraction-quality check.

`python -m dre.testing.head_timing` measures source preparation and one core forward/backward on growing shapes. It does not time the encoder, pointer heads, circuit, optimizer or extraction loop.
