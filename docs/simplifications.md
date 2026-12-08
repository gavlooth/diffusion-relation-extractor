# Production simplifications

This guide explains the live `Simplification Tnn`, `Rnn`, `Xnn`, and `Enn` comments. Each marker identifies one code decision or boundary; it is not, by itself, evidence of a quality defect.

## Find the source markers

From the repository root:

```sh
rg -n 'Simplification [TREX][0-9]+ \(' src crates scripts
```

## Families and coverage

- **T — training:** [production objective and matching](../src/train/production_triplet.rs), [count fit](../src/train/count_fit.rs), and [production optimizer loop](../src/train/production_loop.rs).
- **R — relation model and circuit:** [relation crate](../crates/dre-relations/src/), including [pointer queries](../crates/dre-relations/src/pointer.rs), [count and slot-birth law](../crates/dre-relations/src/slot_born.rs), [count inputs](../crates/dre-relations/src/triplet_head.rs), and [chain circuit](../crates/dre-relations/src/chain_circuit.rs).
- **X — decoding, extraction, data, and operational scripts:** [source modules](../src/), especially [reverse calls](../src/reverse.rs), [extraction and pooling](../src/extract.rs), [readout selection](../src/extract/decision.rs), [data conversion](../src/data/), and [scripts](../scripts/).
- **E — encoder and upstream representation:** [encoder](../crates/dre-encoder/src/), [attention](../crates/dre-attention/src/), [relay streams](../crates/dre-ohc/src/), [Kron/HOLA](../crates/dre-kron-hola/src/), [wavelet](../crates/dre-wavelet/src/), [long n-grams](../crates/dre-lngram/src/), [text](../crates/dre-text/src/), [core](../crates/dre-core/src/), and [tokenizer-corpus construction](../scripts/build_tokenizer_corpus.py).

Third-party `vendor/`, tests, and test-only or archived experiment code are excluded.

## Read the classifications

- **Task adaptation:** the task or data representation requires the change (for example, source-byte spans rather than text-token outputs).
- **Design choice / project design:** an implementation choice beyond what the task or cited paper forces.
- **Operational limit:** a capacity, scan, search, or call budget restricts reachable inputs or outputs.
- **Approximation / surrogate:** sampling, plug-in expectations, or heuristics replace an exact expectation, joint, or derivative.
- **Paper rule / paper-backed** and **precision adaptation:** identify a sourced mechanism or arithmetic/storage choice; these are not automatically defects.
- **Unsupported reuse:** a source weighting or mechanism is carried into an objective where its derivation does not apply.

An exact computation can still operate on a restricted support or a finite sample. For example, expected-F1 selection is exact for its empirical trajectory distribution, not for the model's full document law. **Recorded** effects are established by the implementation, a derivation, or a measurement; **suspected** effects are unmeasured risks. Neither label alone establishes a learned-quality effect.

## Consequential examples

| Marker and source | What the implementation does | Consequence and evidence |
|---|---|---|
| [T02](../src/train/production_triplet.rs#L215), [T03](../src/train/production_triplet.rs#L328), [T04](../src/train/production_triplet.rs#L297) | Corruption samples one legal mention-alias realization per fact. The forward draw's lifetime order says which slot is taught which fact: survivors first, then newborn and hidden slots take the next uncovered facts (H120). An own-trajectory slot whose shown values agree with a labelled fact keeps one by the count target's maximum matching, ties by the matching's slot order with each slot trying its facts from the highest lifetime. | One placement and one alias per placed fact are scored under the exact joint, not an expectation over placements or aliases; a slot that agrees with several facts is resolved by one deterministic matching, not a posterior. No model probability enters the placement: the earlier detached Hungarian cost matching kept the facts the model already found likely and is deleted from the objective. An own-trajectory slot agreeing with no labelled fact left for it comes after the hidden slots on every record and takes the next uncovered fact if one is left. Where values supplied for single slots make slots differ in the facts they can hold, the uncovered facts are placed one-to-one in lifetime order and a fact that has a slot never loses one; training supplies none, and there no fact moves. The D9 report places gold facts on a frame by the same own-trajectory rule and keeps the cost-matched number beside it (`cost_matched_gold_log_p`). See [training](slots_born_design.md#1-forward-corruption-and-the-extraction-rule). Checkpoints saved under cost-matched placement require `convert_bundle objective SOURCE NEW_DIR MANIFEST_SHA256`. **Recorded** policy; its training effect is registered in H120 and not yet measured. |
| [T09](../src/train/production_triplet.rs) | The inverse-time correction now scores only still-hidden forward-survivor fields on the same circuit as the whole supervised event. Own rows, counts, spare-slot exclusions, and newborns no longer receive the extra multiplier. | See the [loss decomposition](slots_born_design.md#1-forward-corruption-and-the-extraction-rule). No new coefficient. Earlier v18 training checkpoints require `convert_bundle objective SOURCE NEW_DIR MANIFEST_SHA256`; the source is preserved, and unfinished circuit-flow batches do not cross objectives. This corrects the objective, not a measured F1 result. |
| [R01](../crates/dre-relations/src/pointer.rs), [R06](../crates/dre-relations/src/triplet_head.rs) | Pointer features use an expected start representation; the count posterior uses fractional expected occupancy as a plug-in survivor count. | `P(end | E[start])` need not equal `E[P(end | start)]`; the occupancy plug-in does not marginalize over slot counts. The chain still couples its start/end variables. **Recorded** choices; quality effect unmeasured. |
| [R08, R11, R25](../crates/dre-relations/src/slot_born.rs) and [X02](../src/extract.rs) | Four draws estimate the expected-F1 opening cut; opening counts are deterministically rounded rather than sampled from the missing-count law. | Finite-draw uncertainty and a decoder decision replace exact reverse-process birth sampling. The toy comparison motivates the rule, not learned-quality evidence. **Recorded** mechanism. |
| [X04](../src/extract.rs), [X14](../src/extract.rs), [X15](../src/extract/decision.rs) | Pool a finite set of sampled trajectories, deduplicate facts within each trajectory, then maximize expected F1 under that empirical law. | The maximization is exact for the finite sample law; its frequencies and selected output need not match the full model law, and frequency is not calibrated fact correctness. **Recorded** boundary. |
| [X03, X17](../src/extract.rs) | Caller call/slot ceilings can end decoding or restrict the count-law support. | A ceiling-limited result is not a natural stop or proof that no facts remain; capacity is separately reported. **Recorded** operational limit. |
| [E07](../crates/dre-kron-hola/src/layer.rs), [E15](../crates/dre-attention/src/lib.rs), [E19](../crates/dre-attention/src/layer.rs) | Cache, local-attention, and rotary-position bounds restrict the encoder's supported context. | The operation is exact on its declared support; distant context beyond that support cannot affect the representation through those paths. **Recorded** architecture limits. |

The historical coefficient **2** belongs to H033's superseded direct and own terms in §7, before H051 ([historical text, line 272](references/soft_diffusion.md#L272)). It is not a current objective coefficient. Approved deviations remain specific to their named property and case; variable call counts or one partial-label rule do not approve other stop or training policies.

## What changed after the catalog review

- R07 preserves small positive count mass beyond the slot capacity. R20 computes mention interiors within each document: packing another document no longer changes the result through cancellation.
- X05 charges fallback searches to the same total assignment budget as exact searches. X11 handles large WebRED vote counts without overflowing the majority test; X20 preserves signed TensorFlow `int64` features.
- E09 requires the selected tokenizer shards themselves, not just their count. E11 reserves every row of diagnostic documents even without publisher IDs. E12 rejects suffix-table address spaces the implementation cannot index before allocating them.
- Two consequential choices are **not** fixed by those changes. R01 still uses an expected-start representation; there is no admitted replacement. R08 still uses four draws: the registered exact-expectation replay did not support replacing them. Neither is evidence that the recall pathology has been solved.
- X01, the placeholder dependence threshold, was retired on 2026-12-08 (H165). A learned keep network now decides which due fields a reverse call keeps; it is marked as an architectural deviation at [its definition](../crates/dre-relations/src/triplet_head.rs) and at [the keep rule](../src/reverse.rs), and described in [the reference note](references/soft_diffusion.md#extra-adaptation--learned-keep-network-h165-owner-2026-12-08).
