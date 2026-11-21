# H054 learned canvas: offline results (2026-11-21)

Entry: `experiments/ledger/H054-learned-canvas.json`. Scripts: `experiments/tools/h054/`. Raw outputs:
`H054-learned-canvas-tier0.json` (tier 0), `H054-learned-canvas-test-a.json` (test A),
`H054-learned-canvas-test-b.json` (test B), `H054-h053-update-shapes.jsonl` (the H053 update rows test B reads).
Nothing was built and nothing ran on the GPU. Run H053 was not touched.

A block is 32 chain positions (6.4 slots). Blocks needed by a document with L labelled facts:
⌈(5L + 1)/32⌉, the facts plus the stop field R_L. Today every document of at most 512 tokens has
256 slots = 1,280 positions = 40 blocks. Labelled counts are lower bounds (partial labels; Re-DocRED misses
about a quarter), so every number below is the canvas the labels need, not the canvas the model's own lists need.

## Tier 0: the data (remote CPU, all prepared train and validation files)

Tokens from the training tokenizer (`spm_encode` on the NFC text, the method of `tf-data-stats.ts`; every
document's token bytes checked against its text). Kept (≤ 512 tokens): train 11,501,786 (the same count as the
earlier measurement), validation 56,580; skipped as longer: 413,905 and 5,372. Exhaustive (Re-DocRED) share by
corpus: train 0.025%, validation 0.83%. The training stream samples by its mixture, not by corpus share
(H053 update 8052 had 36 exhaustive documents of 36).

**Labelled facts per document (train):** mean 4.00, median 3, q90 8, q99 16, q99.9 34, q99.99 74, max 905.

**Blocks needed (facts + stop):**

| set | documents | mean | q50 | q90 | q99 | q99.9 | q99.99 | max |
|---|---|---|---|---|---|---|---|---|
| train | 11,501,786 | 1.199 | 1 | 2 | 3 | 6 | 12 | 142 |
| validation | 56,580 | 1.369 | 1 | 2 | 4 | 10 | 16 | 79 |
| train klue | 32,298 | 1.000 | 1 | 1 | 1 | 1 | 1 | 1 |
| train redfm | 10,284 | 1.064 | 1 | 1 | 2 | 3 | 5 | 5 |
| train redocred | 2,896 | 4.859 | 4 | 8 | 12 | 18 | 23 | 23 |
| train sredfm | 11,349,554 | 1.200 | 1 | 2 | 3 | 6 | 12 | 142 |
| train webred | 106,754 | 1.000 | 1 | 1 | 1 | 1 | 1 | 1 |

By 64-token band (train): mean 1.135 / 1.182 / 1.257 / 1.268 / 1.301 / 1.310 / 1.333 / 1.468 for bands 1–64 …
449–512; q99 2 / 3 / 3 / 4 / 4 / 4 / 5 / 6; q99.9 3 / 4 / 6 / 7 / 9 / 10 / 11 / 17; max 6 / 30 / 23 / 53 / 54 /
46 / 92 / 142. The block count of the facts alone (⌈5L/32⌉, at least 1) has the same distribution to three
decimals: the stop field almost never opens a block of its own.

**Chain positions per document (start canvas, and final canvas after growth to the labels).** Tables fitted on
train; "covered" = start ≥ needed. Validation numbers use the train tables.

| predictor | rule | start | final | covered | 1 growth | 2 | ≥ 3 | val. covered | val. final |
|---|---|---|---|---|---|---|---|---|---|
| today | 256 slots | 1,280 | 1,280 | 100% | – | – | – | 100% | 1,280 |
| oracle | blocks needed | 38.4 | 38.4 | 100% | – | – | – | 100% | 43.8 |
| any (constant, length, source + length) | median, = 1 block | 32 | 38.4 | 83.7% | 13.9% | 1.8% | 0.54% | 72.9–73.3% | 43.8–44.0 |
| constant | q0.9 | 64 | 65.1 | 97.6% | 1.8% | 0.30% | 0.24% | 94.9% | 67.1 |
| 64-token band | q0.9 | 64 | 65.1 | 97.6% | 1.8% | 0.30% | 0.24% | 94.9% | 67.1 |
| source + 64-token band | q0.9 | 63.6 | 64.7 | 97.6% | 1.8% | 0.30% | 0.23% | 95.3% | 62.0 |
| constant | q0.99 | 96 | 96.4 | 99.5% | 0.30% | 0.12% | 0.12% | 98.3% | 97.5 |
| 64-token band | q0.99 | 92.9 | 93.2 | 99.4% | 0.44% | 0.09% | 0.08% | 98.8% | 104.6 |
| 16-token band | q0.99 | 98.1 | 98.3 | 99.6% | 0.23% | 0.08% | 0.07% | 98.9% | 109.0 |
| source + 64-token band | q0.99 | 91.3 | 91.6 | 99.4% | 0.44% | 0.09% | 0.08% | 99.3% | 96.5 |
| constant | q0.999 | 192 | 192.1 | 99.93% | – | – | – | 99.6% | 192.4 |
| 64-token band | q0.999 | 156.2 | 156.3 | 99.94% | – | – | – | 99.85% | 190.2 |
| source + 64-token band | q0.999 | 153.8 | 153.9 | 99.94% | – | – | – | 99.93% | 175.6 |

The start rule of the entry (the start that minimises expected training circuit work, one pass per canvas tried
plus 1.8 on the final one) picks **one block for every length band and every source**. Its training cost is 116
position-passes per document against 107 for the oracle and 3,584 (2.8 × 1,280) today.

**Microbatch padding (simulated).** The circuit runs each call on [documents, largest canvas in the call]
(`chain_circuit.rs` `padded()`, `chain_kernels.rs` loops over the slots). Logical batches of 128 random training
documents, filled in planner order under 8,192 tokens and 8,192 slots: today 27.4 documents per call, 1,280
padded positions per document, 46.8 sequential positions per document; oracle canvas: 56.5 documents per call
(the token budget binds instead of the slot budget), 105.4 padded and 41.1 unpadded positions per document, 1.87
sequential positions per document. Padding to the largest canvas in the call costs a factor 2.6 against the
unpadded sum but leaves a factor 12 against today.

## Test A: the open canvas end against full enumeration

Chain of plan §A1.2 with 2 states, 5 fields of 2 values, a cap of 3 slots, random per-slot matrices (standing for
Eq.(11) gates) and stop weights; the oracle enumerates all 33,825 lists. Potentials are held fixed across canvas
sizes (the network's change of potentials when slots are added is not covered here; that is a tier-3 question).

| case | result |
|---|---|
| unobserved suffix, edge inside a fact (canvas = slot 0 + R, s₀ of slot 1), evidence on the canvas | stop and continue masses equal enumeration (max difference 4e-17) |
| count law on that canvas, no evidence | P(C=0), P(C=1) and P(C ≥ 2) = continue mass equal enumeration; a stop forced at the canvas end (today's code at a short Q) would report P(C=1) = 0.916 instead of 0.259 |
| stop at the cap (canvas = cap) | count law equals enumeration, open mass 0 |
| add a block (blocks of 4 positions, canvas 4 then 8) | the law of block 1 is the marginal of the grown canvas (5.6e-17); block 2 drawn from its conditional law given the revealed block 1 matches the joint (total variation 1.0e-16); a fresh unconditional draw of block 2 does not (total variation 0.154) |
| reach on a canvas | equal to the full-cap value at every canvas position (difference 0) |
| a label still to match at the edge | **counterexample**: two models equal on slot 0 and different after it give equal prefix quantities and different event probabilities (0.000905 against 0.000921), so no prefix-only value is exact |
| alignment drawn on the full cap, canvas sized to hold the drawn placement, open after the last label | every placement's value equals enumeration (4e-20); summed over placements they give P(E) |
| a checked negative in the suffix | the canvas value equals P(placement, negative absent from the canvas), not P(placement, negative absent everywhere) (1.1970e-4 against 1.1943e-4): the canvas scores a coarser observation, exactly |

So the open end and growth by the conditional law are exact for an unobserved suffix; the partial-label
alignment is not computable on a short canvas and stays on the full cap.

## Test B: headroom on H053's logged updates

H053's `metrics.jsonl` records per update the documents, labelled facts, exhaustive documents and facts, and
each physical call's document count, not which documents were in it. Each update was rebuilt 40 times from the
measured corpus (draws whose labelled totals match the log within 10% or 3 facts, sorted by tokens as the
planner orders them, cut into the logged call sizes). 46 of the 67 logged updates (1,817 documents) were
rebuilt; the other 21 are partial-only updates whose mean of 1.0–2.3 labels per document the corpus draw could
not match: their canvases would be smaller still, so leaving them out understates the saving. An exact replay
needs the loader replayed by the Rust code (not done).

| per consumed document | 256 slots | oracle, logged calls | oracle, repacked under the token budget |
|---|---|---|---|
| padded chain positions (documents × largest canvas, per call) | 1,280 | 122.3 | 131.7 |
| unpadded chain positions | 1,280 | 57.4 | 57.4 |
| sequential positions (largest canvas per call, summed over calls) | 83.1 | 7.1 | 4.9 |
| calls (46 updates) | 118 | 118 | 58 |

**Which update time scales with chain positions (H053 phases, 67 updates, 17,177 s):** the loss pass
(`denoising_pass`, including the backward) 66.0%, `alignment_draw` 12.3%, `circuit_reach` 11.1%,
`training_first_pass` 5.9%: 95% in phases that run the head and the circuit over the slots; `relation_encoder`
3.5%, `checkpoint.latest` 3.2%, `encoder` 0.6% do not. Per call, time does not grow with the number of
documents (166 calls, mean 76 s at a mean of 20.4 documents; slope 0.08 s per document, r = 0.02): at 256
slots a call is bound by its sequential length, not by its documents. Whether call time falls in proportion to
a shorter chain is not measured (every H053 call had 256 slots) [INFERENCE: the chain kernels loop over slots
one by one, so it should fall roughly in proportion].

The alignment draw must stay on the full cap (test A), so its 12.3% does not shrink. If the rest of the
slot-bound time fell with the sequential length (×12 from test B), an update would take about
0.05 + 0.123 + 0.83 / 12 ≈ 0.24 of today's time: about 4× faster at the oracle, labels only.

**Extraction is governed by the model's own lists, not the labels.** H053 validation, first and last call drawn
counts against labels (documents 4, 16, 17, 18; labels 2, 46, 12, 6): at 7992 50/53, 23/40, 49/47, 2/3; at
8016 59/16, 26/26, 57/41, 3/115; at 8040 90/4, 30/39, 59/134, 4/31. A canvas grown to a drawn list of 134 facts
holds 21 blocks, so extraction saves 2–8× per call on these documents at this checkpoint, not the 30× the labels
suggest.

## What it implies

**Owner's decision, 2026-11-22 ("ok do it that way"):** no MLP and no start table; every document starts at one
block and the canvas grows one block at a time; the circuit's stop still decides the number of facts. The entry's
mechanism, tier-3 arms and cost are revised to match; the bullets below are the evidence the decision rests on.

- **Gain available:** in training, padded chain positions per document fall from 1,280 to about 120 at the oracle
  (×10), sequential positions ×12–17; with the alignment kept at full length, about ×4 in update time (headroom,
  not a timing). In extraction the gain follows the model's drawn counts.
- **Length alone gets all of it.** The labels need one block for 84% of documents; tables by length, by source
  and length, or a constant agree to within 1–3% at every coverage up to 99%, and the work-minimal start is one
  block in every group. A learned MLP has nothing to add on the training side: starting at one block and growing
  is the oracle within 8% (116 against 107 position-passes). Its only possible use is extraction, where growth
  steps cost no extra circuit work (each call costs the canvas it has), so it would only save the network passes
  that changing the slot set needs.
- **The mechanism that carries the gain is the open canvas end with growth by the conditional law**, which test A
  shows exact for an unobserved suffix; the predictor is optional.
- **Rust change (estimate, not built):** `query_count` (triplet_head.rs:57) and its three callers
  (production_query.rs:189, production_packing.rs tests, extract.rs:380); the forced stop at the last slot
  (chain_kernels.rs:512–522) becomes a stop forced at the cap with an open continue mass at the canvas end; the
  training pass runs the alignment and draw on the cap and the remaining passes on a canvas holding the drawn
  placement (production_triplet.rs, the alignment owners and `keep` masks at 416–551); the planner
  (production_packing.rs) needs canvas sizes, which with an MLP are known only after the encoder pass (a length
  table or one block is known before it); decoding (`reverse.rs`, extract.rs `DocumentFrame`) rebuilds the slot
  plan, pointer context, domains and field reference when a block is added. **No parameter shape depends on the
  slot count**: slot positions are sinusoidal features of the logical id (pointer.rs:61), the gate head is per
  slot, W and the stop weights are per state. A predictor adds one small module (about 0.3 M parameters) to the
  bundle; a length table or a one-block start adds none. Size: roughly 600–1,000 changed lines across about ten
  files plus tests (T-list), the converter only if a predictor is added, and plan §A0/§A4 text.
