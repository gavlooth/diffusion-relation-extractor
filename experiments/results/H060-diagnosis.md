# H060 (faithful-run-3) diagnosis after the 8099 stop — 2026-11-22

The run is paused at 8099. No training update, no restart. Each line is marked MEASURED or INFERRED.

## 1. Restoring force: does the event as built have a balance point?

**Count model, f64** (`experiments/tools/h060/balance-point.ts`, results in `H060-balance-point.json`). The chain has one state, geometric stop chance h, capacity 256. The term is form A conditioned on at least one label, log P(E | L ≥ 1), as trained.

- MEASURED: for L = 1 there is no interior optimum. The term rises with h up to the edge of the grid, so the best list is empty. At a mean list of 1 (L = 1) the stop score d/d logit h is +0.153 (π = 0.18) and +0.213 (π = 0.27): it pushes toward stopping. Without the conditioning it is −0.695 and −0.575, pushing toward continuing.
- MEASURED: for L ≥ 2 the optimum mean list is (L − 1)/π, not L/π:

  | L | π | optimum mean list | L/π |
  |---|---|---|---|
  | 2 | 0.18 | 5.5 | 11.1 |
  | 3 | 0.18 | 11.1 | 16.7 |
  | 5 | 0.18 | 22.2 | 27.8 |
  | 10 | 0.18 | 49.6 | 55.6 |

  Without the conditioning the optimum is L/π. With L ≥ 2 and lists at or below L, the conditioned stop score is negative (toward continuing).
- MEASURED: share of training documents with exactly one distinct labelled fact: redfm/en 832 of 2,874 (29%), redfm/de 610 of about 2,100 (about 29%), sredfm/en first 20,000 records 4,347 (22%). Counted as distinct (subject, object, label) in the raw records.

**Real model.** The training objective was run on each record alone: the 3 lowest-record-hash training records of redfm/en, sredfm/hi, klue/ko, webred/en and redocred/en. The same 15 records were used on each snapshot. This replaces "the first update after 8064 with partial and exhaustive documents", because no batch replay exists and building one was out of scope. The quantity is the sum of the stop-gate bias gradient; negative pushes the stop gate up, toward stopping. Data: `H060-stop-push.json`. Snapshot 8099 was not measured, to keep GPU use within 20 min.

- MEASURED at 8064:
  - REDFM: 3 of 3 toward stopping.
  - SREDFM: 2 toward stopping (one large, −1.05), 1 zero.
  - KLUE: 1 toward stopping (−0.63), 1 zero, 1 toward continuing.
  - WebRED: 2 toward continuing, 1 zero.
  - Re-DocRED: 3 toward stopping, all tiny.
  - Sum −1.98.
- MEASURED at 8088 (validation lists at or below the labelled count):

  | source | record | L | bias gradient sum | direction |
  |---|---|---|---|---|
  | REDFM | 38646337-0 | 1 | −1.2e-5 | stop |
  | REDFM | 422214-2 | 2 | +0.0094 | continue |
  | REDFM | 18329-0 | 3 | −0.031 | stop |
  | SREDFM | 890480 | 1 | −5.5e-5 | stop |
  | SREDFM | 677238 | 9 | −0.0079 | stop |
  | SREDFM | 593031 | 1 | −0.0082 | stop |

  - KLUE: −0.0076, 0, −0.0001. WebRED: −0.0015, −0.020, +0.0006. Re-DocRED: +0.0016, +0.0003, +0.0049 (3 of 3 toward continuing).
  - Sum −0.071.
- INFERRED: on this model the partial documents give no restoring force at collapsed lists. Five of six REDFM/SREDFM records still push toward stopping, including L = 3 and L = 9, where the count model would push toward continuing. The only restoring push is from Re-DocRED, and it is small. Why the multi-label records disagree with the count model is not explained here. Fifteen records is a small sample.

## 2. Zero true facts: length or content?

- MEASURED (validation tables): best-slot −log P per labelled fact, 8064 (H053) → 8088. This is the best probability any slot gives the fact, whatever the list length.

  | doc | 8064 | 8088 |
  |---|---|---|
  | 4 | 3.67 | 8.89 |
  | 16 | 11.14 | 22.25 |
  | 17 | 7.68 | 13.74 |
  | 18 | 12.28 | 18.49 |

- MEASURED: own-slot first call, 8064 → 8088: doc 4 15.25 → 11.20, doc 16 23.49 → 55.50, doc 17 12.41 → 20.57, doc 18 21.58 → 21.41.
- MEASURED: −log P per fact, first call: doc 4 1.84 (8064) → 4.58 (8088) → 7.6 (8099, total 15.15 over 2 facts). Doc 16's count field: 4.73 → 15.42 → 25.66 nats (uniform 5.55).
- MEASURED: what the drawn slots hold for doc 4 (labels: director 0–23 → 97–112, follows 0–23 → 148–157).
  - 8064 last call: director 0–23 → 148–157 among 12 shown.
  - 8088: director 0–23 → 72–81, genre, notable work, cast member, country (7 emitted).
  - 8099: director 0–23 → 148–157 and → 72–81, genre ×3, notable work, cast member (9 emitted).
  - In all three, director is put on the follows object or on another entity: the same kind of near-miss as H053 at 8064.
- MEASURED: doc 16 at 8099 draws 2 facts (46 labelled).
- INFERRED: both list length and slot content degraded. Best-slot likelihood worsened on all four documents, which list length alone does not cause. The per-fact content errors are of the same kind as at 8064.

## 3. The non-finite chain flow at 8099

- MEASURED (`pieces/8088-8112.log`, `run/metrics.jsonl`):
  - Batch 14e699fa…: 90 documents, loss 1.351 (finite), gradient norm 4.12 (unclipped 0.23); flows rejected as "non-finite or negative chain flow"; retried once with the same numbers; skipped.
  - Batch ea7f1013…: loss 0.069, gradient norm 0; the same rejection; the trainer stopped (exit 79).
  - Stop-gate mean: +1.025 at 8098, +1.311 at 8099.
  - Sources, documents and flow magnitudes of these batches are not logged.
- NOT DONE: replay of the batch. Its documents are not recorded, and building a replay was out of scope.
- INFERRED (from the code, not reproduced): the likely source is the form-A selection term log(P(V) − P(V, L = 0)) in `chain_likelihood.rs` (`difference`).
  - Its flows are w₁·F(V) + w₂·F(V, L = 0) with w₁ = 1/(1 − e^{b−a}) and w₂ = −e^{b−a}/(1 − e^{b−a}).
  - As the stop rises, P(L = 0 | V) → 1: the weights grow without limit and cancel, so f32 errors in either flow set show up as negative flows, or as NaN where b ≥ a.
  - The check that fired (`validate_flows`) rejects exactly negative or non-finite flows.

## 4. Penalty versus canvas, from existing artefacts

- MEASURED (`run/metrics.jsonl`, change in stop-gate mean per update, 8066–8099):
  - Updates with ≥ 80% cap-held documents (REDFM/SREDFM or checked negatives): mean +0.052 per update, 14 of 22 rose.
  - Mixed updates: mean +0.096 (10 updates).
  - The two all-exhaustive updates: +0.28 mean.
- MEASURED: the exhaustive validation documents, which use short canvases at extraction, collapsed most (16: 7 and then 2 of 46; 17: 1 of 12).
- INFERRED: these artefacts cannot separate penalty from canvas. The stop gate is shared, so every kind of update and document carries the gate the others moved. The Adam moments carry pushes across updates, as H053's exhaustive updates showed. At 8088, Re-DocRED records (canvas) push toward continuing and REDFM/SREDFM (cap) toward stopping. This points at the penalty rather than the canvas, on 15 records.

## 5. Conclusion

- **Design, not a mis-set number (MEASURED on the count model; consistent with, not proven on, the real model).** Form A conditioned on L ≥ 1 has no balance point for single-label documents, which are about 22–29% of REDFM/SREDFM training documents. For the others the balance point is (L − 1)/π, not L/π. On the frozen 8088 model, five of six REDFM/SREDFM records still push toward stopping with lists below the labelled count. No value of π restores a balance for L = 1. Removing the conditioning would; that is information only, not a proposal.
- **A probable numerical defect (INFERRED, not reproduced).** The subtraction P(V) − P(V, L = 0) loses all precision as the stop rises. That defect is the likely cause of the 8099 chain-flow failure. No fix is made in this report: the fix depends on whether the conditioned term is kept at all.
