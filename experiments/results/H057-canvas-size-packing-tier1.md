# H057 tier 1: packing documents by canvas size, offline prediction (2026-11-22)

Command: `bun experiments/tools/h057/packing-cost-model.ts RUNS_DIR > H057-canvas-size-packing-tier1.json`, RUNS_DIR =
copies of the remote `experiments/learned-canvas/replay{2-pinned,2-canvas,4-pinned,4-grouped,5-one-call,6-pinned,6-one-call}/run/phases.jsonl`.
Entry: `experiments/ledger/H057-canvas-size-packing.json` (commit 47547af, before this run). No verdict is computed here.

## Today's packing

`plan_query_microbatches` (via `triplet_plans`): documents sorted by their larger normalised resource (tokens against
512 per row, cap slots against the row's slot target), first-fit into rows, rows grouped into microbatches within the
padded token and slot budgets (power-of-two rows), the cheaper of two groupings by padded volume. Deterministic; the
canvas plays no part (it is drawn inside the microbatch, after the encoder pass). All relation-objective draws are
keyed by the document's index in the update, so membership does not change them; the linker's dropout is the one
draw tied to the microbatch (device seed per microbatch), which the entry moves to a per-document key.

## Cost model

Canvas-pass seconds per microbatch = first pass + attached pass without the backward (the backward is the encoder's
and does not shrink, review §4b). Fitted on the 23 microbatches of timings 4–6 (quiet-host proof), checked on the 19
held-out pinned microbatches of 8017–8022:

| model | coefficients (s) | residual rms | leave-one-out rms | held-out rms (mean) |
|---|---|---|---|---|
| review: fixed per call + slope in the longest canvas L | −1.75 per call, 0.966 per block | 18.7 | 19.9 | 14.5 (+5.4) |
| rate: L·(b0 + bP·[partial present] + bE·exhaustive docs + bD·partial docs) | 0.335, 0.242, 0.0275, 0.0385 per block | 10.8 | 12.4 | 11.9 (−10.0) |

The review's model is too coarse: at L = 40 the measured canvas pass runs from 9 s (one exhaustive document) to 70 s
(26 partial documents). The rate model predicts; its per-update absolute error is 12.4 s × √(microbatches)
(12–30 s), and its savings carry a 95% interval from 2,000 bootstrap refits. Most of the per-block cost is the fixed
per-block rate (0.34–0.58 s per block, sequential chain), against 0.03–0.04 s per block per document.

## Prediction (one-call code; seconds; saving with 95% interval)

| update | docs | held by negatives | exhaustive | longest canvas per microbatch today | update today (model) | registered packing | oracle (drawn canvas known) | descending fill, not registered |
|---|---|---|---|---|---|---|---|---|
| 8017 | 36 | 0 | 36 | 9/6 | 96.3 | 1.1 [−2.5, 5.9] | 1.1 | 1.3 |
| 8018 | 88 | 37 | 0 | 40×5 | 371.5 | 1.6 [1.4, 1.8] | 53.5 [47.4, 61.1] | 16.5 |
| 8019 | 52 | 8 | 0 | 40×3 | 222.5 | 1.3 [1.2, 1.5] | 45.0 | 10.6 |
| 8020 | 19 | 0 | 14 | 40/8 | 102.2 | −0.8 [−6.0, 3.5] | 8.5 | 1.7 |
| 8021 | 16 | 0 | 9 | 18 | 59.7 | 0 | 0 | 0 |
| 8022 | 185 | 97 | 0 | 40×6 | 600.4 | 0.5 [0.5, 0.6] | 114 [98, 132] | 1.0 |
| 8041 | 91 | 34 | 0 | 40×5 | 416.3 (measured 406.7) | 0.3 [0.3, 0.4] | 55 [49, 63] | 7.6 |
| 8065 | 17 | 0 | 6 | 40/1 | 122.8 (measured 139.4) | −10.1 [−15.3, −7.9] | −17 | 0 |
| 8066 | 17 | 0 | 14 | 79/12 | 172.7 (measured 162.0) | 3.0 [0.8, 5.4] | 3.0 | −25 [−64, −1.5] |
| **all** | | | | | **2,164** | **−3.0 [−12.6, 5.2], −0.1%** | **263 [219, 306], 12.2%** | 13.7 [−24.8, 43], 0.6% |

Pinned (fixed 40-block chain): registered packing −19.3 s [−77.5, 27.0] over 2,269 s; only the per-block rate can
move, where exhaustive documents change microbatch.

## What it shows

- The registered rule saves nothing: −0.1% over the nine updates, interval across zero; +0.1–0.4% on the
  partial-only updates (intervals above zero but about one second) and −8% on 8065, where it moves the one-block
  exhaustive document out of the one-document microbatch.
- The reason is what the key cannot see. On partial updates every microbatch holds partial documents without checked
  negatives whose drawn placements reach 30–40 blocks (8041: 29, 33, 37, 37 in microbatch 1; 32 in 2; 23 in 4), so
  gathering the documents held by negatives does not shorten the other calls. The drawn canvas is known only after the
  microbatch's alignment draw.
- The headroom is real if the drawn canvas were known before packing: 12–17% (oracle, registered or descending fill), 13–20% on partial-only
  updates. Reaching it needs the alignment drawn before packing (a cap pass over the whole update before the
  microbatches), which repeats cap work of about the same size as the headroom (encoder, all-hidden step, alignment
  and reach are 30–46% of update time on 8041 and 8065–8066) [INFERENCE].
- The fill order was set before the fit, from the reasoning that the rate grows with documents; the fit shows the
  fixed per-block rate dominates, so filling the largest microbatches first would be the better order. That variant,
  not registered, gives +0.6% [−1.1%, +2.0%] (+2–5% on 8018, 8019, 8041; −14% on 8066), also no real gain.
- Assumptions: documents move freely between microbatches of an update keeping each microbatch's document count (row
  token fits are not logged, so this is an upper bound for the swap rule); in mixed microbatches the exhaustive
  documents are the subset whose canvases best match their logged labelled-fact count; 8017–8022's canvas sizes come
  from the grouped run.
