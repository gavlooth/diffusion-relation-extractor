# Synthetic train + extract smoke run (exploratory)

Run on 2026-10-13 on the local Intel Arc iGPU (Vulkan, Mesa ANV), FP32 (PLAN D1 / EXP-001 default), one GPU
process at a time. This is an exploratory sanity run on synthetic data (PLAN D2, D6): it shows that the training
loop, checkpoint bundle and extraction work end to end and that loss falls; it is not a quality result and is
not reused as an ablation.

## Setup

- Model: spec §13 dimensions (15-stage `[L,W,N,D,F]×3` oHC encoder, `d = 512`), pair encoder, phase-1 baseline
  head, annotation denoiser with `K_diff = 4`, `η = 0.5`; vocabulary from the `dre-text` fixture tokenizer
  (`V = 4099`); ontology `NO_RELATION, FOUNDED, BORN_IN, WORKS_FOR, LOCATED_IN` (`R = 5`). 24,751,927 encoder
  parameters (`param_count`).
- Data: synthetic documents in English, Greek, Arabic, Hindi, Chinese and Russian (invented people,
  organizations and places; relation sentences with trigger-word evidence; "visited" / "read about" distractor
  sentences give hard `NO_RELATION` negatives; every other ordered entity pair is a `NO_RELATION` candidate).
  4000 training documents (seed 1), 96 held-out documents (seed 2, the natural language mix, 1260 candidate
  slots, 228 gold relations), at most 128 tokens each. One document per row: this run predates the GDN-2
  packed-row fix; `train` now packs documents by default (`--no-packing` reproduces this setup).
- Sampling: temperature 2 over the corpus language shares → target `en 0.267, el 0.146, ar 0.138, hi 0.100,
  zh 0.187, ru 0.162`; bucketing by 32-token length buckets and candidate-count buckets `≤6, ≤12, ≤20, >20`.
- Optimizer: AdamW, one parameter group (spec §8.3; the Lngram reference rule is off), peak lr `2e-4`, linear
  warmup then cosine to `0.1 ×` peak, weight decay 0.05, global gradient-norm clipping 1.0. `NO_RELATION` slots
  weighted 0.25.
- Phase 2: encoder and pair encoder frozen; denoiser trained on annotation-field corruption (label flip 0.1,
  noise share `U(0, 1)`, random step `s < K_diff`) with relation + evidence-boundary loss; self-conditioning
  fraction 0 until the loss plateaus (window 25, < 1 % improvement), then ramps to 0.5 over 100 steps.
- Step time: wall clock of the whole step (batch build, forward, backward, clipping, optimizer) ending with a
  device sync. Memory: driver-resident snapshot after each step from `/proc/self/fdinfo` of the DRM fds
  (`drm-resident-*` summed over regions and clients); no sampled peak.

## Commands

```sh
cargo build --release -p diffusion-relation-extractor --bins
./target/release/train --phase 1 --steps 300 --batch 4 --max-tokens 128 --warmup 30 --eval-interval 100 \
    --export-heldout 4 --output runs/smoke-p1
./target/release/train --phase 2 --steps 200 --batch 4 --max-tokens 128 --warmup 20 --eval-interval 100 \
    --export-heldout 12 --init runs/smoke-p1 --output runs/smoke-p2
./target/release/extract --bundle runs/smoke-p2 \
    --entities runs/smoke-p2/heldout/heldout-000011-ar.entities.json \
    --input runs/smoke-p2/heldout/heldout-000011-ar.txt --report runs/smoke-p2-extract-report.json
```

Per-step records are in `runs/smoke-p{1,2}/metrics.jsonl`.

## Phase 1 (encoder + baseline head), 300 steps, B = 4

| Steps | Mean loss | Mean gradient norm |
|---|---:|---:|
| 0–74 | 0.9152 | 8.322 |
| 75–149 | 0.4961 | 4.264 |
| 150–224 | 0.2925 | 3.156 |
| 225–299 | 0.1972 | 2.446 |

Mean loss of the first 30 steps 1.2449, of the last 30 steps 0.1915.

| Held-out after step | P | R | F1 (excl. `NO_RELATION`) | Per-language F1 |
|---:|---:|---:|---:|---|
| 100 | 0.443 | 0.662 | 0.531 | ar 0.542, el 0.493, en 0.545, hi 0.286, ru 0.587, zh 0.496 |
| 200 | 0.636 | 0.873 | 0.736 | ar 0.644, el 0.623, en 0.775, hi 0.500, ru 0.789, zh 0.739 |
| 300 | 0.731 | 0.943 | 0.824 | ar 0.778, el 0.825, en 0.836, hi 1.000, ru 0.861, zh 0.789 |

Step time: first step 13.47 s, second step (first `T = 128` batch) 24.87 s (shader compilation and autotuning
for new shapes); after the first step median 1.261 s, p10 0.789 s, p90 1.493 s. Median by padded length:
`T = 32` 0.515 s (5 steps), 64 0.777 s (47), 96 1.012 s (71), 128 1.286 s (176). Driver-resident memory after a
step: 1148 MiB at the end, largest 1150 MiB. Held-out evaluation: 4.6 s.

## Phase 2 (denoiser, encoder frozen), 200 steps, B = 4, from the phase-1 bundle

| Steps | Mean loss (relation + evidence) | Mean gradient norm |
|---|---:|---:|
| 0–49 | 5.5479 | 9.481 |
| 50–99 | 1.4822 | 5.169 |
| 100–149 | 1.0676 | 3.356 |
| 150–199 | 0.9021 | 2.980 |

Mean loss of the first 20 steps 8.7897, of the last 20 steps 0.8572. The self-conditioning criterion held at
step 132; 11 of the remaining steps were self-conditioned (first at step 139).

| Held-out after step | P | R | F1 (excl. `NO_RELATION`) | Evidence exact match (correct labels) | Per-language F1 |
|---:|---:|---:|---:|---:|---|
| 100 | 0.402 | 0.943 | 0.564 | 145 / 215 | ar 0.541, el 0.521, en 0.540, hi 0.400, ru 0.708, zh 0.573 |
| 200 | 0.448 | 0.961 | 0.611 | 151 / 219 | ar 0.613, el 0.538, en 0.650, hi 0.444, ru 0.701, zh 0.540 |

The denoiser's recall is high but its precision is low after 200 steps: it labels many `NO_RELATION`
candidates (hard negatives and reversed or type-compatible pairs) as relations. At this length it stays below
the phase-1 baseline head (F1 0.824 on the same split).

Step time: first step 10.37 s; after it median 0.282 s, p10 0.214 s, p90 0.296 s (no backward pass through the
encoder). Driver-resident memory after a step: 332 MiB. Held-out evaluation (4 denoising steps): 5.7 s.

## Extraction on a held-out document

`heldout-000011-ar` (Arabic, 117 tokens, 5 provided entities, 20 candidate slots; gold: e2 `LOCATED_IN` e5,
e3 `LOCATED_IN` e4, e1 `BORN_IN` e4; the sentence "قرأ مازن القاسم مقالاً عن شركة النخلة للنقل" is a
"read about" distractor). Wall time of the `extract` process: 15.3 s (bundle load, shader compilation, one
encoder pass, 4 denoising steps).

| Output relation | Confidence | Evidence (slice of the source) | Gold |
|---|---:|---|---|
| e1 `FOUNDED` e2 | 0.624 | first 3 sentences (wrong span) | no (distractor pair) |
| e1 `BORN_IN` e4 | 0.934 | ` وُلد` | yes |
| e1 `BORN_IN` e5 | 0.808 | ` وُلد` | no |
| e2 `LOCATED_IN` e4 | 0.721 | ` تقع` | no |
| e2 `LOCATED_IN` e5 | 0.944 | ` تقع` | yes |
| e3 `LOCATED_IN` e4 | 0.947 | ` تقع` | yes |
| e3 `LOCATED_IN` e5 | 0.939 | ` تقع` | no |

All 3 gold relations found, 4 false positives. Evidence spans are token spans mapped back to raw bytes, so they
include the leading space that SentencePiece attaches to a word piece. `source_text_unchanged: true`; the report
shows source sha256 and token ids unchanged after each of the 4 denoising steps.

## Not measured here

Sampled driver-resident peak and storage buffer-byte peak (PLAN §8.2) — only post-step snapshots. Long documents
(> 4096 tokens, PLAN D5 / M11) and end-to-end span proposal (M10) are not implemented.
