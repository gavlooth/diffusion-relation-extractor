# Synthetic train + extract smoke run (exploratory)

Runs on 2026-10-14 on the local Intel Arc iGPU (Vulkan, Mesa ANV), FP32 (PLAN D1 / EXP-001 default), one GPU
process at a time, documents packed into rows. This is an exploratory sanity run on synthetic data (PLAN D2,
D6): it shows that the training loop, checkpoint bundle and extraction work end to end and that loss falls; it
is not a quality result and is not reused as an ablation.

## Setup

- Model: spec §13 dimensions (15-stage `[L,W,N,D,F]×3` oHC encoder, `d = 512`), pair encoder, phase-1 baseline
  head, annotation denoiser with `K_diff = 4`, `η = 0.5`; vocabulary from the `dre-text` fixture tokenizer
  (`V = 4099`); ontology `NO_RELATION, FOUNDED, BORN_IN, WORKS_FOR, LOCATED_IN` (`R = 5`). 24,751,927 encoder
  parameters (`param_count`).
- Data: synthetic documents in English, Greek, Arabic, Hindi, Chinese and Russian (invented people,
  organizations and places; relation sentences with trigger-word evidence; "visited" / "read about" distractor
  sentences give hard `NO_RELATION` negatives; every other ordered entity pair is a `NO_RELATION` candidate).
  4000 training documents (seed 1), 96 held-out documents (seed 2, the natural language mix, 1260 candidate
  slots, 228 gold relations), at most 128 tokens each.
- Sampling: temperature 2 over the corpus language shares → target `en 0.267, el 0.146, ar 0.138, hi 0.100,
  zh 0.187, ru 0.162`; bucketing by 32-token length buckets and candidate-count buckets `≤6, ≤12, ≤20, >20`.
- Batches: 4 documents per optimizer step, packed first-fit (longest first) into rows of at most 256 tokens;
  every operator keeps the documents of a row separate through the batch layout. Phase 1 used 2 rows in 247 of
  300 steps and 1 row in 53; padded rows of 192–256 tokens.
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
./target/release/train --phase 1 --steps 300 --batch 4 --max-tokens 128 --packed-row-tokens 256 --warmup 30 \
    --eval-interval 100 --output runs/packed-p1
./target/release/train --phase 2 --steps 200 --batch 4 --max-tokens 128 --packed-row-tokens 256 --warmup 20 \
    --eval-interval 100 --export-heldout 12 --init runs/packed-p1 --output runs/packed-p2
# longer phase 2 for the comparison below
./target/release/train --phase 2 --steps 800 --batch 4 --max-tokens 128 --packed-row-tokens 256 --warmup 40 \
    --eval-interval 200 --init runs/packed-p1 --output runs/packed-p2-800
./target/release/extract --bundle runs/packed-p2 \
    --entities runs/packed-p2/heldout/heldout-000011-ar.entities.json \
    --input runs/packed-p2/heldout/heldout-000011-ar.txt --report runs/packed-p2-extract-report.json
```

Per-step records are in `runs/packed-p*/metrics.jsonl`.

## Phase 1 (encoder + baseline head), 300 steps

| Steps | Mean loss | Mean gradient norm |
|---|---:|---:|
| 0–74 | 0.9154 | 8.324 |
| 75–149 | 0.4963 | 4.276 |
| 150–224 | 0.2916 | 3.137 |
| 225–299 | 0.1925 | 2.233 |

Mean loss of the first 30 steps 1.2450, of the last 30 steps 0.1857.

| Held-out after step | P | R | F1 (excl. `NO_RELATION`) | Per-language F1 |
|---:|---:|---:|---:|---|
| 100 | 0.436 | 0.662 | 0.526 | ar 0.516, el 0.514, en 0.545, hi 0.286, ru 0.579, zh 0.479 |
| 200 | 0.635 | 0.868 | 0.733 | ar 0.644, el 0.645, en 0.768, hi 0.500, ru 0.795, zh 0.729 |
| 300 | 0.726 | 0.930 | 0.815 | ar 0.792, el 0.800, en 0.813, hi 1.000, ru 0.883, zh 0.785 |

Step time: first step 15.6 s, second step 8.4 s (shader compilation and autotuning for new shapes); after the
first step median 1.254 s, p10 0.700 s, p90 1.547 s. Median by batch shape: 2 rows × 256 tokens 1.270 s (212
steps), 2 × 224 1.101 s, 1 × 224 0.700 s, 1 × 192 0.643 s. Driver-resident memory after a step: 1207 MiB.

Packing versus one document per row (an earlier run of the same documents and seeds, rows padded to the longest
document, ≤ 128 tokens): step-0 loss identical (1.7196), final held-out F1 0.824 vs 0.815, median step time
1.261 s vs 1.254 s. Packing gives no speed-up here: length bucketing already keeps padding low, and padded
tokens per step are about the same (446 packed vs about 434 unpacked).

## Phase 2 (denoiser, encoder frozen), from the phase-1 bundle

200 steps (the recorded run):

| Steps | Mean loss (relation + evidence) | Mean gradient norm |
|---|---:|---:|
| 0–49 | 5.6235 | 9.348 |
| 50–99 | 1.3315 | 4.288 |
| 100–149 | 1.1292 | 3.901 |
| 150–199 | 0.9434 | 3.140 |

Self-conditioning started at step 107; 19 steps were self-conditioned. Step time after the first step: median
0.359 s (no backward pass through the encoder). Driver-resident memory after a step: 346 MiB.

Held-out F1 by phase-2 length (`K_diff = 4`, decoded from the final state):

| Phase-2 steps | P | R | F1 | Evidence exact match (correct labels) |
|---:|---:|---:|---:|---:|
| 100 | 0.375 | 0.943 | 0.536 | 139 / 215 |
| 200 | 0.492 | 0.974 | 0.654 | 154 / 222 |
| 400 (800-step run) | 0.607 | 0.934 | 0.736 | 169 / 213 |
| 600 (800-step run) | 0.724 | 0.943 | 0.819 | 168 / 215 |
| 800 (800-step run) | 0.695 | 0.961 | 0.807 | 172 / 219 |

The 800-step run: loss 4.82 → 0.66 (first / last 80 steps), 329 self-conditioned steps, median step 0.305 s.

## Why the 200-step denoiser trails the baseline head

Inference variants evaluated on the same held-out split from the same bundles (one-off diagnostic, not kept in
the repo). "Final Z" is what the training loop and `extract` report: the `η`-mixed state after `K` steps from
the uniform relation prior, decoded by argmax.

| Inference setting | F1 after 200 phase-2 steps | F1 after 800 phase-2 steps |
|---|---:|---:|
| Baseline head of the same bundle (phase 1) | 0.815 | 0.815 |
| `K = 1` (one step from the prior) | 0.744 | **0.830** |
| `K = 2`, final Z | 0.747 | 0.826 |
| `K = 4`, final Z (the configured setting) | 0.654 | 0.807 |
| `K = 4`, argmax of last-step logits instead of Z | 0.583 | 0.804 |
| `K = 4`, `η = 1` | 0.525 | 0.794 |
| `K = 8`, final Z | 0.453 | 0.640 |

Findings:

1. The evaluation is as intended: final-step state, uniform prior, `K_diff = 4` from the config. Decoding the
   last-step logits instead of `Z` is no better.
2. 200 steps is too few. Only a quarter of the corrupted training states are at `s = 0` (the prior, which is all
   inference starts from), and the denoiser's banks, reads and heads start untrained. With 800 steps the
   denoiser reaches the baseline head (0.807–0.819 vs 0.815) and its first step alone exceeds it (0.830).
3. The refinement steps do not help yet: every step after the first adds false positives (recall stays about
   0.96, precision falls), and running more steps than trained (`K = 8`) is much worse. Plausible cause
   [inference, not tested]: the training corruption centres `Z` on the gold label (with a 10 % flip), so the
   model learns to trust any relation-leaning `Z`, while at inference `Z` holds its own soft first prediction.
   More self-conditioned training (329 of 800 steps here) narrows the gap. Options to compare later, each a
   denoiser training change: self-conditioning from the start, a larger flip probability, or weighting `s = 0`.

## Extraction on a held-out document

`heldout-000011-ar` (Arabic, 117 tokens, 5 provided entities, 20 candidate slots; gold: e2 `LOCATED_IN` e5,
e3 `LOCATED_IN` e4, e1 `BORN_IN` e4; the sentence "قرأ مازن القاسم مقالاً عن شركة النخلة للنقل" is a
"read about" distractor). Wall time of the `extract` process: 11.9 s (bundle load, shader compilation, one
encoder pass, 4 denoising steps).

| Output relation | Confidence (200-step bundle) | In the 800-step bundle's output | Evidence (slice of the source) | Gold |
|---|---:|---|---|---|
| e1 `BORN_IN` e4 | 0.900 | yes (0.946) | ` وُلد` | yes |
| e1 `BORN_IN` e5 | 0.737 | no | ` وُلد` | no |
| e2 `LOCATED_IN` e4 | 0.802 | no | ` تقع` | no |
| e2 `LOCATED_IN` e5 | 0.945 | yes (0.949) | ` تقع` | yes |
| e3 `LOCATED_IN` e4 | 0.946 | yes (0.948) | ` تقع` | yes |
| e3 `LOCATED_IN` e5 | 0.940 | yes (0.929) | ` تقع` | no |

Both bundles find all 3 gold relations; the 200-step bundle adds 3 false positives, the 800-step bundle 1.
Evidence spans are token spans mapped back to raw bytes, so they include the leading space SentencePiece
attaches to a word piece. `source_text_unchanged: true`; the report shows source sha256 and token ids
unchanged after each of the 4 denoising steps.

## Not measured here

Sampled driver-resident peak and storage buffer-byte peak (PLAN §8.2) — only post-step snapshots. Long documents
(> 4096 tokens, PLAN D5 / M11) and end-to-end span proposal (M10) are not implemented. Training on the DGX Spark
(NVIDIA GB10) stops with Xid 109 (context-switch timeout) and is not used.
