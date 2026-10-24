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

## Refinement training controls

**Retired by EXP-004 (2026-10-19).** Synthetic `train --phase 2` now uses the production joint source-pointer
objective; the separate denoiser loss with gold corruption and the self-conditioning fraction schedule described
in this section no longer has a training caller. The section and the runs below record the earlier setup.

`dre_relations::DenoiserTrainingConfig` now separates the three training changes:

- `self_condition_from_prior`: self-conditioned inputs are detached model rollouts from the exact inference
  start, never a rollout seeded by the gold label. Rollout depth is sampled in `1..K_diff`. The independent
  `SelfConditioningConfig.initial_fraction` and `wait_for_plateau = false` allow these inputs at optimizer step
  zero; `final_fraction` and `ramp_steps` still control the fraction schedule.
- `corruption.prior_probability`: extra probability of resetting a slot to the exact inference start
  (`s = 0`, masked-field visibility zero, relation prior and document-uniform evidence). The existing
  `corruption.label_flip_probability` controls wrong-label and wrong-boundary centres independently.
- `unroll_refinement`: mean relation and evidence loss over **every** step of a complete chain from the inference
  prior. `detach_between_steps = true` truncates backpropagation through states without discarding any step's
  loss; false keeps the entire chain differentiable. `randomize_chain_length` samples `1..=K_diff` so training
  includes the different visibility increments used by shorter inference episodes.

Full-chain training uses its own model states rather than gold corruption, so the single-step corruption and
self-conditioning selectors only apply when `unroll_refinement = false`. None of these controls changes
inference, source text, token IDs, candidate pairs, the optimizer, or held-out decoding.

Tests `corruption_preserves_source_and_includes_inference_start`, `self_conditioning_from_optimizer_step_zero`
and `unrolled_loss_scores_every_refinement` cover the exact prior (uniform and custom), immutable source tensors
and observed pointers, the step-zero fraction ramp, and all-step loss with and without truncated backpropagation.

Production targets additionally retain all labels and evidence spans of a repeated entity pair. Relation loss
uses the uniform distribution over its distinct gold labels; training samples among its annotated evidence
spans and all labels remain eligible corruption centres. `RelationTargets::labels` and `evidence_spans` expose
the complete sets for evaluation; the singular accessors are only appropriate to single-annotation diagnostics.

### Matched FP32 refinement comparison (2026-10-15)

The original phase-1 bundle cannot be reused by the current encoder: it has the old schedule without the
now-required `H` relay operator. A fresh current-architecture phase 1 ran for 300 steps with the command below;
its held-out baseline-head F1 was **0.845**. Consequently these absolute scores are not a controlled comparison
against the old 0.830 first-step score above. The five rows below **are** matched comparisons with each other.

Setup: the same 4,000 synthetic training documents (seed 1) and 96 held-out documents (seed 2; 1,260 real
candidate slots, 228 positive relations), fixture tokenizer, 128-token document limit, four documents per batch
packed into at most 256-token rows. The encoder and pair features were computed once and frozen, not replaced
by synthetic feature tensors. Each variant initializes the same denoiser (seed 17), uses the same 800 batch
draws (sampler seed 31), training RNG seed 29, `K_train = 8`, `eta = 0.5`, AdamW at peak `2e-4`, 40-step
warmup/cosine decay to `0.1 ×` peak, decay 0.05, and Burn `Norm(1.0)` gradient clipping. These cached batches
are sampled uniformly, not with the original temperature-balanced/bucketed sampler. The full-chain row does
more work per optimizer step; this is an equal-step comparison, not an equal-compute comparison.

All evaluations start from the uniform relation/document-uniform evidence prior and decode the final mixed
state by argmax, excluding `NO_RELATION` from F1. No thresholds, source/pair changes, inference shortcuts, or
held-out gradient updates were used; held-out results select among the five tested training configurations.

| Training variant, 800 optimizer steps | F1 K=1 | F1 K=2 | F1 K=4 | F1 K=8 |
|---|---:|---:|---:|---:|
| Control: gold corruption, 0.1 flip; plateau-gated self-conditioning | 0.798521 | 0.806691 | 0.825758 | 0.813433 |
| (a) Detached model rollouts from the prior in 50% of batches, starting at optimizer step 0 | 0.794118 | 0.810507 | 0.823529 | 0.846004 |
| (b) 0.5 wrong-label/boundary flip, extra 0.5 probability of the exact start state | 0.840864 | 0.853175 | 0.810313 | 0.776801 |
| **(c) Fixed 8-step chain, mean loss on every step, detached intermediate states** | **0.865731** | **0.866267** | **0.869048** | **0.869215** |
| (c), but chain length sampled uniformly from 1 through 8 | 0.873984 | 0.876268 | 0.877264 | 0.869048 |

For the selected fixed-chain row, `(TP, FP, FN)` at K=1/2/4/8 are `(216,55,12)`, `(217,56,11)`,
`(219,57,9)`, `(216,53,12)`. Its first-step F1 improves by 0.067210 over the matched control, and its F1
is non-decreasing across all four requested inference lengths. Self-conditioning alone has a small first-step
regression; the heavier wrong/prior corruption still degrades at long chains; random chain lengths miss the
K=8 requirement. **The selected default is therefore fixed full-horizon, all-step supervision with truncated
state gradients**, not either of those alternatives.

Defaults: `unroll_refinement = true`, `detach_between_steps = true`, `randomize_chain_length = false`.
`refinement_chain_steps = 0` means the denoiser's maximum supported horizon (8 by default), so every step
embedding is trained even if the configured inference default remains K=4. A positive value selects an explicit
training horizon and is checked against the embedding-table limit. The other two alternatives remain available
by setting `unroll_refinement = false` and their respective controls.

Executed commands:

```sh
cargo build --release --bin train -j 12
./target/release/train --phase 1 --steps 300 --batch 4 --max-tokens 128 --packed-row-tokens 256 \
  --warmup 30 --eval-interval 100 --output runs/denoiser-p1
cargo build --release --example denoiser_ablation -j 12
./target/release/examples/denoiser_ablation 800 control,self,corruption,unroll,unroll-random
```

The comparison used a temporary driver calling the crate training switches and the existing corpus/batch APIs;
it was removed after the experiment. Counts are retained in `runs/denoiser-ablation.json`; the phase-1 bundle
and metrics are in `runs/denoiser-p1/`. This is a single-seed synthetic diagnostic, **not evidence of monotonic
refinement on production data or a statistical guarantee**. SREDFM's unannotated pairs are unknown, not exhaustive
negatives, and its native ontology is not this smoke ontology; silently treating its absent triples as negatives
would not provide a valid real-data false-positive/F1 comparison.

After this comparison, source reads changed from native attention to explicit FP32 QK/softmax/value products
to avoid reduced-precision accelerator selection on CUDA. The 800-step comparison was not repeated: the
post-cutover local f64/regression suite passed 19 tests, including full denoiser forward and both source-read
forward/backward oracles. The memory test also passed, observing 18 score products across the inference episode,
exactly the expected work, and zero tensors with two T-sized axes in inference or training/backward.

### Relation mixed precision

`PairEncoderConfig`, `BaselineHeadConfig` and `AnnotationDenoiserConfig` independently expose
`precision: dre_core::Precision` (default `Fp32`). `Bf16Mixed` casts dense projection operands to BF16 while
retaining FP32 master parameters and gradients; projection outputs return to FP32 before bias, normalization,
pooling, softmax or loss. The denoiser's expected-field and evidence-head matrix products use the same BF16
operand / FP32 output boundary. Annotation probabilities and their updates remain FP32. Source reads use
explicit FP32 QK matmul, masked softmax and weighted-value matmul. This avoids Burn's attention accelerator
selecting f16 fragments for an F32 problem. Per-slot-chunk scores have shape `[B,H,C,T]`, with only one
token-sized axis; the budget test checks the exact score work and rejects every tensor with two T-sized axes.

`DRE_BF16_GATE=1` selects mixed mode for the existing unquantized f64 mention-pooling and sparse-global
forward/backward oracles and for `precision_projection_reference`, which checks every distinct relation dense
projection and its input/FP32-master-weight gradients. `denoiser_precision_reference` additionally checks the
complete query assembly, both source reads, graph update and relation/evidence heads against f64, and asserts
FP32 annotation-state storage. The BF16 gate uses `rtol = 1e-2` and
`atol = 1e-2 × max(RMS(reference), declared scale)`; FP32 keeps its original tolerance. Reports include maximum
absolute/relative error and median/99th-percentile normalized error. Failed components must remain FP32.

CUDA measurements on the Spark: dense projection forward/backward passed (25.25 s); mention pooling passed
(16.98 s, max absolute error `2.674e-3`, normalized p99 `0.185`); complete denoiser forward passed (78.06 s,
max absolute errors relation `5.377e-3`, evidence start `3.017e-3`, evidence end `3.834e-3`).
The standalone sparse-global BF16 candidate **failed** its S1 query-weight gradient check (38.96 s,
max absolute error `1.314e-3`, max relative error `0.3916`, normalized p99 `0.863`, at least one normalized
error above 1). Xid count stayed at 21 in every gate; the failure was numerical, not a driver fault.

Therefore the production denoiser's S1/S2 and the baseline source read use **FP32 projections and FP32 attention**
even with `precision = Bf16Mixed`; the other projections keep their passing BF16 paths.
`sparse_global_reference` explicitly constructs standalone layers with the requested candidate precision,
so the BF16 candidate gate does not silently become a test of the FP32 fallback. Gate logs are under
`runs/cuda-gates/`.

Post-cutover CUDA acceptance on the Spark also passed, run serially after an empty repository GPU-process
preflight:

```sh
./scripts/remote.sh env DRE_TEST_GPU=1 timeout --kill-after=10s 600 cargo test --release -p dre-relations --features cuda \
  --test integration relations:: -- --ignored --test-threads=1
# Historical result before the test cleanup: 19 passed; 110.29 s test time.
# The current target has 16 ignored CUDA tests; it has not been rerun here.
./scripts/remote.sh env DRE_TEST_GPU=1 timeout --kill-after=10s 600 cargo test --release -p dre-relations --features cuda \
  --test integration sparse_global_budget:: -- --ignored --nocapture --test-threads=1
# Historical result with one test: 1 passed; 50.15 s; 18 score products; zero two-T-axis shapes in inference or training/backward.
# The current target has two ignored CUDA tests; it has not been rerun here.
```

### Production entity-graph activation memory

The former production `GraphMixer.forward` did not use its dense M-by-M test oracle. It nevertheless expanded
both projected keys and values to `[B*M, max_degree, heads, head_dim]` and retained their backward graph at
every supervised refinement. Candidate/degree padding and eight-step supervision multiplied that cost.
Splitting query chunks alone would not remove all retained gathered activations. This was a memory risk
identified after the production tuning interruption, not a confirmed diagnosis of the Spark restart.

The production graph now uses exact CSR offsets `[B*M+1]` and neighbor indices `[edges]`, without degree
padding. Forward streams every real neighbor through FP32 online softmax. Its custom backward recomputes
probabilities from FP32 log-sum-exp and retains only Q/K/V, output and LSE, not edge-by-channel arrays.
The entity-sharing graph is symmetric by construction, so the same CSR lists serve incoming queries in
the key/value backward pass; no atomics, reverse-edge duplication, neighbor cap or dropped annotation is needed.
The dot product of output and output-gradient is computed once per query/head and reused by key/value backward.

The attention's retained float storage is proportional to `K * B*M*heads*head_dim`, plus shared CSR indices,
instead of `K * B*M*max_degree*heads*head_dim`. The rest of the denoiser, including source-read scores and
evidence distributions, still consumes memory; token/candidate-aware batching and exact subbatch gradient
accumulation remain complementary controls.

`graph_csr_forward_backward_f64` checks exact CSR membership/symmetry and forward/dQ/dK/dV against unquantized
f64 with packed documents, padded slots, non-power-of-two head width 7 and production head width 64.
`graph_attention_memory_scales_with_slots_not_edges_times_channels` observes forward and backward on all
1,560 ordered pairs of a 40-entity document and rejects edge-by-channel float expansions.

The graph kernels assign one hardware plane to each `(slot, head)` (one 32-lane warp on CUDA),
with four independent planes per block. Lanes own consecutive channels, cooperatively sum `q·k`,
`grad·v` and the output-gradient correction in FP32, and retain only `ceil(head_dim / plane_width)`
channels of each accumulator. At production width 64 this is two channels per CUDA lane rather than
64 per thread. Neighbor order and the symmetric incoming-neighbor traversal remain unchanged; no
floating-point atomics or changes to dropout/RNG consumption are introduced. Runtime tensor strides
still govern every input, output, normalization and gradient access.
Cooperative reductions are selected only when the device advertises plane operations and a fixed
plane width greater than one. Devices without that support, including variable-subgroup Vulkan
adapters, instead compile the kernels with one lane per row and 32 serial rows per block. That
specialization emits no plane operations and retains the previous serial channel-reduction order.

`graph_csr_oracle_values_and_gradients_cpu` checks the dense CPU oracle against independent f64
values and all three gradients. The ignored `graph_csr_warp_values_gradients_and_replay_cuda` gate
compares CUDA with both oracles and repeats the same computation to check deterministic replay.
Coverage includes head widths 1, 7, 31, 32, 33, 64, 65, 96 and 128, one through eight heads, uneven
degrees, more than 32 neighbors, self-only padding, a physical row with no candidates, and a partial
final block. The separate ignored `graph_csr_warp_document_padding_and_empty_row_isolation_cuda`
test perturbs other connected components, packed documents, empty rows and padding, checking that
the first component's values and gradients do not change. These new gates use the existing FP32
tolerance `atol = 1e-5 * max(RMS(reference), 1e-3)` and `rtol = 1e-4`; channel-reduction order is
reassociated, not reduced in precision. Run the CUDA gates explicitly with
`DRE_TEST_GPU=1 cargo test -p dre-relations --features cuda --lib graph_attention_tests:: -- --ignored --test-threads=1`.
These cooperative-kernel gates have not yet been run; the historical measurements below concern
the preceding implementation.

Local Intel verification passed: the f64 graph gate had maximum absolute errors at most `1.08e-7` forward,
`5.24e-8` for dQ, `5.27e-8` for dK and `1.22e-7` for dV. The high-degree test kept all **240,240** edges;
the largest logical float tensor was **37,440 elements**, compared with **5,765,760** elements for just one former
gathered K/V tensor at these test dimensions. All 19 existing relation tests also passed after the cutover.

The first native CUDA gate exposed row padding at head width 7: logical `[24,3,7]` inputs had strides
`[24,8,1]`. Kernel outputs, LSE, backward delta and every gradient now use their own runtime strides rather
than assuming compact storage. The same non-power-of-two test covers this case without a special-case path.

Final guarded Spark verification passed **3 library tests, 2 memory-budget tests and all 19 relation tests**.
The graph f64 maxima were `8.85e-8` forward, `5.98e-8` dQ, `5.21e-8` dK and `1.20e-7` dV.
The high-degree proof again retained all 240,240 edges with largest logical float tensor 37,440 elements;
source-read observation counted 18 score products and zero two-T-axis shapes in forward or backward.

Each CUDA command ran inside a user scope with `MemoryMax=70G`, `MemoryHigh=65G`,
`DRE_CUDA_MEMORY_LIMIT_BYTES=70000000000`, `DRE_CUDA_MEMORY_RESERVE_BYTES=30000000000`, and a 600-second
timeout with ten-second kill escalation. A temporary 250 ms watcher stopped only the owned test process group
if `MemAvailable` fell below 35,000,000,000 bytes. It never fired: the minimum observed available memory was
**113,793,695,744 bytes** and the largest recorded scope `memory.peak` was **1,185,333,248 bytes**.
That peak is the whole test/build cgroup, not a claimed GPU-resident peak. The watcher script and device
diagnostic prints were removed after verification; the Spark GPU slot was released to production tuning.
