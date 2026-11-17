# Completion-loop measurement — 2026-11-17

## Result

**Detached targets spread substantially between checkpoint 7992 and checkpoint 8160. The entropy term does not outweigh the CE gradient at either checkpoint: its gradient is exactly zero because production detaches it.**

Unknown-slot marginal entropy increased by **3.90985 nats/slot**, paired 95% interval **[3.51391, 4.39267]**. Unknown EMPTY mass fell by **90.7068 percentage points**, interval **[−91.8625, −89.3207]**. The CE head-gradient norm increased by **6857.16**, interval **[2553.75, 13377.99]**. This establishes broader detached completion targets, not a causal explanation of the training trajectory.

All ten frozen batch pairs and all 592 training documents were retained: six 90-document groups and four heavy groups of 8, 15, 13 and 16 documents. The large groups are the first 90 records of prospectively selected native batches, not exact update replays. Cohort SHA256: `297a2f6ea1b6e63de9bf96932b135a249ce87cf51c1c32ffac9e4592eb131947`.

## Paired measurements

Entries are means across the same ten batches, followed by 95% batch-bootstrap intervals. Each batch is normalized by its own document or slot count before batches receive equal weight. CE and signed entropy include the existing K12/direct/own coefficients. Gradients are logical-batch, unclipped L2 norms, **not** per-slot norms.

### Unlabelled slots

| Quantity | Pre: 7992 | Current: 8160 |
|---|---:|---:|
| Completion CE / slot | 4.810 [2.585, 7.182] | 44.525 [36.086, 55.272] |
| Signed entropy term / slot | −0.4535 [−0.6813, −0.2427] | −4.0675 [−5.1441, −3.2693] |
| Net / slot | 4.356 [2.342, 6.505] | 40.458 [32.814, 50.146] |
| Completion's own entropy / slot | 0.5117 [0.2719, 0.7812] | 4.4216 [3.8043, 5.0996] |
| EMPTY mass (%) | 94.200 [91.635, 96.430] | 3.493 [1.788, 5.259] |
| Relation mass (%) | 5.800 [3.570, 8.365] | 96.507 [94.741, 98.212] |
| CE head-gradient norm | 1079.8 [537.3, 1721.6] | 7936.9 [3100.2, 15075.1] |
| Entropy head-gradient norm | 0 [0, 0] | 0 [0, 0] |

### Gold-labelled slots

| Quantity | Pre: 7992 | Current: 8160 |
|---|---:|---:|
| Completion CE / slot | 35.621 [18.098, 61.724] | 88.754 [48.176, 134.543] |
| Signed entropy term / slot | −0.006221 [−0.012284, −0.000430] | −0.004222 [−0.008282, −0.000576] |
| Net / slot | 35.614 [18.088, 61.719] | 88.750 [48.168, 134.540] |
| Completion's own entropy / slot | 0.005252 [0.001575, 0.009199] | 0.002904 [0.000885, 0.005209] |
| EMPTY mass (%) | 27.215 [0, 54.430] | 27.215 [0, 54.430] |
| Relation mass (%) | 72.785 [45.570, 100] | 72.785 [45.570, 100] |
| CE head-gradient norm | 931.7 [317.2, 1653.3] | 1572.2 [894.4, 2344.8] |
| Entropy head-gradient norm | 0 [0, 0] | 0 [0, 0] |

Gold relation mass is fixed by the observed event; its completion entropy concerns alternative correct spans. Gold CE includes the sampled complete gold event on the direct branch and the observed union event on the own branch. The separate observed-event control also worsened on this fixed cohort:

| Per-document quantity | Pre: 7992 | Current: 8160 |
|---|---:|---:|
| Unknown marginal entropy | 164.881 [68.272, 303.679] | 1431.083 [889.300, 2281.744] |
| Gold marginal entropy | 0.6580 [0.0054, 1.3209] | 0.4204 [0.0018, 0.8624] |
| Observed gold-event CE | 30.573 [9.614, 54.914] | 42.090 [22.029, 64.182] |

The paired observed-event CE increase is 11.517/document, interval [5.886, 18.633]. Historical observations about other batches or earlier checkpoints do not replace this control.

## Meaning and uncertainty

- Loss attribution uses the exact document chain: completed labelled slots first, then unlabelled slots conditional on them. Their CE and signed entropy contributions add to the actual production expression. The own branch retains its observed-event CE.
- The completion's own unknown entropy separately measures the marginal H(U|B), integrating gold alternatives. Gold entropy measures H(G|B). Marginal entropies need not add when the circuit couples groups; the additive chain entropies remain in the JSON.
- Entropy estimates use one exact joint completion draw per document. EMPTY mass is an exact conditional marginal, integrating the shared document root, not a sampled EMPTY frequency.
- Both checkpoints use identical documents, packing and indexed draw steps 8000 plus batch index. Matching and completion remain checkpoint-dependent, as in production.
- Gradient scope is all `model.denoiser` parameters, including intrinsic circuit logits. Encoder, source prior and definition projection are excluded. The detached entropy tensor was untracked in every saved document; no entropy parameter adjoints exist.
- Intervals use 20,000 paired batch-bootstrap resamples, seed 20261117. They cover variation across these shape-selected batches and completion draws, not checkpoint or training-seed uncertainty. No extraction-quality or causal result is inferred.
- Raw document sums, per-document means and per-slot means are all preserved. Production's logged completion-entropy/CE fields already use the full logical-document denominator: `production_loop.rs:361–386`, `production_triplet.rs:910,1130–1136`, `production_query.rs:66`. Dividing those logged values by document count again would normalize twice.

## Execution and safety

Measured on NVIDIA GB10 CUDA, driver 580.178.04. Existing diagnostic executable SHA256: `f8e309ffd44d0f4722fb3f19394e4c96021cf9bf0ab1ffef3f7c5cd7f0cbee3a`; build source: `d72fe97b636048fcb0487f263a4915cc2e93f3d6`.

The completed window ran current first, then the full baseline, from 20:17:03 to 21:16:36 UTC. No optimizer was constructed and no parameter update occurred. Every production `best/` and `latest/` file had identical hashes before and after. Both shared locks were released; at 21:16:36 UTC the GPU process list was empty and production plus diagnostic timers remained deliberately inactive, following the owner's later stop instruction. The result and free lease were sent directly to Main and CompletionTargetFix.

Earlier failures remain recorded, not converted to successful evidence:

1. An unsafe hard-linked build copy was stopped before GPU use. The production executable matched its deployment receipt; an isolated reflink copy replaced the build target. The unsafe copy was later removed. See the [build-integrity record](completion-loop-20261117-build-integrity.json).
2. The first record adapter used canonical rather than native label keys and failed before any objective. It was replaced with the existing production `native_label_indices` function.
3. An occupied H041 runner lock was refused before GPU work.
4. The first 20-minute baseline limit expired after nine complete batches. All partial files were archived. The completed comparison reused the existing binary, current first with a 60-minute limit, then reran all ten baseline batches with a 45-minute limit. The proposed Rust continuation edit was removed; no rebuild or cohort reduction was used for that rerun.

Only diagnostic builds and the requested ignored no-update CUDA measurement were executed; no general test suite, extraction run, production deployment or restart was performed by this work.

## Files

- [Machine-readable result](completion-loop-20261117.json), SHA256 `133d0b4a1a8fd795bc58482d6e6980be6d84023ee2f552f22f866fe354eaf4f2`.
- Immutable Spark result: `/home/christos/dre-scratch/completion-loop-20261117/result.json`.
- Raw arm reports, batch receipts, frozen cohorts, logs and hashes: `/home/christos/dre-scratch/completion-loop-20261117/`.
- [Measurement protocol](completion-loop-20261117-protocol.json).
