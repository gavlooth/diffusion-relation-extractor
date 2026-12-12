# H031: three extraction steps — KILLED

2026-11-15. Same frozen checkpoint at update **6768**, native54 exposures/53 canonical-document clusters. Four required CUDA behavior checks **PASS** once each. One true K3-final evaluation; existing ordinary K4 validation reused, not rerun. Training, model and Adam bytes unchanged.

## Registered result

Wrong facts **40 → 37**, paired delta **−3**, 95% CI **[−9, 0]**: insufficient signal for the registered strictly significant wrong-fact reduction. F1 **53.0337% → 53.3937%**, delta **+0.360 percentage points**, 95% CI **[−1.886, +2.603]**; F1 guardrail did not fail. Bootstrap: 2000 resamples, seed20261106. The computed verdict remains **KILLED**. This is **not evidence that K3 harms quality**. No new threshold, recall gate, protocol change, retry or deployment follows.

## First and last readout together

| Frozen arm | First step: right / wrong / missed; F1; gold logP | Last step: right / wrong / missed; F1; gold logP |
|---|---|---|
| K4 control | 1: 108 / 16 / 179; 52.5547%; −5.030114 | 4: 118 / 40 / 169; 53.0337%; −5.545785 |
| K3 treatment | 1: 108 / 16 / 179; 52.5547%; −5.030121 | 3: 118 / 37 / 169; 53.3937%; −5.221759 |

The same287 fixed gold targets are used in each row. **Refinement harms fixed-target gold likelihood in both arms**, despite the small F1 increase: K4 −5.030114 → −5.545785; K3 −5.030121 → −5.221759. K3-final is less harmful than K4-final, not improving likelihood over its own first step. First-step mean numeric difference is −0.000006444; count/target totals agree, but archived per-target/slot assignment identities are absent and cannot be asserted equal.

Final emitted/distinct/unjudged counts: K4 **13857 / 13857 / 13688**, K3 **13658 / 13658 / 13494**. ReDFM gains4 right facts, SReDFM loses4, ReDocRED loses3 wrong facts, KLUE judged counts unchanged. Unknown facts remain unjudged; fewer judged wrong facts is not complete correctness.

## Gain, cost and limits

The structural saving is **one fewer circuit call and advance**, with stochastic proposals160 →120. Training remains four input depths with unchanged tensors/Adam. No runtime gain was demonstrated: K4 ordinary validation110.388s (extraction-document sum76.554s), K3 standalone evaluation299.199s process/298.690s report wall (mode227.247s; extraction-document sum184.931s). Cold/JIT and unequal standalone/embedded diagnostic scopes prevent causal speed comparisons. Evaluator-only peak memory was not recorded in either arm; allocation limits/lifetime training peaks are not measurements. Document-bootstrap uncertainty does not cover checkpoint/seed variation.

## Preserved evidence and operations

Remote root: `/home/christos/dre-scratch/triplet-runs/soft-diffusion-three-steps-20261115-993f1b1f/evidence`.

- Frozen `frozen/receipt.json`: SHA256 `7bc99036ee98ef04c35f7122b903c5f0b207a9a0b1c5718172007042fed1dea8`.
- Four actual CUDA passes `gpu-checks.json`: `6886796855a033c2898a303ee0d4b539d386e89eb018a25277c7fb8871d7cef3`.
- One native54 treatment `h031-raw/report.json`: `9ee04dbaede39b4f7031748f88a99ac9facb9e7c0ded1fe81758650a13af6880`.
- Decision `/home/christos/dre-scratch/experiments/H031-three-extraction-steps/test-0/decision.json`: `6e412ef19bbb4b7bb1e09889b5452dab7837bdf3f040704c62095f4e09281ed6`; copied unchanged to the adjacent tracked JSON.
- Comparison `…/H031-three-extraction-steps/cutover/comparison.json`: `035e1c141d020046f049e16241f7fcc15549f906943928ba44e73efd4dd82667`.

Native source993f1b1f remains separate from original operatorcd1225a6 and repaired offline analyzer05d833a5. The original consumer wrongly expected string`full` instead of the native diagnostic object. Its failed receipt remains at `/home/christos/dre-scratch/three-steps-build-993f1b1f-20261115/release-contract.json.compare-failure-1794757086287-422952.json`, SHA256 `9a951bce672c1fb1a223b0bd762fa7adb19260ac64c9f7ec828b11af556e8adb`. Strict object-schema repair and one6/6 CPU test run preceded offline normalization/registered decision only; no second inference or new registration. Analyzer provenance is `…/three-steps-build-993f1b1f-20261115/offline-analysis-05d833a5.json`, SHA256 `39b0e7728a479dc63332e365c9c0c8f9cc0809e556d0004a3fd6f05e3aebb265`.

Runtime freeze was6768; verified unchanged original production resumed from that exact recovery point, active/runningPID424752 with both timers restored in the recovery receipt. A single parent-requested read-only recovery verification at **2026-11-15T15:55:11.480–15:55:11.505Z** then observed the same original e5afc725 executable/options, active/runningPID424752 and both timersactive/waiting. Original options SHA256`adc7a02bb59d6a2788e79a733439af9967ba661a6b7c970ce5e4dacfb16f7754` remained unchanged; output still names the original run. Latest completed update **6783**, loss **2.4605923518538475**, gradient norm **17.942971488303662**, both finite, proves continuation after6768. No validation, restart or test was triggered. Experiment branch/evidence remain; **no deployment, retry or new GPU work**. Original K4 training is unchanged. Viewer/source compatibility is separate parent work; this experiment makes no visualization changes.

## Within-arm first-to-last uncertainty (D9)

Derived **offline** from the retained per-document rows using the existing `decide.mjs::decide` canonical-document ratio-of-sums bootstrap, seed20261106/2000 resamples. All repeated exposures stay together: **54 exposures, 53 canonical clusters**, not54 independent documents. These are diagnostic numeric queries only; no new registration, experimental verdict, quality probe or gate.

| Frozen arm | First → last F1 | F1 delta, percentage points (95% CI) | First → last gold logP | Gold logP delta (95% CI) |
|---|---|---|---|---|
| K4 steps1→4 | 52.5547% →53.0337% | +0.479 [−2.553,+3.760] | −5.030114 →−5.545785 | −0.515671 [−0.807864,−0.225889] |
| K3 steps1→3 | 52.5547% →53.3937% | +0.839 [−1.800,+3.832] | −5.030121 →−5.221759 | −0.191638 [−0.408429,+0.023624] |

K4 likelihood harm excludes zero in this conditional document interval; K3's harmful point change does not. Neither F1 refinement interval excludes zero. Gold intervals are **conditional on the archived fixed-target aggregation**; missing target/slot identities mean no assignment-identity proof. Checkpoint/seed uncertainty and unequal/cold inference-cost caveats remain. Full precision is in the adjacent `H031-three-extraction-steps-refinement.json`; the original H031 **KILLED** decision is unchanged.
