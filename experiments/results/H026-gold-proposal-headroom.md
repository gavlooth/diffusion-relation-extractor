# H026 checkpoint5904 gold-proposal headroom — KILLED on both cohorts

Exactly two registered evaluations finished2026-11-14T17:22:06.445Z. No missed baseline gold became selected. Production was inactive/dead, MainPID0 before and after **each** run; never started or restarted. No inference failure or repeat, extra arm or baseline evaluation.

## Computed decisions

`decide.mjs`, treatment minus reused control, selected deduplicated native gold triples; 2000 paired canonical-document resamples, seed20261106, min_effect0. Cohorts decided separately, never pooled.

| Cohort | Selected gold baseline→oracle | ΔTP [95%CI] | Recall baseline→oracle | Verdict |
|---|---|---|---|---|
| native54 | 107→102 | −5 [−11,−1] | .372822→.355401 | **KILLED** |
| ReDocRED40 | 427→421 | −6 [−12,−1.975] | .305436→.301144 | **KILLED** |

Both positive headroom signatures fail; the observed TP moves are negative beyond document-bootstrap noise. This is selected headroom under one checkpoint's circuit and constraints, not a claim that proposal generation has no defects. Do not build or deploy a larger sampler on the strength of this test.

## What was tested

Only at final selection, every representable gold raw tuple was offered in every supported slot, deduplicated by slot/raw tuple. Exact raw-event circuit scoring integrated coherent token/byte aliases; EMPTY, duplicate and document constraints remained. Gold did not enter source, soft state, denoiser or physical sampled pool; K4/draws40 sampling and the steps1–3 code path were unchanged. Zero-probability additions would be recorded as unselected, not given fake mass; none occurred.

D8 remained circuit-only. D6's evaluation-only gold shortcut was approved with the owner's exact “ok do 1 2 and fix remaining defects”; the one-arm/two-cohort exception is now closed. H019 was never run, its old checkpoint/approval was not reused or edited. The temporary checkpoint5904 switch/admission scaffolding is removed; training and production source were never changed.

## Right/wrong/missed and outputs

| Cohort | Arm | Right/wrong/missed step1 | Right/wrong/missed step4 | F1 step1→4 | Emitted/unjudged slots step1→4 |
|---|---|---|---|---|---|
| native | baseline | 93/13/194 | 107/44/180 | .473282→.488584 | 11050/10942→13820/13660 |
| native | oracle | 93/13/194 | 102/44/185 | .473282→.471132 | 11051/10943→13820/13665 |
| ReDocRED | baseline | 272/191/1126 | 427/837/971 | .292316→.320811 | 625/107→2053/620 |
| ReDocRED | oracle | 272/191/1126 | 421/838/977 | .292316→.316899 | 625/107→2046/625 |

Distinct raw facts equal emitted slots in these four first/final readouts. Right/wrong/missed are deduplicated judged entity triples, not slots; unknown endpoints/pairs stay unjudged, including ReDocRED. Thus judged F1 is not precision over every emission.

## Where the missed gold went

All287native and1398ReDocRED gold targets were representable. No unsupported/padded owner was used: **0 skipped** in both cohorts;0unrepresentable raw alternatives;0zero-probability additions. Native added97,872positive rows beyond1,456already sampled owner/raw rows (99,328total); ReDocRED added1,464,083beyond9,197 (1,473,280total). Per-slot raw-tuple counts summed over documents are350/4723, not a common tuple count for every document.

| Cohort | Baseline missed | Became selected | Still unselected despite final inventory | Lost to EMPTY | Competing positive fact | Duplicate/ontology selection | Previously selected gold lost |
|---|---|---|---|---|---|---|---|
| native | 180 | 0 | 180 | 62 | 102 | 16 | 5 |
| ReDocRED | 971 | 0 | 971 | 637 | 300 | 34 | 6 |

This partition uses the oracle final-inventory projection: no gold beats own-slot EMPTY; otherwise no slot has gold as its best positive; otherwise final selection. It does **not** reuse `loss_reason=proposal_missing`, which intentionally describes the unchanged physical sampled pool even in the oracle report. No unsupported/zero-probability case needed a special category. Every lost target's baseline/arm projection is retained in measurements. The native loss includes one repeated canonical document exposure; bootstrap keeps those together. Oracle inventory/duplicate/constraint competition can change which previously selected facts survive; the report does not isolate a solver mechanism or prove a causal explanation of those losses.

### Free baseline evidence, extracted before oracle inference

Final decoded-inventory span recall: native530/734=.722071; ReDocRED647/1075=.601860. Gold-pair coverage: native228/282=.808511; ReDocRED802/1102=.727768. These span/pair metrics are final-only in the existing reports; per-step values are not fabricated.

Final retained-inventory loss partition (`stage:<field>`; counts, rate=count/gold):

| Cohort | Gold/output | Pair absent | Pair present, relation absent | Illegal only | Beaten by EMPTY | Beaten by fact | Removed by document selection | Lost after selection |
|---|---|---|---|---|---|---|---|---|
| native | 287/107 | 46 | 41 | 0 | 18 | 59 | 16 | 0 |
| ReDocRED | 1398/427 | 125 | 111 | 0 | 428 | 273 | 34 | 0 |

Per-step baseline gold projection (a different precedence: any-slot gold odds and best-positive checks, not the retained-inventory closest-winner partition):

| Cohort/step | Selected | Proposal missing | Does not beat EMPTY | Another positive higher | Duplicate/ontology |
|---|---|---|---|---|---|
| native/1 | 93 | 108 | 39 | 32 | 15 |
| native/2 | 91 | 97 | 28 | 51 | 20 |
| native/3 | 100 | 90 | 21 | 53 | 23 |
| native/4 | 107 | 87 | 19 | 58 | 16 |
| ReDocRED/1 | 272 | 372 | 710 | 38 | 6 |
| ReDocRED/2 | 348 | 290 | 609 | 129 | 22 |
| ReDocRED/3 | 395 | 253 | 531 | 197 | 22 |
| ReDocRED/4 | 427 | 236 | 446 | 255 | 34 |

The missing proposals were real, but offering all gold did not recover a selected target under this final circuit/selection procedure.

## Gold logP and measured prefix drift (D9)

| Cohort/arm | Fixed-target gold logP step1→4 | Step4 oracle−baseline Δ [95%CI] |
|---|---|---|
| native baseline | −5.018110→−5.306086 | — |
| native oracle | −5.018109→−5.306086 | +6.650e−7 [−7.847e−7,+2.098e−6] |
| ReDocRED baseline | −4.893730→−4.961760 | — |
| ReDocRED oracle | −4.893758→−4.961796 | −3.680e−5 [−1.123e−4,+2.358e−6] |

Gold logP is **not bitwise unchanged**. These are descriptive unchanged-check measurements, not another registered signature. Immutable checkpoint/manifest, ordered cohort/document records, full-width seeds, complete gold identities and step-one assigned slots passed hard checks. Derived probabilities and selected prefixes were measured, not admission gates. No reference JSON was rewritten.

| Cohort | Changed selected prefix identities step1/2/3 | Mean signed same-target logP Δ step1/2/3/4 | Max absolute Δ step1/2/3/4 |
|---|---|---|---|
| native | 3/2/1 (11051/12741/13422 compared slots) | +1.332e−6/+1.508e−6/+1.634e−6/+6.650e−7 | 4.959e−5/5.531e−5/4.768e−5/6.247e−5 |
| ReDocRED | 0/0/0 (625/1105/1613 slots) | −2.812e−5/−2.922e−5/−3.402e−5/−3.680e−5 | .023572/.027242/.034378/.036887 |

Prefix judged right/wrong/missed and F1 are unchanged. Native step1 has one additional unjudged emission; other prefix emitted totals agree. ReDocRED's largest drift at every step is **ROKETSAN**, target[18,0,188], fixed slot8: step4−3.942322→−3.979209. CPU inspection located and retained this material difference; it was not hidden, tolerance-gated, “repaired” or followed by extra inference. It exceeds earlier H024 maximum drift. Tensor-state equality and the numerical cause were not established; do not attribute the TP changes solely to adding proposals. No positive headroom appeared despite this limitation.

## Cost, limits and anything that went wrong

- Report walls: native575.912s, ReDocRED1333.127s, sum1909.040s. GPU-locked wrapper windows16:49:44–16:59:34 (590s),16:59:41–17:22:09 (1348s), sum1938s. Full SSH wrapper wall1958.32s includes planning/gaps. Build16:47:42–16:48:24, before either lock. Not a causal-speed comparison: old baseline walls188.813/361.342s used another evaluator/cache/diagnostic workload; the oracle scored97,872/1,464,083extra rows.
- Both before/after service records: `ActiveState=inactive`, `SubState=dead`, `MainPID=0`. Production saved5953 remains owner-held stopped; no start/restart or deployment.
- One checkpoint trained without this arm; document bootstrap is not checkpoint/seed replication. Native54=53canonical clusters; ReDocRED40=40 (39target-bearing for likelihood). Overlapping cohorts are not pooled.
- Critic's unsupported `--experiment-entry` finding was corrected **before** inference. No failed scientific artifacts, repeated baselines, optional suites or extra inference. The focused component-tool tests were56pass/0fail; CUDA build succeeded. No post-cleanup build/test was run because source was restored to base.
- Remote retirement initially refused to overwrite the runner-generated untracked H025 decision. It was preserved as `later-step-fields/source-decisions-before-cleanup.json` (H026's counterpart likewise preserved), then the fast-forward completed. No report bytes or inference changed. Own binary was removed; wrappers/batches archived in `proposal-headroom/retired-evaluation-scripts.tar.gz`. Local and remote isolated source returned to the pre-diagnostic base; no source retirement check required GPU.
- Not verified: identical tensor states, exact numerical cause of ROKETSAN drift, independent checkpoint/seed replication, per-arm peak GPU memory, isolated solver/fallback contribution, causal latency, retraining or deployment benefit. A diagnostic is not a mechanism or deployment recommendation.

## Registration, commands and evidence

- New registration08e5bbd4; reviewed command correction/evaluator source e9252d5f; exact built-evaluator pin17f10f71 before inference. EvaluatorSHA256 `b1e438c6a1bfda0011ac4d723d621d93e3abfaa56c6d5e96976dc0776e2b0a3b`; control evaluator `dc614909511bc87f07406867df8bd1e91db36d6389f02955af7225b397b26ebd`. Model `99f88cc819f6544396b13355756c4975dba9e483757c1f55217143bddae59eb3`, manifest `0cd1adc42f31a87ce386f7508ba31baa7967d756271192e430db7db22384c224`.
- Build in remote isolated `source`: `CARGO_TARGET_DIR=/tmp/dre-h016-source/target CARGO_BUILD_JOBS=10 CARGO_TERM_COLOR=never taskset -c 0-4,10-14 /bin/bash -c 'ulimit -s 16384; exec cargo build --release --features cuda --locked --bin eval_modes'`.
- Run: `ssh dgx-christos 'bash /home/christos/dre-scratch/self-evidence-test-20261114/proposal-headroom/run-held.sh'`. Wrapper uses **waiting** `flock 9` on `/tmp/dre-gpu.lock` separately per cohort, `DRE_VALIDATION_DOCUMENT_WORKERS=1`, registered `runner.mjs --batch .../batch-{native,redocred}.json --service-owned-by-caller`, with before/after inactive guards and no restart.
- Exact evaluator argv/environment, wrapper, batches, timing and service files are embedded verbatim in measurements `execution`. Decisions are unmodified runner CLI outputs: `bun experiments/tools/decide.mjs ENTRY CONTROL TREATMENT --test-index N`,N0native/N1ReDocRED.
- Accounting: `bun experiments/tools/analyze-proposal-headroom.mjs experiments/ledger/H026-gold-proposal-headroom.json ../proposal-headroom/measurements.json` (remote `/home/christos/.bun/bin/bun`, isolated source working directory). CPU-only follow-on added largest-drift/lost-target detail; it did not rerun inference or replace registered decisions.
- Raw reports, tuple sidecars, decisions, action/timing/stdout/stderr: `/home/christos/dre-scratch/experiments/H026-gold-proposal-headroom/test-{0,1}/`. Compact evidence, original scripts and build logs: `/home/christos/dre-scratch/self-evidence-test-20261114/proposal-headroom/`. Original controls/input checkpoint stay unchanged; raw reports never copied locally or reserialized.
- [Computed decisions](H026-gold-proposal-headroom.json); [all measurements/provenance](H026-gold-proposal-headroom-measurements.json); [earlier CPU field result and free baseline diagnostics](H025-later-step-fields.md).
