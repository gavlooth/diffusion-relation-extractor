# H023 fixed-checkpoint result — KILLED

All eight registered arm/cohort evaluations finished at 2026-11-14T12:25:19.755Z. The primary verdict below is computed by `decide.mjs`, not by this report. No secondary arm or single-cohort survivor rescues it. No followup was built, merged or deployed. Production remains stopped by the owner's later instruction, saved5953, inactive/dead PID0; GPU released.

## Computed decisions

Treatment minus baseline K4 step4; signed fixed-target mean gold logP.

| Cohort | Arm | ΔlogP [registered95%CI] | decide.mjs |
|---|---|---|---|
| native54 | depth≥2 PRIMARY | 0.049557 [-0.154352, 0.250391] | **KILLED** |
| ReDocRED40 | depth≥2 | -0.038872 [-0.160261, 0.074426] | **KILLED** |
| native54 | depth≥1 secondary | 0.029656 [-0.175400, 0.234009] | **KILLED** |
| ReDocRED40 | depth≥1 secondary | -0.083365 [-0.205956, 0.029955] | **KILLED** |
| native54 | K1×160 secondary | 0.287976 [0.078926, 0.533629] | **SURVIVES** |
| ReDocRED40 | K1×160 secondary | 0.068030 [-0.024904, 0.158979] | **KILLED** |

At the first affected depth≥2 step3 (unchanged registered inputs/seeds/source prefix), gold logP changes **−0.444003 [−0.677740,−0.231919] native** and **−1.421243 [−1.708413,−1.127682] ReDocRED**: opposite the predicted improvement. Step4 is the propagated trajectory, not a second same-state direct test. No tensor-state identity measurement was made. Early prefix aggregate F1/counts/logP agree (depth≥2 steps1–2; depth≥1 step1); exact input/document/model/gold-target/assigned-slot identities passed. Derived sampled fact outputs are not immutable input gates.

## Behaviour differences (diagnostics, not mechanisms)

- Baseline: ordinary K4,40 draws per step; no intervention.
- Depth≥2: own-field circuit strengths become zero only at input depth≥2 (steps3–4); that field no longer supplies its own circuit soft evidence there. Query/graph formulas, exact supplied fields, visibility and EMPTY-depth bias stay unchanged; later states can differ.
- Depth≥1: the same only from input depth≥1 (steps2–4), secondary.
- K1×160: stops after one circuit step, draws160 once from that step instead of40 at each of four steps; appends the single stratified sample in four≤40 slices without RNG restart. Same total proposal draws, not same compute. Final modal proposal remains at that last/only step; no later feedback/refinement.

Arms2/3 were evaluation-only ablations, NOT proposed mechanisms and not a standing weakening of D3. Their temporary D3/D6 permission is closed; all disposable switches/callers/metadata interfaces were removed. Training, default extraction and deployed source were never changed.

## First / last side by side (D9)

| Cohort | Arm | Steps | F1 first→last | Gold logP first→last | Report wall s |
|---|---|---|---|---|---|
| native | baseline | 1→4 | 0.473282→0.488584 | -5.018110→-5.306086 | 188.813 |
| native | depth2 | 1→4 | 0.473282→0.415301 | -5.018110→-5.256529 | 116.530 |
| native | depth1 | 1→4 | 0.473282→0.394444 | -5.018110→-5.276431 | 139.112 |
| native | draws | 1→1 | 0.461538→0.461538 | -5.018110→-5.018110 | 113.872 |
| redocred | baseline | 1→4 | 0.292316→0.320811 | -4.893730→-4.961760 | 361.342 |
| redocred | depth2 | 1→4 | 0.292316→0.186683 | -4.893730→-5.000631 | 339.917 |
| redocred | depth1 | 1→4 | 0.292316→0.181474 | -4.893730→-5.045125 | 313.394 |
| redocred | draws | 1→1 | 0.292159→0.292159 | -4.893730→-4.893730 | 177.167 |

## Every actual step (all-source totals)

| Cohort | Arm/step | F1 | Right/wrong/missed | Gold logP | Emitted/unjudged slots |
|---|---|---|---|---|---|
| native | baseline/1 | 0.473282 | 93/13/194 | -5.018110 | 11050/10942 |
| native | baseline/2 | 0.449383 | 91/27/196 | -4.920435 | 12741/12615 |
| native | baseline/3 | 0.473934 | 100/35/187 | -5.062883 | 13422/13280 |
| native | baseline/4 | 0.488584 | 107/44/180 | -5.306086 | 13820/13660 |
| native | depth2/1 | 0.473282 | 93/13/194 | -5.018110 | 11050/10942 |
| native | depth2/2 | 0.449383 | 91/27/196 | -4.920435 | 12741/12615 |
| native | depth2/3 | 0.331395 | 57/0/230 | -5.506886 | 4533/4476 |
| native | depth2/4 | 0.415301 | 76/3/211 | -5.256529 | 4280/4201 |
| native | depth1/1 | 0.473282 | 93/13/194 | -5.018110 | 11050/10942 |
| native | depth1/2 | 0.438503 | 82/5/205 | -4.971083 | 9405/9318 |
| native | depth1/3 | 0.336232 | 58/0/229 | -5.339133 | 4774/4716 |
| native | depth1/4 | 0.394444 | 71/2/216 | -5.276431 | 4021/3948 |
| native | draws/1 | 0.461538 | 90/13/197 | -5.018110 | 11374/11269 |
| redocred | baseline/1 | 0.292316 | 272/191/1126 | -4.893730 | 625/107 |
| redocred | baseline/2 | 0.324778 | 348/397/1050 | -4.576255 | 1105/259 |
| redocred | baseline/3 | 0.322976 | 395/653/1003 | -4.720323 | 1613/436 |
| redocred | baseline/4 | 0.320811 | 427/837/971 | -4.961760 | 2053/620 |
| redocred | depth2/1 | 0.292316 | 272/191/1126 | -4.893730 | 625/107 |
| redocred | depth2/2 | 0.324778 | 348/397/1050 | -4.576255 | 1105/259 |
| redocred | depth2/3 | 0.004283 | 3/0/1395 | -6.141566 | 4/1 |
| redocred | depth2/4 | 0.186683 | 150/59/1248 | -5.000631 | 254/30 |
| redocred | depth1/1 | 0.292316 | 272/191/1126 | -4.893730 | 625/107 |
| redocred | depth1/2 | 0.244406 | 213/132/1185 | -4.564234 | 432/58 |
| redocred | depth1/3 | 0.005694 | 4/3/1394 | -5.261377 | 8/1 |
| redocred | depth1/4 | 0.181474 | 144/45/1254 | -5.045125 | 228/27 |
| redocred | draws/1 | 0.292159 | 272/192/1126 | -4.893730 | 626/107 |

Right/wrong/missed are deduplicated native judgment triples; emitted/unjudged are selected slots, not the same units. Unknown endpoints/pairs stay unjudged, even on ReDocRED. Complete per-source, per-step values and paired differences/intervals for every metric are in the measurements JSON; raw document evidence is retained remotely.

## K choice and cost, not a native-only winner

| Cohort | Candidate vs K4 | ΔF1 [report95%CI] | Δgold logP [report95%CI] | Calls/draws per slot |
|---|---|---|---|---|
| native | K1×160 | -0.027046 [-0.082843, 0.014533] | 0.287976 [0.082596, 0.529660] | 1/160 vs4/160 |
| native | saved K2×40 | -0.039202 [-0.083922, 0.001957] | 0.385652 [0.208122, 0.556861] | 2/80 vs4/160 |
| redocred | K1×160 | -0.028652 [-0.050037, -0.006056] | 0.068030 [-0.025990, 0.159496] | 1/160 vs4/160 |
| redocred | saved K2×40 | 0.003967 [-0.013550, 0.021681] | 0.385504 [0.288632, 0.479390] | 2/80 vs4/160 |

K1×160 gives **no extra right facts** over baseline step1 on ReDocRED (272→272; wrong191→192), versus K4 427right/837wrong. Its native logP survivor is the same step1 likelihood, not improved refinement or a mechanism rescue. Matched emitted-count descriptive contrasts:

| Cohort | Emitted matched | K4 right/wrong/unjudged | K1×160 right/wrong/unjudged |
|---|---|---|---|
| native | 11374 | 106/43/11216 | 90/13/11269 |
| redocred | 626 | 269/219/95 | 272/192/107 |

Matched counts rank already-selected slots by exact event probability, with stable identity/slot ties; no new selection, calibrated precision estimate or utility verdict. K2 gives the highest observed fixed-target likelihood on both cohorts and halves calls/draws, but loses16native and79ReDocRED right facts versusK4. Native F1 difference is inconclusive; ReDocRED K2 F1 is comparable within uncertainty. **Recommendation: keep deployed K4 unchanged. Treat K2 only as a future cost/quality candidate, not approved deployment. Do not choose K1 from its native-only likelihood win; it has lower ReDocRED F1 beyond document-bootstrap uncertainty.** Standalone K2 latency and peak GPU memory per arm were not measured. K1 report wall is113.872s native/177.167s ReDocRED versusK4 188.813s/361.342s, with differing warmup/order overhead; not a pure kernel-speed estimate.

Eight successful report walls sum to1750.148s. The six-report window (ending in diagnosed160-draw append failure) was1482.768s; the two-missing-arm window was300.852s. Earlier failed managed attempt paused production622.202s then resumed and advanced5932. Corrected raw-reference failure took245.506s under held stop. Production has remained owner-held since10:32:49.117UTC; that continuous hold includes builds/CPU diagnosis and other workers' GPU windows, not just experiment compute. It does not auto-resume.

## Uncertainty, admission history and checks

- All intervals:2000 paired canonical-document cluster resamples, seed20261106; native54 exposures form53 clusters (51 target-bearing); ReDocRED40 has39 target-bearing. Cohorts overlap; do not pool. Native has only two ReDocRED documents. One checkpoint only;26-checkpoint spread was registered descriptive noise, not independent replication.
- Registered decision CIs come verbatim from `decide.mjs` in the decisions JSON. Report/table CIs use the independent reporting resample ordering, hence slightly different finite-bootstrap endpoints; they never replace registered verdicts.
- Exact prechange/default four-step Tartu fixed-input output parity passed. Full historical live5904 equality did NOT:8selected-fact changes/12identity fields across7documents;51025same-event rows have maxprobability drift2.6272319e−5 and maxlogP2.6369095e−4. The0.03926difference compares different selected events. All54 identities/counts/F1 agree; mean gold logP drift is approximately[−6.03e−8,−3.76e−7,−4.69e−7,−1.25e−6]. Admission was corrected prospectively under existing authorization to paired restored5904 with immutable target/slot gates; no tolerance inflation, adapter or hidden exact-parity assertion.
- First failed reference had been JS-reserialized, changing−0.0 to integer0. Recovered original raw bytes; retained failures are explicitly inadmissible as successful experiment reports. Original live reference has only per-document gold sums, not per-target vectors.
- Diagnosed K1 append invariant was40per call, not160totalcapacity; single160-stratified call retained and sliced for append. Six completed reports reused, only two missing cohorts run. No new hypothesis or silent clamp/resampling. The repair has no remaining caller after diagnostic cleanup and is removed.
- Focused tests already observed: changed branch105pass/1fail; untouchedc3808d27 same command97pass/1fail. The same rolling-budget test is **found, not caused, not fixed**. Typed failure CPU regressions and narrow160draw-index/slice check passed; no broad reruns after owner instruction. No fullnative prechange replay or isolatedK2 timing was performed.

## Registration, commands and evidence

- Entry `H023-self-evidence-feedback`; first preregistration `01cbf87ee6c469129ddbef3674d30a3afc6e1ddc` before natural pin5904 existed. Signed metric tool commit `29111678`. Last pre-missing-arms registration `ad0c38c3`.
- Critic verdict stays **revise**, D3/D6 objection owner-overridden2026-11-14; retained cleaner step3/total step4 distinction, secondary cannot rescue, signed metric, fixed targets and sources/cost limits. Exact original review: ignored `.agents/critic-review.txt`; later technical reviews `.agents/{final-critic-review,group-critic-review}.txt`. Exact owner words and approval history are in the ledger and closed contract record.
- Main six-report invocation: `ssh dgx-christos "/home/christos/.bun/bin/bun /home/christos/dre-scratch/self-evidence-test-20261114/run-held-evaluation.mjs"`; wrapper takes `/tmp/dre-gpu.lock`, invokes `bun source/experiments/tools/runner.mjs --batch batch-all.json --service-owned-by-caller`, with `DRE_VALIDATION_DOCUMENT_WORKERS=1`.
- Missing two invocation: `ssh dgx-christos "/home/christos/.bun/bin/bun /home/christos/dre-scratch/self-evidence-test-20261114/run-draws-held.mjs"`; same lock/runner/env with `--batch batch-draws.json --service-owned-by-caller`. Executed evaluator argv/specification and wrappers are retained in the measurements provenance and pinned history, not active source.
- First four decisions used the CLI form `bun experiments/tools/decide.mjs ENTRY.json CONTROL_REPORT.json TREATMENT_REPORT.json --test-index N`, stdout retained as `group-paired/decision-test-N.json` forN0..3 (native-depth2, ReDocRED-depth2, native-depth1, ReDocRED-depth1). Tests4/5 decisions ran automatically through runner. The actual JSON decisions, report paths and hashes are retained verbatim.
- Focused comparison command on changed/base: `bun test experiments/tools/decide.test.mjs experiments/tools/runner.test.mjs` (base via `bun test --cwd /home/heefoo/Documents/code/diffusion-relation-extractor-loop-base ...`). Logs remain ignored `.agents/{current,base}-focused-tests.log`.
- Durable [computed decisions](H023-self-evidence-feedback.json), [all aggregate/source/step/paired numeric measurements](H023-self-evidence-feedback-measurements.json). Full document-level JSON: remote `/home/christos/dre-scratch/self-evidence-test-20261114/loop-results.json`; six raw reports/tuples and decisions in `group-paired/`; final two raw reports and decisions in `/home/christos/dre-scratch/experiments/H023-self-evidence-feedback/test-{4,5}/`. Raw failure/reference evidence paths and SHA256 inventories are in measurements provenance/ledger.
