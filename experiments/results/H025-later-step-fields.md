# H025 later-step field accounting — KILLED

The registered endpoint guess is **dropped** by `decide.mjs`. On ReDocRED40, graph mixing off recovers relation likelihood, not endpoint likelihood: step4 relation Δ+0.149400 [0.133909,0.164714], endpoints Δ−0.021456 [−0.038793,−0.005728]. Total Δ+0.127943 [0.104506,0.151879]. No new inference or GPU was used.

## What the saved factors mean

`src/train/production_gold_likelihood.rs:115–118,298–336` constructs nested gold-prefix event probabilities. At the fixed step-one training-assigned slot, `training_factor_log_p` is `[R,SS,SE,OS,OE]`: gold relation; subject start given R; subject end given R/SS; object start given R/SS/SE; object end given preceding gold fields. Each endpoint includes raw token **and byte** jointly, integrating legal aliases. Factors telescope to `training_joint_log_p`; the reader checks finite nonpositive factors and additive agreement within `2e−6×max(1,abs(joint))` for Float32 rounding. No adjustment is applied.

R includes EMPTY-versus-fact competition and positive relation identity; these cannot be separated from saved fields. Bytes cannot be separated either. Endpoint part=SS+SE+OS+OE; subject=SS+SE; object=OS+OE. `factor_log_p`/`joint_log_p` instead use each step's best complete-event slot and are not used here. This is order-dependent chain-rule accounting, not independent causal field attribution.

## Breakdown, treatment minus control

Natural-log probability per fixed gold target; 95% paired canonical-document intervals. Baseline rows compare actual steps. G=graph mixing off, Q=belief queries off. All except the registered G/ReDocRED step4 endpoint test are descriptive.

| Cohort/comparison | Joint Δ [95%CI] | Relation Δ [95%CI] | Endpoints Δ [95%CI] |
|---|---|---|---|
| native step2→3 | −.142448 [−.230644,−.051156] | −.046567 [−.083822,−.003050] | −.095881 [−.178481,−.021106] |
| native step3→4 | −.243203 [−.328041,−.152397] | −.062052 [−.096395,−.023379] | −.181152 [−.266547,−.103986] |
| ReDocRED step2→3 | −.144068 [−.192920,−.095507] | −.083088 [−.117018,−.052569] | −.060980 [−.090184,−.031884] |
| ReDocRED step3→4 | −.241436 [−.287347,−.193537] | −.130979 [−.167696,−.099159] | −.110457 [−.140659,−.080140] |
| native G−baseline step3 | −.001465 [−.012689,.010170] | .014199 [−.005945,.037981] | −.015664 [−.043126,.009788] |
| native G−baseline step4 | .002802 [−.016217,.016534] | .027313 [−.003363,.068235] | −.024511 [−.061178,.010201] |
| ReDocRED G−baseline step3 | .075168 [.057984,.092114] | .086835 [.077696,.095733] | −.011667 [−.024725,.000441] |
| ReDocRED G−baseline step4 | .127943 [.104506,.151879] | .149400 [.133909,.164714] | −.021456 [−.038793,−.005728] |
| native Q−baseline step4 | −.052971 [−.185349,.121243] | .020013 [−.059276,.110744] | −.072985 [−.174269,.055539] |
| ReDocRED Q−baseline step4 | −.158115 [−.228730,−.084344] | −.105255 [−.164906,−.051871] | −.052860 [−.090372,−.013377] |

Subject/object contributions for G step4: native subject−.016663 [−.044419,.009625], object−.007849 [−.020260,.007130]; ReDocRED subject−.013654 [−.026047,−.003019], object−.007803 [−.016026,.001518]. Every subject/object interval, step3 Q contrast and component level is in the measurements JSON.

## Few versus many gold targets

Prospective rule: median gold-target count over target-bearing canonical documents, counting each hash once; few≤median, many>median. Zero-target documents excluded; repeated exposures remain together. Native median4:29 few/22 many; ReDocRED median36:20 few/19 many. Component means remain exposure/target-weighted, not equal-document averages.

| Cohort/group/comparison | Relation Δ [95%CI] | Endpoints Δ [95%CI] |
|---|---|---|
| native few step2→3 | −.082007 [−.147030,−.018408] | −.024570 [−.105000,.053708] |
| native many step2→3 | −.032871 [−.078390,.027124] | −.123441 [−.254658,−.030982] |
| native few step3→4 | −.081730 [−.123413,−.041556] | −.103916 [−.187317,−.026003] |
| native many step3→4 | −.054447 [−.098930,.001079] | −.211001 [−.336491,−.114013] |
| native few G step4 | −.000854 [−.007817,.005913] | −.024678 [−.058773,.000022] |
| native many G step4 | .038199 [−.003898,.087032] | −.024447 [−.073046,.024423] |
| ReDocRED few step2→3 | −.074745 [−.112683,−.036437] | −.070492 [−.125695,−.018405] |
| ReDocRED many step2→3 | −.087999 [−.133946,−.047876] | −.055380 [−.089484,−.018926] |
| ReDocRED few step3→4 | −.128111 [−.164067,−.091296] | −.118248 [−.174382,−.064444] |
| ReDocRED many step3→4 | −.132667 [−.182685,−.087705] | −.105872 [−.142436,−.067973] |
| ReDocRED few G step4 | .148916 [.125311,.174421] | −.022390 [−.048946,.000505] |
| ReDocRED many G step4 | .149684 [.129236,.168664] | −.020907 [−.042999,−.000620] |

## First/last context (D9), unchanged reused controls

| Cohort | F1 step1→4 | Gold logP step1→4 |
|---|---|---|
| native54 | .473282→.488584 | −5.018110→−5.306086 |
| ReDocRED40 | .292316→.320811 | −4.893730→−4.961760 |

This accounts for one saved checkpoint trained with graph mixing on. Document uncertainty is not checkpoint/seed uncertainty; cohorts overlap and are not pooled. Historical evaluator drift is disclosed in H024 and cannot establish identical tensor state. Neither this killed guess nor the relation recovery recommends graph removal, retraining or deployment.

## Registration, commands and evidence

- Pre-analysis script/entry commit `4b5a718f`; component metric/tests separate `c5b91f20`; independent critic approval recorded before computation in `08e5bbd4`. Critic approved the narrow accounting question, not causal extraction quality. `bun test experiments/tools/decide.test.mjs`:56 pass,0 fail.
- Remote source `/home/christos/dre-scratch/self-evidence-test-20261114/source`, input reports byte-SHA pinned in ledger. Original raw reports parsed for reading only, never reserialized or copied locally.
- Registered run: `bun experiments/tools/runner.mjs --batch ../later-step-fields/batch.json --service-owned-by-caller`; both actions reuse reports, so no service operation or GPU lock.
- Breakdown: `bun experiments/tools/analyze-later-step-fields.mjs experiments/ledger/H025-later-step-fields.json ../later-step-fields/measurements.json`. Remote Bun `/home/christos/.bun/bin/bun`. Analysis window2026-11-14T16:47:33.187Z–16:47:34.363Z,1.176s; combined SSH runner+analysis command10.56s. Runner computes the same decision through `decide.mjs`; report JSON retains its exact provenance.
- Remote evidence `later-step-fields/{batch.json,runner.log,analysis.log,measurements.json}` and `/home/christos/dre-scratch/experiments/H025-later-step-fields/test-0/`.
- [Computed decision](H025-later-step-fields.json); [all components/splits and free proposal diagnostics](H025-later-step-fields-measurements.json). Unsupported EMPTY split is stated prospectively, not imputed. No new inference, baseline repeat, optional suite, model changes or deployment.
