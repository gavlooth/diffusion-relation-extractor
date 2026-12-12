# H024 fixed-checkpoint belief-path results

Exactly four registered evaluations completed at 2026-11-14T14:44:40.960Z. Production was inactive/dead, MainPID0 before and after, with no restart. No mechanism, training or deployment change.

## Computed decisions

Treatment minus reused baseline, signed fixed-target gold logP. Native54 is primary for each arm; ReDocRED40 is decided separately. No pooling or rescue.

| Arm | Cohort | Step3 ΔlogP [95%CI] | Step4 ΔlogP [95%CI] | decide.mjs step4 |
|---|---|---|---|---|
| Q | native | -0.075956 [-0.194823, 0.065307] | -0.052971 [-0.185349, 0.121243] | **KILLED** |
| Q | redocred | -0.222415 [-0.289184, -0.154500] | -0.158115 [-0.228730, -0.084344] | **KILLED** |
| G | native | -0.001465 [-0.012689, 0.010170] | 0.002802 [-0.016217, 0.016534] | **KILLED** |
| G | redocred | 0.075168 [0.057984, 0.092114] | 0.127943 [0.104506, 0.151879] | **SURVIVES** |

Step3 is the first affected readout; step4 includes the changed trajectory. Step3 intervals use the same signed metric/bootstrap code on existing reports, descriptively, not an additional registered verdict. The step4 verdicts above are the original `decide.mjs` outputs.

Q is dropped on both cohorts under its registered positive signature; removing it worsens ReDocRED likelihood. G is dropped on native54 (no measurable positive effect), but **survives separately on ReDocRED40**. This supports a cohort-specific contribution of graph mixing in this saved model, not causal proof, a retrained replacement, or a rescue of the native result. G/ReDocRED still loses likelihood from step2→3→4 (−4.576259→−4.645155→−4.833816); it attenuates rather than removes that later decline.

G/ReDocRED’s observed step4 right/wrong counts increase427/837→447/968, emitted slots2053→2296 and unjudged620→690. F1 changes0.320811→0.317810: descriptive paired Δ−0.003001,95%CI[−0.009941,+0.004668] from these existing reports (40 canonical documents, same2000 resamples/seed), not a registered guardrail or proof of an F1 loss. Likelihood survival is not deployment approval or general benefit. Keep training and deployment unchanged.

## What changed, and what stayed

- **Q:** at actual input depth≥2 (steps3–4), jointly remove every unsupplied relation/token/byte belief contribution to the slot query. This removes own and other-field embedding inputs within a slot, not own-field-only circuit evidence. Exact supplied query components, source and position inputs, graph formulas, circuit evidence strengths/visibility, updates and EMPTY-depth bias remain.
- **G:** at those depths use scalar γ=0 in `v_self + γ·(attention−v_self)`. Slot-local queries/evidence and the rest of the graph computation remain. It removes graph-neighbor message information only: the post-graph current-hidden-slot mean/root construction and shared document circuit root remain, not an independent raw previous-Z summary. Q also leaves this construction in place, with potentially changed hidden inputs.
- Both wrappers reject mixed active-slot depths and ignore padding. Actual extraction initializes all depths0, then advances the whole tensor once per nonterminal pass: calls have depths0,1,2,3. Default/training paths do not select these evaluation methods. Neither arm changes step/draw budgets (K4,40 each). Evaluation adds host depth readback, so timings do not establish causal speedup.
- Temporary D3/D7/D6 permission covered these two evaluation arms only, under the owner’s exact “ok test these hypothesis too”. It is closed; disposable switches and callers are removed. The checkpoint was trained with both paths on.

## First / last side by side (D9)

| Cohort | Arm | F1 step1→4 | Gold logP step1→4 | Report wall s |
|---|---|---|---|---|
| native | baseline (reused) | 0.473282→0.488584 | -5.018110→-5.306086 | 188.813 |
| native | Q | 0.473282→0.463576 | -5.018109→-5.359058 | 333.590 |
| native | G | 0.473282→0.482916 | -5.018110→-5.303285 | 334.356 |
| redocred | baseline (reused) | 0.292316→0.320811 | -4.893730→-4.961760 | 361.342 |
| redocred | Q | 0.292316→0.301491 | -4.893733→-5.119875 | 642.486 |
| redocred | G | 0.292316→0.317810 | -4.893733→-4.833816 | 627.511 |

## Steps3 and4, baseline versus each arm

| Cohort | Arm/step | F1 | Right/wrong/missed | Gold logP | Emitted/unjudged slots |
|---|---|---|---|---|---|
| native | baseline/3 | 0.473934 | 100/35/187 | -5.062883 | 13422/13280 |
| native | baseline/4 | 0.488584 | 107/44/180 | -5.306086 | 13820/13660 |
| native | Q/3 | 0.460094 | 98/41/189 | -5.138839 | 14226/14078 |
| native | Q/4 | 0.463576 | 105/61/182 | -5.359058 | 14548/14372 |
| native | G/3 | 0.489510 | 105/37/182 | -5.064349 | 13468/13318 |
| native | G/4 | 0.482916 | 106/46/181 | -5.303285 | 13873/13711 |
| redocred | baseline/3 | 0.322976 | 395/653/1003 | -4.720323 | 1613/436 |
| redocred | baseline/4 | 0.320811 | 427/837/971 | -4.961760 | 2053/620 |
| redocred | Q/3 | 0.312034 | 398/755/1000 | -4.942738 | 1931/645 |
| redocred | Q/4 | 0.301491 | 445/1109/953 | -5.119875 | 2742/1003 |
| redocred | G/3 | 0.326190 | 411/711/987 | -4.645155 | 1734/468 |
| redocred | G/4 | 0.317810 | 447/968/951 | -4.833816 | 2296/690 |

Right/wrong/missed are deduplicated native judgment triples. Emitted/unjudged are selected slots; unknown endpoints/pairs remain unjudged, including ReDocRED. Distinct raw-fact counts and every source/step total are in the measurements JSON; they are not scored precision over all output.

## Observed prefix drift and admission

Immutable model/manifest, documents/cohorts, full-width seeds, complete gold identities and first-step assigned slots passed hard checks. Before inference, the assistant corrected an unsupported bitwise GPU-prefix gate; that design correction was not a user quotation. Historical fixed-input parity proves only its earlier inspected path. Baselines were reused unchanged with the actual old/new evaluator hashes declared; no fresh full baseline or default parity run was performed.

| Arm/cohort | Changed fact identities / prefix rows | Changed target exposures step1/2 | Max absolute same-target ΔlogP step1/2 | Mean absolute step1/2 | Mean signed step1/2 |
|---|---|---|---|---|---|
| Q/native | 4/23791 | 278/282 of 287 each | 6.580e-5/6.104e-5 | 7.665e-6/8.091e-6 | 9.029e-7/1.318e-6 |
| Q/redocred | 0/1730 | 1384/1382 of 1398 each | 4.223e-3/5.290e-3 | 2.552e-5/2.706e-5 | -3.355e-6/-3.183e-6 |
| G/native | 4/23791 | 280/280 of 287 each | 5.555e-5/4.959e-5 | 8.316e-6/8.632e-6 | 5.804e-8/-6.822e-7 |
| G/redocred | 0/1730 | 1376/1378 of 1398 each | 4.223e-3/5.290e-3 | 2.544e-5/2.717e-5 | -3.287e-6/-3.230e-6 |

Across all arms/cohorts, prefix steps1–2 right/wrong/missed, F1, emitted and unjudged count deltas are all zero. Q/native’s four changed selected identities are unjudged in both reports; no extra inference was used to investigate them. Full differing-row/target/loss summaries and prefix count deltas are retained in compact measurements; full actual/reference differences remain in each raw report’s `diagnostic_parity`. No numerical tolerance, reference rewrite or reflexive inference repeat was used.

## Cost, limits and anything that went wrong

The four report walls sum to 1937.943s; the two held-run windows were 996.780s and 970.767s (1967.547s combined). Build ran 2026-11-14T13:57:55Z–2026-11-14T14:02:49Z, before taking the GPU. The guard-repair build ran 2026-11-14T14:25:52Z–2026-11-14T14:26:18Z, also before the G lock. These include differing cold/JIT/cache/synchronization costs and gold diagnostics; they are not causal speed measurements or new K recommendations. The owner’s continuous production hold started earlier and is not all experiment compute.

- 2000 paired canonical-document resamples, seed20261106, min_effect0. Native54 has53 clusters/51 target-bearing,287 targets; ReDocRED40 has39 target-bearing,1398 targets. Bootstrap covers document sampling conditional on this checkpoint, not checkpoint/seed variability. Cohorts overlap and are not pooled.
- Likelihood is target-weighted, not a uniform document average. The critic’s existing-report inspection found the largest document contributes46 of287 native targets and79 of1398 ReDocRED targets; the registered canonical-document bootstrap keeps these clusters intact.
- One saved checkpoint only, trained with both paths on. No adaptation/retraining, independent checkpoint replication, tensor-state equality measurement, per-arm peak memory or causal speedup was verified. No proposed mechanism or deployment conclusion follows.
- Q/ReDocRED completed all40 documents but initially failed publication because the guard constant omitted the first `d` of the already registered baseline hash. No numerical/model change or inference repeat: corrected CPU validation independently rechecked every checkpoint member, frozen cohort/source/line/record identity, full-width seed/settings, target and assigned slot. Failed envelope SHA `d4369d8a…` remains inadmissible; raw embedded actual-report SHA `b17ea6b3…` is preserved separately. Admitted report SHA `7be17541…` adds diagnostic metadata only; original evaluator header `93bec550…` is unchanged. Validator/G evaluator SHA `728eb26f…`; exact hashes/checks are in recovery provenance. This is a new validated report, not relabeling the failed envelope.
- One premature dry-run refused the not-yet-built evaluator; it used no GPU and produced no scientific report. After the build, the registered plan ran; after the narrow guard repair only the two missing G evaluations ran. No optional test suites, extra baseline or inference arms were run. Any measured prefix differences are disclosed above; no historical numbers were overwritten.

## Commands and evidence

- Registration: 0208caa7; implementation:1995ce2f; Q/native registration pin:d9a71b310d1c25eb9ead9dad118fdb0fbf35777a; recovery implementation:30d359ad; Q/ReDocRED and G pre-continuation provenance:9f419fa1c47082cd5dfc2efddecdd59dd9652a55. Critic approved the four prescribed comparisons; useful attribution, seed-width, fixed-target and one-checkpoint limitations were retained.
- Build: `CARGO_TARGET_DIR=/tmp/dre-h016-source/target CARGO_BUILD_JOBS=10 CARGO_TERM_COLOR=never taskset -c 0-4,10-14 /bin/bash -c 'ulimit -s 16384; exec cargo build --release --features cuda --locked --bin eval_modes'` in `/home/christos/dre-scratch/self-evidence-test-20261114/source`. Evaluator SHA256 `93bec5503af3bba276286bedd3057a7617ba9df627542bf181d91e5dbca92ec5`; reused evaluator `dc614909511bc87f07406867df8bd1e91db36d6389f02955af7225b397b26ebd`.
- Run: `ssh dgx-christos 'cd /home/christos; /home/christos/.bun/bin/bun /home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/run-held.mjs > /home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/runner.stdout.log 2> /home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/runner.stderr.log'`. The wrapper uses `flock -n /tmp/dre-gpu.lock`, `DRE_VALIDATION_DOCUMENT_WORKERS=1`, and registered `runner.mjs --batch /home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/batch.json --service-owned-by-caller`.
- Each decision is the runner’s exact CLI `bun experiments/tools/decide.mjs ENTRY CONTROL TREATMENT --test-index N`, N0=Q/native,1=Q/ReDocRED,2=G/native,3=G/ReDocRED. The Q/ReDocRED CLI used the CPU-recovered report; the other three were runner decisions. Full argv/environment, both wrappers and batches are retained verbatim in measurements provenance and remote `belief-paths/plan.log`.
- Raw reports/decisions/timing/stdout/stderr: `/home/christos/dre-scratch/experiments/H024-belief-paths/test-{0,1,2,3}/`. Compact per-comparison results: `/home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/completed-{0,1,2,3}.json`; aggregate measurements, held service states, build logs and archived disposable scripts are under `/home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/`. The continuation command substitutes `run-held-g.mjs`, `batch-g.json`, `runner-g.stdout.log` and `runner-g.stderr.log` in the first-window command. CPU recovery command was `/home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/bin/eval_modes --admit-belief-failure /home/christos/dre-scratch/self-evidence-test-20261114/group-paired/redocred-baseline.json.failed-evaluation-parity-1794666037-820977799-2919514-0.json --reference /home/christos/dre-scratch/self-evidence-test-20261114/group-paired/redocred-baseline.json --output /home/christos/dre-scratch/self-evidence-test-20261114/belief-paths/recovered-q-redocred.json`.
- [Computed decisions](H024-belief-paths.json); [compact numeric evidence/provenance](H024-belief-paths-measurements.json). No source was merged, deployed or copied into production.
