# Restore soft-masked diffusion in the relation head

## Plan (2026-11-11)

**Why.** The head stopped being diffusion between 2026-10-29 and 2026-11-02: training never shows a corrupted gold state, each slot only receives its own detached marginals, slots do not see each other, and a separate tuple MLP decides the output. Measured on the production mean: gold log-probability at round 1 equals round 10 within 0.1 nat while rounds take 54% of update time. The contract, its two sources (soft masking, Codpula), the owner's decisions and the history are in [docs/references/soft_diffusion.md](docs/references/soft_diffusion.md); `AGENTS.md` makes it binding. The ranked candidates in the bottleneck search below are superseded where they assume the tuple scorer stays.

**Target (contract D1–D10).** Each field of each slot carries a distribution `Z` and a visibility `ρ ∈ [0,1]`. The denoiser reads `(1−ρ)·mask + ρ·ΣZ·E` per field and the other slots' states; the Codpula circuit gives the joint over the fields under soft evidence tied to `ρ`. Training corrupts gold into such states and trains the gold likelihood of the hidden part in two passes (first without gradient). Extraction runs K steps from all-hidden and reads facts from the circuit at the last step.

**Mechanisms this replaces (deleted at cutover, not kept as options).**
- Ten identical rounds trained on all-round gold likelihood under the slot's own evidence, and the random gold-relation exposure in training (`set_relation_gold`).
- The three signed-strength networks and zero-initialized field gates; visibility `ρ` sets both the query mixture and the evidence strength.
- The sampled candidate pool, the final tuple MLP with its pair-context input and replay, and document selection by MLP score.
- Self-only edges for slots with unknown endpoints in the slot graph.

**Kept.** Encoder, relation-definition encoding, H2 span prior, pointer heads, the Codpula circuit with its document latent and exact conditional queries (`CircuitEvidence`, `CircuitCall::weighted`), slot planning, gold-to-slot matching, same-entity linker, evaluation and diagnostics. The current checkpoint's weights for these are migrated; new inputs start at zero effect.

**Steps.**

| # | Step | Result that must be seen | Cost |
|---|---|---|---|
| 1 | Design chosen under the owner's delegation: "Baseline design" in the reference note (visibility from state entropy, mixture input, evidence strength from visibility, all-slot graph, two-pass corrupted-gold training, K = 4 steps, circuit-scored output). `docs/SPEC.md` and `docs/triplet_diffusion_design.md` are rewritten at cutover | Done 2026-11-11 | No GPU |
| 2 | Head core in `crates/dre-relations`: state, visibility, query mixture, evidence from state, all-slot graph, step and advance; old signed-strength feedback and gold-relation exposure removed | Unit tests: no state reproduces the all-hidden model exactly; a sharp true state acts like supplied evidence | CPU |
| 3 | Synthetic signature test (CPU, small head trained with the two-pass corrupted-gold objective): one slot's answer depends on another slot's field | Last step beats first step and shown fields raise the likelihood of hidden ones; permanent check for D9 | CPU, minutes |
| 4 | Training objective: assign gold to slots from an all-hidden pass, draw a noise level, corrupt gold into states (hidden, partly visible, softened, wrong value), first pass without gradient, second pass with gradient, noise-weighted gold likelihood of the hidden part | Step 2's test passes; finite gradients on real batches | Estimate: one gradient pass and two without, against ten gradient rounds today |
| 5 | Reverse process and output: K steps with the S0 baseline update, facts and EMPTY from the circuit at the last step; delete pool, tuple MLP and document selection by MLP score | Extraction runs end to end on real documents; primary metrics computed without the scorer | — |
| 6 | Validation reports D9: first- and last-step gold log-probability and F1, and gold log-probability with k true fields shown; deploy gate reads them | Report fields present; gate refuses a head whose last step does not beat its first | Small |
| 7 | Ledger entry with critic review, then a paired training probe from the migrated production mean | Signature first: reveal gain and last-step-over-first-step gold log-probability above their bootstrap intervals. F1 is judged only after the registered adaptation window | GPU: probe of tens of updates, then the window |
| 8 | Cut over production training when step 7 survives; choose K from measured gain per step | 216-document comparison against the production mean, averaged over the window | GPU |
| 9 | Enhancements, one ledger entry each, in this order: dependence-aware visibility from exact circuit influence; learned revision trained on the model's own states | Each must add to D9 or F1 beyond noise for its cost | — |

**Risks.**
- Within one slot the circuit already conditions each field on the earlier ones, so the gain has to come from re-reading the source with a partly filled hypothesis and from other slots' states. If step 7 shows no reveal gain, the design is wrong, not under-trained.
- Without the tuple MLP, slots on partially labeled sources have no target for EMPTY and will emit a fact almost always (96.6% of slots prefer a fact today). Cross-slot visibility can remove repeats but not unrated extra facts; the registered H003 idea (EMPTY regularization for spare slots) becomes necessary rather than optional.
- Gold-to-slot matching uses an all-hidden pass; if matching is unstable between updates the corrupted targets move. Measure assignment stability in step 4.

**Decided under delegation.** Old-head production training keeps running until cutover; probes pause it through the runner.

# Correct dataset labels and continue sustained training

## Current state (2026-11-09)

**Component bottleneck search (2026-11-11).** Validation F1 has been flat at about 35% (single readings 28–42%) for 840 updates of run-1823b while training losses fell about 8%, so more of the same training is not the next step. Goal: find which part limits quality — the encoder body, the H2 span prior, the circuit's proposal factors (relation leaf, subject start, conditional span pointers, draw budget, recurrence), the final scorer MLP, EMPTY abstention or document selection — before changing any of them. Each step measures a component's recoverable gold triples; only the top-ranked component gets a ledger idea.

Measured so far, offline from existing reports (production mean model `fc664f0d…`, native-216, 1,409 gold):

| Where gold is lost | Gold | Component |
|---|---:|---|
| Output | 500 | — |
| Entity pair never in retained pool | 347 | Span proposal or pairing in the circuit |
| Pair in pool, gold relation never proposed | 236 | Circuit relation factor |
| In pool, loses its closest slot to an unscored candidate (non-entity span or unrated pair) | 304 | Scorer, or partial annotation |
| Loses to another gold triple in the same slot | 41 | Slot capacity |
| Loses to a wrong rated pair or relation | 31 | Scorer discrimination |
| Loses to EMPTY | 24 | Abstention |
| Removed by document selection | 0 | Not a bottleneck |

(The four loss rows classify each in-pool gold triple by its closest slot under independent per-slot winners, so they sum to 400 rather than the 326 final losses: document selection still outputs 74 of them. Script and output: Spark `experiments/evidence/component-attribution/`.) Other facts: 37% of circuit draws are invalid in every round; round-10 training NLL is only 3% below round 1, so nine extra rounds barely change the circuit's likelihood; the encoder is trained (`freeze_encoder: false`); every update is clipped (gradient norm about 20 against 1). The scorer emits a fact in 95% of slots, but shifting EMPTY's score did not help at checkpoint 1680.

Steps, cheapest first:

1. **Gold-entity counterfactual — done 2026-11-11** (pause 16.7 minutes). `eval_modes --modes all` on the production mean; proposed mode reproduced the earlier report exactly (TP/FP/FN 500/564/909). Gold-entity mode skips 50 documents whose provided mentions belong to several entities, so both modes are compared on the same 166 documents (1,112 gold):

   | Same 166 documents | Proposed spans | Gold spans | Change |
   |---|---:|---:|---:|
   | TP (recall) | 402 (36.2%) | 561 (50.4%) | +159 |
   | FP (ReDocRED only) | 564 | 1,209 | +645 |
   | Pair never in pool | 257 | 58 | −199 |
   | Gold relation never proposed | 185 | 143 | −42 |
   | Beaten in its slot by another fact | 245 | 296 | +51 |
   | Beaten by EMPTY | 23 | 54 | +31 |

   Span proposal accounts for 159 of 710 missed triples (22%). With perfect spans, 350 of the remaining 551 misses lose at the scorer and 143 are never proposed with the gold relation by the circuit's relation factor. By closest slot, gold-span losses are mostly to unrated pairs between annotated entities on SREDFM (224) and to wrong rated pairs, other gold triples and EMPTY on ReDocRED (52, 37, 34). Exact ReDocRED precision falls 21.7% → 13.3% because outputs now land on real entity pairs: the scorer cannot tell true from false relations between real entities. Report: Spark `experiments/evidence/component-attribution/step1-gold-entities-216/`.

   Distance check (offline, same report): with gold spans, the chance that an in-pool gold triple wins its slot is 61% when the closest subject and object mentions are under 100 bytes apart, 42–45% at 100–999 bytes and 6% at 1,000 bytes or more; 41% of gold triples are at least 100 bytes apart. Proposed mode shows the same drop, plus pool coverage falling from 66% to 46% (14% beyond 1,000 bytes). The encoder's local attention covers 24 tokens plus 16 relay keys, and the scorer's pair context uses 24-token flanks, so long-range pair evidence is a candidate limit in both the body and the scorer. The effect is mixed with source and document length; step 2 and the body probe must separate them. Script: `distance-attribution.mjs` beside the reports.
2. **Gold-factor likelihood — done 2026-11-11.** Teacher-forced chain-rule factors of each gold triple at its most probable slot, from the same 216-document extraction (primary counts unchanged, 500/564/909; diagnostic cost 254 s). Mean log-probability per factor at round 10:

   | Gold triples | n | Relation | Subject start | Subject end | Object start | Object end | Joint | Chance drawn in 160 draws |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | Never in pool | 583 | −3.97 | −2.44 | −2.11 | −2.06 | −1.87 | −12.45 | 5% |
   | In pool, loses slot | 400 | −1.80 | −0.83 | −0.65 | −0.66 | −0.58 | −4.53 | 71% |
   | Wins its slot | 426 | −0.42 | −0.32 | −0.24 | −0.23 | −0.18 | −1.38 | 99% |

   - Pool-absent gold is a circuit modelling failure, not a draw-budget one: the circuit gives it about 4·10⁻⁶, so even several times more draws would rarely reach it. The relation factor is the largest single loss (median gold rank 7–8 among SREDFM's 401 classes); the four span factors together lose twice as much. With gold spans (step 1) the circuit's relation factor alone still drops 143 triples.
   - **Recurrence does nothing measurable:** every factor's log-probability at round 1 equals round 10 within 0.1 nat, for winners, losers and absent gold alike. Nine of ten rounds add cost (each round runs the full head) but not likelihood; the pool gains only from extra draws.
   - Validation joint NLL (training formula) is 0.63 against 0.44 on training batches for the same checkpoints (SREDFM 0.73, ReDocRED 0.53, REDFM 0.45). Training batches are documents not yet trained on (21.6 M tokens consumed from a 34 GB corpus), so this gap reflects the source mix or a train/validation shift, not memorization (inference; per-source training NLL is not logged).
3. **What beats in-pool gold — done 2026-11-11** (302 triples beaten by another fact): a wrong-boundary span of the same entity 89, plus 31 overlapping another entity's mention; the same entity pair with a wrong relation 80; another gold triple 30; an unrated pair of annotated entities 26; a non-entity span 27; a wrong rated pair 19. Boundary discrimination (40%) and relation choice for the right pair (26%) dominate scorer losses; partial annotation explains at most 18%.
4. **Body probe — done 2026-11-11** (exports 12 minutes inside the step-2 pause; probe 111 minutes on the slow CPU cores). Encoder states of the production mean, mean-pooled over every mention of each gold entity, feed a one-layer probe trained on 3,001 ReDocRED training documents; it classifies relations between gold entities.

   | ReDocRED, gold entities | Precision | Recall | F1 |
   |---|---:|---:|---:|
   | Model, gold-entity mode, 8 native-216 documents | 13.3% | 51.8% | 0.211 |
   | Frozen-body probe, same 8 documents (3 seeds) | 56.0% | 29.7% | 0.388 [0.362, 0.413] |
   | Frozen-body probe, all 497 validation documents | 52.7% | 34.1% | 0.413 [0.405, 0.419] |
   | Entity-type label prior, all 497 documents | | | 0.184 |

   Probe F1 by mention gap on all 497 documents: 0.44 under 100 bytes, 0.38 at 100–299, 0.40 at 300–999 and 0.33 at 1,000 bytes or more. The body's entity features carry enough evidence for nearly twice the model's F1 between real entities, and that evidence degrades only mildly with distance, while the model's slot wins collapse (61% → 6%). **The head loses information the body has.** The probe's advantage comes from two things the head lacks: entity-level pooling across all mentions (the head scores single mention spans) and a calibrated per-pair decision. The body is not the first limit, though its frozen-probe level (0.41) is far below published ReDocRED systems on pretrained encoders (about 0.8), so it becomes the limit once the head is fixed (inference).

**Ranked candidates (2026-11-11).** Recoverable gold is counted on the 216-document diagnostics; costs are estimates unless marked measured.

| Rank | Component and change | Evidence of headroom | Cost | Cheapest next test |
|---:|---|---|---|---|
| 1 | **Head pair decision:** give the final scorer an entity-level pair signal pooled over linked mentions (the existing same-entity linker supplies clusters) | Frozen-body probe 0.39 vs model 0.21 F1 on the same documents; 80 same-pair wrong-relation and 120 boundary losses; long-range collapse | New scorer input and training; moderate | Offline: gate the model's ReDocRED outputs with the probe's pair probabilities; needs per-pair probe predictions saved and more ReDocRED validation documents than native-216's 8 |
| 2 | **Recurrence cost:** 1–2 rounds with the same total draws instead of 10 rounds | Round 1 likelihood equals round 10 within 0.1 nat (measured) | Measured: rounds take 54% of update time (forward 39%, backward 15%), and round 10 alone carries the scorer; dropping rounds 2–9 saves roughly a third of training time (estimate); draws per round are a compile-time constant (16) today | Inference-only: draw 160 proposals in round 1 and skip rounds 2–9 on the fixed checkpoint; compare pool coverage and F1 with the paired runner |
| 3 | **Span proposal factors** (subject/object start and end) | Gold spans recover 159 of 710 misses (22%); span factors lose 8.5 of 12.4 nats on pool-absent gold | Model change; unknown | Factor-level: which span factor fails by source and width, from the step-2 report |
| 4 | **Circuit relation factor** | 143 triples never proposed with the gold relation even with gold spans; median gold rank 7–8 on SREDFM | Model change; unknown | Same report: relation-rank by source and by relation frequency |
| 5 | **Body** | Not first: the head discards evidence the body has | Large (new or pretrained encoder) | After rank 1; repeat the probe with a pretrained multilingual encoder to measure its ceiling |

Not bottlenecks: document selection (0 losses), EMPTY abstention (24 losses; an offset sweep did not help at 1680), draw budget for absent gold (5% chance at 160 draws). Train/validation shift (validation NLL 0.63 vs training 0.44) is unresolved and needs per-source training NLL.

Diagnostic pauses use `experiments/tools/diagnostic-eval.mjs`, which shares the runner's lock, GPU lock, rolling pause budget and restart path, and never produces an experiment verdict. Measured pauses: 16.7 and 25.4 minutes. Evidence: Spark `experiments/evidence/component-attribution/` (reports, analysis scripts, binaries with SHA256SUMS, probe exports and `body-probe/result.json`).

**Checked training mistakes (2026-11-10).** H011 collected outputs from46 decontaminated training documents and checked600 predictions twice with the cheap judge:31 supported,500 wrong,69 uncertain. This yielded449 new exact false assertions; existing positive coverage stayed98. The registered availability comparison survived:449 additional covered mistakes, paired95% interval[401,499]. This is label availability, not a measured extraction improvement. Collection paused training3.3995 minutes; judging took343.686 seconds and1,299,008 input/58,639 output tokens. Dollar cost is unavailable.

**ROI-first plan (2026-11-10).** The hours-long H012 comparison is withdrawn. Both versions completed six updates and are saved at step 2021. The 449 checked negatives affected all six treatment updates; losses and gradients were finite. Better predictions have not been demonstrated. Production remains unchanged.

| Option | What it can establish | Additional GPU cost | Decision |
|---|---|---|---|
| Read the saved six-update evidence | Labels reached the loss; not extraction quality | None | Completed |
| Existing 54-document validation on both saved models, reusing already checked assertions | A small held-out usefulness signal without more training | Actual pause 5.7228 minutes | H013 stopped after control: scoring filename error; no paired result, no retry queued |
| Finish 52 updates per version and the full 216-document evaluation/audit | More expensive quality comparison before any cheap benefit evidence | Hours | Withdrawn |

H013 completed control inference but failed while reading its tuple sidecar because the scoring wrapper used the wrong filename. Treatment never ran, so no improvement or regression is established. Corrected the path and verified the full CLI with CPU-only replay of real saved files, without another GPU pause. Original production resumed and completed update2470. H013 is withdrawn; stop here without more training, judging or automatic retry. Preserve the two saved models and raw evidence. The original hours-long H012 comparison remains withdrawn.

**Production.** Training resumed at 05:42 UTC from checkpoint 1823 in run root `run-1823b`, on this branch at `811e2fb0`: the exact source that trained 1823 (`2bb0f9bd`; rebuilt `prod_train` and `eval_modes` byte-identical to the deployed ones) plus allocator page cleanup after each optimizer step, shared relation definitions in evaluation, the experiment protocol and tools, GPU test fixes, and the integration suite. Settings are 1823's recorded options unchanged (validation every 24 updates); only the output root differs. The deploy gate passed the integration suite in 191 s; update 1824 was saved and checked at 05:59 UTC.

**Why the revert.** Every continuation from 1823 looked worse on single checkpoints, and later changes (swap negatives, the conditional-span architecture, H004 left live, H006) were judged on single checkpoints against 1823, a best-of choice on a noisy 54-document validation. The commit audit (`.agents/commit-audit.md`, local) kept only infrastructure with measured gains.

**Training swings, not steady decline.** On native-216, paired against 1823, the clean continuation measured 1946 −0.035, 1968 +0.008 [−0.021, +0.039], 2009 −0.041, 2074 −0.002 [−0.024, +0.022]. Learning rate was 94% of peak at 1823 and every update was clipped (raw gradient norm 17–20 against 1).

**Weight averaging (production model).** The element-wise mean of 1823, 1968 and 2074 scores F1 .412, **+0.043 [+0.025, +0.068]** over 1823. Tool: `src/bin/average_weights.rs`. [H009](experiments/ledger/H009-trajectory-weight-average.json) results: on the 784 native-1000 documents outside native-216 that mean beats 1823 by **+0.041 [+0.031, +0.053]**; in the new run, the registered five-checkpoint mean of 1823–1919 beats raw 1919 by +0.071 [+0.048, +0.096] and 1823 by +0.042 [+0.022, +0.066]; the mean of 1919–2015 beats 1823 by **+0.035 [+0.015, +0.058]** (F1 .404) but raw 2015 (.396) only by +0.008 [−0.011, +0.031]. The registered all-four gate is therefore inconclusive. On gain versus cost (three real gains over 1823 at the price of one averaging pass and one evaluation), the production model is now the latest registered recent-five average, `means/run-1823b-window-192`, linked as `dataset-labels-20261103/production-model`. Training continues on the raw trajectory; that averaging beats the raw latest checkpoint at every window is not established.

**CPU core placement.** The GB10 has 3.9 GHz Cortex-X925 cores (5–9, 15–19) and 2.8 GHz Cortex-A725 cores (0–4, 10–14). Training is limited by host dispatch of GPU work, so pinning the trainer to the fast cores cut the median time per microbatch from 54.1 s to 31.3 s (2-microbatch updates about 100 s → 63 s). The production unit keeps `CPUAffinity=5-9 15-19` in a drop-in; builds and other CPU work use the slow cores. Unpinned timings differ by about 35% between sessions, so every profile is pinned and paired within one session.

**Judging rules.** `experiments/README.md`, "Rules for judging training changes": F1 is not monotone; one checkpoint is one sample; same baseline procedure in both arms; one standard for gains and losses; component signals first; adaptation windows; kill only on a real failure; high cost is attacked regardless. The conditional-span architecture, H006 and swap negatives were not tested fairly under these rules. The conditional architecture's pool coverage gain (gold pairs never generated 55 → 39–44 on native-54) is its clean signal, and its 2× training cost is a defect to fix in any case.


## Decision and current state

Retain model `multilingual_semantic_relation_triplet_diffusion_z16_v6`, learned-output policy `text_conditioned_relation_definition_projection_v9` and **97,911,539 parameters**. The shared definition projection and biased semantic head already exist; this correction adds or fits no learned tensors. The **2569→2048→512→1** scorer, cached **1536→2048** local input, exact endpoint reuse and native public evidence **H512** remain unchanged.

Correct the dataset inventory and directed definitions through metadata-only conversion, preserve the current optimizer/loader progress and learning rate, then continue a long joint run. Keep normal `eval_interval=24`; no extra immediate F1 run, recovery fits, head/width experiments, new parameters or automatic rollback. A label correction is not a measured or promised quality gain.

Waiting without correction would keep 2,480 explicit negative ratings unusable. Separate dataset heads would add parameters, migration work and another scoring implementation even though the existing per-document masks are correct. Correcting metadata reuses those masks and all learned state; its additional relation-encoding cost is not isolated by the runtime checks below. This is the selected change, not a new head experiment.

## Dataset audit and correction

The current ontology is `audited-directed-637-v2`: **637 non-EMPTY canonical directed identities plus EMPTY**, covering **1,078 non-EMPTY native aliases**. Shared definition encoding does not widen any document's native relation domain.

| Native dataset | Classes including `NO_RELATION` |
|---|---:|
| KLUE | 30 |
| REDFM | 33 |
| Re-DocRED | 97 |
| SREDFM | 401 |
| WebRED | 522 |

- **Missing negative judgments:** WebRED has 521 rated predicates, of which 384 have positive training annotations. The other 137 appear only in negative annotations and cover **2,480 released training ratings**. Discovery now includes their exact `metadata.candidate_label` on `NO_RELATION` records. Of those aliases, 29 reuse existing approved canonical identities and 108 add definitions. They remain known-false judgments only for the rated directed pair/predicate, never invented positive gold or exhaustive negatives.
- **Definitions:** all 29 KLUE descriptions now state directed native semantics; four source-native P17 descriptions are corrected; the two source-native P450 definitions follow primary native examples. Reviewed canonical identities and existing native mappings remain stable.
- **Unchanged supervision:** per-document native masks and source-specific truth tables/loss algorithms were already correct and are unchanged. REDFM/SREDFM unrated labels remain unknown; WebRED judges only its rated predicate; KLUE negatives apply to its released pair; Re-DocRED retains exhaustive document annotation.
- **Discovery cache:** inventory format 2 rejects positive-only format-1 entries even for unchanged shard checksums. Prepared dataset bytes, sampling/RNG state and loader cursors are not rewritten.

See [relation data](docs/relations_data.md#production-training-loader), [design](docs/triplet_diffusion_design.md) and [SPEC](docs/SPEC.md) for the contracts, and the [sole dataset converter](README.md#checkpoint-boundary-and-dataset-label-conversion) for usage.

## Deployment results

Deployed on **2026-11-03**, preserving saved update **947**, and resumed joint training at **21:48:51 UTC**. The encoder remains unfrozen, training continues indefinitely, the inherited learning-rate schedule is unchanged and validation remains every 24 updates. No extra validation was requested; the next normal validation is **960**. There is no corrected-label F1 measurement yet.

- **Targeted verification:** the GPU negative-only WebRED regression passed in **21.202s**, exercising both tuple-probability gradients and final-scorer targets without inventing positive, EMPTY or sibling-label supervision. Five metadata/cache checks passed: audited inventory/native exceptions, source-domain isolation, full-width resume counters, closed-bundle integrity and cold/warm/stale-cache discovery.
- **Migration:** metadata-only conversion passed in **13.872s**; native options export took **2.161s**. Independent SHA checks proved model, optimizer and tokenizer files byte-identical. Config changes are limited to ontology/output schemas; resume values change only at `loader.labels`, retaining RNG, pending records/cursors, schedule, counters and historical metrics. Native options differ only in output location.
- **Data preparation:** the one-time cache refresh completed in **102.691s**, discovering **1,079 native labels including EMPTY**. Prepared corpus bytes were not changed.
- **Real extraction:** native WebRED CUDA extraction passed in **95.393s** on 21 tokens, all ten rounds and 522 schema classes. Source/tokens remained unchanged and every output predicate belonged to WebRED. This was an execution check, not an accuracy measurement.
- **Saved continuation:** updates below completed with finite losses/gradients and advancing model/Adam payloads. These are actual variable-batch times, excluding checkpoint/validation work, not a controlled speed comparison.

| Update | Seconds | Tokens | Microbatches | Loss | Gradient norm | Learning rate |
|---|---:|---:|---:|---:|---:|---:|
| 948 | 147.733350502 | 8,115 | 2 | 22.29004454612732 | 87.17951352310358 | 0.00019750722005820615 |
| 949 | 215.120434187 | 8,149 | 5 | 7.42396005988121 | 38.59933063144117 | 0.0001975004639635261 |

At **21:55:28 UTC**, all **1,740 deployed source hashes and seven executable hashes** matched the build manifest; the active process's executable hash also matched. Saved checkpoint **949** retained the new inventory and joint-training settings. Source manifest SHA256: `d4efd60d3effcdf0044285d6d68c18f60e19008eb38a182906f767e9a175c60e`; running `prod_train`: `0b6df03a48ddb12e09f46f926682a6ef9dc71a2eeb5ac7b09233f17fe0f405ec`. Later changes are documentation only. Obsolete fitting source/CLI/runtime executables and transfer scaffolding were removed; checkpoints and useful evidence remain preserved.

### Low-F1 diagnosis, checkpoint 1680 on native-216

`eval_modes` with `loss_stages` on 2026-11-05 (training paused 13:32–14:47 UTC, resumed from saved 1692). Proposed mode: F1 **27.0%** (95% CI 22.5–31.8%), TP 279 / FP 379 / FN 1,130 over 216 documents. Per-document counts reproduced the earlier native-54 run of the same checkpoint on 52 of 54 documents; the other two differ by at most one count. Validation differences between checkpoints are model changes, but 54 documents cannot rank them reliably.

| Gold triples (1,409) | Proposed | Gold entities provided (1,112, 166 docs) |
|---|---:|---:|
| Output | 19.8% | 41.6% |
| Entity pair never in retained pool | 31.3% | 5.8% |
| Pair in pool, gold relation never proposed | 17.7% | 18.9% |
| In pool, outscored by another candidate | 30.0% | 32.6% |
| In pool, outscored by EMPTY | 1.1% | 1.1% |
| Removed by document selection or after it | 0% | 0% |

- Of the 718 proposed-mode gold triples present in the pool, 413 lose their best slot to a candidate the metric cannot score (span matches no annotated entity, or the pair is unrated), 68 to another rated pair or relation and 16 to EMPTY. In exhaustive ReDocRED, 75 lose to non-entity spans and 64 to another real pair or relation.
- 84.4% of gold mentions appear somewhere in the retained pool, against 49.9% in final output. About 20% of retained endpoints are at least 64 bytes long, against 0.4% of gold mentions.
- Document selection loses no gold triple; it raises TP from 221 for independent slot winners to 279.
- Shifting EMPTY's score does not help: proposed F1 for independent winners peaks at the current offset (22.2%); larger offsets remove ReDocRED TP as fast as FP.

Main loss points, in order: candidate generation (49% of gold never retained) and within-slot ranking against wrong-boundary or unrated candidates (29%). Abstention, document selection and run-to-run noise are not material. Report: Spark `dataset-labels-20261103/diagnosis-20261105/eval-1680-216-loss-stages.json`.

### Boundary negatives and human-labeled checkpoint selection, deployed 2026-11-05

Training resumed at **15:53 UTC from saved update 1715** with two changes (rules in [README](README.md)): wrong-boundary candidates on partial sources are scorer negatives, and the best checkpoint is chosen by micro F1 over REDFM and ReDocRED (`selection_score`). The stored best reset once, from pooled F1 .2747 at 1680; every other resume field was preserved. Learning rate, mixture and model are unchanged.

- Checks on the Spark: CPU tests for targets (13), validation (8), checkpoint (1) and production loop (11) passed. GPU tests passed: the new boundary-mask test (1.1s), the source-truth regression (12.1s) and the WebRED negative-label regression (6.8s). An independent code review found no defects.
- Updates 1716–1718 saved with finite losses 8.29, 7.35 and 5.16 at 105–157 seconds each. Running `prod_train` is `3b75b25799bc…`.
- Measurement, native-216, same documents, checkpoint 1680 → 1764 (49 updates after deployment; no separate control run). Proposed F1 **27.0% → 34.1%** (95% CI 22.5–31.8% → 28.5–40.8%); recall 19.8% → 31.0%; precision 42.4% → 37.9%; TP 279 → 437, FP 379 → 716; exact span recall 49.9% → 64.5%.
- Mechanism signature: final endpoints of at least 64 bytes fell from **15.9% to 0.8%**, while the retained pool stayed at 20%. The scorer now rejects long spans, but the circuit still proposes them. Gold triples lost to unscored candidates fell 413 → 283, and slot wins rose 221 → 368. Absent-from-pool losses barely moved (441 → 430 pair, 250 → 225 relation).
- Per source, proposed F1: SREDFM .259 → .406 and REDFM .444 → .627, both from recall. ReDocRED .247 → .229: TP 100 → 135 but FP 378 → 713, because outputs now land on real entity pairs where exhaustive labels count wrong pairs and relations. Micro F1 over REDFM+ReDocRED (`selection_score` definition) was roughly flat, .283 → .288. Provided-entity mode was unchanged overall (.302 → .300); EMPTY wins rose there (12 → 102 gold triples).
- Next limits: the circuit still proposes long spans and misses pairs (46% of gold never retained), and wrong-pair/relation discrimination on real entity pairs is now the main precision loss. Report: `diagnosis-20261105/compare-1680-1764.json`.

## Historical failed-fit evidence

The previous approximate 942→530 relation-function fit is **historical**, not the implementation or deployment measurement of the dataset correction. Baseline v5/v8 validation 936 preceded clean saved 937; the fit ran at v6/v9 and did not restore quality at validation 938. Its recorded runtime/state successes below do not justify another fit or head change.

### Historical fit migration evidence

The previous actual CUDA migration passed in **69.32s**, at **21:04:40 UTC on 2026-11-03**, using saved **937** and fixed-label donor **852**. Independent verification confirmed **665 unchanged current model tensors and 1,330 retained Adam moment tensors**, exact retained IDs/payloads/scalars/local clocks, byte-identical resume and native output-only saved options with lossless full-width counters. At that historical conversion, parameters changed **97,648,883→97,911,539**, with 530 canonical classes.

| Fitted target | Relative L2 residual |
|---|---:|
| Definition projection | 0.3994018357392203 |
| Relation-head weight | 0.2315893001355273 |
| Relation-head bias | 0.13920273395879948 |
| Circuit relation projection | 0.19440319425449387 |
| Duplicate relation-input block | 0.3580886119587143 |

These are **imperfect matrix-fit residuals, not extraction quality metrics**. Actual post-fit quality is reported separately below and did not improve over the measured baseline.

### Historical fit runtime and quality results

Real custom four-class/21-token CUDA extraction passed in **48.832s**, executing all ten rounds and source/token/label invariants, with **12,424 retained candidates and 256 relations**. This is runtime evidence, not accuracy.

Actual **update 938** took **191.585152325s**, loss **12.001280784606934**, gradient norm **407.09878638360004**, learning rate **0.00019757428507707032**; all were finite. Saved 938 inspection confirmed that **all five fitted/new tensors changed**, retained their selected IDs and had both Adam moments.

Update939 took **240.849049176s**, loss **8.260820537805557**, gradient norm **126.85798069347076**, LR **0.00019756761916147627**, 8,158tokens/five microbatches. Independent saved-update proof confirmed model and Adam advancement with encoder unfrozen.

| Native validation | F1 | TP | FP | FN | Documents | Validation wall seconds |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 936 (v5/v8) | 0.03616636528028933 | 10 | 256 | 277 | 54 | Not reported here |
| Immediate 938 (v6/v9) | 0.025500910746812388 | 7 | 255 | 280 | 54 | 529.232529096 |

**The fitted migration did not restore quality.** Immediate F1 was below baseline despite successful runtime/state/learning checks. This comparison includes migration and update 938; do not invent a restored-F1 claim or controlled runtime improvement.

Historically, normal `eval_interval=24` was restored after validation 938. The loader-guidance cleanup was installed after graceful saved 940; joint training resumed at **21:24:53 UTC**. At **21:25 UTC** all **1,740 source hashes and six executable hashes** matched that build manifest and the service was active. These observations predate the dataset correction and do not establish its deployment or current service state.


## Retained local-context choice

| Design | Benefit | Cost and decision |
|---|---|---|
| Re-encode a pair crop | Pair-specific contextualization | Repeated encoder work; not selected |
| Per-candidate source attention | Learned token weighting | Repeats token work across owners/relations; not selected |
| **Cached left/gap/right source means and pair projection** | Explicit supporting text without another encoder pass | Reused per unique pair; measurements below isolate scorer work, not quality or whole-training throughput |

### Shared relation representation

The shared encoder processes isolated packed definitions once per physical batch/extraction call. Mean pooling and RMS0.02 normalization precede the existing learned bias-free `[H,H]` projection, initialized as identity on fresh models; there is no post-projection normalization. Every circuit/scorer/feedback/duplicate consumer uses the resulting vectors. A separate encoder or learned relation-ID table is not introduced. The encoder freeze setting also freezes this definition projection. Historical fit/definition/cache/width measurements do not establish the dataset correction's quality or runtime.

## Completed implementation

### Canonical identity and native schema boundaries

- The audited inventory contains **637 non-EMPTY canonical directed identities plus EMPTY**, covering **1,078 non-EMPTY native aliases**, including rated-negative-only predicates. Only reviewed equivalent predicates share identities. Source-native P17/P450 exceptions and 29 KLUE relations remain distinct.
- `OntologyConfig` records ordered canonical `labels`, `no_relation`, `relations` with explicit `id`/`name`/`description`, and `version`. Supplied JSON must include `version`; constructor defaults do not make the JSON field optional.
- Each `OutputSchemaConfig` keeps native labels and an explicit native-to-canonical `label_mapping`, including EMPTY. Mapping completeness, known targets and unique canonical targets within each schema are validated.
- Native annotation/evaluation records and emitted named-schema aliases remain native. Canonical sharing does not expand rated facts, turn unknown partial-source annotations into negatives or merge source-specific unresolved meanings.

### Shared definition encoding and dynamic relation consumers

- Encode `name + "\n" + description` with the current shared source encoder in isolated packed documents. IDs/namespaces are not input. Mean-pool and normalize each vector to RMS0.02, then apply learned `relation_definition_projection.weight[H,H]` without a bias or second normalization.
- All ten rounds and final scoring reuse those projected vectors. Fresh projection is identity; training keeps its graph attached, and `freeze_encoder` freezes it together with the definition encoder.
- Shared `relation_head` is a **biased** H→H Linear: `(hidden W+c)·L̂/sqrt(H)`. Fresh bias is zero, weight initialization unchanged. The bias supplies a semantic per-relation prior without an R-wide parameter table.
- Circuit H→K projection, tuple relation feature and feedback/duplicate `p(R) @ L̂` all consume the same projected vectors. There is no fixed-label runtime fallback.
- Training accumulates relation-vector adjoints across round-local backwards and backpropagates once through projection/definition encoding. The ordinary source encoder remains shared and current weights remain authoritative.
- EMPTY is encoded through its stable explicit definition while retaining its existing circuit semantics. Relation order supplies transient call-local indices, not learned row identity.

### Extraction and unchanged triplet contract

- `--ontology FILE` supplies a per-call ontology using already-loaded weights; `--schema NAME` selects native output. The options are mutually exclusive and use the same prepared-ontology and neural path. Supplied extraction emits supplied IDs and accepts unseen definitions without model-shape reload.
- Supplied inventories require ordered matching IDs, nonempty text, uniqueness and the exact stable `NO_RELATION` definition. Collisions with configured canonical IDs or native aliases must retain the configured semantic text.
- Ten rounds, source-derived slot capacity, full legal endpoint/byte support, sixteen positive-conditioned proposals per slot/round, distinct retained candidates and EMPTY remain unchanged. Definition encoding does not replace or restrict source encoding.
- Circuit-only signed soft evidence and marginal feedback remain independent of MLP scores. The final MLP runs only for terminal scoring; current own-circuit raw-event logP remains a read-only numeric feature.
- Native partial-negative/unknown supervision, supplied spans, raw alias unions, source/UTF-8 legality, document-root coupling, final scorer matching and correct-versus-own-EMPTY/known-false supervision retain their existing contracts. No new absolute threshold, candidate pruning or gold leakage is introduced.
- Exact request-driven entity/duplicate pair preparation and the single GPU production scorer remain in use. No CPU model fallback or alternate fixed-label runtime remains.

### Selected tuple input and exact endpoint reuse

- `tuple_input.weight[5H+9,4H]`, bias `[4H]`, and `tuple_hidden.weight[4H,H]`, bias `[H]`, implement the selected first width. Bias-free `pair_context_input.weight[3H,4H]` adds local context before the first SiLU. Scalar `scoring_output[H,1]` and native public `evidence_output[H,H]` still consume H512.
- Local context remains up to 24 tokens left of the earlier mention, the full exclusive gap, and up to 24 tokens right of the later mention, using attached source states and the shared radius24 constant. Prefix means clamp to one document; overlap/adjacency gives zero gap; EMPTY/invalid pairs give zero summaries. There is no extra encoder or truncated gap.
- Group token spans across the complete scoring union, then group endpoints by compact span ID and **exact float bits of all representation-changing geometry**. Token-identical raw-byte aliases must remain distinct when geometry differs. Geometry is added **before SiLU**, so token-only activation reuse would be wrong. Share each native endpoint feature, then project each subject/object role's unique endpoint subset with that role's weights.
- Compact span-ID pairs share physical-order local projection across owners, relations, swapped roles and tiles. Union-wide GPU replay gathers role/pair projections, replays remaining tuple math, scatters/sums adjoints and executes one attached native cache backward. Superseded per-record endpoint activation/projection/VJP is removed, not a fallback. `MAX_REPLAY_ROWS=8192` remains unchanged.
- Only allocation-sizing unique counts return to the host. Native public evidence uses the same endpoint/local-feature math. Streaming rounds recreate attached caches; source/definition adjoints join the shared encoder backward. Detached logP, losses, proposals, ten rounds, data/RNG/schedule/freeze remain unchanged.

### Metadata-only dataset label conversion

- Sole implementation: `src/train/dataset_label_conversion.rs` / `src/bin/migrate_dataset_labels.rs`. Input is an immutable current v6/v9 phase-2 bundle with the previous `audited-directed-529-v1` inventory, flat/closed/checksummed; output must be a new directory outside the source. Native loading rejects obsolete audited inventories.
- Conversion performs only CPU filesystem/metadata work, not model computation. No fixed-label donor, ridge fit, initialization, tensor resizing or new parameters are involved. The obsolete warm-start and width converter paths are removed rather than retained as migration chains.
- Replace config ontology/output-schema metadata with `audited-directed-637-v2` and native domains listed above. Retain all previous canonical identities and native mappings; add the audited negative-only aliases/definitions and correct semantic descriptions.
- Copy **every model, optimizer and tokenizer payload byte unchanged**, including parameter IDs, moments/scalars/local clocks and all 2048 scorer/pair/evidence tensors. Model identity, policy and **97,911,539 parameters** do not change.
- The only changed resume value is `loader.labels`. Every other value remains exact, including step, pending references/cursors, full-width RNG/counters, options, freeze, schedule, learning rate and best/latest F1. Resume file bytes change because its label list changes; no rewind or metric reset occurs.
- `dataset_label_conversion.json` and the updated manifest record source checksums, ontology versions, native schema sizes and preservation policy. Output-only options export creates a new file and changes only the managed output root. The converter neither starts nor stops services.
- Corrected definitions and inventory can change semantic inputs and predictions despite unchanged learned bytes. Changed-training verification uses CUDA; runtime/state success alone would not establish an F1 gain.

## Historical completed endpoint-cache GPU gates

| Actual-CUDA gate | Result | Recorded wall time |
|---|---|---:|
| Independent native oracle, raw-byte aliases and backward | Passed | 12.458s |
| Full geometry-bit identity and role gradients | Passed | 2.500s |
| EMPTY/invalid records and packed-document bounds | Passed | 2.629s |
| Rectangular 3H first-width replay, no 2H assumption | Passed | 8.872s |
| Real streamed pair/definition/source adjoints | Passed | 70.358s |

The corrected endpoint-cache build took **390.713s** after an explicit `Tensor<2,Int>` rank fix. These five gates certify endpoint reuse, not extraction quality; selected-width deployment evidence is recorded separately below.

## Completed real-pool capacity comparison

Same trained checkpoint 922 and real native retained records across variants; two warmups followed by three synchronized measured repetitions per shape. Total is the warmed median of cache + forward + all source/weight backward. Component timing columns report the cache/forward/backward phases and need not sum to the median total. Source/definition encoding and ten-round pool capture are excluded from timing. Cache work includes spans, exact endpoints/role projections, pairs, slots, relations and documents—not just the last matmul or precomputed caches.

| Case | Scorer shape | Cache (s) | Forward (s) | Backward (s) | Median total (s) | Max reset backing (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Small | 1024→512→1 | 0.225627 | 0.031844 | 0.142608 | 0.401037 | 1,104 |
| Small | **2048→512→1 selected** | 0.226205 | 0.058547 | 0.214609 | **0.499026** | **1,104** |
| Small | 3500→1024→512→1 | 0.267210 | 0.192975 | 0.458263 | 0.919481 | 1,652 |
| Medium | 1024→512→1 | 0.401947 | 0.164606 | 0.324309 | 0.892300 | 1,652 |
| Medium | **2048→512→1 selected** | 0.731811 | 0.126450 | 0.547950 | **1.471638** | **2,200** |
| Medium | 3500→1024→512→1 | 0.578890 | 0.398253 | 1.015656 | 1.991947 | 2,748 |
| Long | 1024→512→1 | 0.991028 | 0.165931 | 1.503070 | 2.660473 | 7,132 |
| Long | **2048→512→1 selected** | 1.104680 | 0.306172 | 2.095361 | **3.513375** | **8,497** |
| Long | 3500→1024→512→1 | 1.415619 | 0.757099 | 3.774868 | 5.980660 | 11,428 |

| Case | Tokens | Records N | Unique token spans | Exact endpoints (union) | Subject endpoints | Object endpoints | Unique pairs | Slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 261 | 17,417 | 2,271 | 2,924 | 1,567 | 1,981 | 6,831 | 256 |
| Medium | 550 | 36,881 | 6,609 | 7,445 | 2,798 | 5,880 | 18,436 | 512 |
| Long | 2,188 | 93,361 | 59,406 | 63,995 | 20,579 | 47,177 | 83,446 | 2,048 |

Each pool is one document/batch with 530 relations including EMPTY; cache unique counts include the zero sentinel. Role subsets overlap, so their sum is not the endpoint union count. Raw geometry makes endpoint and token-span counts differ.

Memory is the maximum reset **allocator-backing** high-water mark across measured repetitions, including preexisting baseline and reusable reserve. It is not live-used bytes, incremental scorer bytes, external process/device memory or physical whole-training peak. Encoding and capture operations are outside the **timed** window; their retained allocations can still contribute to the backing baseline. No full-training fit or quality gain follows. Probe wall execution was 640.646s. Evidence: `.agents/endpoint-scorer-20261103/capacity-summary.json`. These results replace the invalid 1.3× claim; 3500 was measured and **not selected**, not promised for later deployment.

The historical 3500-minus-2048 scorer cost is **0.420454s small / 0.520309s medium / 2.467285s long** per captured pool. Multiple pools per update accumulate the difference; these numbers establish neither whole-update slowdown nor doubling of minutes-long updates. 2048 is conservative, not an established superior overall return. 3500 is now retained **only as a historical measured comparison**, not the future larger candidate.

**Current recommendation: correct dataset labels/definitions and continue sustained joint training at 2048→512→1, with no further head/width experiments.** Historical validation 938 did not establish quality recovery. Earlier 4096→1024→512→1 discussion was hypothetical/unmeasured and is not authorized; no capacity conversion is retained. Historical 3500 costs establish neither its fit nor a controlled whole-update speed claim.

## Historical selected-width deployment evidence

The six-artifact selected CUDA build completed in **156.250s**. A test-only autodiff fixture was corrected to use `.autodiff()` rather than assuming `.to_device()` attaches autodiff; test artifacts rebuilt in **36.527s**, with production bytes unchanged. Corrected actual-CUDA gates passed: `scorer_width_preserves_function_source_gradients_and_retained_state_gpu` at H4/H512 **20.965s**, and selected-width `gpu_endpoint_cache_replay_matches_independent_native_autodiff` **15.664s**.

Real checkpoint922CUDA migration took **12.783s**; native options export **2.993s**. The independent verifier confirmed **664 unchanged model tensors and1,328unchanged Adam moment tensors**, exact retained IDs/payloads/scalars/clocks, exactly four fresh resized IDs, byte-identical resume and output-only options. Actual parameters are **92,920,051→97,648,883**.

Real custom four-class/21-token migrated-bundle CLI extraction took **52.779s**, with all ten rounds and source/token/label invariants passing. It produced10,946retained candidates and207relations: execution evidence, **not accuracy**. Temporary probe sources/executables were removed; no production three-variant mode remains.

The 2048 trainer resumed at **19:49:16 UTC on 2026-11-03**, from 922, and completed **saved 923/924**, with encoder unfrozen, model/Adam changed and no stop/revert:

| Saved update | Update wall seconds | Source tokens | Physical microbatches | Loss | Gradient norm | Learning rate |
|---|---:|---:|---:|---:|---:|---:|
| 923 | 317.090094 | 8,156 | 2 | 11.861508 | 26.260630 | 0.00019767319082453889 |
| 924 | 286.473029 | 8,113 | 5 | 6.620607 | 13.976155 | 0.00019766666030604084 |

Independent saved924inspection compared against the initialized selected bundle and confirmed that **all four resized parameters changed**, kept their selected IDs and had **both Adam moments**: `tuple_input.weight[2569,2048]`, `tuple_input.bias[2048]`, `tuple_hidden.weight[2048,512]` and `pair_context_input.weight[1536,2048]`. This is actual saved learning, not merely service startup or nonempty fixture gradients.

These historical variable batches/restart costs establish **no controlled runtime delta**. The v5 run later reached baseline 936 and cleanly saved 937 before the historical relation fit. Its migration/CLI/update 938 passed, but immediate 938 F1 was below baseline 936. None of these observations measures the dataset correction.

## Historical pair-context checks

| Focused check | Result | Recorded wall time |
|---|---|---:|
| Packed-source boundaries, direct/cached values and source gradients | Passed on CUDA | 2.149s |
| Unique-pair reuse over 32,769 repeated owner/relation records, including swapped roles | Passed on CUDA | 1.776s |
| Zero-init preservation, projection learning and local-text intervention with old features fixed | Passed on CUDA | 4.218s |
| Native public-evidence local-context values and gradients | Passed on CUDA | 15.311s |
| Replay/native forward and VJP with nonzero pair projection | Passed on CUDA | 11.876s |
| Additive converter and preservation of all old parameter/Adam state | Passed on CUDA | 10.821s |
| Streamed source/definition adjoints | Passed on CUDA | 69.107s |
| Real ten-round rollout, backward and extraction fixture | Passed on CUDA | 109.430s |
| Closed-bundle metadata rejection | Passed | 0.063s |

These are **eight actual-CUDA checks and one metadata check**. The corrected integrated CUDA build took **370.72s**. Real preserved-copy migration from897 then passed in **11.266s**; verification confirmed **667 unchanged model tensors and 1,334 Adam moment tensors**, byte-identical entire optimizer and resume files, and only the new zero pair projection. Actual parameters increased **91,347,187→92,920,051**, exactly **1,572,864**.

Real migrated-bundle CLI extraction passed with a custom four-class ontology and a 21-token source in **49.359s**, completing all ten rounds and source/label invariant checks. Real updates **898/899** then completed in **217.422/224.393s**, for **3/5** physical microbatches and **8,154/8,155** tokens. Both had finite losses/gradient norms, and saved model/Adam payloads advanced. An independent saved-checkpoint inspection confirmed the `[1536,1024]` pair-context matrix no longer matches its zero initialization and has two Adam moment tensors. This proves the added input learns, not improved quality or a controlled runtime comparison.

## Historical wide/deep capacity-cutover evidence

The previous width/depth cutover passed four actual-CUDA checks: replay/native forward/VJP **12.278s**, function-preserving features/scores/evidence/gradients **5.703s**, real ten-round rollout/backward/extraction fixture **110.498s**, and CUDA converter at H4/H512 **15.068s**, plus metadata rejection **0.063s**. Its integrated build took **365.148s**.

Its migration from884 took **21.482s**, retaining **663 unchanged model tensors and 1,326 Adam moment tensors byte-for-byte**, with byte-identical resume JSON and output-only options changes. Parameters increased **89,506,547→91,347,187**. The former paired-sign capacity transform is historical, not part of the additive pair-context migration.

That migrated bundle passed real CLI extraction with a custom four-class ontology and 21-token source in **48.066s**, completing ten rounds and source/label invariant checks. This is historical execution evidence, not a pair-context smoke, quality measurement or controlled timing comparison.

## Historical semantic-cutover evidence

Before the wide/deep capacity upgrade, the semantic cutover completed **12 focused actual-CUDA tests** and **8 metadata/contract checks**. Coverage included dynamic relation count/permutation and semantic consumers, definition-encoder/projection/scorer gradient participation, native mapping and output contracts, and unseen supplied relations with the same model shapes.

That earlier migration preserved **662 unchanged model tensors and 1,324 Adam moment tensors byte-for-byte** and introduced three replacement/shared parameter matrices. Parameter count changed from **90,264,993 to 89,506,547**. These are historical semantic-conversion counts, not pair-context-conversion counts; preservation applied to unchanged state, not newly initialized semantic parameters or their eventual predictions.

Both real CUDA CLI smokes passed against migrated checkpoint852 on the same 21-token source. Supplied extraction with four classes completed in **49.452s**; native SREDFM extraction with 401 allowed classes completed in **81.846s**, encoding all 530 configured definitions. Both executed all ten rounds and passed source/label invariant checks. Fresh semantic projections emitted 220 and 255 relations respectively; this establishes execution, not accuracy. These end-to-end wall times neither isolate definition-encoding cost nor establish production training throughput.

## Production continuation policy and historical semantic updates

One integration owner controls builds, CUDA windows, checkpoint artifacts, services and final proof updates. Do not run parallel independent GPU verification or replay broad historical suites. Preserve original checkpoints and historical best weights; do not automatically roll back source or saved progress on a performance or quality miss.

The earlier semantic run resumed from852 and reached saved858 at **15:52:47 UTC on 2026-11-03**. Six real updates853–858 completed with finite losses/gradients, an unfrozen encoder and advancing model/Adam payloads. Update times were155.355,324.872,121.699,168.820,181.248 and341.635seconds for2,6,3,5,5 and7physical microbatches respectively; each contained7,791–8,189source tokens. These are actual loader-through-optimizer wall times, excluding validation/checkpoint work, not a controlled speed comparison. Definition encoding adds work, but its isolated cost and peak memory were not measured.

The narrow/wide/pair-context sources and historical best remain immutable. Continue the corrected dataset run without changing model/scorer/learning rate, resetting metrics or rewinding progress. Current deployment and saved-update evidence belongs only in [Deployment results](#deployment-results); the previous fit and all width experiments above are historical.
