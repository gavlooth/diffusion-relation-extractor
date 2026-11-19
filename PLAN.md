# Restore soft-masked diffusion in the relation head

## Current implementation contract — H033 Gaussian full-joint K12

The current contract is the [true soft diffusion design](docs/true_soft_diffusion_design.md) and binding [D1–D10 sources](docs/references/soft_diffusion.md). Free fields start at information-free erasure, retain centered Gaussian master coordinates/full legal log distributions, and receive actual time conditioning. Eleven unrestricted whole-document clean-joint draws with analytic bridges precede the twelfth call's discrete reconstruction. Positive output proposals are separate:160 per slot,13 on calls1–8 and14 on9–12; matching retains40 independent proposals. No η damping, marginal-as-state recurrence, four-depth EMPTY calibration or15% all-hidden/shown-sharpness corruption law remains current.

Uniform `j=1..12` and equal direct/own branches give direct `2[K·NLL(X|S_j)+log r(X)]` on a frozen canonical completion or separate detached-own-prefix `2·NLL(B|S_j^own)`, averaged by logical document with valid auxiliaries. Unknown partial labels remain integrated, never EMPTY. The old weight1/count-normalized objective and depth RNG below are historical, not instructions for the new process.

Current model `multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12` (count network, exact Gaussian state evidence, one-lag self-conditioning projections) converts from a stopped `…_z16_v11` bundle in its stored pre-count form with `convert_bundle current` (as H043 start-7992); the same command takes a v12 bundle written under the fixed inclusion threshold (readout `…_total160_v7`) to the expected-F1 readout. Encoder640/head512 and unrelated capacity remain unchanged. H036 replaces only intrinsic initial/transition AdamW with exact Eq.(9), alpha0.05/base-chain reach/no momentum; neural leaf/gate/document-root generators remain AdamW. Current objective `document_k_complete_or_observed_ce_completion_entropy_one_lag_self_conditioning_v7`, RNG `document_occurrence_logical_slot_semantic_field_noise_purpose_v4` and readout `inclusion_probability_trajectory_mean_union_candidates_expected_f1_top_k_total160_v8`; retained learned-output `text_conditioned_relation_definition_projection_v9` is not the model version. [SPEC](docs/SPEC.md#checkpoint-boundary) records the optimizer inventory. Earlier v9–v11 implementations and their CUDA receipts remain historical evidence.

This summary records implementation scope only: it asserts no current CUDA pass, deployment, runtime improvement or quality benefit. Historical authorizations, service receipts, checkpoints, source pins, paper references, must requirements and H016/H022 verdicts below remain preserved. The dated pre-2026-11-15 plans and their “current” statements are superseded provenance, not alternate execution paths or fresh authorization; required verification and later owner decisions remain in the final design/reference contract.


## Historical learned per-depth EMPTY unary (2026-11-13, H022)

**Historical status only:** the following receipt describes the superseded H022/K4 deployment, not current Gaussian modelv10 deployment or verification.

**Current status — deployed by explicit owner direction, 2026-11-13; quality benefit unproven.** The owner said “why the fuck the short comparison is statisticaly significant ? if iis sound and passes tests, fucking deploy it”. The separate authorization `experiments/owner-overrides/H022-learned-empty-depth-bias-20261113.json` in the experiment-tools worktree supersedes production non-adoption only; H022 remains KILLED/inconclusive with its original evidence and criterion unchanged. No further statistical gate, build, experiment, evaluation or training probe was run, and D1–D10 are unchanged.

The latest clean live v7 checkpoint4381 migrated to `multilingual_semantic_relation_soft_diffusion_z16_v8` at `/home/christos/dre-scratch/triplet-runs/soft-diffusion-20261113-learned-empty-depth-87d64fd7/run/latest`, using built source `87d64fd76073f0de1e90d6068e2bfdd7b8380d20` (df8/9f source-only fixes remain unbuilt). Native proof preserved656 old model tensors,1312 old Adam tensors and raw resume bytes; only the four bias values/new moments/local time started at zero. No trial weights were promoted and no completed live update was lost. Scorer and heartbeat paths plus scheduled40 bundle/evaluator now point to the new guarded runtime. `dre-shared-scorer-20261101.service` was verified active/running with correct ExecStart, PID863238 and no queued job; normal indefinite training saved4382 with finite loss4.269044637680054, joint NLL4.080919981002808 and gradient norm40.21381301040648. All four learned biases and moments are finite, new Adam time1. Scheduled40 timer was restored active/waiting; native54 every24 and scheduled40 every240 updates are unchanged. Actual stop-request→active pause05:34:03.322Z–05:35:40.236Z,1.615233min. Evidence: `/home/christos/dre-scratch/experiments/H022-learned-empty-depth-bias/cutover/{receipt.json,current-native-proof.json,ordinary-bias-state.json,ordinary-update-metrics.json,ordinary-saved-update/}`. Benefit, FP reduction and long-term adaptation remain unproven.

The owner requested four learned EMPTY corrections inside the normalized shared circuit, not a loss multiplier or external rejection. The isolated model branch starts from exact deployed `c235c494`; undeployed endpoint/sampler interventions are excluded. `FieldState.input_depth` counts executed own-state advances independently of visibility/emission and preserves disabled training documents; the same state interface covers matching, corruption, detached prefixes, attached mixed-depth training and extraction. Zero initialization leaves the imported distribution unchanged.

H022's independent-reviewed finite-contract tier survived the actual Spark runner/decider at `/home/christos/dre-scratch/experiments/H022-learned-empty-depth-bias/test-0/decision.json`:32 engineered cases/1416 checks,0.141s CPU,47.2MB peak RSS and no GPU pause. This is abstract arithmetic correctness only, not implementation correctness, usefulness or improved F1. The separately registered early real screen was12 paired updates from identical saved state, snapshots4/8/12 and eight predetermined held-out ReDocRED documents. The original matching-based per-document target objective was averaged over snapshots before document bootstrap; actual positive/conditional EMPTY terms, assignment movement and first/last FP/TP/F1 were retained. The original adoption gate and non-adoption decision below are historical; the owner's separate 2026-11-13 production direction supersedes non-adoption, not the computed experiment result.

**Historical real screen: KILLED/inconclusive, initially not deployed.** The registered native decision is **KILLED** because the early likelihood effect is inconclusive, not because harm or a disproved mechanism was established. Across the eight held-out documents, averaging snapshots4/8/12 within each document, control joint NLL is7.863186875979105 and treatment7.863514482975006: treatment−control+0.0003276069959010641,95% paired document-bootstrap CI[−0.016718029975890246,+0.018036792178948734]. No window extension or tuning follows. The initial decision retained v7 production and the inactive normalized-unary implementation. Decision and preserved raw reports: `/home/christos/dre-scratch/experiments/H022-learned-empty-depth-bias/test-1/decision.json` and `evaluation-only/`. The historical completion receipt records actual diagnostic trajectories, all managed pauses and a subsequent ordinary saved production update. This result is unchanged by the owner's later deployment direction.

Actual native D9 first→last extraction diagnostics on the same eight documents (diagnostics only, not the adoption gate):

| Saved update offset | Arm | TP first→last | FP first→last | FN first→last | F1 first→last |
|---|---|---|---|---|---|
| 4 | control | 59→82 | 39→161 | 197→174 | 0.333333→0.328657 |
| 4 | treatment | 59→82 | 39→161 | 197→174 | 0.333333→0.328657 |
| 8 | control | 68→93 | 68→270 | 188→163 | 0.346939→0.300485 |
| 8 | treatment | 68→93 | 68→259 | 188→163 | 0.346939→0.305921 |
| 12 | control | 63→73 | 45→138 | 193→183 | 0.346154→0.312634 |
| 12 | treatment | 65→75 | 44→135 | 191→181 | 0.356164→0.321888 |

Last-step positive/conditional-EMPTY NLL respectively: offset4 control5.774873/1.674820, treatment5.773647/1.675019; offset8 control5.707414/2.839247, treatment5.667069/2.850470; offset12 control6.278745/1.314462, treatment6.296810/1.327527. The learned bias is `[-0.0004705975,-0.0003114594,-0.0001206694,+0.0000262801]`: predominantly negative, not uniform EMPTY promotion. These sparse diagnostics establish neither quality superiority nor real harm.

Before the owner-directed cutover, original production was restored after each managed experiment window; total paused time43.214667min (19.0715+15.133133+9.010033). Ordinary v7 training subsequently saved4171→4172, verified from an immutable copy at `H022-learned-empty-depth-bias/resumed-saved-update`; original service PID619325 was active/running and its scheduled40 timer active/waiting. The historical v7 checkpoint at `/home/christos/dre-scratch/triplet-runs/soft-diffusion-20261112-empty-depth-c235c494/run/latest` is retained for rollback.

Costs include control1035.09s+treatment841.143s for24 total trial updates, six preserved evaluations,629.58s CPU CLI/settings preflight,1632.88s production build, and a canceled604.60s wrong-absolute-build-path cache miss. Native/CUDA helper links cost49.69s/16.60s. Harness failures were a prerequisite helper API mismatch, terminal live-checksum capture racing finish publication, a newer admission requirement for absent placement telemetry, and an offline diagnostics hierarchy mismatch. Paid control and all six raw reports were preserved; no training/evaluation reruns or extra build followed these corrections. Reuse the stable absolute build cwd, capture immutable copies before verifying, and use the actual deployed logger/report schema rather than assumed fields.

## Historical implementation — abstention, feedback, proposals and update cost (2026-11-12)

**Request:** the owner approved proceeding with all four workstreams: (1) diagnose endpoint feedback, (2) evaluate circuit-probability abstention, (3) evaluate proposals, (4) profile then reduce update cost without changing mathematics. D1–D10 remain binding. Item 2b is **not approved**: partial unknowns remain unknown, never EMPTY. Model ideas require committed registration, independent different-model review, cheapest-tier survival and the existing runner/decide protocol before implementation or GPU evaluation.

Items 1–3 change what the model computes or learns, so each gets a ledger entry and an independent critic review before its GPU run (`experiments/README.md`; next free id H017). Step 0 and item 4 change no model behaviour and need neither.

### What the measurements say

Sources: live run `soft-diffusion-20261112-2c239a69/run/metrics.jsonl` (validations at updates 3432 and 3456, 54 documents); the pre-cutover check `soft-diffusion-final-20261112-followthrough3/evidence/` (same 54 documents, checkpoint after one new-head update); old head `dataset-labels-20261103/run-1823b/metrics.jsonl`.

| Fact | Number |
|---|---|
| Slots that emit a fact, new head, update 3456, last step | 14,281 of 15,616 (91%) |
| Probability of an emitted fact | median 0.02, mean 0.09, 5% above 0.5 |
| What the labels can judge | 164 distinct facts (89 right, 75 wrong); 14,112 slot outputs cannot be judged either way |
| Where the 75 judged wrong ones are | all in the 2 ReDocRED documents; unknown entities and pairs remain unscored there too |
| ReDocRED judged-label slice, last step, new head 3456 | 202 emitting slots; distinct judged triples 12 TP, 75 FP, 46 FN (judged-only precision 14%) |
| ReDocRED judged-label slice, old head 3408 | 273 emitting slots; distinct judged triples 12 TP, 109 FP, 46 FN (judged-only precision 10%) |
| Slots emitting by source (pre-cutover check) | ReDocRED 25%, RED-FM 97%, SRED-FM 93%, KLUE 59% with zero gold facts |
| EMPTY probability per slot, step 1 → step 4 (3456) | 0.039 → 0.025 |
| Overall first → last step (3456) | right 79 → 89, wrong 17 → 75 |
| Right answers outside ReDocRED, old head 3408 vs new 3456 | 100 vs 77 of 229 |
| Gold facts by model probability (pre-cutover, 287 gold) | 73 at ≥0.1; 87 between 0.001 and 0.1; 127 below 0.001 |
| Gold facts in the candidate pool / selected (pre-cutover) | 161 / 64; 97 pooled gold facts lost to another fact, EMPTY or a constraint |
| Gold mentions present in the pool | 666 of 734 (91%) |
| Invalid draws | 27–38% per step; 99.8% are a start/end pair that is not a span |
| Unique tuples per slot from 160 draws | 52.6 |
| One production-sized update (90 documents, 576 s) | source-derived negatives 198 s, head backward 99 s, encoder backward 84 s, all-hidden matching pass 47 s, relation encoder 30 s, prior backward 29 s, encoder forward 22 s |
| Live cost | 155 s per update (mean of the last 40); validation 312–371 s every 24 updates |

**Corrections to the suggestions as first given.**

- "Refinement lowers precision from 82% to 54%" is true of the judged facts only, and every judged wrong fact sits in two ReDocRED documents. On the other 52 documents a wrong fact is invisible to the metric. The headline F1 therefore says little about precision; it mostly tracks recall on partially labelled sources.
- Both heads emit in about nine slots of ten, not literally every slot: both do abstain. Most emitted facts have a circuit event probability of a few percent, which is not calibrated correctness. Partial-source slots without known targets are deliberately unsupervised, not a defect authorizing unknown negatives.
- Item 3 was oversold. The pool already holds about as many gold facts (161) as have probability ≥0.001 (160), and 97 pooled gold facts still lose selection. Recall is limited by the probability the model gives gold facts and by slots choosing the same facts, not mainly by sampling. The sampler work below is kept for its cost saving; its recall gain must be shown before anything larger is built.
- Against the old head, the new one is no worse on ReDocRED (same 12 right, fewer wrong) and has 23 fewer right answers on the partially labelled sources.

**Current evidence, not a monotonic refinement claim:** validation 3480 reports first F1 0.421333 (79 TP, 9 FP, 208 FN), last F1 0.428571 (90 TP, 43 FP, 197 FN). The last-step F1 is slightly higher here; paired uncertainty is not yet measured. The older 3456 table remains a dated observation, not proof that refinement always hurts.

### Order of work and expected return

Expected gains are judgments from the numbers above, not measurements.

| Order | Work | Expected gain | Cost |
|---|---|---|---|
| 0 | A yardstick that can see wrong facts | Makes items 1–3 judgeable; today 2 documents decide precision | Reporting code plus one inference run of about 15 minutes |
| 4 | Cheaper updates | Up to a third of update time from one loss; more training per day with the same mathematics | Engineering only; starts at once, independent of the rest |
| 2 | Abstention | Largest: removes most low-probability output; measured on the yardstick | Output floor: none in training. EMPTY training on partial sources: an owner decision |
| 1 | Endpoint feedback | Removes the step-1 → step-4 rise in emitted facts if the cause is confirmed | One inference comparison, then a small circuit change |
| 3 | Proposals | Fewer wasted draws; recall gain unproven | Two small sampler changes after one inference check |

### Step 0 — a yardstick that can see wrong facts

No model change. Extend the existing validation and diagnostic reports; do not add a second evaluator.

1. Report, per source and recorded step: emitting slots, distinct raw facts per document, judged right / wrong / unjudged slot outputs, and distinct scored facts. Keep overall F1 and report the ReDocRED judged-label precision, recall and F1 separately. Even ReDocRED is not an annotation-complete precision measurement: unannotated endpoints/pairs remain UNSCORED.
2. Fix a larger labelled cohort from the ReDocRED validation documents of the 216-document set (`native216-redocred-ids.json` in `experiments/README.md`), extended with further ReDocRED dev documents to at least 40 if available. Freeze ids/hashes and choosing/reporting halves without inspecting predictions. Do not claim this exhaustively judges novel endpoints/pairs.
3. For every emitted fact write one row: document, slot, step, fact probability, that slot's EMPTY probability, judged right / wrong / unjudged. One saved run then answers any later question about a probability floor without another GPU run.
4. Paired bootstrap over documents gives the noise of every difference reported below.

Cost: about 10–20 s per document from the measured per-document times, so roughly 15 minutes of paused training for the cohort (estimate).

**Measured Step 0 (immutable checkpoint3497, frozen40 records):** first→last native F1 0.154839→0.279812, paired Δ+0.124973,95%CI[+0.095627,+0.153888]; TP120→298, FP32→434, FN1278→1100. Judged-only precision0.789474→0.407104 and recall0.085837→0.213162. Same1398 complete gold targets at their step-one slots: mean logP−5.900232→−6.203159, paired Δ−0.302927,CI[−0.501937,−0.127633]. Emitted slots/distinct raw facts199→1274; unjudged slots32→474. Both heads/steps do abstain. This cohort supports a precision/recall tradeoff, not a claim that refinement always worsens F1 or an exhaustive precision claim. GPU evaluation570.264s; baseline+cohort managed pause30.48255min, budget recorded, original production restored. Evidence: `/home/christos/dre-scratch/improvement-eval-20261112/step0/report.json`.


### Item 2 — abstention

**Problem.** A slot emits whenever its best tuple is more probable than EMPTY, and EMPTY holds 2–4% of a slot's probability. On partially labelled sources nothing ever trains EMPTY.

**Candidates.**

| | Change | Expected gain | Cost and risk |
|---|---|---|---|
| 2a | Output floor: emit a fact only if its circuit probability is at least τ and above EMPTY. τ is one reported number, chosen on the choosing half of the Step 0 cohort | Removes the low-probability bulk at once; 95% of emitted facts are below 0.5 | No training. The circuit still decides (D8); no learned scorer. Works only as far as the probabilities separate right from wrong; Step 0's rows show that before any code |
| 2b | EMPTY targets for unmatched slots of partially labelled documents, with a small weight (most unmatched slots are assumed empty) | Teaches abstention where 52 of 54 validation documents live | Reverses the standing rule "an unlabelled fact is never a negative"; real unlabelled facts are pushed down too. Needs the owner's yes |
| 2c | More weight or share for ReDocRED, the one source with EMPTY targets | Small; EMPTY loss is already present in 42% of recent updates | Shifts the model toward one English source |
| 2d | Known false tuples at every refinement depth: rated negatives and boundary errors (in the loss now), and the 449 checked false assertions from 46 training documents (collected, but `checked_training_negatives` is unset in the production options) | Small: a tuple complement lowers single tuples, not the urge to emit | Switching the checked set on is cheap; decide after 2a |

**Plan.** H017 selects τ by maximum choosing-half micro-F1 over zero and saved final-step probabilities (ties: smallest τ), then tests that single τ on the separate report half with the existing paired bootstrap/runner/decide rule. Signature: F1 up, `min_effect=0`; guardrail: judged-only precision not down. Report the actual recall/TP/FP/unjudged tradeoff and CPU preparation cost. There is no arbitrary 90%-retention or half-the-errors gate. Unknown labels remain unknown regardless of the outcome.

**H017 completed: no change.** Committed/reviewed offline replay selectedτ0.04840656652417986 from678 choosing thresholds; every tau0 document/step exactly matched the native referee. Separate report20: F1 0.296443→0.295455, Δ−0.000988,95%CI[−0.008435,+0.006969]; judged-only precision0.449102→0.493103,Δ+0.044002,CI[+0.027985,+0.059162]; recall0.221239→0.210914. TP150→143,FP184→147,FN528→535; emitted/distinct raw597→482,unjudged232→164. Existing runner/decide verdict **KILLED**: no demonstrated F1 benefit, not proof of harm. CPU preparation370.919ms/262,184,960B maxRSS; zero GPU pause. Preserve unfloored policy and partial unknowns. Full curve/paired verdict/provenance in `experiments/H017-circuit-probability-abstention` on Spark; ledger records exact paths/hashes.


No floor or selection-policy change is admitted by H017. Item 2b remains outside approval; this precision/recall tradeoff does not justify changing unknown labels.

### Item 1 — endpoint feedback and the fact/EMPTY balance

**Hypothesis.** `SharedRootCircuit::weighted` applies endpoint evidence only to the fact side of a slot. A state that is confident about where its spans are multiplies the fact side by up to `exp(κρ)` per endpoint component and leaves EMPTY untouched, so "sure about where" becomes "there is a fact". Measured so far, consistent but not proof: EMPTY probability per slot falls from 0.039 to 0.025 between step 1 and step 4, and judged wrong facts rise 17 → 75, all on ReDocRED.

**Cheapest test (inference only, Step 0 cohort, one saved checkpoint).** After exact equations and the cheapest falsifier have survived registration/review, compare emitting slots, judged right/wrong and unjudged outputs on the fixed labelled cohort. These are candidate diagnostics, not a promise to build all speculative kernels:

1. as now;
2. relation evidence only (endpoint weights off);
3. no circuit evidence at all (the soft state still feeds the denoiser);
4. K1 — a proposed marginal-normalized soft endpoint kernel, `w(v)=κρ·Z(v)−log Σ_u Q(u)exp(κρ·Z(u))`, `Q=Z/(1−e)`, with zero weights when fact mass is zero. This normalizes each field under the state marginal, **not** their joint under the correlated circuit; it does not guarantee fact-branch neutrality.
5. K2 — a proposed root-conditional branch-balanced soft endpoint kernel. Applying a local compensator on both branches can still reweight the shared document root and shift posterior fact/EMPTY odds. Its precise joint normalization must be registered and checked before implementation; no neutrality promise follows from local cancellation.

**Predicted if the hypothesis is right:** variants 2, 4 and 5 remove most of the step-1 → step-4 rise in emitting slots and wrong facts, and right answers stay within noise. **No effect:** variant 2 emits as many as variant 1. Then the rise comes from the denoiser's soft input, not from circuit evidence; item 1 is dropped and the remedy is training time plus item 2.

Before any model-idea run, register exact finite-joint equations and the cheapest falsifier, obtain independent different-model review, and execute the existing runner/decide protocol. Preserve the existing FP64 mixed-evidence enumeration as a correctness surface: no information, agreeing confidence, and wrong confidence, including correlated roots and another slot. No speculative K1/K2 implementation is admitted by this plan alone.

**If confirmed.** Adopt only a registered surviving kernel, weighing measured gain and cost. Soft finite evidence must remain distinct from exact supplied endpoint constraints (D2); neither can be silently routed through the other's branch semantics. Preserve the current kernel and production when variants fail. Any accepted change updates kernel identity and explicit checkpoint conversion without losing cursor/RNG/optimizer state.

### Item 3 — proposals

**What the numbers allow.** Two cheap defects are certain; a recall gain is not.

- 27–38% of draws are a start and an end that do not form a span.
- All five fields of draw *k* use the same quantile shift `k/40` (`sample_positive_stratified`: `slot_uniforms + shifts`), so the 40 draws of a step walk one diagonal of the five-field space instead of covering combinations. 160 draws give only 52.6 distinct tuples per slot.

**Check first (diagnostic, inference only).** Put every gold tuple into the pool by hand and count how many are selected. **Predicted from the probability table:** few of the 126 unpooled gold facts win, because most have probability below 0.001. If recall rises by less than its noise, no sampler change is justified by recall, and the two changes below are judged on cost alone. If it rises clearly, sampling is worth more than assumed and the larger option 3c is costed.

| | Change | Expected gain | Cost |
|---|---|---|---|
| 3a | A different stride per field for the draw shifts (a proper lattice instead of the diagonal) | More distinct tuples per draw; assumed 1.5–2× | A few lines; draws stay reproducible; RNG identity bump |
| 3b | Draw the end given the start only from ends that form a span: the end token at or after the start token, and the end byte after the start byte when both fall in one token, by rescaling the uniform inside the existing scan | Invalid draws from about a third to near zero | One kernel change in `circuit_sample.rs` and the byte draw in `gpu_sampling.rs`; candidates are still scored by the exact circuit probability, so output stays exact |
| 3c | Two steps: propose spans, then run the supplied-span circuit on them (that mode has no invalid draws and 84% gold coverage with gold spans) | Possibly large | A new pipeline step whose span recall caps everything; only after the check above shows sampling limits recall |

**Plan.** Run the check. Then 3a and 3b together, measured on the 54 documents: distinct tuples per slot, invalid share, gold in pool, right/wrong, and time per document. If the pool is as good with fewer draws, lower the draws per step and bank the time. 3c stays unbuilt unless the check calls for it.

### Item 4 — cheaper updates

Same mathematics unless stated; every change is checked by equal loss and gradients on a fixed batch.

1. **Measured bottleneck, not a membership rewrite.** Fixed input3497→3498,183documents/6microbatches: synchronized update1104.518s, source-false644.340s; per-document exclude+compaction631.675s/183readbacks, membership3.022s, exact events8.470s, document reduction0.495s. Preserve the existing per-document masks. Limit explicit-negative comparison to its already-known document range (owner keys cannot match another document), compact flat active rows once, evaluate once, then indexed sums/counts reproduce real-entity/other group means and logical-document scaling. No D×maxRows padding or global Cartesian membership table. Source implementation has passed static checks; GPU scalar/source/all-parameter adjoint parity and same-input after-profile remain required before acceptance/deployment.
2. Float32 indexed additive reductions can change accumulation order and are not bitwise-stable. The permanent GPU regression compares the frozen old per-document formula, loss, source adjoints, all parameter adjoints and gradient presence (AdamW decay eligibility), including explicit negatives, exhaustive/unknown documents, padding and invalid rows. No membership algorithm change is justified by this profile.
3. **Fallback with a changed estimator (needs a ledger entry):** compute this term on a random quarter of updates at four times the weight. Same expectation, a quarter of the cost; only if 1–2 fall short.
4. **Backward passes (99 s + 84 s + 29 s).** Re-measure after 1; the head backward includes this loss's graph. No change planned before that number.
5. **All-hidden matching pass (47 s) and relation encoder (30 s).** Measure whether the relation inventory is re-encoded identically for each microbatch within an update; reuse it within the update only if gradients are unaffected.
6. **Validation: 312–371 s every 24 updates, about 8% of wall time.** Leave the interval; item 3's lower draw count shortens it.

Report update time before and after on the same batch, by phase. No speed target is set; a change stays if its measured saving is real and it adds no second code path.

### GPU time and sequence

Every probe is inference on a saved checkpoint and pauses production through the existing managed stop and restart. Step 0 and the item 1 comparison share one cohort and can share one pause (about 15 minutes for Step 0, about an hour for the five variants; estimates from measured per-document times). Item 3's check is one more 54-document run (measured 390 s). Item 4 needs one profiled update before and one after (about 10 minutes each). The rolling limit is 240 paused minutes per day.

Sequence: Step 0 and item 4 start together. Item 2a is decided from Step 0's rows. Item 1's comparison runs in the same pause as Step 0 if its variants are ready, otherwise in the next. Item 3 follows item 1 so that pool measurements are taken under the final evidence kernel.

**Done means:** judged-only precision/recall, distinct facts, unjudged slots and paired first/last F1 plus fixed-target gold likelihood are reported; 2a is adopted or dropped by the registered curve (2b remains unapproved); item 1 is adopted or dropped on its admitted comparison; proposals are measured before changing draws; update phases are re-measured on the same batch. Adopted changes require conversion/documentation and exact reload/cursor/RNG/optimizer proof before continuing production. No-change and failed-idea verdicts are valid outcomes.

## Historical plan — address the implementation review (2026-11-11)

**Request:** address every finding from the eyeballed review of `67b24468..e5ef6c1f`. Implementation, verification and the subsequently owner-authorized production continuation below are complete; original restoration history remains dated. This is mandated implementation, not a new experiment or a reopening of H016. Production continuation used the live step3417 checkpoint, never the raw2074 verification input.

**Goal:** finish the diffusion mechanism, close its concrete integration gaps, and remove demonstrated waste without changing D1–D10. Correctness verification is part of implementation, not an experiment-survival prerequisite. Quality measurements must be reported honestly; they do not decide whether to complete the owner's required mechanism. Optional changes to the objective or output decision remain separate from these repairs.

### Evidence corrections and starting point

- The zero-initialized graph interpolation is real: `own + gamma * (all - own)`. At zero it blocks cross-slot influence and the attention query/key gradients through this path. One update moved gamma to `0.0001843995`; that does **not** establish an upper limit on later Adam updates or explain H016's result.
- Training currently advances sampled-hidden fields once with a detached prediction. It does not explicitly sample later reverse-process prefixes. This leaves D6's own-trajectory exposure incomplete; a common tensor representation alone does not close it.
- The adverse first/last result below came from a tiny zero-relation-compatibility fixture, **not the migrated checkpoint**. It cannot establish migrated-model quality, a suitable deployment K, or the cause of abstention.
- The completed real update was raw2074→2075 on 3 documents / 233 tokens: 49.2149 s, finite loss and gradients. The allocator's 38,303,690,752-byte backing peak is not peak live tensor memory. Production-shaped completion after the padding fix remains unmeasured.
- The earlier production-shaped run reached a nonfinite-gradient guard before its 600 s timeout. The subsequently corrected empty padded-CSR rows invalidate treating that run as a clean throughput measurement.
- Choosing the most probable legal non-gold corruption is the existing design, not a discovered random-sampling defect. Exact supplied fields are required functionality, not removable merely because their current callers are tests.

| Existing labeled fixture | First step | Last step | Interpretation |
|---|---:|---:|---|
| Gold NLL | 13.6408891678 | 14.3600902557 | Tiny inference-only fixture; harmful refinement here |
| Exact-fact F1 | 0 | 0 | No demonstrated fact recovery; no migrated-checkpoint quality conclusion |

Keep the completed 19 CUDA behavioral checks, 8 converter checks, real update/save/reload and proposed/provided extraction evidence. Rerun only checks affected by subsequent edits. H016's registration, `KILLED` verdict and frozen results remain unchanged.

**Deletion-only follow-through (2026-11-12).** Removed caller-free raw-event/combined-readout
wrappers, unused pool raw-field accessor, obsolete mixed/scorer/span-mean helpers, and
caller-free Rust test support. Tile parity still exercises the shared exact evaluator.
Removed orphan tests for deleted EXP004/NaN/tuning tools, the nonexistent
v10 gate and its unused bundle input, and the redundant direct mixer dependency. Keep
exact supplied primitives, CPU-oracle feature dependencies, manual platform diagnostics,
and historical pins/results. The deployed source/binary and running service are unchanged.

### Every review item and its disposition

| ID | Finding | Action | Completion evidence |
|---|---|---|---|
| R1 | Cross-slot path starts at zero | Initialize the existing learned interpolation nonzero; update explicit initialization/migration and parity expectations | Default initialized head responds to another slot's state; finite nonzero graph query/key gradients on a dependency fixture; no cross-document effect |
| R2 | Refinement benefit and abstention unresolved | Correct the fixture attribution; inspect real paired first/last output, target likelihood and decision losses | Same-document first/last table with checkpoint identity, uncertainty, K and cost; separate proposal misses from EMPTY and constraint rejection |
| R3 | Production cost, host CSR construction, repeated preparation | Complete the actual packed update; profile before replacing anything; remove repeated immutable work | Production configuration and actual shapes, update time, component times, throughput, allocation lifetime and peak-memory categories |
| R4 | Exact-field branches lack production callers | Retain the D2 exact-field primitive; distinguish it from an entity inventory; verify existing public paths | Supplied fields stay fixed across steps; supplied spans constrain legal endpoints without fixing slot assignments |
| R5 | Streaming adjoints retained with one attached pass | Compare the existing streaming path with the retained oracle at the same workload; simplify only if correct and affordable | Parameter/source gradient agreement and measured time/live-memory difference; one production implementation afterward |
| R6 | Only first own-prediction mixtures seen during training | Add sampled later detached reverse prefixes to the existing own-prediction branch | Training uses the same state transitions as extraction at every configured input depth; clean-target eligibility and deterministic resume unchanged |
| R7 | Wrong-corruption preparation has host readback and per-request operations | Preserve the hard-negative law; batch requested relation/endpoint decisions if profiling identifies material work | Same legal selected values and tie behavior, no fabricated wrong value on singleton support; fewer launches/transfers with measured cost |
| R8 | Negative-complement weight is 1 | Verify event masks, normalization and duplicate charging; keep weight 1 unless evidence supports a separate objective change | Positive/negative loss and gradient contributions by source; partial unknowns never become negatives; stable rare-event values/gradients |
| R9 | Modal proposal omitted when relation mode is EMPTY | Keep the unconditional modal rule; distinguish it from positive-conditioned proposal search | EMPTY-dominant and incoherent endpoint modes cannot force output; pooled positives still receive final exact scoring |
| R10 | “Round” names and old probe machinery remain | Rename current diffusion-step APIs together; extract useful regressions and remove obsolete execution machinery | All callers/docs migrated; no aliases; required exact-support tests still run independently; historical results remain reproducible from pinned commits |
| R11 | Invalid draws reported without a comparable baseline | Attribute rejection causes and measure valid unique gold coverage, not just raw pool size | Paired proposed/provided counts with actual draw denominators, rejection reasons, legal-support checks and sampling cost |

### Design choices and expected return

All gains below are expectations from the code, not measured quality or speedups.

| Choice | Expected gain and evidence | Incremental cost / effort | Decision |
|---|---|---|---|
| Leave gamma zero and wait for training | Preserves the old first-step computation; no initial cross-slot response | No code cost, but delayed graph learning of unknown duration | Reject as the completion default |
| Keep the scalar interpolation, initialize gamma to 0.1 | Opens the existing graph and its query/key gradient path immediately | No additional tensor/kernel; small migration/test change; changes initial predictions | Recommended implementation default; 0.1 is an engineering starting value, not a measured optimum |
| Replace gamma with a sigmoid or remove interpolation entirely | Sigmoid constrains mixing; full attention removes the scalar | Changes parameter meaning or applies a larger initial perturbation; no evidence of better return | Do not add either mechanism for this repair |
| Retain only the first detached prediction | Lowest extra forward cost | Does not explicitly expose later inference-prefix states | Insufficient for R6 |
| Sample a detached prefix depth inside the existing own-prediction branch | Supplies later states while keeping one gradient-bearing denoising pass | At most K−2 additional detached head steps; actual batch overhead must be measured | Recommended D6 completion |
| Backpropagate through every reverse step | Could learn multi-step credit assignment | More tapes, memory and objective complexity; not required by D4/D6 | Exclude |
| Optimize immutable metadata and batched corruption work, retain streaming initially | Removes proven duplicate work without changing probabilities or gradients | Local structural changes and equivalence checks | First performance option |
| Switch immediately to one retained backward, or replace the graph topology | Potential simplicity or compute saving | Live-memory risk or changed communication behavior, neither measured yet | Retained backward only after parity/cost check; topology redesign excluded here |

### Step A — active cross-slot communication

Files: `crates/dre-relations/src/{triplet_head.rs,graph.rs,triplet_head_tests.rs}`, `src/train/checkpoint_conversion.rs`, associated converter tests and initialization documentation.

1. Keep `own + gamma * (all - own)` and initialize new heads and newly introduced graph parameters in explicit old-head conversion to gamma=0.1. Do not add a second graph, a startup schedule, a sigmoid parameterization or a compatibility switch.
2. Preserve learned gamma and its Adam state on an ordinary native resume. A deliberate reinitialization of an already converted zero-gamma bundle is a separate immutable-output conversion, recorded as changed initialization, never presented as exact resume. Reset only moments of a deliberately reset parameter.
3. Retain the gamma=0 numerical self-only test as a mathematical regression, not the default production behavior. Replace the default first-step equivalence promise with exact retained-weight/moment preservation and a documented intentional output difference from active communication.
4. Exercise the **default** initialized head, not only a fixture manually set to gamma=0.75: changing one slot's soft relation/endpoints must affect a selected other-slot conditional. Check graph query/key gradients, padding, one-slot documents and document isolation. Preserve private self-edges for padded rows.
5. Report response magnitude alongside numerical repeatability. A changed scalar alone is insufficient; useful cross-slot quality is reported separately from the existence and gradient of the path.

### Step B — later reverse-state exposure without another training implementation

Files: `src/train/{production_triplet.rs,production_triplet_tests.rs}`, `crates/dre-relations/src/{field_state.rs,triplet_head.rs}`, `src/config.rs`.

1. Retain the 15% all-hidden atom, corrupted clean fields, shown sharpness, legal non-gold corruption, p_sm=0.5 and weight-1 clean-target objective. No replacement with prediction-only training; no loss masking of softly shown or wrong fields.
2. On each document's existing own-prediction branch, draw a target input depth `d` uniformly from 1..K−1 with a dedicated indexed RNG stream. With K=4, the attached denoiser sees inputs reached after one, two or three detached updates. Documents outside that branch retain their corrupted input.
3. Form the first own-prediction input as today with `advance_hidden(..., 0.5)`. For each additional prefix step, invoke the shared detached `step` and full revisable `advance(..., 0.5)`; all unsupplied fields, including softly shown ones, may then change. Exactly supplied constraints remain fixed. Freeze completed documents without preventing communication among active slots of a document.
4. For all-hidden documents, the first advance is identical to extraction's advance. Continue those prefixes through the same shared operation to obtain actual inference-origin inputs, not just distributions with similar sharpness. For other documents the prefixes expose revision of corrupted gold states.
5. Reuse the all-hidden pass-0 prediction where its inputs match. Keep assignment and clean target fixed across the prefix, detach every prefix output, and retain exactly one gradient-bearing denoising pass. Do not sample extra candidate pools or rebuild source metadata solely to advance a prefix.
6. Depth selection is document-indexed, independent of physical packing, and reproduced on resume. The maximum selected depth can drive work for a packed microbatch; do not estimate actual cost by multiplying an average document depth by 0.5.
7. Advance objective/RNG identities for the new sampling law and provide an explicit conversion. Preserve applicable tensors, optimizer, loader, cursor and RNG state; changed future RNG interpretation is not an old-policy exact continuation.
8. Verify identical training/extraction states for fixed all-hidden prefixes, recovery/revisibility after a confident error, target inclusion, partial-label negatives, and next-batch depth/corruption identity after save/reload. Report exposure counts by depth/origin and detached-pass count in existing diagnostics.

This completes required trajectory exposure. It does not assert coverage of every possible reverse state or authorize a long training run.

### Step C — supplied fields, circuit output and proposal losses

Files: `crates/dre-relations/src/{field_state.rs,triplet_head.rs,joint_circuit.rs,gpu_sampling.rs,gpu_pool.rs}`, `src/extract.rs`, `src/extract/{selection.rs,terminal.rs}`, existing extraction/circuit tests.

1. Preserve `FieldConstraint`, `with_supplied` and exact likelihood handling. An exact value for a particular slot/field is different from a set of allowed supplied entity spans. Do not convert an inventory into fixed slot answers, or remove exact conditioning because the CLI currently uses inventory constraints.
2. Verify supplied relation and endpoint subsets, conflicting/illegal constraints, zero-support events, EMPTY versus positive NONE, and persistence across every advance. Route an existing explicit-field caller through this primitive if one is found; do not invent a new external API to make a caller count nonzero.
3. Keep the centered evidence kernel and freshly normalized `joint_circuit.rs` path. Check hard constraints replace the matching soft factors, exact impossible events stay impossible without NaNs, and pooled candidates use the final circuit under the same constraints as sampling.
4. Attribute gold losses in order: legal representability → valid proposal presence → final tuple-vs-EMPTY odds → duplicate/ontology selection. Record both total positive mass and the best exact tuple probability to expose mass spread over alternatives. Neither mass spread nor F1=0 alone proves an abstention bug.
5. Keep greatest-slot odds for duplicate facts and the winning slot's event probability. Do not sum dependent proposals, relabel scores as calibrated document probabilities, introduce a learned final scorer or silently tune an abstention threshold.
6. Keep the legal unconditional marginal-mode proposal. EMPTY being its relation mode is an intentional reason not to append a positive modal tuple; 40 positive-branch draws still provide positive proposals. A positive-conditioned mode would be a different proposal design, not an obvious fix.
7. Split invalid draws by concrete rejection reason using the existing sampling/validation surfaces: unsupported token/byte combinations, invalid raw span boundaries/order, and supplied-span violations where applicable. Keep zero-support handling strict; never repair invalid draws into invented source spans.
8. Measure valid unique candidates and gold pool coverage at the actual K/draw budget. Check final-mode insertion is tied to the actual final step in any K=1/2/4 diagnostic, rather than an unrelated fixed four-step condition. Record variable total draw counts; do not call those an isolated K effect.

### Step D — production cost and simpler gradient/preparation work

Files: `crates/dre-relations/src/{field_state.rs,triplet_head.rs,graph.rs}`, `src/train/{production_triplet.rs,production_loop.rs,production_triplet_tests.rs}`, `docs/benchmarks/triplet_head_cost.md`.

1. Before optimization, obtain a corrected-baseline packed update on Spark using the actual saved production configuration and representative data identities. Record logical batch limits and physical rows separately. The prior logical8192token/128document and physical512token/2048query settings are a starting record, not a substitute for inspecting the active saved configuration.
2. Time source preparation, host legal-reference/CSR creation and upload, detached passes, corruption selection/readback, attached head, circuit losses, backwards and optimizer. Separate compilation/first-use effects, diagnostics and checkpoint I/O. Use existing profiling rather than permanent new monitoring infrastructure.
3. Account for parameters/Adam, encoder tape, source priors, state/reference tensors, graph indices, pool and circuit intermediates. Report live allocations if the allocator exposes them, backing/reserved peak, and process GPU residency separately. If live peak is unavailable, state that limit rather than equating it with backing bytes.
4. Build within-document CSR from document query ranges and reserve its exact edge count, retaining all edges and private padded self-edges. Share immutable metadata/reference tensors for the lifetime of the physical batch and its prefix steps; no unbounded cross-batch cache. Report actual `sum(q_doc^2)` rather than squaring a whole packed row.
5. Separate immutable pointer/support metadata from learned projections. Reuse the former between detached and attached paths; reuse the latter only with correct gradient ownership. A `.inner()` shortcut must not drop a required source/parameter gradient or retain a larger tape unnoticed.
6. Preserve the most-probable-other corruption rule. Batch requested relation/endpoint choices and their readback if measured worthwhile, with deterministic ties and unchanged behavior when no legal non-gold alternative has positive support. Avoid materializing every slot×token×byte combination.
7. Use the existing retained-gradient oracle to compare a single attached backward against streamed source/prior adjoints. Compare model and encoder/relation/source gradients, not just scalar loss. Select the simpler retained path only if it fits real packing and its cost is preferable; otherwise simplify the streaming code for one denoising pass while retaining its required memory separation.
8. Remove the superseded production path in the same change. Keep a small behavioral gradient oracle only if it protects a real numerical invariant; no production mode switch.

Performance acceptance is measured gain versus incremental memory and complexity, not a made-up speedup target. A low-cost real improvement can stay. Do not reduce the workload, graph connectivity, legal support or required reverse-state exposure to make a performance check pass.

### Step E — objective accounting and current-code cleanup

Files: `src/train/production_triplet.rs`, existing negative-loss tests, diffusion API callers, `crates/dre-relations/src/{triplet_head_tests.rs,soft_diffusion_probe.rs}`, related synthetic adapter/fixtures and current architecture documents.

1. Check each negative event is charged once under its source annotation policy, with explicit tuple/slot/document normalizers. Report negative complement, positive/EMPTY, coverage, evidence, alias and duplicate contributions separately. Preserve stable complement values/gradients near P=0 and P=1.
2. Keep negative-complement weight 1. The removed scorer's 0.1 coefficient applied to a different objective and supplies no conversion rule. Correct a proven mask/normalizer error; do not introduce a weight sweep or silently relabel partial unknowns.
3. Rename current reverse-process `Round`/`round_index`/`TRIPLET_ROUNDS` concepts to plain step names in one caller migration. Inspect language-server references first. Distinguish detached training passes, extraction steps and optimizer updates; preserve unrelated optimizer rounding and historical terminology.
4. `soft_diffusion_probe::exact_support` is still used by a permanent correctness test. Move its useful fixture/checks into the ordinary CUDA regression surface before deleting any H016-only training/report runner.
5. Retain frozen ledger/results, source pins and required paper references. The historical training implementation is recoverable at its pinned commit, not kept as a dormant second model. Remove only obsolete adapters/fixtures after checking their current references; retain fixtures still needed by behavioral tests.
6. Update the current SPEC, diffusion design, integration instructions, cost note, README and reference baseline to match the final choice. In the reference note, move superseded initialization/training proposals into dated history rather than deleting source requirements. No D1–D10 weakening is proposed.

### Step F — integration, Spark verification and completion

**Order and ownership:** one owner fixes the head/state and prefix contracts in A/B first. Output/support work C and objective-accounting cleanup E can then be independent slices with separate files. One owner handles `triplet_head.rs` and `production_triplet.rs`; shared-file edits are sequential. Metadata optimizations D use those settled interfaces. Checkpoint/config changes accompany each semantic change, not a late repair. Integrate once, then run affected checks.

- Use remote Spark CUDA for every model execution. Reuse the isolated source/build cache; do not run a local CPU model as a substitute.
- Preserve the existing managed save/pause/resume, exclusive GPU locks, private-worker termination and service-recovery checks. Build before the GPU pause. Derive the run limit from observed startup and workload cost; a timeout must not leave private workers or production stopped.
- Run the affected behavioral checks: default graph response/gradients, padded/document-isolated attention, all sampled input depths, exact supplied fields, negative/partial semantics, final-circuit ordering, duplicate invariance and sampling legality. Reuse existing tests; add only missing consumer-visible cases.
- Exercise explicit conversion plus real forward/backward/optimizer/save/reload on the final integrated version. Compare retained tensor/moment payloads, changed parameter initialization, data position and next-batch corruption/depth choices. Preserve immutable input bundles.
- Complete a production-shaped update and proposed/provided extraction. Report any unresolved time/memory limitation as incomplete verification, not as a successful production check. No automatic series of long retries or training run.
- On a fixed labeled diagnostic cohort, show first/last gold likelihood and TP/FP/FN/F1 side by side, matched by document and checkpoint. Include fixed-target reveal, confident-error revision and cross-slot perturbation. Pair-bootstrap document differences where the cohort supports it; do not confuse document uncertainty with seed/checkpoint uncertainty.
**Superseded budget note:** the following K1/2/4 observations and K4 default belong only to the historical mechanism. Current H033 uses a retrained K12 grid; none of these earlier checks verifies it.

- Report K=1/2/4 costs/outcomes only where actually exercised. K4 remains default; K1/2/4 modal-budget behavior was tested, but no three-budget native quality comparison was run. Neither tiny fixtures nor the adverse native54 result is an automatic implementation gate.

**Complete means:** R1–R11 each has an implemented repair or an explicit evidence-backed retain decision; later prefix exposure and active default communication work; exact constraints and normalized circuit-only output remain; migration/resume are explicit; real Spark verification covers changed behavior at production packing; obsolete current paths are removed; affected documents and the local report are updated and source changes committed. No claim of improved quality follows merely from finishing these implementation steps.

### Implemented repairs and retained decisions

| Finding | Implementation /evidence |
|---|---|
| R1 | Default/new-conversion gamma0.1; native gamma/moments preserved. Default-gamma controlled response0.0322100 and Q/K gradients0.00172147/0.00215306; native update gamma0.10018348. Response is not quality benefit. |
| R2 | Exact supplied-field primitive retained; ordinary CUDA exact-support, conflicting/illegal support and source/NONE gradients pass. Inventory is not a fixed slot answer. |
| R3 | Indexed document depths1..K−1, first hidden advance then full detached revisable prefixes, one attached pass. Production depth0/1/2/3 counts45/16/21/8; resume/packing/extraction-prefix parity pass. |
| R4 | Legal reference/support preserved, no fabricated wrong value on zero alternative support, disjoint rejection reasons and actual modal budget; Unicode, NONE/EMPTY and supplied inventory regressions pass. |
| R5 | Exact-reservation document CSR supports interleaved slots and private padded self-edges. Immutable pointer support reused, per-pass source/NONE values still differentiate. Streaming is the sole production path: full packing fits; retained test oracle agrees, but retained real-packing affordability was not established and no biased tiny-cost speedup is inferred. |
| R6 | Matching/all-hidden predictions reused when identical; one attached weight1 loss.18 physical detached passes across five batches; extra eight prefixes measured4.693156s. |
| R7 | Most-probable legal non-gold corruption/ties retained. Corruption6.988412s/575.909841s does not justify a new selector/batching design; law and zero-support behavior tested. |
| R8 | Negative coefficient1 retained; positive/conditional EMPTY/partial-negative/source-false and valid auxiliaries reported separately. Actual positive2.64792784, partial-negative0.14122493, source-false0.00795623; conditional EMPTY0 for this batch. Full gradient accounting oracle passes. |
| R9 | Final circuit event versus own EMPTY, max winning-slot odds/probability and unconditional modes retained. K1/2/4 final-modal behavior and duplicate/selection cases pass; both public CLI modes pass. |
| R10 | Plain step APIs/JSON and distinct optimizer-update/denoising-pass telemetry; no aliases. H016-only runner/fixture removed; permanent exact-support case ordinary. Historical/frozen evidence unchanged. |
| R11 | Draw reasons/denominators, positive mass versus best retained tuple and gold loss through pool/EMPTY/positive competition/ties/final selection reported.54 proposed/42 provided successes;12 ambiguous shared-span inventories rejected explicitly. Counts are unique slot/raw events, not cross-slot distinct document facts. |

Final source78294677 passed CUDA compilation;17 pure/conversion+16 CUDA cases, one added attribution case and real native54 representatives passed. The actual production-shaped raw2074→2075 update used90documents/8117tokens,575.909841s, loss2.849367611, finite gradient norm23.750993246 and49,644,830,720B backing peak (not peak live). Native save/reload and explicit previous-policy byte preservation pass.

One fixed native54 all-mode run completed. Proposed step1→4: TP/FP/FN63/11/224→64/50/223, F1.34903047→.31920200; fixed first-assignment NLL6.54812314→7.21191121 on52 paired positive documents.53-cluster document bootstrap ΔF1−.02982848 [−.06498175,.01421423], ΔNLL+.66378807 [.38044577,.97256283]. This checkpoint shows no refinement benefit; finishing the mechanism is not a quality verdict. Full evidence and limitations: `docs/benchmarks/triplet_head_cost.md` and Spark `/home/christos/dre-scratch/soft-diffusion-final-20261112-followthrough3/evidence/`.

### Owner-authorized production continuation — completed 2026-11-12

Original authorization, fulfilled below:

After the final-window report/commit, stop/save the old USER service at an update boundary, record the real current `run-1823b/latest`, and convert that live raw checkpoint into a fresh immutable initialization bundle. Preserve applicable weights/Adam/cursor/RNG/schedule; explicitly record new parameters/identities. Build final committed code in a new pinned source/binary directory, retaining old pinned source/unit rollback. Keep production packing and validation cadence, existing idle-GPU/previous-trainer/heartbeat/watchdog guards and child semantics. Start through the normal unit pattern and observe the first finite new update, time/memory/soft-state metrics and checkpoint. Record the actual cutover and rollback command in README/report and commit; no push. This continuation is owner-authorized, not implied by the quality result above.

Actual cutover: the old USER service reached/saved step3417 in `/home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/run-1823b/latest`. Its source, weights/Adam, options and old pinned source remained untouched. The separate immutable initialization is `/home/christos/dre-scratch/triplet-runs/soft-diffusion-20261112-2c239a69/initial-bundle`; compatible tensors/moments plus exact cursor/full-u64 RNG/schedule/counters were preserved. Legacy raw conversion directly records v7 architecture/v5 objective/v3 RNG and gamma0.1; applying old-native policy conversion again would be incorrect.

Final committed2c239a69 was built with `--release --features cuda --locked` from the NEW pinned `.../soft-diffusion-20261112-2c239a69/source` in301.873s, not the `/tmp` source (only compiled target cache reused). The same USER unit now uses sibling `bin/prod_train`, `options.json` and `run/`, MainPID3353076/GPU child3353079 at final observation.128documents/8192tokens, row512/2048, FP32/unfrozen encoder, indefinite training, eval24/checkpoint1 cadence, source/binary+idleGPU/previoustrainer checks and fast-core/parentchild supervision are unchanged. Existing unrelated watchdog timers were not altered; a separate instance of the existing heartbeat observer watches the new run and reported healthy.

First update3418 and checkpoint3418 observed:5documents/8082tokens, two physical microbatches,242.600251s, finite loss10.1931716204 and norm89.6945255306, allocator backing peak57,838,414,848B (not peak live); gamma0.0998427868, field visibility/strengths, depth0/1/2/3 counts1/2/1/1 and six detached passes recorded. Service remains active/running; only its parent/child prod_train processes and its GPU owner remained, both execution locks released. Pause8.950317min; rolling used108.317333/240min at03:57:54Z. Evidence: new root `evidence/{summary,first-update,resume-preservation,final-live-state,cutover-pause}.json`.

Rollback: stop the new heartbeat timer and shared service, restore the retained `.../soft-diffusion-20261112-2c239a69/rollback/dre-shared-scorer-20261101.service` over the user unit, daemon-reload and start it. README contains the exact commands. This returns to the untouched old step3417 checkpoint, not to new-head progress. No rollback was performed; continuing training is explicitly owner-authorized despite adverse private-cohort refinement numbers. No push.

## Original restoration plan and implementation history (2026-11-11)

**Scope: mandated implementation authorized (2026-11-11).** Complete phases 3–8 of the owner's required diffusion refactor. Correctness and D1–D10 contract checks verify the implementation; experiment survival is not a prerequisite for completing it. The owner explicitly lifted implementation admission after H016 failed, while requiring its `KILLED` result and all evidence to remain recorded. No production cutover, deployment, long training, new experiment or phase-9 enhancement is authorized. The admission gates below are dated history of the earlier staged authorization, not current completion instructions.

**Why.** Between 2026-10-29 and 2026-11-02, the head lost the required diffusion mechanism: training stopped showing corrupted gold states, each slot received only its own detached marginals as feedback, slots stopped seeing each other, and a separate tuple MLP became the final output scorer. Detached predictions are not themselves the defect—S1 uses a detached first pass. The defect is training only on self-generated states without corrupted gold, alongside the lost soft-mask and cross-slot paths.

Measured on the production mean on 2026-11-11 (216 validation documents): gold log-probability per factor at round 1 equals round 10 within 0.1 nat, while rounds take 54% of update time. This shows the cost of ineffective refinement; the missing mechanisms, not a flat metric alone, establish the contract violation. The contract, its two sources (soft masking and Codpula), the owner's decisions and the history are in [docs/references/soft_diffusion.md](docs/references/soft_diffusion.md); `AGENTS.md` makes it binding. The ranked candidates in the bottleneck search below are superseded where they assume the tuple scorer stays.

**Target (D1–D10).** Each annotation field carries a distribution `Z` and visibility `ρ ∈ [0,1]`. The denoiser reads `(1−ρ)·mask + ρ·ΣZ·E` and other slots' current states; the Codpula circuit supplies the joint distribution under that soft evidence. Training corrupts gold and uses detached first-pass predictions before a gradient-bearing denoising pass. Extraction starts all unsupplied fields hidden, refines for K steps and reads facts from the final circuit, without a separate final scorer.

**Reviewing the edits.** Concrete details below are restored from the earlier plan and reference design. Each **Edit rationale** distinguishes a mathematical correction, an untested design alternative or an execution-policy change. Proposed numbers remain visible; withdrawn experiments are not reauthorized. This is not a new implementation or a new experimental result. The reason for restoring the Why paragraph, target, API names and defaults is simple: their deletion lost useful evidence and specificity, not unnecessary complexity.

Comparison points: `69353cdb` contains the earlier committed plan/reference; `87ad6cd0` contains the rewrite; `62fe5837` restores Why. The intervening expanded draft was not committed, so its additional details are restored from the recorded draft rather than presented as a Git-recoverable version. Review the old and current wording alongside the local rationale; neither an estimate nor an editorial explanation counts as experimental evidence.

### Design choice and expected return

| Candidate | Expected gain and evidence | Cost and effort | Decision |
|---|---|---|---|
| Retune the existing recurrence and final scorer | Small change; no evidence it restores corrupted-state learning or slot communication | Low engineering effort; retains ten-round work and the wrong output mechanism | Reject: fails the owner's requirements |
| Restore soft-state denoising around the existing circuit | Directly restores the missing input, target and interaction paths; S1/S2 motivate them, but task-specific gain remains unmeasured | Moderate rewrite of head, training and extraction; reuse encoder, circuit and pointer weights | Chosen: best expected gain per cost |
| Replace the encoder/circuit as well and add all research-watch ideas | Could raise capacity, but no evidence these changes address the present failure better | Highest compute, migration and attribution cost | Defer: first establish a useful diffusion process |

**Delete in the replacement:** the own-evidence ten-round training objective; `set_relation_gold`; `relation_strength`, `token_strength`, `byte_strength`; `field_gates`; `feedback_context_input`/`feedback_context_output`; separate tuple `scoring_output`; scorer pool replay and its losses; self-only slot edges; obsolete fixed-ten-round configuration. The ten-row step embedding was originally to become one learned bias copied from row 0; continuous noise/progress conditioning is a later proposed alternative, to be assessed explicitly rather than silently substituted.

**Keep:** encoder and relation definitions; H2 span prior; pointer heads; normalized joint circuit and document latent; exact conditional queries through `CircuitEvidence` and `CircuitCall::weighted`; slot planning and matching; circuit candidate sampling/pooling; same-entity linker and duplicate detector where independent of the removed scorer. Keep tuple features needed by `evidence_for_candidates`. Migrate semantically unchanged weights. Numerical first-step equivalence is a test, not an assumption.

### Order and ownership

```mermaid
flowchart TD
  P0[0 Register and review cheapest probe] --> P1[1 Offline mathematics and state probe]
  P1 --> P2[2 Minimal synthetic denoising probe]
  P2 --> P3[3 Shared head and state interface]
  P3 --> P4[4 Training objective]
  P3 --> P5[5 Extraction and output]
  P3 --> P6[6 Checkpoint migration]
  P4 --> P7[7 Diagnostics and short GPU verification]
  P5 --> P7
  P6 --> P7
  P7 --> P8[8 ROI decision and cutover]
  P8 --> P9[9 Only justified enhancements]
```

One integration owner fixes the state and loss contracts first. Training, extraction and migration can then be independent implementation slices; no parallel edits to the shared head. These are future tasks, not agents launched by this plan.

**Edit rationale — sequence changed, not just wording.** The earlier expanded draft put the ledger and critic in phase 7, after core implementation and synthetic training. `experiments/README.md` requires prospective registration and the cheapest surviving tier before the full build. That is why admission now comes first. The original parallel slices—training, extraction and migration after the shared API—remain.

### Phase 0 — Register the mechanism before building it

Files: `experiments/ledger/`, `experiments/README.md`; reuse `tools/runner.mjs`, `tools/validate-entry.mjs` and `tools/decide.mjs`.

1. Allocate the next unused ledger ID (H014 was the next candidate when this plan was drafted). Pin source revision, checkpoint, document identities, random streams, metrics and compute limits.
2. State the predicted signature: informative soft input improves a fixed hidden target's conditional log-probability; cross-slot communication affects another slot's answer; learned reverse steps recover from wrong states rather than merely repeat them. Initial task-effect magnitude is unknown. Require a signal distinguishable from measured noise, not an invented number of F1 points.
3. Derive the corruption distribution, continuous visibility schedule, likelihood estimator and task adaptations from S1/S2. Separate paper equations from project choices. Specify which exact observations are conditioned on and which uncertain fields remain targets.
4. Obtain an independent `falsification-critic` review before running the probe. Commit the reviewed registration; confirm its schema and runner dry-run. Any necessary report support is a separate preparatory tooling change, not permission to build the full model first.
5. Register offline and minimal synthetic tests first. Later training comparisons need their own frozen scope and admission after these survive. Accept only the verdict computed by `decide.mjs`; no hand-written override of a killed entry.

**Output:** reviewed, committed test definition and executable cheapest tier. No full head rewrite or long training yet.

**Admission status (2026-11-11).** H014 was withdrawn before official execution after unauthorized prospective-fixture exposure; it is not a computed `KILLED` verdict and will not be tuned/rerun. H015's legal-pair-marginal-centered kernel formally `SURVIVES`: fixed-target ΔNLL −0.224201, 95% CI [−0.233699,−0.214453], with 34,176 arithmetic checks (2.27 s, approximately 70.5 MB CPU, no GPU). This establishes only arithmetic compatibility on the exposed designed cohort. H016's exact shared CUDA slice completed 64 updates and checkpoints40/48/56/64 on32heldout documents, passing mandatory correctness checks, but officially `KILLED`: incremental graph communication moved in the wrong direction. The registered candidate must not be tuned, trained longer or used to admit production migration. Full caller/scorer/checkpoint cutover remains blocked; a different mechanism requires a new prospectively reviewed entry. Exact supplied sampling's zero-support behavior remains a required future production-migration verification; this synthetic decoder used exact event scores, not sampling.

| H016 paired diagnostic | Control / first | Treatment / last | Difference, 95% paired-document CI |
|---|---:|---:|---|
| Fixed hidden target, reveal k0 / k4 NLL | 1.328808 | 0.693577 | −0.635232 [−0.637267,−0.633185] |
| Wrong-state target, step1 / step4 NLL | 2.818779 | 2.441510 | −0.377268 [−0.379585,−0.374938] |
| Noise-penalized graph contrast NLL | 1.328815932 | 1.328826969 | +0.000011037 [+0.000003039,+0.000019038] |
| All-hidden gold NLL/document, step1 / step4 (descriptive) | 16.249578 | 13.559463 | −2.690115 [−2.693598,−2.686673] |
| Exact-fact F1, step1 / step4 (descriptive) | 0 | 0 | 0 [0,0] |

The first three rows are the unchanged registered down/min_effect0 signatures; the graph row fails. Descriptive first/last rows do not replace admission criteria or hide absent exact-fact recovery. All rows average the four frozen late checkpoints equally, with32paired documents and the existing2000-resample bootstrap; they do not estimate seed/checkpoint uncertainty. Actual CUDA test86.757s, successful cached compile224.656s then2.411s for unchanged Rust, successful managed pause5.670417min; the preceding stack-failure pause3.9627min was also charged and production resumed after both. Peak GPU memory was not instrumented by this probe, so no measured memory or production-quality/throughput claim follows. Initial2MiB libtest stack failed on finite nested frames exceeding2MiB; the approved16MiB test-stack/canonical GPU_ENV correction changed no numerical definitions. An accidental arm label in report semantics was removed before official decision, regenerating only metadata from identical immutable raw/checkpoints without another GPU run. Official result: `experiments/results/H016-synthetic-soft-denoising.json`; model source4a060cc0, registrationcf3cebbe. Preserve the frozen entry, raw/snapshots, actual environment/timings and original refused reports; no deployment or longer-training retry.

Tooling completion: the standalone synthetic adapter imports `dirname` for its default fixture path. Its CLI may omit `--fixture`; an offline smoke on the same frozen raw/checkpoints writes only disposable output, without rerunning the model or changing official H016 provenance or its `KILLED` verdict.

**Owner implementation exception (2026-11-11).** The owner explicitly answered **yes** to: “Do you explicitly authorize completing this mandated refactor despite H016’s failed result, while keeping that result recorded?” This lifts implementation admission only for phases 3–8: complete the shared state/head, corrupted-state training, circuit-only extraction and explicit checkpoint migration, including scoped correctness verification. H016 remains `KILLED`, with its frozen registration, verdict and evidence unchanged. No deployment, production cutover, long training, new experiment, phase-9 enhancement or weakening of D1–D10 is authorized. The historical blocked-admission statements above describe the pre-exception decision.

**Implementation status (2026-11-11).** Phases3–8 are complete within the implementation-only exception: the sole shared FieldState/TripletDenoiser step, detached corrupted-gold training, circuit-only extraction, explicit raw/averaged checkpoint conversion, obsolete-path removal and current API documentation are integrated. Scoped CUDA/file checks passed, including exact support, partial-label/negative semantics, interaction and first-step reference parity. Actual raw2074 load/update/save/no-update reload and saved2075 proposed/provided extraction passed at a declared short workload. The original production-shaped nonfinite failure and600s/57,856MiB observation remain recorded: its empty padded-CSR defect was reproduced, corrected with self-only padding edges and verified by full-step value/leaf-gradient equivalence at γ0/.75 and the formerly failing real workload. Exact native optimizer tensor/scalar/metadata reload equality was proved independently of container order. Production-scale completion/throughput and peak live memory remain unmeasured; the smaller smoke is not such proof. H016 remains KILLED, all historical evidence preserved, and production is unchanged. No deployment or new experiment follows from completion.



### Phase 1 — Offline mathematics and state probe

Use a disposable Bun finite-domain script and existing reports. No model training or GPU needed. Save useful numerical results, then remove the script.

| Question | Check | Failure caught |
|---|---|---|
| Are field states actual distributions? | Enumerate legal values, inactive/EMPTY mass and invalid spans; sums equal one. Handle one-value support without dividing by `log(1)`; empty support is rejected or mapped to the already defined inactive state. | Entropy calculated on subprobabilities; invented probability mass |
| Does soft evidence behave correctly? | Enumerate a small joint circuit directly; compare weighted normalizers, marginals and finite-difference gradients. At `ρ=0`, recover the unweighted circuit; legal alternatives retain support. | Double-counted evidence, wrong normalizer or gradient |
| Is corruption training well-defined? | Write `L = E[t∼q, s∼C_t(x)][w(t)·−log pθ(x_target∣s,t)]`. Derive `w` from the chosen objective and sampling law, including any all-hidden atom. Check finite endpoint behavior. | False equivalence between document averaging and `1/t`; targets hidden from the loss |
| Does the diagnostic compare like with like? | Hold the target field and tuple fixed while revealing other fields; compare per-example deltas with the same source and legal support. | Apparent improvement caused only by fewer variables being scored |
| Is the planned graph affordable? | Calculate edge and activation sizes from existing packed shapes, including Q=2,048 (4,194,304 directed pairs per document). Separate measured shapes from estimated bytes/time. | Small-fixture estimates hiding production memory cost |

Initial numerical proposals: `η=0.5`, K=4, `p_sm=0.5`, positive evidence strength initially 3 nats. Freeze corruption sharpness, wrong-state frequency and visibility parameters in the reviewed entry before measuring their effects; do not turn guesses into owner requirements.

The full original noise distribution, sharpness range, wrong-value rate, visibility equation and initial scalars are restored in the reference note's [baseline design](docs/references/soft_diffusion.md#baseline-design-chosen-2026-11-11-under-the-owners-delegation). They are candidate settings to assess here, not missing details to invent independently.

**Advance only if:** the registered offline checks survive. A faulty kernel or estimator is redesigned and registered before proceeding, not patched after seeing a favorable result.

### Phase 2 — Minimal synthetic denoising probe

Use the smallest existing circuit/head surface capable of expressing the dependency, not a new production pipeline. Execution target: the remote Spark GPU, with CUDA enabled, for all model probes and integrated checks in this plan. Use the existing runner-managed save/pause/resume procedure and a time limit derived from existing operator timings. This replaces the CPU-first proposal; a local CPU toy is not a substitute for the target backend.

- Generate train/held-out documents with two facts sharing an entity, and a relation whose answer depends on the object's context. Keep entity names and combinations disjoint across splits.
- Train on corrupted annotations with detached soft predictions and a gradient-bearing denoising pass.
- Measure fixed-target conditional likelihood, exact fact recovery, repeated facts, recovery from an initially wrong confident field, and step-1 versus step-4 results.
- Separately perturb another slot's state, and compare intact versus disabled cross-slot messages. Compare corrupted-state training with own-prediction-only training where the probe budget allows. These comparisons attribute benefit; do not require that every alternative has zero gain.
- A useful signal must exceed measured noise and justify its added work under the registered decision rule. No measurable targeted effect ends this candidate; do not start a full build or retry longer with unchanged assumptions.

**Output:** a reproducible result demonstrating the mechanism can use soft state and other slots. Keep a deterministic behavioral regression fixture after success; remove disposable probe machinery. Synthetic success is necessary evidence here, not proof of real-data quality.

**Restored probe specifics and edit rationale.** Use two or three facts, including a shared subject; measure step 1 versus step 4 exact match, repeated-fact share and fixed-target likelihood. The original alternatives were own-prediction-only training and `γ=0` communication. Keep them for attribution, but replace "both show no gain" with the registered difference: another method can also learn the task. The original CPU estimate was minutes; the GPU fallback was `src/eval/integration_suite.rs` within 300 seconds. These are retained only as historical, unmeasured estimates: Spark GPU execution is now the target, not a fallback. Neither estimate proves the whole training probe fits; include compilation, startup and save/resume separately before admitting a pause.

### Phase 3 — Shared head and soft-state interface

Files: `crates/dre-relations/src/{triplet_head.rs,graph.rs,plan.rs,triplet_head_tests.rs,triplet_tests.rs}`. Earlier inspection sizes were 1,095 lines for `triplet_head.rs`; line counts are historical navigation context, not an implementation limit.

| Component | Implementation contract |
|---|---|
| State | `FieldState` replaces `TripletEpisode.previous_marginals`; proposed layouts and normalized inactive-mass requirements are in the reference baseline. Remove obsolete `previous_hidden`, `repeats`, `root_summary`, `circuit_confidence`, `relation_gold`, `round`. Store any selected progress representation consistently in training and extraction. **Review:** keep the `persist_marginals` representation (`e = Z_R(EMPTY)`, endpoint tensors sum to `1−e`); positive-branch NONE mass stays in its existing endpoint entry, while inactive mass `e` is read separately from the relation state, never merged into NONE. Store distributions and a per-field absent marker, recompute visibility from the state; no progress representation is stored. |
| Soft query | `(1−ρ_f)E_MASK,f + ρ_f Σ_v Z_f(v)E_f(v)` in `relation_field`, `subject_field`, `object_field`; remove additive `neural` and obsolete field gates. Full legal support; no hard predicted commitments or top-k truncation. **Review:** start and end inputs are averaged into `subject_field`/`object_field` exactly as today's masks are, so an all-hidden query equals today's; formula in the reference note. |
| Visibility | Learned confidence-dependent visibility initialized to slow-start progress. Constrain scale to `[0,1]` and entropy slope nonnegative; hidden means exactly zero. Permit visibility to fall when an answer changes. Use the same equation in corruption and inference. **Review:** the confidence statistic is the state's largest probability, not `1−H/log n`; with entropy an answer flip on a 4,097-token document raised visibility from 0.73 to 0.80, with the largest probability it falls from 0.79 to 0.45. The slope constraint applies to that statistic. |
| Circuit evidence | Use `CircuitCall::weighted` with the phase-1-checked likelihood and correct weighted normalization. Remove `strengths_for_state`, `EvidenceStrength` and `relation_weights`' gold branch. Never repeatedly multiply earlier posteriors into the new one. **Review:** the weighted joint is already normalized. H015 supersedes the historical offset `1−e` with `(1−e)U_f(v)`, where token/byte `U` are marginals of the same uniform legal-pair joint. This removes endpoint evidence under ignorance for every mixed `e`, not only at exact EMPTY. Relation offset remains 1; `κ = 9·σ(raw)`, initial 3. The original rationale remains in the reference note as history. |
| Progress | Original proposal: replace ten-row embedding with row-0-initialized bias, letting state carry progress. Later proposal: continuous noise/progress input. Phase 0 selects one; neither has measured superiority here. First-step preservation must be tested under the selected design. **Review:** decided — row-0 bias, no progress input; training's `t` has no counterpart at an extraction step. The later proposal stays recorded as the alternative. |
| Cross-slot messages | Read current soft states of all document slots, not just source features or each slot itself. Begin with all-to-all attention. An interpolation initialized to self-only may ease migration, but a zero unused interaction path is not completion. **Review:** the existing `GraphMixer` with a complete within-document edge list; about 4.3·10⁹ multiply-adds per 2,048-slot document per pass, half of one slot-to-source attention (computed, not timed). |
| API | Original `step(plan, slots, cache, context, relations, domains, state, supplied) -> TripletStep`; `TripletStep::predicted_state()` exposes marginals currently computed by `advance`; `FieldState::advance(&predicted, η)`; `FieldState::from_shown(assignments, shown mask, sharpness a, wrong values)` is the gold-to-state constructor. Add a progress argument only if that design is selected. Sampling stays separate. |
| Memory | Reuse state buffers where safe; avoid duplicated Q×T tensors and tapes. Measure full packed shapes. If all-to-all is too costly, choose a measured cheaper communication topology that still lets slots exchange information; no silent self-only return. |

Behavior checks: normalized state after repeated updates; finite gradients through visibility/evidence; exact supplied fields stay fixed; wrong unsupplied values remain revisable; cross-slot perturbations change the intended other-slot conditional; document boundaries prevent cross-document messages. Run the existing crate checks after integration, not independently inside each worker.

**Restored test details and edit rationale.** In `triplet_head_tests.rs`/`triplet_tests.rs`, test no-state versus the old first-round fixture, `γ=0` versus the self-edge graph, zero visibility for absent state, increasing visibility as normalized entropy falls, gradients of the three visibility parameters per family, and normalization after advance including EMPTY. For an informative true field, compare the direction of another target's likelihood change under sharp soft versus hard evidence; do not assert their values are equal. Keep legal alternatives nonzero. The draft's bit-for-bit parity promise becomes measured numerical parity because changed operation ordering can round differently. After integrated caller migration run `cargo check --locked --offline --features cuda --lib --bins` from the remote Spark source checkout; compilation alone does not establish GPU gradient behavior.

**Architecture review (2026-11-11).** The **Review** entries in the table above are the rules to implement after their admission gates; the reference note retains original proposals and the dated H015 correction. Visibility rises with the state's largest probability and can fall on revision; exact EMPTY and legal-pair ignorance send no endpoint evidence; `κ` never exceeds 9; each step weights the fresh unweighted circuit call. H015's symbolic kernel correction does not itself establish useful denoising or authorize the full head.

### Phase 4 — Training objective

Files: `src/train/{production_triplet.rs,production_loop.rs,production_query.rs,production_triplet_tests.rs}`, `src/config.rs`.

Original inspection size: `production_triplet.rs` 1,497 lines. Concrete retained losses: `document_event_loss`, `partial_negative_tuple_loss`, `coverage_loss`, `evidence_loss`, alias and duplicate losses. Removed losses/settings: `candidate_score_loss`, `pool_score_loss`, `candidate_score_loss_weight`. The per-round streaming adjoint machinery reduces to the one gradient-bearing pass; inventory and encoder dependencies must still be preserved.

1. All-hidden detached pass: keep gold-to-slot matching and required candidate/negative inventory.
2. Corrupt assigned gold with the registered distribution. Draw randomness from existing document/slot/field-indexed streams so resume is reproducible. Partial-source unannotated tuples stay unknown; only justified negatives or exhaustive unmatched slots become EMPTY targets.
3. Detached denoising pass: predict from corrupted soft states. Use these predictions for the registered fraction of second-pass states, including exposure to incorrect confident predictions.
4. Gradient-bearing pass: optimize the derived clean-target conditional likelihood. Softened correct fields and wrong fields remain targets; only exactly observed correct fields can be removed from that target.
5. Preserve negative, coverage, evidence-span, alias and duplicate objectives with their own validity/annotation masks. Remove scorer losses and configuration; do not apply one blanket shown-field mask to unrelated losses.
6. Retain one head tape and the required encoder backward. Recalculate packing from measured peak memory. Count detached passes and inventory work as real cost.

**Architecture review (2026-11-11).** Item 4's weight is decided: weight 1 on the gold-tuple event likelihood of every slot with a known target, at every `t`; `1/t` is not used, because the scored set does not shrink with `t` here and `1/t` has infinite expectation under uniform `t`. When `t=1`, pass 1 reuses pass 0's prediction (same all-hidden input), saving one detached forward in at least 15% of updates. The corruption law is kept as restored. Reasoning in the reference note under Training.

Metrics: noise level, visibility and entropy by field family, separate loss terms, evidence strength, cross-slot interaction, gradient norms, time and memory. Sample assignment stability on a fixed diagnostic subset; do not build a history cache for every streamed document.

**Restored metric mapping and edit rationale.** `metrics.jsonl` records t, shown-field share, separate losses, `ω`, `κ`, `γ`, mean visibility by family; obsolete `rounds[]` is replaced by named denoising-pass/validation-step data. The draft requested assignment changes since each document's previous exposure. Restricting this to a fixed diagnostic subset is a cost/design choice to avoid a corpus-wide history cache, not a mathematical requirement; record the subset and interval so a reviewer can judge its representativeness.

Tests cover loss-target inclusion, exact-condition exclusion, wrong-state correction, partial-label semantics, negative-only documents, supplied-entity boundaries and deterministic resume. Existing scoring-only tests disappear with the scorer.

The original CPU cases were shown-mask statistics, "fully shown triple carries no loss" and "wrong shown value is in the loss." These cases now target Spark's CUDA backend. Correct the second to exclude only exactly observed targets from the denoising term, not softened targets or unrelated auxiliary losses. Keep the three named GPU regressions: checked negatives, WebRED negative-only and boundary mask.

**Cost hypothesis:** fewer gradient-bearing head passes should reduce update cost. The historical 54% round share is not enough to promise a 40% total saving: new graph work and matching remain. Measure tokens/s, documents/s and peak memory at production packing.

**Restored estimate and edit rationale.** The draft estimated three head forwards and one backward instead of ten of each, reducing the head's update-time share from measured 54% to about 13%, or roughly 40% total savings. The 13% and 40% are unmeasured estimates, not results. New all-slot attention and unchanged inventory work make linear pass-count extrapolation unreliable; keeping the estimate visible lets the runtime measurement confirm or reject it.

### Phase 5 — Extraction, probability and abstention

Files: `src/extract.rs` (671 lines at the earlier inspection), `src/extract/{selection.rs,terminal.rs,rounds.rs}`, `src/extract/tests.rs`, `crates/dre-relations/src/{gpu_pool.rs,gpu_scorer_replay.rs,pair_context.rs}`, `src/bin/{extract.rs,collect_training_tuples.rs,triplet_influence.rs}`.

1. Start unsupplied fields hidden; run the shared reverse operation at K=4 initially. Preserve supplied entities as exact constraints.
2. Sample circuit candidates during refinement, preserving candidates as proposals rather than irreversible commitments.
3. At the last step recompute every pooled candidate's normalized circuit event probability. Rank/abstain using explicitly named log odds against EMPTY where appropriate. Do not label log odds or a maximum over slots as a calibrated document probability.
4. Specify aggregation across slots and duplicate removal before changing selectors. Repeated proposals of one fact must not inflate its probability merely by appearing more often.
5. Remove `scoring_output`, `score_record_union`'s obsolete scorer path, `gpu_scorer_replay.rs`, scoring losses and dependent callers. Retain `pair_context.rs` and tuple features only where the evidence-span head still needs them.
6. Migrate extraction, training-tuple collection and influence diagnostics to the shared state/probability interface; delete tools only if their purpose is obsolete.

Checks: a pooled candidate is re-ranked when later evidence changes; stale early probabilities cannot win; EMPTY can defeat a positive; supplied entities remain fixed; duplicate proposals do not change selection. Recheck probability normalization under supplied and unsupplied modes.

**Restored output mapping and edit rationale.** `candidate_log_probs` supplies exact candidate event log-probabilities; `candidate_probabilities` supplies normalized probabilities for reporting. The proposed selector input is event logP minus EMPTY logP; `selection.rs` and `terminal.rs` must label and use that quantity consistently. The earlier proposal to delete all "scores are energies, not probabilities" wording was overbroad: replace it with the actual quantity, not a blanket assertion that every score is a probability. Retain the fixture where circuit ordering determines output, and verify provided-entity hard evidence. Early proposals can be dropped when the final circuit makes them unlikely; compare pool gold coverage, not merely pool size.

**Architecture review (2026-11-11).** Item 2 needs a draw count: K=4 at `TRIPLET_DRAWS=16` gives 64 draws per slot against today's 160, and gold absent from the pool was the largest measured loss (583 of 1,409). Start at 40 draws per step and compare pool gold coverage. Add each slot's tuple of per-field most probable last-step values as a candidate when it forms legal coherent spans. Item 4 is decided: maximum over slots of the log odds against EMPTY, reported probability from that slot, no sum over slots.

### Phase 6 — Checkpoint identity and migration

Files: `src/config.rs`, `src/model.rs`, `src/train/checkpoint_conversion.rs`, `src/bin/migrate_soft_diffusion.rs` beside existing `migrate_dataset_labels.rs`, and `src/bin/average_weights.rs`. Native loading requires the v7 soft-diffusion model, v4 corrupted-gold objective and v2 corruption RNG identities; it rejects old identities.

- Assign new model/objective/random-policy identities; old bundles cannot silently load as the new model.
- Freeze the input bundle and hashes before a probe. Copy semantically unchanged tensors; initialize new tensors explicitly; omit removed tensors.
- Distinguish initialization from a production weight average from exact resume. An average is not assumed to contain optimizer moments consistent with those weights. Use fresh optimizer state for averaged-weight initialization, or use a raw resumable checkpoint for a continuation comparison; record the choice and apply it equally to comparison arms.
- Preserve and validate applicable data cursors, randomness and schedule when the experiment is a continuation. Never pair averaged weights with stale moments and call that exact resume.
- Compare initial first-step outputs where the migration was designed to preserve them, with a numerical tolerance measured from the same backend. If equivalence does not hold, locate the changed computation and declare it; do not conceal it with a loose tolerance.
- Keep old bundles immutable as recoverable history, not a second supported implementation.

**Restored migration proposal and edit rationale.** The earlier plan copied kept tensors and both Adam moments byte-for-byte from the newest production mean, retained loader/RNG/schedule state, initialized `ω`, `κ`, `γ` and a row-0 step bias, and dropped removed tensors/moments. Retain byte-for-byte preservation for semantically unchanged tensors from a valid raw resume, but an averaged model does not establish compatible moments. The original 54-document first-round/first-step comparison remains a candidate cohort; verify its identities and numerical noise. This check establishes migration equivalence only where intended, not successful new cross-slot behavior.

**Implemented converter interface.** `migrate_soft_diffusion --source V6_BUNDLE --output NEW_DIR --source-kind raw-resume|averaged-initialization` requires explicit source provenance because historical means are not reliably marked. The source must be a closed, checksummed v6/v9 bundle with the exact v3 objective and v1 RNG policies. It remains immutable; publication uses a separate, durable, no-replace atomic directory. Retained tensors keep their IDs and payload bytes, row 0 of the ten-row step embedding becomes the step bias, removed tensors and their Adam state are omitted, and new soft-field/graph parameters are initialized explicitly. Raw conversion preserves compatible Adam moments and local clocks, including row-0 step moments with corrected rank/path; malformed or foreign Adam state is rejected. Averaged initialization creates fresh Adam state. Both preserve cursor, RNG, schedule, counter and other resume values, removing only obsolete `recorded_options.draws_per_round` when present and exactly 16. The converter likewise removes obsolete `denoiser.draws_per_round` from source config only when exactly 16; any other value is rejected. All other config changes are the declared identity replacements and scorer-loss removal. The checksummed `soft_diffusion_migration.json` and CLI output list exact changed config/resume paths and source hashes. Remaining runtime options must deserialize strictly into the current schema, without aliases. For an average the retained cursor/schedule is explicitly an initialization policy, not exact optimizer continuation. `average_weights OUTPUT INPUT INPUT...` accepts only native current identities, publishes atomically, records `weight_average.json`, and always creates fresh Adam state rather than copying stale moments. Numerical output equivalence is not claimed by these filesystem conversions.

### Phase 7 — Diagnostics and short GPU verification

Files: `src/eval/{modes.rs,loss_stages.rs,production_validation.rs,integration_suite.rs}`, `src/train/production_gold_likelihood.rs`, `experiments/tools/{decide.mjs,validate-entry.mjs}`, `experiments/README.md` only for required metrics/contracts.

| Diagnostic | Paired measurement | What it identifies |
|---|---|---|
| Refinement | Per-document step-1/step-K gold log-probability and TP/FP/FN | Whether later steps improve predictions |
| Fixed-target reveal | Keep one target hidden; reveal k other true fields with nested sets and matched tuples | Whether conditioning is useful, without changing the target |
| Error recovery | Start from matched correct versus incorrect soft inputs; observe the same final target | Copying a confident mistake instead of denoising |
| Slot interaction | Hold source and one slot fixed; change another slot's state | An unused or ineffective cross-slot path |
| Output behavior | EMPTY odds, proposals/gold, repeated facts, span/pair coverage, precision/recall by source | Scorer-removal calibration and partial-label failures |
| Cost | K=1,2,4 time, throughput and peak memory at representative and maximum packed shapes | Best useful step budget and new memory bottlenecks |

Store per-document numerical deltas, not only counts of wins. Bootstrap paired documents for evaluation uncertainty; record checkpoint variation separately. Do not demand a monotone reveal curve for every document or simultaneous F1/likelihood gains at every checkpoint. A synthetic regression catches broken mechanics; real-data usefulness follows the registered experiment verdict.

**Restored report proposal and edit rationale.** Keep k=0..4 reveal measurements with sharpness1, but choose one fixed hidden target and reveal k of the other four annotation fields. The draft proposed `gold_last_step_more_probable`, `gold_reveal_helps` (k4 versus k0), and `first_step_tp/fp/fn` through existing `stage:` metrics. Win counts can remain supplementary; retain per-document log-probability deltas and target counts because a win by 0.001 and a loss by 10 must not look balanced. Extend the decision tool only if its current metric representation cannot express the registered effect. The old deploy check required both significant F1/likelihood gains and a rising reveal curve; D9's in-place rationale explains why fixed-target and checkpoint-aware evidence replaces that test without accepting ineffective refinement.

Original evaluation-cost estimate: four steps, one first-step decode and five reveal passes, roughly the head work of the old ten rounds. This was not timed and omitted possible extra per-target queries; measure the actual diagnostic workload.

Future GPU sequence:

1. Runner saves and pauses production at an update boundary; checks exclusive GPU use and budget; resumes production on success or failure.
2. Run migration comparisons and existing relevant integration checks, including negative-only and boundary behavior.
3. Run a few real updates to exercise forward, backward, optimizer, save/reload and resume, observing finite outputs and valid state. This is a correctness/throughput smoke, not a quality verdict.
4. Only if cheap evidence survives, register the smallest adaptation comparison justified by measured noise and throughput. Pin both arms to equivalent initialization, data order, optimizer treatment and checkpoint summary; unrelated production continuation is not a matched baseline.
5. Evaluate the targeted component signal first. Expand evaluation or training only when its expected information and gain justify the measured cost. There is **no automatic 192-update or hours-long comparison** in this plan. If the affordable probe cannot resolve quality, record that limitation rather than pronounce success or failure from one F1 value.

**Original GPU schedule, retained for review—not authorization:**

| Draft test | Proposed work and estimate | Edit rationale / current status |
|---|---|---|
| A | Migrated model on54 validation documents, about8minutes | Keep migration check; verify measured save/start/inference overhead before setting the pause limit |
| B |24 updates then54-document D9 evaluation,30–40minutes | Proposed adaptation length, not measured adequacy. Finite losses and changing γ/κ prove execution, not useful denoising; absent reveal gain at24 updates alone does not prove permanent incapability |
| C |192 updates, five-checkpoint averages,3–4hours, against old production continuing over that window | Withdrawn automatic comparison. The owner rejected hours-long work before cheap usefulness evidence; production at a different checkpoint/data stream is not a matched arm |
| Cutover |216-document comparison with the same averaging in both arms | Larger evaluation remains conditional on earlier evidence and justified cost, not an automatic next item |

The original proposed ledger name was `H014-soft-masked-diffusion`. Recheck availability before registration. Preserve the intent of an adaptation window and multiple-checkpoint summary; choose its size prospectively from noise and throughput instead of treating24 or192 as established answers.

### Phase 8 — ROI decision and clean cutover

- Deploy only after the owner invariants are implemented, integration checks and real runtime smoke pass, and the registered evidence supports useful refinement at acceptable cost. Do not deploy a zero-interaction graph or a scorer-backed output under the new name.
- Choose K by end-to-end gain/cost, allowing intermediate steps that enable later benefit. Report the difference, uncertainty and latency against the matching baseline.
- In the replacement commit remove superseded mechanisms, their options, callers and tests; no dormant legacy path. Historical checkpoints/commits remain available for recovery.
- Update `docs/SPEC.md`, `docs/triplet_diffusion_design.md` §2–4, `README.md`, `docs/integration_suite.md`, `docs/benchmarks/triplet_head_cost.md` and `experiments/README.md` to implemented behavior. Retain source references, owner requirements and history; remove current noncompliance status notes only when actually resolved.
- Save the local report, commit source changes, deploy through the normal service procedure, and verify real extraction plus a training update/save/resume. No new experiment results are implied by this plan.

### Phase 9 — Optional enhancements, selected by observed failure

| Priority | Candidate from the discussion | Try only when | Cheapest useful check |
|---|---|---|---|
| First | Dependence-aware visibility, slow start, change-frequency | Fields become confident before related fields stabilize | Existing trajectory analysis; a fixed-checkpoint schedule comparison |
| Next | Richer own-trajectory revision training | Wrong confident states persist despite baseline corruption | Matched wrong-state recovery probe |
| Conditional | Top-k query mixture | Full-support input demonstrably blurs distinct hypotheses | Offline mixture comparison; preserve full circuit support and candidate recovery |
| Cost only | Skip settled slots | Later-step compute is concentrated on unchanged slots | Trace changed slots, then measure a reactivatable schedule preserving communication |
| Last | Distillation to fewer steps | A useful multi-step teacher exists | Compare teacher gains with their latency before adding another loss |

Soft masking and Codpula remain the defining references. Other papers are optional evidence, not a checklist. Every new mechanism needs its own entry and cheap test; no queue of automatic builds.

**Edit rationale — preserve priority without inventing evidence.** This was originally a fixed queue, with learned revision restricted to mid-trajectory. Keep the candidate list and source links in the reference note; evaluate the timing restriction rather than import it untested. Likewise, exact within-slot circuit queries are not automatically free cross-slot influence measurements. Optional papers do not define the core head.

### Risks and response

| Risk | Response before spending more |
|---|---|
| A normalized circuit still produces unhelpful reverse updates | Fixed-target likelihood and wrong-state recovery distinguish normalization from denoising; stop the candidate if the registered signal is absent |
| Removing the scorer exposes poor EMPTY calibration | The earlier plan recorded 96.6% of slots preferring a fact on its baseline; this is a historical diagnostic, not a post-change forecast. Measure odds and output counts by source early; improve normalized likelihood or justified negatives, not a replacement final scorer |
| Partial annotations are mistaken for negatives | Preserve source-specific unknown labels; any H003-related supervision change is separate, not an implicit dependency |
| All-to-all communication dominates long documents | Measure at Q=2,048 before full training; reduce communication cost without returning to isolated slots |
| Synthetic gains do not transfer | Require real-data component evidence before deployment; do not call toy success a production gain |
| A short adaptation run is too noisy | Use the registered noise/ROI decision; no automatic extension, single-checkpoint verdict or revival of a killed mechanism |
| The model again drifts away from diffusion during optimization | D1–D10 review, source-linked design changes and permanent behavioral checks; weakening owner requirements needs explicit owner approval |

**Restored risk reasoning and edit rationale.** Within a slot, existing conditional factors already use preceding fields; the hoped-for extra gain is re-reading source context with a partial hypothesis and using other slots. Its magnitude is unmeasured. The old plan concluded that absent reveal gain meant "wrong design, not under-trained"; that is only justified after the registered, adequate probe. It also made H003 EMPTY supervision mandatory. Partial labels do not justify labeling every unmatched fact false, so H003 remains a separate candidate. Matching instability still matters; measure it on the diagnostic subset. The original wrong-state mitigation was the restored 10% corruption rate plus the own-prediction half of pass2, not proof that confident errors are solved.

**Operational decision retained.** Existing production is left running during this planning work; future probes pause and resume through the runner. The earlier "keep until cutover" decision is not silently reversed here. Its ongoing compute value can be reconsidered explicitly, not described as free.

**Completion of this planning task:** this plan, the reference contract and repository rules agree. Implementation and all planned experiments remain future work; existing training is unchanged.

# Correct dataset labels and continue sustained training

## Historical state (2026-11-09)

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


## Historical decision and state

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

## Historical deployment results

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

## Historical completed implementation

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

## Historical completed real-pool capacity comparison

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

**Superseded recommendation:** the following scorer-width/training recommendation belongs to the historical scorer-backed model; current Gaussian modelv10 has no scalar final scorer.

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

## Historical production continuation policy and semantic updates

One integration owner controls builds, CUDA windows, checkpoint artifacts, services and final proof updates. Do not run parallel independent GPU verification or replay broad historical suites. Preserve original checkpoints and historical best weights; do not automatically roll back source or saved progress on a performance or quality miss.

The earlier semantic run resumed from852 and reached saved858 at **15:52:47 UTC on 2026-11-03**. Six real updates853–858 completed with finite losses/gradients, an unfrozen encoder and advancing model/Adam payloads. Update times were155.355,324.872,121.699,168.820,181.248 and341.635seconds for2,6,3,5,5 and7physical microbatches respectively; each contained7,791–8,189source tokens. These are actual loader-through-optimizer wall times, excluding validation/checkpoint work, not a controlled speed comparison. Definition encoding adds work, but its isolated cost and peak memory were not measured.

The narrow/wide/pair-context sources and historical best remain immutable. Continue the corrected dataset run without changing model/scorer/learning rate, resetting metrics or rewinding progress. Current deployment and saved-update evidence belongs only in [Deployment results](#historical-deployment-results); the previous fit and all width experiments above are historical.
