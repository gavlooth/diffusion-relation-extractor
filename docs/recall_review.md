# Recall: what we tried and what should change next

**Draft — evidence reviewed 31 October 2026.** This is an experiment history and decision memo, not authorization to change the running trainer.

## 1. Decision and current evidence

**Continue with the whole-triplet head. Improve its recovery of complete facts, rather than rebuild the old candidate-bank and rejection machinery.** The implementation has removed several demonstrated ways to discard correct answers. It has not yet demonstrated that those changes solve low recall.

The current run is still early: the 06:55 UTC snapshot reached update 186 and 1,503,769 counted training tokens, inside a 212-update warmup. The encoder is frozen. Effective head learning rate was `1.75471698e-4`, approaching the configured `2e-4` peak. It is incorrect to describe this run as converged or as inheriting the old run's tiny constant learning rate.

### Current native validation

Snapshot at **06:50 UTC**, 31 October: 54 proposed-mode documents, 287 gold relations, zero skipped documents. Training had reached update 184; the latest completed validation was update 180.

| Current triplet checkpoint | Correct / false positive / missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| First validation, update 6 | 12 / 7 / 275 | 63.16% | 4.18% | 7.84% |
| Best F1, update 168 | 28 / 2 / 259 | 93.33% | 9.76% | 17.67% |
| Latest validation, update 180 | 21 / 8 / 266 | 72.41% | 7.32% | 13.29% |

Recall here is **correct source-rated complete relations / 287**, not mention recall. Unknown or unrated predictions are excluded from false-positive counts; the precision column is not annotation-complete real-world precision.

The historical step-9450 snapshot also recovered **28/287**. Therefore the numerical difference between its F1 and the current best does not establish a recall gain. Equal counts also do not establish that the same gold relations were recovered. Architectures, training histories and scoring corrections differ, so this is not a controlled comparison.

Provided-entity diagnostics are separate: 12 of 54 documents are skipped for shared-span ambiguity. Their partial-cohort score must not be compared with full-cohort proposed F1.

## 2. What “better recall” actually requires

Finding both names is necessary but insufficient. Suppose the model finds the correct subject and object spans, then uses a shortened alias, never selects the two together, keeps the wrong relation, or merges the correct fact into an incorrect duplicate. Mention coverage can improve while relation recall falls.

The old system made these losses at several successive decisions: proposal ranking, entity admission, alias selection, pair formation, relation commitment and output filtering. The current head instead predicts complete tuples or EMPTY throughout its rounds. The historical loss categories remain useful questions, but their old implementations are not current bottlenecks by default.

Three measurements must stay distinct:

- **Mention coverage:** an exact annotated span is available somewhere.
- **Pair or proposal coverage:** both endpoints are available, or a complete correct tuple appears in a slot. State which definition is used.
- **Final relation recall:** the correct endpoints and exact native relation label survive terminal processing.

Extra proposals, high mention confidence and additional denoising calls are not themselves extra true positives.

## 3. Experiments already tried

Statuses below distinguish a quality measurement from implementation proof, a failed runtime attempt, and a proposal. Percentages from different cohorts are not a leaderboard.

### Candidate banks, span scoring and rejection

| Attempt | Recorded result | What to retain from it |
|---|---|---|
| Initial boundary/normalization diagnosis | Step 2428, native-216: 25.13% exact mention coverage and 21.57% positive-pair coverage. Punctuation/quote/article normalization added 19 mentions and one correct relation. | Missing endpoints were substantial; punctuation repair was not the main solution. [S1] |
| Increase boundary-loss weight / balance negatives | Weight-2 attempt failed on memory; the intended matched weight/balance comparisons did not complete. | These are **not demonstrated successes or completed quality comparisons**. [S1] |
| Increase span-scorer capacity | Six cached-source capacities, 20,000 training documents, 2,500 fitting updates. The selected 128-wide, one-layer scorer had selection-784 recall@64 of 22.54%; the 512-wide, two-layer scorer reached 13.15%. | Wider/deeper was worse under this training setup. Cached ranking quality is not final relation quality. [S2] |
| Fixed-threshold comparison | On the same native-216 cached sources, both rankings kept identical mention/pair counts at thresholds 0 and .05. | The ranking difference was not a threshold mismatch; this does not make thresholds interchangeable on every checkpoint. [S2] |
| EXP-002 joint scorer versus legacy scorer | Matched continuation: 245 updates and 1,977,934 added tokens per arm. Native-216 F1 increased from 7.31% to 9.56%, but the paired 95% interval for the difference included zero. The joint head also had prior pretraining. | Not a demonstrated architectural winner. Declining training loss did not preserve its earlier cached coverage. [S1, S3] |
| Remove the historical veto | Same cap-64 outputs: legacy F1 increased to 10.08%, while the joint model changed only to 9.78%. The veto had removed 24 recoverable legacy facts but only two joint facts. | Rejection mattered for that legacy policy, but the apparent scorer advantage largely disappeared without it. This is not evidence for a current threshold change. [S3] |
| Energy versus posterior-only terminal selection | Switching terminal selection to posterior-only changed no rated cap-64 F1 in either matched arm. | This completed no-gain diagnostic is distinct from removing the veto; earlier in-chain restrictions were still present. [S3] |
| Expand cap 64 to 96 | Same joint checkpoint, native-216: F1 9.56% to 11.91%, recall 5.46% to 7.03%; extraction cost 2.18 times as much. A separate selection-784 confirmation also improved. | A real historical shortlist tradeoff. It does not mean the present head has a 64-span bank to enlarge. [S3, S4] |
| Learned existence veto | Five fitted capacities; the selected model's native-216 gains were small and their intervals included zero. | Tested, not adopted. Confident endpoints were not reliable evidence of a correct predicate. [S4] |
| Selected-predicate veto | All tested capacities failed. Best selection-784 cap-96 F1 fell from 13.57% to 11.10%; it removed 104 correct predictions as well as 360 false positives. | A particularly important failed approach: a small fitting loss did not translate to useful extraction. No threshold sweep repaired it afterward. [S4] |
| EXP-003 bank-aware adaptation | Two attempts stopped on allocation failures; the final attempt reached 13 in-memory updates at about 35 tokens/s, without a final quality comparison. | Runtime failure, **not** evidence of a recall benefit or lack of one. [S1] |
| Longer historical cap-96 training | Completed run; the reported 1,080-document native-test sample reached 22.41% proposed F1, with 25.63% mention recall. | Historical result on a different cohort, not the current 54-document result or a matched comparison. [S5] |

### Full-source pointers, learned actions and mentions-first models

| Attempt | What ran / what was observed | Current relevance |
|---|---|---|
| EXP-004 full-document pointers | Replaced the document shortlist with token-plus-NONE pointers and legal in-piece bytes. Its initial 20-update smoke was finite but missed its speed target; that attempt had no production-quality result. | Full-source access was implemented, not merely proposed. Its later boundary scorer still selected among top-eight starts and ends, so not every later pruning point disappeared. [S6, S7] |
| Learned output and remasking, then A3 retained answers | Deployed outcome-trained remasking and reversible retained answers. The next-action target concerned the next proposal, not eventual extraction F1. Step 5850 reached 7.73% F1 on 1,409 gold relations in 216 documents. | A completed predecessor, not an untried suggestion to “add refinement.” These learned-action controllers are absent from the current head. [S7] |
| A4 joint annotation circuit | Implemented coupling among relation and endpoint fields. Its historical trajectory reached 21.10% F1 at step 8700. | Joint modeling was tried before the present whole-triplet recurrence; the architectures and cohorts must not be conflated. [S8] |
| Pre-Codpula mentions-first model | After memory/execution repairs and a 32-entity limit, its reported step-8850 native-54 result was 43/22/244: 24.43% F1 and 14.98% recall. | This is a higher historical native-54 score than today's triplet snapshot, but not a matched comparison. It is **not** the subsequent Codpula result or the later Kron-HOLA v10 model. [S8] |
| Codpula v6/K64 and later learned-policy repairs | First recorded v6 step-8850 F1 was 12.20%. Later diagnosis led to explicit schema domains, trained admission/alias utility and revised commitment policies, already present by v9. | The old cap/alias/commit defects were not all left unfixed until the triplet redesign. Their individual recall gains were not isolated. Later runtime chronology supersedes the old reference's “not deployed” header. [S8, S10] |
| Force more source calls with frozen step-9646 weights | Across native-54, raw mentions rose from 201 at call 1 to 226 at call 10. Later-call correct final relations stayed at 12–15 versus 16 at call 1. The call-10 diagnostic used eleven total calls including pair refinement. | **No end-to-end gain from forced continuation.** Those old transitions did not feed deferred chosen tuples into the next call; this does not test the trained recurrence now deployed. [S9] |

The initial A5 precheck programme also needs a status distinction: all-query coverage, faithful Fact-threshold replay and a simulated proposer grid were implemented diagnostic actions, but their original record did not establish completion on the final A4 checkpoint; looping remained proposed/deferred. Its 25% F1, +3-point F1, +4-point recall and 75%-mention-recall-at-50%-precision criteria were **targets, not achieved results**. The actual initial A5 continuation budget was 20 million additional tokens. The later full-54 traces below were separate completed work. [S8]

## 4. The strongest old diagnosis was more specific than “low confidence”

The initial **old-v6 9450→9750 aggregate** was 28/14/259 to 17/7/270, while exact inventory mentions increased 264→281 of 734 and available ordered pairs increased 122→133 of 282. Its coarse “no recorded pair” bucket did not prove physical pair absence: some retained-NR/zero-mass rows were absent from those reports. This was the question that motivated the stronger trace, not its final causal explanation. [S10]

The full paired native-54 replay compared **9450 with pinned 9786**, not 9750: exact 9750 weights were no longer available. It preserved 54 row occurrences, including a duplicate document, and reconciled 287 gold facts.

| Exclusive outcome for each gold relation | Old 9450 | Old 9786 |
|---|---:|---:|
| Recovered | 28 | 19 |
| Missing endpoint in the final inventory | 158 | 141 |
| Correct pair never selected | 32 | 48 |
| Correct pair lost before terminal output | 13 | 19 |
| Fixed wrong positive relation | 37 | 37 |
| Retained NO_RELATION | 5 | 8 |
| Fact rejection | 7 | 7 |
| Duplicate rejection | 7 | 8 |
| **Total gold** | **287** | **287** |

Inventory improved while recovered facts fell. Joining individual gold identities found **16 lost and seven gained recoveries**. The 16 new losses were seven wrong retained relations, three duplicate decisions, three inventory admissions and three alias choices—not new Fact-threshold losses. [S8]

Follow-up established why simply raising capacity was not the first answer:

- All documents filled the 32-component bank, but the largest positive-relevant need was 22. Retained-first admission discarded 56 relevant head-only entities at each checkpoint.
- Of 67 current never/lost-pair misses, 62 had correct kept aliases that were not used, four were cap losses and one was a same-component exclusion. These were **67 existing misses, not 67 newly lost facts**.
- The raw H2 probe did find a separate ranking problem: 43 of 45 relevant entities missing from both proposal streams were outside document top-K, and two failed its cutoff. Byte pruning/geometry explained zero of that subset.
- Two Re-DocRED rows recovered zero of 58 gold relations at both checkpoints despite improving inventory. Better names alone did not produce relations.

The earlier eight-document trace also gave concrete counterexamples: a native `redfm:director` lost to `sredfm:director` with the same Wikidata property; elsewhere, a later correct raw argmax could not replace an earlier wrong committed relation. The subsequent full-54 work supersedes the small sample as full-cohort attribution, while preserving those examples. [S8]

This evidence justified changing information flow and learned choices. It did not establish an F1 benefit from any one proposed remedy, or isolate weight learning from changed query contexts and random draws.

## 5. What the deployed triplet head has already changed

At source revision **`b1bb3ba1`**:

- Every slot predicts a complete subject–relation–object tuple or EMPTY in each of ten revisable rounds. There is no pre-decision entity bank, 32-entity admission cap, ordered-pair expansion, relation-only phase or absorbing relation commitment.
- EMPTY means NO_RELATION with endpoint fields marginalized. An incoherent positive sample is invalid, not EMPTY.
- The circuit has a shared document latent with 16 states. This supports probabilistic coupling between slots; the neural slot graph is still self-only. It is not arbitrary cross-slot neural attention.
- Local **K64 counts latent circuit states**, not 64 admitted mentions. Endpoint distributions cover the owning document, with legal conditional UTF-8 byte choices. Incoherent positive combinations can still be sampled and rejected afterward.
- M16 supplies sixteen stratified assignments. Each slot uses the **first source-valid draw, including EMPTY**; it does not emit sixteen facts or select the highest-scoring tuple.
- Feedback uses model-owned centers, signed learned strengths, preceding exact weighted marginals and a chosen whole tuple. History is detached between rounds. Gold relation exposure can affect the supervised circuit, but cannot enter draws/persisted history or train exposed relation strengths.
- Positive evidence strength favors the previous raw value; negative strength pushes away from it. Neither sign excludes otherwise legal alternatives. This makes recovery possible, not guaranteed; hard relation-domain exclusions are a different mechanism.
- Schema-specific relation domains are masked before normalization. Partial-source unrated tuples remain unknown. This addresses the historical namespace/false-negative mechanisms without stripping native labels during scoring.

Recent fixes also separated public evidence output from recurrent tuple output, made geometry document-local, aligned linker token covers, used trusted FM canonical identities for linking, repaired cumulative-gradient recovery attribution, and made shared-span provided errors explicit diagnostics rather than training-ending failures. They have implementation/regression evidence, not isolated recall-gain estimates. The combined source passed 151 targeted CPU checks and five CUDA admissions. [S9]

Performance work matters because it buys learning per hour, but is not a quality result. Ordered prefix scans are deployed. Cached-message/compact-byte changes reduced a small rollout's tracked readbacks from 101 to 71; its overlapping warmed timings do not establish full-size speedup. Segmented-event candidate `f0900068` is **not deployed**: CUDA is unverified and changed reductions can alter later-round draws. [S9]

## 6. What to do next, by expected return

**Working recommendation:** prioritize learning to recover from inference-available wrong histories, rather than another suppress-only head or old-bank expansion. Treat this as a design choice to test, not a diagnosis already established by current F1. Keep the selected triplet run advancing; this draft does not interrupt warmup or authorize an experiment.

| Direction | Expected benefit and deciding evidence | Compute / memory / latency cost | Effort and risk |
|---|---|---|---|
| **A. Make own-history recovery supervision stronger** | Best first candidate **if current correct tuples lose mass after a wrong center, or supervised gold-exposure success does not transfer to own-only prediction**. Compare making own-only likelihood primary with retaining gold exposure as auxiliary training. Current own-history isolation already exists; do not add it again. Gain unmeasured. | Additional attached own-weighted event/partition work can reuse encoder outputs and per-round features. Current decision circuits are detached and cannot simply be reused as trainable losses. Extra training work/memory; inference can remain unchanged. | Medium. Existing own-only supervision already runs on non-exposed slots; benefit must be additional, not a duplicate objective. |
| **B. Adapt the encoder jointly with the head** | Potentially larger representational gain **if correct tuples remain weak in every round**, including before feedback accumulates. Frozen representations may be limiting; current evidence does not establish that. | Existing code can accumulate source adjoints and run an encoder backward. Additional encoder activation/gradient memory and any newly materialized optimizer state; incremental latency/memory are unmeasured. No necessary inference-cost increase. | Medium using existing machinery. Initial head progress is still inside warmup, so low recall alone does not justify declaring frozen training exhausted. |
| **C. Normalize positive mass over coherent nonempty spans** | Larger structural change **if much positive mass goes to impossible start/end combinations**, wasting useful probability and M16 samples. Legal tuples would become part of normalization, not only post-sampling validity. Does not by itself repair predicates or terminal merges. | New factorization, partition and sampler work. A naive full span representation adds quadratic source-length work; an efficient ordered/factored treatment is needed. Memory, training and inference cost are unmeasured. | High. Highest structural upside when incoherence dominates, but changes the modeled distribution and needs migration/quality verification. |

All benefit and cost forecasts in this table are **inferences**, not measured speed or recall gains. A and B are not exclusive; C is a larger alternative whose cost needs a concrete payoff.

The missing discriminator is a **current per-gold trajectory**, not another global F1 table: distinguish gold-event probability remaining low throughout, probability shifting toward EMPTY or wrong spans/labels, a correct chosen tuple later lost, incoherent positive mass, and terminal linking/dedup losses. Record legal support, assigned probability and chosen-tuple presence separately. Aggregate root/gate statistics do not establish meaningful cross-slot influence or useful wrong-center recovery in the trained checkpoint. Obtain that evidence as part of the next quality change while ordinary training continues; do not convert it into another indefinite planning loop.

## 7. Do not count these as untried fixes

- Larger span heads, existence vetoes, selected-predicate vetoes, cap increases, more frozen continuation calls and bank-aware adaptation all have actual records above.
- A stronger boundary-loss comparison and a completed end-to-end bank-aware quality trial were **not** obtained. Their failure to run is not a negative quality measurement.
- Teacher distillation is mentioned in project history, but these records do not establish its teacher, objective, training budget or measured effect. Do not invent those details.
- Old per-gold loss counts are not a current-triplet diagnosis. No current 54-document trajectory attribution, isolated correction-level recall gain, encoder-unfreezing benefit, or coherent-span-factor gain is established here.
- The historical 22.41% test-sample F1, pre-Codpula 24.43% native-54 F1, and current 17.67% native-54 F1 belong to different runs and evaluation histories. None is a matched architectural comparison.

## Sources and reproducibility

The chronological local session notes and memory lookup were used to locate and reconcile records. The references below are the primary experiment documents or revision-qualified implementation sources; later corrections take precedence over earlier summaries.

- **[S1]** [End-to-end training experiments](benchmarks/e2e_training.md): “Recorded first-stage design,” EXP-002 continuation, and EXP-003 “Final result: NO_GO.”
- **[S2]** [Span-head study](benchmarks/span_head_study.md): capacity comparison, native-216 referee and fixed-threshold comparison.
- **[S3]** [End-to-end benchmark](benchmarks/e2e.md): matched EXP-002, terminal-policy attribution and cap-96 comparison.
- **[S4]** [Veto-head experiments](benchmarks/veto_head.md): existence, confidence follow-up and selected-predicate results.
- **[S5]** [Historical final test](benchmarks/final_test.md): the 1,080-document sample and its evaluation limitations.
- **[S6]** [EXP-004 benchmark](benchmarks/exp004.md): initial stopped speed trial and later learned-output amendment.
- **[S7]** [Span-pointer reference](references/span_pointer.md) for boundary candidates, output learning and outcome-trained refinement; [production-training record](benchmarks/prod_training.md), step-5850 paragraph at lines 685–688, for the A3 validation result.
- **[S8]** [Mentions-first history](references/a5_mentions_first_history.md) and [later diagnosis record](references/a5_mentions_first.md): historical results, full native-54 attribution and follow-up qualifications. The latter's initial “not deployed” status is historical; later deployed-v9 status and inheritance by v10 are documented in S10. Raw paired traces: `/home/christos/dre-scratch/burn0221-run/runs/exp/recall-trace-20261026/{full54,followup866,proposals027}/`; the local retained `full54/analysis/analysis-summary.json` independently reconciles the table above.
- **[S9]** Deployed source identifier **`b1bb3ba1669118f39d2c5636f26c2e859f8d93af`**. The reviewed files under `/home/heefoo/.cache/dre-triplet-head/` match the SHA-256 entries in `/home/christos/dre-scratch/triplet-runs/train-gold-isolated-20261030/source-combined-manifest.json`. This source identifier is **not available as a Git tree in the main checkout**; use the preserved deployment sources or that hash-verified worktree. Initial “unmeasured” wording in the design predates the later runtime evidence. Precise references within those files:
  - Design and measurements: `docs/triplet_diffusion_design.md`, sections 1–5 and final corrections; `docs/benchmarks/triplet_head_cost.md`, small-CUDA comparison and deployed fixes.
  - Domains and joint distribution: `crates/dre-relations/src/joint_circuit.rs:375–465,1586–1703`.
  - M16 and first-valid choice: `crates/dre-relations/src/joint_circuit.rs:2386–2426`; `crates/dre-relations/src/triplet_head.rs:1055–1143`.
  - Own versus supervised gold evidence: `crates/dre-relations/src/triplet_head.rs:537–548,563–627`; `src/train/production_triplet.rs:505–568`.
  - Geometry and public evidence: `crates/dre-relations/src/triplet_head.rs:335–341,374–414,1148–1165`.
  - Encoder/source-adjoint path: `src/train/production_triplet.rs:481–523,590–658`.
  - Source-rated identities and unknowns: `src/train/production_head_targets.rs:18–35,53–74`; `src/train/production_triplet.rs:839–883`.
  - Deployment checks: the run root's `cuda-combined-admissions.json` and `first-three-combined-saved.json`.
- **[S10]** Local chronological session log, `.agents/SESSION_REPORT.md` (not distributed with a Git checkout): the 24 October update at line 598 records first-v6 validation; 26 October entries at lines 715–775 distinguish the aggregate, subset and complete traces; the 28 October migration entry at lines 984–1001 records the deployed-v9 remedies and their inheritance by the prepared v10. These dated records resolve the historical headers noted above.
- **Current measurements:** the same run's `train/metrics.jsonl` and `options.json`, read at 06:50 and 06:55 UTC on 31 October 2026. This is a dated snapshot, not a promise that “latest” remains update 180.
