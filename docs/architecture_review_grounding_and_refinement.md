# Architecture review of grounding, refinement and extraction cost

6 December 2026. Source reviewed at `ee1230ee`. Measurements come from the earlier `v23-phase012` training line built from `79d0e533`.

**The largest observed recall loss occurs before final selection.** On the same 95 labelled facts at four checkpoints, only 4–10 correct triples reached the terminal candidate pool. The selector emitted 2–10. At the worst checkpoint for recall, 81 of the 95 facts lacked at least one correct argument anywhere in its proper role in the terminal pool. A better rule for ranking that pool could recover at most two additional labelled facts at any of the four checkpoints.

**Refinement finds correct facts and also loses them.** At checkpoint 10885 it produced 18 distinct labelled triples across calls, retained nine in the terminal pool and emitted eight. The fixed-target gold likelihood worsened at three checkpoints beyond the reported paired uncertainty. The first quality priority is to identify where the correct arguments lose probability on the merged build. The first speed priority is the circuit path that transfers complete endpoint distributions to score individual draws.

## What was reviewed

The training path starts with an immutable tokenized document and entity-level gold facts. Each fact can have several exact source mentions for either argument. The encoder supplies early and final token banks and document relays. A span head scores source intervals. The relation head combines slot state, source attention and cross-slot communication into potentials for the relation and four endpoints. The circuit supplies the joint distribution. Training scores compatible gold assignments, including mention aliases. Extraction starts with zero slots, predicts how many to open, draws from the circuit and uses its marginals as soft input on later calls. The final decision maximizes expected F1 over a finite set of sampled documents, subject to document rules. [Model assembly](../src/model.rs) · [Relation head](../crates/dre-relations/src/triplet_head.rs) · [Training objective](../src/train/production_triplet.rs) · [Extraction](../src/extract.rs) · [Output decision](../src/extract/decision.rs)

The reviewed commit already includes role-specific circuit transitions, exact role-pair alias supervision, an ordered-endpoint implementation and a reduced query for held-field revision margins. The ordered-endpoint restriction defaults to off. These changes matter when interpreting older results. In particular, the sampled-proposal query identified below is a different caller from the recently improved held-margin query. Quality, end-to-end CUDA latency and peak training memory for the merged build remain open measurements. [Circuit and evidence](../crates/dre-relations/src/chain_circuit.rs) · [Circuit queries](../crates/dre-relations/src/chain_queries.rs)

## Where known facts disappear

A *pooled* fact survives the source-span checks and enters the union of trajectory candidates before final selection. An *emitted* fact survives the final decision. Counts below deduplicate gold triples within a document and accept any annotated mention of the correct entity in the correct role. Each arrow runs from the first to the terminal call. “Any call” takes the union over all recorded calls for the same document. The four checkpoints reuse the same 12 documents, so they show checkpoint variation on one cohort.

| Checkpoint | All pooled candidates, first → last | Labelled triples pooled, first → last | Labelled triples pooled on any call | Labelled triples emitted, first → last | Paired change in emitted true positives, 95% interval | Calls / seconds including diagnostics |
|---|---:|---:|---:|---:|---:|---:|
| 10833 | 12 → 322 | 1 → 10 | 16 | 1 → 10 | +9 [4, 15] | 176 / 428 |
| 10859 | 22 → 321 | 1 → 7 | 9 | 1 → 6 | +5 [1, 10] | 159 / 355 |
| 10885 | 16 → 313 | 0 → 9 | 18 | 0 → 8 | +8 [4, 12] | 152 / 352 |
| 10911 | 21 → 448 | 1 → 4 | 7 | 0 → 2 | +2 [0, 5] | 149 / 325 |

The largest terminal pool had the fewest correct triples. More draws, a bigger output limit or a looser selector cannot be assumed to increase useful coverage. Intermediate draws do establish that some correct facts were once reachable. A policy that retained them indiscriminately would also retain intermediate errors and change the final-circuit readout.

### Argument availability

For each gold fact, the subject and object columns ask whether an exact mention appears anywhere on the correct side. The “both available” column allows different candidates to supply the two mentions. “Paired” requires one candidate with both correct arguments in order. “Complete” also requires the correct predicate. Every cell counts gold facts out of 95.

| Checkpoint | Subject, first → last | Object, first → last | Predicate, first → last | Both available, first → last | Paired, first → last | Complete, first → last |
|---|---:|---:|---:|---:|---:|---:|
| 10833 | 14 → 41 | 7 → 44 | 19 → 50 | 2 → 22 | 1 → 16 | 1 → 10 |
| 10859 | 16 → 30 | 18 → 37 | 24 → 51 | 4 → 12 | 3 → 9 | 1 → 7 |
| 10885 | 15 → 46 | 7 → 39 | 16 → 42 | 3 → 18 | 2 → 14 | 0 → 9 |
| 10911 | 5 → 37 | 9 → 36 | 13 → 52 | 1 → 14 | 1 → 10 | 1 → 4 |

At 10911 the 95 terminal outcomes partition exactly: 81 lacked a usable mention on at least one side, four had both arguments only in separate candidates, six had an ordered pair with no correct predicate on that pair, two complete triples were discarded, and two were emitted. Across all four checkpoints, 73–83 labelled facts lacked at least one argument. This establishes where the observable loss occurs. It leaves open whether the missing argument received weak neural scores, lost mass under circuit conditioning, or received enough mass but missed all four trajectory draws.

At 10911, 194 of 199 emitted candidates were unjudged. Exhaustive precision and F1 are unavailable on both the first and last calls of this cohort. Labelled recall rose from 0 to 2/95, a change of 2.1 percentage points with a paired 95% interval of 0.0–9.8 points. Unjudged candidates cannot be counted as false positives. [Evaluation and judgement rules](../src/eval/diffusion.rs)

### Gold likelihood during refinement

The table gives mean negative natural-log probability per assigned gold fact. Lower is better. The fixed measure follows the same 12 first-call fact placements. The re-matched measure places facts again on each call. Cost matching uses the saved cost-based placement for historical comparison. The last two means are weighted by the number assigned, which grows as slots open. Their first-to-last difference therefore mixes changing coverage with changing probability.

| Checkpoint | Fixed, first → last | Fixed paired change, 95% interval | Re-matched, first → last | Cost-matched, first → last | Assigned for re-matched and cost-matched, first → last | Re-matched targets moved at last call |
|---|---:|---:|---:|---:|---:|---:|
| 10833 | 7.215 → 10.039 | +2.824 [0.517, 5.175] | 7.215 → 12.400 | 6.737 → 10.252 | 12 → 92 | 9 |
| 10859 | 7.228 → 8.438 | +1.210 [−0.886, 3.459] | 7.228 → 12.410 | 7.278 → 11.104 | 12 → 79 | 7 |
| 10885 | 6.946 → 8.848 | +1.902 [0.234, 3.815] | 6.946 → 11.655 | 6.751 → 10.670 | 12 → 79 | 10 |
| 10911 | 7.735 → 9.658 | +1.923 [0.129, 4.027] | 7.735 → 12.398 | 6.958 → 10.481 | 12 → 74 | 9 |

The fixed comparison provides the cleanest evidence that refinement can weaken earlier grounded predictions even while opening slots recovers additional facts. Its coverage is 12 of 95 references. A useful diagnosis would follow the missing fact through the same slot, its best alternative slot, the circuit draw and the pooled readout. That distinguishes a fact moving between slots from its probability falling everywhere. [Gold event measurement](../src/train/production_gold_likelihood.rs) · [Diffusion contract, D9](references/soft_diffusion.md)

## Architecture findings

### 1. Supervise which argument a slot retrieves

The span prior computes a score for a complete interval. The head derives source-wide start and end priors from these scores and applies role-specific strengths. Its subject and object pointer queries are already distinct. The training target knows more than a generic mention label: it knows which subject and object a placed fact can use, including multiple legal mentions. It currently uses that information in the full circuit likelihood. [Span scoring](../crates/dre-relations/src/span_prior.rs) · [Endpoint priors](../src/model.rs) · [Pointer features](../crates/dre-relations/src/pointer.rs) · [Gold role pairs](../src/train/production_triplet.rs)

**Recommended quality candidate.** Give the existing pointer heads an auxiliary training signal for the gold argument of each placed role. Credit any allowed mention of that entity and preserve start/end pairing within each alias. On partially labelled documents, supervise known placed facts and respect supplied fields. The circuit continues to score the full joint event and to decide the output. This adds training work but requires no new extraction head or additional network pass at inference.

The predicted effect is higher mass on the correct role's aliases and then higher sampled argument coverage. The cheapest discriminator is a fixed-checkpoint comparison of gold argument mass before circuit conditioning, after conditioning, and in the draws. Low mass at the pointer supports direct supervision. High mass that disappears after conditioning would direct work to the circuit. High mass that survives conditioning but seldom appears in sampled documents would direct work to the readout distribution. The observed 73–83 facts missing at least one argument justify that distinction before building a new scorer.

A larger alternative is a fully start-conditioned end law. Historical H128 improved exact endpoints on one diagnostic document from 79/222 to 157/208, but its difficult training update exceeded 20 minutes against roughly 113 seconds for its baseline. A terminal reranker is much cheaper to build, but its measured ceiling on the existing pools is only 0–2 extra labelled facts. Direct role supervision has the best expected gain per unit of inference cost if the frozen-checkpoint diagnosis confirms weak pointer scores.

### 2. Retain the association between token and byte offset in neural feedback

The circuit has a joint alias distribution over token and offset. The neural state separately averages token embeddings and offset embeddings, then adds the averages. For example, put equal mass on `(A, 0)` and `(B, 2)`. Swapping the offsets gives equal mass on `(A, 2)` and `(B, 0)`. Assuming these are legal, distinct boundaries, both laws have identical token marginals, offset marginals and entropy. The endpoint embedding supplied to the next neural pass is identical. The canonical boundary evidence supplied to the circuit can still differ. [Soft-mask construction and endpoint input](../crates/dre-relations/src/triplet_head.rs)

A candidate replacement for the additive endpoint embedding is to average features that depend jointly on token and offset while reducing the alias law. An interaction between the two is necessary: applying separate linear projections and summing them preserves the same ambiguity. A practical implementation would stream the reduction. Materializing one hidden vector for every slot, token and offset would multiply the existing alias workspace by the hidden width. The representational loss follows from the code. Its frequency in real errors and its contribution to recall remain unmeasured, so it ranks behind argument retrieval.

### 3. Supply the actual ontology size before the first slot opens

Every extraction trajectory starts with zero slots. The count network infers the number of legal labels from the first slot's masked relation potentials. An empty row therefore contributes zero to the active-ontology feature, even when the caller supplied a large domain. Document text and the count prior can still distinguish documents. For identical input text and count context, this path loses the distinction between two different allowed-domain sizes at the first opening. [Initial extraction state](../src/extract.rs) · [Count inputs](../crates/dre-relations/src/triplet_head.rs) · [Active-label fraction](../crates/dre-relations/src/count_features.rs)

Use the document's allowed label count directly in training and extraction. This replaces the inference from a slot with metadata already available before that slot exists. The cost is a document-level scalar and no additional parameters. A zero-slot fixture with identical text and two different allowed domains can verify the fix exactly. Whether it improves opening counts or downstream recall is a separate measurement. The feature represents domain size only; schemas of equal size would still have the same value.

### 4. Compute the sampled-event scores on the device

The proposal scorer copies the entire relation posterior and four endpoint alias tensors to the host. For each drawn endpoint it scans the source tokens to find all aliases of the same raw boundary, then sums their probabilities. Dependence scoring asks for the same single-event probability again. The current pass caches the host posterior, so the second lookup reuses the copy. The unnecessary work is transferring all alternatives for the first lookup and repeating the scalar evaluation. [Proposal event lookup and dependence](../crates/dre-relations/src/chain_queries.rs) · [Refinement callers](../src/extract.rs)

Index the legal aliases by raw boundary once per document. Gather the entries for each sampled event, perform the exact log-sum-exp on the device, and reuse the per-draw scores in dependence evaluation. Preserve all aliases of a raw boundary, local EMPTY semantics and the proposal temperature. At 256 slots, 4,096 token positions and 64 offsets, four f32 alias arrays total **1 GiB per document**. Five scalar scores per slot require at most **1,280 values**. This calculation describes the transfer opportunity. Other circuit queries can still require the device-resident distributions.

The required equivalence check is unusually clear: use the same draws and compare scores, dependence values and resulting reveal decisions, including multi-alias boundaries and EMPTY. The expected benefit is lower transfer volume and latency. Its end-to-end magnitude requires profiling the reviewed build.

### 5. Keep subject and object aliases factored through training and validation

The gold builder enumerates the Cartesian product of subject and object aliases. A later target builder walks those alternatives to recover the two role lists. Gold-likelihood diagnostics can expand the product again into individual queries. With 20 legal representations on each side, the fact stores 400 combinations for 40 role entries. Alias-heavy documents pay the largest cost. [Gold construction and target building](../src/train/production_triplet.rs) · [Diagnostic query generation](../src/train/production_gold_likelihood.rs)

Store the two ordered lists directly, retaining each mention's paired start and end. Use product indices for the keyed alias draw, and the exact role unions wherever the circuit accepts them. Preserve the existing sort order, supplied-field compatibility and the distribution of draws over compatible alternatives. Those details affect reproducibility and correctness. The expected saving is fewer host allocations and fewer diagnostic queries. The speedup depends on actual alias multiplicity and how much of the validation time is spent evaluating those queries.

## Cost of extraction

The following totals sum component timings over the 12 documents at checkpoint 10911. Refinement contains several of the listed component spans. **The rows overlap and must not be added.** Instrumented validation also computes gold diagnostics and captures intermediate readouts. Its 325-second elapsed time includes that work.

| Profiled component | Seconds |
|---|---:|
| Refinement | 207.52 |
| Pre-opening pass | 47.31 |
| Soft-mask recording | 38.11 |
| Gold measurement | 36.36 |
| Candidate dependence | 34.14 |
| Circuit draws | 33.59 |
| Proposal scores | 20.74 |
| Source encoder | 2.68 |
| Legal readout | 2.32 |

Proposal scoring offers an identifiable redundant transfer inside a measured cost. Dependence and drawing consume more time individually, but both perform necessary joint computations. Their elapsed times alone provide no estimate of removable work. The encoder accounts for little of this extraction profile. Training has a different cost distribution and needs a separate hardest-batch forward/backward measurement.

Three smaller opportunities follow from the source.

- **Share source-only projections across trajectories.** Extraction encodes the text once, then repeats the source banks for the trajectory rows before preparing priors and projections. A document-indexed cache could share those values while keeping each trajectory's slot state and random stream separate. Four trajectories imply up to four copies of the repeated source data. The measured encoder time does not measure those downstream projections. [Source preparation](../src/extract.rs)
- **Exclude stopped rows from the neural passes.** The reverse loop stops updating finished rows but retains their slots in the pre-opening and content passes. Later circuit queries already select active documents. Neural row compaction would save work when trajectory lengths differ substantially, at the cost of remapping physical indices and moving tensors. Its value depends on how many padded or stopped slot cells actually execute. [Batched extraction](../src/extract.rs)
- **Remove the redundant positive-boundary probability copy.** Production code constructs and transports `positive_canonical` alongside the log form through remapping, row replacement and device conversion. The evidence calculation reads the log form. Removing the extra copy would save four per-field probability tensors and their movement. The existing normalization tests can inspect the probability obtained from the log form. [Soft-mask storage and evidence](../crates/dre-relations/src/triplet_head.rs) · [State movement](../crates/dre-relations/src/field_state.rs)

## Decision and verification

The zero-slot domain feature is the first small correction. For quality, establish the merged build's argument coverage and the probability mass of the missing arguments before changing the objective. For speed, the sampled-event reduction has the best combination of measured cost, identifiable waste and a numerical equivalence test. Factoring gold aliases becomes attractive on batches with long alias lists. The joint token–offset embedding warrants investment if errors concentrate on ambiguous within-token boundaries.

For each model change, follow the registered experiment process and measure real-shape cost before implementation. Compare quality at the first and terminal calls on the same documents. Report fixed and re-matched likelihood, assignment coverage, emitted labelled facts, newly recovered facts, facts lost after an earlier call, time and peak memory. Verify corrupted-state training, revisable soft inputs, cross-slot communication and circuit-only output independently. The proposed changes have no measured quality gain or deployment verdict on `ee1230ee`. [Experiment protocol](../experiments/README.md) · [Diffusion properties and source references](references/soft_diffusion.md)

## Evidence and reproduction

On `dgx-christos`, the run directory is `~/dre-scratch/experiments/slot-born-v23-phase012`. The inputs are `validation/<step>/summary.json`, `summary.txt` and `slot-*.log` for the four checkpoints in the tables. Prepared labels are under `~/data/dre/relations/prepared/<source>/<language>/validation.jsonl`. The replay read saved files and used no GPU.

1. For each of the 48 document runs, read the `NATIVE54_DOCUMENT_COST` record. Identify the document by its cohort index and join the prepared source record by SHA-256 of the JSONL line. Document ID alone is insufficient to disambiguate duplicate rows.
2. Deduplicate annotated relations by subject entity, object entity and predicate. For each candidate, compare its raw byte spans with every mention of each gold argument in the correct role. Count each gold fact once per document, regardless of slot count, alias count or trajectory frequency.
3. Use `first.facts` and `last.facts` for the endpoints of the comparison. Filter by `emitted` for the decision counts. For “any call,” union matches in the `extract_readout` records after checking that every recorded call has a readout.
4. For fixed and re-matched likelihood, divide the summed negative log probabilities by their respective assigned counts. Take paired intervals from the saved summary, which used 2,000 resamples. For timing, group `component_profile` records by name and sum their seconds within the checkpoint.
