# EXP-004-A5: Mentions first

## Decision and scope

Build one mentions-first chain: score spans once with a document-level mention head; use those scores as a pointer prior while A3 retains spans in rounds 1–3; merge head proposals and retained spans into a linked predicted entity bank; then resolve relations through the provided-entities computational path in rounds 4–8. Compare a span scorer directly on the encoder output (H1) with the same scorer after dedicated mention attention layers (H2). One implementation has `mention_layers = 0, 1, or 2`; zero is H1. Scorer width is a separate setting. Choose capacity for extraction quality per unit of compute, not to keep the head intentionally small.

The first comparison is **H1 versus one-layer H2, both with scorer width 1024**, after measuring all-query endpoint coverage. Expand to widths 512/1024/2048 and layer counts 0/1/2 only if the first comparison is inconclusive or its gain justifies additional runs. The nine configurations are the maximum search, not nine runs to launch immediately. Per-round mention-query refinement (H3) is not part of A5.

Candidate B below is the recommendation. A FactOutputDecider threshold change is a cheap complement, not a substitute for finding missing mentions. The mention prior, HMDLM-inspired reveal schedule, and predicted entity bank are components of **one architecture**, with ablation switches rather than alternative implementations. Looping the denoiser is a later controlled comparison, not part of the first H1/H2 experiment.

This is a design, not an implementation or a training result. A4 continues to its **112.2M source-token endpoint**. All checkpoint pre-checks, training comparisons, and GPU measurements described here wait for that endpoint and use its final weights. Work before then is CPU-only documentation and, when implemented, data inventories and CPU tests. No experiment, checkpoint import, or production restart was performed for this document.

Related designs: [source pointers](span_pointer.md), [A4 joint circuit](joint_circuit.md), and [A3 retained answers and remasking](refinement.md).

## 1. Problem and evidence

### Measured A4h native validation

The following are supplied measurements from the **a4h run, 216 native-validation document rows**. They are not test results or results of A5, and were not rerun for this design.

| Checkpoint step | Proposed precision | Proposed recall | Proposed F1 | Provided gold-mention F1 | Reported `span_recall` |
|---|---:|---:|---:|---:|---:|
| 8250 | 0.716 | 0.114 | 0.1971 | 0.4647 | 0.482 |
| 7650 | 0.736 | 0.105 | 0.1839 | Not supplied | Not supplied |

At step 7650, **1,261 false-negative triples = 747 `missing_span` + 301 `wrong_boundary_or_no_answer` + 213 `wrong_relation`**, and `relation_pair_coverage = 0.463`. The counts and coverage belong to step 7650; they must not be combined with step 8250 as one checkpoint's confusion matrix.

The large provided/proposed gap motivates separating mention discovery from relation prediction. It does not establish that a practical mention predictor will achieve the provided result: provided mode has gold clusters, different pair construction, and fixed endpoints. Recall is currently much lower than precision, but source-rated precision is not precision against exhaustive annotations across all sources. Unknown or unmapped pairs are unscored rather than false positives.

### What the coverage counters actually measure

Code inspected: [`score` and `native_entities`](../../src/eval/modes.rs), especially lines 171–214; [`prepare_head_batch`](../../src/learned_output.rs), especially lines 206–229; [`extract_mode_with_facts_observed`](../../src/extract.rs), especially lines 396–449; and [`AnnotationOverlay::to_output`](../../crates/dre-text/src/output.rs).

- `span_recall` intersects unique exact raw-byte gold mentions with spans in **`extraction.output.entities`**, including each entity's alternative mentions. It does not directly iterate every denoiser query endpoint.
- `missing_span` uses the native entity bank derived from that output inventory. A gold triple enters this bucket when one or both gold entities have no exact mention represented in the bank. `relation_pair_coverage` likewise requires each endpoint entity to be represented somewhere; it does not require one query to select the two together.
- Importantly, output entities are **not restricted to emitted facts**. The extractor adds every final-row `decided.entity_groups` entity before checking `decided.emitted`; FactOutputDecider and duplicate removal gate relation slots, not this entity inventory. The serializer retains those entities even when no fact refers to them.
- The inventory is nevertheless incomplete relative to all queries. `prepare_head_batch` skips queries with a **retained NO_RELATION** label or a **zero-mass relation conditional** before adding their mentions; a boundary role selecting **NONE** contributes no mention. A non-retained query is not excluded merely because its raw relation argmax is NO_RELATION.
- `wrong_boundary_or_no_answer` means both gold entities are in the bank but no recorded slot selects their pair. `wrong_relation` includes wrong labels **and Fact/Duplicate/hard-rule rejection** after a pair is available. These are a partition of missed triples, not a causal diagnosis of independently repairable errors.

Thus **0.482 is output-inventory mention recall, already before FactOutputDecider filtering, but is not yet proven to be coverage across all decoded query endpoints**. The remaining coverage question concerns excluded query rows and NONE roles, not whether a threshold hid the existing entities. The report's prose description of span recall as decoded-query coverage is broader than its implementation and needs clarification when the diagnostic is added.

Holding endpoint decoding and relation labels fixed, lowering the Fact threshold cannot repair the 747 `missing_span` or 301 no-pair misses at step 7650. It could recover only a subset of the 213 remaining misses, and may add false positives. This is why B ranks ahead of A.

## 2. Final-A4 pre-checks: no training

Record the final A4 model/config/tokenizer checksums, actual token count, evaluator revision, query policy, document identities, and all inference settings before comparing anything. The step-8250 numbers are historical context, not the final-A4 control. No checkpoint path or final weights were inspected for this document.

Use the existing native **1,000-document validation cohort** for design and capacity selection through `eval_modes`; it contains the historical 216 rows plus 784 additional records. Keep the 216-row subset for continuity with the table above, not for deciding small width/layer differences. The supplied planning estimate is roughly **±0.02 F1 uncertainty on 216 rows**; that figure was not independently estimated here. Report paired, canonical-document-cluster bootstrap intervals rather than treating duplicate rows as independent documents. The 1,000-row set is the **validation split, for development/selection only**, not an untouched test set. Open native test only for the final selected checkpoint after capacity, thresholds, schedule, and stopping decisions are fixed; never use test results to choose an A5 setting.

For cost accounting, let `E` be one document encoder forward, `P` one eight-round proposed episode, and `G(K)` one eight-round provided episode with a bank of K mentions after grouping. These are work units, not measured seconds. The encoder can be shared across trials only after the evaluator exposes the same cached encoded document; repeated public extraction calls currently encode again.

### (a) Coverage across every query

**Diagnostic to add.** Capture each real final-round query's two `BoundaryPairScorer` choices before the `prepare_head_batch` exclusion at line 216. Carry the exact byte intervals, query index, relation-retention status, zero-mass status, and separate subject/object NONE flags into a diagnostic-only view. Aggregate counters in `src/eval/modes.rs`; do not change public scoring or use `extraction.slots` as the source, since SlotReport also omits some rows. Add the same per-round view when actual A3 round readouts are already available; do not rerun the denoiser to manufacture it.

For each document, compute:

1. `all_query_mention_recall = |gold unique byte spans intersect all non-NONE chosen query endpoints| / |gold unique byte spans|`, across **all queries including retained-NO_RELATION and zero-mass rows**.
2. The same exact-match recall for the current output inventory; report counts found only in excluded queries, separately by exclusion reason. NONE is counted as an absent answer, never fabricated into a span. Gold spans appearing only in a role whose counterpart is NONE still count in the all-query union.
3. Gold-entity coverage through any gold mention alias; gold ordered-pair coverage when both entities occur anywhere; and same-query ordered-pair coverage. Keep these three denominators separate from unique-mention recall.
4. Each measure by source, language, mention token length, and round. Report query count, NONE roles, retained-NO_RELATION rows, and zero-mass rows alongside them.

**Cost.** One proposed evaluation per document, `E + P`, plus CPU set intersections and a linear-size endpoint trace. Existing selected boundaries can be reused; there is no additional encoder/denoiser forward. A new trace may require additional readback if the current host boundary data does not cover a case. Measure that overhead rather than promise zero cost.

**Decision.** Low all-query coverage supports a new mention predictor directly. High all-query coverage with much lower inventory coverage identifies retention/NO_RELATION loss and motivates measuring the reveal-schedule component. High independent endpoint coverage but low same-query pair coverage motivates the entity-bank component, which reconstructs relation candidates from predicted entities. These results set priorities and targets for the single architecture's ablations, not a choice between two architectures. NONE and zero-mass failures remain separate investigations; a threshold sweep does not resolve them.

### (b) Simulate proposer quality in provided mode

Starting from gold mentions, drop **0%, 10%, 25%, 50%, or 75%** of unique mentions, then add fake raw-byte spans to target exact-gold-match precision **1.0, 0.75, or 0.50**. For achieved true-positive count `TP` and target precision `p`, add approximately `TP * (1/p - 1)` distinct non-gold spans. Record actual recall and precision after rounding, alias removal, and deduplication, not just the requested rates. Include the empty-bank edge case separately.

Use three fixed document-derived seeds per setting. Preserve the original text, complete evaluation gold, and relation denominator: dropping an input mention must not delete its gold relation from scoring. A true entity with no surviving mentions disappears from the input bank. Surviving true mentions keep their original cluster; fake spans form singleton entities. Use ordinary provided-mode candidate construction, including candidates involving fake entities; do not feed the source-rated gold pair list to inference.

Generate a documented mix of length-matched random spans and near-boundary shifts, respecting UTF-8 and document boundaries. Include a correlated-drop sensitivity check that removes all mentions of selected entities, since independent mention dropout is optimistic when entities have many aliases. Publish the independent-drop grid first and distinguish correlated results.

Measure **native proposed-style exact-span relation P/R/F1 versus achieved proposer mention R/P**, gold-entity coverage, pair coverage, number of mentions/entities, relation candidates, and document latency. Although the computational path is provided mode, predicted/fake banks must be scored by exact spans, not by trusting their IDs as gold identities. Unknown real mentions on partial sources are not proven false mentions: call precision against those annotations *gold-match precision*. Show annotation-relative mention precision separately on Re-DocRED.

**Cost.** The main grid is 5 × 3 × 3 = **45 provided episodes per document**, or 45,000 episodes on 1,000 rows, not a cheap scalar rescore. With a shared encoder the eight-call grid costs `E + sum G(K_trial)`; without it the encoder is repeated too. A separate five-call run initialized at round 4 costs five more pair-query calls per tested bank; doing both lengths for the entire grid gives 90 episodes/document, not 45. It cannot be obtained by relabeling the last five outputs of an eight-call run, whose retained state already saw three earlier calls. Start with one seed in the relevant recall/precision region after (a), then complete its three-seed/eight-versus-five-call comparisons; expand the full grid only if it changes the choice. Pair work grows roughly quadratically with bank size. The correlated-drop check is additional work and is reported separately.

**Decision.** Find the lowest proposer recall/precision region that improves final-A4 F1 by at least 0.03 absolute while retaining useful precision. This becomes the mention-head target. If even a high-recall, high-precision simulated bank does not help, stop before a full training budget and inspect linking, pair construction, and supplied-endpoint behavior; use the bank-off ablation to identify the cause. Oracle clustering makes the simulation an optimistic sensitivity study, not a forecast of learned linking quality. The original eight-round provided simulation measures sensitivity of the imported path; also report five-call relation readouts using the intended round-4–8 indices before treating its F1 as an attainable target for the shorter A5 relation computation.

### (c) FactOutputDecider threshold sweep

Sweep thresholds **0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95** while fixing weights, decoded boundaries, and retained relation values. Report exact native P/R/F1, number emitted, unknown/unscored emissions, and FN buckets. Fit the threshold on the extra 784 records, then show the historical 216 subset and the complete 1,000-row validation result with this fitting procedure stated.

Replay the actual downstream duplicate grouping and hard-rule selection for each threshold: changing the active set can change its graph and representatives. Simply relabeling stored `SlotReport.emitted` values is not equivalent. The current code computes duplicate scores only for active pairs; cache the required features or compute newly active pairs before replay. Do not promise a host-only rescore unless all required head outputs have actually been captured.

**Cost.** One shared encoded/proposed trace plus 12 downstream-decision evaluations per document. Extra duplicate-head forwards may be required, but no denoiser retraining or new token proposals are needed. Measure the resulting work and latency.

**Decision.** Keep a threshold change if it improves validation F1 without unacceptable precision loss, and apply the same tuning procedure to the control and B. This cannot improve the output-inventory `span_recall` under fixed endpoints. Existing relation-temperature calibration changes probabilities, not relation argmax; a binary temperature alone also leaves the 0.5 Fact decision unchanged. Threshold selection is not evidence that probabilities have become calibrated. Any learned probability calibration needs a separate reliability evaluation and policy checksum.

## 3. Candidate comparison and expected return

All quality gains and implementation times below are **assumptions for planning**, not measurements. Actual A4 evidence is in section 1. Cost expressions are consequences of the proposed computation; their relative sizes and elapsed times must be measured. Effort estimates cover implementation and CPU tests, not GPU queue time.

| Candidate | Expected benefit and limit | Compute and effort assumption | Decision |
|---|---|---|---|
| **A. Threshold/calibration only** | May recover some of the 213 step-7650 misses after a pair exists; cannot recover missing endpoints or absent pairs. No assumed numeric F1 gain. | No training for threshold search; one trace plus downstream replay. About 1–2 engineer-days for faithful diagnostic/replay support. | Do it as a cheap complement/control; not the principal A5 design. |
| **B. Mention head, reveal schedule, and entity bank** | Direct supervision of every known mention, a soft pointer prior during three span rounds, then linked head/retained mentions feeding five relation rounds. This combines the former 2a/2b ideas rather than choosing between them. Target +0.03 F1 is an acceptance target, not a predicted gain. | H1 scores O(TW) spans once; H2 adds 1–2 source attention/feedforward layers once; three source-query rounds precede O(U²) linking on the merged U mentions and five rounds on O(E_entities²) relation candidates. About 10–17 engineer-days for the unified rollout, mixed training, import, diagnostics, and tests. | **Recommended**, with H1/H2 first compared at width 1024. |
| **C. B plus looped denoiser** | More within-round reasoning could improve relation inference after mention recall is adequate. There is no evidence it finds missing mentions better than B or beats spending the same compute on more B training. | 1–3 shared denoiser-block passes per round, extra training activations, unchanged encoder count; roughly 3–5 additional engineer-days plus a matched-compute control. | Defer until B meets the mention target and relation errors still dominate. |

The decision tree is: final A4 → all-query coverage → proposer sensitivity and Fact threshold → matched H1/H2 comparison → select capacity and measure prior-off, schedule-off, and bank-off ablations within the unified chain. A threshold improvement accompanies B but does not displace it. If all-query coverage is already high, focus the first ablation on the schedule/bank rather than assume a wider head is needed. If the simulated bank or learned linking fails to improve F1, stop before full continuation and diagnose the bank-off result. If the unified design does not improve the measured frontier, retain final A4 rather than add C in the hope that extra compute will fix an unidentified cause.

## 4. Mention predictor: H1 and H2 share one path

### Source features and layer choice

Encode the document once to `H_final`, keeping gradients from the mention loss into the encoder. Let `H_mention = H_final` when `mention_layers = 0`. For each additional layer use a pre-normalized residual block:

- `x = x + LocalAttention(RMSNorm(x), layout)`;
- `x = x + SwiGLU(RMSNorm(x), layout)`.

Reuse [`dre_attention::LocalAttention`](../../crates/dre-attention/src/layer.rs) and [`dre_encoder::SwiGluStage`](../../crates/dre-encoder/src/swiglu.rs), not a second full 15-operator encoder. The initial specification is source width 512, eight attention heads of width 64, local radius 128, and SwiGLU inner width 1024. These match existing modules and preserve their document-local rotary positions, packed-document separation, padding masks, and FP32 attention-kernel boundary. H2 adds dedicated parameters; it does not tie these layers to backbone parameters. Global context is already present in `H_final`; whether local additional attention is sufficient is an empirical question.

The extra layers run **once per document**, never once per relation refinement round. Keep the original `H_early`/`H_final` caches for the imported relation and SameEntityLinker paths. There is no separate re-encoding of the source after proposing mentions.

### Span enumeration and choosing maximum width W

Enumerate every same-document token interval `(s,e)` with `1 <= e-s+1 <= W`; do not preselect start tokens by a top-start list. Work is O(TW), tiled so that a full `[T,W,scorer_width]` activation tensor is not retained just for inference. Use source token covers, not whitespace words.

**CPU inventory before choosing W:** read prepared **training** records with the exact A4 tokenizer, deduplicate exact raw gold mention spans within each document, map each to all legal raw-offset/token representations, and count its minimum covering token width. Report p50/p95/p99/p99.9/max and unavailable mappings, pooled and by source/language. Also report mention-count-per-token distributions for choosing K. No validation/test mentions set W or the density rule. Retain the tokenizer/data identities and inventory counts with the experiment configuration.

Choose the smallest W covering at least **99.9% of training gold mentions overall and 99.5% in each sufficiently populated source/language stratum**; for strata with fewer than 1,000 mentions, require all observed widths instead of relying on a noisy tail estimate. These percentages are proposed targets. If that W is too expensive, show the exact lost-mention and lost-pair ceiling before choosing a different trade-off; do not silently truncate long mentions. W and its cost are currently **unmeasured**. Count validation mentions beyond W separately from ranking or byte-offset errors.

For each token interval, use `[H_mention[s]; H_mention[e]; interior_mean; width_embedding]`: three 512-wide source features plus a 32-wide learned width embedding. The interior mean is zero for one-/two-token intervals and uses prefix sums otherwise. A two-hidden-layer GELU/LayerNorm MLP of configurable width 512/1024/2048 produces the mention logit and a projected 512-wide span representation for byte decoding. This reuses the existing boundary/linker feature convention without importing a query-dependent Fact score into mention discovery.

### Exact byte offsets and ranking

Do not snap predictions to tokenizer edges. Reuse `SourcePointerContext` legal raw UTF-8 offset masks and the conditional-byte computation in [`PointerHead::byte_logits_selected`](../../crates/dre-relations/src/pointer.rs). The mention representation supplies two role-neutral byte queries, conditioned separately on the selected start/end source tokens. Initialize their new 512×512 projections from the respective mean of A4 subject/object start-byte and end-byte projection weights; subsequent training is independent of the relation pointer weights.

For a token interval, rank coherent `(start_byte,end_byte)` pairs by the sum of conditional byte log probabilities, requiring same document and `raw_start < raw_end`. Keep up to four alternatives initially; the byte-pair count is a recorded setting, and byte-ranking recall is measured independently. Rank raw spans by mention logit plus the two conditional byte log probabilities. Several token representations of the same raw interval are deduplicated by exact offsets, retaining the best score. Preserve nested/overlapping spans; no overlap-suppression rule or string-equality entity merge is introduced.

The global rule is **threshold, then length-scaled top-K**:

`K(T) = min(number_of_valid_raw_candidates, max(32, ceil(rho * T)))`.

Choose initial `rho` from 1.5 times the training p99.9 unique-mention-count/token ratio; compare that value and twice it if ranking limits recall. Choose the score threshold on validation from the achieved mention recall/precision and end-to-end F1 curve, not from an assumed calibrated probability. At inference keep at most K above-threshold raw spans; an empty result remains empty. Ties break by raw start/end and token representation. Do not restore the historical fixed 64/96 cap.

Report recall before W filtering, after token enumeration, after byte alternatives, after threshold, and after top-K; report how often K binds. Compare doubled K on cached scored candidates to quantify ranking loss. This policy does impose a measurable candidate ceiling; it is not equivalent to A4's full-source pointer coverage. Linking and relation-pair costs may dominate scorer cost even when mention scoring is cheap.

### Losses and annotation completeness

Verified repository semantics:

- [`convert_docred`](../../src/data/mod.rs) preserves every released `vertexSet` mention and cluster. [`mention_documents`](../../src/train/production_query.rs) applies all-mention boundary supervision only to `record.source == "redocred"`. [`prepare_example`](../../src/train/production_data.rs) also constructs absent-pair NO_RELATION targets only for that source. Re-DocRED is therefore the repository's exhaustive mention/closed-world source **within its annotation inventory**, not proof that every possible real-world entity is annotated.
- RED-FM and SRED-FM conversion retains released entities and relations; SRED-FM filters relations by publisher confidence and predicate inventory. The code does **not** establish exhaustive mention annotation for them. Treat their released mentions as positives and the rest as unknown. KLUE/WebRED are likewise not sources of exhaustive mention negatives.

For Re-DocRED, train token-interval mention existence with class-balanced BCE: an enumerated interval is positive if it is a legal representation of any gold raw mention, and is eligible as a negative only if it represents none. A shifted byte boundary inside a positive token interval is not a negative for the shared interval logit; byte supervision distinguishes those alternatives. Use four negative intervals per positive initially, half high-scoring and half uniform, with recorded deterministic sampling; when a complete document has no positive mention, sample 32 negatives. Apply the same inclusion/weighting rule across H1/H2. Train known start/end byte targets by marginal negative log likelihood over equivalent legal representations, without creating contradictory targets for alternative offsets. All gold positives within W participate in direct supervision even if predicted top-K omits them; loss support and deployment support are reported separately.

For partial sources, use **positive-only mention BCE and byte loss on known mentions**. Unannotated spans receive zero negative weight; no model-mined hard negative from these sources becomes a negative by default. Do not treat a positively rated relation pair as evidence that every other mention is false. Positive-only training may raise scores broadly on those sources; monitor its effect on candidate count and precision, with negative evidence supplied only by the exhaustive source. This limitation is explicit, not solved by guessing a positive-unlabeled class prior.

Use `L_total = L_applicable_A4 + lambda_mention * L_mention`, with per-document normalization and the existing source weighting. Section 5 specifies which imported losses apply in each round; it is not the original eight-round loss copied onto both query layouts. Initial `lambda_mention = 0.2` is an assumption to compare with 1.0 only if the initial training shows weak mention learning; log raw losses, positive/negative counts, and unavailable mentions. A4 already has Re-DocRED all-mention boundary supervision: A5 adds a **query-independent supervised predictor**, not the first mention signal in the model. Preserve known-only relation, linker, duplicate, and remasking targets.

### New parameters

New tensors are the mention scorer/normalizations, width embeddings, span-to-byte representation projection, two mention byte-query projections, two scalar pointer-prior strengths, and 0/1/2 attention/feedforward residual blocks. Existing encoder, circuit, relation/output heads, and A3 decider remain trainable and imported.

Ignoring small biases/normalizations and the width table, the specified H1 has about **1.85M / 3.70M / 8.98M additional parameters** at scorer widths 512/1024/2048. Each H2 residual attention/SwiGLU block adds about **2.63M** at source width 512. These are design calculations, not an inventory from an implemented model. The importer must report exact parameter names, shapes, counts, and initialization sources.

## 5. One mentions-first chain

The prior and reveal schedule formerly called 2b and the bank path formerly called 2a are now **one architecture**. There are eight sequential denoiser rounds in total, but the query layout changes after round 3: source queries receive three calls, and newly constructed entity-pair queries receive five. This explicitly changes A3's old invariant that every query receives all eight calls.

### Before round 1: one source pass and mention prior

Encode once and run H1/H2 once. Cache the original `H_early`/`H_final`, mention features, span logits, and decoded head top-K; there is no second source encoding at the bank transition.

Construct a soft token prior from **all enumerated span scores**, not only the head's top-K. For each start token use the log-mean-exp of its valid span logits; use the analogous log-mean-exp over starts for each end token. Add the resulting start/end scores to the corresponding subject/object pointer token logits before normalization and A4 circuit construction. Use two learned nonnegative strengths, shared between subject/object roles, initially 0.1 (assumed); `prior_on = false` sets their contribution to zero. Keep the NONE logit and illegal/out-of-document masks separate. A low head score or W limit never removes a legal full-source pointer endpoint, so retained queries can recover head omissions, including long spans beyond W.

The prefix/suffix reductions are computed once from the cached span scores. Conditional byte heads still determine exact raw offsets; the prior does not snap a token prediction to a token edge. Do not recompute the encoder mention head for each relation query or refinement round.

### Rounds 1–3: resolve and retain spans

Keep A4's length-scaled source-query count and full-source pointer domains. Subject/object mentions are hierarchy **level 0** and relation/evidence are **level 1**. With `schedule_on = true`, relation/evidence inputs remain masked, their values cannot enter the retained answer, and their feedback is disabled during these three rounds. Marginalize the unknown relation in the A4 circuit when proposing spans rather than take its current relation-first greedy branch.

Use A3 span acceptance/replacement and its separate keep/remask choice. Complete coherent raw spans are retained with writing-call probabilities and provenance; remasking the next proposal does not delete them. Spans can be revised within these three rounds. There is no relation output or FactOutputDecider filtering of the mention inventory at this point.

### After round 3: merge, link, and change the query layout

Build the mention union from **(i) head top-K above the selected threshold and (ii) every non-NONE complete subject/object span in the A3 retained answers after round 3**. The second source is not filtered by a relation label, a Fact probability, or the head threshold.

Deduplicate only identical `(document, raw_start, raw_end)` intervals. Preserve source flags (`head`, `retained`, or both), originating query/role indices, and all writing-call metadata needed for diagnostics. For head duplicates use the best head score; for repeated retained spans preserve the per-query records rather than pretending their confidences are a single calibrated probability. Keep one canonical span entry for linking, with token representation chosen deterministically from legal equivalent representations. No string-equality merge, overlap suppression, or second top-K truncation is applied to the union. Consequently its size U can exceed head K; report head-only, retained-only, overlap, union, and linked-entity counts, with separate gold coverage for each.

Construct `LinkMention` objects for the union and run the existing [`SameEntityLinker`](../../crates/dre-relations/src/same_entity.rs) over same-document mention pairs. Retain original raw offsets and learned grouping. Turn its groups into `EntityMentions` and associated token/byte metadata, then construct `SlotPlan::new(..., Candidates::AllOrderedPairs)` with the existing provided pair features and supplied-span observations. Existing provided planning uses distinct ordered entity pairs; preserve it and count relations lost when erroneous linking merges distinct gold entities.

The old source-query indices do **not** identify the new entity-pair rows. Keep their retained spans as immutable mention records and initialize each new pair's relation/evidence retained fields empty. Its endpoints come from its predicted bank entries, not from an arbitrary old query. Preserve raw aliases and exact per-fact selected spans through the provided-path endpoint selection. Do not copy relation logits, optimizer state, or action targets between unmatched query rows.

This transition freezes the linked endpoint bank for rounds 4–8. There is no hidden late mention rewrite or extra linking pass. That is an explicit trade-off: A3 protects the earlier answers, while the provided computational path treats the resulting endpoints as fixed. The bank-off ablation retains fully editable source-query endpoints instead.

### Rounds 4–8: resolve relations with the predicted bank

Use five actual calls of the provided-entities relation computation, with global round indices 4–8, the same cached source banks, the A4 circuit, and A3 relation/evidence acceptance and outcome-trained remasking. Endpoints are computationally supplied and receive no pointer replacement action. Apply Fact/Duplicate heads and hard ontology rules to final relation candidates. Empty/one-entity banks produce no candidate relations under the current provided planner, not a gold-bank fallback; do not perform useless pair denoising when the plan is empty.

The external mode remains **proposed entities**: the user supplies only text. An internal predicted bank is not a trusted gold bank. Native scoring matches exact predicted spans; reports/calibration/checkpoint selection must not label it gold-provided mode or borrow gold IDs/types. Genuine externally provided mode remains a separate diagnostic and keeps its existing eight relation calls, because its mentions are already supplied. Report both that diagnostic and the five-call sensitivity readout when comparing to A5.

### Training and losses by computation

Mix gold-bank and **actual predicted-bank** inputs to rounds 4–8: a deterministic 50:50 mix for the first 1M continuation tokens, then 25:75. These proportions are assumptions shared by H1/H2. Always train the mention head and execute the first three span rounds on the source; on designated gold-bank episodes only, substitute the gold bank at the round-3 transition. Do not inject missing gold mentions into predicted-bank episodes.

| Computation | Supervision and action targets |
|---|---|
| Once per document | Section-4 mention BCE and conditional byte loss, with exhaustive versus partial-source weights. Compute it once, not eight copies. |
| Span rounds 1–3 | Known query endpoint/byte targets, BoundaryPairScorer loss, existing Re-DocRED all-mention coverage loss, and A3 span acceptance/replacement targets. Full relation/evidence/Fact/Duplicate losses are off with the reveal schedule; no full five-field coupling loss is invented for an unknown relation. |
| Span transitions 1→2 and 2→3 | Taken-action keep/remask outcome targets on known span fields. No span outcome target crosses the query-layout change after round 3. |
| Union/linking once after round 3 | SameEntityLinker loss only on known identity pairs. Unknown partial-source pairs remain unknown. |
| Pair rounds 4–8 | Known relation/evidence targets, existing A4 coupling loss where its complete supplied/target combination is known and consistent, Fact/Duplicate targets, and A3 relation/evidence acceptance/replacement. Supplied endpoint predictions do not become gold span targets. |
| Pair transitions 4→5 through 7→8 | Taken-action relation/evidence keep/remask outcomes on the same pair rows. No action/outcome after round 8. |

Normalize each loss over its eligible rounds/known targets per document, not a mixture of three source-query rounds and five much larger pair layouts. Use stable matching/target identities within each layout and fresh pair matching after the transition. Record zero-supervision cases and unavailable gold relations due to proposal/linking failures; do not turn them into NO_RELATION. Match predicted mentions by raw annotations and marginalize legitimate aliases. Arbitrary fake/unmapped pairs on partial sources remain unknown rather than negative.

Selection and clustering are discrete. Relation gradients can reach selected source features, but top-K/connected components do not provide a differentiable path to omitted mentions or link decisions. Direct mention and known-pair linker losses train those choices. Cache source tensors so all differentiable losses share one encoder graph.

### Compute and ablations

For Q source queries, U union mentions, and E predicted entities, the proposed-path cost is:

`one encoder + one H1/H2 + 3 * source_query_round(Q) + link(U) + pair_plan(E) + 5 * provided_pair_round(E*(E-1)) + final output decisions`.

Each denoiser round includes source reads, graph mixing, applicable heads, and A3 decisions. Head span enumeration is O(TW), linking is O(U²), and relation candidates are O(E²). Union size is not head K. Chunking reduces peak storage, not total work. Report per-round slot count, linking time, encoder/head time, seconds/update, and peak storage. Do not describe three plus five differently sized rounds as iso-FLOP with eight A4 source-query rounds.

Three independent recorded switches are required:

- **`prior_on = false`:** still compute/train the head and include its top-K in the union, but add no mention prior to pointer token logits. Everything else stays fixed.
- **`schedule_on = false`:** allow relation/evidence proposal, feedback, retention, and their known losses during source-query rounds 1–3 as in A4. Keep the same round-3 union/bank transition. Early relation records influence span refinement but are not copied into new pair rows; initialize those relation/evidence fields empty in both settings. This measures delayed relation feedback, not an undocumented change in call count.
- **`entity_bank_on = false`:** do not link/change query layouts for inference; continue the same A3 source queries through rounds 4–8, with their retained spans still revisable. The head remains trained, and its prior/reveal switches retain their meanings. Keep the union coverage as a diagnostic, not an alternate output bank.

Run the full design and three leave-one-component-out comparisons; an eight-combination sweep is not the initial plan. Train each comparison from the same A4 weights with matched budget/data order; inference-only toggles are distribution-shift diagnostics, not evidence of trained-component benefit. All switches off is not the unchanged A4 training control if the auxiliary mention loss is still active: keep a separate genuine A4 continuation.

The existing paired-comparison utility expects identical query policies. A4-versus-A5 reports must explicitly support changed candidate policies while retaining identical cohort identities and scoring, rather than conceal the difference.

## 6. What the two papers do and do not support

### Hierarchical Masked Diffusion Language Models

[HMDLM, arXiv:2610.29255v1](https://arxiv.org/html/2610.29255v1), sections 3–4, Algorithms 1–2, and Appendices A–F, was read in full. Its positions carry hierarchy assignments. It predicts a hierarchy-level distribution in a first pass, then predicts tokens conditioned on sampled levels in a second pass. Level-specific noise schedules reveal higher-priority positions earlier. Learned levels use a relaxed/Gumbel-Softmax route; fixed linguistic hierarchies and learned hierarchies are distinct experiments. Its simplified training/sampling formulation drops particular posterior/weight dependencies, which the paper itself discusses.

For A5, mention fields are level 0 and relation is level 1. The encoder mention head supplies a direct gold-mention objective before relation resolution; its scores guide the first three query rounds, whose retained spans join the head proposals. The linked bank then conditions relation inference in rounds 4–8. This is a structured adaptation of ordering dependent fields, not a reproduction of the paper's language-model objective.

**Fixed field levels need only a schedule.** We already know which fields are mentions and which are relations; a learned hierarchy classifier, per-token latent level, Gumbel sampling, and the paper's entire variational objective are unnecessary for this experiment. Do not call the mention head a learned hierarchy classifier. Its purpose is to predict spans, not to rediscover that subjects and objects precede relation classification.

The paper's evidence is useful but mixed: it reports 140B-token experiments, improvements in MAUVE and zero-shot NLL-classification tasks, but no perplexity win over autoregressive models and a 360M hierarchical model matching a plain MDLM rather than uniformly exceeding it. It also uses NLL-estimator/sample-count choices and a later NLL evaluation correction. This supports testing semantic ordering, not predicting an extraction F1 gain at roughly 100M tokens. A5 uses A3 correction within each query layout; its frozen bank after round 3 is an additional engineering choice not established by HMDLM.

### Looped Uniform Diffusion Language Models

[Looped Uniform Diffusion Language Models, arXiv:2610.30066v1](https://arxiv.org/html/2610.30066v1), including Appendices A–H, was read in full. It repeats a small early Transformer block within each denoising step, shares weights, samples training loop counts with a distribution biased toward small values, and uses depth-aware initialization/learning-rate scaling. Its strongest two-block configuration repeats the first two layers; repeating more layers is not uniformly better.

The main models use a 24-layer, 355M-parameter backbone, up to 8 sampled loops, and 131B tokens, not a small extraction run. At the same approximately 1.86e20 training FLOPs, Table 1 reports NLL bound **4.45 → 4.35** for UDLM versus two-block looping. Appendix B reports average forward cost roughly **1023 → 1140 TFLOPs**, about 11.5% more, with the fixed compute budget obtained by stopping the looped run earlier. The paper explicitly favors the cheaper two-block variant over a larger-loop block. Its data-scaled standard UDLM reaches essentially the same aggregate multiple-choice accuracy as two-block looping: **42.14 versus 42.13** in Table 2. Latency generally follows total block passes; larger inference loop counts are not free reasoning.

The most relevant transfer is **weight-shared iterative computation**, not its language-model uniform-noise objective or its scaling-law numbers. Our A3 remasking already makes accepted answers revisable, which is closer in this respect to uniform diffusion than to absorbing masked diffusion; it is not mathematically the same forward process. Looping the document encoder cannot create per-round source reasoning because the encoder is cached once. If C is tested, loop the denoiser's **early source read → graph mixer → final source read**, passing the updated hidden state into the next inner pass, with the same source key/value caches. Reinitializing the same query and recomputing the same block would not be a meaningful loop.

Use 1–3 passes per outer round, initially sampling probabilities **0.65/0.25/0.10** (assumed, mean 1.45). Make one outer proposal/retention/remasking decision after the last inner pass, keeping eight outer rounds. Evaluate fixed counts 1/2/3. Do not silently multiply the number of A3 acceptance decisions or alter the meaning of its outcome targets.

For cost, separate `encoder + mention/linking + 3 * (source-query setup + loops * source-query block + heads) + 5 * (pair-query setup + loops * pair-query block + heads)` rather than multiplying all model FLOPs by loop count. Compare C against B trained longer at matched measured training compute, with equal evaluation compute reported separately. Recurrent activation storage, backward cost, graph construction, and different query counts before/after the bank transition matter as much as forward FLOPs.

Critical limitations of the paper's evidence are same-family UDLM baselines rather than a decisive comparison with untied deeper networks or other diffusion families; some NLL gaps are small relative to its sampling-error bars; repeated NLL evaluations are not independent training-seed replications; and diffusion-MCQ estimators are methodologically sensitive. Its fixed-iteration curriculum ablation is not the main iso-FLOP comparison. GPT-4.1 proxy likelihood scores and the synthetic reasoning toy are supplementary rather than strong evidence for downstream factual extraction. It is a credible efficiency idea worth a matched-compute experiment, but not evidence that C should precede mention coverage work here.

## 7. Training, selection, and rollback

### Import final A4, not an intermediate champion

Use an explicit A4-to-A5 import, analogous to the existing `--import-v3` path in [`production_import.rs`](../../src/train/production_import.rs). A proposed `--import-v4` interface is **not implemented by this document**. Keep ordinary native loading strict and create a separate destination bundle; do not reinterpret an A4 record as A5.

Preserve every compatible A4 parameter/ID and Adam state, including encoder, circuit, all output heads and A3 retained-answer machinery. Add only the section-4 parameters, with zero new Adam moments and explicitly recorded initialization. Preserve loader and source-token counters so trial data order is comparable. Record the new continuation LR schedule separately; do not overwrite the history of A4's completed schedule. Copy neither old calibration nor an obsolete policy checksum into an A5 result.

### Budget and comparison order

All token and effort budgets here are **proposed**, not consumed.

1. After final-A4 pre-checks, train **two 1M-source-token pilots** from identical final A4 weights: width 1024 with zero versus one mention attention layer. Use the same examples/order, seeds, losses, W/K policy, gold/predicted mix, and optimizer settings. Compare both at matched token exposure and matched elapsed training compute; report the actual tokens at the latter point.
2. Select using **1,000-row validation mention recall/precision, proposed F1, seconds/update, and total training seconds**, not 216-row F1. Record mention counts/link counts/relation slots so apparent head cost is not confounded with a larger predicted bank. The preferred point is the quality/compute knee: a configuration must improve the needed mention-recall region and proposed F1 enough to justify its measured cost. If intervals overlap and neither misses the target, choose the cheaper configuration.
3. Expand to other widths and/or two layers only when the first pair is inconclusive or an encouraging gain justifies it. At most nine 1M-token capacity pilots: **2M tokens initially, 9M maximum**. Promote finalists to a second fixed seed if the capacity decision remains unstable rather than infer a ranking from noise.
4. Continue the selected B configuration to **20M additional source tokens from final A4**, counting its pilot tokens in that total. Evaluate at 1M, 5M, 10M, and 20M; stop at 10M if neither mention coverage nor proposed F1 shows a useful direction. The corresponding source-token endpoint would be **132.2M** if A4 finishes at 112.2M and the full continuation is taken.
5. Train an unchanged A4 control from the same final weights, order, and shared-parameter LR schedule. Show both equal-token and **equal-training-compute** comparisons. Reserve up to 40M control tokens for the latter; if B costs over twice the control, report that the planned compute comparison cannot be completed within this allowance and reassess the design rather than call unequal work iso-FLOP.

The initial pair plus the selected 20M continuation uses 21M B-side tokens. The maximum nine-pilot search plus selected continuation uses 28M. Reserve another **3M tokens** for the three 1M-token leave-one-component-out pilots with the chosen head configuration. Including up to 40M control tokens gives **64M initially planned / 71M maximum** source-token exposures across arms, before any explicitly justified seed repeat, longer ablation, or C experiment. Those additional comparisons need their own recorded budget, not hidden work in this total. The comparison adapts a roughly 100M-token extraction model; it does not reproduce 131B/140B-token LM pretraining.

Use the final A4 optimizer settings as the common basis. For continuation, proposed learning rates are 1e-5 for imported tensors and 1e-4 for new mention parameters, with a 0.5M-token linear warmup and decay to one tenth by 20M. These are untested choices, not inferred A4 settings. The control uses the same imported-tensor schedule; capacity trials share the new-parameter schedule. Keep dataset mixture, tokenizer, precision rules, and native-label semantics fixed. Report source tokens once, not multiplied by rounds, loops, or gold/predicted views.

### Success criteria

Set these criteria before fitting capacity/threshold choices. They are acceptance targets, not expected outcomes:

- On the common 1,000-row native validation, proposed F1 is **at least 0.25 and at least 0.03 above final A4**, and improves by at least 0.02 over the compute-matched unchanged-A4 continuation. The paired document-cluster bootstrap lower bound for F1 improvement over final A4 must be above zero. Report the selected 216-row subset separately without claiming it is independent validation.
- Proposed recall rises by **at least 0.04 absolute** over final A4, with precision no more than 0.05 below final A4 under the same threshold-selection procedure. Report unscored emissions so partial-label precision cannot hide a proliferation of fake spans.
- The mention predictor and merged bank reach the recall/precision region required by the simulated-proposer curve; provisional targets are **at least 0.75 exact raw-mention recall at at least 0.50 annotation-relative precision on Re-DocRED**, plus at least 0.10 absolute improvement in merged-bank mention recall over final-A4 all-query recall. Report head-only, retained-only, union, linked-bank, and output inventories with the same unique raw-gold-span denominator. Their origins differ; none is silently renamed the old `span_recall`.
- Gold-provided F1 does not fall by more than 0.01; hard-rule validity, exact UTF-8 grounding, and document isolation are unchanged. H1/H2 is selected on the quality/cost frontier; no model is promoted only because it has higher mention recall while relation F1 or training cost becomes unacceptable.

If the final-A4 baseline already exceeds an absolute target, the relative criteria still apply. If proposer precision or linking cannot achieve the simulated operating region, retain A4 and use the prior/schedule/bank ablations to identify the cause. Do not relax the criteria after observing the result. Only after final selection and calibration are fixed should the final checkpoint receive native-test evaluation; no width/layer/switch/threshold search uses native test.

Rollback means loading the untouched final-A4 bundle and its own policy/configuration. Keep experimental artifacts separate. No implicit import back to A4, no overwrite of its checkpoint, and no automatic production switch. After policy or weights change, fit any calibration anew and record its validation fitting scope.

## 8. Implementation work and required CPU tests

This document changes no Rust code. The implementation must cover the shared mention module/configuration, cached-source extraction, predicted-bank planning, mixed training and known-label targets, explicit import/checkpoint inventory, diagnostics/evaluation, and the policy/calibration identifiers. H1/H2 are settings of one implementation, not separately maintained model families.

Required tests before any GPU trial:

- All-query coverage fixtures with a valid span in a retained-NO_RELATION row, zero-mass row, one-NONE-role row, Fact-rejected row, and duplicate-removed row. Existing inventory recall is unchanged by Fact threshold alone; the new all-query count includes excluded rows where a real span exists.
- Native FN buckets still sum to FN. Threshold replay updates duplicate/hard-rule decisions correctly and never supplies a fake probability for an excluded row.
- Enumeration oracle for every span through W, packed-document separation, width-tail accounting, nested/overlapping mentions, deterministic top-K ties, empty banks, and byte-alternative/ranking losses. Exact-offset union deduplication preserves head/retained provenance; retained spans omitted by head top-K remain present without a second cap.
- Multilingual in-piece offsets, composed/decomposed text, repeated token covers, invalid UTF-8 boundaries, zero-width spans, and unchanged source bytes. No snapping or inferred text repair.
- H1 as exactly the zero-extra-layer setting; one/two layers have the same scorer path. Dense-small attention/gradient oracles, dirty-padding tests, and no cross-document attention. Nonzero mention-loss gradients reach encoder and byte projections.
- Re-DocRED known negatives versus zero negative weight for unknown RED-FM/SRED-FM/KLUE/WebRED spans; positive-only batches, empty complete documents, equivalent gold byte representations, and normalized mixed-source loss.
- Predicted linking, missed/merged/split entities, alias matching, fake mentions, and gold/predicted mixtures. No gold mention injection or gold ID advantage in proposed mode, and no unrelated pairs made negative.
- Exactly one encoder/head pass; three source-query rounds followed by five pair-query rounds; correct new-row initialization and no outcome target crossing the layout change. Verify the three ablation switches, per-round visibility/loss masks, fixed bank after round 3, and independently unchanged eight-call genuine provided mode. If C is implemented, add inner-loop state-carry and one-outer-decision tests.
- Import preserves old tensors/Adam IDs/state, adds only declared parameters, restores loader/token counters, rejects incompatible shapes, and round-trips new config/policy metadata. A4 rollback remains strict and untouched.
- Paired reports preserve document identities, distinguish candidate-policy changes, retain unknown-output counts, and separate 1,000-row selection from the historical 216-row view.

Tests listed here are requirements, not tests run for this documentation change.

## 9. Risks and unresolved measurements

- **Coverage is still unmeasured across all queries.** The 0.482 statistic does not answer that question, although its pre-Fact nature is established from code. Final-A4 metrics and the contribution of excluded rows remain prerequisites.
- **Pipeline errors can become fixed observations.** Wrong spans or over-merging after round 3 can lose relations even when mention F1 is good. The oracle-cluster simulation is optimistic; measure learned clustering and pair coverage separately. Five relation calls may also underperform the gold-provided diagnostic's eight.
- **Partial labels limit precision estimates.** Released FM entity lists are not proven exhaustive; positive-only learning can inflate candidate counts. Re-DocRED is the sole current closed-world mention source, and its English/domain distribution may not transfer equally to other languages.
- **W, byte alternatives, threshold, and K limit the head proposal stream.** Inventory each separately and show how many misses the retained-query stream rescues. The union has no second cap, so its extra recall can increase linking/pair work. The historical proposer lost many mentions to ranking/caps; a larger head is not evidence those problems disappeared.
- **Quadratic linking/pair work can erase the benefit of one-time mention computation.** Measure end-to-end time and peak storage, not just scorer parameter count or one head's forward time.
- **A4 already couples endpoints and relations.** The reveal schedule removes early relation feedback that may sometimes locate mentions. HMDLM does not settle this trade-off, nor prove that changing query layouts after three calls is better than eight jointly editable calls.
- **The first H1/H2 difference may be small.** Use 1,000-row validation and paired intervals; expand the search only when the result warrants it. Parameter count and model size are not selection criteria by themselves.
- **Looping and training longer are competing uses of compute.** Neither LM paper establishes a gain at extraction scale, with partial labels, eight rounds, raw-byte grounding, or a pretrained A4 starting point.

The supplied A4h metrics were accepted as measured evidence but their underlying artifacts were not opened. The final 112.2M-token checkpoint, W/K inventories, proposer response surface, all-query coverage, A5 parameter inventory, throughput, and every projected gain/effort figure remain unverified measurements. No training, tests, GPU access, remote access, run-directory inspection, code change, or commit was performed for this design.
