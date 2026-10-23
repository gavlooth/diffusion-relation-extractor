# EXP-004-A5: Mentions first, encoder growth, and ten refinement rounds

## Decision and scope

Build one combined design with **all three changes**: a deeper encoder, an H1/H2 document mention head, and **ten refinement rounds**. Score spans once; use them as a pointer prior while A3 retains spans in rounds 1–3; merge head proposals and retained spans into a linked predicted entity bank; then resolve relations through the provided-entities computational path in rounds **4–10**. Add **exactly five encoder blocks: two LocalGlobalRelaySparse, two Gdn2, and one SwiGlu**. Do not add encoder LocalAttention blocks, replace A4's existing first LocalAttention, or widen existing SwiGLUs. The separate H2 mention-head attention remains the comparison specified below.

After all-query coverage and a representative cost pilot, run the combined configuration once: **20 encoder blocks, one mention attention layer, scorer width 1024, ten rounds**. Then run short leave-one-out pilots: **no encoder growth**, **mention head off**, and **eight instead of ten rounds**. The depth comparison uses matched tokens and reports mention recall/precision and seconds/update, with matched-compute results separately. Only then expand H1/H2 capacity if useful: widths 512/1024/2048 × extra mention layers 0/1/2 remain the maximum head search, not an initial factorial. H3, additional encoder groups, and widening the existing feed-forward blocks are outside A5.

Candidate B below is the recommendation. FactOutputDecider threshold tuning is a cheap complement, not a substitute for finding missing mentions. Encoder growth, mention prediction, reveal order, and the predicted bank form **one architecture**, with ten rounds in the full design. Looped denoiser computation is a later controlled comparison, not a substitute for the five new encoder blocks or two extra refinement rounds.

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

### Encoder provenance: verified history versus proposed distillation

The inspected completed records do **not verify a teacher-distilled encoder or a distilled-token count**. This conclusion comes from production history, not the D4 plan row:

- [`docs/data_sources.md`](../data_sources.md) proposes **XLM-R base** as a frozen representation teacher and a **2-billion-student-token** pretraining run, but explicitly identifies itself as a sourcing/training recommendation. It is not a completed distillation report.
- [`docs/benchmarks/prod_training.md`](../benchmarks/prod_training.md) documents supervised encoder/relation training: a planned **35,632,172-token SREDFM warm-start plus 7,126,435-token all-source consolidation**. The checkpoint after the first phase-2 update had **42,792,658 total delivered tokens** and `phase1_finished_at = 2309`. That delivered count includes the first phase-2 update; it is not an exact phase-1-only or distilled-token count.
- The same production history records EXP-004 importing step-5250 encoder/relation/diffusion parameters and Adam moments and **unfreezing the encoder**. Later A3/A4 records document architecture imports, not a new teacher pass.

Verified provenance is a supervised relation-training history inherited by A4. A completed teacher identity/revision, distillation objective, and distilled-token total remain **unverified**. Do not infer a 2B-token XLM-R history from the recommendation, or an exact zero from an absent run record. A5 imports the actual final-A4 encoder and adds no teacher run.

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

**Decision.** Low all-query coverage supports mention prediction directly. High all-query coverage with lower inventory coverage identifies retention/NO_RELATION loss; high endpoint coverage but low same-query pair coverage motivates the entity bank. These measurements set targets and later diagnostic priorities for the combined design, not a choice that removes its depth growth or ten rounds before the first pilot. NONE and zero-mass failures remain separate investigations; a Fact threshold cannot resolve them.

### (b) Simulate proposer quality in provided mode

Starting from gold mentions, drop **0%, 10%, 25%, 50%, or 75%** of unique mentions, then add fake raw-byte spans to target exact-gold-match precision **1.0, 0.75, or 0.50**. For achieved true-positive count `TP` and target precision `p`, add approximately `TP * (1/p - 1)` distinct non-gold spans. Record actual recall and precision after rounding, alias removal, and deduplication, not just the requested rates. Include the empty-bank edge case separately.

Use three fixed document-derived seeds per setting. Preserve the original text, complete evaluation gold, and relation denominator: dropping an input mention must not delete its gold relation from scoring. A true entity with no surviving mentions disappears from the input bank. Surviving true mentions keep their original cluster; fake spans form singleton entities. Use ordinary provided-mode candidate construction, including candidates involving fake entities; do not feed the source-rated gold pair list to inference.

Generate a documented mix of length-matched random spans and near-boundary shifts, respecting UTF-8 and document boundaries. Include a correlated-drop sensitivity check that removes all mentions of selected entities, since independent mention dropout is optimistic when entities have many aliases. Publish the independent-drop grid first and distinguish correlated results.

Measure **native proposed-style exact-span relation P/R/F1 versus achieved proposer mention R/P**, gold-entity coverage, pair coverage, number of mentions/entities, relation candidates, and document latency. Although the computational path is provided mode, predicted/fake banks must be scored by exact spans, not by trusting their IDs as gold identities. Unknown real mentions on partial sources are not proven false mentions: call precision against those annotations *gold-match precision*. Show annotation-relative mention precision separately on Re-DocRED.

**Cost.** The full grid is 5 × 3 × 3 = **45 provided episodes per document**, or 45,000 episodes on 1,000 rows. With a shared encoder the native eight-call grid costs `E + sum G(K_trial)`; otherwise the encoder is repeated too. A5's relation portion has seven calls at indices 4–10. A no-training sensitivity run for that portion needs the explicit embedding extension below, copying the last A4 row into rows 9/10: it is a labelled schedule-emulation diagnostic, not native A4 inference. It costs seven additional pair-query calls per bank; doing both lengths across the grid gives 90 episodes/document. It cannot be obtained by relabeling the last seven outputs of an eight-call run, whose retained state already saw an earlier call. Start with one seed in the relevant recall/precision region, then complete three-seed/eight-versus-seven-call comparisons; expand only if useful. Correlated dropout is additional work.

**Decision.** Find the lowest proposer recall/precision region improving final-A4 F1 by at least 0.03 absolute while retaining useful precision. If even a high-quality simulated bank does not help, stop before full continuation and inspect linking, pair construction, and supplied-endpoint behavior. The bank-off switch can isolate the cause after the combined/leave-one-out pilots. Oracle clustering is optimistic. Native eight-round provided F1 is not a forecast for A5's seven-call relation portion and newly initialized final-round embeddings; report schedule-emulation results separately.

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
| **B. Five-block encoder growth + mention head + ten-round chain** | More trainable source processing, direct mention supervision, three span rounds, then linked mentions feeding seven relation rounds. Identity insertion preserves the starting encoder function, not future F1. Target +0.03 F1 is an acceptance criterion, not a prediction. | Two new relay-attention blocks, two GDN-2 blocks at the existing size, one SwiGLU; H1/H2 once; O(U²) linking and seven pair-query rounds after three source-query rounds. Ten versus eight equal-sized calls alone costs 1.25×. Engineer-days are an assumption (per-block configuration, imports, rollout, mention head and tests; no new GDN-2 kernels). | **Recommended combined experiment**; compare its five-block addition against no growth at matched tokens, then the head/horizon leave-one-outs. |
| **C. B plus looped denoiser** | More within-round reasoning could improve relation inference after mention recall is adequate. There is no evidence it finds missing mentions better than B or beats spending the same compute on more B training. | 1–3 shared denoiser-block passes per round, extra training activations, unchanged encoder count; roughly 3–5 additional engineer-days plus a matched-compute control. | Defer until B meets the mention target and relation errors still dominate. |

The decision tree is: final A4 → coverage/proposer/Fact diagnostics → representative combined cost pilot → one combined quality pilot → no-growth, mention-head-off, and eight-round leave-one-outs → further H1/H2 comparisons only if useful → continuation and compute-matched A4 control. If memory/time is unsuitable, change physical batching without dropping supervision and remeasure. If quality/cost fails, retain A4 rather than add looping to an unidentified problem. Threshold tuning complements B but does not replace it.

## 4. Encoder growth and the shared mention predictor

### Exactly five new blocks, appended before the final readout

The current sequence in [`schedule.rs`](../../crates/dre-encoder/src/schedule.rs) is `L W N D F H W N D F H W N D F`. It already has **six attention-based token mixers**: one local softmax-attention block, two local/global relay-attention blocks, and three GDN-2 gated delta-rule linear-attention blocks. Do not describe GDN-2 as something other than attention or diagnose an absence of attention.

Append **`D H D H F_2048`** after original block 15, before the existing final readout:

`L W N D F | H W N D F | H W N D F | D H D H F_2048`.

This gives **20 blocks**, with exactly two new `LocalGlobalRelaySparse`, two new `Gdn2`, and one new `SwiGlu`. Alternating linear attention with relay softmax attention provides different mixing operations before a single final nonlinear feed-forward transformation. Appending preserves every original block index, the first LocalAttention, and `H_early` after block 5; the final readout uses the new block-20 streams with its original learned parameters. Interleaving inside the pretrained stack is not another A5 search axis.

Each new H uses the existing 512-wide, eight-head, 64-per-head, radius-128 local/global relay operator. It already includes the local ±128 attention served by L and adds global relay access; a new LocalAttention block is unnecessary. Replacing the original first L with H could change the imported function and is outside A5, at most a later experiment.

The two new GDN-2 blocks use the **existing GDN-2 size: 4 heads, key width 32, value width 64** (user decision, 23 October: the new mention head and ten refinement rounds are already large changes, so A5 does not also widen GDN-2). Keep the old three GDN-2 modules untouched. The new F has **`d_ff = 2048`**; the original three remain at 1024. There is no existing-SwiGLU widening switch in A5. A wider GDN-2 (8 heads, key/value 64) is a possible later experiment; it needs K=64 chunked-kernel specializations, configuration-driven reshapes and a 1024→512 output projection, so it is not part of A5.

### Per-block configuration is required implementation work

The new GDN-2 blocks match the existing ones, so the chunked kernels (`K = 32`, `V = 64`), fusion metadata and module reshapes need no change. The new SwiGLU does differ: [`Backbone15Config`](../../crates/dre-encoder/src/backbone.rs) currently clones one shared GDN configuration and one shared SwiGLU configuration into every block, so it cannot represent the original 1024-wide F alongside the new 2048-wide F. Add explicit serialized **per-block operator configurations**, validated against width 512 and the exact schedule. Native A5 records must state each block's dimensions. The explicit A4 importer expands old shared settings into the first 15 descriptors; normal loading remains strict. Update fixed schedule-length/three-SwiGLU checks, module inventories, and shape tests; do not delete the checks without replacing them with the new explicit configuration contract.

Initialize new relay and GDN-2 weights from the last compatible A4 module of the same kind, as values with **fresh IDs and zero Adam state**, not shared parameters. Initialize the new F normally at its new shape; it has no shape-identical A4 counterpart. The oHC wrappers make either operator initialization function-preserving at insertion, without fabricating old optimizer moments for new tensors.

### Parameter counts from the declarations

These are **exact calculations for the declared/default A4 dimensions**, checked against [`module_shapes.rs`](../../crates/dre-encoder/src/tests/module_shapes.rs), not a live checkpoint inventory. Encoder body here excludes the token table and token projection, but includes original operators, oHC wrappers, source/relay initialization, and both readouts.

| Component | Parameters |
|---|---:|
| Existing LocalAttention, one | 1,050,624 |
| Existing/new LocalGlobalRelaySparse, each | 2,101,248 |
| Existing GDN-2 (4/32/64), each | 1,364,872 |
| New GDN-2 (4/32/64, same as existing), each | 1,364,872 |
| Existing SwiGLU, `d_ff = 1024`, each | 1,572,864 |
| New SwiGLU, `d_ff = 2048`, one | 3,145,728 |
| Existing Wavelet, each | 806,952 |
| Existing Lngram, each | 2,888,192 |
| oHC wrapper, each | 33,299 |
| Original body, including 15 wrappers and shared initialization/readouts | **25,685,047** |
| Five new operators plus five wrappers | **10,244,463** |
| Resulting encoder body | **35,929,510 (+39.88%)** |

The added count is `2*2,101,248 + 2*1,364,872 + 3,145,728 + 5*33,299`. GDN counts include both directions, all gate/decay projections, convolution parameters, normalization, and the final concatenation projection; counting only Q/K/V understates them. The preliminary 15–20M body estimate is not supported by these declarations: Lngram alone contributes over 8.66M across its three modules. A wider new GDN-2 (8/64/64) would add 14,359,423 (+55.91%) instead and is deferred (see above). Confirm the actual checkpoint inventory before import; a differing source configuration requires recalculation, not silent use of these totals.

### Function-preserving oHC insertion and relay handling

[`OhcStage::write`](../../crates/dre-ohc/src/stage.rs) implements `X' = Q(X) X + gamma * b(X) * F(u(X))`. Defaults `gate_scale_init = 0.01` and `write_scale_init = 0.1` are nonzero. For **each of the five new wrappers only**, set:

1. `write_scale` (`gamma`) to exact FP32 **zero**.
2. Mixer-output columns **8..16** of its `[2048,16]` `gate_projection.weight` to exact zero, and all eight `mix_bias` values to zero. Retain the fixed nonzero `mix_scale = 0.01` so those columns can learn.
3. Keep the read/write projection columns, read/write biases and trainable scales, and stream normalization normally initialized. `write_gate_scale = 0` is not an off switch (`2*sigmoid(0)=1`), and `read_scale = 0` also leaves positive reads. Do not zero or reinitialize imported `StreamInit.scales/offsets`.

[`QuaternionPair::rotation`](../../crates/dre-ohc/src/rotation.rs) adds `(1,0,0,0,1,0,0,0)` to zero mixer logits. Its `1e-12` epsilon rounds away at one in FP32, so **Q = I exactly in FP32**. With finite operator outputs and zero gamma, each inserted block is the identity on its source streams. Zero gamma alone would be insufficient if Q still rotated them.

Keep the same **16 relays per document**, their original learned vectors/scales/offsets, and their document-indexed sidecar. Added relay blocks receive and update that same sidecar; do not initialize new relays at the appended group. The existing H-block code uses its oHC wrapper for **both source and relay writes**, so the identity settings preserve both. The non-relay GDN/F blocks leave the relay sidecar unchanged. With original blocks and readout parameters preserved, the final readout simply moves from after block 15 to after block 20. No additional relay slots or separate final-bank readout is needed.

The identity is not permanently dead: `dL/dgamma = <upstream, b*F(u)>` can be nonzero on the first update, and zeroed mixer columns/biases can receive gradients because their fixed scale is nonzero. Operator/read/write-branch gradients through the residual are initially zero while gamma is zero, then can learn after gamma changes. This one-update delay is deliberate. Do not also zero the operator output weights, which can leave both routes unable to start, or skip computing F at zero gamma during training: its value is needed for the gamma gradient. Nonzero gradients require a nondegenerate fixture; they are not guaranteed for every batch.

Production oHC is explicitly FP32. If its mixed path is enabled later, `write` casts to BF16: already-BF16-representable finite values may remain unchanged, but **a general FP32 input is not preserved bit-exactly through that cast**; signed-zero bits also need separate treatment. Do not extend the FP32 identity statement to arbitrary mixed inputs.

Required CPU equivalence test: hold every other policy at A4 (eight rounds, no mention/prior/bank change) and compare the original and depth-grown models on identical inputs/targets. Compare source/relay states, both encoder readouts, relation outputs, and the same scalar loss **within FP32 rounding**, using `abs(delta) <= 1e-6 + 1e-5*abs(reference)`; record bit equality where obtained. Original imported tensors/Adam entries and discrete metadata must be identical. Test nonzero first-step gamma/mixer gradients and operator gradients after gamma changes. The full ten-round/head-enabled A5 is intentionally not required to equal A4. These tests are requirements, not results.

### Physical memory and a representative cost pilot

**Supplied measured reference:** Spark pool backing peaks near **80 GB** at **8,192-token logical batches**, at roughly **184 source tokens/s**. These observations were supplied, not rerun. Repository [memory notes](../benchmarks/prod_training.md) distinguish pool backing from live tensor memory: a near-cap pool neither proves free headroom nor supports multiplying 80 GB by a parameter ratio.

The five new FP32 blocks require approximately **164 MB** for weights, gradients, and two Adam moments at 16 bytes per parameter, excluding allocation overhead. Activations are the larger uncertainty: the two new GDN-2 blocks have the same saved-state size as existing ones, and the new relay, GDN-2 and F blocks add their activations for the backward pass. Additional attention, head, and denoiser activations add to this. Zero-gamma initialization still computes F and retains the information needed for gradients.

After A4 finishes and correctness tests pass, time the combined design and unchanged A4 on the same representative committed sequence, including high-token/high-query documents: short warmup, then **at least 20 timed updates**. Separate cold compilation, synchronized median/p95 seconds/update, source tokens/s, physical shapes, union/entity/pair counts, live allocation if available, pool backing peak, system available memory, and optimizer/checkpoint/validation time. Do not remove expensive shapes from the measurement.

Keep 8,192 **logical** tokens/update. If necessary use 4,096-padded-token physical microbatches with accumulation, preserving all documents, queries, losses, and logical-batch normalization. Splitting must not become a candidate cap. Keep the existing approximately 80-GB pool ceiling rather than raising it to fit A5; target operating headroom only where a measured live-allocation metric supports the statement. Compare matched physical shapes separately. No full continuation is committed until this pilot gives a usable memory/time point.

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

New mention tensors are the scorer/normalizations, width embeddings, span-to-byte projection, two byte-query projections, two pointer-prior strengths, and 0/1/2 mention attention/feed-forward blocks. The five new encoder blocks and round-embedding extension are additional A5 parameters. Original encoder operators, circuit, output heads, and A3 machinery stay trainable and imported.

Ignoring small biases/normalizations and the width table, the specified H1 has about **1.85M / 3.70M / 8.98M additional parameters** at scorer widths 512/1024/2048. Each H2 residual attention/SwiGLU block adds about **2.63M** at source width 512. These are design calculations, not an inventory from an implemented model. The importer must report exact parameter names, shapes, counts, and initialization sources.

### Extending refinement from eight to ten rounds

Set **`refinement_steps = 10` and `max_refinement_steps = 10`**. The full split is **spans 1–3, relations 4–10**. The eight-round leave-one-out uses the same span interval and relations 4–8, isolating two extra relation calls. A 1–4/5–10 split is a later sensitivity check only if round-3 mention recall is still improving strongly, not another initial search axis.

[`denoiser.rs`](../../crates/dre-relations/src/denoiser.rs) sizes `step_embedding` from `max_refinement_steps`; [`remask.rs`](../../crates/dre-relations/src/remask.rs) independently fixes its decider embedding at eight rows, uses `REFINEMENT_ROUNDS = 8`, and increments retained age by 1/8. Extend **both** tables from 8×512 to 10×512: keep rows 0–7 exactly; initialize rows 8/9 as independent copies of original row 7. This adds **2,048 weights** across the tables. Append zero moment rows, preserving old moment rows, parameter IDs, and each tensor's existing Adam counter; the appended rows share that tensor's bias-correction counter. New standalone encoder/head parameters instead start with fresh IDs and zero moments/counters.

Use one explicit recorded horizon throughout scheduler, decider, training, extraction, diagnostics, calibration-policy hashing, and import. Replace round-sized fixed 8/7 accumulators and loops in `production_query.rs`, `production_remask_targets.rs`, and callers, not unrelated eight-category output arrays. Retained age advances by 1/10 in full A5 and 1/8 in its ablation; document this changed feature distribution.

Keep A3 taken-action semantics and eta/temperature settings. Reveal visibility progresses on each field's active interval: three span calls, seven relation/evidence calls, with hidden fields masked; the eight-round ablation has five active relation calls. Genuine provided A5 uses ten active relation calls. Pair rows still begin at **global round index 3** (one-based round 4); do not restart their step embeddings after the bank transition.

Proposed mode has span outcome targets on 1→2 and 2→3, pair outcome targets on 4→5 through 9→10, none across the layout-changing 3→4 transition, and none after 10. Thus there are **ten acceptance opportunities across the two layouts and eight within-layout outcome opportunities**, with field masks. A ten-call single-layout provided/bank-off episode has nine outcome opportunities. Match RNG keys, target eligibility, ages, and terminal readouts to the recorded horizon; do not invent an eleventh proposal.

Ten versus eight equal-sized calls is **1.25× denoiser-call work** before encoder/head cost. Here the two added calls are pair-query calls, increasing that portion from five to seven (**1.4×**), while source-query calls stay at three. Measure actual per-part cost; do not multiply encoder work by 1.25. Extra outer refinement is distinct from candidate C's inner shared-weight loops.


## 5. One mentions-first chain

The prior/reveal schedule formerly called 2b and the bank path formerly called 2a form **one architecture**, combined with encoder growth and ten rounds. The layout changes after round 3: source queries receive three calls and new pair queries seven. This changes A3's old invariant that each query receives all eight calls. Eight rounds remains a named leave-one-out, not the full A5 setting.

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

This transition freezes the linked endpoint bank for rounds 4–10. There is no hidden late mention rewrite or extra linking pass. A3 protects the earlier answers while the provided computation holds the resulting endpoints fixed. The bank-off diagnostic keeps fully editable source-query endpoints.

### Rounds 4–10: resolve relations with the predicted bank

Use seven actual provided-path relation calls at global round indices 4–10, with the same cached source banks, A4 circuit, and A3 relation/evidence acceptance and outcome-trained remasking. Endpoints receive no replacement action. Apply Fact/Duplicate heads and hard ontology rules to final candidates. Empty/one-entity banks produce no relation candidates under the current planner, not a gold fallback; skip useless pair denoising when the plan is empty.

The external mode remains **proposed entities**: users supply only text. An internal predicted bank is not gold. Native scoring matches exact predicted spans; reports/calibration/selection must not label this gold-provided mode or borrow gold IDs/types. Genuine externally provided A5 uses ten relation calls; native A4 remains at eight. Report a separate eight-call A5 provided diagnostic for equal-call-count quality comparison, and label the seven-call schedule-emulation sensitivity result separately.

### Training and losses by computation

Mix gold-bank and **actual predicted-bank** inputs to rounds 4–10: a deterministic 50:50 mix for the first 1M continuation tokens, then 25:75. These assumptions are shared by H1/H2. Train the enabled head and execute the first three span rounds; only designated gold-bank episodes substitute gold at the round-3 transition. Never inject missing gold mentions into predicted episodes. The mention-head-off pilot keeps this mixing rule and uses retained-query mentions alone for its predicted bank.

| Computation | Supervision and action targets |
|---|---|
| Once per document | Section-4 mention BCE and conditional byte loss, with source-specific weights. Compute it once, not ten copies; omit only in the mention-head-off pilot. |
| Span rounds 1–3 | Known query endpoint/byte targets, BoundaryPairScorer loss, existing Re-DocRED all-mention coverage loss, and A3 span acceptance/replacement targets. Full relation/evidence/Fact/Duplicate losses are off with the reveal schedule; no full five-field coupling loss is invented for an unknown relation. |
| Span transitions 1→2 and 2→3 | Taken-action keep/remask outcome targets on known span fields. No span outcome target crosses the query-layout change after round 3. |
| Union/linking once after round 3 | SameEntityLinker loss only on known identity pairs. Unknown partial-source pairs remain unknown. |
| Pair rounds 4–10 | Known relation/evidence targets, A4 coupling loss where the supplied/target combination is known and consistent, Fact/Duplicate targets, and A3 relation/evidence acceptance/replacement. Predicted supplied endpoints do not become gold span targets. |
| Pair transitions 4→5 through 9→10 | Taken-action relation/evidence keep/remask outcomes on the same pair rows. No action/outcome after 10 and none across the earlier layout change. |

Normalize losses over eligible rounds/known targets per document, not an undifferentiated mixture of three source-query and seven larger pair layouts. Use stable matching within each layout and fresh pair matching after the transition. Record unavailable gold relations due to proposal/linking failures; do not turn them into NO_RELATION. Match raw annotations and marginalize legitimate aliases. Arbitrary fake/unmapped pairs on partial sources remain unknown.

Selection and clustering are discrete. Relation gradients can reach selected source features, but top-K/connected components do not provide a differentiable path to omitted mentions or link decisions. Direct mention and known-pair linker losses train those choices. Cache source tensors so all differentiable losses share one encoder graph.

### Compute and ablations

For Q source queries, U union mentions, and E predicted entities, the proposed-path cost is:

`one 20-block encoder + one H1/H2 + 3 * source_query_round(Q) + link(U) + pair_plan(E) + 7 * provided_pair_round(E*(E-1)) + final output decisions`.

Each round includes source reads, graph mixing, applicable heads, and A3 decisions. Span enumeration is O(TW), linking O(U²), and relation candidates O(E²). Union size is not head K. Chunking reduces peak storage, not total work. Report per-round slot count, linking time, encoder/head time, seconds/update, and peak storage. Three plus seven differently sized calls are not iso-FLOP with eight A4 calls.

Initial leave-one-out switches are **growth off** (original 15-block encoder), **mention head off** (no H1/H2, head loss, prior, or head top-K; retained spans alone enter the bank), and **eight rounds** (three span plus five relation calls). Keep other full settings fixed and compare both token exposure and measured compute. Retain the following component switches for later diagnosis, not an initial factorial:

- **`prior_on = false`:** still compute/train the head and include its top-K in the union, but add no mention prior to pointer token logits. Everything else stays fixed.
- **`schedule_on = false`:** allow relation/evidence proposal, feedback, retention, and their known losses during source-query rounds 1–3 as in A4. Keep the same round-3 union/bank transition. Early relation records influence span refinement but are not copied into new pair rows; initialize those relation/evidence fields empty in both settings. This measures delayed relation feedback, not an undocumented change in call count.
- **`entity_bank_on = false`:** do not link/change layouts for inference; continue the same A3 queries through rounds 4–10 with revisable retained spans. The enabled head remains trained, and prior/reveal switches keep their meanings. Union coverage remains diagnostic.

Run the full design once, then the three growth/head/horizon leave-one-outs, all from the same A4 weights and data order. Inference-only switches are distribution-shift diagnostics, not trained-component evidence. Prior-off, schedule-off, and bank-off training comparisons require a separately justified budget. Switches off do not reproduce unchanged A4 if encoder growth, horizon, or auxiliary losses still differ: keep a genuine A4 continuation.

The existing paired-comparison utility expects identical query policies. A4-versus-A5 reports must explicitly support changed candidate policies while retaining identical cohort identities and scoring, rather than conceal the difference.

## 6. What the two papers do and do not support

### Hierarchical Masked Diffusion Language Models

[HMDLM, arXiv:2610.29255v1](https://arxiv.org/html/2610.29255v1), sections 3–4, Algorithms 1–2, and Appendices A–F, was read in full. Its positions carry hierarchy assignments. It predicts a hierarchy-level distribution in a first pass, then predicts tokens conditioned on sampled levels in a second pass. Level-specific noise schedules reveal higher-priority positions earlier. Learned levels use a relaxed/Gumbel-Softmax route; fixed linguistic hierarchies and learned hierarchies are distinct experiments. Its simplified training/sampling formulation drops particular posterior/weight dependencies, which the paper itself discusses.

For A5, mention fields are level 0 and relation is level 1. The head supplies direct gold-mention supervision before relation resolution; its scores guide three query rounds, then retained spans join head proposals. The linked bank conditions relations in **rounds 4–10**. The earlier eight-round formulation used 4–8; the extension is an A5 design choice, not a horizon established by HMDLM.

**Fixed field levels need only a schedule.** We already know which fields are mentions and which are relations; a learned hierarchy classifier, per-token latent level, Gumbel sampling, and the paper's entire variational objective are unnecessary for this experiment. Do not call the mention head a learned hierarchy classifier. Its purpose is to predict spans, not to rediscover that subjects and objects precede relation classification.

The paper's evidence is useful but mixed: it reports 140B-token experiments, improvements in MAUVE and zero-shot NLL-classification tasks, but no perplexity win over autoregressive models and a 360M hierarchical model matching a plain MDLM rather than uniformly exceeding it. It also uses NLL-estimator/sample-count choices and a later NLL evaluation correction. This supports testing semantic ordering, not predicting an extraction F1 gain at roughly 100M tokens. A5 uses A3 correction within each query layout; its frozen bank after round 3 is an additional engineering choice not established by HMDLM.

### Looped Uniform Diffusion Language Models

[Looped Uniform Diffusion Language Models, arXiv:2610.30066v1](https://arxiv.org/html/2610.30066v1), including Appendices A–H, was read in full. It repeats a small early Transformer block within each denoising step, shares weights, samples training loop counts with a distribution biased toward small values, and uses depth-aware initialization/learning-rate scaling. Its strongest two-block configuration repeats the first two layers; repeating more layers is not uniformly better.

The main models use a 24-layer, 355M-parameter backbone, up to 8 sampled loops, and 131B tokens, not a small extraction run. At the same approximately 1.86e20 training FLOPs, Table 1 reports NLL bound **4.45 → 4.35** for UDLM versus two-block looping. Appendix B reports average forward cost roughly **1023 → 1140 TFLOPs**, about 11.5% more, with the fixed compute budget obtained by stopping the looped run earlier. The paper explicitly favors the cheaper two-block variant over a larger-loop block. Its data-scaled standard UDLM reaches essentially the same aggregate multiple-choice accuracy as two-block looping: **42.14 versus 42.13** in Table 2. Latency generally follows total block passes; larger inference loop counts are not free reasoning.

The most relevant transfer is **weight-shared iterative computation**, not its language-model uniform-noise objective or its scaling-law numbers. Our A3 remasking already makes accepted answers revisable, which is closer in this respect to uniform diffusion than to absorbing masked diffusion; it is not mathematically the same forward process. Looping the document encoder cannot create per-round source reasoning because the encoder is cached once. If C is tested, loop the denoiser's **early source read → graph mixer → final source read**, passing the updated hidden state into the next inner pass, with the same source key/value caches. Reinitializing the same query and recomputing the same block would not be a meaningful loop.

Use 1–3 passes per outer round, initially sampling probabilities **0.65/0.25/0.10** (assumed, mean 1.45). Make one outer proposal/retention/remasking decision after the final inner pass, retaining **ten outer rounds**. Evaluate fixed counts 1/2/3. Do not multiply A3 acceptance decisions or change its outcome-target meaning silently.

Separate cost as `grown encoder + mention/linking + 3*(source-query setup + loops*source-query block + heads) + 7*(pair-query setup + loops*pair-query block + heads)`, not all FLOPs times loops. Compare C against B trained longer at matched measured training compute, with inference compute separately reported. Recurrent activation storage, backward cost, graph construction, and different query counts around the bank transition matter.

Critical limitations of the paper's evidence are same-family UDLM baselines rather than a decisive comparison with untied deeper networks or other diffusion families; some NLL gaps are small relative to its sampling-error bars; repeated NLL evaluations are not independent training-seed replications; and diffusion-MCQ estimators are methodologically sensitive. Its fixed-iteration curriculum ablation is not the main iso-FLOP comparison. GPT-4.1 proxy likelihood scores and the synthetic reasoning toy are supplementary rather than strong evidence for downstream factual extraction. It is a credible efficiency idea worth a matched-compute experiment, but not evidence that C should precede mention coverage work here.

## 7. Training, selection, and rollback

### Import final A4, not an intermediate champion

Use an explicit A4-to-A5 import, analogous to the existing `--import-v3` path in [`production_import.rs`](../../src/train/production_import.rs). A proposed `--import-v4` interface is **not implemented by this document**. Keep ordinary native loading strict and create a separate destination bundle; do not reinterpret an A4 record as A5.

Preserve all original encoder operators/readouts, circuit/output heads, A3 parameters/IDs, and Adam state. Append five separately identified blocks with the specified identity oHC initialization, add mention parameters, and widen both round embeddings as in section 4. Report copied initializations, zero new moments, and the resized embeddings' preserved Adam counters. Preserve loader/source-token counters, and record a separate continuation LR schedule without rewriting A4 history. Do not reuse stale calibration or policy checksums.

### Pilot order, token budget, and revised time estimate

All budgets and slowdown factors here are **assumptions**, not consumed work or measured A5 throughput. The older 64M-token planning total and any approximately four-day extrapolation are superseded: five added blocks and two extra rounds must be measured before a long continuation.

1. After final-A4 diagnostics and CPU correctness tests, run the representative cost pilot: **five-block addition, H2 with one layer/width 1024, ten rounds**, versus unchanged A4 on the same sequence. Stop before quality allocation if it cannot meet the existing pool ceiling, produces invalid outputs/gradients, or costs too much for a fair comparison.
2. Train that **combined configuration once for 1M source tokens**, then three independent **1M-token** leave-one-outs: **no growth**, **mention head off**, and **eight rounds**. All start at identical final-A4 weights/loader position with the same seed/LR rules. This is **4M pilot tokens**, not a factorial. The required depth comparison is the exact five-block addition versus no growth at matched tokens, reporting mention recall/precision, proposed F1, and seconds/update; show common-compute checkpoints too.
3. If useful, add a **1M-token H1 counterpart** (zero mention attention layers, width 1024; full depth/horizon unchanged). This completes the first H1/H2 pair. Expand widths/layer counts only for an ambiguous or worthwhile capacity question, at most nine head settings. Do not add further encoder groups, replace the first LocalAttention, or widen existing SwiGLUs in this search.
4. Select using **1,000-row validation mention recall/precision, proposed F1, seconds/update, and training seconds**. Report union/link/entity/pair counts. Prefer the quality/compute knee; uncertain one-seed rankings need separately budgeted repeats, not confident guesses. Native216 is historical context; native test stays closed until final selection.
5. Continue the selected full configuration to **20M additional source tokens from final A4**, including its pilot tokens. Evaluate at 1M, 5M, 10M, and 20M; stop at 10M if neither coverage nor proposed F1 is moving usefully. The selected endpoint would be **132.2M** if A4 finishes at 112.2M. The principal comparison retains all three requested changes; promotion depends on measured benefit, not an assumption each must help.
6. Train a genuine unchanged-A4 continuation with the same data order/imported-tensor LR schedule. Report equal-token and equal-compute results. Reserve **20M tokens minimum, up to 60M** for compute matching. Actual required tokens follow measured compute. If the selected full model costs more than three times A4 per token, reassess before full continuation rather than call an underfunded comparison iso-FLOP.

The combined run, three leave-one-outs, and H1 counterpart use **5M** pilot tokens; taking one winner from 1M to 20M adds 19M, for **24M B-side tokens**. At maximum, nine head settings plus three leave-one-outs use 12M, plus 19M continuation = **31M B-side tokens**. With 20–60M unchanged-A4 tokens, totals are **44–84M initially planned** or **51–91M at maximum head search**. Count timing-pilot exposures, reruns, seed repeats, and further component/loop experiments separately.

**Illustrative elapsed-time calculation, replaced by pilot measurements:** using the supplied ~184 tok/s as an optimizer-throughput reference gives about **44.5 s per 8,192 source tokens** and **1.51 h per million tokens** for A4. Assume the combined design costs **1.5–2.5×** per token after growth, head, ten rounds, and changed pair counts: approximately **67–111 s/update** and **123–74 tok/s**. This is not measured; a large predicted bank may exceed it. A rough **+40% encoder-compute** hypothesis is likewise only an assumption; parameter count is not FLOPs.

Under that assumption, 24M B-side tokens plus an A4 control compute-matched to the selected 20M-token arm needs roughly **100–166 optimizer-hours (4.2–6.9 days)**. An illustrative 20% allowance for validation/checkpoints gives **5.0–8.3 days**; the maximum head search gives roughly **5.8–9.6 days** with that allowance. These are conditional arithmetic, not completion promises. Expensive proposer simulation, compilation, extra diagnostics, and repeats are additional. Replace the 20% allowance with measured evaluation cost and do not commit the full run from these estimates alone.

Proposed continuation rates are 1e-5 for imported tensors and 1e-4 for new encoder/head tensors, with a 0.5M-token warmup and decay to one tenth by 20M. These are untested, not inferred A4 settings. New zero-gamma wrappers must have a trainable LR and not be omitted by an imported parameter-group list. A4 control uses the same imported-tensor schedule. Keep source mixture, tokenizer, numerical rules, and known-label semantics fixed; count source tokens once, not per round or encoder block.

### Success criteria

Set these criteria before fitting capacity/threshold choices. They are acceptance targets, not expected outcomes:

- On the common 1,000-row native validation, proposed F1 is **at least 0.25 and at least 0.03 above final A4**, and improves by at least 0.02 over the compute-matched unchanged-A4 continuation. The paired document-cluster bootstrap lower bound for F1 improvement over final A4 must be above zero. Report the selected 216-row subset separately without claiming it is independent validation.
- Proposed recall rises by **at least 0.04 absolute** over final A4, with precision no more than 0.05 below final A4 under the same threshold-selection procedure. Report unscored emissions so partial-label precision cannot hide a proliferation of fake spans.
- The mention predictor and merged bank reach the recall/precision region required by the simulated-proposer curve; provisional targets are **at least 0.75 exact raw-mention recall at at least 0.50 annotation-relative precision on Re-DocRED**, plus at least 0.10 absolute improvement in merged-bank mention recall over final-A4 all-query recall. Report head-only, retained-only, union, linked-bank, and output inventories with the same unique raw-gold-span denominator. Their origins differ; none is silently renamed the old `span_recall`.
- Gold-provided F1 does not fall by more than 0.01 at equal eight-call diagnostic settings; also report A5's ten-call provided result/latency. Hard-rule validity, UTF-8 grounding, and document isolation remain unchanged. Select depth/head capacity on quality/cost, not higher mention recall at unacceptable relation F1 or training cost.

If final A4 already exceeds an absolute target, relative criteria still apply. If quality/cost fails, retain A4 and inspect growth/head/eight-round leave-one-outs before funding further prior/schedule/bank diagnostics. Do not relax criteria after results. Native test follows final checkpoint/configuration/calibration selection; no depth, width, horizon, switch, or threshold search uses test.

Rollback means loading the untouched final-A4 bundle and its own policy/configuration. Keep experimental artifacts separate. No implicit import back to A4, no overwrite of its checkpoint, and no automatic production switch. After policy or weights change, fit any calibration anew and record its validation fitting scope.

## 8. Implementation work and required CPU tests

This document changes no Rust code. Implementation covers the explicit 20-block schedule and per-block dimensions, identity oHC insertion, the mention head, two extended round embeddings, horizon-sized targets/diagnostics, cached-source extraction, predicted banks, mixed known-label training, strict import/parameter inventory, and policy/calibration IDs. The new GDN-2 blocks reuse the existing kernels. H1/H2 remain one code path.

Required tests before any GPU trial:

- **Depth identity/import:** compare original versus appended five-block source/relay states, encoder banks, relation outputs, and the same loss at fixed A4 policy within the stated FP32 tolerance. Verify unchanged old tensors/Adam entries, first LocalAttention, old FF widths, readouts, source/relay initialization, and fresh new-block IDs/state. Check zero gamma/mixer settings, first-step gamma/mixer gradients, later operator gradients, packed documents, and BF16 casting separately.
- **Per-block configuration:** mixed old/new block dimensions (1024-wide original F, 2048-wide new F) build, import and round-trip; the two new GDN-2 blocks reuse the existing 4/32/64 kernels and pass the existing GDN-2 oracle tests unchanged.
- **Ten-round extension:** preserve original eight embedding/moment rows, initialize two independent copies of row 7 with zero moment rows, preserve counters, and round-trip horizon metadata. Check new-row gradients, 1/10 versus 1/8 ages, visibility intervals, reproducible exploration after resume, final loss/readout, and zero targets for unknown or untaken actions.

- All-query coverage fixtures with a valid span in a retained-NO_RELATION row, zero-mass row, one-NONE-role row, Fact-rejected row, and duplicate-removed row. Existing inventory recall is unchanged by Fact threshold alone; the new all-query count includes excluded rows where a real span exists.
- Native FN buckets still sum to FN. Threshold replay updates duplicate/hard-rule decisions correctly and never supplies a fake probability for an excluded row.
- Enumeration oracle for every span through W, packed-document separation, width-tail accounting, nested/overlapping mentions, deterministic top-K ties, empty banks, and byte-alternative/ranking losses. Exact-offset union deduplication preserves head/retained provenance; retained spans omitted by head top-K remain present without a second cap.
- Multilingual in-piece offsets, composed/decomposed text, repeated token covers, invalid UTF-8 boundaries, zero-width spans, and unchanged source bytes. No snapping or inferred text repair.
- H1 as exactly the zero-extra-layer setting; one/two layers have the same scorer path. Dense-small attention/gradient oracles, dirty-padding tests, and no cross-document attention. Nonzero mention-loss gradients reach encoder and byte projections.
- Re-DocRED known negatives versus zero negative weight for unknown RED-FM/SRED-FM/KLUE/WebRED spans; positive-only batches, empty complete documents, equivalent gold byte representations, and normalized mixed-source loss.
- Predicted linking, missed/merged/split entities, alias matching, fake mentions, and gold/predicted mixtures. No gold mention injection or gold ID advantage in proposed mode, and no unrelated pairs made negative.
- Exactly one encoder/head pass; three span plus seven pair rounds; correct new-row initialization and no outcome across 3→4. Proposed mode has ten acceptance/eight within-layout outcome opportunities, single-layout provided mode ten/nine, and none after 10. The eight-round ablation uses three-plus-five with its own terminal/outcome counts. Test growth/head/horizon switches, later component switches, fixed bank after round 3, and equal-eight-call provided diagnostics. If C is implemented, test inner-loop state carry.
- Import preserves old tensors/Adam IDs/state, adds only declared parameters, restores loader/token counters, rejects incompatible shapes, and round-trips new config/policy metadata. A4 rollback remains strict and untouched.
- Paired reports preserve document identities, distinguish candidate-policy changes, retain unknown-output counts, and separate 1,000-row selection from the historical 216-row view.

Tests listed here are requirements, not tests run for this documentation change.

## 9. Risks and unresolved measurements

- **Coverage is still unmeasured across all queries.** The 0.482 statistic does not answer that question, although its pre-Fact nature is established from code. Final-A4 metrics and the contribution of excluded rows remain prerequisites.
- **Pipeline errors can become fixed observations.** Wrong spans/merges after round 3 lose relations even at good mention F1. Oracle clustering is optimistic; measure learned linking and pair coverage. Seven bank-conditioned relation calls, ten provided calls, and A4's eight calls are different computations.
- **Partial labels limit precision estimates.** Released FM entity lists are not proven exhaustive; positive-only learning can inflate candidate counts. Re-DocRED is the sole current closed-world mention source, and its English/domain distribution may not transfer equally to other languages.
- **W, byte alternatives, threshold, and K limit the head proposal stream.** Inventory each separately and show how many misses the retained-query stream rescues. The union has no second cap, so its extra recall can increase linking/pair work. The historical proposer lost many mentions to ranking/caps; a larger head is not evidence those problems disappeared.
- **Quadratic linking/pair work can erase the benefit of one-time mention computation.** Measure end-to-end time and peak storage, not just scorer parameter count or one head's forward time.
- **A4 already couples endpoints and relations.** The reveal schedule removes early relation feedback that may sometimes locate mentions. HMDLM does not settle this trade-off, nor prove that changing query layouts after three calls is better than eight jointly editable calls.
- **The first H1/H2 difference may be small.** Use 1,000-row validation and paired intervals; expand the search only when the result warrants it. Parameter count and model size are not selection criteria by themselves.
- **Depth, extra rounds, looping, and training longer compete for compute.** Neither LM paper establishes a gain here. Identity initialization preserves only the starting encoder function, not quality or memory cost. Wider GDN-2 is deferred; it would need native forward/backward kernel work and tests.

Supplied A4h metrics and ~80-GB/~184-tok/s observations were accepted as measured evidence, but their artifacts were not opened. Final-A4 results, all-query coverage, W/K inventories, the proposer response surface, live-checkpoint parameter inventory, identity/gradient results, and A5 throughput/gains remain unmeasured. Teacher-distillation provenance is unverified; proposed XLM-R/2B-token work is not a result. No training, tests, GPU/remote access, run-directory inspection, code change, or commit was performed for this design.
