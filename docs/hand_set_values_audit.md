# Hand-set values and deferred decisions in the code

Audit of 2026-12-08/09 on branch `h165-learned-keep-network`. Every non-test Rust file was read by one of five readers (relation head, circuit, training and configuration, extraction and evaluation, the other crates). Nothing was compiled or run. Two stretches were scanned for literals rather than read line by line: `src/train/production_gold_likelihood.rs:166-298` and `src/train/checkpoint_conversion/migrate.rs:1030-1334`; kernel index code in the encoder crates was searched for numbers only.

The rule being checked (`AGENTS.md`): every threshold, count, rate, size and strength is learned, derived from a quantity the method computes, or taken from a source paper with its citation; a placeholder is a defect; no comment may postpone a decision.

## Totals

592 rows.

| Verdict | Rows |
|---|---:|
| Hand-set, no basis | 251 |
| Derived | 74 |
| Learned (the number is an initial value) | 62 |
| Numerical (epsilon, tolerance) | 59 |
| Paper value | 53 |
| Safety cap | 43 |
| Hand-set, deferred (code or documents say so) | 11 |
| Fitted once, frozen in source | 11 |
| Marker rows without a verdict | 28 |

By class: architecture 129, safety cap 82, initial value 76, numerical 65, output 59, data 44, optimizer 40, evaluation 37, objective 29.

## Deferred decisions found (all must go)

| ID | Where | What | Words that defer it |
|---|---|---|---|
| T24, X06 | `src/config.rs:179-189`, `src/extract.rs:694-695,738` | `readout_trajectories`, was 4 (every fact probability 0, 0.25, 0.5, 0.75 or 1), now 8 | Settled 2026-12-09 by the stated rule (`experiments/tools/trajectory-stability.mjs`, H165 fitted bundle, 10 validation documents, 3 seeds): mean agreement F1 0.270, 0.423, 0.487, 0.642 for R = 1, 2, 4, 8; the rule picks 8. Agreement was still rising at 8, so it is the largest R measured, not a plateau. The former words "kept until that runs on a trained checkpoint (pending)" are gone from the code |
| X81 | `scripts/joint_run.ts:523` | `DRE_NATIVE54_TRAJECTORIES` is set for validation ("R = 1") but no Rust code reads it | dead setting |
| H71-H73 | `crates/dre-relations/src/slot_born.rs:137-156` | noise level halves each call; at most `n_hat + 1` slots open per call | "design choice" (R11, R26); documents: "hand-chosen placeholder" |
| H104, T28 | `span_prior.rs:26-27`, `src/config.rs:203` | widest mention span, 28 tokens | `AGENTS.md`: "left for the owner" |
| T108 | `src/train/production_loop.rs:82` | row capacity 512 tokens / 256 slots | `AGENTS.md`: "left for the owner" |
| T127 | `src/train/production_query.rs:338-340` | each document reserves `max_slots` in packing | "until the query pass has its own planning and replay limits" |
| H41 | triplet_head.rs:303-406 | keep network | four vector blocks of h (each RmsNorm) and the spans' product and difference formed inside; five kinds of scalars (17, 10, 17, 6, 5 = 55 inputs) each widened by two GELU layers to 256 (H170); digest 6h+5x256, 1024, 512; GRU cell 512; [state, other slots' mean state, digest] 1536, 512, 512, out 5; decision output layer and initial state zero-init | Which hidden fields a reverse call keeps. | architecture / initial value | Comment: "Zero logits keep nothing on an ordinary call until the network is fitted (`keep_fit`)" | hand-set, deferred (quote: "until the network is fitted") | Same failure shape as the 0.05 case: until `keep_fit` runs, nothing is kept. Fit lives outside this slice. Sizes: H17, H18. |
| T56 | `src/train/count_fit.rs:46-48` | pooled dropout 0.5 | "judgement" |
| X14 | `src/extract.rs` (Simplification X14) | "finite R-trajectory pooling stands in for integrating the final document law" | "stands in" |
| C: `chain_queries.rs:119` | | "currently allocates all five normaliser rows" | "currently" |
| all slices | | 73 `Simplification` markers; those tagged "design choice" are not forced by a task fact | listed per slice below |

## Values most likely to distort the model silently

1. Relation soft-mask scale starts at 1e-6 through a sigmoid (`triplet_head.rs:132`): measured weight 2.4e-6 on H163 updates 12304-12341, so a guessed relation is effectively not fed back to the next call (D3).
2. `gradient_clip_norm = 1.0` (`src/config.rs:117`): 362 of 362 H163 updates clipped, median scale 0.0086, beside the `1e-2` floor on the inverse-noise weight (`production_triplet.rs:50`) that allows a weight of 100.
3. `readout_trajectories = 4` (above).
4. Level halving and the `n_hat + 1` opening cap (above): they set how many slots open per call and when a document stops.
5. `validation_per_shard = 2`: the checkpoint judged "best" is chosen from two documents per shard; the 12-document validation has two exhaustive documents.
6. `SolverLimits` 10 slots / 65,536 assignments (`factor_constraints.rs:111`): decides when the exact ontology search gives way to a greedy choice of surviving facts.
7. The last allowed call and `max_slots` (`extract.rs:838-853`): reaching the call ceiling keeps every hidden field at once without the keep network.
8. Circuit size and schedule: 1024 states with no sizing basis; `gate_groups` 32, step sizes and accumulation counts taken from language-model text diffusion.
9. Encoder: attention radius 24 (config refuses any other value); HOLA memory 64 positions and 256-token span asserted in the kernel; 16 relay slots hard-coded in more than ten places with the last write starting at Normal(0, 1e-3); Lngram routes 64 where the paper's rule gives 160.
10. Training data: 512-token cap silently drops longer documents; source mix 35/20/20/15/10, SREDFM language cap 0.15 and confidence > 0.75 have no rule.
11. Frozen count prior (`slot_born.rs:312-337`): fitted numbers in source; KLUE and WebRED terms are initial guesses; an unknown language is a hard error.
12. Soft-evidence cap 9 (`triplet_head.rs:1261`); code starts κ at ln 2 while three documents say 3.

## Code and documents disagree

Listed in the encoder slice (eight places, including `decay_scale`, Lngram smoothing dilation, Kron output initialisation, stale 512 widths) and in the head slice (κ start). `ProductionOptions` defaults `warmup_steps` to 500 while `OptimizerConfig` says 100.

## Unused code found on the way

`dre-gpu-check` (no crate depends on it), `dre-text/src/bin/query_distribution.rs`, the causal path of `dre-grassmann-flow`, `FINAL_BANK_STAGE` in `dre-encoder`, `DerivationThresholds` in `factor_constraints.rs`.


---

# Slice: head

### Audit H: crates/dre-relations/src (all non-test files except `chain_*`, `coupled_revision.rs`, `factor_constraints.rs`)

Rule used: `AGENTS.md` lines 27 and 51 (no hand-set numbers: learned, derived from a computed quantity, or a cited paper value; placeholder = defect; deferring comments unacceptable). Line 36 of `AGENTS.md` names the "placeholders to be set from a trained checkpoint": dependence threshold (0.05, now replaced by the keep network), calls per block (8), trajectories per document (4); none of those three lives in this slice. Line 37: slot count 256 and span width 28 are "measured ... and left for the owner"; the span width reaches this slice only as `SpanPriorConfig.max_width` (no default in code).

### Files read (line counts include the `#[cfg(test)]` tail, which was not audited; all non-test code was read)

| File | Lines | Notes |
|---|---|---|
| lib.rs | 51 | module list only, no values |
| count_features.rs | 215 | |
| cube_address.rs | 60 | address-width selection only |
| document_product.rs | 357 | kernels + bucket rule read |
| failure.rs | 56 | enum of failure kinds, no values |
| field_state.rs | 1030 | |
| graph.rs | 205 | |
| graph_attention.rs | 698 | kernel + launch code read; tests from line 526 skipped |
| learned_output.rs | 242 | |
| ordered_field_oracle.rs | 392 | NOT production: pulled in only by `chain_oracle.rs:675` which is `#[cfg(test)]` (lib.rs:19). Skipped as test code. |
| plan.rs | 125 | |
| pointer.rs | 840 | tests from line 659 skipped |
| read.rs | 294 | tests from line 47 skipped |
| relation_domains.rs | 153 | no numeric values at all |
| same_entity.rs | 1228 | tests from line 739 skipped |
| same_entity_features.rs | 211 | kernel + CPU oracle |
| slot_born.rs | 761 | tests from line 404 skipped (read for the constants they pin) |
| span_band.rs | 1435 | non-test part is lines 1-1043; kernels read, lines 384-1043 scanned for literals |
| span_prior.rs | 566 | tests from line 420 skipped |
| sparse_global_attention.rs | 250 | |
| triplet.rs | 46 | |
| triplet_head.rs | 1583 | tests (`triplet_head_tests.rs`) not read |

Test files (`*_tests.rs`, `gelu_gradient_tests.rs`) and the excluded files are out of scope.

Reading note on the numbers in the table: widths below assume the code defaults (`hidden=512, heads=8, head_dim=64`).

### Table of hand-set values and deferred decisions

Class: output / architecture / objective / optimizer / initial value / safety cap / numerical / data / evaluation.

| ID | File:line | Name / literal | Value | What it controls (plain words) | Class | Stated basis in code or docs | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| H01 | count_features.rs:65 | `p>0.5` in `state_measures` | 0.5 | A slot counts as "in the answer" for the count network only if its fact probability is above one half. | output | Module doc lines 6-8: "more likely a fact than EMPTY (P(EMPTY) < 1/2)"; marker R09 (line 63) | derived (most-likely-state rule: fact vs EMPTY) | A hard cut that throws away uncertainty; the code's own R09 note admits "ignoring uncertain/partial duplicate evidence". Feeds the count network inputs 0-5 (`answer_slots`, `answer_expected`). |
| H02 | count_features.rs:63 | `Simplification R09 (design choice)` | marker | Hard 0.5 count and duplicates counted only among fully revealed tuples. | output | "design choice" | hand-set, no basis | See H01. |
| H03 | count_features.rs:84 | `COUNT_GROUPS` | 6 | Number of input groups, each with one learned gate. | architecture | Doc lines 82-83 name the six groups | hand-set, no basis | Gate parameters themselves are learned (see H44). |
| H04 | count_features.rs:86 | `COUNT_SCALARS` | 21 | Number of scalar inputs to the count network. | architecture | none | hand-set, no basis | Fixed list at lines 98-105. |
| H05 | count_features.rs:87 | `COUNT_SCALAR_GROUPS` | [0,0,0,1,1,1,2,3,3,3,3,4,4,5x8] | Which learned gate each scalar sits behind. | architecture | none | hand-set, no basis | |
| H06 | count_features.rs:88 | `COUNT_CONDITIONING_WIDTH` | 4 | Number of document-level extra features. | architecture | none | hand-set, no basis | Features at lines 154-155. |
| H07 | count_features.rs:90, 97, 102-104 | `ln(1+x)` / signed `ln(1+|x|)` | n/a | All count-like inputs are put on a log scale. | architecture | Doc line 95: "Fixed transforms; no fitted statistics." | hand-set, no basis (stated as a fixed design choice) | Level (`context.level`) enters raw, in [0,1]. |
| H08 | count_features.rs:91 | `ratio` returns 0 when the denominator is 0 | 0.0 | Precision-style ratios are 0 for an empty set. | numerical | none | numerical | |
| H09 | count_features.rs:147 | `coverage = matching / CHAIN_FIELDS` | 1/5 per matching field | Weight of a partly matching pair of slots in the "partial collision" feature. | output | Doc 129-130 "approximate overlap of independently drawn slot marginals" | hand-set, no basis | Linear in number of matching fields; no stated reason it should be. |
| H10 | count_features.rs:121 | `clamp_min(0.0)` on pair overlap | 0.0 | Removes tiny negative rounding. | numerical | none | numerical | |
| H11 | triplet_head.rs:26 | `COUNT_POOL_HEADS` | 4 | Attention-pooling heads over document tokens and over slots in the count network. | architecture | Comment "generous per AGENTS.md" | hand-set, no basis (sized by judgement, as AGENTS.md "Faithful first" allows) | |
| H12 | triplet_head.rs:28 | `COUNT_POOLED_WIDTH` | 256 | Width of each pooled projection (document, slots). | architecture | "generous per AGENTS.md" | hand-set, no basis (judgement) | |
| H13 | triplet_head.rs:30 | `COUNT_FIRST_INPUTS` | 2*256+4+1+21 = 538 | Input width of the count network's first layer. | architecture | Doc comment lists the parts | derived (sum of H12, H06, 1, H04) | |
| H14 | triplet_head.rs:32-33 | `COUNT_VALUE_DIM`, `COUNT_LATENT` | 64, 64 | Fourier feature width of a missing count `m` and the latent size the state is scored against. | architecture | "replaces R04 7-feature basis" | hand-set, no basis | Value MLP is 64->256->64 (line 227-228). |
| H15 | triplet_head.rs:52 | `CountContext{level:1.0,..}` | 1.0 | Noise level assumed at a document's first pass. | initial value | "the context starts at level 1, call 0" (line 48) | derived (fully hidden = level 1) | |
| H16 | triplet_head.rs:102 | `COUNT_PADDING_LOG_MASS` | -inf | Padding count entries get exactly zero probability. | numerical | stated | numerical | |
| H17 | triplet_head.rs:103-112 | `KEEP_DIGEST`, `KEEP_WIDTH`, `KEEP_SCALAR_WIDTH` | 1024; 512; 256 | Units of the keep network's first digest layer; of its digest output, of each slot's recurrent state and of each hidden layer of its decision; of each kind of scalar after its two widening layers (H170). | architecture | "generous per AGENTS.md Faithful first"; owner, 2026-12-09: "add it along generus mlp. i thik gru is better here", "why don't we project them up ?" | hand-set, no basis (judgement, under the generous MLP/GRU rule of "Faithful first") | H168 gave the memory-less network of H165 a state per slot; H170 widens each kind of scalar by its own layers. |
| H18 | triplet_head.rs:113-155 | `KEEP_FLAGS`, `KEEP_DRAWN`, `KEEP_MARGINALS`, `KEEP_COUNTS`, `KEEP_JOINT`, `KEEP_SCALARS` | 17, 10, 17, 6, 5; 55 | Scalar keep-network inputs per slot by kind, each read through a fixed transform (a log probability as exp and ln(1+\|lp\|), entropies and counts as ln(1+x), flags as they are), beside its slot state (512), relation vector (512) and two span blocks (2 x 512). | architecture | Doc comments list them (H170) | derived (list) | No constant chosen by hand and no stored statistic in the transforms. |
| H19 | triplet_head.rs:112 | `precision` default | Fp32 | Numeric precision of the head. | numerical | none | numerical | |
| H20 | triplet_head.rs:112-115 | `hidden`, `heads`, `head_dim`, `graph_hidden` | 512, 8, 64, 512 | Width and attention shape of the whole slot network. | architecture | None in this file; `sparse_global_attention.rs:32` cites "spec §13: 8 heads of 64" | hand-set, no basis | Repeated as defaults in graph.rs, sparse_global_attention.rs, span_prior.rs, and the literal `512` in H27/H40. |
| H21 | triplet_head.rs:116-117 | `circuit_states` | 1024 | Latent states S of the chain circuit. | architecture | "S2 A.1: 1,024; decision 1" | paper value (S2 appendix A.1; setting is a different task/model size, not stated) | |
| H22 | triplet_head.rs:118-119 | `gate_groups` | 32 | Eq.(11) gate groups per axis G. | architecture | "S2 Table 5: 32" | paper value (S2 Table 5; measured for a different task) | Gate grid is G x G per slot. |
| H23 | triplet_head.rs:120 | `slot_chunk` | 64 | Slots processed per attention chunk (memory). | safety cap | none | safety cap (just chosen; not derived from memory, not reported) | Used at line 529. Affects only memory, not results. |
| H24 | triplet_head.rs:132 | `SOFT_MASK_INITIAL` omega_s | 1e-6 (both families) | Starting strength of the soft mask's feedback (how much of the previous guess a hidden field sees). | initial value | Comment 122-127: S1 App. B.2 "initialized close to 0", S1 code `transparency_head.py:23-33` | paper value (S1), but moveable only slowly: sigmoid-parameterised, raw start = logit(1e-6) = -13.8 | Parameter is learned, but docs (`soft_masked_diffusion_design.md:69`) record "lambda stayed ~1e-7" in run 1; S1 trained it at 1e-2 for 1e5 steps. |
| H25 | triplet_head.rs:132 | omega_a | 10/3.3 = 3.03 (relation), 10/1.8 = 5.56 (endpoint) | Steepness of the soft mask strength vs. field entropy. | initial value | S1 App. B.2 rule omega_a = -10/LB; LB "measured per family at converted start-7992 (one-update probe, 2026-11-20)" | fitted once, frozen in source (as initial value) | Learned afterwards (softplus parameter, lines 152-153). LB measured on one checkpoint; S1's GPT-2 value was -1.5. |
| H26 | triplet_head.rs:132 | omega_b | -1.65 (relation), -0.9 (endpoint) | Entropy at which soft feedback switches on. | initial value | omega_b = LB/2 by S1 rule; same measurement | fitted once, frozen in source (as initial value) | Learned afterwards. |
| H27 | triplet_head.rs:135-137 | `fresh_count_output` | in 512, out 64, std 1e-2, zero bias | Layer-out of the count state MLP, re-created on reset. | architecture / initial value | "small final weight exposes both layers to first-update gradients" | hand-set, no basis | The input width `512` is a literal, not `hidden`/H40; it only works while hidden = 512. |
| H28 | triplet_head.rs:154, 180 | embedding / `step_bias` normal init std | 0.02 | Initial spread of relation mask, inactive-endpoint embeddings, step bias. | initial value | none | learned (initial value only; parameters move) | Standard GPT-style 0.02, not cited. |
| H29 | triplet_head.rs:158-159 | `span_pair_initial` | 0.01 | Start strength of the span-band correction on end scores. | initial value | Comment 157: "starts at one hundredth of its log score" | learned (softplus parameter `span_pair_strength` can move freely) | Initial value hand-picked. |
| H30 | triplet_head.rs:165-171 | field-query MLP | 5h+20 -> 2h -> 2h -> h | Network turning the five field embeddings into a slot query. | architecture | "Extra adaptation (AGENTS.md Faithful first)... generous 3-layer MLP" | hand-set, no basis (judgement) | Marked as extra adaptation. |
| H31 | triplet_head.rs:172-173, 1279-1283 | endpoint-interaction width | ceil(sqrt(h)) = 23, output zero-init | Width of the token x byte-offset moment fed back. | architecture | Comment 1279: "Square-root width keeps the moment cheap while retaining several source and offset channels" | hand-set, no basis | Zero init: starts silent. |
| H32 | triplet_head.rs:174 | `slot_contrast` | 2h -> h | Leave-one-out contrast between a slot and the others. | architecture | comment 332-334 | hand-set, no basis | |
| H33 | triplet_head.rs:176 | `soft_evidence` raw | zeros -> kappa(0) = ln 2 = 0.693 | Initial strength of soft evidence in the circuit. | initial value | Comment 339-341 "starts at 0.0 (kappa = ln 2)"; but `SPEC.md:159`, `triplet_diffusion_design.md:519`, `soft_diffusion.md:242` say "initially 3" | learned (can move), but code and docs disagree | Effective strength is lambda*kappa; lambda starts at 1e-6 (H24), so evidence is ~0 at start. |
| H34 | triplet_head.rs:178-179 | `span_pair_oob_before/wide` | zeros | Fallback scores for an end before its start / wider than band. | initial value | none | learned | |
| H35 | triplet_head.rs:184, 466 | `relay_readout` input `4*relay_width`; assert `streams==4` | 4 | Encoder relay streams read. | architecture | "encoder relays have 4 oHC streams" | derived (encoder's stream count) | |
| H36 | triplet_head.rs:188-194 | Grassmann-flow shape rule | h=512 gives 4 heads, head_dim 128, rank 8, 16 subspaces | Heads/rank/subspaces of the Grassmann layer. | architecture | none | hand-set, no basis | Rule picks 4 if h>=64 and h%4==0, rank 8 if head_dim>=16 and %8==0, etc. |
| H37 | triplet_head.rs:200, 236 | Grassmann output init | zero then normal std 1e-2 | Starting contribution of the flow layer. | initial value | H155 comment "so task gradients reach the learned flow on its first update" | learned (initial value) | |
| H38 | triplet_head.rs:161, 214 | gate head init | zeros | Gates equal 1 / uniform at start. | initial value | "Zero gate outputs give W and rho themselves (Eq.(11) with G = 1)" | learned (initial value) | |
| H39 | triplet_head.rs:220-229 | count network layers | 4-head pool, 256 projections, 512 -> 512, 64 -> 256 -> 64 | Size of the count network. | architecture | Comment 216-219 "Generous learned count head" | hand-set, no basis (judgement) | Literal `512` twice at 224-225. |
| H40 | triplet_head.rs:229, 985-987 | `count_gates` | zeros; sigmoid(0)=0.5 | Initial scale of each of the six scalar groups. | initial value | none | learned | |
| H41 | triplet_head.rs:267-270 | keep network | in h+18, 512, 512, out 5; output layer zero-init | Which due fields a reverse call keeps. | architecture / initial value | Comment 269: "Zero logits keep nothing on an ordinary call until the network is fitted (`keep_fit`)" | hand-set, deferred (quote: "until the network is fitted") | Same failure shape as the 0.05 case: until `keep_fit` runs, nothing is kept. Fit lives outside this slice. |
| H42 | triplet_head.rs:253-256 | keep decision sign | logit > 0, i.e. P(right) > 0.5 | The implied cut for keeping a proposal. | output | Doc: "A positive logit says the field's drawn value is more likely right than wrong." | derived (even-odds rule) | The cut is applied outside this file; the 0.5 is not tuned. |
| H43 | triplet_head.rs:319-322 | `keep_loss` | sum of binary cross-entropy, weight 1 per known field | Training signal of the keep network. | objective | none | hand-set, no basis | Sum not mean; wrong/right fields weighted equally. |
| H44 | triplet_head.rs:305 | keep input floor | ln(f32::MIN_POSITIVE) = -87.3 | A log probability of rounded-off zero is read as this. | numerical | Comment 304 | numerical | |
| H45 | triplet_head.rs:609 | `/ sqrt(h)` in relation score | sqrt(512) | Scale of relation logits. | architecture | none cited | paper value (scaled dot product, Vaswani et al.; uncited in code) | |
| H46 | triplet_head.rs:984 | `ln(1 + n_hat)` | n/a | Count estimate enters on a log scale. | architecture | Comment 982-983 | hand-set, no basis | |
| H47 | triplet_head.rs:992, pointer.rs:69 | Fourier features of missing count | 64 dims, base 10000 | Encoding of count `m` for the value MLP. | architecture | `pointer.rs:66` "Deterministic position features" | paper value (Vaswani et al. sinusoids, uncited) | Same function used for slot id and byte offset. |
| H48 | triplet_head.rs:1097 | leave-one-out mean | 1/(n-1) | Mean of other slots in the document. | architecture | none | derived (exact mean over others) | |
| H49 | triplet_head.rs:888 | `Simplification R06` | marker | Expected fractional occupancy plugged in as if it were an observed count; `filled.round()` gives n_hat. | output | "design choice" | hand-set, no basis | Feeds the negative-binomial posterior, so every count law at every pass. |
| H50 | triplet_head.rs:1156 | `row_min - LN_2` floor | ln 2 | A legal value of exactly zero probability gets a finite log weight this far below the smallest finite one. | numerical / output | none | hand-set, no basis | Changes the soft evidence of impossible-but-legal values from -inf to a finite penalty. |
| H51 | triplet_head.rs:1201 | `Simplification R15` | marker | Soft evidence is applied after leaf normalisation so guesses can reweight the joint. | objective | "the owner requires soft evidence" | hand-set, no basis (owner requirement, form is this code's) | |
| H52 | triplet_head.rs:1261-1264 | `SOFT_EVIDENCE_CAP` | 9.0 (kappa = 9*sigmoid(raw - ln(9/ln2 - 1))) | Upper bound on soft-evidence strength. | output | Docs: "Nine nats is today's EVIDENCE_POSITIVE_CAP ... exploration must not become exclusion" (`soft_diffusion.md:242`) | hand-set, no basis (documented as the earlier cap, not derived) | Not from a paper. |
| H53 | triplet_head.rs:1302, 1340 | tile of 32 MiB | 33,554,432 bytes | Memory per gathered-mass tile in the interaction moments. | safety cap | comment | safety cap (just chosen, not reported when reached) | Only chunks work; no effect on values. |
| H54 | triplet_head.rs:250-252 | `ARCHITECTURAL DEVIATION` | marker | Keep network replaces S2 Algorithm 3's fixed threshold. | architecture | owner 2026-12-08 quote | n/a (owner decision) | Listed so it is not mistaken for a stand-in. |
| H55 | pointer.rs:69 | sinusoid base | 10000 | Spread of byte-offset and slot-id position features. | architecture | none cited | paper value (Vaswani et al., uncited) | |
| H56 | pointer.rs:76 | `source_byte_bucket` | max(32), next power of two | Execution width of the byte axis; extra classes masked. | safety cap | "Execution-only byte-axis bucket" | safety cap (chosen; results unaffected) | |
| H57 | pointer.rs:100 | `byte_classes` start | 1 | Initial byte-class count before scanning documents. | numerical | none | numerical | Real width = longest token cover + 1. |
| H58 | pointer.rs:401, 413 | `masks`, `none` init std | 0.02 | Initial spread of the four pointer mask embeddings and NONE. | initial value | none | learned (initial value) | |
| H59 | pointer.rs:405-408 | end-given-start MLPs | 2h+1 -> 2h -> h (x2) | Condition the end pointer on the start. | architecture | Comment 378: "AGENTS.md Faithful first" | hand-set, no basis (judgement) | |
| H60 | pointer.rs:411-412 | `byte_source` identity, `hidden_start_byte_scale` ones | identity, 1.0 | Starting maps of the byte path. | initial value | Comment 389 "initially the identity" | learned (both are parameters) | |
| H61 | pointer.rs:444, 452, 523 | `/ sqrt(h)` | sqrt(512) | Scale of pointer scores. | architecture | none | paper value (scaled dot product, uncited) | |
| H62 | pointer.rs:543 | `START_BYTE_TILE_BYTES` | 32 MiB | Memory per tile when forming expected start bytes. | safety cap | "at most 32 MiB per FP32 array" | safety cap (chosen, not reported) | |
| H63 | field_state.rs:52 | position-table reuse rule | `rows + new > 2 * ids` | When the cached slot position table is thrown away. | safety cap | comment 50-51 | safety cap (chosen) | Cache policy only. |
| H64 | plan.rs:20-21 | `DISTANCE_BUCKETS`, `distance_bucket` | 14; exact 0..4, then bit length + 2, last bucket holds the rest | How token gaps between mentions are binned for the linker. | architecture | none | hand-set, no basis | The same rule is re-written in the GPU kernel `same_entity_features.rs:119-124`. |
| H65 | plan.rs:40 | `query_axis_bucket` | max(64), next power of two | Execution width of the slot axis. | safety cap | none | safety cap (chosen; masked) | |
| H66 | triplet.rs:41-42 | stateless uniform | splitmix constants, seed tag `0x747269706c657431`, 24-bit variate | Seeded random numbers per (document, step, slot, sample, channel). | numerical | comment 39 | numerical | |
| H67 | slot_born.rs:19 | `Simplification R07 (operational limit)` | marker | The count law is renormalised only over counts that fit the remaining slot capacity. | output | "operational limit" | safety cap (capacity is the caller's `max_slots`; mass beyond is "tracked separately by the extraction path") | Capacity value itself is outside this file. |
| H68 | slot_born.rs:116 | normalisation tolerance | 1e-12 | A count law that does not sum to 1 within this is rejected. | numerical | none | numerical | |
| H69 | slot_born.rs:121-127 | expected-F1-optimal list size | exact search over list sizes | Best list size under the count law. | output | none cited | derived (exact expected F1 of the law) | |
| H70 | slot_born.rs:128-136 | `Simplification R25` tail cut c* | tail mass > F*/2 | How many new slots to open now. | output | "design choice"; F*/2 is the optimal-F1 threshold rule (no citation in code) | derived (F*/2 rule); no citation | |
| H71 | slot_born.rs:137-146 | `Simplification R26`, `R11`; openings cap | `n_hat + 1` | At most n_hat+1 slots opened per call when mean missing > n_hat+1. | output | "design choice"; `slots_born_design.md:221`: "doubling (open n_hat + 1) and halving ... CHOSEN, not derived" | hand-set, deferred (doc words: "CHOSEN, not derived") | |
| H72 | slot_born.rs:143 | level update `.max(level / 2.0)` | 1/2 | Floor of the noise-level drop per call. | output | `soft_diffusion.md:185`: "the halving factor 1/2 remains a hand-chosen placeholder" | hand-set, deferred (quote: "hand-chosen placeholder") | Decides how many calls a document takes. Added after the deep-review cliff (`deep_architecture_review_2026-12-06.md:112`). |
| H73 | slot_born.rs:145, 149-154 | `level / 2.0` default step and stop rule | 1/2 | Normal step of the noise level; no stop reads it since H167 (2026-12-09): the last call follows a call that adds nothing; the level feeds the count law only. | output | same doc line as H72 | hand-set, deferred (same quote) | |
| H74 | slot_born.rs:302 | `Simplification R10` | marker | Count prior limited to a negative binomial from source/language/byte-length. | output | "design choice" | hand-set, no basis | |
| H75 | slot_born.rs:315-322 | `LANGUAGES`, `LANGUAGE_TERMS` | 18 languages, 18 numbers (e.g. en +0.188, hi -0.512) | Per-language shift of the log mean fact count. | output | Doc 305: "H062 fitted terms for REDFM, SREDFM and Re-DocRED" | fitted once, frozen in source | An unlisted language returns an error (line 327). |
| H76 | slot_born.rs:323-325 | `BYTE_MEAN`, `BYTE_SCALE`, `BYTE_SLOPE` | 6.5713, 0.7309, 0.3541 | Dependence of fact count on document length. | output | H062 fit | fitted once, frozen in source | |
| H77 | slot_born.rs:328-334 | per-source mean / log-dispersion / calibration | redfm 2.566/0.812/-0.0153; sredfm 3.439/1.031/-0.0864; redocred 2.973/1.362/0; klue,webred 3.147/1.241/0 | Baseline mean and spread of fact counts per dataset. | output | Doc 305: KLUE and WebRED use "the H063 teacher-weighted initialization terms" | fitted once, frozen in source (REDFM, SREDFM, Re-DocRED); hand-set from another model for KLUE/WebRED | Unknown dataset name returns an error. Count residual is learned on top, but the baseline is frozen. |
| H78 | slot_born.rs:335 | `utf8_bytes.max(1)` | 1 | Avoid log 0 for empty text. | numerical | none | numerical | |
| H79 | slot_born.rs:344, 361, 395-400 | clamps and limits | [0,1] checks; `min(1.0)`; `(1.0-held).clamp(0,1)` | Numerical guards in the negative binomial. | numerical | comments 384-385 | numerical | |
| H80 | slot_born.rs:175-182 | `at_call_cap` | open full tail cut on last permitted call | What the operational call cap forces. | output | "Design section 1" | safety cap (cap value is the caller's; flagged by `cap_terminal`) | |
| H81 | same_entity.rs:6-8 | `Simplification R20` | marker | A mention is start + end + interior mean only. | architecture | "design choice" | hand-set, no basis | |
| H82 | same_entity.rs:17 | `Simplification R21` | marker | Lexical features are inputs. | architecture | "design choice" | hand-set, no basis | |
| H83 | same_entity.rs:39-40 | `LINK_HOST_FEATURES` | 4 + 14 + 6 = 24 | Count of pair features. | architecture | none | derived (list) | |
| H84 | same_entity.rs:134 | character 3-grams | 3 | Size of the character n-gram in text overlap. | architecture | none | hand-set, no basis | |
| H85 | same_entity.rs:138 | word split | whitespace or `-` | What counts as a word for acronyms. | architecture | none | hand-set, no basis | |
| H86 | same_entity.rs:142, 164, same_entity_features.rs:51 | minimum acronym length | 2 | Shortest abbreviation that can match initials. | architecture | none | hand-set, no basis | |
| H87 | same_entity.rs:298-305 | `source_hidden`, `entity_types`, `pair_chunk` | 512, 0, 4096 | Linker input width, type input off, tile size. | architecture / safety cap | `pair_chunk` default is `LEARNED_OUTPUT_CHUNK` | hand-set, no basis (width); safety cap (tile) | |
| H88 | same_entity.rs:311, 318 | input and output width | 9*hidden + 24 + 3*types ; 512 -> 1 | Linker MLP shape. | architecture | doc line 7-11 | derived (feature layout) | |
| H89 | same_entity.rs:561, 602 | loss weights | 1.0 per pair; denominator `max(1)` | Equal weight of every known pair. | objective | none | hand-set, no basis | |
| H90 | same_entity.rs:625, 716 | `Simplification R22` | marker | Pairwise-independent links then transitive closure. | output | "design choice" | hand-set, no basis | |
| H91 | same_entity.rs:626-637 | `decided_links` | exact expected-F1 size, ties keep smaller | How many links are kept per document: no threshold. | output | cites Lewis 1995 (probability ranking principle for F) | paper value / derived | |
| H92 | learned_output.rs:6 | `LEARNED_OUTPUT_WIDTH` | 512 | Hidden width of the linker MLP. | architecture | none | hand-set, no basis | |
| H93 | learned_output.rs:8, 41-43 | `LEARNED_OUTPUT_CHUNK` | 4096 | Rows per scoring tile. | safety cap | "Execution tiling" | safety cap (chosen, not reported) | |
| H94 | learned_output.rs:24, 26 | dropout in `LearnedOutputMlp` | 0.1 (two layers) | Random zeroing of hidden units during training. | optimizer | none | hand-set, no basis | |
| H95 | learned_output.rs:113 | `clamp_min(f32::MIN_POSITIVE)` | 1.2e-38 | Guard for zero total weight. | numerical | none | numerical | |
| H96 | graph.rs:27-34 | `GraphMixerConfig` defaults | hidden 512, heads 8, head_dim 64, graph_hidden 512 | Size of the two slot-graph mixers. | architecture | Comment 33: "reference width, doubled for SwiGLU" | hand-set, no basis | In practice overridden by `TripletDenoiserConfig` (lines 183, 186). |
| H97 | graph.rs:43 | `update_width` | 2 * graph_hidden = 1024 | Width of the SwiGLU update. | architecture | spec §6.4 B | hand-set, no basis | |
| H98 | graph.rs:49 | cross-slot gate init | zeros -> sigmoid 0.5 | Per head, per slot mix of neighbour message vs own value. | initial value | comment 36-37 | learned | |
| H99 | read.rs:42 | `1/sqrt(head_dim)` | 1/8 | Attention score scale. | architecture | none cited | paper value (Vaswani et al., uncited) | Also graph_attention.rs:95, 194, 283. |
| H100 | sparse_global_attention.rs:35-42 | `SparseGlobalAttentionConfig` defaults | 512, 8, 64 | Layer shape. | architecture | Doc line 32: "spec §13: 8 heads of 64" | hand-set, no basis (own spec) | |
| H101 | sparse_global_attention.rs:115 | `norm_gate` init | ones (3) | Learned blend of the head-norm contribution. | initial value | comment 71-72 | learned | |
| H102 | sparse_global_attention.rs:73 | `norm.epsilon` | burn default (not set here) | RMS norm stabiliser. | numerical | none | numerical | |
| H103 | span_prior.rs:22 | `SCORER_NORM_EPSILON` | 1e-5 | LayerNorm epsilon in the span scorer. | numerical | "Fixed epsilon of both imported scorer LayerNorms" | numerical | |
| H104 | span_prior.rs:26-27 | `max_width` | no default (supplied) | Widest interval the prior scores. | data | "Imported training-chosen local interval width"; AGENTS.md:37 "span width (28) ... measured ... left for the owner" | hand-set, deferred (AGENTS.md: "left for the owner") | The value 28 is set outside this slice. |
| H105 | span_prior.rs:120 | `Simplification R02` | marker | Intervals beyond `max_width` tokens are not scored. | output | "operational limit" | safety cap (chosen; spans wider than the band fall to a learned fallback, `span_pair_oob_wide`) | |
| H106 | span_prior.rs:28-34 | defaults | source 512, scorer 1024, width embedding 32, heads 8, head_dim 64, feed-forward 1024, span_chunk 4096 | Size of the imported span scorer. | architecture / safety cap | "Imported ... H2" (names kept to match checkpoints) | fitted once, frozen in source (layout of an imported checkpoint); `span_chunk` is a safety cap | |
| H107 | span_prior.rs:54-57 | prior strength init | softplus^-1(0.1) = strength 0.1, four endpoints | Start weight of span priors on endpoints. | initial value | none | learned | |
| H108 | span_band.rs:115 | `SCAN_TOKENS` | 32 | Tokens each GPU lane scans. | safety cap | "Chunk carries expose enough independent work" | safety cap (chosen) | Speed only. |
| H109 | span_band.rs:549, 602, 659 | GPU launch sizes | 64 lanes, 256 threads | GPU block sizes. | safety cap | none | safety cap (chosen) | |
| H110 | graph_attention.rs:361-363, 413 | launch shape | planes x 4 rows; fallback 1 x 32; `KEY_VALUE_PLANES` 4 | GPU launch shape. | safety cap | comments | safety cap (chosen) | |
| H111 | document_product.rs:110, 125-126, 267, 275 | bucket sizes | multiple of 16; power of two, minimum 16; 256 threads | Packing of documents for the product kernels. | safety cap | none | safety cap (chosen) | |
| H112 | same_entity_features.rs:147-151 | launch | 128 threads | GPU block size. | safety cap | none | safety cap (chosen) | |
| H113 | cube_address.rs:10-30 | address width | U32 unless shapes need U64 | Index width of custom kernels. | numerical | comment 1-6 | derived (from buffer sizes) | |
| H114 | relation_domains.rs, failure.rs, lib.rs | no numeric literals | none | n/a | n/a | n/a | n/a | Read in full; nothing to report. |

### Deferral markers

Quoted from code unless a path in `docs/` is given.

| File:line | Exact words |
|---|---|
| count_features.rs:63 | "Simplification R09 (design choice): the count feature uses a hard P(fact)>0.5 slot count and counts duplicates only among fully revealed exact field tuples, ignoring uncertain/partial duplicate evidence." |
| count_features.rs:129 | "The two collision terms approximate overlap of independently drawn slot marginals." |
| count_features.rs:128 | "separate from the archived gated scalar inputs" |
| triplet_head.rs:269 | "Zero logits keep nothing on an ordinary call until the network is fitted (`keep_fit`)." |
| triplet_head.rs:888 | "Simplification R06 (design choice): H108 plugs fractional expected occupancy into the negative-binomial survivor posterior as if it were observed count evidence; it does not marginalize over latent occupied-slot counts." |
| triplet_head.rs:1201 | "Simplification R15 (design choice): the owner requires soft evidence, and this implementation applies it after Eq.(10) leaf normalization; hidden-field guesses can therefore reweight the joint partition instead of only changing that field's locally normalized leaf." |
| triplet_head.rs:122-132 | SOFT_MASK_INITIAL: "LB the 5% quantile ... measured per family at the converted start-7992 (one-update probe at step 7993 ... 2026-11-20)" (a one-time measurement frozen in source) |
| triplet_head.rs:165-166, 216, 250-252 | "Extra adaptation (AGENTS.md Faithful first)"; "Generous learned count head"; "ARCHITECTURAL DEVIATION ... This network replaces that threshold (H165)." |
| triplet_head.rs:27, 103, 366, 988 | "generous per AGENTS.md" (size by judgement; not a deferral but a sizing without derivation) |
| triplet_head.rs:93 | "Archived frames may omit the conditioning values, whose contribution is then zero." (backward-compatibility handling in `count_log_probabilities_masked` lines 966-973) |
| slot_born.rs:19 | "Simplification R07 (operational limit): the count law renormalizes only over counts that fit the caller's remaining slot capacity; mass beyond capacity is excluded here (and tracked separately by the extraction path)." |
| slot_born.rs:128 | "Simplification R25 (design choice): c* is the largest missing count whose tail exceeds F*/2." |
| slot_born.rs:137-139 | "Simplification R26 (design choice): when c* > 0 and mu > n_hat + 1, openings advance by t(1 - openings/mu), with at most a halving. ... Simplification R11 (design choice): use the tail cut, limited in the high-mean case by n_hat + 1." |
| slot_born.rs:302 | "Simplification R10 (design choice): the frozen H070 count prior restricts the base document-count family to a negative binomial ... not a free empirical count distribution." |
| slot_born.rs:305 | "H062 fitted terms for REDFM, SREDFM and Re-DocRED, and the H063 teacher-weighted initialization terms for KLUE and WebRED." |
| span_prior.rs:120 | "Simplification R02 (operational limit): interval features enumerate at most `max_width` tokens; this truncates the auxiliary prior's candidate intervals only, not the circuit's legal endpoint draws or tuple spans." |
| same_entity.rs:6-8 | "Simplification R20 (design choice): each mention is compressed to its start, end, and mean interior representation (zero for one/two-token mentions), losing interior token order." |
| same_entity.rs:17 | "Simplification R21 (design choice): these lexical and overlap features are inputs to the learned linker." |
| same_entity.rs:625, 716 | "Simplification R22 (design choice): this exact calculation assumes independent pairwise links, which pairwise BCE does not establish; transitive closure can connect a pair without a selected direct edge." / "Simplification R22 (continued)" |
| field_state.rs:274 | "Keep one factor per boundary until the byte law reads its legal aliases." (benign: structural ordering, not a deferred choice) |
| pointer.rs:424 | "token draws choose byte support later" (benign) |
| docs/references/soft_diffusion.md:185 | "the halving factor 1/2 remains a hand-chosen placeholder" (governs slot_born.rs:143, 145, 149) |
| docs/slots_born_design.md:91, 221 | "Its two factors, doubling and halving, are chosen, not derived." / "doubling (open n_hat + 1) and halving (t' = t/2) | CHOSEN, not derived." (governs slot_born.rs:142-145) |
| docs/slot_clock_redesign.md:115 | "Its two factors (doubling, then halving) were chosen in the toy, not derived ... That defect predates this design and is not addressed here." |
| AGENTS.md:37 | "Slot count (256) and span width (28) are measured in `docs/faithful_head_plan.md` and left for the owner." (the span width feeds `SpanPriorConfig.max_width`) |

Searched and found none in this slice: pending, placeholder, for now, not yet, temporar, interim, provisional, TODO, FIXME, XXX, owed (only noise: "allowed"), stand-in, hand-chosen, hand-set, GUESS, workaround, hack. The word "until" appears only at field_state.rs:274 and triplet_head.rs:269.

### Worst five (most likely to be silently distorting the model)

1. **Soft-mask strength starts at 1e-6 (H24, triplet_head.rs:132).** The sigmoid-parameterised omega_s starts at logit(1e-6) = -13.8, so hidden fields see essentially a pure mask token and the soft evidence is lambda*kappa ~ 0; `soft_masked_diffusion_design.md:69` records that in run 1 lambda "stayed ~1e-7", i.e. the soft-input property (D-series) may be silently inactive.
2. **Noise-level halving and openings cap (H71-H73, slot_born.rs:142-154).** The factor 1/2 and the `n_hat + 1` cap are called "a hand-chosen placeholder" (`soft_diffusion.md:185`) and "CHOSEN, not derived" (`slots_born_design.md:221`), yet they decide how many slots open per call, how many calls a document takes, and, until H167, when it stopped (the stop no longer reads the level).
3. **Frozen document-count prior (H75-H77, slot_born.rs:315-337).** Eighteen language terms, three length constants and per-source means/dispersions are baked into source; KLUE and WebRED use "teacher-weighted initialization" terms rather than a fit, unknown sources/languages hard-fail, and a plug-in of fractional occupancy (R06, triplet_head.rs:888) is fed through it at every pass.
4. **Keep network starts by keeping nothing (H41-H42, triplet_head.rs:267-270).** Output layer is zero-initialised so every logit is 0 and a field is kept only when its logit is positive; the code says it "keeps nothing ... until the network is fitted (`keep_fit`)", which reproduces the "silently drops candidates" shape of the 0.05 case whenever the fit is skipped or stale.
5. **Soft-evidence strength cap and start (H33, H52, triplet_head.rs:176, 339-341, 1261-1264).** The cap of 9 nats is "today's EVIDENCE_POSITIVE_CAP", not derived, and the start value is kappa = ln 2 = 0.69 in code while `SPEC.md:159`, `triplet_diffusion_design.md:519` and `soft_diffusion.md:242` all say "initially 3", so the shipped model does not match its own specification.

Also noted for follow-up (not top five): `fresh_count_output` hard-codes input width 512 instead of `hidden` (triplet_head.rs:135); `LearnedOutputMlp` dropout 0.1 is fixed (learned_output.rs:24, 26); `max_width` for the span prior has no default and its measured value is "left for the owner".

---

# Slice: circuit

### Slice C audit: chain circuit, coupled revision, factor constraints (`crates/dre-relations/src`)

Read-only enumeration. Nothing compiled or run; reading and `rg` only. Branch `h165-learned-keep-network`. Owner rule applied: AGENTS.md "No hand-set numbers" (lines 27, 51) and "Placeholders to be set from a trained checkpoint" (line 36).

### Files read

Every line of each production region below was read top to bottom. Test blocks inside the same files were skipped (`#[cfg(test)]`), except that I read two of them to find where production code resumes.

| File | Total lines | Production lines read | Skipped (test code) |
|---|---|---|---|
| chain_circuit.rs | 1938 | 1-857, 990-1938 | 858-989 (inline test module; read only to find its edge) |
| chain_endpoints.rs | 262 | 1-262 | none |
| chain_gated.rs | 590 | 1-496 | 497-590 (`mod tests`) |
| chain_kernels.rs | 2432 | 1-2042 | 2043-2432 (`mod tests`) |
| chain_likelihood.rs | 1382 | 1-1382 | none (its tests live in `chain_likelihood_tests.rs`) |
| chain_log_product.rs | 480 | 1-477 | 478-480 (`mod tests;`) |
| chain_partial.rs | 713 | 1-296, 329-713 | 297-328 (test thread-local and module header) |
| chain_queries.rs | 1388 | 1-1385 | 1386-1388 (`mod tests;`) |
| coupled_revision.rs | 330 | 1-327 | 328-330 (`mod tests;`) |
| factor_constraints.rs | 751 | 1-601, 658-751 | 602-657 (`indexed_components_tests`) |
| chain_oracle.rs | 676 | header only | whole file: `lib.rs:19` declares it under `#[cfg(test)]`, "tests only" in its own header; out of scope |
| chain_*_tests.rs, chain_presence_tests.rs | n/a | not read | tests |

Constants that production code shares with other files were followed one hop to name their callers (`src/config.rs:176-178`, `src/extract.rs:1453`, `triplet_head.rs:117-119`, `pointer.rs:67`). Those other files are not part of this slice and were not audited.

### Table

Class and Verdict use the assignment's vocabulary. `[INFERENCE]` marks a claim I did not confirm by running anything.

| ID | File:line | Name / literal | Value | What it controls (plain words) | Class | Stated basis in code or docs | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| C1 | chain_circuit.rs:35 | `ChainCircuitConfig.states` default | 1024 | Number of hidden states S of the chain. Every leaf, message, transition and flow is S wide; S² per edge matrix (5 matrices). Also repeated as `circuit_states` default in `triplet_head.rs:117`. | architecture | none in code or in AGENTS.md | hand-set, no basis | The "Faithful first" rule says size generously and by judgement; no sizing basis is written anywhere in this slice. |
| C2 | chain_circuit.rs:38 (doc :37) | `gate_groups` default | 32 | Number of groups G of the Eq. (11) block gates; gate bank is G×G per edge. Must divide S (block width b = S/G = 32). Also repeated in `triplet_head.rs:119`. | architecture | doc: "Eq. (11) gate groups per axis (S2 Table 5: 32)" | paper value | S2 Table 5 value was measured for the language-model setting (LLaDA rows), not for a five-field fact chain. The code does not say it was re-checked for this task. |
| C3 | chain_circuit.rs:40 | `precision` default | `Fp32` | Float width used by projections. `Bf16Mixed` only switches the `mixed` flag in `dre_core::project`. | numerical | none needed | numerical | The log-product code asserts FP32 (`chain_log_product.rs:178-179`). |
| C4 | chain_circuit.rs:48-50 | Projection init std | 0.01 / sqrt(H), mean 0 | Starting size of `relation_projection` (w^R) and the four `endpoint_projection` (w^f) weights: tiny, so leaf tables start near flat. | initial value | none | learned | Free parameters of the model; they move under the optimiser. The 0.01 factor is hand-set but only an initial value. |
| C5 | chain_circuit.rs:51-54 | `initial` and `transition` init | −ln S (uniform law over S states) | Starting log ρ and log W: every state equally likely, every transition equally likely. | initial value | doc :75-77 "normalised"; trained by Eq. (9) | derived (uniform law) / learned | Both are `Param`s trained by the Eq. (9) circuit optimiser (`src/train/production_circuit_optimizer.rs`; `INTRINSIC_PARAMETERS` in `src/train/checkpoint_bundle.rs:408`). They can move. |
| C6 | chain_circuit.rs:55-56 and :30 | `transition_gate_delta` | one linear layer H → 4·G·G = 4096 outputs, zero weights, zero bias; `FIELD_EDGES` = CHAIN_FIELDS−1 = 4 | Per-slot residual on the gate logits of the four edges inside a slot (the head's own gate is used unchanged for edge 0). | architecture + initial value | doc :78 "H149 gate-logit residuals" | hand-set, no basis (depth/width); learned (value) | One linear layer, no hidden layer, no sizing argument. Zero start can still move: its gradient is the input times the gate gradient, not zero. 4 is derived from the five-field layout. |
| C7 | chain_circuit.rs:59 and :1059 | `endpoint_position_hidden` + GELU | Linear 2H → H (with bias, framework default init), then GELU | The "position" path that lets a source token's position and its encoder value jointly shape the endpoint table π. | architecture | doc :84 "H149 extra adaptation: local source position and token features jointly shape π" | hand-set, no basis | Width H and depth 1 are unsized. Position features come from `pointer.rs:67` `position_features` (not audited here). |
| C8 | chain_circuit.rs:60-63 | `endpoint_position_out` (×4) | Linear H → S, no bias, zero weights | Output of the position path into each endpoint field's table. Starts contributing exactly nothing. | initial value | none | learned | Can move: weights get gradient from the nonzero hidden activation. |
| C9 | chain_circuit.rs:722-727 | Cube launch | 256 threads per block, grid clamped to `u16::MAX` | GPU launch shape for the byte-partition kernel. | safety cap | none | numerical | Hardware launch geometry; no effect on values. `[INFERENCE]` |
| C10 | chain_circuit.rs:810 | Rows per chunk in partition adjoint | `GATED_ELEMENTS / 3 / bytes` | How many token cells are held at once when forming the byte-partition gradient ("two log laws and their difference" = 3 planes). | safety cap | comment :809 gives the 3 | safety cap | Derived from C20 and the stated 3 planes; chunking does not change the answer. Not reported when reached. |
| C11 | chain_circuit.rs:26 | Simplification R12 | five fields per slot | Whole joint is five fields (relation + four endpoints) per slot rather than a token sequence. | architecture | "task adaptation": names the fact (fields per fact, pointers into the source text) | derived | The marker names the forcing task fact, as AGENTS.md requires. Structural; its literal 5 is excluded. |
| C12 | chain_circuit.rs:70 | Simplification R13 | one finite S-state chain, no exact all-different constraint | The chain cannot enforce "no two slots hold the same fact". Duplicates are handled elsewhere. | output | "design choice" with no source named | paper value | Property of the S2 finite-state circuit; code gives no citation, only "design choice". |
| C13 | chain_circuit.rs:7 | Simplification R14 | EMPTY is a local value; count/birth outside the circuit | Number of facts is not modelled by an absorbing END state; EMPTY slots can sit between positive slots. | output | "design choice": "count/birth decisions live outside this circuit" | hand-set, no basis | Design departure from a paper END state; no task fact named, no paper cited. Where the count is decided is outside this slice. |
| C14 | chain_circuit.rs:841-843 | Simplification R18 | byte offset marginalised into token potential | Byte offsets are not chain-state variables; each token's potential includes its byte partition. | output | "design choice" | derived | Forced by pointers into text (offset inside a token); no paper citation. |
| C15 | chain_circuit.rs:1587-1612 | Simplification R17 (+ "Extra adaptation (H107 candidate 1)") | EMPTY-versus-positive probability kept at temperature 1; temperature γ sharpens only which relation given a fact | Decides how decoding temperature affects whether a slot is EMPTY at all. Formula n⁺ = N_γ⁺ − N₁⁺ + N₁. | output | doc: S2 §5 tempering is deliberately not applied to presence | hand-set, no basis | Departure from S2 §5; not a number but it changes survival of candidates at γ≠1. Ledger entry H107 cited, not quoted here. At γ = 1 it reduces to Eq. (10) exactly (doc :1606). |
| C16 | chain_gated.rs:20 (doc :19) | `GATED_ELEMENTS` | 1 << 26 = 67 108 864 (comment "256 MiB in FP32") | Largest [G, rows, S] partial product one call may form; larger calls are cut into row chunks. Reused as the budget in `chain_circuit.rs:810`, `chain_partial.rs:61`, `chain_queries.rs:536`, `chain_kernels.rs:1887`, `chain_gated.rs:78,110,…`. | safety cap | comment gives MiB only | safety cap | Chosen, not derived from the machine's memory, and not reported when reached. Chunking is exact, so it changes speed and memory only. |
| C17 | chain_gated.rs:343,359,400 | Cube launch | 256 threads per block | Launch shape of the three gate kernels. | safety cap | none | numerical | Hardware geometry. |
| C18 | chain_gated.rs:379-381 | Plane launch | 4 rows of (plane-size) lanes if the GPU has fixed planes; else 1 lane × 32 rows | Launch shape of the gate-gradient kernel. | safety cap | none | numerical | Hardware geometry; both branches compute the same values. `[INFERENCE]` |
| C19 | chain_kernels.rs:18, :23, :467 | `TINY` | `f32::MIN_POSITIVE` ≈ 1.18e-38 | `safe_log` clamps masses at this floor; masses at or below zero read as −∞. Byte conditional divides by max(total, TINY). | numerical | doc :17 | numerical | The system works in log space, so this floor is far below any represented mass. |
| C20 | chain_kernels.rs:1219 | Alias-adjoint tile | `(1 << 20) / bytes / legal.len()` slots at a time (min 1) | Memory ceiling on one pass of the ordered-endpoint byte adjoint. | safety cap | comment :1218 "The byte adjoint expands…" | safety cap | Chosen; exact chunking; not reported. |
| C21 | chain_kernels.rs:1337 | `FLOW_FACTOR_ELEMENTS` | 1 << 22 | Memory ceiling when buffering the Eq. (9) pair-count factors before contracting a tile. | safety cap | none | safety cap | Chosen; changes only batching. |
| C22 | chain_kernels.rs:1483 | Flow-tile row clamp | `.clamp(1, 64)` | Rows per tile of the unweighted (per-document) Eq. (9) flow buffer. | safety cap | none | hand-set, no basis | Pure batching cap; affects only the order of float additions. The weighted branch has no such clamp. |
| C23 | chain_log_product.rs:24 | `threshold(V)` | V · MIN_POSITIVE / EPSILON | Below this shifted mass the log-product repair kernel recomputes the entry by log-sum-exp instead of ln(mass). | numerical | derived in the file header :1-9 | derived (numerical error bound) | Rule stated and argued. |
| C24 | chain_log_product.rs:344 | `inverse_accuracy` | sqrt(EPSILON)/2 ≈ 1.7e-4 | Largest tolerated rounding error before an inverted saved total is recomputed directly. | numerical | comment :342-343 "half the square root of unit-scale FP32 precision" | numerical | The factor ½ is a judgement; it only decides when to take the slower exact path. |
| C25 | chain_log_product.rs:155 | `max_ratio` | f32::MAX / max(S, rows) | A ratio above this is sent to the exact path instead of the matrix product to avoid overflow. | numerical | comment :153-154 | derived | |
| C26 | chain_log_product.rs:235 | Large-offset uncertainty | (|shifted|+|row|+|column|) · EPSILON | Detects when subtraction in the saved-total inversion lost precision. | numerical | comment :233 | derived | |
| C27 | chain_log_product.rs:338,352,365 | Cube launch | 256 threads, grid clamp `u16::MAX` | Launch geometry. | safety cap | none | numerical | |
| C28 | chain_likelihood.rs:153 (comment :152) | `ROW_TILE_ELEMENTS` | 1 << 20 ("4 MiB per temporary FP32 row plane") | Rows per pass in complement-leaf and byte-adjoint derivatives and posterior merges. | safety cap | comment gives MiB | safety cap | Chosen; exact; not reported. |
| C29 | chain_partial.rs:47 | Sparse-chunk divisor | `elements / states / 4` rows | The 4 stands for "separate point rows, selected maxima, and shifted values" (comment :46) and sizes sparse endpoint chunks. | safety cap | comment names three planes, divides by 4 | hand-set, no basis | Comment lists three planes but the divisor is 4; harmless, never changes values. |
| C30 | chain_partial.rs:327 | `ORDERED_CHUNK_ELEMENTS` | 1 << 22 | Rectangles of ordered endpoint pairs handled per chunk (also sets chunk rows at :386). | safety cap | none | safety cap | Chosen; exact; not reported. |
| C31 | chain_partial.rs:646 | `let aliases = false;` (non-test build) | false | Disables sending alias-set slots down the heavy "program" path; they use the ordinary leaf. | output | test flag doc :636-637: "alias sets take slot programs again, as before their leaf was exact in the plain chain" | hand-set, no basis | A hard-coded dead switch in production. The `|| (aliases && …)` clause in `program_document` is therefore never true outside tests. |
| C32 | chain_queries.rs:424 and :1264 | Uniforms per slot | 24 (`1 + 24 * slots`) | Number of random numbers reserved for each slot in one fact sample. | safety cap | doc :423 "the count, then a state and a value per position" | hand-set, no basis | By my count one slot uses at most 19 uniforms (EMPTY 1, row 1, two roles × 7, relation 2, previous-root 1). 24 leaves slack of 5. If exceeded the code would read past the buffer. `[INFERENCE]` from reading. |
| C33 | chain_queries.rs:724 | `SLOT_QUERY_TABLE_ELEMENTS` | 1 << 26 | Byte-law plus table elements per slot-query pass; with C16 sets the power-of-two batch size at :537. | safety cap | doc :730 "Maximum byte-law and shared table elements in one slot-query pass" | safety cap | Chosen; exact; not reported. |
| C34 | coupled_revision.rs:315-317 | Held-revision tolerance | EPSILON · (1 + max(|pinned|,|released|)) · (1 + count·5) | A held-scope log probability above this positive tolerance is rejected as invalid (`Err`), not clipped. Positive-slightly values are clipped to 0 via `.min(0.0)`. | evaluation | none | numerical | Rule is derived by shape (relative error times accumulation length) but the multiplier is a judgement. An error here aborts the revision for that document. |
| C35 | factor_constraints.rs:111 | `SolverLimits::default().max_component_slots` | 10 | A group of facts that interact under ontology rules is solved exactly only if it has at most 10 slots; larger groups use a greedy fallback. | output | none | hand-set, no basis | Production does not use this default: `src/extract.rs:1453` passes `config.guidance.*` (defaults in `src/config.rs:176-178`, same values). Default here is used by tests only. Reported when reached (`ComponentStatus::FallbackSizeLimit`, `ConstraintReport.fallback`). |
| C36 | factor_constraints.rs:111 | `max_assignments` | 65 536 | Largest number of label combinations enumerated per group. | output | none | hand-set, no basis | As C35. Exceeding it forces the greedy fallback (Simplification R24, C42). Not derived from the machine. |
| C37 | factor_constraints.rs:111 | `max_total_assignments` | 65 536 | Shared enumeration budget across a document's groups. | output | doc :107 "Shared deterministic enumeration budget" | hand-set, no basis | As C35. Equal to `max_assignments`, so one large group can use up the whole budget and push all later groups to fallback `[INFERENCE]`. |
| C38 | factor_constraints.rs:147 | Constraint CPU pool | 8 threads | Worker count for ontology solving and the shared inference CPU pool (`inference_cpu_pool`, used by `src/eval/production_validation.rs:118`). | safety cap | doc :158 "Shared inference/constraint CPU budget … eight workers" | safety cap | Chosen, not derived from `nproc`; not reported. |
| C39 | factor_constraints.rs:152 | Thread niceness floor | `.max(10)` | Raises worker niceness to at least 10 on Linux. | safety cap | comment :149 "never raise priority inherited from a nicer service" | safety cap | Operational courtesy; no effect on results. |
| C40 | factor_constraints.rs:179 | Compiled-ontology cache | 32 entries | How many compiled rule sets are kept (first in, first out). | safety cap | comment :143 "size-limited caches never hold tensors" | safety cap | Chosen; no effect on results. |
| C41 | factor_constraints.rs:670 | `DerivationThresholds::default()` | `min_support` 1000, `min_opportunities` 100 | A label must be seen 1000 times (and 100 opportunities for rules needing a complete graph) before it is offered as a candidate ontology rule. | data | none; doc :2 "Empirical training regularities are candidates, never automatically hard ontology rules"; candidates have `active:false` | hand-set, no basis | `rg` finds no non-test caller outside `factor_constraints.rs` (only `crates/dre-relations/tests/constraints.rs`), so it is inert in current code `[INFERENCE]`. If wired, 1000/100 filters which rules even get reviewed. |
| C42 | factor_constraints.rs:531-533 | Simplification R24 (operational-limit fallback) | greedy, probability-ordered, hard-valid extension | When a rule-linked group is too big, facts are kept in order of learned Fact probability and each takes the first allowed label; facts with no allowed extension are dropped. | output | "operational-limit fallback … not a global MAP optimum" | safety cap | Reported when reached (`fallback`, `limited_search_conflicts`). Depends on C35-C37. |
| C43 | chain_endpoints.rs:18-24 | Compact width | max real tokens in the call + 1 (the +1 is the NONE class) | Width of the per-call endpoint axis. | architecture | doc :1-2 | derived | Structural. |

Literals I excluded as structural: `1.0` temperature identity checks, `0`/`1` indices, the five-field layout, input-slot index constants in `chain_likelihood.rs:96-101` (`OMEGA=12`, `VIRTUAL=14`, `BYTES=19`, `BYTE_SUMS=23`, `FLOWS=27`, `INPUTS=29`: positions in the 29-tensor input list), version `!= 1` checks (`factor_constraints.rs:164,184`), bit width `i32`. The `1.0` passed to `into_sparse_gradients` at `chain_likelihood.rs:592` only avoids dividing byte masses by γ twice (the `record` closure divides).

### Deferral markers

Searched: pending, placeholder, until, for now, not yet, temporar, interim, provisional, to be (chosen|set|swept|measured|decided), TODO, FIXME, XXX, owed, stand-in, hand-chosen, hand-set, GUESS, later, workaround, hack, approximat, Simplification, plus currently, heuristic, arbitrary, tuned, magic, fallback, limit, budget, chosen, candidate, future, eventually, ad hoc.

No `TODO`, `FIXME`, `XXX`, `for now`, `not yet`, `temporar`, `interim`, `provisional`, `owed`, `hand-set`, `hand-chosen`, `GUESS`, `workaround`, `hack`, `approximat` or "until swept/chosen" appears in this slice's production code. The only soft admissions and stand-ins are:

| File:line | Exact words | Reading |
|---|---|---|
| chain_queries.rs:118-119 | "but a normal sweep with a saved boundary currently allocates all five normaliser rows" | Admits a known waste ("currently") that makes `query_edge_elements` (:120-124) count five rows when four are needed; affects only the query batch size. |
| chain_circuit.rs:7 | "Simplification R14 (design choice): EMPTY is a local relation value … count/birth decisions live outside this circuit rather than in an absorbing END state" | Marked design departure; no paper or task fact named. |
| chain_circuit.rs:26 | "Simplification R12 (task adaptation): … five fields per slot" | Names the forcing task fact; compliant with AGENTS.md. |
| chain_circuit.rs:70 | "Simplification R13 (design choice): … it supplies no exact global all-different/duplicate constraint" | Admits the chain cannot forbid duplicate facts. |
| chain_circuit.rs:841 | "Simplification R18 (design choice): each offset distribution is conditioned on its endpoint token" | Marked design departure. |
| chain_circuit.rs:1587, 1592 | "Simplification R17 (design choice): temperature sharpens relation identity … not fully tempered" and "Extra adaptation (H107 candidate 1)" | Marked extra adaptation; ledger H107 owns it. |
| chain_circuit.rs:78, 84, 1011 | "H149 gate-logit residuals", "H149 extra adaptation", "H149 logits in edge order" | Extra adaptations (C6, C7) with no sizing basis. |
| chain_circuit.rs:100, 270, 1648 | "H146" soft-evidence factors | Experiment-ledger tags, not deferrals. |
| factor_constraints.rs:531 | "Simplification R24 (operational-limit fallback): oversized components use probability-ordered greedy hard-valid assignments, not a global MAP optimum." | Admits a stand-in answer when limits C35-C37 are exceeded. |
| factor_constraints.rs:728, 743 | "training-only zero-observed-violation candidate; requires ontology review", "ontology review required" | Rule candidates are explicitly not decisions. |
| chain_partial.rs:636-637, 644-646 | test-only: "alias sets take slot programs again, as before their leaf was exact in the plain chain"; production: `let aliases = false;` | A switched-off path kept for a test reference (C31). |
| chain_likelihood.rs:853-854, 868, 875, 879, 881, 1055, 1066, 1087, 1092 | closure/variable named `placeholder`, expect messages "soft evidence placeholder", "byte tilt placeholder", "byte law placeholder", "byte sum placeholder" | Plumbing: one-element zero tensors stand in for optional inputs in a fixed 29-tensor argument list. Not a postponed decision. |
| chain_kernels.rs:26 | "A finite stand-in for a shift that may be −∞; the shift cancels exactly." | Numerical helper `finite_shift`; not a deferral. |
| chain_circuit.rs:1288, 1327 | "the test-only reference `TEMPERED_PRESENCE`" | Test-only comparison flag. |

### Worst five

1. **C35-C37 (`SolverLimits`: 10 slots, 65 536 assignments, 65 536 total).** Once a rule-linked group of candidate facts exceeds any one of these hand-set numbers, `project_facts` stops the exact search and keeps facts greedily by probability (`factor_constraints.rs:491-552`), so which facts survive depends on three chosen counts. The total budget equals the per-group budget, so a single large group can send every later group to fallback `[INFERENCE]`. (Production reads the same values from `config.guidance`.)
2. **C15 (R17, EMPTY-versus-positive presence held at temperature 1).** Decoding at γ ≠ 1 does not sharpen whether a slot is EMPTY, only which relation it holds (`chain_circuit.rs:1587-1612`), so the keep/drop decision per slot stays at the learned presence odds whatever temperature is chosen. It is a marked "design choice" with no paper citation.
3. **C13 (R14, EMPTY is local; count is decided outside the circuit).** The number of facts is not modelled by an absorbing END state (`chain_circuit.rs:7`), so the count of surviving slots rests on whatever outside rule decides it (the count/dependence thresholds the owner already flagged in AGENTS.md:36), not on a circuit-computed quantity.
4. **C32 (24 uniforms per slot) together with C31 (`aliases = false`).** The 24 is a hand-set budget about 5 above the 19 a slot actually uses (`chain_queries.rs:424,1264`), and C31 hard-wires the alias-set path off in production (`chain_partial.rs:646`), so alias-set slots always use the token-level plus byte-leaf route and never the program route; both are unexplained constants in the draw/evidence path.
5. **C1 and C6/C7 (states 1024; the gate residual is one linear layer H→4096; position path is one H→H layer).** The circuit's capacity is set by 1024 states, G=32 (a paper value from a different setting, C2) and two single-layer extras with no sizing argument (`chain_circuit.rs:35,55,59`); AGENTS.md "Faithful first" asks for generous, judged sizes and none is recorded here.

Not in the worst five but notable: C41 (ontology candidate thresholds 1000 / 100) is hand-set but, as far as `rg` shows, has no non-test caller, so it distorts nothing today.

---

# Slice: train

### Audit of hand-set values and deferred decisions: slice T (config, model, lib, train)

Worktree branch h165-learned-keep-network. Read-only; nothing in the repository was edited. AGENTS.md read first. Test code (`#[cfg(test)]` modules, `*_tests.rs`, `*_regressions.rs`) is out of scope.

### Files read

Every file below was read top to bottom through its last non-test line (total lines / non-test lines read).

- `src/config.rs`: 488 lines (non-test part: lines 1-320)
- `src/model.rs`: 664 lines (non-test part: lines 1-334)
- `src/lib.rs`: 22 lines
- `src/train/mod.rs`: 16 lines
- `src/train/checked_training_negatives.rs`: 310 lines (non-test part: lines 1-171)
- `src/train/checkpoint_bundle.rs`: 821 lines (non-test part: lines 1-717)
- `src/train/checkpoint_conversion.rs`: 181 lines (non-test part: lines 1-178)
- `src/train/checkpoint_conversion/migrate.rs`: 2404 lines (non-test part: lines 1-1334)
- `src/train/checkpoint_conversion/migrate_revision.rs`: 239 lines
- `src/train/checkpoint_conversion/schedule.rs`: 77 lines
- `src/train/count_fit.rs`: 585 lines (non-test part: lines 1-582)
- `src/train/dataset_label_conversion.rs`: 77 lines (non-test part: lines 1-48)
- `src/train/keep_fit.rs`: 244 lines (non-test part: lines 1-241)
- `src/train/production_checkpoint.rs`: 291 lines (non-test part: lines 1-239)
- `src/train/production_circuit_optimizer.rs`: 655 lines (non-test part: lines 1-367)
- `src/train/production_data.rs`: 1228 lines
- `src/train/production_gold_likelihood.rs`: 407 lines (non-test part: lines 1-403)
- `src/train/production_gradient.rs`: 370 lines (non-test part: lines 1-238)
- `src/train/production_hardest.rs`: 178 lines (non-test part: lines 1-154)
- `src/train/production_head_targets.rs`: 351 lines (non-test part: lines 1-95)
- `src/train/production_loop.rs`: 1739 lines (non-test part: lines 1-1081)
- `src/train/production_memory.rs`: 175 lines (non-test part: lines 1-155)
- `src/train/production_packing.rs`: 370 lines (non-test part: lines 1-226)
- `src/train/production_query.rs`: 378 lines
- `src/train/production_recovery.rs`: 673 lines (non-test part: lines 1-312)
- `src/train/production_triplet.rs`: 1952 lines
- Test-only files not read: `src/train/*_tests.rs`, `src/train/production_recovery_regressions.rs`, test modules inside the files above. `src/train/production_gold_likelihood.rs` lines 166-298 were read by scan for literals only (a diagnostic report, no training effect).

### Table of hand-set values and decisions

Prefix T = slice T. `Simplification Txx` markers in the code use the same letters but are a different numbering; they are listed in the table by their marker name.

| ID | File:line | Name / literal | Value | What it controls (plain words) | Class | Stated basis in code or docs | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| T1 | src/config.rs:26 | CIRCUIT_FLOW_MOMENTUM | 0.9 | momentum of the circuit-weight (Eq.9) updates | optimizer | "S2 A.1 Anemone EM with momentum 0.9" | paper value | Paper value was measured for LLM block diffusion (LLaDA/Dream), not for fact-field circuits. |
| T2 | src/config.rs:29 | CIRCUIT_STEP | [[0.3,0.03],[0.2,0.1]] | start and end step size α of the circuit-weight update, circuit-first and joint phase | optimizer | "S2 Table 5": LLaDA rows 0.3→0.03, Dream 0.2→0.1 | paper value | Measured for 8B/7B text-diffusion LLMs, a different setting; phase 1 and 2 values are copied from two different models. |
| T3 | src/config.rs:35 | CIRCUIT_ACCUMULATION | [64*32, 400*32] = [2048, 12800] | number of target variables gathered before one circuit step | optimizer | "S2 Table 5 Block accum. threshold" (64 and 400 blocks) × 32 positions, then declared "necessary adaptation" | paper value | Paper counts response blocks of 32 tokens; here "position = target variable", an unmeasured substitution of 32 per block. |
| T4 | src/config.rs:36 | CIRCUIT_STEP_FLAT_FRACTION | 0.1 | share of the schedule where the circuit step stays at its first value | optimizer | doc "flat for the first tenth, then cosine"; not separately cited | hand-set, no basis | Comment lumps it with S2 Table 5 but no table value is named for the flat part. |
| T5 | src/config.rs:38 | GATE_LEARNING_RATE | 1e-3 | rate of the gate head ("Router LR") and (keep_fit.rs:86) the keep network's AdamW start rate | optimizer | "S2 Table 5 Router LR 10⁻³" | paper value | Paper router LR is for an LLM MoE router; here also reused as the learning rate of the keep network (keep_fit.rs:86), which is not a router. |
| T6 | src/config.rs:128 | LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER | 5.0 | learning-rate multiplier for the n-gram hash tables | optimizer | docs/references/lngram.md:143: paper §3.1 "higher learning rate and no decay"; the official build_lngram_optimizer_param_groups supplies the "×5 / decay 0" defaults | paper value | Paper/official-code value for Lngram tables; applied at production_loop.rs:193. The Lngram paper measured it in its own setting. |
| T7 | src/config.rs:129 | LNGRAM_TABLE_WEIGHT_DECAY | 0.0 | weight decay on n-gram tables | optimizer | same as above (×5 / decay 0) | paper value | Applied at production_loop.rs:234. |
| T8 | src/config.rs:110 | OptimizerConfig.learning_rate | 2e-4 | peak learning rate of the main AdamW | optimizer | none | hand-set, no basis | Default; the run may override it on the command line (see production_loop). |
| T9 | src/config.rs:111 | OptimizerConfig.warmup_steps | 100 | steps of linear learning-rate warm-up | optimizer | none | hand-set, no basis | Also warms up the soft-mask and gate rates (config.rs:155,163). |
| T10 | src/config.rs:112 | OptimizerConfig.final_learning_rate_fraction | 0.1 | end-of-cosine rate as a fraction of the peak | optimizer | none | hand-set, no basis |  |
| T11 | src/config.rs:113 | OptimizerConfig.weight_decay | 0.05 | AdamW weight decay of the main group | optimizer | none | hand-set, no basis |  |
| T12 | src/config.rs:114 | OptimizerConfig.beta_1 | 0.9 | Adam first-moment decay | optimizer | common default | hand-set, no basis | Library-standard value, no citation. |
| T13 | src/config.rs:115 | OptimizerConfig.beta_2 | 0.999 | Adam second-moment decay | optimizer | common default | hand-set, no basis | Library-standard value, no citation. |
| T14 | src/config.rs:116 | OptimizerConfig.epsilon | 1e-8 | Adam denominator epsilon | numerical | common default | numerical |  |
| T15 | src/config.rs:117 | OptimizerConfig.gradient_clip_norm | 1.0 | global gradient-norm clip | optimizer | none | hand-set, no basis | Soft-mask scalars and gate head are outside the clip (config.rs:119-120,37). |
| T16 | src/config.rs:118 | lngram_tables_reference_rule | true | switches the n-gram table rate multiplier and zero decay on | optimizer | none | hand-set, no basis | A boolean switch for the 5.0 multiplier; a second path kept as a config key. |
| T17 | src/config.rs:121 | OptimizerConfig.soft_mask_learning_rate | 1e-2 | learning rate of the six soft-mask scalars and soft-evidence strengths | optimizer | "S1 App. B.1" | paper value | Paper value from S1's own setting; parameters can move. |
| T18 | src/config.rs:124 | OptimizerConfig.schedule_start | 0 | first step of the current schedule | optimizer | bookkeeping | derived | Set by the resume/phase-change rule (production_loop.rs:377, schedule.rs), not by hand. |
| T19 | src/config.rs:126 | OptimizerConfig.schedule_continuation | None / [at, former_end] | stretches remaining cosine after a restart | optimizer | bookkeeping | derived | Set by the resume/phase-change rule (production_loop.rs:377, schedule.rs), not by hand. |
| T20 | src/config.rs:154-155,170 | cosine factor 0.5(1+cos πp) | 0.5, π | shape of the learning-rate and circuit-step decay | optimizer | standard cosine | numerical |  |
| T21 | src/config.rs:176 | GuidanceConfig.max_component_slots | 10 | largest connected group of slots the guidance joint enumerates exactly | safety cap | none | hand-set, no basis | Not stated as derived from memory; says nothing when exceeded here (guidance is outside slice). |
| T22 | src/config.rs:177 | GuidanceConfig.max_assignments | 65_536 | most assignments enumerated per component | safety cap | none | hand-set, no basis | Chosen cap, 2^16; not reported-when-reached in this file. |
| T23 | src/config.rs:178 | GuidanceConfig.max_total_assignments | Some(65_536) | total enumerated assignments per document | safety cap | none | hand-set, no basis | Chosen cap. |
| T24 | src/config.rs:179-189 | GuidanceConfig.readout_trajectories | 8 (was 4 until 2026-12-09) | independent trajectories per document at extraction; fact probability = trajectory frequency | output | doc comment now states the measurement: mean agreement F1 0.270, 0.423, 0.487, 0.642 for R = 1, 2, 4, 8 (H165 fitted bundle, 10 validation documents, 3 seeds); the rule picks 8, still rising | measured by the stated rule | Former quote: "kept until that runs on a trained checkpoint (pending)". AGENTS.md still lists it as a placeholder (not edited here). |
| T25 | src/config.rs:192 | TrainConfig.sampling_seed | 3 | random seed | data | none | hand-set, no basis | A seed, not a threshold. |
| T26 | src/config.rs:195 | TrainConfig.max_document_tokens | 512 | documents longer than this are dropped from training (prepare_example returns None) | data | none | hand-set, no basis | Matches model.rs:228 `.min(512)`; encoder max_tokens is elsewhere. Drops documents silently into an "over_length" list (count_fit.rs:128-129). |
| T27 | src/config.rs:198 | TrainConfig.soft_mask_probability | 0.8 | chance that the attached pass reads the soft mask of a detached first pass | objective | "S1 Algorithm 1, p_sm, App. C.3" | paper value | Paper value for S1's own training setting. |
| T28 | src/config.rs:203 | RelationExtractorConfig.span_prior default | SpanPriorConfig::new(28) | maximum width (in tokens) of a source mention span | output | AGENTS.md: "span width (28) measured in docs/faithful_head_plan.md and left for the owner" | hand-set, deferred | Spans wider than 28 tokens cannot be produced; AGENTS.md says it is measured but "left for the owner". |
| T29 | src/config.rs:271 | validate: encoder d_model | 640 | required encoder width | architecture | none | hand-set, no basis | Hard-coded; any other width is refused. |
| T30 | src/config.rs:272 | validate: denoiser hidden | 512 | required denoiser width | architecture | none | hand-set, no basis |  |
| T31 | src/config.rs:273 | validate: encoder blocks | 20 | required encoder block count | architecture | none | hand-set, no basis |  |
| T32 | src/config.rs:228 | for_tokenizer: Backbone15Config::a5() | a5 preset | the encoder backbone preset (depth/width/schedule) | architecture | name only | hand-set, no basis | Preset defined in dre-encoder (outside slice). |
| T33 | src/config.rs:230 | for_tokenizer: TripletDenoiserConfig::new() | defaults | denoiser widths and depths | architecture | defined elsewhere | hand-set, no basis | Defaults live in dre_relations (another slice). |
| T34 | src/config.rs:191 | TrainConfig.freeze_encoder | true | whether the encoder is trained | optimizer | none | hand-set, no basis | Default frozen encoder. |
| T35 | src/config.rs:190 | TrainConfig.phase | CircuitFirst | starting training phase | optimizer | "plan §A3.4" | hand-set, no basis |  |
| T36 | src/config.rs:66 | LOCAL_ATTENTION_POLICY radius 24 | 24 (policy string; value from dre_attention) | local attention radius | architecture | "all_local_attention_fixed_radius24_v1" | hand-set, no basis | Fixed identity; validated at config.rs validate. |
| T37 | src/model.rs:15 | RELATION_DEFINITION_GAIN_INITIAL | 0.02 | starting scale of the relation-definition vectors (RmsNorm gain) | initial value | "matching the v18 input scale" | learned | The gain is a learned RmsNorm parameter (model.rs:165-168) and can move; 0.02 is only the start, inherited from an older flat mean ×0.02. |
| T38 | src/model.rs:17 | RELATION_DEFINITION_HEADS | 4 | number of attention-pooling heads over a definition's tokens (H159) | architecture | "H159 uses four independently scored, disjoint slices" | hand-set, no basis | Fixed head count; 512 must divide by it. |
| T39 | src/model.rs:38 | EncoderBankProjection tail init limit | 1/√(added) uniform ± | initial range of the extra 128 rows of the 640→512 bank maps | initial value | rule is 1/√fan | learned | Matrix is trainable; first 512 rows start at identity ("residual lift"). |
| T40 | src/model.rs:49 | relay_norm width | 4 * encoder_width | RmsNorm over the 4 relay streams | architecture | "four streams" of encoder | hand-set, no basis | Stream count 4 comes from encoder. |
| T41 | src/model.rs:228 | prepare_relation_inventory_from_ids row_limit | max_tokens.min(512).max(longest) | tokens packed into one row when encoding relation definitions | safety cap | none | hand-set, no basis | Chosen packing cap; duplicates the 512 of config.rs:195. |
| T42 | src/model.rs:164 | relation_definition_pool | Linear(hidden→4), no bias | attention-pool scores of definitions | architecture | "H159" | hand-set, no basis |  |
| T43 | src/model.rs:170 | relation_definition_projection | identity 512×512 init | projection after the norm | initial value | "warm" | learned | Trainable, starts at identity. |
| T44 | src/train/checked_training_negatives.rs:95 | document filter | split=="train", source in {redfm, sredfm} | which documents may carry checked negatives | data | none | hand-set, no basis | Dataset names hard-coded in the loader. |
| T45 | src/train/keep_fit.rs:83 | fit_kept AdamW weight decay | 0.0 | decay of the keep-network fit | optimizer | "at the keep group's rate without weight decay" | hand-set, no basis | Burn AdamWConfig::new() defaults (beta 0.9/0.999, eps 1e-5) are used unstated. |
| T46 | src/train/keep_fit.rs:83 | fit_kept AdamW betas/epsilon | burn defaults 0.9 / 0.999 / 1e-5 | keep-fit Adam moments | optimizer | library default | hand-set, no basis | Library default epsilon 1e-5 differs from the 1e-8 used for the main optimizer. |
| T47 | src/train/keep_fit.rs:86 | keep fit start rate | GATE_LEARNING_RATE = 1e-3 | keep-network fit learning rate | optimizer | "at the keep group's rate" | paper value | Router LR from S2 Table 5 reused for a different network; also reduced ×0.1 twice (count_fit constants). |
| T48 | src/train/keep_fit.rs:42 | microbatch_examples loss weight argument | 1.0 (own probability) | every keep-fit trajectory is an own trajectory | objective | doc "every trajectory an own trajectory" | derived | Structural. |
| T49 | src/train/count_fit.rs:35 | PATIENCE | 3 | passes without improvement before a fit stops or lowers its rate | optimizer | "Prechelt 1998, s = 3" | paper value | Prechelt's early-stopping criteria were for generic neural net training, not this fit; reused by keep_fit.rs. |
| T50 | src/train/count_fit.rs:37 | BATCH | 64 | states per count-fit optimizer step | optimizer | none | hand-set, no basis | Also the chunk size for reading laws (count_fit.rs:231). |
| T51 | src/train/count_fit.rs:39 | LEARNING_RATE | 1e-3 | count-fit AdamW start rate | optimizer | none ("the fit's own AdamW") | hand-set, no basis |  |
| T52 | src/train/count_fit.rs:40 | WEIGHT_DECAY | 0.05 | count-fit weight decay | optimizer | "the network group's" | hand-set, no basis | Copy of main optimizer's 0.05. |
| T53 | src/train/count_fit.rs:41 | MAX_PASSES | 200 | cap on fit passes | safety cap | "only guards a non-stopping fit" | safety cap | Chosen, not derived from machine; reached silently (loop just exits). Also keep_fit.rs:88,135. |
| T54 | src/train/count_fit.rs:43 | RATE_FACTOR | 0.1 | learning-rate cut on a plateau | optimizer | "H096, review F4" | hand-set, no basis | Reused by keep_fit.rs. |
| T55 | src/train/count_fit.rs:44 | RATE_REDUCTIONS | 2 | number of plateau rate cuts before stop | optimizer | "H096, review F4" | hand-set, no basis | Reused by keep_fit.rs. |
| T56 | src/train/count_fit.rs:48 | POOLED_DROPOUT | 0.5 | share of pooled-projection units zeroed during the count fit | objective | "judgement, H095: with about 1,000 fit states the pooled encodings otherwise let the network memorise documents" | hand-set, no basis | Self-declared "judgement". |
| T57 | src/train/count_fit.rs:128 | prepare_example max_document_tokens | config.train.max_document_tokens (512) | over-length documents dropped from the fit | data | config | hand-set, no basis | Over-length documents are only reported. |
| T58 | src/train/count_fit.rs:190 | law_inputs filled | (slots − empty_mass).max(0.0) | derived expected filled slots | numerical | clamped at 0 | derived | Clamp only against rounding. |
| T59 | src/train/count_fit.rs:82 | select(): sizes [fit, stopping, reporting] | from CLI --sizes | how many documents per fit part | data | "Simplification T13 (design choice)": seeded hash order of trusted training documents | hand-set, no basis | Sizes are command-line values chosen by the operator; no rule. |
| T60 | src/train/count_fit.rs:82 | select(): seed string | CLI --seed | seed of the pinned document order | data | Simplification T13 | hand-set, no basis |  |
| T61 | src/train/count_fit.rs:439 | KEY_SET_STRIDE | 1_000_000 | spacing between random-key sets "A" and "B" of the trainer's step counter | data | "key set A is the draw the next update would make, key set B a disjoint one" | numerical | Assumed larger than any training step count; reused by keep_fit.rs:129. |
| T62 | src/train/count_fit.rs:283 | fit(): reset_fit_network | zero count output, seeded downstream | starting values of the count network in the fit | initial value | "Simplification T12 (design choice)" | learned | Count network starts at the prior (zero residual); parameters move. |
| T63 | src/train/count_fit.rs:290 | fit(): optimizer | AdamWConfig::new().with_weight_decay(0.05) | burn defaults for betas/epsilon | optimizer | none | hand-set, no basis | beta 0.9/0.999, eps 1e-5 (burn defaults). |
| T64 | src/train/checkpoint_conversion.rs:113-136 | average_weights mean | uniform arithmetic mean over inputs (f64); intrinsic ρ, W as log-mean-exp, renormalised | how several checkpoints are merged into one | initial value | none (no citation for equal weights) | hand-set, no basis | Every input weighs the same whatever its step count or score; the Adam state is thrown away ("fresh_optimizer_initialization"). |
| T65 | src/train/checkpoint_conversion/migrate.rs:250 | COUNT_INPUT insert offset/rows | offset 2·COUNT_POOLED_WIDTH, 4 new rows | where new count-network input rows are inserted on migration | initial value | none; layout of count_first inputs | learned | New rows are zero-filled and the weights can move; offsets restate the input layout. |
| T66 | src/train/checkpoint_conversion/migrate.rs:251 | FIELD_QUERY_INPUT insert | offset 5·hidden+2·CHAIN_FIELDS, 2·CHAIN_FIELDS rows (=10) | new field-query input rows on migration | initial value | none | learned | Zero-filled on migration, trainable. |
| T67 | src/train/checkpoint_conversion/migrate.rs:252 | LINKER_INPUT insert | offset 9·hidden+18, 6 rows | new same-entity-linker input rows on migration | initial value | none | learned | Zero-filled on migration, trainable. |
| T68 | src/train/checkpoint_conversion/migrate.rs:86 | SPAN_STRENGTH_FLOOR | f32::MIN_POSITIVE | replaces a non-positive span-pair strength before inverse softplus | numerical | reported in the receipt (span_strength_clamps) | numerical | Only for old checkpoints. |
| T69 | src/train/checkpoint_conversion/migrate.rs:481 | legacy transition lift | repeat the one shared 5-state transition matrix for all 5 edges | how an old shared transition law becomes five edge laws | initial value | none | derived | Each edge starts as the old shared law; Eq.(9) can then move them apart (intrinsic, no Adam). |
| T70 | src/train/checkpoint_conversion/migrate.rs:538 | zero-initialised tensors on migration | zeros for H149 circuit tensors and final relay output | starting value of new circuit/relay output tensors | initial value | none | learned | Zero output start is a choice; weights train afterwards (unless circuit-first freezes them). |
| T71 | src/train/checkpoint_conversion/migrate.rs:550-557 | introduced-parameter init | zeros: endpoint_interaction_out, graph update_gate.weight, sparse norm_gate; ones: graph update_gate.bias and q/k/v norm gammas | starting value of newly added gate/norm parameters | initial value | none | learned | update_gate.bias=1.0 opens the graph gate at sigmoid(1)=0.73 at start; trainable. |
| T72 | src/train/checkpoint_conversion/migrate.rs:561-566 | relay norm gain init | 1.0 | starting gain of the relay RmsNorm on migration | initial value | none | learned | Trainable gain. |
| T73 | src/train/checkpoint_conversion/migrate.rs:582-587 | hidden_start_byte_scale init | 0 (two scalars) | starting hidden-start byte scale | initial value | "A legacy checkpoint used a token-only expectation" | learned | Trainable. |
| T74 | src/train/checkpoint_conversion/migrate.rs:899-901 | migrate_lngram_dilation | smoothing_dilation 3 → 1 | rewrites an old config's n-gram smoothing dilation | architecture | none | hand-set, no basis | Only when the old value is exactly the old stock 3. |
| T75 | src/train/checkpoint_conversion/migrate.rs:920 | span_prior precision default | Precision::Fp32 | precision assigned to an old config that lacks it | numerical | none | numerical |  |
| T76 | src/train/checkpoint_conversion/migrate.rs:1085-1088 | keep network fresh init | initial_bytes(fresh target model) | starting weights of the keep network for every warm start | initial value | migrate_revision.rs:90 "no earlier model holds it, so every warm start adds it fresh" | learned | Weights come from the fresh model initialiser in dre_relations (outside this slice); no Adam state. |
| T77 | src/train/checkpoint_bundle.rs:286 | relation_prior | "uniform" | manifest note on the initial relation distribution of masked predicate fields | output | none | hand-set, no basis | A label written into every manifest; I did not find code in my slice that reads it as a number. |
| T78 | src/train/checkpoint_bundle.rs:447 | intrinsic row-sum tolerance | 2e-5 | how far a probability row may be from summing to 1 | numerical | none | numerical |  |
| T79 | src/train/production_circuit_optimizer.rs:123-132 | least_log_weight | ln(2^-149) ≈ −103.28 | lowest log weight a positive circuit weight may keep after an Eq.(9) step | numerical | doc comment derives it from the smallest positive f32 and S2 Prop. 3.1(i) | derived | Derived from f32 range; a child already below it is not raised. |
| T80 | src/train/production_circuit_optimizer.rs:273,277 | circuit momentum use | β = CIRCUIT_FLOW_MOMENTUM, bias correction 1−β^(T+1) | Anemone momentum on flows | optimizer | S2 A.1, Anemone §5.1 | paper value | See config.rs:26. |
| T81 | src/train/production_gradient.rs:82 | clip_scale | max_norm/norm when norm>max_norm | global-norm clipping (max_norm = config gradient_clip_norm = 1.0) | optimizer | none | derived | Rule is standard; the 1.0 is config.rs:117. Comment at :94-96 records a clip scale of 1e-3 seen on 2026-11-20 run-1. |
| T82 | src/train/production_head_targets.rs:24 | boundary-error sources | "sredfm","redfm","klue","webred" | which sources treat an overlap with a partial annotation as a known false answer | data | doc comment "partial-source overlap negatives" | hand-set, no basis | Hand-listed dataset names; an overlapping wrong span becomes a confident negative. |
| T83 | src/train/production_head_targets.rs:36 | canonical entity ids | "redfm","sredfm" use Wikidata source_id | which sources have canonical entity IDs | data | doc comment | hand-set, no basis |  |
| T84 | src/train/production_head_targets.rs:88 | exhaustive source | "redocred" only | only an unmatched output on this source counts as a false fact | data | "Only an exhaustive source can establish..." | hand-set, no basis |  |
| T85 | src/train/production_memory.rs:13 | MINIMUM_RESERVE_BYTES | 27_000_000_000 | host memory that must stay free; below it the trainer exits with code 75 | safety cap | none; also the default memory_headroom_bytes (production_loop.rs:85) | safety cap | Chosen, not derived from the machine; reported by the memory-guard error and the `finish` line. |
| T86 | src/train/production_memory.rs:14 | CHECKPOINT_MARGIN_BYTES | 3_000_000_000 | extra free memory above the reserve where a graceful checkpoint+stop is requested | safety cap | none | safety cap | Chosen. |
| T87 | src/train/production_memory.rs:135 | memory guard poll | 100 ms | how often free memory is read | numerical | none | numerical |  |
| T88 | src/train/production_packing.rs:106,13 | PACKING_POLICY and padded lengths | power-of-two shape buckets; length_bucket passed in | how documents are packed into physical microbatches | architecture | "triplet_source_rows_length_grouped_v2" | derived | Rows/tokens/slots limits are run options (see production_loop.rs:82); packing itself is a deterministic rule. |
| T89 | src/train/production_query.rs:53 | NOISE_BINS | 10 | number of equal bins of t in the loss-by-noise report | evaluation | "Reporting resolution" | hand-set, no basis | Report only. |
| T90 | src/train/production_query.rs:60 | ENTROPY_BINS | 160 | bins of the soft-mask entropy histogram | evaluation | "Reporting resolution only" | hand-set, no basis | Report only. |
| T91 | src/train/production_query.rs:61 | ENTROPY_BIN_NATS | 0.05 | width of one entropy bin | evaluation | "Reporting resolution only" | hand-set, no basis | Report only. |
| T92 | src/train/production_query.rs:70-79 | soft_mask_entropy_bound | 5% quantile of −H; centre = LB/2; steepness = −10/LB | the starting soft-mask scalars S1 App. B.2 derives from the entropy histogram | evaluation | "S1 App. B.2 per family from the entropy histogram" | paper value | Computed from measured data by the paper's rule; this function only reports the suggestion — I did not find code in this slice that applies it, so the soft-mask scalars start elsewhere (dre_relations). |
| T93 | src/train/production_query.rs:164 | objective weight w(t) | 1/max(t, 1e-2) | inverse-noise weight of forward-hidden survivor fields (report text of INVERSE_MASK_FLOOR) | objective | "S2 Table 5 inverse-mask weighting" | paper value | See production_triplet.rs:50. |
| T94 | src/train/production_data.rs:28 | SOURCES mix | sredfm 0.35, redfm 0.20, redocred 0.20, klue 0.15, webred 0.10 | share of training tokens drawn from each source | data | docs/data_sources.md:213-219 "effective token-budget mixture" | hand-set, no basis | The doc states these shares as the owner's plan; no rule or measurement derives them. |
| T95 | src/train/production_data.rs:343 | trusted completeness sources | "redocred","redfm","sredfm" | which sources may carry a complete (trusted) fact inventory | data | none | hand-set, no basis | A hand list; trust still needs the inventory file. |
| T96 | src/train/production_data.rs:707-709 | silver language cap | 0.15 if sredfm has ≥7 shards, else 1.0 and language_cap_infeasible=true | per-language ceiling for SREDFM | data | docs/data_sources.md:211 "per-language maximum 15%" | hand-set, no basis | Cap and the 7-shard feasibility test (ceiling 0.15 needs ≥7 languages) are hand-chosen; the code records the infeasible case. |
| T97 | src/train/production_data.rs:958-969 | temperature_weights exponent | n^0.3 | language quota ∝ capacity^0.3, water-filled | data | docs/data_sources.md:63 cites mT5 §3.2 | paper value | mT5's exponent was measured for pre-training languages, not relation corpora. |
| T98 | src/train/production_data.rs:963 | water-fill tolerance | 1e-9 | stop when remaining quota below this | numerical | none | numerical |  |
| T99 | src/train/production_data.rs:854 | max passes per shard | 1 for sredfm, 20 for others | how many times a shard may be re-read | data | docs/data_sources.md:221 "cap small validated/gold corpora at 20 passes" | hand-set, no basis | Documented plan, no derivation. |
| T100 | src/train/production_data.rs:719,769 | loader bucket | 16 × documents_per_batch (or tokens_per_batch/16) | how many drawn documents sit in the length-grouping pool | safety cap | "16-batch bucket" comment line 549 | hand-set, no basis | Also sets how similar document lengths in a batch are. |
| T101 | src/train/production_data.rs:779-785 | length-similarity buckets | tokens ÷ 64, candidate pairs ÷ 16 | resolution used to group documents of similar size in a batch | data | none | hand-set, no basis | Affects which documents share a batch. |
| T102 | src/train/production_data.rs:188,727,903,1071,1161 | queue depths | workers×2 (×4 for the scan) | tokenizer pool prefetch depth | safety cap | none | hand-set, no basis | Speed only. |
| T103 | src/train/production_data.rs:651,664 | LoaderState version | 4 | loader snapshot format | data | format number | numerical | Structural. |
| T104 | src/train/production_data.rs:1126 | validation sample | `per_shard` lowest hash ranks per validation/checked shard (run option validation_per_shard, default 2 at production_loop.rs:83) | which documents decide the best checkpoint | evaluation | doc "Fixed bottom-hash subset per shard" | hand-set, no basis | Default 2 documents per shard drives the selection score and "best" bundle; no sizing rule. |
| T105 | src/train/production_loop.rs:81 | steps default | 10000 | number of training updates | optimizer | none | hand-set, no basis | Run option; also sets the schedule end. |
| T106 | src/train/production_loop.rs:81 | training_tokens default | 100_000_000 | token budget of the loader | data | docs/data_sources.md:213 "approximately 100M consumed tokens" | hand-set, no basis |  |
| T107 | src/train/production_loop.rs:81 | batch_documents | 16 | documents per logical batch | data | none | hand-set, no basis | batch_tokens default 0 = count-based; accumulation default 1. |
| T108 | src/train/production_loop.rs:82 | row_tokens/row_slots | 512 / 256 | physical row capacity (tokens, slots) | safety cap | none; AGENTS.md says slot count 256 "measured in docs/faithful_head_plan.md and left for the owner" | hand-set, deferred | Quote (AGENTS.md): "Slot count (256) and span width (28) are measured ... and left for the owner." |
| T109 | src/train/production_loop.rs:82 | max_padded_tokens/max_padded_slots | 2048 / 1024 | physical microbatch ceilings | safety cap | none | safety cap | Chosen; not derived from GPU memory or reported when reached (oversized_document flag only). |
| T110 | src/train/production_loop.rs:83 | slot_chunk | 64 | head execution width (denoiser.slot_chunk) | architecture | none | hand-set, no basis | Execution chunk, written into config at fresh start (:652). |
| T111 | src/train/production_loop.rs:84 | eval_interval | 24 | updates between validations | evaluation | none | hand-set, no basis | Run option. |
| T112 | src/train/production_loop.rs:84 | checkpoint_minutes | 30.0 | minutes between saves | safety cap | none | hand-set, no basis |  |
| T113 | src/train/production_loop.rs:84 | seed | 20261029 | training seed | data | none | hand-set, no basis | A seed. |
| T114 | src/train/production_loop.rs:85 | learning_rate/warmup_steps (ProductionOptions) | 2e-4 / 500 | written into the new run's config | optimizer | none | hand-set, no basis | OptimizerConfig's own defaults are 2e-4 / 100 (config.rs:110-111): two defaults disagree on warm-up; options win at a fresh start (:652-653). |
| T115 | src/train/production_loop.rs:93 | loader max_tokens | dre_encoder::EncoderConfig::new().max_tokens | documents over this token length are dropped | data | none; at fresh start config.train.max_document_tokens := encoder.max_tokens (:654) | hand-set, no basis | Dropped documents are counted ("over_encoder_max_tokens") but never trained on; the value is in dre_encoder (outside slice). |
| T116 | src/train/production_loop.rs:115 | length_bucket | 32 | padding granularity of document lengths in microbatch planning | architecture | none | hand-set, no basis |  |
| T117 | src/train/production_loop.rs:176 | REGISTERED_OWN_PROBABILITY | 0.5 | share of document occurrences that train on their own detached trajectory instead of the forward corruption | objective | "the registered mix (0.5)" (H070 ledger entry) | hand-set, no basis | Registered in the experiment ledger, not derived or taken from a paper; warm-up options exposure_warmup_start_step/updates default 0/0 (:80). |
| T118 | src/train/production_loop.rs:169-170 | group learning rates | soft-mask rate = optimizer.soft_mask_learning_rate (1e-2), gate/keep rate = GATE_LEARNING_RATE (1e-3), warm-up then constant | rates of three parameter groups outside the clip | optimizer | S1 App. B.1; S2 Table 5 Router LR | paper value | Keep network (:229) shares the gate-head rate; no source gives a rate for it. |
| T119 | src/train/production_loop.rs:223-224 | AdamW betas, epsilon, weight decay | config.beta_1 0.9, beta_2 0.999, epsilon 1e-8, weight_decay 0.05 | main optimizer moments and decay | optimizer | none | hand-set, no basis | Weight decay 0.05 is applied to every group except NO_DECAY, AUXILIARY_NO_DECAY, SOFT_MASK, GATES, KEEP (:204-214). |
| T120 | src/train/production_loop.rs:251 | clip exemption (Simplification T14) | count, linker, gate, keep, soft-mask params outside the global clip | which parameters the global clip ignores | optimizer | "the observed ~0.037 clip scale drove auxiliary Adam gradients into ε's regime" | fitted once, frozen in source | Chosen after observing a clip scale 0.037; the clip norm 1.0 itself stays hand-set. |
| T121 | src/train/production_loop.rs:273-283 | circuit-first freeze | only circuit leaf projections and count heads trained; gates zeroed | which parameters train in the circuit-first phase | optimizer | "S2's LLaDA rows train no router" | paper value | Phase split copied from S2 Table 5. |
| T122 | src/train/production_loop.rs:403 | SKIPS_PER_STEP | 3 | batches that may be skipped at one step before the trainer stops | safety cap | "run review 3, item 4" | hand-set, no basis | A fourth failing batch stops training; skips are recorded, counted and written to metrics. |
| T123 | src/train/production_loop.rs:645 | production vocab size | 131072 | required tokenizer size outside trial runs | architecture | none | hand-set, no basis | Hard-coded; fixture models are trial-only. |
| T124 | src/train/production_loop.rs:701 | validation order | sort by tokens/32 | ordering of the held-out set | evaluation | none | hand-set, no basis | Affects batching only. |
| T125 | src/train/production_loop.rs:975,981,1034 | profile-microbatch cohort | 513..=768 tokens, batch ∈ {1,2,4,8,16}, tokens 768 | diagnostic profiling selection | evaluation | none | hand-set, no basis | Profiling tool only. |
| T126 | src/train/production_loop.rs:621 | signals | 15 and 2 stop the trainer | SIGTERM/SIGINT handling | safety cap | none | numerical | Structural. |
| T127 | src/train/production_query.rs:338-340 | triplet_plans slot reservation | max_slots per document | slots each document reserves in packing | safety cap | comment "Keep the per-document slot reservation until the query pass has its own planning and replay limits" | hand-set, deferred | Quote: "until the query pass has its own planning and replay limits". max_slots is a mandatory run option with no default (production_loop.rs:99-101). |
| T128 | src/train/production_recovery.rs:206 | OOM split | max(documents/2, 1) | how a batch that hit an allocation refusal is split on replay | safety cap | none | hand-set, no basis | Halving rule; a single document that refuses halts the run (exit 78), per AGENTS.md "Cost before build". |
| T129 | src/train/production_recovery.rs:76-92 | exit codes | 70, 78, 79, 75 | process exit statuses | safety cap | none | numerical | Structural. |
| T130 | src/train/production_gold_likelihood.rs:97 | PLACEMENT_SEED | 0 | stream label of the report's placement draws | evaluation | doc: "a stream label and not a tuned value" | numerical | Not a tuned value. |
| T131 | src/train/production_gold_likelihood.rs:175 | impossible-edge cost | (1+min(slots,gold))·5·(−ln f64::MIN_POSITIVE) | cost above which a matching edge is dropped in the old cost-matched report | numerical | doc comment "underflow-floor costs" | numerical | Report only. |
| T132 | src/train/production_triplet.rs:43-48 | RNG purposes | 40..45 | stream labels for time, soft mask, lifetime, alias, reveal, exposure draws | numerical | none | numerical | Structural. |
| T133 | src/train/production_triplet.rs:50 | INVERSE_MASK_FLOOR | 1e-2 | lower bound of the inverse-noise weight 1/max(t,−t ln t,1e-2); largest weight 100 | objective | "S2 Table 5 inverse-mask weighting"; docs/codpula_paper_audit.md:122 says Table 5 lists "Inv.-mask weighting 10⁻²" "without defining it"; docs/soft_masked_diffusion_design.md:46 lists "the weighting floor" as "Left to the implementer by S2" | paper value | The paper gives the number without a definition, so using it as a floor is an interpretation; measured on LLM text diffusion, not facts. |
| T134 | src/train/production_triplet.rs:1239 | midpoint offset | 0.5/16_777_216 (half a unit of 2^-24) | keeps sampled levels strictly positive (the reveal levels it also kept positive are gone, H167) | numerical | comment "keeps every reveal level positive" | numerical |  |
| T135 | src/train/production_triplet.rs:1102 | forward_hidden_extra_weight | 1/max(level, −level·ln level, 1e-2) − 1; 0 on own rows | extra weight on hidden survivor fields in forward rows | objective | "Integrating over τ gives the uncapped exposure −t ln(t)" (own derivation) and S2 Eq.(7) | derived | The shape is derived by the code's own integral; the floor is INVERSE_MASK_FLOOR above. |
| T136 | src/train/production_triplet.rs:1117 | own_trajectory draw | uniform < own_probability (default 0.5) | which branch a document occurrence takes | objective | REGISTERED_OWN_PROBABILITY | hand-set, no basis | See production_loop.rs:176. |
| T137 | src/train/production_triplet.rs:1240 | soft mask draw | uniform < config.train.soft_mask_probability (0.8) | chance the attached pass reads the detached first pass's soft mask | objective | S1 Algorithm 1 p_sm | paper value | See config.rs:198. |
| T138 | src/train/production_triplet.rs:1260 | own row start level | 1.0 | own-trajectory exposure starts fully hidden at t=1 | objective | "adaptive clock" | derived | Structural: diffusion starts at t=1. |
| T139 | src/train/production_triplet.rs:1270,1306,1582 | call limits | max_calls (mandatory run option) | own-trajectory calls per document; the last call keeps all fields | safety cap | production_loop.rs:57 "Mandatory operational safety call cap; never a schedule or learned stop" | safety cap | Reported when reached (metric call_cap_exits). AGENTS.md says calls per block (8) is a placeholder; the value is supplied by the caller outside this slice. |
| T140 | src/train/production_triplet.rs:1328,1431,1517,1709 | temperature argument | 1.0 | unit temperature for every step call in training | objective | REVERSE_POLICY "unit_temperature" | derived | Exact normalised joint (no tempering), as the contract requires. |
| T141 | src/train/production_triplet.rs:398 | compact_exposure | compact when ≥ 25% of rows have stopped, or max slots or tokens drop | when the exposure batch is rebuilt without finished rows | safety cap | none | hand-set, no basis | Speed only; same values either way. |
| T142 | src/train/production_triplet.rs:1819 | loss assembly | (weighted_nll + linker + role_argument).sum()/n_documents; keep loss added with weight 1/n_documents | relative weight of content NLL, entity-linker BCE, direct pointer NLL, keep BCE | objective | Simplification T07 (paper rule), T10, T11 | hand-set, no basis | Linker, role-pointer and keep terms each have unit weight; none is measured or derived. |
| T143 | src/train/production_triplet.rs:1623 | at_capacity test | before == max_slots and missing mass beyond > 0 | exit type counted when slots are full | evaluation | none | derived | Report only. |
| T144 | src/train/production_triplet.rs:226 | checked-negative sources | "klue","webred" judge other predicates on a labelled pair; others only via checked_negatives | which sources supply known-false facts | data | comment "A partial Re-DocRED record has no blanket-negative privilege" | hand-set, no basis | Hand list of dataset names. |
| T145 | src/train/production_triplet.rs:160 | Simplification T01 | mention variants collapse to one fact identity | how gold facts are defined | objective | marker says "task adaptation" | derived | Forced by the task (fields per fact, entity-level labels). |
| T146 | src/train/production_triplet.rs:307 | Simplification T02 | corruption draws one concrete mention alias | which alias a surviving fact shows | objective | "task adaptation" | derived |  |
| T147 | src/train/production_triplet.rs:539 | Simplification T03 | facts have no fixed positions; lifetime draw picks the slot's fact | slot-to-fact assignment | objective | "task adaptation" | derived |  |
| T148 | src/train/production_triplet.rs:508 | Simplification T04 | one deterministic maximum matching for coverage | coverage count at a state | objective | "task adaptation" | derived |  |
| T149 | src/train/production_triplet.rs:792 | Simplification T05 | only trusted complete inventories get a missing-count target | count supervision data | objective | "design choice" | hand-set, no basis | A design choice; partial records give no count signal. |
| T150 | src/train/production_triplet.rs:955 | Simplification T06 | partial records supervise placed facts and exclusions only | content supervision on partial records | objective | "design choice" | hand-set, no basis | Gold facts that never receive a slot get no direct content loss. |
| T151 | src/train/production_triplet.rs:1180 | Simplification T07 | one document-level joint event per row, no per-field division | loss normalisation | objective | "paper rule" | paper value | S2 Eq.(7) as the code states it. |
| T152 | src/train/production_triplet.rs:1266 | Simplification T08 | one sampled own trajectory per occurrence | exposure | objective | "design choice" | hand-set, no basis | One draw instead of an expectation. |
| T153 | src/train/production_triplet.rs:1778 | Simplification T09 | forward-hidden survivor fields weighted by w(t) | weighting | objective | "paper rule / task adaptation" | paper value | See INVERSE_MASK_FLOOR. |
| T154 | src/train/production_triplet.rs:1782 | Simplification T10 | entity linker loss separate and unweighted | auxiliary loss | objective | "design choice" | hand-set, no basis | Unit weight. |
| T155 | src/train/production_triplet.rs:1916 | Simplification T11 | linker on detached encoder output | auxiliary loss | objective | "design choice" | hand-set, no basis |  |
| T156 | src/train/production_triplet.rs:652,663,677 | keep decision threshold | an offered field is kept when its keep logit > 0 (probability 0.5) | which offered fields a reverse call keeps in training exposure and extraction | output | doc :625 "a positive logit meaning more likely right than wrong" | derived | Threshold 0.5 follows from the BCE labels, but the network that makes the logit is learned only from fully labelled documents (:653 `if !doc.complete {continue}`); partial documents give no example. |
| T157 | src/train/production_hardest.rs:30 | QUANTITIES | tokens, facts, candidate_pairs | which sizes define the "hardest" replay batches | data | AGENTS.md "Cost before build": tokens, labelled facts, candidate spans | derived | Matches the owner's rule for hardest batches; the scan keeps `keep` = tokens_per_batch (or batch_documents) largest documents per list (:91). |
| T158 | src/train/production_data.rs:1044 | scan buffer | 1 << 20 bytes | reader buffer | safety cap | none | numerical | Speed only. |

### Deferral markers

Exact words, with file:line.

1. `src/config.rs:179-183` (`readout_trajectories`): "R is set by measured decision stability (`experiments/tools/trajectory-stability.mjs`: the smallest R whose agreement F1 between independent trajectory sets is within one standard error of the largest R measured); 4 is kept until that runs on a trained checkpoint (pending)." Also AGENTS.md: "Placeholders to be set from a trained checkpoint ... trajectories per document (4)".
2. `src/train/production_query.rs:337-338` (`triplet_plans`): "Keep the per-document slot reservation until the query pass has its own planning and replay limits."
3. `src/train/count_fit.rs:46-47` (`POOLED_DROPOUT`): "(judgement, H095: with about 1,000 fit states the pooled encodings otherwise let the network memorise documents)". A self-declared judgement value.
4. `src/train/production_loop.rs:251` (Simplification T14, "optimizer adaptation"): "the observed ~0.037 clip scale drove auxiliary Adam gradients into ε's regime". The exemption list was chosen from one observation; the clip norm 1.0 stays hand-set. Companion text at `production_gradient.rs:94-96`: "which a global clip scale of 1e-3 does to the scalars (2026-11-20, run-1)".
5. Every `Simplification` marker in the slice: `production_triplet.rs:160` T01, `:307` T02, `:539` T03, `:508` T04, `:792` T05 ("design choice"), `:955` T06 ("design choice"), `:1180` T07 ("paper rule"), `:1266` T08 ("design choice"), `:1778` T09 ("paper rule / task adaptation"), `:1782` T10 ("design choice"), `:1916` T11 ("design choice"); `count_fit.rs:283` T12 ("design choice"), `count_fit.rs:82` T13 ("design choice"); `production_loop.rs:251` T14 ("optimizer adaptation"). Markers marked "design choice" are not forced by a task fact, so under AGENTS.md "Faithful first" they are extra adaptations.
6. AGENTS.md items that live in this slice: the owed partial-label alignment draw ("such batches are skipped and counted meanwhile") is the `skip_batch` / `SKIPS_PER_STEP` path at `production_loop.rs:401-429` (reason text "alignment draw placed 1 of the 2 labelled facts of partial document", kind `dropped_fact`); "Slot count (256) and span width (28) are measured ... and left for the owner" are `production_loop.rs:82` (row_slots 256) and `config.rs:203` (span width 28); "calls per block (8)" is supplied as `max_calls` by the caller (`production_loop.rs:57-58,102-104`), no default in this slice.
7. Dormant or parallel paths kept beside the current one (against "one current implementation"; not deferral words, listed for completeness): `config.rs:118` boolean `lngram_tables_reference_rule` ("general common-decay profile" when false, `production_loop.rs:231`); `production_packing.rs:14-15` `PREVIOUS_PACKING_POLICY` ("Earlier packing identity accepted when reading saved inference weights"); `production_gold_likelihood.rs:150-155` and `:42-44` the cost-matched placement "that training used before H120" is still computed "so reports saved under it stay comparable"; `production_loop.rs:397-399` `FAIL_FIRST_BATCH_AT_STEP` dry-run hook ("unset in a run"); `checkpoint_conversion/migrate_revision.rs` retired-model tables (v21, v22, v23 identities).
8. Searched with no further hits in the slice: placeholder, for now, not yet, interim, provisional, to be (chosen|set|swept|measured|decided), TODO, FIXME, XXX, owed (only AGENTS.md), stand-in, hand-chosen, hand-set, GUESS, workaround, hack, approximat. "temporar" hits are only temporary directories; "later"/"until" hits are control flow wording, not deferrals.

### Worst five

1. **Inverse-noise weight floor `INVERSE_MASK_FLOOR = 1e-2`** (`production_triplet.rs:50,1102`): S2 Table 5 prints "Inv.-mask weighting 10⁻²" without defining it (docs/codpula_paper_audit.md:122; docs/soft_masked_diffusion_design.md:46 says the floor is "left to the implementer"), the code reads it as a floor on w(t) so forward hidden-survivor fields at low t get weight up to 100, and `production_loop.rs:251` records the resulting global-clip scale of about 0.037 that pushed other groups out of the clip.
2. **`readout_trajectories = 4`** (`config.rs:184` at the time of the audit): the extractor's fact probability is a frequency over 4 trajectories, so each fact's probability can only be 0, 0.25, 0.5, 0.75 or 1 before the expected-F1 selection; the comment itself said it was kept "until that runs on a trained checkpoint (pending)". Settled 2026-12-09: the stated rule picked 8 (see the deferred table); the default is now 8.
3. **Validation sample `validation_per_shard = 2`** (`production_loop.rs:83`, `production_data.rs:1126-1176`): the selection score that decides the "best" bundle and every per-step validation row comes from two documents per validation shard, with no rule for that size, so checkpoint choice is dominated by which two documents the hash picked.
4. **Circuit update schedule copied from LLM text diffusion** (`config.rs:29,35,36`; `production_loop.rs:779-780`): step sizes 0.3→0.03 / 0.2→0.1, accumulation 64×32 = 2,048 and 400×32 = 12,800 target variables per Eq.(9) step, and a flat first tenth that the paper does not specify; the "32 positions per block" conversion to fact-field variables was not measured, so how often the circuit's own weights move is unmeasured.
5. **Training-document length cap 512 tokens** (`production_loop.rs:93,654`, `config.rs:195`, `model.rs:228`): documents longer than the encoder's `max_tokens` are dropped before any batch (`over_encoder_max_tokens`, counted only in the loader's `skipped` map), so every long document, including long Re-DocRED-style ones, is absent from training with no rule behind the cut.

---

# Slice: extract

### Slice X audit: extraction, reverse step, evaluation, data, binaries, helper modules, scripts

Read-only. Rules read first: `AGENTS.md` (lines 27, 36, 51: no hand-set numbers; "Placeholders to be set from a trained checkpoint ... the dependence threshold (0.05), calls per block (8), trajectories per document (4)").
Several numbers this slice *uses* live in `src/config.rs` or in `crates/` (other audit slices). They are listed here as consumed values, with the line in this slice where they act.

### Files read (non-test, top to bottom)

| File | Lines |
|---|---|
| src/extract.rs | 1477 |
| src/extract/coupled.rs | 572 |
| src/extract/decision.rs | 108 (test module excluded) |
| src/extract/selection.rs | 131 |
| src/extract/steps.rs | 179 |
| src/extract/terminal.rs | 147 |
| src/reverse.rs | 366 |
| src/eval/boundaries.rs | 133 |
| src/eval/diffusion.rs | 728 (tests after ~line 497 skimmed) |
| src/eval/final_test.rs | 130 |
| src/eval/loss_stages.rs | 265 |
| src/eval/metrics_language_slices.rs | 87 |
| src/eval/mod.rs | 11 |
| src/eval/modes.rs | 1354 (production part lines 1-~808; the rest is the test module) |
| src/eval/pressure.rs | 145 |
| src/eval/production_validation.rs | 423 |
| src/eval/slot_diagnostics.rs | 68 |
| src/bin/average_weights.rs 11, collect_training_tuples.rs 122, convert_bundle.rs 64, count_fit.rs 9, eval_modes.rs 68, export_entity_features.rs 196, extract.rs 194, keep_fit.rs 9, param_count.rs 59, prepare_relations.rs 204, prod_train.rs 507 (tests from ~line 255 skipped) | 1443 |
| src/data/decontamination.rs 244, mod.rs 267, tfrecord.rs 92 | 603 |
| src/guidance.rs 37, memory.rs 68, ontology.rs 135, schema_domain.rs 302, settings.rs 20, text.rs 85 | 647 |
| scripts/joint_run.ts 739, prod_train.ts 35, training_heartbeat.ts 467, integration_suite.mjs 154, cuda_gates.sh 13, remote.sh 23, dre-joint-run@.service 34 | 1465 |
| scripts/prepare_relations.py 136, download_relations.py 75, llm_relation_eval.py 245, prepare_ontology_constraints.py 242, expand_eval_wikipedia_links.py 325 (numbers/constants pass), build_tokenizer_corpus.py 502 | 1525 |

Not read (out of scope): `*_tests.rs`, `src/extract/tests.rs`, `live_tests.rs`, `*.test.ts`, `src/train/**` (other slice), `src/config.rs`, `src/model.rs`, `src/lib.rs`.
`src/bin/count_fit.rs` and `src/bin/keep_fit.rs` are 9-line shells; their constants live in `src/train/count_fit.rs` and `src/train/keep_fit.rs` (other slice).

### Table

Columns: ID | File:line | Name / literal | Value | What it controls | Class | Stated basis | Verdict | Note

### Extraction loop (src/extract.rs, src/extract/*)

| ID | File:line | Name / literal | Value | What it controls | Class | Stated basis in code or docs | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| X01 | src/extract.rs:47-49, 755-758 | `ExtractionLimits.max_slots` | caller-supplied, no default | Largest number of fact slots a document may open. Also an input to the count law (`CountPriorInput::h070_document(..., max_slots)`, crates/dre-relations/src/triplet_head.rs:49-52), so it changes which slot counts the model can say, not only memory. | safety cap | "Operational safety limits, supplied anew for each document; neither is a model quantity." (extract.rs:47) | safety cap, chosen by the caller, not derived from the machine; reported as `Capacity` exit and `capacity_reached` | The comment says it is not a model quantity, but it reaches the count law. CLI and eval require `--max-slots` with no rule for it (X70, X71). |
| X02 | src/extract.rs:459-460 | Simplification X17 (operational limit) | remaining = `max_slots` − existing slots | Truncates the missing-count law at the remaining capacity | safety cap | "the caller's remaining slot capacity truncates the count-law support; this is reported as capacity, never treated as a learned count decision" | safety cap | Reported as `capacity_reached` / `Capacity` exit. |
| X03 | src/extract.rs:462 | Simplification X02 (design choice): `opening_decision(&law, n_hat, existing, max_slots, level, hidden_reveal_levels)` | expected-F1 cut + rounded expected share | How many new slots open per call. The count is not sampled from the law; the law's expected-F1 cut and rounded expected share decide. | output | "toy comparisons favored recovering facts over count-sample fidelity (slots_born_design.md §1)" | hand-set, no basis (judged on toy runs, not a stated rule from a paper) | The rule itself lives in crates/dre-relations/src/slot_born.rs (other slice). The four keyed draws in the trace (X07) are not used for the decision. |
| X04 | src/extract.rs:838-853; crates/dre-relations/src/slot_born.rs:175-180 | Simplification X03 (operational limit): `last = call+1 == limits.max_calls`, `birth.at_call_cap(&decision)` | `max_calls` caller-supplied | On the last allowed call the plan is forced: `next_level = 0`, `newborn_count = tail_cut`, `cap_terminal = true`. | safety cap | "max_calls terminates a trajectory even if the learned opening schedule has not naturally stopped; it is a cost/safety ceiling, not a learned stop law." | safety cap, chosen by the caller, not derived; reported as `CallCap` exit | Not a harmless cut: next_level = 0 makes this the "last" call in reverse.rs (X30), which commits every still-due field without asking the keep network. AGENTS.md:36 lists "calls per block (8)" as a placeholder. |
| X05 | src/extract.rs:668-669, 755; crates/dre-relations/src/slot_born.rs:314-336 | Simplification X13 (design choice): `CountPrior::h070(source, language, raw bytes)` | 18 language terms, 5 source terms, byte-length slope 0.3541, mean 6.5713, scale 0.7309 (all frozen floats) | The starting count law (negative binomial mean and dispersion) for each document, before the network's residual. | output | "H070 starts the count law from the frozen H062 source/language/byte-length prior; the document's neural residual adapts this transferred baseline (slots_born_design.md §5, §7)" | fitted once, frozen in source | Table is outside this slice (crates). Unknown source or language is a hard error (`H070 count prior has no language/source`). KLUE and WebRED use "teacher-weighted initialization" terms, not a fit. |
| X06 | src/extract.rs:694-695, 738 | `config.guidance.readout_trajectories` (R) | value lives in src/config.rs (now 8; AGENTS.md:36 still says 4) | How many sampled final documents are pooled into the readout. Every fact probability is a count over R, so it moves in steps of 1/R; the expected-F1 output size is read from these R samples. | output | Simplification X14: "finite R-trajectory pooling stands in for integrating the final document law; R is a cost/variance setting, not an exact expectation." AGENTS.md:36 "Placeholders ... trajectories per document (4)" | measured by the stated rule on 2026-12-09 (mean agreement F1 0.487 at R = 4, 0.642 at R = 8; rule picks 8, agreement still rising); the "stands in for" wording in extract.rs is a description of the method, not a deferral | decision.rs and terminal.rs build the output from exactly these R samples. |
| X07 | src/extract.rs:467-469 | keyed count draws | 4 draws, stream tag 70 | Trace-only draws of the missing count, kept "for comparisons with saved validation runs" | evaluation | comment: "Keep the keyed draws in the trace for comparisons with saved validation runs." | hand-set, no basis (affects the trace only, not the output) | `count_uniforms:[f64;4]`, `count_draws:[usize;4]` in steps.rs. |
| X08 | src/extract.rs:680; src/reverse.rs:66-69 | starting level of every trajectory / supplied slot | 1.0 | Diffusion time at which extraction starts (fully masked) | initial value | forward schedule endpoint (design §1) | derived (the forward process starts at level 1) | |
| X09 | src/extract.rs:823, 921 | temperature argument of `denoiser.step*` | 1.0 | Temperature of the circuit joint at extraction | output | steps.rs:`report()` semantics: "unit_temperature_weighted_joint" | derived (unit temperature = the exact normalised joint) | Config once carried `decoding_temperature` 0.1 and `dependence_threshold` 0.05; src/config.rs:345 and checkpoint_conversion strip them. |
| X10 | src/extract.rs:674, 743, 676-679 | `config.train.sampling_seed` | value in config.rs | Seed of every trajectory's random stream (key = hash(id, source hash, ontology identity, trajectory, seed)) | evaluation | none stated | hand-set, no basis (a fixed seed; makes runs repeatable) | |
| X11 | src/extract.rs:515-517 | Simplification X28 (owner-approved D9 adaptation) | trajectory zero only | Which trajectory defines the "growth-free" readout used for the first/last pairing | evaluation | "owner-approved D9 adaptation" | derived (design decision, approved) | Pooled readouts can still contain other trajectories still opening slots. |
| X12 | src/extract.rs:530-532; src/extract/terminal.rs:29-41 | Simplification X27 (task adaptation) | spans must be ordered, nonempty | Instrumentation counts only ordered nonempty spans; terminal output applies the stricter source-span validator; sampled invalid spans are dropped, not resampled or renormalised | output | "task adaptation" | derived (forced by the task: spans must be source intervals) | Dropped facts are counted in `boundary_no_answer`. |
| X13 | src/extract.rs:1418 | link gain | `2p − 1` per mention pair, merge while gain > 0 | Which mention pairs are merged into one entity (p = learned same-entity probability) | output | H153: "merge the pair with the largest positive reduction in expected disagreements" | derived (0.5 cut falls out of expected disagreement) | Depends on the same-entity linker's calibration. |
| X14 | src/extract.rs:1453-1455 | `config.guidance.max_component_slots`, `max_assignments`, `max_total_assignments` | values in config.rs | Budgets of the exact constraint-solver search | safety cap | none here (selection.rs X5 marker) | safety cap, chosen (not derived from the machine) | See X18. |
| X15 | src/extract/coupled.rs:76-79, 85-87 | revision candidate pick | exactly one release per document per call, highest surprise `−log p / fields` | How many already-kept units may be reopened per call | output | comment: "Keep the circuit uniforms at the same offsets as the validated rank-one replay" | hand-set, no basis (count fixed at 1) | A document with many wrong kept fields can revise only one unit per call. |
| X16 | src/extract/coupled.rs:135-139, 142-143 | `resolution = f32::EPSILON·(1+scale)·(1+slots·CHAIN_FIELDS)`; accept only if `gain > resolution` (or old mass was zero) | float rounding | Whether a proposed revision replaces the old unit | numerical | "FP32 partition sums set the resolution; this does not select a model threshold." | numerical | It is still a gate on the revision, but its size follows from float precision. |
| X17 | src/extract/coupled.rs:329-336 | `rounding = f32::EPSILON·(1+max(|event|,|total|))·(1+slots·CHAIN_FIELDS)` | float rounding | Tolerance before a draw's canonical mass is called invalid | numerical | none stated | numerical | |
| X18 | src/extract/selection.rs:47-48, 59 | Simplification X05 (operational limit) | greedy fallback past the solver budgets | When exact subset enumeration is too large, only prefixes of one greedy feasible set are searched | safety cap | "reports mark this fallback, so constrained expected-F1 optimality is no longer guaranteed." | safety cap (reported as `FallbackSizeLimit`) | Budgets are X14. |
| X19 | src/extract/decision.rs:22-46 | `max_output_size`, weights `1/R`, contribution scaled by circuit probability | largest sampled document size | Upper bound on the expected-F1 output size and the candidate weights | output | module doc: "Four disjoint documents of equal size would otherwise make every proposed fact improve expected F1 ... The maximum uses circuit draws and adds no tuned size." Dembczyński et al. 2011 Alg. 1 (GFM) | derived | Exact tie rule: smaller output wins. |
| X20 | src/extract/terminal.rs:136 | Simplification X09 (task adaptation) | `evidence: []`, `confidence: None`, `fact_probability: None` | Output carries no evidence spans or calibrated confidence | output | "extraction predicts triples and grounded spans, not supporting evidence spans" | derived (forced by the task) | `calibration_status = "uncalibrated_trajectory_frequency"`. |
| X21 | src/extract/coupled.rs:554-555 | 1 % cutoff in `terminal_slot_dump` | 0.01 | Which relations are listed in the profile print | evaluation | none | hand-set, no basis (profile output only; no effect on the extraction) | Active only with the component profile on. |

### Reverse step (src/reverse.rs)

| ID | File:line | Name / literal | Value | What it controls | Class | Stated basis | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| X30 | src/reverse.rs (`CoupledMarks::new`, `plan_commit`) | `last = births.last`; every eligible hidden field is a mark | structural | On the last call every still-hidden field is committed without the keep network; on an ordinary call every eligible hidden field is offered (H167, 2026-12-09; before: only due fields) | output | the stop after a call that adds nothing, or the call cap (X04) | derived from the stop rule; reached early when X04 forces the cap | |
| X31 | src/reverse.rs:318-345 | keep decision `keep_logit > 0` | 0 on the logit scale (probability 0.5) | An offered field is committed only if the learned keep network says it is more likely right than wrong; else it stays hidden | output | "ARCHITECTURAL DEVIATION (extra adaptation; owner 2026-12-08): S2 Algorithm 3 keeps the proposals whose dependence is below a fixed threshold. Here the keep network decides (H165)." | derived (the network is learned; 0 = "more likely right than wrong") | This replaces the 0.05 dependence threshold. The 0.5 cut itself is fixed, not fitted. The keep network is fitted in src/train/keep_fit.rs (other slice). |
| X32 | (deleted, H167, 2026-12-09) | Simplification X24 | reveal level stored once | Each field's forward reveal coordinate persisted across re-masking; no field carries a level now | none | | deleted | |
| X33 | (deleted, H167, 2026-12-09) | `slot_reveal_levels` | uniform draws | Forward-law reveal level of each field of a new slot; no longer drawn | none | design §1 / H113 | deleted | |

### Evaluation (src/eval/*, src/bin/eval_modes.rs)

| ID | File:line | Name / literal | Value | What it controls | Class | Stated basis | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| X40 | src/eval/modes.rs:24 | `COHORT_SEED` | 20261015 | Seed of the validation cohort draw | data | "independent of every evaluated checkpoint's training seed" | hand-set, no basis (a date-like constant) | |
| X41 | src/eval/modes.rs:292-297, 304, 217-229 | cohort sizes | 54 docs = 2 per shard; 216 docs = 8 per shard; 1000 = 216 + 784 from a bottom-128 pool | Which documents the validation numbers are computed on | data | docs/benchmarks/e2e.md:29-33 names the cohorts; no reason for the sizes | hand-set, no basis | `evaluate` accepts only 54, 216 or 1000 (modes.rs:616). Cohort 216 has 213 unique records (e2e.md:33). |
| X42 | src/eval/modes.rs:292 | `workers: 6` (loader) | 6 | Loader threads for cohort selection | safety cap | none | hand-set, no basis (speed only) | |
| X43 | src/bin/eval_modes.rs:9-11 | `Options` defaults | documents 216, bootstrap 2000, bootstrap seed 20261124, threads 4, max_padded_tokens 2048, prepared_root `~/data/dre/relations/prepared`, gold likelihood on | Defaults of the validation run | evaluation | none stated | hand-set, no basis | `--max-slots` and `--max-calls` have no default (0 is rejected): the caller must hand-set them (X01, X04). |
| X44 | src/eval/modes.rs:108-110, 515 (`extraction_batches`) | `max_padded_tokens` | 2048 (default) | Rows × padded tokens per extraction batch | safety cap | doc comment: "Rows × padded tokens of one extraction batch" | safety cap, chosen, not derived from the GPU | Batching does not change a document's result (modes.rs comment) but a document longer than the cap runs alone. |
| X45 | src/eval/modes.rs:460, 476; src/eval/diffusion.rs:381, 441; src/eval/pressure.rs:91; src/eval/production_validation.rs:131 | confidence interval and bootstrap | 2.5 % / 97.5 % (95 %); p50, p95; 2000 samples; seed 20261124 | Width and reproducibility of reported intervals | evaluation | standard 95 % percentile bootstrap; no citation | hand-set, no basis (convention) | |
| X46 | src/eval/modes.rs:616; src/eval/final_test.rs:45 | bootstrap minimum | ≥ 100 | Refuses a run with fewer bootstrap draws | evaluation | none | hand-set, no basis | |
| X47 | src/eval/final_test.rs:60, 69, 58 | native-test cohort | 40 lowest-SHA256 records per shard; 25 if (first-shard time × shard count) > 7200 s; loader seed 20261018; `documents_per_batch: 1` | Which test documents are scored | data | rule string in the report: "40 lowest canonical SHA256 per native test shard; reduce to 25 iff ... exceeds 7200 seconds; no metric inspected" | hand-set, no basis (rule is pre-declared, numbers are not derived) | The 7200 s budget decides the size of the test set. |
| X48 | src/eval/production_validation.rs:16, 189 | `SELECTION_SOURCES` | `["redfm", "redocred"]` | Only these two sources enter `selection_score` (micro-F1), which picks the checkpoint | evaluation | doc line 1 "Selection uses human-labeled proposed-mode triples, never test data"; no doc names the two sources | hand-set, no basis in code | SREDFM (silver), KLUE and WebRED are excluded from selection. |
| X49 | src/eval/production_validation.rs:12-25 | `DRE_VALIDATION_DOCUMENT_WORKERS` default | 1 | Document streams during validation | safety cap | "Runtime execution control only" | hand-set, no basis | |
| X50 | src/eval/boundaries.rs:21, 26, 35 | relaxed-boundary rules | IoU ≥ 0.5; English articles `a`, `an`, `the`; punctuation trim | Diagnostic matching only | evaluation | "Explicit closed diagnostic convention" ; "NON-PRIMARY" | hand-set, no basis (diagnostic only; never used for selection) | Articles are English only although most shards are not English. |
| X51 | src/eval/boundaries.rs:114 | nearest decoded spans listed | 3 | Diagnostic print | evaluation | none | hand-set, no basis (diagnostic only) | |
| X52 | src/eval/diffusion.rs:64 | `CALIBRATION_BINS` | 10 | Width of the calibration table in tenths | evaluation | none | hand-set, no basis (diagnostic only) | |
| X53 | src/eval/loss_stages.rs:14-16 | `WIDTH_BUCKETS` | 11 (1, 2-3, 4-7, … ≥1024 bytes) | Endpoint width histogram | evaluation | none | hand-set, no basis (diagnostic only) | |
| X54 | src/eval/slot_diagnostics.rs:39-41 | selected-fact probability summary | p50, p90, p99, fraction > 0.5 | Diagnostic summary | evaluation | "diagnostic_only" | hand-set, no basis (diagnostic only; the 0.5 is not used to select facts) | |
| X55 | src/eval/modes.rs:322 | Simplification X18 (task adaptation) | exact raw-byte interval match | Predicted mention counts as an entity only if its bytes equal a gold mention | evaluation | "overlap/approximate textual matches are not credited" | derived (forced by the task: source-byte grounding) | |
| X56 | src/eval/modes.rs:390 | Simplification X23 (task adaptation) | score only judged pairs on partial records | Which emitted facts count as false | evaluation | "an unjudged emitted fact is not silently counted false. Trusted complete lists score all facts." | derived (forced by partial labels) | |
| X57 | src/eval/diffusion.rs:298-300 | Simplification X29 (D9 measurement boundary) | fixed/rematched log P of assigned facts | The likelihood numbers sum assigned gold facts only, not the joint pooled output | evaluation | "D9 measurement boundary" | derived (design) | |
| X58 | src/bin/export_entity_features.rs:155 | progress print every 50 documents | 50 | Log cadence only | evaluation | none | hand-set, no basis (no effect) | |
| X59 | src/bin/param_count.rs:34 | vocabularies counted | 131072 (spec) and 4099 (fixture) | Report only | evaluation | spec §12.1 | hand-set, no basis (report only) | |

### Data conversion (src/data/*, src/bin/prepare_relations.rs)

| ID | File:line | Name / literal | Value | What it controls | Class | Stated basis | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| X60 | src/data/mod.rs:107-108, 119-120 | Simplification X08 (task adaptation): SREDFM `confidence > 0.75` and mapped predicate | 0.75 | Which silver relations become training facts. Everything at or below 0.75, and predicates outside the 400 list, is dropped. | data | docs/relations_data.md:28: "SREDFM follows the pinned release loader's `confidence > 0.75` and `relations.tsv` inventory (400 predicates)" | paper value (the publisher's loader filter; no paper citation in code; not measured for this model) | A document with no surviving relation is dropped (data/mod.rs:156 comment; prepare_relations.rs: `empty_after_publisher_filter`). |
| X61 | src/data/mod.rs:235 | Simplification X11 (task adaptation): WebRED label | positive votes > total/2 (majority) | Whether a WebRED sentence is a positive fact or `NO_RELATION` | data | "WebRED's majority vote is collapsed to one binary positive/NO_RELATION label; the vote fraction survives only as metadata" | hand-set, no basis (majority rule) | `positive_probability` is kept in metadata, unused. |
| X62 | src/data/mod.rs:72 | Simplification X12 (task adaptation) | which sources give negatives | Re-DocRED all pairs; KLUE the annotated pair; WebRED explicit `NO_RELATION` vote; elsewhere unknown | data | "negative judgments are dataset-specific" | derived (forced by the datasets) | |
| X63 | src/data/mod.rs:182 | Simplification X10 (task adaptation/data limitation) | DocRED text rebuilt with spaces/newlines | Source text for Re-DocRED | data | "DocRED supplies token arrays, not original spacing" | derived (forced by the dataset) | |
| X64 | src/data/decontamination.rs:8-9, 213 | `SHINGLE`, `SAMPLES`, threshold | 13 Unicode scalars, 128 smallest hashes, Jaccard ≥ 0.8 (prefilter `shared·5 ≥ min·4`) | Which training documents are dropped as near-duplicates of held-out documents | data | docs/relations_data.md:41 states the values; Simplification X19: "near-duplicate heuristic, not exhaustive semantic decontamination" | hand-set, no basis (documented, no source or measurement) | Silently removes training documents (`decontaminated` counter in the report). |
| X65 | src/data/decontamination.rs:10-18 | `BASE`, mixing constants | 0x100000001b3, SplitMix64 constants | Hash function of the shingles | numerical | standard hash constants | numerical | |
| X66 | src/data/tfrecord.rs:67 | frame size limit | 16 MiB | Reject a WebRED frame larger than this | safety cap | error text "WebRED frame exceeds 16 MiB" | safety cap, chosen | |
| X67 | src/data/tfrecord.rs:29 | Simplification X20 (operational limit) | scalar features only | Only WebRED scalar protobuf features are decoded | data | "instead of implementing general TensorFlow Example support" | derived (forced by scope) | |
| X68 | src/schema_domain.rs:139 | Simplification X22 (task adaptation) | explicit schema required | Inference never guesses a schema from relation IDs | output | stated | derived (forced by the task) | |
| X69 | src/text.rs:22 | Simplification X07 (task adaptation) | NFC view | Model input is NFC text; source bytes stay authoritative | data | stated | derived | |

### Binaries and CLIs (src/bin/*)

| ID | File:line | Name / literal | Value | What it controls | Class | Stated basis | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| X70 | src/bin/extract.rs:87-90 | Simplification X16 (operational limit): `--max-slots`, `--max-calls` | required, positive, no default | Slot and call ceilings of a CLI extraction | safety cap | "the CLI has no implicit slot/call budget; callers must choose both ceilings explicitly" | safety cap, chosen by the caller (see X01, X04) | The README example in the file header uses 512 and 320. |
| X71 | src/bin/collect_training_tuples.rs:29-32, 73, 95 | same limits; allowed sources | `--max-slots`, `--max-calls` required; sources `redfm`, `sredfm` only | Frozen extraction of training tuples | safety cap / data | none | safety cap, chosen; data filter hand-set | |
| X72 | src/bin/prod_train.rs:49, 118-120 | supervisor polling and wait | 20 ms poll; 50 × 20 ms = 1 s before restart | Timing of child supervision | safety cap | comment "allow driver cleanup before creating another context" | hand-set, no basis (1 s is a guess at driver cleanup time) | |
| X73 | src/bin/prod_train.rs:96, 166 | exit code 101 as panic; profile micro-batch sizes | 101; {1, 2, 4, 8, 16} | Error handling; allowed `--profile-microbatch` values | safety cap | none | hand-set, no basis | |

### Helper modules

No hand-set numbers in `src/guidance.rs`, `src/memory.rs` (unit scales only), `src/ontology.rs` (version string `audited-directed-637-v2` only), `src/settings.rs` (names the four CUDA env vars; sets none), `src/eval/metrics_language_slices.rs`, `src/eval/mod.rs`, `src/bin/average_weights.rs`, `src/bin/convert_bundle.rs`, `src/bin/count_fit.rs`, `src/bin/keep_fit.rs`.

### Scripts (hand-set run settings)

| ID | File:line | Name / literal | Value | What it controls | Class | Stated basis | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| X80 | scripts/joint_run.ts:52-87 (`Settings`) | everything read from `RUN_DIR/run.json`: `first_step`, `updates_per_piece`, `retry_pause_seconds`, `environment_pause_seconds`, `lock_wait_report_seconds`, `frozen_step_report_seconds`, `maximum_update_seconds`, `validation.{documents, piece_documents, full_every, slot_seconds, setup_seconds, hold_seconds, max_slots, max_calls, trajectories, bootstrap_samples, bootstrap_seed}` | in run.json (not in the repository) | Spacing of validations, which documents are validated, the `max_slots`/`max_calls` caps, time limits | evaluation | none in code; values per run | hand-set, no basis (operator-chosen) | Comment "settings.maximum_update_seconds: slowest launch-note update plus the measured spread" is a stated rule for one field. |
| X81 | scripts/joint_run.ts:523, header line ~45 | `DRE_NATIVE54_TRAJECTORIES` = `validation.trajectories` ("R = 1" in the header) | 1 (per header) | Intended readout trajectories of validation | evaluation | header: "The reverse process on fixed native-54 documents (R = 1 ...)" | hand-set, deferred in effect (dead setting): no Rust code under `src/` or `crates/` reads `DRE_NATIVE54_TRAJECTORIES` (only the scripts and experiment tools set it) | The test builds its extractor from the bundle config, so the real R is `guidance.readout_trajectories` (X06), not 1. The header and the per-run `trajectories` are misleading. |
| X82 | scripts/joint_run.ts:90, scripts/prod_train.ts:12 | `FAST_CORES` | `5-9,15-19` | CPU cores the trainer and validation use | safety cap | docs/integration_suite.md | hand-set, no basis (machine-specific) | |
| X83 | scripts/joint_run.ts:92, 521-ish | `KILL_AFTER_SECONDS` | 60 | Grace before SIGKILL after SIGTERM | safety cap | comment "GNU timeout: SIGTERM, SIGKILL 60 s later" | hand-set, no basis | |
| X84 | scripts/joint_run.ts:94-102 | exit codes | 70, 79, 3, 75, 78 | Mapping of trainer exits to retry/stop | safety cap | "prod_train's exit when ... (production_recovery.rs)" | derived (mirrors the trainer's codes) | |
| X85 | scripts/joint_run.ts:294, 489, 501 | disk need, validation attempts, timeout doubling | 2 × bundle bytes; 2 attempts per document; ×2 limit after a timeout | When a piece may start; how often a document is retried | safety cap | comments "one save and one snapshot"; "retried once with twice its time" | hand-set, no basis | |
| X86 | scripts/joint_run.ts:357, 521; scripts/prod_train.ts:36 | `RUST_MIN_STACK` | 16777216 (16 MiB) | Stack size of trainer and tests | safety cap | docs/integration_suite.md | hand-set, no basis | |
| X87 | scripts/joint_run.ts:588 | bootstrap interval | 2.5 % and 97.5 % (floor of q·n) | CI of validation summaries | evaluation | none | hand-set, no basis (convention) | |
| X88 | scripts/dre-joint-run@.service:20, 27, 31 | `StartLimitBurst`, `RestartSec`, `TimeoutStopSec` | 3 starts per hour, 600 s, 1800 s | Restart policy of the run driver | safety cap | comment in the unit | hand-set, no basis | |
| X89 | experiments/tools/runner.mjs:21-27 (consumed by joint_run.ts, prod_train.ts, integration_suite.mjs:76-77) | `GPU_ENV`: `DRE_CUDA_MEMORY_LIMIT_BYTES`, `DRE_CUDA_MEMORY_RESERVE_BYTES`, `CUDA_CACHE_MAXSIZE` | 80 000 000 000; 27 000 000 000; 8 589 934 592 | GPU memory limit and reserve for every run | safety cap | none | hand-set, no basis (not derived from the device's reported memory) | File is outside this slice; listed because three scripts use it. |
| X90 | scripts/integration_suite.mjs:14-22, 66, 86 | defaults | `updates` 5, `lr-scale` 1, `test-timeout` 300 (1..900), lock wait 900 s, suite deadline 600 s, `nice 10` | Size and limits of the integration run | evaluation | doc: 20-minute experiment limit (AGENTS.md:47) | hand-set, no basis | |
| X91 | scripts/training_heartbeat.ts:15, 28, 121, 138, 140, 368 | native54 recall baseline | TP 28, FP 14, FN 259, gold 287; identity hash `f1c5eab7…` | Alert when native54 recall `tp < 28`; "stop recommendation" when `tp < 28` and below the prior best | evaluation | comment: approval is "an externally reviewed, run-specific reference" | fitted once, frozen in source | One historical evaluation count used as a hard bar; no uncertainty. Advice only; the script never stops training. |
| X92 | scripts/training_heartbeat.ts:427, 401 | `--stall-minutes` / `--validation-minutes` / timer | 45 / 180 / every 15 minutes | When the observer calls training stalled | safety cap | none | hand-set, no basis | |
| X93 | scripts/cuda_gates.sh; scripts/remote.sh:23 | `CARGO_BUILD_JOBS=12`; `--test-threads=1` | 12; 1 | Build/test parallelism | safety cap | none | hand-set, no basis | |
| X94 | scripts/prepare_relations.py:10, 107-116; scripts/llm_relation_eval.py:63 | LLM-check sample | 11 languages; 200 documents per language from a bottom-400 stream; batches of 100 | Which SREDFM test documents go to the LLM check | data | none | hand-set, no basis | Side report only (never used for selection per final_test.rs semantics). |
| X95 | scripts/prepare_ontology_constraints.py:43-44, 138, 153 | `--min-support`, `--min-opportunities`, request spacing | 1000; 100; 1 s | Which training-derived constraint candidates are listed; Wikidata request pace | data | candidates inactive ("zero observed violations are not proof of an ontology rule") | hand-set, no basis (thresholds; candidates not active) | |
| X96 | scripts/download_relations.py:24, 66; expand_eval_wikipedia_links.py:21-25, 97, 299 | timeouts, workers, snapshots | 300 s / 4 workers; 90 s / 2 workers; snapshots `20261001`, `20231101` | Download behaviour and pinned metadata dates | safety cap | "Use <=2 simultaneous bulk downloads" | hand-set, no basis (pinned snapshots are chosen) | |
| X97 | scripts/build_tokenizer_corpus.py:28, 185, 225, 383-397, 459 | tokenizer corpus | seed 20261014; 10 000 000 lines; script caps 3 M (Latin) / 200 k (Mixed) / 1.2 M; source budgets 8 M / 1 M / 1 M; language cap 1 M English / 800 k other; count^0.3 temperature; per-shard line limits 16 k / 300 k / 1.25 M / 50 k; mixed rule ≥ 8 letters and ≥ 15 % | Composition of the tokenizer training text | data | Simplifications E09, E10, E11 ("fixed 10M-line quotas, hierarchical count^.3 balancing and hard per-script/language/source caps; it is not proportional sampling") ; docs/tokenizer_corpus.md | hand-set, no basis (marker states it is a design choice) | `.3` is the usual language-sampling exponent but no citation is in the file. |

### Deferral markers

Searched the slice for: pending, placeholder, until, for now, not yet, temporar, interim, provisional, to be (chosen|set|swept|measured|decided), TODO, FIXME, XXX, owed, stand-in, hand-chosen, hand-set, GUESS, later, workaround, hack, approximat, Simplification.
The only deferral phrases in code comments are the "Simplification" markers and one "stands in". No "TODO", "placeholder", "for now", "pending a sweep" or "until swept" occurs in the slice. (Other hits are file names ("temporary" write files), the word `pending` for a scheduler queue, and `until` in loop comments.)

| File:line | Exact words | Reading |
|---|---|---|
| src/extract.rs:694 | "Simplification X14 (design choice): finite R-trajectory pooling stands in for integrating the final document law; R is a cost/variance setting, not an exact expectation." | Admits a stand-in; R is the placeholder of AGENTS.md:36. |
| src/extract.rs:462 | "Simplification X02 (design choice): openings use the law's expected-F1 cut and rounded expected share, not reverse sampling of missing counts; toy comparisons favored recovering facts over count-sample fidelity" | A rule chosen from toy comparisons. |
| src/extract.rs:668 | "Simplification X13 (design choice): H070 starts the count law from the frozen H062 source/language/byte-length prior" | Frozen fitted prior. |
| src/extract.rs:838 | "Simplification X03 (operational limit): max_calls terminates a trajectory even if the learned opening schedule has not naturally stopped; it is a cost/safety ceiling, not a learned stop law." | Hand-chosen ceiling. |
| src/extract.rs:459 | "Simplification X17 (operational limit)" | |
| src/extract.rs:515 | "Simplification X28 (owner-approved D9 adaptation)" | |
| src/extract.rs:530; src/extract/terminal.rs:29 | "Simplification X27 (task adaptation)" | |
| src/extract/selection.rs:47 | "Simplification X05 (operational limit): when exact subset enumeration exceeds solver budgets, only prefixes of one greedy feasible set are searched; ... constrained expected-F1 optimality is no longer guaranteed." | |
| src/extract/terminal.rs:136 | "Simplification X09 (task adaptation)" | |
| src/reverse.rs (deleted, H167) | "Simplification X24 (design choice; extra adaptation, not necessary)" | Admitted it was not forced by the task; deleted with the stored reveal levels. |
| src/reverse.rs:318 | "ARCHITECTURAL DEVIATION (extra adaptation; owner 2026-12-08): S2 Algorithm 3 keeps the proposals whose dependence is below a fixed threshold. Here the keep network decides (H165)." | Owner-approved deviation. |
| src/eval/diffusion.rs:298 | "Simplification X29 (D9 measurement boundary)" | |
| src/eval/modes.rs:322, 390 | "Simplification X18", "Simplification X23" (task adaptation) | |
| src/data/mod.rs:72, 119, 182, 234 | "Simplification X12", "X08", "X10", "X11" | |
| src/data/decontamination.rs:212 | "Simplification X19 (design choice): ... near-duplicate heuristic, not exhaustive semantic decontamination" | |
| src/data/tfrecord.rs:29 | "Simplification X20 (operational limit)" | |
| src/schema_domain.rs:139 | "Simplification X22 (task adaptation)" | |
| src/text.rs:22 | "Simplification X07 (task adaptation)" | |
| src/bin/extract.rs:87 | "Simplification X16 (operational limit): the CLI has no implicit slot/call budget; callers must choose both ceilings explicitly." | The caps are pushed to the caller. |
| scripts/build_tokenizer_corpus.py:147, 186, 386 | "Simplification E09 / E10 / E11" | |
| src/eval/modes.rs test module (out of scope) | `FIXTURE_CALLS=12`: "a test choice, not a model quantity" | Test only. |
| scripts/joint_run.ts header (~line 45) | "The reverse process on fixed native-54 documents (R = 1, under `max_slots` and `max_calls`)" | Claims R = 1 but X81 shows nothing reads it. |

### Worst five

1. **Readout trajectories R (X06, extract.rs:695, 738).** Every fact probability is a count over R sampled final documents and the expected-F1 output size is read from those R samples; AGENTS.md:36 itself calls the value of 4 a placeholder, and extract.rs:694 says R "stands in" for the exact law.
2. **Call and slot ceilings (X01, X04; extract.rs:838-853, reverse.rs:272, 290).** The last allowed call forces `next_level = 0`, and the last call commits every still-hidden field without the keep network; `max_slots` also enters the count law. Both are required CLI arguments and per-run settings with no rule behind them (AGENTS.md:36 lists "calls per block (8)" as a placeholder).
3. **Dead validation trajectory setting (X81, joint_run.ts:523).** The driver sets `DRE_NATIVE54_TRAJECTORIES` from `validation.trajectories` and its header says "R = 1", but no Rust code reads the variable, so every validation row is produced with whatever `readout_trajectories` the bundle holds; the written setting and the real one can disagree without any warning.
4. **Opening rule and frozen prior (X03, X05; extract.rs:462, 668).** New slots per call come from a rounded expected share and an expected-F1 cut chosen "from toy comparisons", on top of a frozen H062/H063 count prior with 18 languages and 5 sources; any error here changes how many facts the model can ever write.
5. **Training-data filters and selection sources (X60, X64, X48; data/mod.rs:120, decontamination.rs:213, production_validation.rs:16).** SREDFM drops everything at or below 0.75 confidence, decontamination drops any training document with Jaccard ≥ 0.8, and checkpoint selection scores only `redfm` and `redocred`; none of the three numbers or choices has a measured basis in code.

Runners-up: keep-logit cut at 0 (X31, replaces the 0.05 threshold with a fixed 0.5 cut on a learned score); one revision per document per call (X15); the `tp < 28` recall bar in the heartbeat (X91, one historical count of 287 gold facts); the 7200 s rule that picks 25 or 40 test documents per shard (X47).

---

# Slice: encoder

### Audit slice E: encoder-side crates (all of crates/ except dre-relations)

Read-only audit. Rule applied: AGENTS.md:27, 51 (no hand-set number; learned, derived, or paper value with citation; no deferred choice).

### Files read (non-test, whole file; line counts)

- **dre-attention**:
  - crates/dre-attention/src/attention_kernel.rs (512 lines)
  - crates/dre-attention/src/kernel.rs (13 lines)
  - crates/dre-attention/src/layer.rs (224 lines)
  - crates/dre-attention/src/lib.rs (31 lines)
  - crates/dre-attention/src/oracle.rs (109 lines)
  - crates/dre-attention/src/relay.rs (547 lines)
  - crates/dre-attention/src/relay_attention_kernel.rs (1023 lines)
  - crates/dre-attention/src/rotary.rs (259 lines)
- **dre-core**:
  - crates/dre-core/src/lib.rs (468 lines)
  - crates/dre-core/src/profile.rs (571 lines)
- **dre-encoder**:
  - crates/dre-encoder/src/backbone.rs (628 lines)
  - crates/dre-encoder/src/embedding.rs (76 lines)
  - crates/dre-encoder/src/encoder.rs (146 lines)
  - crates/dre-encoder/src/lib.rs (37 lines)
  - crates/dre-encoder/src/parameters.rs (180 lines)
  - crates/dre-encoder/src/schedule.rs (174 lines)
  - crates/dre-encoder/src/swiglu.rs (87 lines)
- **dre-gpu-check**:
  - crates/dre-gpu-check/src/lib.rs (385 lines)
- **dre-grassmann-flow**:
  - crates/dre-grassmann-flow/examples/vs_attention.rs (589 lines)
  - crates/dre-grassmann-flow/src/lib.rs (1125 lines)
- **dre-kron-hola**:
  - crates/dre-kron-hola/src/convolution.rs (324 lines)
  - crates/dre-kron-hola/src/hola.rs (772 lines)
  - crates/dre-kron-hola/src/hola_cpu.rs (162 lines)
  - crates/dre-kron-hola/src/hola_ops.rs (206 lines)
  - crates/dre-kron-hola/src/kron.rs (686 lines)
  - crates/dre-kron-hola/src/kron_cpu.rs (202 lines)
  - crates/dre-kron-hola/src/kron_ops.rs (312 lines)
  - crates/dre-kron-hola/src/layer.rs (308 lines)
  - crates/dre-kron-hola/src/lib.rs (26 lines)
  - crates/dre-kron-hola/src/normalization.rs (9 lines)
- **dre-lngram**:
  - crates/dre-lngram/src/lib.rs (557 lines)
  - crates/dre-lngram/src/routing.rs (345 lines)
- **dre-ohc**:
  - crates/dre-ohc/src/lib.rs (26 lines)
  - crates/dre-ohc/src/readout.rs (109 lines)
  - crates/dre-ohc/src/relay_streams.rs (125 lines)
  - crates/dre-ohc/src/rotation.rs (96 lines)
  - crates/dre-ohc/src/stage.rs (270 lines)
  - crates/dre-ohc/src/streams.rs (69 lines)
- **dre-text**:
  - crates/dre-text/src/bin/check_tokenizer.rs (140 lines)
  - crates/dre-text/src/bin/query_distribution.rs (238 lines)
  - crates/dre-text/src/bin/train_tokenizer.rs (133 lines)
  - crates/dre-text/src/lib.rs (24 lines)
  - crates/dre-text/src/normalization_offsets.rs (178 lines)
  - crates/dre-text/src/ontology.rs (82 lines)
  - crates/dre-text/src/output.rs (79 lines)
  - crates/dre-text/src/source.rs (179 lines)
  - crates/dre-text/src/tokenizer_sentencepiece.rs (472 lines)
- **dre-wavelet**:
  - crates/dre-wavelet/src/lib.rs (261 lines)
  - crates/dre-wavelet/src/smoothing.rs (392 lines)
- Not read (test-only): dre-attention spike.rs, *_tests.rs, tests.rs; dre-kron-hola *_tests.rs, *_reference.rs; dre-lngram routing_tests.rs and tests/; dre-encoder src/tests/; dre-ohc src/tests.rs; dre-text src/tests and tests/; dre-wavelet tests/; dre-gpu-check tests/. In-file `#[cfg(test)]` modules (e.g. attention_kernel.rs:264+, relay.rs:277+, layer.rs:112+, kron.rs:646+, dre-core lib.rs:392+, dre-gpu-check lib.rs:5-385, dre-grassmann-flow lib.rs:767+) were skipped; the whole of dre-gpu-check/src/lib.rs is one `#[cfg(test)]` module.
- Bodies of CubeCL kernel files (relay_attention_kernel.rs 330-940, hola.rs 320-772, kron.rs, hola_ops/kron_ops/hola_cpu/kron_cpu/convolution/rotary) were read for literals, caps and numbers; they hold indexing arithmetic only and no model hyper-parameters beyond those tabulated.

### Which crates the production model actually uses

Production model = `EncoderConfig::new().with_backbone(Backbone15Config::a5())` (src/config.rs:228) feeding the relation head in dre-relations. A5 schedule: L W N K F H W N K F K H H W N K F K H F (schedule.rs:82-86).

| Crate | Used by production? | Where | Finding |
|---|---|---|---|
| dre-core | yes | every crate; src/ (device, `BatchLayout`, `project`, profile) | Infrastructure; no model constants. `profile.rs` is diagnostics only (env `DRE_COMPONENT_PROFILE`, `DRE_MEMORY_PHASES`, `DRE_TIME_PHASES`, `DRE_EXP004_PROFILE`). |
| dre-encoder | yes | src/config.rs:228, src/model.rs, train and eval | Holds the A5 architecture constants. A4 path (`spec_schedule`, `grow_a4`, `STAGE_COUNT` 15) is still on the production path because `a5()` = `new().grow_a4()`; `FINAL_BANK_STAGE` has no production caller (tests only); `init_source_only` is reached only for non-A5 schedules. |
| dre-ohc | yes | all 20 stages, 2 readouts, stream init, relay init (via dre-encoder) | Core constants: γ, α, epsilons, STREAMS. |
| dre-attention | yes | `L` x1 and `H` x4 blocks (via dre-encoder, A5 indices 0, 5, 11, 12, 18) and the span prior (crates/dre-relations/src/span_prior.rs:13 uses `LocalAttention`); `LOCAL_ATTENTION_RADIUS` pinned in src/config.rs:215,244,277 and bundle metadata | Radius 24 shapes both the encoder and the span prior. `into_source_only` is used only by tests (relay_batch_tests.rs:179, backbone.rs:482 inside tests). `spike.rs` is test-only. |
| dre-wavelet | yes | 3 `W` blocks (A5 idx 1, 6, 13) via dre-encoder | |
| dre-lngram | yes | 3 `N` blocks (idx 2, 7, 14) via dre-encoder | |
| dre-kron-hola | yes | 5 `K` blocks (idx 3, 8, 10, 15, 17) via dre-encoder | |
| dre-grassmann-flow | yes, bidirectional path only | crates/dre-relations/src/triplet_head.rs:195 (config), :546 (`apply_document_grassmann_flow`) | `forward_causal`, the whole causal parameter set (`CausalPluckerParams`, chunk_size, value_decay, local_plucker_proj, local_chordal_gate) and `examples/vs_attention.rs` are not used by the model; they are dormant code kept for a benchmark. |
| dre-text | yes | tokenizer, NFC offsets, source spans, output JSON (src/text.rs, src/config.rs, src/extract.rs, ...) | `bin/query_distribution.rs` is **not** consumed by any code under src/ or crates/*/src (only its own test runs it): an orphan tool whose 64-query floor rule seems superseded by the 256-slot head. |
| dre-gpu-check | **no** | listed in workspace Cargo.toml only; no crate depends on it; mentioned only in docs (prod_training.md, codebase_health_2026-12-07.md) | Entire `src/lib.rs` is a `#[cfg(test)]` module of ignored GPU diagnostics (Simplification E21 "coverage boundary"): a crate with no production code, nothing uses it. |

### Table of values

| ID | File:line | Name / literal | Value | What it controls (plain words) | Class | Stated basis in code or docs | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| E1 | crates/dre-encoder/src/backbone.rs:32 | `EARLY_BANK_STAGE` | 5 | Which block's output is read out as the "early" bank that the head also consumes | architecture | doc: "spec §4, §13 cache_early_bank_at_stage" (internal SPEC.md, not a paper) | hand-set, no basis | Spec is the owner's own design doc; no experiment or rule picks 5 (of 20 A5 blocks). In A5 the stage numbering did not move when 5 blocks were inserted. |
| E2 | crates/dre-encoder/src/backbone.rs:34 | `FINAL_BANK_STAGE` | `STAGE_COUNT` (15) | Exported "final bank" stage number; equals the A4 block count even though A5 reads out after block 20 | architecture | doc says "A5 uses its last block (20)" | derived | Only meaningful for A4; stale for A5 (A5 last block is 20). Only referenced by tests (dre-encoder/src/tests, src/bin/param_count.rs prints early/stage count) - no production caller. |
| E3 | crates/dre-encoder/src/backbone.rs:85-87 | local-attention check `d_model/heads/head_dim` | 640 / 10 / 64 | Width of every stream, number of heads, head width of every `L` block | architecture | none in code; `docs/SPEC.md` | hand-set, no basis | A refusal if a block differs, so the sizes are frozen by validation, not just defaults. |
| E4 | crates/dre-encoder/src/backbone.rs:90-92 | relay-attention check `d/heads/head_dim` | 640 / 10 / 64 | Same for the hybrid `H` blocks | architecture | none | hand-set, no basis | |
| E5 | crates/dre-encoder/src/backbone.rs:95-97 | wavelet check `d_model/groups/levels` | 640 / 10 / 4 | Width, channel groups, decomposition levels of every `W` block | architecture | none | hand-set, no basis | See dre-wavelet rows. |
| E6 | crates/dre-encoder/src/backbone.rs:99 | Lngram check `d_model` | 640 | Width of `N` blocks | architecture | none | hand-set, no basis | |
| E7 | crates/dre-encoder/src/backbone.rs:101-104 | Kron-HOLA check `d_model/heads/key_dim/value_dim` | 640 / 4 / 32 / 64 | Width, heads, key and value width of every `K` block | architecture | none | hand-set, no basis | |
| E8 | crates/dre-encoder/src/backbone.rs:107-108 | SwiGLU check `d_model/d_ff` | 640 / 1536 (3072 for A5 block index 19) | Hidden width of every `F` block, doubled only in the last block | architecture | doc: "current blocks use 1536, with 3072 in the final A5 block" (swiglu.rs:1) | hand-set, no basis | No rule for why only the last block is doubled; the `block == 19` literal is a position constant. |
| E9 | crates/dre-encoder/src/backbone.rs:131 | `Backbone15Config.d_model` default | 640 | Stream/operator/bank width (the 640 everywhere in this crate) | architecture | none ("spec §0") | hand-set, no basis | Note `crates/dre-encoder/src/lib.rs:5-14` docs still say 512 (stale). src/model.rs maps to a 512 head interface (outside slice). |
| E10 | crates/dre-encoder/src/backbone.rs:134 | `Backbone15Config.schedule` default | `spec_schedule()` (15 blocks) | Operator sequence when no schedule is given | architecture | E02 | hand-set, no basis | Production uses A5 via `Backbone15Config::a5()` (backbone.rs:276; src/config.rs:228). |
| E11 | crates/dre-encoder/src/backbone.rs:167 | `check_widths(.., 640)` | 640 | Hard refusal if backbone width is not 640 | architecture | none | hand-set, no basis | Re-states the 640 as a validation, so width cannot be changed by config alone. |
| E12 | crates/dre-encoder/src/backbone.rs:168 | relay slot check | 16 | Number of global relay slots must be 16 | architecture | E04 "design choice" | hand-set, no basis | Also hard-coded in dre-attention (relay.rs:106, oracle.rs:86, relay_attention_kernel.rs:298,311,734,804,805,1009) and encoder.rs:55 message. |
| E13 | crates/dre-encoder/src/backbone.rs:200 | heads/groups must equal | 10 | Same 10 as above | architecture | none | hand-set, no basis | |
| E14 | crates/dre-encoder/src/backbone.rs:231-232 | bank readouts forced to `Precision::Fp32` | FP32 | Readout gates always computed in FP32 even in bf16 mode | numerical | docs/references/precision.md | numerical | |
| E15 | crates/dre-encoder/src/backbone.rs:218 | last-hybrid special init | `index == A5_FINAL_RELAY_BLOCK` -> `init_last_update` | Which hybrid block gets the tiny-normal relay-write init | initial value | doc "The last hybrid in A5 updates the sidecar used by the head" | hand-set, no basis | See attention row for the 1e-3 value. |
| E16 | crates/dre-encoder/src/schedule.rs:8 | `STAGE_COUNT` | 15 | Number of A4 blocks | architecture | spec | hand-set, no basis | |
| E17 | crates/dre-encoder/src/schedule.rs:10 | `A5_BLOCK_COUNT` | 20 | Number of A5 blocks (the production encoder) | architecture | none | hand-set, no basis | Growth from 15 to 20 is an owner/design choice; no rule says why 20. |
| E18 | crates/dre-encoder/src/schedule.rs:12 | `A5_FINAL_RELAY_BLOCK` | `A5_BLOCK_COUNT - 2` = 18 (0-based) | Which block is the last hybrid whose relay write reaches the head | architecture | doc "the last hybrid in A5" | derived | Follows from the fixed A5 order (`...K H F`). |
| E19 | crates/dre-encoder/src/schedule.rs:14 | `A4_TO_A5_BLOCKS` | `[0..9,12,13,14,15,16]` | Where each A4 block lands in the A5 order (5 inserted blocks) | architecture | none | hand-set, no basis | Only used by `grow_a4`. |
| E20 | crates/dre-encoder/src/schedule.rs:16 | `LNGRAM_COUNT` | 3 | Required count of `N` blocks | architecture | "spec §0 L_N" | hand-set, no basis | |
| E21 | crates/dre-encoder/src/schedule.rs:18, 115, 143 | `SWIGLU_COUNT` / A5 swiglu count | 3 (A4) / 4 (A5) | Required count of `F` blocks | architecture | "spec §0 L_F" | hand-set, no basis | |
| E22 | crates/dre-encoder/src/schedule.rs:73-80 | `spec_schedule()` + Simplification E02 | `L W N K F H W N K F H W N K F` | The exact operator order of A4 | architecture | "Simplification E02 (design choice)" | hand-set, no basis | |
| E23 | crates/dre-encoder/src/schedule.rs:82-86 | `a5_schedule()` | `L W N K F H W N K F K H H W N K F K H F` | The exact operator order of A5 (production) | architecture | none | hand-set, no basis | Two `H H` / `K H` extra blocks, where global relay communication happens at only 4 of 20 blocks (idx 5,11,12,18). |
| E24 | crates/dre-encoder/src/encoder.rs:20 | `EncoderConfig.max_tokens` | 4096 | Longest document the encoder accepts; asserts otherwise | safety cap | "spec §13 text.max_tokens ... PLAN D5" | safety cap | Chosen; ties to dre-attention `ROTARY_MAX_TOKENS` 4096. Not derived from memory; violation panics (encoder.rs:137-141). |
| E25 | crates/dre-encoder/src/embedding.rs:25 | `vocab_size` default | 131072 | Token table rows | architecture | doc: "tokenizer vocabulary size V"; tokenizer.md (see dre-text rows) | hand-set, no basis | Must match tokenizer vocab; the tokenizer trainer in dre-text takes the same 131072? (see T rows). |
| E26 | crates/dre-encoder/src/embedding.rs:28 | `embedding_dim` | 256 | Width of token lookup before projection to 640 | architecture | "Simplification E01 (design choice)" | hand-set, no basis | Doc line 1 says "256 → 640"; encoder lib.rs says 256->512 (stale). |
| E27 | crates/dre-encoder/src/embedding.rs:31 | `d_model` | 640 | Model width | architecture | none | hand-set, no basis | |
| E28 | crates/dre-encoder/src/embedding.rs:34 (`EmbeddingConfig::new`) | token table init | Burn default N(0,1) | Initial token vectors | initial value | doc "Burn defaults, E ~ N(0, 1)" | learned | Parameter moves under training. Std 1 is the Burn default, not set against a width. |
| E29 | crates/dre-encoder/src/embedding.rs:35 | projection init | Burn Linear default (U(±1/√256)), no bias | Initial 256->640 projection | initial value | doc "Burn defaults" | learned | |
| E30 | crates/dre-encoder/src/swiglu.rs:20,23 | `d_model`, `d_ff` defaults | 640, 1536 | Width and hidden width of `F` | architecture | doc: "current blocks use 1536" | hand-set, no basis | Ratio 2.4x, not 8/3 x. |
| E31 | crates/dre-encoder/src/swiglu.rs:30-33 | SwiGLU init | Burn defaults; no biases | Initial weights | initial value | doc "Burn default of both modules" | learned | |
| E32 | crates/dre-ohc/src/lib.rs:23 | `STREAMS` | 4 | Number of parallel residual streams (SO(4) rotation needs exactly 4) | architecture | "spec §0 S"; oHC paper uses quaternion pair for n=4 | paper value | oHC paper (docs/references/ohc.md); n=4 is where the quaternion-pair SO(4) form applies. |
| E33 | crates/dre-ohc/src/rotation.rs:13 | `QUATERNION_EPSILON` | 1e-12 | Added under the square root when normalising a quaternion | numerical | doc: "oHC Eq. (12)... 1+eps rounds to 1 in f32" | numerical | Paper epsilon; chosen so Q = I exactly at logits 0. |
| E34 | crates/dre-ohc/src/rotation.rs:16 | `ROTATION_LOGITS` | 8 | Logits per rotation (4 per quaternion) | architecture | oHC §3.6 Eq. 8 | paper value | Structural for the quaternion pair. |
| E35 | crates/dre-ohc/src/rotation.rs:19-32,36-48 | `LEFT`, `RIGHT_CONJUGATE` sign tables, 16x16 pattern | ±1 tables | Quaternion multiplication pattern | architecture | oHC Eq. 15 / Appendix 8 | paper value | Fixed math table, no trainable part. |
| E36 | crates/dre-ohc/src/rotation.rs:61-63 | `identity_offset` | (1,0,0,0,1,0,0,0) | Adds 1 to quaternion real parts so logits=0 gives identity | initial value | oHC Eq. 12 | paper value | Constant. |
| E37 | crates/dre-ohc/src/readout.rs:27 | `OhcReadoutConfig.d_model` | 640 | Readout width | architecture | none | hand-set, no basis | |
| E38 | crates/dre-ohc/src/readout.rs:30 | readout gate floor `epsilon` | 1e-5 | Minimum weight each stream gets in the readout (c_ts = sigmoid + 1e-5) | numerical | doc: "Additive gate floor"; docs/references/ohc.md says ε = 1e-5 (Megatron `hc_head` style) | paper value | Megatron-LM reference default, not measured for this model. |
| E39 | crates/dre-ohc/src/readout.rs:33 | readout `norm_epsilon` | 8e-6 | Epsilon of flattened-gate RMS and output RMSNorm | numerical | none stated; doc ohc.md:51 says ε = 1e-5 for the RMSNorm | hand-set, no basis | 8e-6 = 0.8 x 1e-5 (0.8 = 512/640); code and docs disagree (docs say 1e-5). Looks like a leftover of a 512->640 width rescale. |
| E40 | crates/dre-ohc/src/readout.rs:41 | gate-projection init limit | sqrt(6/(4d+4)) | Initial spread of the 4-stream readout gate | initial value | "Xavier-uniform limit of the reference hc_head_fn" (Megatron) | learned | Moves under training. |
| E41 | crates/dre-ohc/src/readout.rs:54-55 | readout gate bias / scale init | 0 / 1 | Starting bias and scale of the readout gate | initial value | docs/references/ohc.md table: β_c, s = 0, 1 (Megatron `hc_head_base`, `hc_head_scale`) | learned | Both trainable (`Param`). |
| E42 | crates/dre-ohc/src/readout.rs:1-4 | Simplification E05 | readout = weighted sum + RMSNorm | Design choice: banks are contracted; consumers do not see the four streams | architecture | "Simplification E05 (design choice)" | paper value | Follows Megatron hybrid stack readout per doc, but the oHC paper does not state its readout. |
| E43 | crates/dre-ohc/src/streams.rs:18 | `StreamInitConfig.d_model` | 640 | Width | architecture | none | hand-set, no basis | |
| E44 | crates/dre-ohc/src/streams.rs:21 | `perturbation_std` | 0.02 | Std of the initial per-stream scale (around 1) and offset (around 0) | initial value | "spec §1.2" | learned | Parameters trainable. 0.02 is conventional, not derived. |
| E45 | crates/dre-ohc/src/streams.rs:4 | Simplification E03 | four streams from one embedding | All four streams are one embedding with per-stream affine | architecture | "Simplification E03 (spec design)" | hand-set, no basis | |
| E46 | crates/dre-ohc/src/relay_streams.rs:11 | `PROJECTED_SOURCE_VARIANCE` | 1/3 | Std (sqrt(1/3)) of the initial relay vectors | initial value | comment: "E~N(0,1), P~U(±1/√d_emb) give Var((EP)_c)=1/3; match that variance" | derived | Derived from the embedding init rule; learned afterwards (`relay_vectors` Param). |
| E47 | crates/dre-ohc/src/relay_streams.rs:19-20 | `relay_slots` + Simplification E04 | 16 | Number of global relay slots per document | architecture | "Simplification E04 (design choice)" | hand-set, no basis | Duplicated as literal 16 in encoder validation and every relay kernel. |
| E48 | crates/dre-ohc/src/relay_streams.rs:21 | relay `d_model` | 640 | Width | architecture | none | hand-set, no basis | |
| E49 | crates/dre-ohc/src/relay_streams.rs:24 | relay `perturbation_std` | 0.02 | Initial stream spread of the relay bank | initial value | none | learned | |
| E50 | crates/dre-ohc/src/stage.rs:36 | `GATE_NORM_EPSILON` | 8.944271909999159e-7 (= sqrt(512/640)·1e-6) | Epsilon after the RMS of flattened streams in the read/write gate | numerical | comment: "Current ε = sqrt(512/640)·1e-6"; ohc.md says 1e-6 (Megatron) | hand-set, no basis | Constant is a 512->640 rescale of the Megatron 1e-6; docs still quote 1e-6 and 512 widths. |
| E51 | crates/dre-ohc/src/stage.rs:39 | `READ_WEIGHT_FLOOR` | 1e-6 | Minimum read weight per stream | numerical | "as in the reference's h_pre = σ(·) + 1e-6" (Megatron) | paper value | Megatron-LM reference, not the paper's own number. |
| E52 | crates/dre-ohc/src/stage.rs:49 | `OhcStageConfig.d_model` | 640 | Stage width | architecture | none | hand-set, no basis | |
| E53 | crates/dre-ohc/src/stage.rs:52-53 | `gate_scale_init` | 0.01 | Initial α_read, α_write (trainable) and the fixed α_mix | initial value | "reference mhc_init_gating_factor"; ohc.md table | learned (α_read, α_write); **fixed** (α_mix, stage.rs:93,124 a plain f64 field) | α_mix = 0.01 is never trained: it permanently sets the rotation logits to 0.01·p (paper §5 freezes it at init). |
| E54 | crates/dre-ohc/src/stage.rs:55-56 | `write_scale_init` (γ) | 0.1 | Initial size of what each stage writes back into the four streams | initial value | doc: "LayerScale value for depth ≤ 18 (CaiT arXiv:2103.17239 §2)"; ohc.md says "not paper-prescribed depth-dependent tuning" | learned | γ is a trainable scalar per stage. CaiT's rule is 0.1 only for depth ≤ 18; A5 has 20 blocks, CaiT gives 1e-5 at 24 deep, so 0.1 is outside the quoted source's range. |
| E55 | crates/dre-ohc/src/stage.rs:61 | `norm_epsilon` | 8e-6 | Epsilon of the per-stream RMSNorm in the read | numerical | doc ohc.md:51: "ε = 1e-5" | hand-set, no basis | Code 8e-6 vs docs 1e-5; same 0.8x rescale as the readout. |
| E56 | crates/dre-ohc/src/stage.rs:70 | gate projection init limit | sqrt(6/(4d+16+8)) | Initial spread of W (4d x 16) | initial value | "Xavier-uniform limit of the reference projection [n·C -> n²+2n]" | learned | |
| E57 | crates/dre-ohc/src/stage.rs:82 | `read_bias` init | −ln(3) | Starting read bias so the 4 read weights sum to ~1 | initial value | test `wave4c_unit_sum_initial_read_weights_cpu`; doc says "β = 0 (Megatron)" | derived | Derived (σ(b)=1/4 with 4 streams); contradicts ohc.md table which says bias 0. Trainable. |
| E58 | crates/dre-ohc/src/stage.rs:83-84 | `write_bias`, `mix_bias` init | 0 | Initial write and rotation biases | initial value | Megatron `bias = zeros` | learned | |
| E59 | crates/dre-ohc/src/stage.rs:156 | write-weight scale | 2.0 (`sigmoid(..)·2`) | Maximum write weight b ∈ (0,2) | output | "b_t = 2σ(...)" (Megatron h_post) | paper value | Megatron/mHC `h_post = 2σ`. |
| E60 | crates/dre-core/src/lib.rs:58 | CubeCL environment suffix | `"-dre-plane-width-1"` / `"-dre-cuda-ieee-f32-v1"` | Cache namespace for tuned kernels | numerical | comment "Kernel selection changed" | numerical | Format/version string; not a model constant. |
| E61 | crates/dre-core/src/lib.rs:15-31 | `Precision` default | `Fp32` | Default numeric precision | numerical | docs/references/precision.md | numerical | Production setting: check `TrainConfig`/config (outside slice). |
| E62 | crates/dre-core/src/lib.rs:35-47 | `project` mixed branch | BF16 matmul, FP32 params | Mixed-precision projection | numerical | precision.md | numerical | |
| E63 | crates/dre-core/src/profile.rs:207 | `COLUMN_COUNTS_LEN` | 10 | Number of diagnostic counters | numerical | none | numerical | Diagnostics only (env `DRE_COMPONENT_PROFILE`, `DRE_MEMORY_PHASES`, `DRE_TIME_PHASES`). No model effect. |
| E64 | crates/dre-attention/src/lib.rs:7 | `LOCAL_ATTENTION_RADIUS` + Simplification E15 | 24 | How far (±24 tokens, ≤49 keys, same document only) every source token can attend in `L` and `H` blocks | output | "Simplification E15 (design choice)"; local_attention.md "current fixed radius24 policy"; Longformer §3.1 is the cited source but uses a configurable window (w=512 in its pretraining), not 24 | hand-set, no basis | Pinned by `src/config.rs:277` and bundle loader (`src/config.rs:244`): any other radius is refused. Doc admits it "changes the model's attention graph". |
| E65 | crates/dre-attention/src/layer.rs:8 | `ROTARY_MAX_TOKENS` + Simplification E19 | 4096 | Number of document-local positions for RoPE; table not extended | safety cap | "Simplification E19 (operational limit)" | safety cap | Chosen, equals encoder `max_tokens`; longer docs are split before the encoder (PLAN D5). Not derived from machine; out-of-range -> panic in encoder assert. |
| E66 | crates/dre-attention/src/layer.rs:16,19,22 | `LocalAttentionConfig` heads/head_dim/d | 10 / 64 / 640 | Head count and width of `L` blocks | architecture | none | hand-set, no basis | |
| E67 | crates/dre-attention/src/layer.rs:32-35 | Q/K/V/O `LinearConfig` | Burn default (Kaiming-uniform gain 1/√3, bias on) | Initial attention projections | initial value | none | learned | |
| E68 | crates/dre-attention/src/layer.rs:36 | `RotaryEncodingConfig::new` theta | 10000 (Burn default, burn-nn-0.22.1/src/modules/rope_encoding.rs:24) | RoPE base frequency | architecture | RoFormer default; not named in this crate | paper value | Implicit default of the framework, never stated in this repo. |
| E69 | crates/dre-attention/src/layer.rs:88-90 | Simplification E17 | source Q/K rotated, relay Q/K not | Design choice about positions | architecture | "Simplification E17 (design choice)" | hand-set, no basis | |
| E70 | crates/dre-attention/src/layer.rs:74 | Simplification E18 | pure-local kernel stored FP32 | "BF16 local-kernel storage failed the original f64 cancellation fixture" | numerical | precision.md "measured gate" | fitted once, frozen in source | Measured on a test fixture. |
| E71 | crates/dre-attention/src/relay.rs:13-18 | `LocalGlobalRelayAttentionConfig` heads/head_dim/d | 10 / 64 / 640 | Same for `H` blocks | architecture | none | hand-set, no basis | |
| E72 | crates/dre-attention/src/relay.rs:34 | `init_last_update` output std | Normal(0, 1e-3), bias 0 | Initial size of the last hybrid's relay write | initial value | comment "Seed the last A5 broadcast with a small nonzero write" | learned | Trainable, but 1e-3 is a hand pick; with write scale γ=0.1 this write starts near zero. The block-18 relay write is what the head sees as `relays_final`. |
| E73 | crates/dre-attention/src/relay.rs:106 | relay slot count assert | 16 | Fixed 16 relays per document | architecture | E04/E16 | hand-set, no basis | Also oracle.rs:86-87; relay_attention_kernel.rs:298,311,734,804,805,1009. |
| E74 | crates/dre-attention/src/relay.rs:111 | `lower_elem(0.5)` on document_valid | 0.5 | Cuts a 0/1 validity flag | numerical | structural | numerical | Structural, not a hyper-parameter. |
| E75 | crates/dre-attention/src/relay.rs:170-171 | Simplification E16 | ±24 local keys + own 16 relays in one softmax | Design choice: sparse support instead of global attention | output | "Simplification E16 (design choice)" | hand-set, no basis | Radius from E15. |
| E76 | crates/dre-attention/src/relay.rs:132 | "E22" mixed BF16 storage with FP32 dots | BF16 QKV/out | Precision of source attention in bf16 mode | numerical | comment only | numerical | |
| E77 | crates/dre-attention/src/attention_kernel.rs:126-127,129-130,144; relay_attention_kernel.rs:172,191,227,269,684,707,801,1009; kernel.rs:9 | head width literal 64 | 64 | Hard-coded head width in every kernel and assert | architecture | none | hand-set, no basis | Fixed layout; changing `head_dim` panics. |
| E78 | crates/dre-attention/src/relay_attention_kernel.rs:233,234,236,509,512 | softmax scale literal | 0.125 (= 1/√64) | Attention logit scale | numerical | scaled dot product, Longformer Eq.1 | derived | Literal in kernels; the oracle derives it from `width` (oracle.rs:45). |
| E79 | crates/dre-attention/src/relay_attention_kernel.rs:132-136,153 | `QUERY_TILE_ROWS`, `KEY_TILE_ROWS`, `SHARED_VECTOR_STRIDE`, `relay_rows` | 8, 16, 65, 16 | GPU tile sizes | safety cap | comments (bank-conflict padding; "one pair per lane in four warps") | numerical | Performance layout only; CPU path uses 1/1/1. |
| E80 | crates/dre-attention/src/rotary.rs:110-115 | rotary launch block size | 128 | Threads per workgroup | numerical | none | numerical | |
| E81 | crates/dre-attention/src/attention_kernel.rs:8-13,72-79 | max X grid | `min(device max, u16::MAX=65535)` | Dispatch splitting | safety cap | doc local_attention.md | safety cap | Derived from the device, clamped by 65535; assertion fires if exceeded. |
| E82 | crates/dre-grassmann-flow/src/lib.rs:31 | `EPS` | 1e-6 | Added under the root when unit-normalising query/key vectors | numerical | none | numerical | |
| E83 | crates/dre-grassmann-flow/src/lib.rs:33,36 | `BIDIRECTIONAL_RIDGE_FLOOR` | 1e-4 ("H155: lower the numerical ridge floor") | Smallest ridge (regulariser) of the per-subspace Gram solve in the bidirectional pass: ridge = softplus(raw)+1e-4 | output | comment "H155: lower the numerical ridge floor for the normalized bidirectional Gram solve" (internal hypothesis ledger H155) | fitted once, frozen in source | Moved down from the causal path's 0.1 (lib.rs:437) by hand in H155; the learned part can still move, the floor cannot. |
| E84 | crates/dre-grassmann-flow/src/lib.rs:53 | `hidden` default | 512 | Width | architecture | doc "Zhang arXiv:2512.19428" (no width prescribed) | hand-set, no basis | Production overrides it with the denoiser hidden (512): `triplet_head.rs:195-200`. |
| E85 | crates/dre-grassmann-flow/src/lib.rs:56 | `heads` default | 4 | Number of independent Grassmann heads | architecture | none; production picks 4 when h≥64 and h%4==0, else 2 or 1 (`triplet_head.rs:188`) | hand-set, no basis | Production head rule is itself a hand ladder. |
| E86 | crates/dre-grassmann-flow/src/lib.rs:59 | `subspaces` default | 16 | Competing subspaces per head | architecture | none; production derives = head_dim / rank = 16 at 512 | derived | Production derivation from head_dim and rank; rank ladder is hand-set. |
| E87 | crates/dre-grassmann-flow/src/lib.rs:62 | `rank` default | 8 | Dimension of each subspace | architecture | none; production picks 8 if head_dim≥16 and %8==0 (`triplet_head.rs:190`) | hand-set, no basis | |
| E88 | crates/dre-grassmann-flow/src/lib.rs:65 | `chunk_size` | 32 | Causal chunk length | architecture | none | hand-set, no basis | Not used by the bidirectional path the head runs; only `forward_causal` (benchmark). |
| E89 | crates/dre-grassmann-flow/src/lib.rs:69 | `zero_init_output` | false (production true, `triplet_head.rs:198`) | Starts the layer as exact identity | initial value | doc "ideal for measuring single-layer contribution" | learned | Output Linear can move; but with a zero output weight the layer's other parameters get no gradient at step 0. |
| E90 | crates/dre-grassmann-flow/src/lib.rs:76 | `causal` | false | Allocates causal-only parameters | architecture | H147 | hand-set, no basis | Causal parameters (below) exist only in the benchmark example. |
| E91 | crates/dre-grassmann-flow/src/lib.rs:107 | `local_plucker_proj` init | Normal(0, 0.02) | Causal-only | initial value | none | learned | Unused by production (causal=false). |
| E92 | crates/dre-grassmann-flow/src/lib.rs:110 | `value_decay` init | 3.0 (γ=σ(3)=0.95) | Causal-only value retention | initial value | none | learned | Unused by production. |
| E93 | crates/dre-grassmann-flow/src/lib.rs:113 | `local_chordal_gate` init | 0 (σ=0.5) | Causal-only | initial value | none | learned | Unused by production. |
| E94 | crates/dre-grassmann-flow/src/lib.rs:118 | `RmsNormConfig::new` epsilon | Burn default 1e-5 | Input norm epsilon | numerical | none | numerical | |
| E95 | crates/dre-grassmann-flow/src/lib.rs:124-126 | `write_gate` init | weights 0 (so α=σ(0)=0.5), bias default | Write velocity at start | initial value | comment: "data-dependent manifold flow velocity" | learned | |
| E96 | crates/dre-grassmann-flow/src/lib.rs:129 | `init_skew` std | 0.05 | Size of the starting subspace frame generator (scaled again by lib.rs:325) | initial value | none | learned | Frames are rescaled to ||A||_F ≤ 0.5 so the std matters little. |
| E97 | crates/dre-grassmann-flow/src/lib.rs:133 | `subspace_temp` init | 4.0 (softplus→4.02; the bidirectional pass multiplies by M=16 at lib.rs:669-670 so effective ≈ 64) | Sharpness of the principal-angle routing softmax | initial value | comment "Initialized at ~4.0 so initial routing over M subspaces has clear discrimination" | learned | The ×M factor (lib.rs:669) is an unexplained hand multiplier that applies only in the bidirectional pass, i.e. the pass the head uses. |
| E98 | crates/dre-grassmann-flow/src/lib.rs:136 | `subspace_bias` init | 0 | Routing bias | initial value | none | learned | |
| E99 | crates/dre-grassmann-flow/src/lib.rs:138 | `retract_step` init | −0.5 (η=σ(−0.5)=0.38) | Geodesic step size of the subspace update | initial value | none | learned | |
| E100 | crates/dre-grassmann-flow/src/lib.rs:141 | `delta_ridge` init | −2.0 (softplus 0.127) | Learned part of the Gram ridge | initial value | none | learned | |
| E101 | crates/dre-grassmann-flow/src/lib.rs:188-196 | Newton–Schulz iterations | 3 | Matrix-inverse accuracy | numerical | comment "error ≤ (1/16)^8 = 2.3e-10" | derived | Derived from the 0.25 spectral bound. |
| E102 | crates/dre-grassmann-flow/src/lib.rs:211 | Cholesky pivot clamp | 1e-12 | Floor on pivot before sqrt | numerical | none | numerical | |
| E103 | crates/dre-grassmann-flow/src/lib.rs:261 | trust-region `+1.0` | Δ_eff = Δ / sqrt(‖Δ‖²+1) | Caps the subspace update size | output | comment "so ||Delta_eff||_F < 1 and 1/4 η²||G||≤0.25" | derived | Derived from the Newton–Schulz bound, not tuned. |
| E104 | crates/dre-grassmann-flow/src/lib.rs:264 | `0.25` | ¼ η² | Woodbury–Cayley retraction coefficient | numerical | the closed form (lib.rs:250) | derived | Algebraic. |
| E105 | crates/dre-grassmann-flow/src/lib.rs:296 | invariant epsilon | 1e-12 | Diagnostic only | numerical | none | numerical | |
| E106 | crates/dre-grassmann-flow/src/lib.rs:325 | frame scale | A scaled to ‖A‖_F ≤ 0.5 | Initial frame generator size | numerical | comment "=> ||A^T A||_2 ≤ 0.25 => 3-step Newton–Schulz exact" | derived | |
| E107 | crates/dre-grassmann-flow/src/lib.rs:437 | causal ridge `+ 0.1` | 0.1 | Causal-only ridge floor | output | none | hand-set, no basis | Causal path only; contradicts the 1e-4 floor of the bidirectional path. |
| E108 | crates/dre-grassmann-flow/src/lib.rs:503,523 | damping `+ 1.0` | 1.0 | Null partner / "damped by +1 so distractor chunks produce near-zero tangent" | output | comment only | hand-set, no basis | Causal path and bidirectional step 1 (lib.rs:699): the update Δ is divided by (Σπ+1), so a slot set with total routing mass n gets damped by n/(n+1) at every size. |
| E109 | crates/dre-grassmann-flow/src/lib.rs:711 | `z_m1 + 1e-4` | 1e-4 | Step-2 normaliser of routing mass (vs +1.0 in step 1) | output | none | hand-set, no basis | Different constant for the same quantity in the two steps; the Gram ridge (floor 1e-4) is divided by this too. |
| E110 | crates/dre-grassmann-flow/src/lib.rs:737 | `clamp_min(1e-5)` on LOO denominator | 1e-5 | Sherman–Morrison denominator floor | numerical | none | numerical | |
| E111 | crates/dre-grassmann-flow/src/lib.rs:495 | `cos^4 θ` kernel exponent | 4 | Causal local kernel | architecture | "Zhang §" Gr(1,r) chordal kernel | paper value | Causal path only. |
| E112 | crates/dre-grassmann-flow/src/lib.rs:97,101 | output projection | 3·hidden → hidden | Concatenated [z_par, z_orth, y] readout | architecture | none | hand-set, no basis | |
| E113 | crates/dre-grassmann-flow/examples/vs_attention.rs:440-587 | benchmark settings | vocab 64, len 64, hidden 128, heads 4, subspaces 4, rank 8, chunk 16, ffn 256/448, 180 steps, batch 16, AdamW lr 3e-3, wd 0.01, seeds 42/9999, scaling D=256/H=4/M=8/r=8/C=64, L=256..4096 | Standalone benchmark vs a standard MHA | evaluation | none | hand-set, no basis | Stand-alone example; no model effect. Only `docs/codebase_health_2026-12-07.md` mentions it. |
| E114 | crates/dre-kron-hola/src/layer.rs:23 | `d_model` default | 640 | Width | architecture | none (docs/references/kron_hola.md says 512) | hand-set, no basis | |
| E115 | crates/dre-kron-hola/src/layer.rs:26,53 | `heads` | 4 per direction | Number of KronLSTM heads in each direction | architecture | doc "four heads in each direction" | hand-set, no basis | |
| E116 | crates/dre-kron-hola/src/layer.rs:29,53; kron_ops.rs:236; hola.rs:23-24 | `key_dim`, `value_dim` | 32, 64 | Kron head widths; asserted equal | architecture | doc "key width 32, value width 64" | hand-set, no basis | Kernels hard-code 32/64 (kron.rs:20-21, hola.rs:23-24, SCALE 1/√32). |
| E117 | crates/dre-kron-hola/src/layer.rs:33 | `conv_width` | 4 | Causal depthwise conv kernel | architecture | doc "convolution width four" | hand-set, no basis | Delta-block-lm / KronLSTM default; not measured here. |
| E118 | crates/dre-kron-hola/src/layer.rs:36,55; kron_ops.rs:231 | `numerical_tile` | 16 (range 1..=16) | Replay tile; numerical only | safety cap | doc "does not determine HOLA visibility" | numerical | |
| E119 | crates/dre-kron-hola/src/layer.rs:39-40,56; hola.rs:21,92 | `cache_capacity` + Simplification E07 | 64 (asserted 1..=64) | How many earlier source positions each head/direction can recall exactly | output | "Simplification E07 (design choice)": "HOLA always retains at most 64 ... this is a model-support cap, not resource eviction" | hand-set, no basis | The upper bound 64 is also a kernel limit (`assert!((1..=64)...)`), so the value cannot be raised by config. Delta-block-lm default per doc. |
| E120 | crates/dre-kron-hola/src/layer.rs:44-45; hola.rs:22,91 | `local_span` + Simplification E08 | 256 (asserted 1..=256) | Length of the exact within-chunk attention span | output | "Simplification E08 (design choice): 256-token logical spans bound exact within-chunk attention" | hand-set, no basis | Upper bound 256 is a kernel limit. |
| E121 | crates/dre-kron-hola/src/layer.rs:46-47 | `norm_epsilon` | 1e-5 | Epsilon of per-head and HOLA RMS norms | numerical | none | numerical | |
| E122 | crates/dre-kron-hola/src/layer.rs:62-66 | output Linear init | Normal(0, 0.02), no bias | Initial 2·4·64→640 mixer | initial value | docs/references/kron_hola.md says `Normal(0, .02/sqrt(2*encoder_depth))` | learned | Doc and code disagree: code has plain 0.02 with no depth scaling. |
| E123 | crates/dre-kron-hola/src/layer.rs:128 | q/k/v/decay/erase/write init | Normal(0, 0.02) | Initial projections and conv taps (146-148) | initial value | doc "Normal(0,.02)" (delta-block-lm) | learned | |
| E124 | crates/dre-kron-hola/src/layer.rs:133,141 | erase/write bias init | 0 | Initial gate biases (σ=0.5) | initial value | doc "Learned erase/write biases start at zero" | learned | |
| E125 | crates/dre-kron-hola/src/layer.rs:136-138 | `decay_bias` init | dt ~ log-uniform[0.001, 0.1] mapped through inverse softplus; dt clamp ≥ 1e-4 | Initial per-channel forgetting time-scale | initial value | doc "dt is log-uniform on [.001,.1]" (Mamba-style init) | learned | |
| E126 | crates/dre-kron-hola/src/layer.rs:149-151 | `decay_scale` init | log(U(1,16)) | Initial per-head decay rate | initial value | doc says `log(U(0,16))`; code uses U(1,16) | learned | Doc/code mismatch (lower bound 0 vs 1). |
| E127 | crates/dre-kron-hola/src/layer.rs:143-144 | `output_gate` init | weight 0, bias 3.0 (σ=0.95) | Value-gate starts nearly open | initial value | doc "Output-gate weights start at zero and learned biases at 3" | learned | |
| E128 | crates/dre-kron-hola/src/layer.rs:157 | HOLA blend gate init | −4.0 (σ=0.018) | How much the exact-cache read is mixed in at start | initial value | doc "blend logits at -4" | learned | The cache read begins at ~2% weight; whether it ever grows is a training outcome. |
| E129 | crates/dre-kron-hola/src/layer.rs:158 | HOLA sink init | 0 | Sink logit | initial value | doc "sinks at zero" | learned | |
| E130 | crates/dre-kron-hola/src/normalization.rs:34 | `clamp_min(1e-24)` | 1e-24 (=1e-12²) | L2 floor | numerical | doc "paper floor ... max(||x||, 1e-12)" (KronLSTM) | paper value | |
| E131 | crates/dre-kron-hola/src/hola.rs:25 | `KEY_QUERY_GROUPS` | 4 | GPU lane grouping | numerical | none | numerical | |
| E132 | crates/dre-kron-hola/src/hola.rs:26; hola_cpu.rs:7; kron.rs:265,413 | `SCALE` | 0.1767766952966369 = 1/√32 | Attention / query scale | numerical | HOLA/KronLSTM definition | derived | Literal in HOLA kernels; `f32::sqrt(K)` in Kron. |
| E133 | crates/dre-kron-hola/src/hola.rs:90,111 | position exactness limits | sequence ≤ 2^24, snapshots ≤ 2^24 | Float positions must be exact | safety cap | message "float positions must be exact" | safety cap | Derived from f32 mantissa; panics when exceeded. |
| E134 | crates/dre-kron-hola/src/convolution.rs:22 | `TOKEN_TILE` | 128 | Tap-gradient partial tile | numerical | comment "Keep the tap gradient's partials small" | numerical | |
| E135 | crates/dre-kron-hola/src/kron.rs:545-547; kron_ops.rs; hola.rs:736-764 | GPU lanes | plane width 32 or 64, else 1 | Workgroup layout | numerical | device-derived | numerical | |
| E136 | crates/dre-kron-hola/src/kron.rs:559-566 | element-count limit | `u32::MAX` | 32-bit addressing | safety cap | message "fused Kron exceeds 32-bit addressing" | safety cap | Derived from index type. |
| E137 | crates/dre-lngram/src/lib.rs:42 | `d_model` | 640 | Width | architecture | none (docs/references/lngram.md says d=512) | hand-set, no basis | |
| E138 | crates/dre-lngram/src/lib.rs:44-48 | `routes` + Simplification E12 | 64 | Number of discrete address routes R per position | architecture | "Simplification E12 (spec design)"; paper uses R = d/m (640/4 = 160 at this width); doc lngram.md:127 "W_q: 512×256, R=64 spec compact code" | hand-set, no basis | Paper value is derived from the width; this model fixes 64 (so the discretiser is d x 256, not d x d). |
| E139 | crates/dre-lngram/src/lib.rs:50 | `bits_per_route` | 4 (alphabet K = 16; asserted 1..=16) | Bits per route symbol | architecture | E12 / paper `m` | paper value | Paper m=4 (docs lngram.md:16 "Spec values"). |
| E140 | crates/dre-lngram/src/lib.rs:53 | `memory_dim` | 8 | Width d_m of one table row | architecture | doc lngram.md:128: "paper/official code memory_dim = 16 (code default), here 8: spec" | hand-set, no basis | Departs from the official code value 16; no measurement stated. |
| E141 | crates/dre-lngram/src/lib.rs:56 | `orders` | `[2, 3]` (tables of 64·16² = 16,384 and 64·16³ = 262,144 rows) | Which n-gram orders are looked up | architecture | E12; paper orders {2,3} | paper value | |
| E142 | crates/dre-lngram/src/lib.rs:59 | `smoothing` | true | Adds a 3-tap smoothing of the readout | architecture | doc "optional ... for an encoder" | hand-set, no basis | |
| E143 | crates/dre-lngram/src/lib.rs:62-63,125 | `smoothing_dilation` | None -> 1 (adjacent tokens) | Distance between the 3 smoothing taps | architecture | doc lngram.md:131 says "δ = max N = 3 by default"; code comment says "encoder default uses the immediately adjacent tokens" | hand-set, no basis | Doc and code disagree (3 vs 1). |
| E144 | crates/dre-lngram/src/lib.rs:65 | `surrogate` | `OneBit` | Which approximate gradient the hard address gets | objective | "Simplification E20 (paper-backed training approximation)", paper §2.5 / App. A.3 | paper value | |
| E145 | crates/dre-lngram/src/lib.rs:68 | `surrogate_temperature` τ | 1.0 | Temperature of the bit probability in the surrogate gradient | objective | paper τ (App. A); no value cited in code | hand-set, no basis | Plain 1.0; the real paper's temperature setting not stated in this crate. |
| E146 | crates/dre-lngram/src/lib.rs:71 | `surrogate_scale` λ | 1.0 | Global scale of the surrogate gradient into the discretiser | objective | paper λ (App. A) | hand-set, no basis | The discretiser's whole learning signal is scaled by this hand 1.0. |
| E147 | crates/dre-lngram/src/lib.rs:74 | `init_std` | 0.02 | Initial std of discretiser and key/value projections | initial value | doc lngram.md:136 "N(0,0.02) (initializer_range)" (official code) | learned | |
| E148 | crates/dre-lngram/src/lib.rs:77 | `table_initializer` | Zeros | Initial n-gram table rows | initial value | doc "(the official implementation starts from zeros)" | learned | All 16K+262K rows start at 0; rows receive gradient only when their address is hit. |
| E149 | crates/dre-lngram/src/lib.rs:80 | `norm_epsilon` | 8e-7 | Epsilon of every RMSNorm in the module | numerical | doc lngram.md:136 "RMSNorm eps = 1e-6" | hand-set, no basis | 0.8x of the official 1e-6; same rescale pattern as oHC (8e-6 / 8.9e-7). |
| E150 | crates/dre-lngram/src/lib.rs:119,124 | bias / smoothing tap init | zeros | Initial K/V bias and 3 smoothing taps | initial value | doc "zero-init" | learned | Smoothing taps start at 0, so smoothing starts as identity. |
| E151 | crates/dre-lngram/src/lib.rs:278 | gate scale | √d_model | Divisor of the context gate logit | numerical | paper | derived | |
| E152 | crates/dre-lngram/src/lib.rs:343 | hard bit threshold | z > 0 | Binary address bit | output | paper | paper value | Structural. |
| E153 | crates/dre-lngram/src/routing.rs:225-243 | launch block | 256 threads; address space `i32::MAX`; 32-bit grid | Kernel launch size and addressing | safety cap | message "Lngram grid exceeds 32-bit addressing" | safety cap | Derived from index type. |
| E154 | crates/dre-lngram/src/lib.rs:91-99 | table size cap | `R·K^order ≤ i32::MAX` | Max table rows | safety cap | message "Lngram table exceeds i32 address space" | safety cap | |
| E155 | crates/dre-wavelet/src/lib.rs:31,34 | `TRANSFORM`, `SCALE_GATE_ACTIVATION` | "undecimated", "sigmoid" | Format/name strings | architecture | spec §15.2 | paper value | |
| E156 | crates/dre-wavelet/src/lib.rs:37 | `FILTER_TAPS` | 20 | db10 filter length | architecture | WNet §; PyWavelets | paper value | Hard-coded 20 in kernels (smoothing.rs:109,149) and reach 10/19/9 (smoothing.rs:95,134). |
| E157 | crates/dre-wavelet/src/lib.rs:41-62 | `DB10_LOW_PASS` | 20 coefficients | Fixed Daubechies db10 filter | architecture | copied from PyWavelets commit c9b542b2; WNet-Dyn fixes the filter | paper value | Filter fixed (E06). |
| E158 | crates/dre-wavelet/src/lib.rs:162 | `d_model` | 640 | Width | architecture | doc wavelet.md:58: paper d=256, g=8; "capacity640 in docs/SPEC.md" | hand-set, no basis | |
| E159 | crates/dre-wavelet/src/lib.rs:165 | `levels` J | 4 (dilations 1,2,4,8) | Decomposition depth, five bands | architecture | doc wavelet.md:57: paper WNet-Dyn J = 3; "J = 4, spec §3.2 dimension wins" | hand-set, no basis | Departs from the paper's measured J. |
| E160 | crates/dre-wavelet/src/lib.rs:168 | `groups` | 10 | Gate groups per band (64 channels each) | architecture | doc wavelet.md:58: paper g=8; spec | hand-set, no basis | |
| E161 | crates/dre-wavelet/src/lib.rs:171 | `coarse_gate_init` | 0.88 | Initial σ gate of coarse band | initial value | WNet §4.2 | paper value | Learned gate bias; paper value is for the paper's J=3 setup. |
| E162 | crates/dre-wavelet/src/lib.rs:174 | `detail_gate_init` | 0.12 | Initial σ gate of every detail band | initial value | WNet §4.2 | paper value | Same. |
| E163 | crates/dre-wavelet/src/lib.rs:192,201 | projection / gate init | Burn Linear default; gate bias = logit(0.88/0.12) | Initial weights | initial value | none | learned | |
| E164 | crates/dre-wavelet/src/lib.rs:15-17 | Simplification E06 (paper rule) | fixed db10 filter (not learned) | Whether the filter can adapt | architecture | "Simplification E06 (paper rule)" | paper value | |
| E165 | crates/dre-wavelet/src/smoothing.rs:168,183,191 | launch block | 256 | Threads | numerical | none | numerical | |
| E166 | crates/dre-text/src/tokenizer_sentencepiece.rs:28-34 | `SPEC_TRAIN_FLAGS` | unigram, byte_fallback=true, identity normalisation, no whitespace removal, no dummy prefix | Tokeniser design flags | data | "spec §1.1" | hand-set, no basis | Contract-checked at load (lines 268-299), so these are enforced, not just default. |
| E167 | crates/dre-text/src/tokenizer_sentencepiece.rs:37 | `SPECIAL_TOKENS` | `<unk> <bos> <eos> <pad> <doc>` ids 0..4 | Special-token layout | architecture | spec §1.1 | hand-set, no basis | Structural layout. |
| E168 | crates/dre-text/src/tokenizer_sentencepiece.rs:40 | `CHARACTER_COVERAGE` | "0.9995" | Share of characters the SentencePiece vocabulary must cover before byte fallback | data | "§1.1 character_coverage"; SentencePiece's documented value for rich-character-set languages | paper value | Library recommendation, not measured on this corpus. |
| E169 | crates/dre-text/src/tokenizer_sentencepiece.rs:296 | byte-piece count | 256 | Required byte-fallback pieces | architecture | byte fallback contract | derived | Structural (one per byte). |
| E170 | crates/dre-text/src/bin/train_tokenizer.rs:38,50 | `--threads` default and range | 12 (1..=12) | Training parallelism | safety cap | none | safety cap | Chosen for the Spark host (12 cores); not derived at run time. |
| E171 | crates/dre-text/src/bin/train_tokenizer.rs:87-94 | extra `spm_train` flags | hard_vocab_limit=true, allow_whitespace_only_pieces=true, split_by_unicode_script=true, split_by_whitespace=true, input_sentence_size=0, shuffle_input_sentence=false, seed_sentencepiece_size=4000000, max_sentence_length=16384 | How the 131,072-piece vocabulary is learned | data | docs/references/tokenizer.md:53-55 restates them; no source cited | hand-set, no basis | `seed_sentencepiece_size` 4M (library default 1M) and `max_sentence_length` 16384 (default 4192) are hand picks. The shipped tokenizer is already trained (docs/tokenizer_corpus.md) so these are frozen in the artifact, not in a live path. |
| E172 | crates/dre-text/src/bin/train_tokenizer.rs:62 | `--vocab-size` | required CLI argument | Vocabulary size | architecture | spec "131072" | hand-set, no basis | The 131,072 is a spec number; it also sets the token-embedding table height (131072 x 256) in `dre-encoder/src/embedding.rs:25`. |
| E173 | crates/dre-text/src/bin/check_tokenizer.rs:87,90 | production vocab / byte pieces | 131072 / 256 | Production-artifact acceptance check | evaluation | spec | hand-set, no basis | |
| E174 | crates/dre-text/src/bin/check_tokenizer.rs:108-110 | held-out language list and minimum lines | 24 languages, ≥ 200 lines each | Tokeniser fragmentation report acceptance | evaluation | none | hand-set, no basis | Report tool only. |
| E175 | crates/dre-text/src/bin/query_distribution.rs:2-3,61 | query-count floor | 64 (`queries = max(64, ceil(tokens·num/den))`) | Offline rule for how many query slots a document gets | output | docstring "rational linear query rule with floor64" | hand-set, no basis | Orphan: no file under src/ or crates/*/src consumes its report (only `crates/dre-text/tests/query_distribution.rs` runs the binary). The current head has 256 slots (AGENTS.md:37), so this rule seems superseded. |
| E176 | crates/dre-text/src/bin/query_distribution.rs:69 | percentile | 999/1000 (99.9th) | Which density quantile the rule covers | output | docstring "empirical 99.9th percentile" | derived | The quantile 99.9 is hand-chosen; the slope is derived from data. Orphan as above. |
| E177 | crates/dre-text/src/bin/query_distribution.rs:126 | exceptional-document filter | `targets > 64` | Which documents are listed as exceptions | evaluation | none | hand-set, no basis | Orphan. |
| E178 | crates/dre-text/src/bin/query_distribution.rs:34 | source list | `sredfm, redfm, redocred, klue, webred` | Which training shards the rule is fitted on | data | none | hand-set, no basis | Orphan. |
| E179 | crates/dre-text/src/bin/query_distribution.rs:83,104,141,149 | workers 12, queue 2x workers, batch 64 lines, 65536-byte hash buffer | 12 / 2 / 64 / 65536 | Throughput of the offline scan | safety cap | none | safety cap | Orphan. |
| E180 | crates/dre-text/src/output.rs:139-152 | output schema fields | n/a | Names the fields of the §9 JSON; no numeric constants | output | spec §9 | derived | No hand-set number found. |
| E181 | crates/dre-text/src/normalization_offsets.rs:44-46 | segmentation rule | cut before ASCII or ccc=0 & NFC_Quick_Check=Yes | NFC segmentation | data | Unicode normalisation algorithm | derived | No numeric constant. |
| E182 | crates/dre-text/src/ontology.rs; source.rs | none | n/a | Labels / byte spans / sha256 | data | n/a | derived | Simplification E14 (source.rs:13, byte offsets only) is a task adaptation, not a number. |

### Deferral markers (exact words, slice E)

Searched: pending, placeholder, until, for now, not yet, temporar, interim, provisional, to be chosen/set/swept/measured/decided, TODO, FIXME, XXX, owed, stand-in, hand-chosen, hand-set, GUESS, later, workaround, hack, approximat, Simplification, plus legacy/current/H-ledger ids. No `pending`, `placeholder`, `for now`, `TODO`, `FIXME`, `owed`, `stand-in`, `temporary`, `interim` or `to be chosen` occurs in non-test Rust of this slice. The nearest things are below. Most "later/approximat/until" hits are code words (`shift_later_float`, `approximation` of the wavelet) and are not decisions.

**Code comments that fix a number by hand without a rule**

- crates/dre-grassmann-flow/src/lib.rs:32 "H155: lower the numerical ridge floor for the normalized bidirectional Gram solve." (value 1e-4 at :33; the causal path keeps +0.1 at :437)
- crates/dre-grassmann-flow/src/lib.rs:132 "Initialized at ~4.0 so initial routing over M subspaces has clear discrimination."
- crates/dre-grassmann-flow/src/lib.rs:523 "damped by +1 so distractor chunks produce near-zero tangent" (the bidirectional pass repeats the +1.0 at :699 and uses 1e-4 at :711)
- crates/dre-attention/src/relay.rs:31 "Seed the last A5 broadcast with a small nonzero write." (std 1e-3 at :34)
- crates/dre-ohc/src/stage.rs:34 "Current `ε = sqrt(512/640) · 1e-6`" (a 512-width rescale kept after the width became 640)
- crates/dre-ohc/src/stage.rs:54 "(spec §2.1: conservative; LayerScale value for depth ≤ 18)" and docs/references/ohc.md:110 "this is not a paper-prescribed depth-dependent tuning rule" (A5 has 20 blocks)
- crates/dre-encoder/src/backbone.rs:275 "The current A5 encoder configuration: width640, F=1536 and final F=3072." (a statement of present values, no rule)

**Simplification markers present in the slice (each admits a stand-in or design choice, none gives a derivation)**

| Marker | File:line | Exact class words |
|---|---|---|
| E01 | crates/dre-encoder/src/embedding.rs:3 | "(design choice)" 256-wide token table |
| E02 | crates/dre-encoder/src/schedule.rs:73 | "(design choice)" fixed operator order |
| E03 | crates/dre-ohc/src/streams.rs:4 | "(spec design)" four streams from one embedding |
| E04 | crates/dre-ohc/src/relay_streams.rs:17 | "(design choice)" 16 relay slots |
| E05 | crates/dre-ohc/src/readout.rs:3 | "(design choice)" readout contracts four streams |
| E06 | crates/dre-wavelet/src/lib.rs:16 | "(paper rule)" fixed db10 |
| E07 | crates/dre-kron-hola/src/layer.rs:37 | "(design choice)" "a model-support cap, not resource eviction" (64 positions) |
| E08 | crates/dre-kron-hola/src/layer.rs:41 | "(design choice)" 256-token spans |
| E12 | crates/dre-lngram/src/lib.rs:44 | "(spec design)" routes 64, bits 4, memory_dim 8, orders [2,3] |
| E14 | crates/dre-text/src/source.rs:13 | "(task adaptation)" byte offsets |
| E15 | crates/dre-attention/src/lib.rs:4 | "(design choice)" radius 24: "this support restriction changes the model's attention graph" |
| E16 | crates/dre-attention/src/relay.rs:170 | "(design choice)" ±24 window + own 16 relays |
| E17 | crates/dre-attention/src/layer.rs:88 | "(design choice)" source Q/K rotated, relay Q/K not |
| E18 | crates/dre-attention/src/layer.rs:74 | "(precision adaptation)" |
| E19 | crates/dre-attention/src/layer.rs:6 | "(operational limit)" rotary table 4096 "is not extended for longer documents" |
| E20 | crates/dre-lngram/src/lib.rs:22 | "(paper-backed training approximation)" |
| E21 | crates/dre-gpu-check/src/lib.rs:1 | "(coverage boundary)" |
| E22 | crates/dre-attention/src/relay.rs:132 | comment only, mixed BF16 relay reads |

(E09, E10, E11, E13 do not occur in this slice.)

**Statuses and legacy paths**

- crates/dre-text/src/output.rs:38 "Absent until an extraction calibration is applied." (calibration status; no number)
- crates/dre-text/src/output.rs:48 "A fallback is an independent Level-1 decision, not an exact result." (names a fallback mode in the output schema; belongs to the constraint solver outside this slice)
- crates/dre-encoder/src/backbone.rs:158 "Missing only in legacy A4 configs."; :236 "Expands legacy shared A4 settings"; encoder.rs:38 "legacy shared A4 operator settings": the A4 path remains alongside A5.
- crates/dre-grassmann-flow/src/lib.rs:74-75,156 "causal-only" parameters kept behind `causal` (H147) for a benchmark the model does not run.

**Docs of this slice that postpone or contradict the code (these are the documents the code points at)**

- docs/references/kron_hola.md:3 "**Prepared, not launched.**" and states width 512; code is 640.
- docs/references/tokenizer.md:134 "Spec vocab 131072 waits for the D3 corpus" (the 131,072 model is already trained per docs/tokenizer_corpus.md:5).
- docs/references/relay_attention.md:53 "These new regressions are authored, not yet integrated-verification results."
- Value disagreements between code and the docs the code cites: oHC norm epsilon 8e-6 (code) vs 1e-5 (ohc.md:51); gate epsilon 8.94e-7 vs 1e-6 (ohc.md:20); oHC read bias −ln 3 vs "0" (ohc.md:91); Lngram norm epsilon 8e-7 vs 1e-6 (lngram.md:136); Lngram smoothing dilation 1 (lib.rs:125) vs "δ = max N = 3 by default" (lngram.md:131); Kron `decay_scale` log U(1,16) (layer.rs:149-151) vs log U(0,16) (kron_hola.md); Kron output init Normal(0,0.02) (layer.rs:64) vs Normal(0,.02/sqrt(2·depth)) (kron_hola.md); dre-encoder lib.rs:5-12 and encoder.rs:97 still say 512 widths, code is 640 (head interface really is 512, src/config.rs:272).
- Pattern: 8e-6, 8.94e-7, 8e-7 are all 0.8x (= 512/640) rescales of 1e-5, 1e-6, 1e-6; the cause is not written anywhere.

### Worst five (most likely to distort the model silently)

1. **`LOCAL_ATTENTION_RADIUS = 24` (E15/E16, crates/dre-attention/src/lib.rs:7).** Every source token in every `L` and `H` block, and the span prior, sees only keys within ±24 of itself in its document (≤49 keys), and the only other document-wide channel is 16 relay slots at four `H` blocks; the code admits it "changes the model's attention graph", cites Longformer (which uses a configurable window), and src/config.rs:244,277 refuses any other value.
2. **Grassmann routing temperature multiplied by M=16 plus hand damping constants in the bidirectional pass the head actually runs (crates/dre-grassmann-flow/src/lib.rs:669-670, 699, 711, 33).** Effective routing sharpness starts near 4·16 = 64 on squared cosines in [0,1] (near-hard routing), the step-1 update is divided by (routing mass + 1.0) while step 2 uses +1e-4, and the ridge floor was lowered to 1e-4 by hand in H155; none has a derivation, and with `zero_init_output` the layer starts as identity so poor routing shows up only as a slow-learning branch.
3. **HOLA exact memory: `cache_capacity = 64`, `local_span = 256`, blend gate init −4 (crates/dre-kron-hola/src/layer.rs:39-45,157).** The exact long-range read keeps at most 64 positions per head and direction (also hard-asserted to ≤64 and ≤256 in the kernel, hola.rs:91-92, so config cannot raise it) and starts at σ(−4)≈2% weight; E07 says it is "a model-support cap, not resource eviction".
4. **Relay sidecar: 16 slots (hard-coded in 10+ places), last-hybrid write init Normal(0, 1e-3), write scale γ=0.1 (crates/dre-attention/src/relay.rs:34,106; crates/dre-ohc/src/relay_streams.rs:19; stage.rs:56).** Only block 18's relay write reaches the head as `relays_final`, and it starts about 20x smaller than the default Linear init (std ≈ 0.023 at width 640); the 16-slot bottleneck is "design choice E04/E16" with no measurement.
5. **Lngram address/gradient settings: routes 64 (paper: d/m = 160), memory_dim 8 (official code: 16), surrogate λ=1.0, τ=1.0, zero-initialised tables, smoothing taps zero (crates/dre-lngram/src/lib.rs:47-81).** The discretiser learns only through the hand-scaled counterfactual surrogate (E20) and gets exactly zero gradient until the zero tables move, so the three `N` blocks may be near-inert for a long time without any visible failure.

Runner-up (not in the five): `write_scale_init` γ=0.1 justified by CaiT's "depth ≤ 18" while A5 has 20 blocks (crates/dre-ohc/src/stage.rs:56), and the hand-rescaled epsilons above.
