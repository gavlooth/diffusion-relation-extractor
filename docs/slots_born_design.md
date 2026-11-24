# Slots born during the diffusion (design B) — proposed, not built, not reviewed

Branch `slots-born` from run-hardening 3ad8346, 2026-11-24. Owner: slots come into existence during the diffusion calls, driven by how strongly the document still calls for another fact; no fixed list, no stop law, no canvas. Basis: agent://SlotsCloseAstraReview (design B and its two calculated findings accepted by Main; none of its thresholds adopted). Contract: `docs/references/soft_diffusion.md` (S1, S2, D1–D10).

## 1. Forward corruption and reverse transition

A clean document is a text and a trusted set of F facts. Noise level t ∈ [0,1] (S2: continuous t, uniform in training).

**Forward.** Each fact i draws τ_i ~ U(0,1) and exists at level t iff t ≤ τ_i, so it survives with probability 1 − t (S2's masking probability t, applied to the whole slot) and deletion is nested in t. A surviving fact's fields are masked independently with probability t/τ_i: fully hidden at the level it appears, clean at t = 0. Slots are ordered by τ descending (the order the reverse creates them). The state s_t holds the surviving slots, n_t = |{i : τ_i ≥ t}|; the missing count is m_t = F − n_t.

**Reverse, one call from t to t′ = t − 1/C** (uniform one-way clock; C is the cost ceiling in calls, derived from the time allowed per document divided by the measured time per call, reported when reached).
1. First pass (S1, detached at training): the network reads the document and the kept slots and gives the soft mask, the content marginals and the creation law q_θ(m | s_t) = NegBin(μ_θ(s_t), φ_θ(s_t)) of the number m of facts still missing: a generous MLP on the pooled document and slot encodings feeding a normalised law with unbounded support (no maximum count).
2. **Creation.** If the expected number missing μ_θ = E_q[m] is under one half (its rounded value is zero), nothing is created. Otherwise b | m ~ Bin(m, β) with the schedule share β = (t − t′)/t, so q(b | s_t) = NegBin(βμ_θ, φ_θ) in closed form; b is drawn (the exact reverse of the nested deletion).
3. The b newborn slots are appended after the kept slots with every field hidden and birth level t.
4. Second pass and circuit on all kept and newborn slots: the exact chain joint P(x | s_t, b) over every slot's five fields; EMPTY is an ordinary relation value with null endpoints. One joint draw; each hidden field of a slot with birth level τ is revealed with probability (t − t′)/t, ranked by confidence with S2 Algorithm 3's dependence deferral over the whole document. Learned re-masking may hide revealed fields while t′ > 0 (D2, D5).
5. **Removal.** The readout lists a fact only if its probability exceeds F*/2, where F* is the expected F1 of the expected-F1-maximising list at this call. For calibrated probabilities, the F1-optimal threshold is half the optimal F1 (Lipton, Elkan and Narayanaswamy, *Optimal Thresholding of Classifiers to Maximize F1*, ECML-PKDD 2014); the project's expected-F1 readout already computes F*. A slot whose circuit probability of holding any fact, P(X_i ≠ EMPTY), is below F*/2 can never put a fact on that list, so it is dropped from later calls: not refined, not counted as a kept slot. Its fact, if still missing, raises μ and can be born again, so nothing is absorbing (D2). Newborns are rarely dropped at once, because they are born for a missing fact and their P(≠ EMPTY) is the law's, not their unsettled content's.
6. **Document stop.** Creation is not due (μ_θ < 1/2), and no kept slot changed its most likely values at this call: the level goes to zero, every remaining field takes its value in the call's joint, and the list is read out. Otherwise the next call runs at t′.

q(b | s) · P(x | s, b) sums to one, so each call is an exact, normalised probability.

**Termination.** The clock only moves one way and each call lowers t by 1/C, so a document ends after at most C calls; the stop rule only ends it earlier. Re-masking and drop-then-recreate cycles happen inside that limit; at t′ = 0 everything is revealed. The 2,531-call run had no such clock: re-masking reopened blocks without a level that only moves one way. Calls on low-pressure documents: once μ < 1/2 and the kept slots stop changing, the document ends at that call. A slot that cannot reach the list stops costing calls when it is dropped. Toy (e) and (f) count calls and slot-calls against the number of facts.

**Three mechanisms for the closing side, one kept.** (i) This formula from the missing-count law (kept). (ii) A diffused count of slots to open: a document-level count field, denoised. It carries the same information as μ, at the cost of one more variable and loss. (iii) A separate stop MLP: it says when to stop but not how many to create, so a creation rule is still needed beside it. It is also a second decision outside the circuit's transition (D8). Toy (f) compares them by facts lost and calls spent.

**Training (one document, one sampled t, adjacent t′ ~ U(0,t)).** State s_t from the forward process, plus hidden slots for the facts with t′ ≤ τ_i < t (the newborns the reverse step would add); S1's two passes.
- Loss = w(t)·[ −log P(clean fields of every present and newborn slot | s_t) + 1[trusted list] · (−log q_θ(m_t | s_t)) ], with w(t) = 1/max(t, 10⁻²) (S2 Eq. (7), Table 5). The missing count is part of the clean document given s_t, so it takes the same weight.
- Exposure (D6): self-conditioned states with spare or duplicate slots. Slots are matched one-to-one to facts (today's matching); an unmatched slot's target is EMPTY, and m counts the facts with no matched slot. Replacement then means "spare slot to EMPTY plus a birth", never "spare slot counted as coverage".

**Supervision of "none missing".** Only documents with a trusted list carry the creation loss: Re-DocRED by project convention, and the strict audits of REDFM/SREDFM as reference lists, with their evaluation halves kept out of fitting. Ordinary partly labelled documents train content and checked negatives only, with no creation loss in either direction (the review: "no labelled facts remain" is false on 111 of 115 audited documents). No labelling rate, so no D4 owner sentence is needed. What is lost: creation is learned mostly from Re-DocRED and may transfer poorly to the partly labelled sources (toy (c) sizes this).

## 2. Exact per call, trajectories across calls

Exact at each call: q(b | s), the circuit's joint, every conditional and leave-one-out on the realised slots, and the training loss. Needs trajectories: the law of the final list across adaptive calls, fact frequencies over trajectories (as today), and expected F1.

## 3. Newborn state, identity, placement

A newborn has all five fields hidden (E_MASK input, λ = 0), birth level t, and a stable logical ID = creation rank. Chain order = creation order. Within one birth batch the facts are unknown, so there is no source order among them. Training orders slots by τ (the same order), so adjacency in the chain no longer means adjacent in source order. Duplicate avoidance rests on slots reading each other (D7) and on the creation law reading contents (toy (d)). The slot position input (`source_query_position`, triplet_head.rs:248) reads creation rank; its 8064 weights do not carry meaning for this.

## 4. D1–D10

- **D1** Only annotation slots are created or changed; text and token ids are fixed.
- **D2** Every unsupplied field, EMPTY included, stays revisable until t′ = 0; supplied fields are fixed. The 2026-11-20 completed-block exception is withdrawn (no blocks).
- **D3** The soft state is the input with the full distribution (the top-3 cut is removed, §6), and conditions the circuit as soft evidence; "no slot" is different from a hidden field.
- **D4** The forward process deletes whole slots besides masking fields; training denoises corrupted states (two passes) with the creation term derived from the corruption.
- **D5** Start with zero slots at t = 1; births, reveals and removals on a one-way clock; a call with zero births does not stop the document; it stops only by the rule in §1 step 6 or at t = 0.
- **D6** The same newborn state, order, IDs and supplied-field handling in training and extraction; exposure to spare and duplicate slots is measured.
- **D7** Every existing slot reads the others; the document is read even with no slots.
- **D8** Births come from the normalised law inside the transition; facts and EMPTY come from the circuit. No separate scorer.
- **D9** First and last call are paired on the same documents. A target fact that never got a slot counts as missed. Coverage per birth is reported separately from content likelihood.
- **D10** Calls, births per call, recomputation, alignment, memory and tail latency are reported at matched budgets.

## 5. Deleted, and what of 8064 is kept

**Deleted** (file:line at 3ad8346, mostly from the review's table):
- fixed list: `query_count` (triplet_head.rs:57) and full-capacity alignment and reach (production_triplet.rs:361–371, 388–408);
- stop node, END and stop gates: `ChainCircuit.stop`, `stop_initial`, `HeadOutputs.stop_log_gates`, the s₀ gate (chain_circuit.rs:53–54, 120–125, 416–435, 640–657), `end_blocked`, `end_suffix`, `stopped_by`, `continues_through` and their readers (field_state.rs, reverse.rs, extract.rs, production_triplet.rs), the forward/backward stop terms (chain_kernels.rs:172–211, 516–527, 561–593), the count law and P(EMPTY) = P(count ≤ i) (chain_queries.rs:292–299, 358–371), `mean_facts`;
- canvas and blocks: `CanvasEnd`, `BLOCK_POSITIONS`, `stop_bound`, implied suffix, block scheduling and growth (plan.rs:40–89; reverse.rs:16–35, 131–200, 235–247; extract.rs:543–589; production_triplet.rs:435–456), `block_steps`, `TRIPLET_STEPS`;
- dense readout and END-at-L targets (extract.rs:250, 324, 534–541; field_state.rs:348–379; production_triplet.rs:295–315, 411–435, 466–494);
- `SOFT_MASK_TOP_K` and `top_mass`;
- the stopping-time count readers (src/bin/count_score.rs, src/eval/count_score.rs, src/extract/count_score.rs);
- the subsequence alignment with gap exclusion where a trusted list now places facts by τ order.

**Kept from 8064:** encoder, relation and pointer heads, byte distributions, chain ρ and W with the leaf projections, transition gate head, graph mixer, soft-mask scalars, κ. **Dropped:** s(z), s₀ and the gate head's stop outputs, and pending circuit momentum for stop flows (not applied to the new objective). **New:** the creation MLP, from a fresh initialisation. The model is read before update one.

## 6. Constants: verdicts (REMOVE / PART OF THE DIFFUSION / LEARNED / KEEP FIXED)

| Constant (where) | Verdict and reason |
|---|---|
| 256/512 slots per document (`query_count`, triplet_head.rs:57) | REMOVE. Slots are created by fact pressure. Only a memory safety ceiling remains, derived from device memory and reported when hit; it is never a model quantity. |
| 32 positions per block, 40 blocks (`BLOCK_POSITIONS`, plan.rs:43) | REMOVE. Nothing replaces them. |
| 12 diffusion calls (`TRIPLET_STEPS`, triplet_head.rs:23); 8 calls per block (`block_steps`, config.rs:162) | PART OF THE DIFFUSION. A document stops when creation is not due and its kept slots stopped changing (§1 step 6). The cost ceiling C remains. |
| top 3 values in the soft mask (`SOFT_MASK_TOP_K`, triplet_head.rs:26) | PART OF THE DIFFUSION: the full distribution. **Contract defect:** the live path uses it. Training's first pass: production_triplet.rs:504 → `TripletStep::soft_mask` (triplet_head.rs:463) → `top_mass` (triplet_head.rs:358–363). Extraction: field_state.rs:408 and 412. Read at triplet_head.rs:228. soft_diffusion.md:41 requires the full legal support. |
| how many slots to create per call | LEARNED: q_θ(m \| s) in the circuit's transition, §1. |
| soft-evidence strength κ (triplet_head.rs:75, 116) | LEARNED already: one value per field type (relation, endpoint). |
| 1,024 chain states (triplet_head.rs:36) | KEEP FIXED: S2 A.1. |
| width 512 (triplet_head.rs:31, graph and span prior 512) | KEEP FIXED: the 8064 architecture, whose weights are kept. |
| soft-mask probability 0.8 (config.rs:182) | KEEP FIXED: S1 App. C.3. |
| 512 tokens per document (config.rs:179) | KEEP FIXED: encoder capacity; 413,905 of 11.9M documents are longer (plan §A3). |
| 5 fields per slot (`CHAIN_FIELDS`) | KEEP FIXED: the task's fact (relation and two spans). |
| gate groups 32 (triplet_head.rs:38) | KEEP FIXED: S2 Table 5. |
| heads 8, head dim 64, local attention radius 24 | KEEP FIXED: 8064 architecture. |
| inverse-mask floor 10⁻² (production_triplet.rs:44); Eq. (9) steps, accumulation, momentum 0.9, gate lr 10⁻³ (config.rs:24–36) | KEEP FIXED: S2 Table 5 and Anemone. |
| network lr 2·10⁻⁴, warm-up 100, final fraction 0.1, weight decay 0.05, β, ε, clip 1.0; soft-mask lr 10⁻² (config.rs:93–104) | KEEP FIXED: lr from S2 Table 5; the rest inherited and recorded as such (plan §A3). |
| initial soft-mask scalars (triplet_head.rs:55) | KEEP FIXED as starting values: S1 App. B.2's rule; learned after. |
| decoding temperature 0.1, readout trajectories 4, dependence threshold 0.05 (config.rs:155–168) | KEEP FIXED until set from a checkpoint by their stated rules (AGENTS.md placeholders; τ is S2 Algorithm 3's). |
| span prior width 28 (config.rs:187) | KEEP FIXED pending the owner's rule (plan §A3). |
| source mix 0.35/0.20/0.20/0.15/0.10 (production_data.rs:28) | KEEP FIXED. No derivation is recorded; it decides how much trusted-list supervision creation gets, so it is flagged for a stated rule. |
| distance buckets 14, same-entity features | KEEP FIXED: feature definitions of the kept linker. |
| constraint solver limits 10 / 65,536 (config.rs:147–149); memory reserve, skips per step 3; chunk sizes | KEEP FIXED: cost or safety ceilings, or batching; not model quantities; reported when hit. |
| `mean_facts` (triplet_head.rs:43) | REMOVE with the stop. |
| new: cost ceiling C; memory ceiling | Derived from the time and memory budgets; reported when hit. |
| new: one half in "expected number missing under one half"; F*/2 removal cut | Derived: the first is rounding the expected count to zero; the second is the F1-optimal threshold (Lipton et al. 2014) for the expected-F1 readout. |
