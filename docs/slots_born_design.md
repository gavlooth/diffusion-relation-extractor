# Slots born during diffusion: design and implementation status

Branch `slots-born` from run-hardening 3ad8346, 2026-11-24.

- **Owner's request:** slots come into existence during the diffusion calls, driven by how strongly the document still calls for another fact. There is no fixed list, no stop law and no canvas.
- **Review:** this revision follows the review of 3f4bc42 (agent://SlotsCloseAstraReview). Main adopted its items 1–7; this note changes them where toy rounds 2 and 3 showed them wrong (`experiments/slots_born_toy/outcomes-round2.md`, written in "toy" below).
- **Contract:** `docs/references/soft_diffusion.md` (S1, S2, D1–D10).
For the code-level simplification inventory and marker legend, see [`docs/simplifications.md`](simplifications.md).

## CPU reference status (2026-11-24)

`experiments/tools/h070/cpu-check.mjs` runs the offline TypeScript reference and named Rust cases in the relation and extraction crates. The TypeScript checks cover the registered count law, transitions, pre-opening targets, a small exact joint, and legal empty output versus no output. The Rust cases exercise production functions. A missing or ignored named case is not a pass. Neither set measures learned quality.


### Rust circuit and CPU verification

The production circuit now has one slot-local relation law including EMPTY. There is no absorbing END, stop parameter/gate, prefix count, forced EMPTY suffix or stopping-time flow. A draw stores every existing slot; its count is the number of non-EMPTY tuples, not the length of a positive prefix.

At a slot’s relation state, a positive relation runs the four endpoint leaves and their shared gated transitions. EMPTY instead emits four deterministic inactive endpoints and retains that same relation state. The incoming shared transition of the next slot still runs, so an interior EMPTY neither ends the document nor resets its latent context. With all fields hidden and no virtual evidence, these two branches sum to one. Hard endpoint/mention evidence and the current call’s soft factors weight this joint; exact conditional queries divide by that same evidence partition, never an earlier posterior. Intrinsic Eq.(9) parameters and flows are only the initial law and shared transition. For Q>0 existing slots the expected transition count is Q−1 + 4 E[number of positive slots]; a zero-slot document has zero intrinsic edge flows.

The independent test oracle enumerates full fixed-length slot sequences in f64 and evaluates explicit normalized transition/emission matrix products, including facts after interior EMPTY. It does not call the production message-passing implementation. The current CPU acceptance cases are:

- `local_empty_normalization_evidence_and_marginals_match_independent_enumeration`: normalization, evidence and every field/value marginal, with and without soft evidence.
- `positive_fact_after_interior_empty_keeps_state_context_and_is_drawable`: exact evidence plus conditional draw support and a 2,048-draw histogram with a later positive fact.
- `empty_preserves_the_relation_latent_instead_of_resetting_context`: a two-state analytic case whose later-relation probability difference is 6.4·0.8⁶/11 across an intervening EMPTY.
- `neural_gradient_beyond_empty_matches_independent_enumeration` and `intrinsic_flows_and_reach_match_independent_f64_weight_derivatives`: neural gradients and intrinsic flows against independent f64 perturbations, including EMPTY followed by a positive target.
- `conditional_scores_leave_one_out_and_dependence_match_enumeration`: ordinary local EMPTY/null confidence, held-row leave-one-out and dependence.
- `generic_checked_negative_marginals_and_samples_match_enumeration` and `checked_negative_unions_and_fixed_slots_match_enumeration`: multi-row checked-negative programs and overlapping/duplicated exclusions.
- `likelihood_gradients_match_central_differences`: all retained neural/soft-evidence inputs, mixed document lengths, supplied constraints and flow-backward parity.
- `full_support_soft_mask_cube_cpu` and `soft_mask_remap_preserves_full_rows_and_hides_newborns`: full canonical-support feedback and physical row remapping without evidence on newborns or padding.
- Exact endpoint rows distinguish raw byte offsets within a token. The likelihood operation passes byte log probabilities and token byte sums separately: the numerator differentiates the allowed aliases at `1/γ`, subtracts the removed byte sum, and uses the token potential for its normalization term. A supplied field contributes no potential, byte or soft-evidence gradient; the retained intrinsic parameters remain the initial and transition laws. `raw_byte_likelihood_gradients_match_independent_f64_finite_differences` and `raw_byte_supplied_field_stops_byte_potential_and_soft_gradients` check these cases independently of the backward implementation.
- `raw_byte_joint_scores_and_probability_sums_match_independent_enumeration`, `raw_byte_canonical_conditioned_marginals_match_independent_enumeration` and `raw_byte_conditional_sampling_matches_independent_enumeration` compare byte events and draws against the same tiny enumerated law, including supplied pairs and checked negatives.

The first integrated CPU run passed 20 of 23 selected relation tests. After correcting inactive-token handling and rebuilding the gradient fixtures on fresh computation graphs, the three remaining cases passed in focused reruns. Exact byte probabilities, marginals, sampled support and gradients were checked against independent enumeration or finite differences. Four extraction tests and two trainer tests also passed. Three local checkpoint tests passed: native conversion preserved weights, moments, clock, cursor and gate-column orientation; intrinsic weights required normalized rows; the stored soft-mask fixture converted and reloaded strictly. These results do not test the remote 8064 files, establish learned count accuracy or measure first-to-last recall/F1.

## 1. Forward corruption and the extraction rule

A clean document is a text and a trusted set of F facts. The noise level t lies in [0,1] (S2: continuous t, uniform in training).

**Forward (H125 source-ordered prefix diffusion).**
- Sort the document's $F$ clean facts canonically by minimum alias source span coordinates `(subj_start, subj_end, obj_start, obj_end, label, subject_entity, object_entity)`.
- Draw $F$ i.i.d. uniforms $u_0, \dots, u_{F-1} \sim U(0,1)$, sort them descending $\tau_{(0)} \ge \dots \ge \tau_{(F-1)}$, and assign lifetime $\tau_{(i)}$ to source-ordered fact $i$. Fact $i$ exists at level $t$ iff $t \le \tau_{(i)}$, so the surviving set is always the exact source-ordered prefix of size $K_t \sim \text{Bin}(F, 1-t)$ (keeping the H108/H112 negative-binomial missing-count posterior exact).
- A surviving fact's fields are masked independently with probability $t/\tau_{(i)}$.
- The state $s_t$ holds the surviving slots. The missing count is $m_t = F - |s_t|$.

**The missing-count law q_θ(m | s_t)** (review item 7):
- It is a normalised categorical over m = 0, …, M − |s_t|, where M is the memory ceiling, so it can never ask for slots that do not fit.
- The total-count prior is a negative binomial with mean μ0 and dispersion k, ratio q = μ0/(k + μ0), from the document's source, language and byte length: log μ0 = source mean + language term + slope · (ln bytes − length mean) / length scale + calibration, k = exp(log dispersion). Since 2026-12-09 these terms are learned parameters (`count_prior_sources`, `count_prior_languages`, `count_prior_length`) in the count parameter group, starting at the H070 values (H062 fits; H063 for KLUE and WebRED), so a migrated bundle's prior is the frozen one until training moves it. A source or language outside the tables reads the mean of the known rows. The frozen-prior text is in the history section of `references/soft_diffusion.md`. H112 (H108's law) conditions it on the level as the toy's posterior does under its deletion process: with n surviving facts at level t (each fact survives to t with probability 1 − t), the missing count is m | n, t ~ NegBin(k + n, t·q). The baseline logit of each legal `m` is that posterior's log weight, with n the unrounded expected filled-slot count Σ_i P(X_i ≠ EMPTY) (a decoder plug-in, not conditioning on revealed facts). Add the learned residual from the document and current slots, then normalize over the remaining capacity. A zero residual recovers the restricted posterior; at t = 0 it holds m = 0 only. The level-blind baseline `log p_H062(C = n̂ + m)` is deleted (H112).
- Notation: n̂ is the rounded expected number of slots holding a fact, Σ_i P(X_i ≠ EMPTY) from the first pass; μ = E_q[m]; q(m ≥ j) are the tail sums.
- Toy: even the tightest negative binomial with the right mean loses 1.7–2.2 facts per document that an exact count law keeps.

**One call at level t.** Each step's decisions are made before any draw.
1. **First pass** (S1, detached in training). It gives the soft mask, the content marginals and q_θ. The content change U, the expected number of field values a second joint draw would change, Σ_f (1 − Σ_v p_f(v)²), is reported as a reading only; since H113 no rule reads it.
2. **Opening cut** (item 1). c\* is the number of j ≥ 1 with q(m ≥ j) > F\*/2, where F\* is the expected F1 of the list that maximises expected F1. F\*/2 is the F1-optimal threshold for calibrated probabilities (Lipton, Elkan and Narayanaswamy, ECML-PKDD 2014). Opening is due if c\* ≥ 1.
3. **Openings and the next level** (item 5):
   - Due, and μ > n̂ + 1: open n̂ + 1 slots and set t′ = t·(1 − (n̂ + 1)/μ). This is the level at which the law's expected births βμ, with β = (t − t′)/t the exact share under nested deletion, equal the number opened.
   - Due, and μ ≤ n̂ + 1 (the last opening): open c\* slots and set t′ = t/2.
   - Not due: open nothing; set t′ = t/2. The level feeds the count law and nothing else; it decides no stop.
   - **The last call (H167).** After an ordinary call that opened no slot, kept no field and accepted no revision (with c\* = 0, so the law asked for no further slot), the next call is the last. A trajectory also takes its last call at once when c\* = 0 and no eligible field is hidden. The last call opens no slot; every remaining eligible field takes its value in its joint draw, a fresh draw from the unchanged state (as S2 Algorithm 3 completes a block at its last step; the timing is this design's), and the list is read out.
   - At call C, stop as well, after opening c\* if due: that call is the last and opens the law's whole tail cut. C is a cost ceiling, chosen by measured gain against cost (D5, D10) and reported when hit. It sets no rate. At capacity the law holds m = 0 only, so c\* = 0 and the rule above decides; the exit is labelled capacity.
   - There is no other stop: the H097 futility rule and its patience constant, and the U < 1/2 rule, are deleted (H113), and so is H113's stop by stored reveal levels (H167). What that gives up: an escape while openings continue, and an uncertainty veto.
4. **Newborns** are appended after the kept slots, with every field hidden and a stable ID equal to the creation rank. No level is stored for a slot or a field; H113's lifetimes and reveal levels are recorded in the [reference history](references/soft_diffusion.md#history--stored-reveal-levels-persistent-dueness-and-the-schedule-stop-h113-superseded-by-h167-2026-12-09).
5. **Second pass and circuit** over all slots: the exact chain joint. EMPTY is an ordinary relation value with null endpoints. One joint draw is made:
   - every eligible hidden field is offered (H167): nothing waits for a level, and a deferred or re-masked field is offered again at the next call.
   - Every mark (an offered field with a drawn value) is scored by the keep network, which keeps it on an ordinary call when its logit is positive; several fields of a slot may be kept, or none, and the last call keeps every remaining eligible field (H165, 2026-12-08, an architectural deviation from S2 Algorithm 3's dependence threshold: [reference note](references/soft_diffusion.md#extra-adaptation--learned-keep-network-h165-owner-2026-12-08)). Held predictions are revised by the circuit-native revision of H163. The earlier H110 place competition is recorded in [the reference history](references/soft_diffusion.md#adaptations-adopted-on-slots-born-2026-11-27-lead-under-the-owners-autonomy-rule-h110-h112-h113).
6. **Closing** (item 3). A slot closes when its relation field is revealed as EMPTY. It keeps its ID and stays in the chain, so a later re-mask can reopen it (D2). No slot is closed while its relation field is hidden, and no slot is closed in the call that created it.

**Why the openings are rounded, not drawn.**
- Drawing the number of births from the law at each call, as the exact reverse would, samples the document's count from the law. A short draw at any call cannot be corrected later; the review's weak point 1 holds at every call, not only the last.
- Toy, E documents, with a law of H062-like spread centred on the truth: drawn births lose 5.7–6.0 of 27.6 facts; opening the expected share loses 0.0–1.8.
- The decoding temperature must not touch the count. The most likely value of a wide birth law is near zero, and documents starve: 10–25 facts lost.
- The cut at the last opening (item 1) matters less than the review expected: against drawing at that call it changes the facts lost by −0.05 to +0.16. Where it helps is low pressure. On documents with P(at least one fact) = 0.39, the earlier "expected missing under 1/2" gate lost 0.485 facts by stopping at once with an empty list; the cut loses 0.099.

**Termination and cost.**
- The level only decreases, and C bounds the calls. Once births cease, the last call comes after the first call that keeps nothing and revises nothing, or as soon as no eligible field is hidden (H167). The clock figures below were measured under H113's stop.
- Toy (the kept clock, F known): F = 0 takes 1 call; F = 1, 2; F = 3, 3; F = 28, 6; F = 202, 9. The uniform clock took 12 in every case, and round 1's rules 7.4 for F = 1.
- The ceiling was reached on 0.7% of documents with the reading law, and on none otherwise.
- Price: slots that find no fact stay as revealed EMPTY. That is 8–12 per E document when the law is unsure, and slot-calls 19–42% above the uniform clock's; slot-calls are 47% below when the count is known.

**Clocks compared, one kept** (toy rounds 2 and 3; each round's rule written before it ran):

| Clock | Facts lost (reading law) | Calls | Slot-calls | Weakness |
|---|---|---|---|---|
| Uniform, t′ = t − 1/C | 1.77 | 12 | 176 | C sets the rates and every document takes 12 calls |
| Halving | 1.00 | 6.5 | 165 | no last opening, so the cut never opens anything |
| Doubling to the end | 0.002 | 5.0 | 62 | 30% of facts are born at the call that ends the document (one joint draw); with duplicates, coverage is 0.85–0.90 |
| **Doubling, then halving (kept)** | **0.000** | 8.7 | 209 | spare EMPTY slots |

- With the prior-only law the kept clock loses 2.2 facts, against 8.2 for the uniform clock.
- No fact is born at the ending call, and coverage is 1.000 with duplicates.
- Its two factors, doubling and halving, are chosen, not derived. They were compared only with each other and with the uniform clock.
- Known and left as it is (H126, killed at its paired test): for n̂ + 1 < μ < 2(n̂ + 1) the doubling step sets t′ below t/2, towards 0 just above μ = n̂ + 1, and the next call's level-conditioned law then says nothing is missing, so openings cease. Opening the cut at t/2 there instead kept the openings going: over 16 snapshot-document cells the slots at the end went from 1,567 to 2,952 and extraction time from 407 s to 792 s. Labelled facts reaching a terminal slot went from 23 to 26, not beyond document noise (+1.17, interval [0, 2.67], 10 documents). Observed, not explained: of the 1,385 extra terminal slots, 41% held a span that is no annotated mention, 28% repeated a fact another slot of the same trajectory held, 20% were EMPTY, and 1.5% were the first slot of a labelled fact. The documents are partly labelled, so a span without annotation is not shown to be wrong. The test covers this one way of opening more slots on models trained under the doubling rule; it does not show that more slots could not help.

**The closing side.**
- Kept: (i), the formula from the missing-count law.
- Rejected: (ii), a diffused count of slots, carries the same information as (i) and adds a variable at no gain. (iii), a separate stop MLP, still needs a creation rule beside it, is a second decision outside the circuit (D8), and lost more facts in round 1.

**Training** (D6: the same rule as extraction; item 6).
- One document, t ~ U(0,1), and the state s_t from the forward process, plus exposure states with spare and duplicate slots. Then the first pass.
- The next level t′ and the number of newborns follow step 3's rule from the model's own law. Neither the true count nor t′ ~ U(0,t) sets them.
- For trusted complete lists, the missing-count target is the number of distinct reference facts not covered before the opening: a slot covers a fact its shown values agree with, one-to-one. It is not the fact count minus the number of slots. Duplicates, wrong facts and EMPTY slots do not count as covered facts.
- **Which fact a slot is taught (H120, 2026-11-29).** The forward draw decides, never the model's probabilities.
  - Forward row: slot i holds the fact with the i-th highest lifetime τ. The survivors come first; each newborn slot takes the next deleted fact in that order, under the fact's keyed alias. A slot is therefore taught the fact the forward process holds there at a lower level.
  - Own-trajectory row: a slot whose shown values agree with a labelled fact keeps one, by the count target's one-to-one rule (ties by the matching's slot order, each slot trying its facts from the highest lifetime), under an alias that agrees with what it shows. The fully hidden slots, newborns included, take the uncovered facts in descending lifetime order, which is a keyed uniform draw without replacement.
  - An own-trajectory slot whose shown values agree with no fact left for it (a wrong value, a shown EMPTY, a repeat) comes after the fully hidden slots on every record and takes the next uncovered fact in lifetime order if one is left. This agrees with the count target, which counts that fact as missing and asks for a new slot: the newborn slots take the missing facts first. With no fact left it is EMPTY on a complete record; on a partly labelled record it stays unknown and is marginalised over its legal values (H173).
  - Partly labelled rows (H173): the attached scoring frame of such a row has at least one real slot per labelled fact, up to `max_slots`. The slots it lacks after the call's births are appended as all-hidden slots for that frame only (the pre-opening state and the count law see the slots the model has), so every labelled fact of a row that fits is placed on every update. A partly labelled row with more labelled facts than `max_slots` gets `max_slots` slots, is placed as far as they reach and is reported (`partial_row_over_capacity`). Each update reports `partial_labelled_facts`, `partial_placed_facts`, `partial_appended_slots`, `partial_rows_over_capacity` and `partial_facts_beyond_capacity`.
  - Slots that can hold different facts: where the caller supplied values for single slots, a slot can hold only the facts that agree with them. The uncovered facts are then placed one-to-one. In lifetime order a fact takes the first empty slot, in the slot order above, that can hold it; when no empty slot can, facts placed before it move to other slots that can hold them if that gives it a slot, and a keeping slot only exchanges its fact for another it agrees with. A fact that has a slot never loses one, so as many facts are placed as the slots can hold and a later fact never puts out an earlier one. Training supplies no values and extraction's mention pairs are the same for every slot of a document, so on those rows every free slot can hold every fact, each fact takes the first empty slot and nothing moves.
  - Necessary adaptation: a document's facts are a set with no fixed positions and slots are created during decoding, so the forward process's own order pairs facts with slots. One placement and one alias per placed fact are scored under the exact joint.
  - Deleted from the objective: the one-to-one cost matching under the model's detached marginals. With fewer free slots than uncovered facts it kept the facts the model already found likely (81.0% of labelled fact occurrences got a slot over updates 8986–9157, and the first slot of the 46-fact validation document was given a P131 fact at all 17 saved validations). Ledger: `experiments/ledger/H120-forward-draw-places-facts.json`.
  - The D9 report follows: its fixed-target and re-matched numbers place the gold facts on a decoding frame by the own-trajectory rule, under a key of the document alone, and the number at the cost matching's slots stays beside them as `cost_matched_gold_log_p` (`docs/references/soft_diffusion.md`, D9, addition of 2026-11-29).
- On trusted records, opened slots left without a fact may be trained as EMPTY because the list is complete; references left without a slot remain missing and are represented in the count target.
- Partly labelled records use the same model-chosen opening rule as extraction. Supervise known positives and checked negatives only; marginalize slots that do not match known annotations. Do not assign EMPTY or a zero-missing target just because no labelled facts remain.
- Let `C` be the existing supervised document event and `B` its restriction to still-hidden fields of surviving forward-corrupted facts. On an own-trajectory row `B` is the unconstrained event. Score `−log P(C) − (w(t)−1) log P(B)`, with both probabilities conditioned on the same input state and newborn slots. By the chain rule this is `−w(t) log P(B) − log P(C | B)`: opened slots and the remaining constraints are not independent field losses. The inverse-time weight `w(t) = 1/max(t, 10⁻²)` applies only to `B` (S2 Eq. (7), Table 5). Add the trusted count NLL once and keep the per-document denominator; neither the count nor own-trajectory targets inherit the inverse-time weight.
- Only documents with a trusted complete list carry the count term: Re-DocRED by project convention, and the strict audits of REDFM/SREDFM, with their evaluation halves kept out of fitting.
- No labelling rate is used, so no D4 owner sentence is needed.
- **Open D6 gap:** target-free hidden slots on partly labelled documents are not yet trained. They could be summed out by the circuit, but the toy cannot test whether creation needs them.
- Toy: E's law on partly labelled documents loses 0.6–1.2 facts against 3.2–4.2 for their own prior-only law, and makes 2.5–2.7 times the spare slots. This simulated result does not establish how the corrected partial-label rule will train.

**Open, not redesigned now:**
- temperature 0.1 for content;
- F\* estimated from four trajectories in steps of 0.25;
- the review's 60–110 s per update, an inference from H054's phases, not a measurement.

## 2. What is exact

**Exact:**
- in training: the forward state, the count term, and the loss;
- at each call: the circuit's joint over the slots present, with every conditional and leave-one-out.

**Not exact:** extraction is a decoder of the forward process, not a sampler of it. The rounded openings, the cut, closing and the stop are decisions taken from normalised laws, not reverse steps. The law of the final list is therefore not the model's normalised law of documents, and expected F1 and fact frequencies come from trajectories (as today). The plain reverse remains exact (toy: final count equal to the prior within 2.6e-13 on the halving grid; Monte Carlo agreement for the doubling clock) and is kept as the reference sampler.

## 3. Newborn state, identity, placement

**State and identity.** A newborn has all five fields hidden (E_MASK input, λ = 0), a birth level t, and a stable ID equal to its creation rank. Chain order is creation order.

**Order inside one batch.** The order inside a batch is the forward draw's:
- on forward rows in training, slots hold their facts in descending τ order, newborn slots included (H120), which is random with respect to content, so the model meets any order;
- on own-trajectory rows a slot whose shown values agree with a labelled fact keeps one whatever its τ, and only the other slots take the uncovered facts in descending τ order (corrected 2026-11-29: the line above said this of every training row);
- source order inside a batch was rejected because training cannot reproduce extraction's batch boundaries for slots already present.

**Duplicates.** Avoiding duplicates rests on slots reading each other (D7) and on the count law reading contents. Toy: with 30% duplicate newborns, the kept clock re-creates the lost facts, and coverage is 1.000.

**Position input.** `source_query_position` (triplet_head.rs:248) reads the creation rank. Its 8064 weights carry no meaning for this.

## 4. D1–D10

- **D1** Only annotation slots are created or changed; the text and token ids are fixed.
- **D2**
  - Every unsupplied field, EMPTY included, stays revisable until the stop, and supplied fields are fixed.
  - A closed slot stays in the chain and can be re-masked.
  - The 2026-11-20 completed-block exception is withdrawn (there are no blocks).
- **D3** The soft state is the input, with the full distribution (the top-3 cut is removed, §6), and it conditions the circuit as soft evidence. "No slot" is different from a hidden field.
- **D4** The forward process deletes whole slots as well as masking fields. Training denoises corrupted states (two passes), with the count term derived from the corruption. The fact a slot denoises toward is the forward draw's, not a choice of the model being trained (H120).
- **D5**
  - Start with zero slots at t = 1. Openings, reveals and closings run on a level that only decreases.
  - A document stops only by §1 step 3.
  - The number of calls adapts per document under a ceiling C, which is chosen by measured gain against cost.
- **D6** Training and extraction share the same opening rule, newborn state, IDs and supplied-field handling; training teaches slots in creation order, the order in which extraction appends them (H120). Exposure to spare and duplicate slots is measured. Open gap: partly labelled documents show no surplus slots (§1).
- **D7** Every slot reads the others, and the document is read even with no slots.
- **D8** Openings are decisions from the normalised count law inside the transition. Facts and EMPTY come from the circuit, with no separate scorer.
- **D9** The first and last calls are paired on the same documents. A target fact that never got a slot counts as missed. Coverage per opened slot is reported separately from content likelihood. Since H120 the gold facts are placed on a frame by training's own-trajectory placement; the cost-matched number of earlier reports stays beside it.
- **D10** Calls, openings per call, slot-calls, spare slots, recomputation, alignment, memory and tail latency are reported at matched ceilings.

**Extraction request and result (H070).** Raw callers must pass the document's source and language with `ExtractionRequest`; ingested callers obtain them from the record. Both use the original text's byte length and explicit memory, call and time limits. None of these limits supplies a target fact count.

Retain each document's first and terminal completed legal outputs without an opt-in flag or a separate full-capacity diagnostic pass. A natural stop with no births gives a valid empty output serving as both. A deadline before the first legal output gives `NoReadout`, not count zero. If an output was completed before the deadline, keep the last such output and report why extraction ended and how long it took. Do not use the old prefix-stop score to evaluate slot creation.

With no slot left, the count law holds only zero missing; that is the ceiling, not a model decision. Each pre-opening trace records `capacity_reached` and the level-conditioned prior's mass beyond the remaining slots, P(m > remaining | n, t) (`CountPrior::missing_mass_beyond`, traced as `prior_mass_beyond_capacity`), and each call counts such trajectories (`capacity_reached`). A trajectory that met the ceiling while that prior mass was positive ends as `capacity`, whichever rule stopped it afterwards; a document ends as `capacity` if any trajectory did, else `call_cap` if any did, else `natural_stop` (a timeout is `deadline`). Training counts its states the same way.

Report rows: an empty answer on a document with nothing to find has F1 1, both per document and in the per-call and first/terminal rows. Per-call rows (`per_step`) hold observed calls only and state beside each row how many documents had no legal readout (`documents_without_readout`) and how many references those miss (`missed_without_readout`). Each readout row names the call of trajectory zero whose state gave its gold log P (`gold_call`). A trusted count is the number of distinct trusted facts.

Growth-free pair, reported beside first/terminal (`paired_settled_terminal`), never instead of it. Slots start at zero, so the first call holds at most n̂ + 1 slots and the first/terminal pair mixes slot growth with refinement. The extractor also keeps the readout at the first call of trajectory zero's last run of calls without births (`Extraction::settled_readout`); the gold facts are placed at that call and scored there and at the terminal call (`settled_calls`). The pair carries the same metrics, intervals and differences as first/terminal. A document whose trajectory zero still opened slots at its last call has no growth-free call and is left out of this pair and counted (`documents_left_out`); a document without a legal readout stays in as a failure.

Growth cost (`growth` in the report): each trusted document's calls beside its trusted count (`calls_by_trusted_count`), the mean calls per document, and over every trajectory the calls that opened slots and the share of them that opened exactly one (`single_opening_share`). A high share means n̂ stayed near zero and slots grew one per call instead of doubling.

## 5. Deleted, and what of 8064 is kept

**Deleted** (file:line at 3ad8346, mostly from the review's table):
- fixed list: `query_count` (triplet_head.rs:57) and full-capacity alignment and reach (production_triplet.rs:361–371, 388–408);
- stop node, END and stop gates: `ChainCircuit.stop`, `stop_initial`, `HeadOutputs.stop_log_gates`, the s₀ gate (chain_circuit.rs:53–54, 120–125, 416–435, 640–657), `end_blocked`, `end_suffix`, `stopped_by`, `continues_through` and their readers (field_state.rs, reverse.rs, extract.rs, production_triplet.rs), the forward/backward stop terms (chain_kernels.rs:172–211, 516–527, 561–593), the count law and P(EMPTY) = P(count ≤ i) (chain_queries.rs:292–299, 358–371), `mean_facts`;
- canvas and blocks: `CanvasEnd`, `BLOCK_POSITIONS`, `stop_bound`, implied suffix, block scheduling and growth (plan.rs:40–89; reverse.rs:16–35, 131–200, 235–247; extract.rs:543–589; production_triplet.rs:435–456), `block_steps`, `TRIPLET_STEPS`;
- dense readout and END-at-L targets (extract.rs:250, 324, 534–541; field_state.rs:348–379; production_triplet.rs:295–315, 411–435, 466–494);
- `SOFT_MASK_TOP_K` and `top_mass`;
- the stopping-time count readers (src/bin/count_score.rs, src/eval/count_score.rs, src/extract/count_score.rs);
- the subsequence alignment with gap exclusion, where a trusted list's newborns were then placed by one-to-one matching;
- that one-to-one cost matching in the objective, with its marginals cache (H120, 2026-11-29: `matched_aliases` and `PlacementMarginals` in production_triplet.rs at fcf9f53e). The forward draw places facts (§1 "Training"); the D9 report places by the same rule and keeps the matching only for `cost_matched_gold_log_p` (production_gold_likelihood.rs).

**Kept from 8064:** the encoder, relation and pointer heads, byte distributions, chain ρ and W with the leaf projections, the transition gate head, the graph mixer, the soft-mask scalars and κ.

**Dropped:** s(z), s₀ and the gate head's stop outputs, and the pending circuit momentum for stop flows (not applied to the new objective).

**New:** the count law: H062's fitted law in closed form, plus the MLP residual initialised at zero. The model is read before update one. The residual reads the mean document encoding, the mean slot state, ln(1 + n̂) and ln(1 + m); the memory ceiling M bounds the support of m and is never an input.

## 6. Constants: verdicts (REMOVE / PART OF THE DIFFUSION / LEARNED / KEEP FIXED)

| Constant (where) | Verdict and reason |
|---|---|
| 256/512 slots per document (`query_count`, triplet_head.rs:57) | REMOVE. Slots are created by fact pressure. Only a memory safety ceiling remains, derived from device memory and reported when hit; it is never a model quantity. |
| 32 positions per block, 40 blocks (`BLOCK_POSITIONS`, plan.rs:43) | REMOVE. Nothing replaces them. |
| 12 diffusion calls (`TRIPLET_STEPS`, triplet_head.rs:23); 8 calls per block (`block_steps`, config.rs:162) | PART OF THE DIFFUSION. The calls adapt per document (§1 step 3): 1 call for F = 0, 2 for F = 1, 9 for F = 202 in the toy. The cost ceiling C remains, and sets no rate. |
| top 3 values in the soft mask (`SOFT_MASK_TOP_K`, triplet_head.rs:26) | PART OF THE DIFFUSION: the full distribution. **Contract defect:** the live path uses it. Training's first pass: production_triplet.rs:504 → `TripletStep::soft_mask` (triplet_head.rs:463) → `top_mass` (triplet_head.rs:358–363). Extraction: field_state.rs:408 and 412. Read at triplet_head.rs:228. soft_diffusion.md:41 requires the full legal support. |
| how many slots to open per call | LEARNED through q_θ(m \| s) (§1); the opening rule (n̂ + 1 while μ > n̂ + 1, then the cut) is a decision from that law. |
| soft-evidence strength κ (triplet_head.rs:75, 116) | LEARNED already: one value per field type (relation, endpoint). |
| 1,024 chain states (triplet_head.rs:36) | KEEP FIXED: S2 A.1. |
| width 512 (triplet_head.rs:31, graph and span prior 512) | KEEP FIXED: the 8064 architecture, whose weights are kept. |
| soft-mask probability 0.8 (config.rs:182) | KEEP FIXED: S1 App. C.3. |
| 512 tokens per document (config.rs:179) | KEEP FIXED: encoder capacity; 413,905 of 11.9M documents are longer (plan §A3). |
| 5 fields per slot (`CHAIN_FIELDS`) | KEEP FIXED: the task's fact (relation and two spans). |
| gate groups 32 (triplet_head.rs:38) | KEEP FIXED: S2 Table 5. |
| heads 8, head dim 64, local attention radius 24 | KEEP FIXED: 8064 architecture. |
| inverse-mask floor 10⁻² (production_triplet.rs:44); Eq. (9) steps, accumulation, momentum 0.9, gate lr 10⁻³ (config.rs:24–36) | KEEP FIXED: S2 Table 5 and Anemone. |
| network lr 2·10⁻⁴, warm-up 100 in `OptimizerConfig`'s default and 500 in `ProductionOptions` (the value a fresh production run writes into its config, unless the options file sets it), final fraction 0.1, weight decay 0.05, β, ε, clip 1.0; soft-mask lr 10⁻² (config.rs:93–104) | KEEP FIXED: lr from S2 Table 5; the rest inherited and recorded as such (plan §A3). |
| initial soft-mask scalars (triplet_head.rs:55) | KEEP FIXED as starting values: S1 App. B.2's rule; learned after. |
| decoding temperature 0.1, readout trajectories 4, dependence threshold 0.05 (config.rs:155–168) | The temperature was retired with H162 and the dependence threshold on 2026-12-08 with H165: a learned keep network decides which offered fields a call keeps. Readout trajectories 4: KEEP FIXED until set from a checkpoint by its stated rule. |
| span prior width 28 (config.rs:187) | KEEP FIXED pending the owner's rule (plan §A3). |
| source mix 0.35/0.20/0.20/0.15/0.10 (production_data.rs:28) | KEEP FIXED. No derivation is recorded; it decides how much trusted-list supervision creation gets, so it is flagged for a stated rule. |
| distance buckets 14, same-entity features | KEEP FIXED: feature definitions of the kept linker. |
| constraint solver limits 10 / 65,536 (config.rs:147–149); memory reserve, skips per step 3; chunk sizes | KEEP FIXED: cost or safety ceilings, or batching; not model quantities; reported when hit. |
| `mean_facts` (triplet_head.rs:43) | REMOVE with the stop. |
| new: cost ceiling C; memory ceiling M | Chosen by measured gain against cost (C) and from device memory (M); reported when hit. M bounds the count law's support. |
| new: F\*/2 opening cut | Derived for listing: the F1-optimal threshold (Lipton et al. 2014) for the expected-F1 readout. Used for opening, it assumes the count law knows as much about a newborn as the circuit will; where the circuit knows more, opening lower would pay. Left open. |
| new: doubling (open n̂ + 1) and halving (t′ = t/2) | CHOSEN, not derived. They were compared with the uniform clock and with each other (§1). |
| one half in "U < 1/2"; FUTILITY_PATIENCE = 2 (H097) | REMOVED with their rules (H113); H113's stop by stored reveal levels was replaced by the stop after a call that adds nothing (H167, §1 step 3). The 0.05 dependence threshold stayed a placeholder until the keep network replaced it (H165, 2026-12-08). |

## 7. Native input partition and operational admission (2026-11-24)

`data/h070-trusted-facts.json` (SHA-256
`bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1`)
lists explicit record hashes and distinct native `(subject entity, object entity, label)` inventories.
`ProductionExample.trusted_facts` is optional: `None` is unknown, not zero; `Some([])` is trusted zero.
A source name or `annotation_quality=known_count` never grants trust. Unlisted FM records,
KLUE and WebRED retain partial supervision. The broader 1,350 FullLabelling teachers are not strict
individual audits and are not imported.

Preparation: `bun experiments/tools/h070/prepare-inventory.ts H056_MANIFEST FULL_DIR REDOCRED_TRAIN REDOCRED_VALIDATION OUTPUT`.
Actual inputs: `/home/heefoo/dre-scratch/full-labelling/{pool-records.jsonl,pool-tasks/tasks.json,checked/items.jsonl,checked/adjudication/verdicts.jsonl}`,
the H056 strict manifest (SHA-256 `3906412eb512514571773d0596d478993ea954071ffdb039626e5b6bf6b0899d`),
`/home/heefoo/dre-scratch/H046-label-repair/inputs/redocred-train.jsonl`
and `/home/heefoo/dre-scratch/inputs/redocred-en-validation.jsonl`. Every input byte hash is recorded.
The 3,728 rows partition into 3,116 training (3,001 Re-DocRED + 115 H056 fit-half audits)
and 612 scoring (497 Re-DocRED validation + 115 H056 evaluation-half audits). These inventory sizes
are not native216's count denominator: reports must show the actual cohort intersection.

Audits join `(source, language, id)` to one original pool line and verify the exact H056 line hash,
never row order or JS reserialization. Original audited bytes are retained; Rust validates their raw
hash and computes its own canonical `Record` hash. SREDFM/5145691's original hash is
`418a4ffb79495cebf6a0444bf17b6dacba4ee8dd9f7df3775d0692b55df7aefe`;
JS float respelling yields `972280ad7b84d42e78494f7f2c22e0e6130251620110b3765161b1b3aabad1bb`.
Preparation rejects ambiguous/unmatched audit identities, duplicate hashes, strict-reference count
disagreements and fit/scoring text overlap.

**Prospective common-input requirement, not execution admission:** old training shards contain
H056 evaluation records. Both continuation arms must start at the exact saved raw cursor/RNG and
exclude the same scoring-text hashes, including aliases, outside the model before emitting examples.
The new loader includes pending buffered inputs and records excluded canonical hashes and exposures.
The unchanged control model/trainer must consume that same external filtered stream; otherwise
comparability fails admission. This supersedes parity with the unfiltered post-8064 stream; it does
not erase earlier training exposure or establish historical unseen texts. Prior overlap contrary to
registered exclusions, unavailable common control input, or an unreviewed partition discrepancy
prevents execution. Independent review of this prospective partition is required before any run.
No evaluation substitutions are allowed.

`ProductionOptions.max_slots` is mandatory before model construction: an operational document
ceiling, not the physical `max_padded_slots` batch budget, gold count or materialized slot count.
Absent is an error; explicit zero is distinct from absence and natural zero births. `max_calls` is
also supplied explicitly as an operational safety cap, never a diffusion rate or default schedule.
An explicitly chosen 320 is permitted for a run; it is not a built-in H070 default. Actual memory-byte protection stays.
A forward state with more surviving facts than `max_slots` keeps the first `max_slots` survivors in
lifetime order; the other survivors are missing facts beyond the remaining slots, as on a full
own-trajectory row (until 2026-12-04 such a state stopped training as an input error). A pre-birth
count target beyond the remaining slots is never clipped, retried or zeroed: training skips that
count term and counts the document under `missing_beyond_capacity`, as it does for every forward
state that overflowed, trusted or partly labelled; evaluation keeps the state as a row without RPS
and counts it under `missing_beyond_capacity_states`. These counts are reported for H070
admission; they do not end a run.

Mechanism identities: config and manifest carry the `slot_born_*` state, forward, reverse,
completion and report policies; manifests also record `source_query_formula` and the run's
actual `max_slots` and `max_calls` (from the conversion options or the training state), not a
fixed slot rule or call count. A bundle converted before these identities (2026-11-24) carries
the retired strings and the removed `guidance.block_steps` key, and native load refuses it. The completion policy names
how gold facts are placed on slots: `slot_born_forward_draw_placement_agreeing_slots_keep_their_fact_v2`
since H120, and the report policy changed with it because the D9 report places gold facts by the
same rule. A v18 bundle saved under `slot_born_one_to_one_alias_matching_after_opening_v1` is
refused by native load and converts with `convert_bundle objective SOURCE NEW_DIR MANIFEST_SHA256`:
weights, Adam state, optimizer inventory and resume file are copied unchanged, completed circuit
momentum is kept, and the unfinished circuit accumulation is cleared so one Eq. (9) step never
mixes flows of two placements.

Native v15 bundle validation requires exactly the two intrinsic coordinates `initial` and
`transition`, and rejects retired stop parameters even if a receipt lists them. Training resumes
also require checksummed circuit momentum with the current twelve registers: `initial` and
`transition` under `positive`, `negative`, `pending.positive`, `pending.negative`, `pending.reach`,
plus `steps` and `pending.counts`. Names, shapes, f32 type, unique parameter IDs, finite nonnegative
flows and integer counters are checked against that ABI.

Count residual under the level-conditioned baseline (H112, merged 2026-11-27; identity 2026-11-27): a
count network fitted under the level-blind baseline p_H062(C = n̂ + m) is not valid with the
level-conditioned baseline NegBin(k + n, t·q): its residual corrects a law the decoder no longer
uses. Such bundles (final-A and every earlier one) carry the model identity
`multilingual_semantic_relation_soft_masked_slots_born_s1024_v17`; the current identity is `..._v18`.
`load_bundle` (`src/train/checkpoint_bundle.rs`), which extraction, evaluation, the count fit and
training resume all read through, refuses v17. The current count network starts with zero pooled
projections, output layer and gates, so its residual is exactly zero.
The zero pooled projections stay: starting them at the default initializer instead was tested (H114,
killed 2026-11-27) and made the held-out call-0 count NLL worse (+0.024 [+0.001, +0.045] nats in a
paired replay of the run's first 60 updates), because the open document path memorised the fit documents.
