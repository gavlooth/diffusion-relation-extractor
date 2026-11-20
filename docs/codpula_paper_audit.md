# The relation head against Codpula: component audit and what to re-adapt

Written 2026-11-20 on branch `codpula-audit`, from `soft-mask-b` at `144edd0`. Read-only audit: no code was changed, nothing was built or run. Asked by the owner after seeing how Codpula feeds its circuit ("correct, i am willing to readapt, i think the previous agents running messed up the whole model").

**Labels.** Every statement carries one label. **READ** names the place: paper section/equation/appendix, or `file:line` in `soft-mask-b` at `144edd0`. **PROVEN** follows from a short argument given on the spot. **GUESS** is an expectation that only a measurement can settle.

**Sources.**
- S2: Shao et al., *Learning to Couple* (Codpula), [arXiv:2610.25723v1](https://arxiv.org/html/2610.25723v1), read in full: §§1–7, App. A.1 (training, PC configurations, Table 5, shared settings), A.3 (decoding), B (ablations B.1–B.6), C (examples incl. deferral traces), D (Eq.(14)–(16), Algorithms 1–3), E (Eq.(17)–(21)), F (F.1 Eq.(22), F.2 Eq.(23)–(27)), G (proof of Prop. 3.1).
- S1: Hersche et al., *Soft-Masked Diffusion Language Models*, [arXiv:2510.17206v2](https://arxiv.org/html/2510.17206v2): §2.1 Eq.(1)–(2), §3.1 Eq.(3), §3.2 Algorithm 1, §3.3.
- S0: bootstrap `docs/SPEC.md` at `0e493054`: §0.1, §0.2, §5, §6.1–6.6, §8.1–8.3, §9.
- Project: `docs/references/soft_diffusion.md` (contract, owner decisions, "How the mechanism was lost"), `docs/soft_masked_diffusion_design.md`, the 2026-10-28 audit `.agents/paper-audit/joint_circuit.md` (main checkout).
- Pathologies named below (steps not helping, re-masking 62–65% at call 2, overconfident last call, recall near 18%, count instability) are the measurements Main gave with this assignment; this audit did not re-measure them.

## Summary

- READ (S2 App. A.1 "PC configurations"; §4.1–4.2; §5): Codpula is one homogeneous HMM per 32-token block (1,024 states, transitions shared by all positions), input nodes `g_n ∝ π_n ψ_t,i` normalised per node, one gate grid `G_t` per block on the shared transition, trained by the joint likelihood of all masked tokens, intrinsic weights by Eq.(9) with Anemone momentum, decoded by one backbone pass per step, a tempered joint draw, confidence selection, δ-deferral, and absorbing commits; the output is the final committed sequence.
- READ (`joint_circuit.rs:59-99,914-928`): our within-fact part matches that recipe closely: one 64-state chain per slot over the five fields, one transition shared by its four edges, Eq.(10) leaves with the normaliser kept, a 32×32 two-axis Eq.(11) gate grid. The three gaps the 2026-10-28 audit found (destination-only gates, `8·tanh` leaf bound, four untied transitions) are closed in this code.
- The drift is in what was built **around** that chain, and in how decoding uses it:
  1. READ (`counted.rs:307-314,366-376`): re-masking ranks two kinds of score against each other. A revealed field is scored by its leave-one-out log P(v_f | other revealed fields) through a leaf the network computed **while it saw v_f in its query**, a regime training never scores as a distribution. A proposal is scored through a leaf computed with the field hidden, the regime training does score. S2 never reads a visible position's leaf: visible tokens are indicators with masked gradients. GUESS: this mismatch is the main driver of 62–65% re-masking at call 2.
  2. READ (`docs/soft_masked_diffusion_design.md` §A8, §B7): the readout is the call's inclusion probability averaged over 4 trajectories. For an exact chain that average is the same at every call, and at the last call a trajectory's own revealed facts read as ≈ 1. S2 outputs the committed sequence instead. GUESS: this explains both "steps not helping" (in that readout) and the overconfident last call.
  3. READ (`counted.rs:332`; S2 §5, App. B.5): the joint draw X̂ is at temperature 1; S2 decodes at γ between 0.05 and 0.5.
  4. READ (`triplet_head.rs:430-442,469`; `count_node.rs:4-12`; `count_network.rs:1-16`): between facts there is only a 16-root mixture whose weights are pure network outputs (no intrinsic weights, not Eq.(11)) and a separate negative-binomial count network. PROVEN below: slots are independent given (root, count), so no-duplicate cannot be expressed and shared entities only through 16 roots.
  5. READ (`triplet_head.rs:464-466,553-575`; S2 App. A.1): revealed fields' potentials are not gradient-masked; S2 masks them.
  6. READ (`config.rs:76-88`; `production_loop.rs:440-441`; S2 Table 5): the gates train in the clipped backbone group at 2e-4; S2 trains its gate head at 1e-3. Eq.(9) runs without the paper's momentum.

## Part 1. Component by component

### 1. Circuit structure

**Paper.**
- READ (S2 App. A.1 "PC configurations"): "homogeneous hidden Markov models with 1,024 latent states per position, compiled into probabilistic circuits"; sequence length 32 (16 for SDAR); "Transition parameters are shared across positions"; categorical leaves over the full vocabulary. One circuit covers one 32-token response block (A.1 "Training data and masking").
- READ (S2 §4.2): one gate grid `G_t` is predicted per `x_t`, i.e. per block, and scales the shared transition.
- PROVEN (from the HMM form): any two positions of a block can depend on each other through the latent chain; positions in different blocks are coupled only through the backbone.

**Ours.**
- READ (`joint_circuit.rs:59-99`): K = 64 states; `initial_log_weights [K]`; one `transition_log_weights [K,K]` "shared across all four heterogeneous fields"; leaves from `relation_projection` and four `endpoints` projections.
- READ (`joint_circuit.rs:1-3,924-928`): per slot a chain R → SS → SE → OS → OE; all four edges use the same gated transition.
- READ (`triplet_head.rs:40`; `joint_circuit.rs:972-999,1748-1749`; `triplet_head.rs:430-442,469`): a document root z with 16 states is shared by all slots of a document; slot i starts its chain from ρ(k | z) = softmax(initial(k) + gate₀(k) + δ(z,k)); δ is an MLP output per slot (`root_delta`), the root prior π(z) is `root_prior(document summary)`.
- READ (`count_node.rs:4-12`): P(X | s) ∝ Σ_z π(z) κ_z(C) L_c(C) Π_{i<C} p⁺_i(x_i | z) L_i(x_i) Π_{C≤i<M} L_i(EMPTY): slots below the count C are positive chains conditioned on R ≠ EMPTY, slots from C on are EMPTY.
- READ (`count_network.rs:1-16,33-34`): κ_z(C) is a negative binomial per root from a host-side MLP with its own Adam (lr 1e-3), fed the detached mean encoder output, the token count and three numbers of the masked state; trained only on exhaustively labelled documents.
- READ (`triplet_head.rs:553-561`; `circuit_byte_condition.rs:1-6`): the byte offset inside a token is not a circuit variable; a byte conditional per (slot, field, token) is folded into the endpoint's log weights.
- READ (`circuit_byte_aliases.rs:1`; design §B2 item 1): several canonical boundaries of one raw span are summed once.
- READ (`joint_circuit.rs:1564-1579,1606-1624`): endpoint evidence applies only to the positive branch; EMPTY sends every endpoint to ⊥.

**Which dependencies each structure can express.**

| Dependency | S2 block HMM | Ours |
|---|---|---|
| Between fields of one fact | (tokens of one span) through the 1,024-state chain | READ: through the 64-state chain of the slot. Same mechanism. |
| Between facts | positions of one block, through the chain | PROVEN: only through (z, C). Given z and C the count-node product makes slots independent (`count_node.rs:4`), so the mutual information of two slots is at most H(z, C) ≤ ln 16 + ln(Q+1) nats. |
| No duplicate fact | not applicable | PROVEN not expressible: P(x_i = a, x_j = a) = Σ_{z,C} π(z) κ_z(C) p_i(a|z) p_j(a|z). Leaves are softmax-positive on legal support, so this is zero only if every root gives one of the two slots zero mass for a; the circuit can only approximate exclusion by splitting facts over the 16 roots. READ (`extract.rs:565`): a separate duplicate detector cleans the output afterwards. |
| Shared entities between facts | not applicable | PROVEN: only through z (16 states) and the network's per-slot potentials. |
| Number of facts | none (fixed block) | READ: a separate count law per root, prefix structure (positive slots first). |

**Verdict.**
- Per-slot 5-field chain with one shared transition: **SAME** (positions are fields; heterogeneous leaves are a NECESSARY TASK ADAPTATION, fields per slot instead of tokens, each with its own support). READ (git `dce464f`, 2026-11-16): the tie across the four edges entered with the Eq.(9) change.
- 64 states instead of 1,024: owner choice (READ `.agents/paper-audit/joint_circuit.md:11`, citing `SESSION_REPORT.md:522`), not forced by the task. GUESS: the between-fact limits matter more than this.
- Some coupling between slots of one document: **NECESSARY TASK ADAPTATION** (slots as a set, facts that share entities). Its form: **DRIFT**. READ (git `d4932f3`, 2026-10-29 "Extend Codpula with exact shared document roots"): it entered with the whole-triplet redesign. The root weights δ(z,k) and π(z) are network outputs with no intrinsic weights behind them, which is the "naive parameterization" S2 §4 says it avoids. READ (`joint_circuit.rs:1556-1558`): with δ = 0 every root gives the same initial law, i.e. no coupling between slots at all. Cost: the between-fact coupling has no Eq.(9)-trained base, is capped at 16 roots and cannot express exclusion.
- Count node and count network: **NECESSARY TASK ADAPTATION** in purpose (S0 §9 outputs a set of facts of unknown size). Form: **DRIFT**. READ (git `c859a2c`, 2026-11-18, H049): a separate learned law outside the circuit's own weights, trained by its own Adam on about 8% of documents. GUESS: a chain over slots with an absorbing EMPTY state (re-adaptation 6) would express the count inside the same joint, as an end-of-sequence state does.
- Conditional bytes, alias sums, EMPTY branch: **NECESSARY TASK ADAPTATION** (pointers into the source in raw byte offsets, S0 §0.1, §9; EMPTY, S0 §0.1).

### 2. Input nodes

**Paper.**
- READ (S2 §4.1 Eq.(10)): g_n(v) = π_n(v) ψ_t,i(v) / Σ_v′ π_n(v′) ψ_t,i(v′). π_n is a categorical per input node and part of ω. All input nodes over X_i share the same potential vector ψ_t,i, one vector per position. The local normaliser is kept in the likelihood and in differentiation. When π_n is learned, numerator and normaliser give the positive and negative flows, so Eq.(9) updates π_n too.
- READ (S2 §4.1, App. B.2, A.1): training keeps the top 1,024 logits, softmax over them, clean token kept; decoding uses the full vocabulary by default; evidence temperature 1.0 in training.
- READ (S2 App. A.1 "Shared training settings"): "gradients on observed evidence are masked".

**Ours.**
- Relation leaf. READ (`joint_circuit.rs:931-933`): π_z(r) ∝ exp(w_z · e_r), w = `relation_projection` [H → K], e_r the encoded relation definition. READ (`triplet_head.rs:461-463`): ψ = `relation_head(hidden) · e_r / √h`, masked to the document's schema domain. READ (`production_circuit_optimizer.rs:3-4`): π is trained by AdamW, not Eq.(9).
- Endpoint leaves. READ (`joint_circuit.rs:886-899`): π^f_z(t) ∝ exp(w^f_z · h_t) over the document's source tokens plus NONE, padding at −∞. READ (`triplet_head.rs:456-460`): ψ = pointer logits plus token priors from the span prior.
- Byte "leaves": not input nodes (component 1).
- Domain leaves. READ (`joint_circuit.rs:395-519`; `circuit_leaf_domain.rs:543`): each document's legal support masks ψ and sets the normaliser's range.
- Normalisation. READ (`joint_circuit.rs:954-962`): g = πψ / Σπψ over the full legal support from raw logits ("The neural field-wide softmax normalizer cancels from Eq. (10)"); the normaliser stays in the likelihood.
- Gradient mask. READ (`triplet_head.rs:464-466`): the call is built with an all-unknown gradient mask; revealed fields enter later as indicator log weights (`triplet_head.rs:553-575`). PROVEN: for a revealed value v, g_n(v) = π_n(v) ψ(v) / Z_n(ψ); ψ(v) cancels between the scored event and its conditioning, but Z_n(ψ) differs across states n and does not cancel, so the revealed field's other logits get gradient through its per-state normalisers.

**Verdict.**
- One ψ per field shared by all 64 nodes, local normaliser kept, full support: **SAME**.
- π as a content projection instead of a free table, and therefore AdamW instead of Eq.(9): **NECESSARY TASK ADAPTATION** for endpoints (pointers into the source, no fixed vocabulary); for relations, owner decision (READ `SESSION_REPORT.md:1703`, git `8354cc3` 2026-11-03: relations defined by supplied definitions).
- Revealed fields not gradient-masked: **DRIFT**. GUESS on when: there were no revealed fields in the Gaussian line before 2026-11-19; the soft-mask rewrite put them into the weights path without the mask. Cost: READ (design §B4 "Two network regimes"): a revealed field's leaf is shaped only through its normalisers, and that same leaf is what a leave-one-out re-masking score would read.

### 3. Coupling (gates)

**Paper.**
- READ (S2 §4.2 Eq.(11)): W_t = RowNorm(W ⊙ (G_t ⊗ 1_{b×b})), one gate per group from a compact head, exponentiated; zero log-gates recover W; structure unchanged.
- READ (S2 Table 5, A.1): 32×32 grid; the gate head ("router") has its own learning rate 1e-3; "Input Only" keeps it at its uniform start (lr 0); gradient clipping only for LLaDA2.0.

**Ours.**
- READ (`joint_circuit.rs:77-81,914-928`): `gates[0]` gives one log gate per state on the initial law; `gates[1]` gives a 32×32 two-axis grid (group width 2 at K = 64) on the tied transition; RowNorm by log-sum-exp (`:926`). Both are zero-initialised in weight and bias, so the start is exactly W.
- READ (`joint_circuit.rs:920`; `triplet_head.rs:466`): the gates read each slot's final hidden state, so there is one W_t per slot, not per document.
- READ (`triplet_head.rs:504-551`): that hidden state comes from the query that holds revealed value embeddings and S1 soft masks, so the gates do read the soft-masked state.
- READ (`triplet_head.rs:430-442,469`): the root δ(z,k) and π(z) are not gates (component 1).
- READ (`config.rs:76-88`; `production_loop.rs:440-441`): the gates are ordinary neural parameters: AdamW at 2e-4 with warmup and cosine, weight decay 0.05, inside the global clip at 1.0 (only the soft-mask scalars and κ are outside it).

**Verdict.**
- Form (Eq.(11), zero gates = W, two-axis grid, input reads the soft-masked state): **SAME**.
- One gate grid per slot instead of per block: **NECESSARY TASK ADAPTATION** (each slot is its own chain).
- Optimiser: **DRIFT**. The paper gives the gate head its own 1e-3. GUESS: the same clip-and-schedule effect that kept λ at 1e-7 (design §B1) keeps the gates near zero; reading the gate norms in a checkpoint would settle it.

### 4. Evidence

**Paper.**
- READ (S2 App. F.1 Eq.(22); D.1 "Batched circuit evaluation"): visible tokens enter as indicators; a masked input sums to one; an observed input contributes its probability under the modulated input distribution.
- READ (S2 App. B.2, Table 5, A.1): in the paper's own words the potentials ψ are the "evidence" ("restricting circuit evidence to the backbone's top-1,024 candidates", "Evidence candidates", "evidence temperature").
- PROVEN (from F.1): because a masked input sums to one, a masked position's ψ affects the joint only when that position's value is queried or drawn.

**Ours.**
- Revealed fields. READ (`triplet_head.rs:553-575`): indicator log weights (0 / −∞) from `state.hard_evidence()`, added to the leaves: **SAME** as Eq.(22).
- EMPTY / positive branch. READ (`joint_circuit.rs:1564-1579,1606-1624`): relation evidence on both branches, endpoint evidence only on the positive one, EMPTY sends endpoints to ⊥: **NECESSARY TASK ADAPTATION** (EMPTY).
- Supplied spans. READ (`joint_circuit.rs:1531-1554`): endpoint blocks restricted to supplied spans on the positive branch: **NECESSARY TASK ADAPTATION** (S0 §0.1 mode 1).
- Count limits. READ (`count_node.rs:17-22`): revealed relations give indicator evidence on C.
- Soft evidence κ·λ·log m. READ (`triplet_head.rs:562-575,600-612`): added to the same per-field log weights as the hard evidence. READ (`joint_circuit.rs:344,382-392`): `Leaf::weigh` adds these weights to the potential and reports the weighted mass **relative to the unweighted Eq.(10) normaliser** ("base leaf normalizers remain unweighted"); the circuit renormalises once at the root.
  - So the term sits **after** Eq.(10)'s local normalisation: it is an Eq.(22)-style likelihood with a soft function instead of an indicator.
  - PROVEN: a hidden field with λ > 0 then no longer sums to one, so its guess reweights every other field, the root and the count posterior. Under Eq.(22) a hidden field acts only on its own value.
  - Not in S2 (S2 conditions on visible tokens only). Owner requirement (2026-11-02 "evidence soft masking is essential", kept 2026-11-20).
- Where Codpula itself would put it. GUESS: inside ψ, i.e. g_n ∝ π_n ψ m^{κλ} with Eq.(10)'s normaliser. That is S2's "evidence" slot. A hidden field's guess would then shape only its own scores and draws, and the circuit's Z stays the plain Eq.(22) one. Which placement trains better is not known (re-adaptation 7).

### 5. Objective and weighting

**Paper.**
- READ (S2 Eq.(7), App. E Eq.(17)–(21)): E_{t,x0,xt}[w(t) log p(x0 | xt)], the joint of all masked positions of the block; L·Eq.(7) ≤ ELBO; w(t) = α̇_t/(α_t ρ(t)) = 1/t for linear masking and uniform t.
- READ (S2 App. A.1): t ~ U[0,1) per sequence, response tokens masked independently; Table 5 lists "Inv.-mask weighting 10⁻²" without defining it.
- READ (S2 App. F.2): example weights w(t) enter the flow averages.
- READ (S2 App. A.1 "Shared training settings"): no auxiliary cross-entropy loss. READ (S2 App. B.4): the backbone outputs "are not optimized as standalone denoising probabilities".

**Ours.**
- READ (`production_triplet.rs:1-4,970-1037`; design §B3): one time j per document, uniform on 1..K = 12; loss K · [−log P(x0, R_j | x_j, m)] — the joint of the fields revealed at this step, every other hidden field summed by the circuit; plus the alias term log r.
- READ (design §B5; `production_triplet.rs:975-993`): partial documents put the L labelled facts on slots 0..L−1 in source order, keep unlabelled slots hidden throughout and use C ≥ L.
- READ (`production_triplet.rs:995-1006`; `config.rs:126`): S1's two-pass soft mask with p_sm = 0.8.
- Auxiliaries. READ (`production_triplet.rs:1081-1105`; `config.rs:115-118`):
  - source-false and partial-negative complement likelihoods −log(1 − P(tuple at slot)), which also add Eq.(9) flows (`production_triplet.rs:1546-1549`);
  - coverage cross-entropy on the pre-circuit pointer logits (`:388`, weight 0.1);
  - evidence span, weight 0.1;
  - same-entity links, weight 0.1;
  - duplicates, weight 0.1.

**Verdict.**
- Step event instead of the full joint of all hidden fields: **DRIFT**. Not forced by the task; chosen because it is the tighter bound (design §A1–§A2 proves it there). GUESS on cost: at large j the scored event is about 1/j of the hidden fields, so the joint over many hidden fields — the law X̂ is drawn from at early calls — gets most of its training at small j.
- K vs 1/t: equivalent under the step form (READ design §B3).
- Partial labels, alias completion: **NECESSARY TASK ADAPTATION** (partial labels; gold facts with several mention alternatives).
- Two-pass soft mask: **SAME** as S1 Algorithm 1.
- Auxiliaries: none is in S2, and S2 says it uses no auxiliary cross-entropy.
  - Checked negatives (source-false, partial-negative) are real observations of the data (known false facts). S0 §8.1 asks not to remove hard negatives. Keep.
  - Coverage is S0 §8.1's optional L_ptr, but it trains ψ as a standalone distribution, which S2 App. B.4 rules out: **DRIFT** relative to S2.
  - Evidence span: an S0 field (§0.1, §6.1), trained here outside the circuit.
  - Same-entity: S0 §9 outputs entity IDs.
  - Duplicate: exists because the circuit cannot express exclusion (component 1).

### 6. Parameter updates

**Paper.**
- READ (S2 §3 Eq.(9), Prop. 3.1, Algorithms 1–2): dual-flow update for circuit weights; π_n is included when learned (§4.1).
- READ (S2 App. A.1): "Anemone EM with momentum 0.9"; EM step 0.05–0.3 with flat-then-cosine decay (Table 5); Anemone's T = 1/ρ_n (App. F.2 Eq.(27)).
- READ (S2 Table 5, A.1): backbone adapters by AdamW at 1e-6 to 2e-4; gate head 1e-3.
- READ (S2 §6 "Models and training", A.1 "SFT on LLaDA"): circuit first with the backbone frozen, then the adapters with the circuit fixed — only for LLaDA, because that family is sensitive to fine-tuning. Dream and SDAR train both jointly.

**Ours.**
- READ (`production_circuit_optimizer.rs:1-4,124-146`): Eq.(9) on `initial_log_weights` [K] and the tied `transition_log_weights` [K,K] only.
- READ (`config.rs:20-21`; `production_circuit_optimizer.rs:1`): α = 0.05 constant; no momentum.
- READ (`production_circuit_optimizer.rs:132-139`): the preconditioner is the base-chain reach times the weighted number of chains. GUESS: this matches the paper's per-block averaging of flows.
- READ (`config.rs:76-88`): AdamW at 2e-4, warmup and cosine, weight decay 0.05, global clip 1.0 for everything neural: leaf projections, gates, root δ/π networks, denoiser.
- READ (`config.rs:86-88`): soft-mask scalars and κ at 1e-2, outside the clip.
- READ (`count_network.rs:33-34`): the count network has its own host Adam at 1e-3.
- Encoder: `freeze_encoder` defaults to true (READ `config.rs:119`); the recorded production run had it false (READ `experiments/results/H034-spark-executables.json:240`). Current run not checked.

**Verdict.**
- Eq.(9) form and preconditioner: **SAME**.
- Leaves by AdamW: consequence of the necessary content-projected leaves (component 2).
- No momentum, constant α: **DRIFT**, minor, not forced.
- Root weights trained as network outputs: **DRIFT** (component 1).
- Joint training of circuit and network: **SAME** as S2's Dream/SDAR schedule. The circuit-first schedule is the paper's tool for fitting a changed circuit without disturbing a trained network. GUESS: useful only when the circuit changes shape (re-adaptation 6).

### 7. Decoding

**Paper.**
- READ (S2 §5, App. D.1, Algorithm 3):
  - per step: one backbone pass; temperature γ on the potentials only, ψ^{1/γ} inside Eq.(10);
  - condition on visible tokens and draw the masked positions under consideration jointly;
  - select candidates by confidence, margin or entropy;
  - δ_i = |log p(x̂_i | x̂_{−i}, x_t) − log p(x̂_i | x_t)| from one circuit with 2m + 2 evaluations; commit δ < τ, else the lowest δ; deferred ones are reconsidered next step; the last step commits all;
  - no extra backbone pass; commits are absorbing; the output is the final sequence.
- READ (S2 App. B.3, B.5): Codpula's own marginals rank candidates better than the backbone's at moderate budgets; the best temperatures lie between 0.05 and 0.5 depending on the budget.

**Ours.**
- READ (`triplet_head.rs:491`): one denoiser and circuit pass per call.
- READ (`counted.rs:332`): one joint draw X̂ of the whole document given the revealed fields and the drawn (z, C*). No temperature is applied anywhere in extraction (searched `extract.rs`, `counted.rs`, `triplet_head.rs`).
- READ (`counted.rs:217-222,393`): Bernoulli(1/j) marks; places n = revealed predicted fields + marked fields.
- READ (`counted.rs:312-314,348-351,366-370`; `triplet_head.rs:200-202`): a revealed field competes with its exact leave-one-out log P(v_f | other revealed fields, soft masks) on this call's circuit. Its leaf comes from this call's network pass, whose query held v_f's value embedding (`triplet_head.rs:519-541`).
- READ (`counted.rs:340-346,371-376`): a hidden field of a slot below C* competes with this call's log P(X̂_f | revealed fields); its leaf comes from a query where the field was hidden.
- READ (`counted.rs:290-305,404-410`): `select_places` keeps the marks that move a count limit, fills the remaining places by score, and re-masks the revealed fields left out.
- READ (`counted.rs:442-450`): δ is computed for newly revealed fields but only reported.
- READ (`counted.rs:334-338`): the next soft mask is this call's marginals; re-masked fields keep their older row.
- READ (this audit, 2026-11-20): while it ran, the `soft-mask-b` working tree briefly held an uncommitted variant that ranked revealed fields by the score they had when revealed (`memory.scores`). That compares scores from different calls with different evidence, a second mismatch. It is not in `144edd0`, and it was gone again before this document was written.
- READ (design §B4 step 6): the last call reveals everything left from X̂.
- READ (`config.rs:109`; `extract.rs:343-346`; `extract/decision.rs:1-20`): the readout is each call's inclusion probability under that call's circuit and count node, averaged over R = 4 trajectories; the output is the top-k with the largest expected F1.

**Verdict.**
- Joint draw from the circuit: **SAME**.
- No temperature: **DRIFT** (S2 §5, B.5).
- Revision by re-masking: owner requirement (2026-10-19 "remasking is learned"), beyond S2, which commits. Keep.
- The re-masking score: **DRIFT**. One ranking mixes a leaf computed with the field's value visible to the network (revealed fields) and leaves computed with the field hidden (proposals). S2 compares candidates of one step, all still masked, under one circuit (Eq.(12), D.1), and never queries a visible position's leaf. READ (git `e3154fc` 2026-11-19 "Re-mask revealed fields by the circuit's exact leave-one-out conditionals"; `8184af0` 2026-11-20 moved both scores onto one circuit): it entered with the soft-masked design. READ (design §B4 "Two network regimes"): the design names these same two regimes, and training constrains the first only through the root posterior. GUESS on cost:
  - a revealed field's leaf is never trained as a distribution over its own values (training scores only fields hidden at x_j; component 2), so its leave-one-out can sit anywhere relative to the proposals' scores; at call 2 most call-1 reveals lose their place — the measured 62–65%;
  - fields with supports of ~100 (relations) and ~10³ (endpoints) are also ranked on one log-probability scale.
- δ unused: **DRIFT** relative to S2 (deliberate: design §B4 argues δ-based selection biases the draw; the same is true of the score ranking already used).
- Readout from marginals instead of the final sample: **DRIFT**.
  - READ (design §B7): at the last call a trajectory's revealed facts are indicators, so their inclusion reads ≈ 1, and four trajectories give steps of ¼ — the overconfident last call.
  - READ (design §A8): for an exact chain the trajectory-mean inclusion is the same at every call, so this readout cannot show what multi-step decoding improves. S2 shows that improvement as the quality of the final joint sample.
  - The expected-F1 rule itself is owner (2026-11-19); keep it and change its inputs.

### 8. Backbone interface

**Paper.**
- READ (S2 §4, A.1): a Transformer dLLM with LoRA reads x_t with binary [MASK] tokens; its logits become ψ (top-k softmax at the evidence temperature); a compact gate head gives G_t per block; no extra input.
- READ (S1 §3.1 Eq.(3), §3.2 Algorithm 1): S1 adds, at masked positions, (1 − λ) m + λ Σ_{top-k} π_i v_i with λ = ω_s σ(ω_a(−H − ω_b)) (three scalars, lr 1e-2), trained by a detached first pass at the same x_t and SM switched on with probability p_sm. Time conditioning is left out in the theory (footnote 2).

**Ours.**
- READ (S0 §9): the encoder runs once per document.
- READ (`triplet_head.rs:504-548`): the query per call is the slot identity, plus relation and endpoint field embeddings, plus a constant evidence-mask term, plus `step_bias`, then RMSNorm. A revealed field enters as its value embedding; a hidden field as S1's soft mask over the full legal support, with m = the previous call's circuit marginals and λ per family.
- READ (`triplet_head.rs:449-455`; `graph.rs:1-14`): sparse global attention 1, then a graph mixer over every slot of the document, then sparse global attention 2.
- READ (`triplet_head.rs:456-469`): heads give relation logits, pointer logits (plus token priors), byte queries, the two gate grids, root δ and root prior.
- READ (`count_network.rs:1-16`): the count network is separate.
- READ (design §0 item 7): the time input was removed.

**Verdict.**
- Network gives ψ and gates from x_t and the soft mask: **SAME** role.
- Graph mixer among slots: **NECESSARY TASK ADAPTATION** (D7, S0 §6.4 B). It does what self-attention among positions does in S2's Transformer.
- m = circuit marginals: the natural S1 + S2 combination (S2 App. B.3 calls these Codpula's refined distributions).
- Full support instead of top-k: contract (`docs/references/soft_diffusion.md:41`).
- Time removal: **SAME** as S1's theory and S2's backbones. It departs from S0 §6.3's E_step(s); recorded in design §0 item 7.
- READ (`triplet_head.rs:544-546`), PROVEN: the evidence-mask term has no input; it is a second constant bias beside `step_bias`.

### 9. Parts that neither paper nor S0 asks for

| Part | Where | Note |
|---|---|---|
| Negative-binomial count network per root, host f64, own Adam | READ `count_network.rs:1-34` | Neither. Purpose (count) is task; form is not. |
| 16-root mixture with network-output weights δ(z,k), π(z) | READ `triplet_head.rs:430-442,469` | Neither (S2 §4 avoids per-parameter network outputs). |
| Phase-two slots (rows vs slots without rows) | READ `counted.rs:1-10`; design §B6 | Consequence of the count node. |
| Leave-one-out of revealed fields through the revealed-regime leaf, ranked against hidden-regime proposals | READ `counted.rs:290-305,366-376` | Neither. |
| Inclusion readout averaged over 4 trajectories at every call | READ `extract.rs:343-346` | Neither; the expected-F1 rule on top is owner. |
| Coverage cross-entropy on pre-circuit pointer logits | READ `production_triplet.rs:388` | S0 §8.1 lists L_ptr as optional; S2 A.1/B.4 do the opposite. |
| Duplicate detector | READ `extract.rs:565`; `production_triplet.rs:1363-1389` | Neither; compensates the circuit. |
| Constant evidence-mask embeddings in the query | READ `triplet_head.rs:544-546` | Neither; a constant. |
| Soft-evidence likelihood κλ log m after Eq.(10) | READ `triplet_head.rs:562-575` | Owner, not S2 or S0 in this form. |
| Same-entity linker | READ `extract.rs:561` | S0 §9 asks for entity IDs; the linker is one way. |
| Evidence-span head outside the circuit | READ `production_triplet.rs:1094-1096` | S0 asks for evidence as a masked field (§6.1, optional). |

## Part 2. What to re-adapt

### (a) Ranked re-adaptations

Ranked by expected effect on the measured pathologies per unit of cost. Each line: what changes, why, cost, what survives. Every expected effect is a GUESS.

1. **Re-masking scores from one circuit and one evidence set.**
   - What changes: at every call, score each revealed predicted field by log P(v_f | the other revealed fields) under **this** call's circuit, and every proposal on the same circuit. For the revealed field use the leaf (ψ row) the network computed the last time the field was hidden, held as its soft-mask row is held now (`counted.rs:334-338`). The network then never scores a value it was shown. Do not use the reveal-time score from an earlier call either (the uncommitted variant noted in component 7): it changes the evidence set.
   - Why: re-masking 62–65% at call 2; steps not helping (churn undoes reveals).
   - Cost: extraction only; one held logits row per revealed field; the one-circuit conditional scores already exist (`counted.rs:348-351`).
   - Survives: all trained weights.
2. **Output the final committed sample; probabilities from trajectories.**
   - What changes: the last call's complete X̂ per trajectory is the extraction, as in S2. A fact's probability is the fraction of trajectories that end with it. Raise R so that fraction is not in quarters, or rank by the exact call-1 marginal (design §A8). Feed the expected-F1 rule with these.
   - Why: overconfident last call (readout conditioned on own draws); steps not helping (marginal readout cannot show joint gains, design §A8); recall near 18% if the expected-F1 size is set by miscalibrated last-call probabilities.
   - Cost: extraction only; R × time.
   - Survives: all weights.
3. **Decoding temperature γ on ψ only** (S2 §5, B.5).
   - What changes: one scalar per K, chosen on validation; S2 found 0.05–0.5 best.
   - Why: temperature-1 draws give noisy reveals, which re-masking then undoes; sharper samples matter once item 2 makes the sample the output.
   - Cost: trivial. Survives: all weights.
4. **Give the gates the paper's optimiser.**
   - What changes: `gates[0]`, `gates[1]` (and, while they exist, the root δ/π heads) in their own group at 1e-3 outside the global clip, no weight decay. Add Anemone momentum 0.9 and a flat-then-decaying α to Eq.(9) (S2 A.1, Table 5). First read the gate norms in the current checkpoint.
   - Why: if the gates sit near zero, the circuit's coupling ignores context — steps not helping, count instability.
   - Cost: small; new optimiser moments for the group. Survives: all weights.
5. **Mask gradients on revealed fields' potentials** (S2 A.1). Only together with item 1.
   - Why: with item 1 a revealed field's leaf is never read as a distribution, so masking is consistent. It removes a channel by which revealed values steer state posteriors through their normalisers.
   - Cost: small (build the call's gradient mask from the revealed set). Survives: all weights; training continues.
6. **Between-fact coupling as Codpula weights.**
   - 6a (smaller): replace the network-output δ(z,k), π(z) with intrinsic W_root[z,k] and π_W(z), updated by Eq.(9) and modulated by Eq.(11) gates from the slot and document hidden states. Zero gates then give a learned, document-independent coupling instead of none.
   - 6b (full): drop roots, count node and count network. One homogeneous HMM over all slots' fields in the fixed source order (5Q positions); EMPTY is an absorbing end state, so the count is the chain's stopping time; Eq.(11) gates per slot; Eq.(9) for every intrinsic weight. This is S2's own structure with fields as positions. Adjacent facts in source order — where duplicates and shared entities sit — couple through 64 states instead of 16 roots.
   - Why: count instability; recall near 18% (the count law would be learned inside the joint, from exhaustive documents and from partial documents' C ≥ L); duplicates and shared entities.
   - Cost: 6a medium; 6b large (count node, phase-two slots, count network, extraction count limits, converter).
   - Survives: encoder and denoiser network survive; the within-slot W is a starting point; root and count parts are dropped. Train the changed circuit first with the network frozen, then jointly — S2's LLaDA schedule.
   - Risk: partial documents alone push the stopping time upward (the reason count learning was limited to exhaustive documents, H050), so the mix of document kinds must be watched.
7. **Soft evidence inside ψ instead of after Eq.(10).**
   - What changes: g_n ∝ π_n ψ m^{κλ}, normalised by Eq.(10). This is S2's own "evidence" slot and keeps the owner's "evidence soft masking".
   - Why: as now, a hidden field's guess reweights all other fields, the root and the count through an unnormalised factor that repeats what the network already received (design §A5); a candidate source of overconfidence and count drift.
   - Cost: small; κ restarts at 0. Survives: all other weights.
8. **Drop the coverage cross-entropy on pre-circuit pointer logits** (S2 A.1 "no auxiliary cross-entropy"; B.4).
   - Why: ψ is trained as a standalone distribution while the model uses it only through Eq.(10).
   - Cost: trivial. Survives: all weights. Expected effect small.
9. **Optionally the paper's full joint target.** Score all hidden fields at x_j (L·Eq.(7), w = 1/t) instead of, or beside, the step event. Last: ours is a valid tighter bound; take this up only if items 1–5 leave the joint draw poor at early calls.

### (b) Keep, although not in the paper

- Five fields per slot, pointers into the source, canonical raw boundaries, conditional bytes, alias sums: the task is spans of immutable source text in byte offsets (S0 §0.1, §6.1, §9).
- EMPTY as a relation value with ⊥ endpoints and the split EMPTY/positive branch: S0 §0.1 (EMPTY_SLOT); a slot may hold no fact.
- Supplied-span mode: S0 §0.1 mode 1.
- Schema domains and definition-conditioned relations: per-dataset label sets; owner (`SESSION_REPORT.md:1703`).
- Graph mixer among slots: D7, S0 §6.4 B; it plays the part of S2's self-attention among positions.
- S1 soft mask in the query, two-pass training, p_sm, the λ scalars at their own rate: S1, and the owner's soft masking.
- Learned re-masking: owner 2026-10-19. Kept with item 1's score.
- Fixed source order of gold facts: turns a set into a sequence a chain can model; needed by 6b as well.
- Partial-label handling (labelled prefix, unlabelled hidden, C ≥ L) and alias completion: about 92% of documents are partly labelled.
- Checked negatives (source-false, partial-negative): real observations of the data, scored as exact circuit events (S0 §8.1 hard negatives).
- Expected-F1 output size: owner 2026-11-19; fed by item 2.
- Soft evidence (owner 2026-11-02, 2026-11-20): kept; item 7 only moves it.
- Same-entity linker: S0 §9 entity IDs. Duplicate detector: until the circuit can express exclusion (6b), then re-measure.

### (c) The model as the papers specify it, adapted to this task

**What it reads.** A document's immutable source, encoded once (S0). An overlay of Q slots in fixed source order, each with five fields: relation (incl. EMPTY), subject start/end, object start/end, pointing into the document's own tokens (plus NONE), with byte offsets inside a token as a conditional. Supplied fields are fixed.

**State.** Each unsupplied field is hidden or revealed (S1/S2 masking). A hidden field is shown to the network as S1's soft mask (1 − λ) E_MASK + λ Σ m(v) E(v), where m is the circuit's previous marginal over the full legal support and λ comes from S1 Eq.(3).

**Network (S2's backbone role).** One pass per call:
- the query from the state;
- attention to the source;
- a graph mixer among all slots of the document;
- attention to the source again.

It outputs, per slot:
- one potential vector ψ per field, shared by all the circuit's input nodes of that field;
- one 32×32 log-gate grid for the transition and one gate vector for the start state.

**Circuit (S2's PC).** One homogeneous HMM with 64 states: inside a slot over R → SS → SE → OS → OE, and from slot to slot in source order. The transition is shared by every edge. Input nodes are g_n ∝ π_n ψ, normalised per node (Eq.(10)). π_n is a learned projection of the relation definition or of the source token, because there is no fixed vocabulary. EMPTY is an absorbing end state: once a slot is EMPTY, every later slot is EMPTY, so the number of facts is where the chain stops. Gates act by Eq.(11); zero gates give the shared transition. The soft-evidence term m^{κλ} sits inside ψ. Revealed and supplied fields are indicator evidence (Eq.(22)); hidden fields are summed.

**Training.** Corrupt gold by independent masking at a uniform time; a detached first pass at the same state gives the soft mask with probability p_sm (S1). Loss: K × −log P(gold of the fields revealed at this step | revealed fields, soft mask), every other hidden field summed. Partly labelled documents: only labelled facts are masked; unlabelled slots stay hidden and are never scored; the chain must reach at least L positive slots. Checked negatives as exact complement events. Gradients on revealed fields' potentials masked. Optimisers:
- intrinsic weights by Eq.(9) with momentum and a decaying step;
- gates at their own rate outside the clip;
- the rest of the network by AdamW;
- the soft-mask scalars at S1's rate.

If the circuit's shape changes, fit it first with the network frozen, then train both.

**Decoding.** K = 12 calls; per call:
1. one network pass;
2. one joint draw of the document from the circuit, with temperature γ on ψ only;
3. Bernoulli(1/j) marks set how many fields are revealed;
4. revealed and proposed fields are ranked by their conditionals on the same circuit and the same evidence, with each revealed field's leaf held from when it was hidden; fields that lose their place are re-masked (learned revision);
5. the next soft mask is this call's marginals.

The last call reveals the rest. The extraction is the final revealed document; across R trajectories, a fact's probability is how often it ends revealed. The expected-F1 rule picks the output size.

**What goes.**
- the 16-root mixture with network-output weights;
- the separate count network and phase-two slots;
- leave-one-out scores read through a leaf the network computed while it saw the value;
- the marginal readout at each call;
- the coverage cross-entropy;
- the constant evidence-mask term.

**What stays from today.** Encoder, denoiser network, pointer heads, graph mixer, the within-slot circuit weights as a starting point, S1's soft mask and two passes, partial-label handling, checked negatives, the expected-F1 rule, the same-entity linker.
