# Soft-masked diffusion for the relation head (S1 soft masking with the S2 circuit)

Design written 2026-11-19, branch `soft-masked-diffusion-design` from `diffusion-basis` at `7e9c0d9`. It replaces the Gaussian process of `true_soft_diffusion_design.md` §§4–7 and §23 with the masked process of S1 and its soft mask, keeps the S2 circuit, the count node, the fixed source order, the readout and the optimizer. Part A summarizes the papers (§A.S1, §A.S2, §A.ReMDM); long derivations are in the Appendix (A1–A9), which the body cites as §A1–§A9.

**Evidence words.** Every statement carries one tag. **READ** names a source and its place (paper section/equation, code file:line, project document section). **PROVEN** points to a derivation in this document. **GUESS** is an engineering choice or a forecast that only a measurement can settle. Sources: S1 = Hersche et al., [arXiv:2510.17206v2](https://arxiv.org/html/2510.17206v2), code [IBM/soft-masked-diffusion-language-models](https://github.com/IBM/soft-masked-diffusion-language-models) at `8c3ec65872f6943ad366ffac877a0d6d8cffe29e` (read in full for `language/algo.py`, `language/transparency_head.py`, `language/trainer_base.py`); S2 = Shao et al., [arXiv:2610.25723v1](https://arxiv.org/html/2610.25723v1); ReMDM = Wang et al., [arXiv:2503.00307v4](https://arxiv.org/html/2503.00307v4), read for §3–§4 and App. E.1. All three were fetched and read for this document on 2026-11-19.

## 0. Choices that remove or reword a D1–D10 property (for Main to record; the owner is away)

Each line: the property, what changes, and the one plain sentence of what the model stops doing.

1. **D2 "Soft state, no binary mask" — reworded** to the owner's 2026-11-19 meaning ("non binary masking in the sense of the rest of the paper nomenclatura"): every unsupplied field is hidden or revealed underneath; a hidden field is shown to the network as S1's soft mask of the previous prediction; revealed predicted values can be re-masked. *The model would stop carrying a graded noisy observation of every field: a field is either hidden (seen through a soft mask of the latest prediction) or revealed with one value, and a revealed value changes only by being re-masked and drawn again.*
2. **D3 "The state is the input … the same state conditions the circuit as soft evidence" — changed.** The soft mask enters the network that computes the circuit's potentials (S1's place for it); the circuit conditions exactly on revealed fields and receives no soft evidence for hidden fields. *The circuit would stop receiving a hidden field's soft state as a likelihood factor; it would see hidden fields only through the potentials the network computes from the soft mask.* This departs from the literal owner words of 2026-11-02 ("essential is evidence soft masking"). §B2 proves that an explicit learned soft-evidence term in the circuit is sound but carries no information the network does not already have; WP6 (optional, about 60 lines) adds it if Main or the owner want the 2026-11-02 words kept literally.
3. **D4 — restored and reworded.** Training corrupts gold by masking and trains on the masked fields; on partly labelled documents the labelled facts go through the same masked process and the unlabelled slots stay hidden for the whole trajectory (§B5). This replaces the wording of the two partial-document deviations of 2026-11-19 (H051 and the projected task). *On partly labelled documents the model would still never be shown or scored on unlabelled slots; it would now also be shown the labelled facts partly revealed, as at extraction.* The self-conditioning deviation is replaced by S1's two-pass training (first pass at the same corrupted state), which is D4's own "detached first-pass predictions".
4. **D5 — reworded.** Per call, hidden fields are revealed at the masked schedule's rate and revealed predicted fields can be re-masked by the model's own conditional probabilities. *The model would stop moving every field's state a little at every call; at each call some hidden fields become revealed and some revealed values may be hidden again.*
5. **D6 — mismatch named, not removed.** Training's soft mask comes from a first pass at the same state; extraction's comes from the previous call (S1's own choice, §A.S1 "Sampling loop"; proof status in Appendix A5 (iv)). *Extraction would feed a hidden field the previous call's prediction, while training feeds it a prediction made at the same state; the two are not the same input.* The 2026-11-19 deviation "training no longer runs the model's own reverse process" stays.
6. **Count (owner 2026-11-18: "diffuse the number of slots too")** — the count is no longer its own Gaussian field. It stays the circuit's count node and is revealed through the relation fields (a revealed EMPTY at slot e means C ≤ e; a revealed positive relation at slot i means C > i). *The model would stop carrying a separate noisy observation of the number of facts; the number is pinned down only as relation fields are revealed as EMPTY or not.* Births and removals disappear.
7. **Time input removed** (not a D property). *The network would stop being told the noise level; it sees only which fields are revealed and the soft masks.* Reason: PROVEN in §A4 that the masked posterior does not depend on time, and the time input would let partly labelled documents (unlabelled fields hidden even at low noise) teach a false cue.

D1, D7, D8, D9 (one diagnostic added), D10 and K = 12 are kept unchanged (§B8).

## A. What the papers specify

### A.S1. S1 (soft-masked diffusion)

- **Forward corruption.** READ S1 §2.1: per token, absorbing masking, q(x_s|x_0) = α_s x_0 + (1−α_s) m, α_T = 0; linear α_t = 1 − t/T is "a popular choice". Code: `trainer_base.py:405–422` draws t (antithetic, `sampling_eps`) and `:441–467` masks independently, with a finite `T` rounding t to {1/T,…,1}.
- **Reverse posterior and parametric step.** READ S1 §2.1 Eq.(1): p_θ(x_s|x_t) = ((α_s−α_t)/(1−α_t)) f_θ(x_t) + ((1−α_s)/(1−α_t)) m at masked positions; revealed tokens are copied (posterior "x_0 if x_t ≠ m"). Code `algo.py:20–35` sets a revealed position's output to a one-hot of its current token ("carry-over").
- **Loss and weight.** READ S1 Eq.(2): −E[(1/t) Σ_i 1[x_t^i = m] log p_θ(x_0^i|x_t)], an upper bound on NLL (citing Shi et al., Ou et al.). Code `algo.py:37–44`: weight dα_t/(1−α_t) per masked token.
- **Soft mask at still-masked positions.** READ S1 §3.1: x^l = (1−λ(p^l)) m + λ(p^l) Σ_{i∈top-k(p^l)} π_i v_i at masked positions, revealed positions unchanged; π renormalized over the top k; λ ∈ [0,1). Eq.(3): λ(p) = ω_s σ(ω_a(−H(p) − ω_b)), three trainable scalars (amplitude, steepness, offset) with ω_s ∈ [0,1], ω_a ≥ 0, ω_b ≤ 0 (App. B.1, sigmoid/softplus reparameterization). Initialization App. B.2: ω_s near 0; centre at LB/2 with LB ≈ −1.5, steepness 10/1.5. Code `transparency_head.py:23–33` (init_scale 0, centre −0.75, steepness 10/1.5), `:66–77` (λ only at mask positions), `:92–142` (top-k = 3 sparse mixture, or a full-vocabulary softmax with a learned temperature). Learning rate 1e-2 for the three scalars against 3e-4 for the backbone (App. B.1).
- **k.** READ S1 §4 and App. C.3/C.8: k = 3 default; k = 1 best for code; the full-vocabulary softmax variant is "competitive" at higher cost, with no gain from back-propagating into the first pass (App. C.3).
- **Two-pass training.** READ S1 §3.2 Algorithm 1: corrupt x_t ~ q(·|x_0); first pass p̃ = g_θ̃(x_t) without gradient on the same x_t; second pass g_θ(sm_ω(x_t, p̃)) with gradient; loss Eq.(2) on the second pass; SM active with probability p_sm (Chen et al. self-conditioning). p_sm = 0.8 best for language (App. C.3; p_sm = 1 is harmful because "the model loses its ability to handle binary masking, which is essential for the initial decoding steps"); 0.5 for code fine-tuning (App. B.2). Code `algo.py:186–225`: exactly this, `sm_prob`.
- **What S1 says about the bound under SM.** READ S1 §3.2: SM makes the feedback-augmented marginal "analytically intractable"; the two-pass method "serves as an approximation"; the loss Eq.(2) is evaluated on the proxy state.
- **Sampling loop.** READ S1 App. A Algorithm 2: one backbone pass per step with SM feedback, sample, unmask (e.g. by entropy), compute the next soft mask from this step's prediction. Code `algo.py:227–264, 266–345`: `log_p_x0_sm = self.forward(x, sigma_t, log_p_x0_sm)` — one pass per step whose feedback is the previous step's output (itself computed with SM); samplers `mdlm`, `remdm-cap`, `remdm-loop`.
- **Unmasking schedule.** READ S1 §2.2: Eq.(1) reveals at random by schedule; practical MDLMs use confidence/entropy selection (Dream reveals ≈ L/T lowest-entropy tokens per step).
- **Commitment and revision.** READ S1 §3.1: "SM is applied only to masked tokens; previously predicted tokens remain unchanged" — commitments are absorbing in S1's own sampler; revision comes only from combining with ReMDM (S1 Table 1, §4.1). App. C.5: the top-1 inside the soft mask changes across steps before it is revealed.
- **Time conditioning.** READ S1 §2.1 footnote 2: the theory omits it; experiments with and without; App. C.10: without time conditioning the learned scale ω_s stays lower.
- **Left to the implementer by S1:** the unmasking rule, remasking, k, p_sm, the time interval [b_l, b_h], λ's initialization per task, and anything about joint (non-factorized) denoisers.

### A.S2. S2 (Codpula)

- **Joint model of masked given visible.** READ S2 §3 Eq.(4)–(5): θ_t = f_φ(x_t); p(x_0; θ_t, ω) = p̃/Z with Z recomputed per x_t by a probabilistic circuit; App. F.1 Eq.(22): Z with visible tokens as indicator evidence, masked ones summed — "an independent-evidence query".
- **Potentials and gates.** READ Eq.(10): input node g_n(v) ∝ π_n(v) ψ_{t,i}(v), locally normalized, normalizer kept in the likelihood; top-k candidates at training "ensure that the clean token is retained" (§4.1). Eq.(11): W_t = RowNorm(W ⊙ (G_t ⊗ 1_{b×b})).
- **Objective and weighting.** READ Eq.(7): E_{t,x_0,x_t}[w(t) log p(x_0|x_t)] — the full joint of all positions in the block. App. E Eq.(17)–(21): with α_t the *masking* probability (S2 §2.1 uses the opposite convention to S1), the continuous ELBO sums single-position marginals with rate α̇/α; using p(x_0^i|x_t) ≥ p(x_0|x_t) and |M_t| ≤ L gives L·Eq.(7) ≤ ELBO, w(t) = α̇_t/(α_t ρ(t)), = 1/t for uniform t and α_t = t. Training masks response tokens with t ~ U[0,1) (App. A.1). Table 5 lists an "Inv.-mask weighting 10⁻²" without definition (GUESS: a floor on 1/t).
- **Exact conditional queries.** READ App. D.1 Eq.(14)–(16): ℓ(S) = log p̃(e_S), log p(x̂_S|x_t) = ℓ(S) − ℓ(∅); leave-one-out log p(x̂_i | x̂_{C∖i}, x_t) = ℓ(C) − ℓ(C∖{i}); all batched in one circuit call, no extra backbone pass.
- **Dependence score.** READ §5 Eq.(12): δ_i = |log p(x̂_i | x̂_{−i}, x_t) − log p(x̂_i | x_t)|, the absolute conditional pointwise mutual information of proposal i with the other proposals. Algorithm 3: proposals are drawn jointly from the circuit conditioned on the visible tokens (§5, with a temperature γ on the neural potentials); commit {δ_i < τ}, if none the lowest δ; defer the rest to the next step; τ swept per budget (App. B.5).
- **Parameter update.** READ Eq.(8)–(9) and App. G: dual-flow update ω_new ∝ ω (1 + η F⁺)/(1 + η F⁻), η = αT/ω, F⁺ = ∂ log p̃/∂ log ω (event), F⁻ = ∂ log Z/∂ log ω (conditioning normalizer); Prop. 3.1: positivity/normalization, EM recovery, first-order agreement with the signed gradient. App. F.2: example weights w(t) enter the flow averages. App. A.1: Anemone EM, momentum 0.9.
- **Left to the implementer by S2:** circuit structure (they use a homogeneous HMM, 1,024 states), the masking schedule beyond uniform t, the weighting floor, τ and γ, which candidates enter Eq.(12), and how revealed tokens could be revised (S2 commits; ReMDM is only a baseline).

### A.ReMDM. ReMDM (used for revision)

READ ReMDM §3.1 Eq.(5)–(7): for a revealed token, q_σ(z_s|z_t, x) = (1−σ_t) x + σ_t m (re-mask with probability σ_t, independent of the value); for a masked token, the reveal probability is adjusted so that the marginals q(z_t|x) equal the masked process's (Theorem 3.1); 0 ≤ σ_t ≤ min{1, (1−α_s)/α_t}. §3.2 Eq.(9): the ReMDM bound is the masked bound with weights that grow with σ_t, so σ = 0 is the tightest; a denoiser trained with the masked objective can be sampled with σ > 0 without retraining (§4, App. E.1). §4.1: σ schedules "max-capped", "rescaled", and "confidence-based" (re-mask probability ∝ softmax of minus the confidence recorded when the token was revealed). Code: S1 `algo.py:298–311` implements `remdm-cap`.

## B. The design

Notation: a document has slots i = 0..Q−1 in the fixed source order (§24.1 of the Gaussian document, kept); each slot has five fields f ∈ {R, s₀, s₁, o₀, o₁} with canonical legal supports (relation incl. EMPTY; endpoint = canonical raw boundary, positive NONE, inactive ⊥); the count C is the number of positive slots and slots i ≥ C are EMPTY (count node, kept). K = 12, linear schedule α_j = (K−j)/K (fraction revealed at time j).

### B1. State per field and the soft mask

**Rule.** Each unsupplied field f is either *revealed* with one canonical value v_f (a gold value in training, a model draw at extraction) or *hidden*. Supplied fields are revealed and fixed (never targets, never re-masked). The network's input for field f is
- revealed: E_f(v_f) (the existing value embedding: relation embedding; endpoint token/offset embedding of the canonical boundary, or the NONE/inactive embedding);
- hidden: (1 − λ_f) E_MASK,f + λ_f Σ_v m_f(v) E_f(v), where m_f is the previous prediction for f over its **full legal canonical support** (relation marginal incl. EMPTY; endpoint canonical marginal with ⊥ mass = P(EMPTY) as in the current D3 endpoint embedding), and λ_f = ω_s σ(ω_a(−H(m_f) − ω_b)) (S1 Eq.(3)), one (ω_s, ω_a, ω_b) per family (relation, endpoint). No soft input (call 1, the zero branch of training) means m_f = 0, i.e. pure E_MASK.

Sources: READ S1 §3.1 Eq.(3), code `transparency_head.py`; READ current query code `triplet_head.rs:490–528` (the same (1−ρ)E_MASK + ρ ΣZ E form, so the change is which Z and which ρ). The graded "intermediate states on the higher level" are λ_f and m_f: they exist only for hidden fields, change at every call and sharpen as more fields are revealed (PROVEN only as a definition; whether they sharpen in practice is MEASURED later through the logged mean λ and entropy per call).

Rejected alternatives:
- top-k = 3 (S1 default): discards hypotheses on supports of 30–2,700 values; the project's adaptation to full legal support is S1's k = |V| variant without temperature, "competitive" in S1 App. C.3 (READ); cost here is a few thousand values per field (GUESS: negligible beside the circuit).
- the project's earlier max-probability confidence instead of entropy (`references/soft_diffusion.md`, Review of visibility): kept as the first fallback if the logged λ by support size shows one scalar set cannot serve short and long documents (GUESS); the paper's form goes first.
- a separate self-conditioning projection (`previous_*` in `triplet_head.rs:514–527`): the soft mask is S1's single input path; two paths for one quantity are deleted.

Initialization: ω_s = σ(logit(10⁻⁶)) (S1 code `init_scale = 0`), ω_b = −0.75, ω_a = 10/1.5 (READ S1 code `transparency_head.py:23–27`); learning rate 1e-2 for these six scalars (READ S1 App. B.1). GUESS: the entropy scale of our supports differs from GPT-2's; the centre is learned.

### B2. How the circuit gets information

1. **Revealed fields → exact hard evidence.** A revealed field contributes the indicator of its canonical value to the circuit (the existing exact-conditioning path for supplied fields, `FieldState::with_supplied`, `exact_log_likelihood`, `triplet_head.rs:539–560`): relation EMPTY sends every endpoint to ⊥; a revealed positive endpoint excludes EMPTY; aliases of one raw boundary are summed once; bytes are conditioned through the existing canonical byte evidence. Revealed relations also give count evidence: EMPTY at slot e ⇒ C ≤ e (and every slot > e is EMPTY with probability one); positive at i ⇒ C > i (PROVEN §A9). READ S2 App. F.1 Eq.(22): visible tokens enter as indicators.
2. **Previous prediction → the network producing potentials.** The soft mask (B1) is in the query; it changes the leaf potentials, the gates and the document-root/count inputs. No other path. READ S1 §3.1 (input embeddings).
3. **An explicit learned unary on m in the circuit (2026-11-02).** Consider log u_f(v) = κ_f log m_f(v) on hidden fields, with the circuit renormalized including it.
   - *Sound.* If m is computed from the same state x_j (S1 Algorithm 1 first pass), P_θ(X | x_j, m(x_j)) ∝ circuit(X; θ(x_j, m)) Π_f u_f(X_f) is a normalized distribution that depends on x_j only, so the masked reverse built from it is a valid Markov reverse and the masked bound holds exactly for the generative process "first pass, then second pass" at every call (PROVEN §A5).
   - *Carries no information.* For the masked process, q(x_0 | x_j, x_{j+1}, …, x_K) = q(x_0 | x_j) (PROVEN §A5): any prediction computed from the history adds nothing the Bayes denoiser at x_j lacks. The population optimum of P_θ(X | x_j, m) is q(X | x_j) whatever m is, so the unary can only help as a shortcut for an imperfect network; there is no value of κ that the bound requires (PROVEN §A5).
   - *The 2026-10-30 to 11-11 failure.* There the state given to the next round was the model's own detached marginals computed from the same information (no corrupted gold anywhere in training, `references/soft_diffusion.md` "How the mechanism was lost", items 2–3, READ); multiplying a calibrated posterior by its own marginals to a power κ double-counts unless κ = 0, which is what training found (−0.04 and ≈ 0.3, READ same place). That is the expected result, not a defect of soft masking (PROVEN §A5, double counting).
   - *The Gaussian own branch.* It scored gold at a state built from the model's own draws; its optimum was the posterior at the seed noise, which rewards distrusting the state (READ `true_soft_diffusion_design.md` §7, line 285). Here no target is ever placed on a model-generated state: training states reveal gold only; m is an input, never a target or evidence about gold.
   - *Decision.* Not included in the first build (it must earn its place; owner 2026-11-19). WP6 adds it with κ initialized at 0 and logs κ; if the owner wants the 2026-11-02 words literally, Main schedules WP6 (§0 item 2).

### B3. Forward corruption on this task

**Rule.** Per field independently: draw u_f uniform on {1,…,K} from the indexed generator (document occurrence, logical slot, field, purpose); field f is hidden at time j iff u_f ≤ j, revealed (with its gold value) iff u_f > j. Then P(hidden at j) = j/K, the reveal times are nested, all fields are hidden at j = K, and the fields revealed by the step j → j−1 are exactly R_j = {f : u_f = j} (PROVEN: P(u = j | u ≤ j) = 1/j, the S1 Eq.(1) reveal probability (α_{j−1} − α_j)/(1 − α_j) for linear α). READ S1 §2.1 (linear schedule), S2 App. A.1 (independent masking).

- *Exhaustive documents:* every field of every slot 0..Q−1 is masked this way (slots ≥ C hold EMPTY/⊥). Only the smallest revealed index among slots ≥ C matters (all EMPTY slots above it are implied, §A9), so the generator draws EMPTY slots lazily up to the first one with a revealed field.
- *Partly labelled documents:* the labelled slots 0..L−1 are masked this way; slots ≥ L are hidden at every j (§B5).
- *Gold slots with alternatives* (aliases of an entity, several mention pairs): one canonical alternative per gold slot is drawn from the frozen all-hidden circuit conditioned on the observed event (the existing `complete_counted` law over alternatives, log r kept), on both document kinds; unlabelled slots are never completed (§B5).

**Time weighting.** Loss per document at the drawn j: K · [−log P_θ(x_0,R_j | x_j, m)], the joint probability of the gold values of the fields revealed in this step, given the revealed fields of x_j (hard) and the soft masks, with every other hidden field summed by the circuit. This is the exact KL of the step for a joint reverse (PROVEN §A1); summed over j it is the masked bound, exact for an order-consistent model (PROVEN §A2). One circuit event query per document; the existing partial-field event API (`production_triplet.rs:104–130`, `known: [bool; 5]`) expresses it.

Comparison with the current K×CE (complete document NLL at each j, `true_soft_diffusion_design.md` §6.1, READ): under the masked process the same form is −log P_θ(x_0,M_j | x_j) over *all* hidden fields; it is a valid but looser bound that weights step j up to j times more than the exact step KL (PROVEN §A2: in the independent limit the exact form is K·(1/j)·Σ_{f hidden} −log P(x_f) = (1/t)Σ, which is S1 Eq.(2)'s 1/t, while the K×CE form is K·Σ). Both are proper (optimum = data posterior, PROVEN §A3). Chosen: the exact step KL. Rejected: the K×CE form (looser, overweights high noise); S2's L·Eq.(7) form (looser still, §A2); a truncated interval [b_l, b_h] (S1 §3.2, to reduce variance — GUESS not needed with K = 12 discrete steps; kept as the first remedy if gradient-norm logs show the j = K or j = 1 terms dominate).

**K = 12 calls** (owner 2026-11-16). At extraction call c the time is j = K+1−c; the last call (j = 1) reveals everything left.

**Two passes (S1 Algorithm 1).** With probability p_sm = 0.8 (READ S1 App. C.3; GUESS whether 0.5 as in S1's fine-tuning is better here) a detached first pass at x_j with no soft input gives m (circuit marginals for every hidden field of the slots with rows, §B6); the attached second pass at x_j reads the soft mask built from m. Otherwise the attached pass reads no soft input. The loss is on the attached pass only.

### B4. Reverse step, reveals, and learned re-masking

Per call c = 1..K (j = K+1−c), per trajectory:
1. **Pass.** One denoiser + circuit pass at the current state: revealed fields as hard evidence, hidden fields with soft masks from the previous call (none at c = 1) — S1 Algorithm 2 and the IBM sampler (`algo.py:279`, READ). Record the call's readout (§B7).
2. **Joint draw.** If j > 1, draw one complete document X̂ from the circuit conditioned on the revealed fields: root, count, slots, bytes — the existing joint sampler (READ `joint_circuit.rs:2384–2454`). X̂ agrees with every revealed field.
3. **Reveal count.** Each hidden field is marked for reveal with probability 1/j independently (indexed generator). Let n = (revealed predicted fields) + (newly marked). Inside the bound this would reveal the marked fields with values X̂_f (PROVEN §A1).
4. **Learned re-masking (owner 2026-10-19).** Give every revealed predicted field the score log P_θ(v_f | all other revealed fields, soft masks) — the exact leave-one-out conditional of the current call's circuit (S2 App. D.1 Eq.(15), READ) — and every hidden field of a slot below C* (positive in X̂) the score log P_θ(X̂_f | revealed fields) (its marginal at this call). The count moves only by the marks, as in the masked reverse: every marked hidden field at or above the lower limit L and below C* is revealed with X̂_f (its slot is positive, so the lower limit becomes L′ ≥ L), and the lowest slot e in [C*, U) with a marked field (inside the set or beyond it) is revealed EMPTY with its marked fields, which implies every slot above e (§A9). The revealed fields of slot L′ − 1, which hold the lower limit, stay, as do the revealed fields above them that e does not imply (the EMPTY that holds U). The places left of the n are filled in score order, a revealed value first on equal scores, from the other revealed fields and the hidden fields of slots below L′; revealed fields left out are re-masked. The next state reveals n fields unless the candidates run out. The selected set is always jointly consistent, because every value is part of the single draw X̂ (PROVEN §A7). *Why the count follows the marks (owner/Main 2026-11-20):* a draw that commits a count limit with per-call probability a when it says "C > s" and b when it says "C ≤ s" ends with P(C > s) near p·a / (p·a + (1−p)·b) instead of p unless a = b, and score competition makes a ≠ b. On the toy law of T2 with the exact denoiser, one EMPTY at C* scored log P(C ≤ C*) against the per-value scores of positives (2bcdfa3) moved the count law to large counts (P(C = 2) 0.200 → 0.146, P(C = 3) 0.737 → 0.796, z ≈ 19, MEASURED); offering every EMPTY-region field scored log P(C ≤ slot) ≈ 0 (before 2bcdfa3) made EMPTY take most places (MEASURED at step zero on 3 documents: 67% of chosen reveals EMPTY/⊥, 56% dropped as implied), which moves counts towards small. Re-masking the field that holds the lower limit is itself a value-dependent count move: without that field staying the toy count law moved to small counts (P(C = 3) 0.605, MEASURED by a throwaway simulation of the same toy). With the rule above the toy count law is kept (T2 under selection); confidence still orders the fields of positive slots, whose values inform the count only through their correlation with it.
   - *What is learned:* the conditionals that rank the fields — the same circuit and potentials trained by the masked objective; no new parameters, no constant beyond K.
   - *From what signal:* the masked objective itself trains P(x_f | others) whenever f is hidden and the others revealed; every reveal pattern has positive probability at every interior time (PROVEN §A7), so the conditional queried for re-masking is one the objective trains.
   - *Exposure without the own-state target:* training never shows model draws; ReMDM shows a masked-trained denoiser serves a re-masking sampler without retraining (READ ReMDM §3.2, §4). What training does not cover is a revealed *wrong* value among the others; that gap is measured by D9's wrong-state recovery check, not hidden.
   - *Outside the bound:* a value-dependent choice breaks the exactness that a perfect model would have (PROVEN §A7: only value-independent re-masking, ReMDM's σ, keeps the marginals). This is the same status as S1's and S2's confidence- and δ-based unmasking (READ S1 §2.2, S2 §5).
5. **Next soft masks.** m for the next call = this call's circuit marginals for every hidden field of the slots with rows (incl. phase-two slots, §B6).
6. **Call K (j = 1)** reveals every remaining field from X̂ (completing the generative sample); the readout uses the call's circuit, not this sample.

Rejected alternatives:
- *Codpula δ (Eq.(12)) to decide what to reveal together.* δ exists to keep a *factorized* proposal from committing dependent tokens together (S2 §1, §5, READ). Here proposals are one joint draw from the circuit over the whole document, so a revealed subset already has the model's joint law; a δ-based choice depends on the draw and would bias it (PROVEN §A7). δ is kept only as a reported diagnostic per call (cheap: the leave-one-out queries above plus singleton marginals).
- *ReMDM σ schedules (cap, rescale, conf).* Need a constant (η_cap, η_rescale) chosen by tuning (READ ReMDM §4.1); its value cannot be learned from the bound, whose optimum is σ = 0 (READ ReMDM Eq.(9)). Rejected for the owner's "learned, not a fixed rule".
- *Confidence-ordered reveal without re-masking* (S1 §2.2): leaves revealed values absorbing, against D2.
- *Uniform-noise corruption in training* (S1 §2.2 cites GIDD; would show wrong revealed values in training): changes the forward process and needs a new bound; not in S1 or S2 (GUESS: revisit only if the wrong-state recovery check fails).

### B5. Partial labels (~92% of documents)

**Exactness (PROVEN §A6).** For any set O of the model's own variables with gold values and the rest U never observed, put O through the masked forward process and keep U hidden at every time; the objective J_O = Σ_j E[−log P_θ(x_0,R^O_j | x_j)] (each step scores only O-fields revealed at that step, with U and the other hidden fields summed) satisfies −log p_θ(x_0,O) ≤ J_O + |U| log K, with J_O = −log p_θ(x_0,O) exactly when the model is order-consistent (the same condition under which the complete-data masked bound is exact). The constant |U| log K does not depend on θ. No value of U is ever drawn, shown or scored: no invented completion and no entropy term for unknowns.

**What O is on this data.** The labelled facts of a partial Re-DocRED document are not a sub-assignment of the complete document's slots: under the fixed source order, unlabelled facts can sort between them (READ `true_soft_diffusion_design.md` §24.1, "Partial documents"). The design keeps the placement already approved on 2026-11-19: the L labelled facts on slots 0..L−1 in their own source order, slots ≥ L unknown, C ≥ L (READ §24.2). Under the masked process this placement *is* a sub-assignment event, so J_O is the exact masked bound of that event — an improvement over §24.2, which was not a bound and trained on states the extraction chain never reaches (READ §24.2 "What this is"); here the training state (some labelled fields revealed, the rest hidden) has positive probability under extraction's chain (PROVEN §A7). What remains a re-statement rather than the observation itself: the placement (the true observation is "the complete sorted list contains these facts as a subsequence"). Rejected: the exact subsequence event — its probability is a tractable dynamic programme over slots and matched facts (GUESS O(Z·Q·L)), but the masked forward process needs to know which slot holds which fact, so it would need a variational draw of positions with its own entropy term (a completion of positions).

**Loss.** Partial: K/N · [−log P_θ(x_0,R^O_j | x_j, m)] + (1/N) log r over alias alternatives (r over mention choices of labelled facts only, drawn from the frozen all-hidden circuit conditioned on the observed event and C ≥ L). Exhaustive: the same with O = all fields of all slots (C known), as in §B3. Count-specific parameters (κ's own weights) take gradient only on exhaustive documents (H050, kept).

**What remains unidentified.** From partial documents alone: the existence and number of unlabelled facts (C beyond C ≥ L) and the missingness mechanism — the labels are what annotators found, not a random subset, so P(fact labelled) and P(fact true) differ (GUESS: the main remaining source of low recall). The ~8% exhaustive documents carry the count and the "no other fact" information (READ §24.2, H050). Exhaustive documents: spare slots are EMPTY, scored by the count node's tails like any revealed field.

### B6. The number of facts

**Rule.** The count stays the circuit's count node κ_θ(C | z, state) with prefix slots (READ §23 "model and normalisation", kept). It is not a separately masked field: C = min{i : slot i is EMPTY} is a function of the relation fields, so revealing relation fields reveals it (PROVEN §A9). Count evidence: revealed EMPTY at e ⇒ C ≤ e (an upper limit U = smallest such e, passed to the count node); revealed positive at i ⇒ C > i (through slot i's positive leaf). The existing log-domain tails P(z, C > i), P(z, C ≤ i) carry this unchanged (READ §23, H050 tails).

**Rows (what replaces births and removals).** A slot gets a denoiser row at a call iff it is below U and has a revealed field or a soft mask; this is a function of the state, never of the gold count (no leak). Phase two stays: after the count draw C*, slots without rows below C* get leaves computed from the rows (existing §23 item (5) machinery); in training, phase two computes leaves for target slots without rows. At call 1 and at j = K there are no rows; the count network and phase two do all the work. Nothing is born or removed: a slot is hidden until one of its fields is revealed, and a revealed EMPTY at e removes nothing — it states C ≤ e, which re-masking can undo.

**Count network input.** Its three-number state summary (`count_network.rs:27`, Gaussian count observation) becomes [log(1 + lower limit), log(1 + min(U, Q)), fraction of relation fields revealed among rows] (GUESS: these columns start at zero weight after migration, §D).

Rejected: count as its own masked field (redundant with the relation fields; GUESS an early count reveal could help planning — measurable later); the Gaussian count field with materialisation by its posterior mode and the fixed prior π₀ (deleted).

### B7. Readout

**Carries over unchanged:** inclusion probability P(g ∈ X | state) under each call's circuit with its count node, averaged over R = 4 trajectories in probability space, and the expected-F1 output size (READ §24.3). The count law now includes the count evidence from revealed relations (same API, conditioned law).

PROVEN §A8: under an exact chain the trajectory average of a call's inclusion probability is an unbiased estimate of the model's marginal P(g ∈ X | source) at every call (tower property). Hence call 1 (all hidden, exact, no Monte Carlo error) already gives the marginal an exact joint model would have; later calls can only improve through the network's use of revealed values and soft masks (the circuit's coupling is limited by 16 roots × 64 states). GUESS: this is where any first→last gain comes from, as in the Gaussian design.

At late calls revealed positive slots give inclusion probabilities near 1, so the four-trajectory mean is coarse (steps of ¼ plus the hidden fields' share); the Gaussian design had the same at j = 1 (20–30 nats of evidence per field, READ §7 line 300). D9 reports every call; R is re-set from the logged trajectory variance (§24.3).

**D9 first and last call** reports unchanged, plus one diagnostic: at the last call, the gold log-probability under the two-pass rule (first pass at the same state) beside the one-pass value, measuring the D6 mismatch of §0 item 5 (one extra pass at one call).

### B8. D1–D10

| | Status | Note |
|---|---|---|
| D1 Immutable source | kept | Diffusion acts on annotation fields only. |
| D2 | reworded (§0.1) | "Soft-masked state (S1): every unsupplied field is hidden or revealed; a hidden field's input is (1−λ)E_MASK + λΣ m(v)E(v) over the full legal support with λ from S1 Eq.(3); supplied fields are revealed and fixed; a revealed predicted value can be re-masked at any later call, so none is an absorbing commitment." |
| D3 | changed (§0.2) | "The denoiser's input is the soft-masked state; the circuit conditions exactly on revealed fields and is fresh at every call." |
| D4 | restored/reworded (§0.3) | Training masks gold, uses a detached first pass at the same state, scores the fields revealed by the step; partial documents: labelled fields masked, unlabelled hidden throughout. |
| D5 | reworded (§0.4) | Reveals at the masked rate, learned re-masking, K = 12. |
| D6 | kept with the named mismatch (§0.5) | Same supports, hard evidence and soft-mask path in training and extraction. |
| D7 Slots see each other | kept | All rows read each other through the existing graph and shared root. |
| D8 Circuit decides | kept | Readout and expected-F1 decision unchanged. |
| D9 | kept + one diagnostic | §B7. |
| D10 Cost | kept | §C cost lines. |

## C. Comparison with the current Gaussian design

| Point | Soft-masked (this design) | Gaussian (`true_soft_diffusion_design.md`) |
|---|---|---|
| Training bound, complete data | Exact step KL (§A1), bound exact for an order-consistent model; two-pass extractor covered exactly (§A5); the one-pass extractor (S1 Algorithm 2) is outside the proof. PROVEN. | Component-domination bound C(X) per step, loose by a measured gap (READ §6.1–6.2); self-conditioning has only a local inequality (READ §7 line 285). |
| Partial labels | Exact masked bound of the projected event, no completion of unknowns, training states reachable at extraction (§B5). PROVEN. | Projected observed-event task: not a bound, states unreachable at extraction (READ §24.2). |
| Fit with the circuit | S2's own setting: visible fields as indicator evidence (READ S2 Eq.(22)). | Soft likelihood evidence, exact and tractable (READ §7 line 300), but not S2's setting. |
| Revision | Learned re-masking, outside the bound (§B4, §A7). | Every field revisable at every call *inside* the bound (Gaussian bridge). |
| Train/extraction mismatch | Soft mask from same state vs previous call (§0.5); revealed wrong values never seen in training. | Self-conditioning surrogate; model-drawn clean values bridged at extraction, gold in training (READ §7). |
| Cost per update (denoiser+circuit passes per document) | 1 detached all-hidden (auxiliaries, alias completion) + 0.8 detached first pass + 1 attached = 2.8; one backward. GUESS for timing. | 1 detached all-hidden + ≈0.46 detached self-conditioning + 1 attached ≈ 2.5 (READ §7 step 5). |
| Cost per extracted document | 12 calls × R = 4 trajectories + phase-two extensions (unchanged count); plus leave-one-out circuit queries per call (no denoiser). | Same 12 × 4 + phase two. |
| Numerical risk | Indicator evidence; no schedule solver, no f32 Box–Muller, no log-simplex round trip; −∞ only for impossible events, which draws cannot produce. | 20–30 nat evidence per field, finite Box–Muller approximation, solver residuals (READ §4.2, §13). |
| Code (GUESS estimates, §D) | Deletes ≈ 1,900–2,300 lines, adds ≈ 800–1,000. | — |
| Literature on discrete data | S1: SM beats binary masking at equal passes (Tables 1–3) and beats CADD, a Gaussian-augmented masked process, on MAUVE (App. D Table 13); S2: joint circuit gains largest at many tokens per step (Tables 1–2); ReMDM: re-masking improves masked samplers without retraining (§4, Fig. 3). READ. | S1 App. D cites Zhou et al. (2025): continuous models' reachable trajectories are a superset of masked ones' (READ only through S1's summary). |
| Measured on this task | None yet. | Harmful or flat first→last refinement and F1 stall recorded (READ §14 "Recorded negative refinement evidence", §6.6, H049 killed §23). |

**What the Gaussian design does better.** Every field always carries a true noisy observation of gold, so information arrives gradually for every field at once; the evidence factor is the exact likelihood with no learned strength; revision of every field is part of the reverse process and of the bound, with no heuristic. Each of these is real (READ §5, §7).

**Choice for this task and data.** Soft-masked. Reasons: (1) it is what the owner asked for (2026-11-19); (2) 92% of the data is partly labelled and only the masked process gives an exact bound there without completing unknowns (§B5); (3) it is S2's setting for the circuit; (4) it deletes the most fragile code. GUESS on extraction quality — not measured.

**What would have to be true for the Gaussian design to win.** Most extraction errors would have to be early wrong reveals that learned re-masking fails to undo (seen as a failing wrong-state recovery check and first→last F1 falling where the Gaussian run's rises), *and* the partial-label surrogate would have to cost less than that, e.g. if exhaustive documents dominated the gradient.

## D. Migration and work packages

### D1. Carries over unchanged

Gradient fixes of `diffusion-basis`; Eq.(9) intrinsic dual-flow with the chain-weight scaling (`05a2b31`); fixed gold source order (§24.1); count learning from exhaustive documents only (H050); inclusion readout and expected-F1 decision (§24.3, `fact_inclusion`, `extract::decision`); trajectory averaging; the source encoder, graph, pointer heads, circuit, count node and count network weights; speed fixes (`9aba8ba`, `561c0ab`, `4495535`, `3b2c55e`, `7185ce3`); converter entry point `convert_bundle`; auxiliaries (source-false, partial-negative, coverage, evidence-span, alias, duplicate) with their masks; the all-hidden detached pass; alias completion `complete_counted` for exhaustive documents.

### D2. Interfaces fixed up front (so packages build in parallel)

All in `crates/dre-relations` unless noted; WP1 lands these signatures first (with `todo!`-free minimal bodies that compile), the other packages code against them.

- `field_state::MaskedState` replaces `FieldState`. Per owner, per field: `Option<usize>` canonical revealed value and a `supplied` flag. Constructors: `hidden(plan, domains, reference, labels, no_relation)`, `revealed(plan, domains, reference, labels, no_relation, assignments: &[Option<FieldAssignment>], reveal: &[[bool;5]])`, `with_supplied(…)` (unchanged semantics), `reveal(&mut self, owner, field, value)`, `remask(&mut self, owner, field)`, `with_soft_mask(SoftMask)`. Accessors: `revealed_mask() -> Tensor<3,Bool>`, `revealed_indices()`, `canonical_conditioning()` (revealed + supplied, as today), `count_limits(owner_document) -> (lower, upper)`, `rows() -> &[bool]` (replaces `materialised()`).
- `triplet_head::SoftMask` (renamed `SelfCondition`; same tensors: relation probabilities incl. EMPTY, endpoint token/byte positive masses) plus canonical entropies per field. `TripletStep::soft_mask() -> SoftMask` (renamed `self_condition`).
- `TripletDenoiser::step(plan, slots, cache, context, relations, domains, state: &MaskedState, reference, supplied_spans)`; `step_with` and its `previous` argument are deleted. New parameters `soft_mask_relation: [Param<Tensor<1>>; 3]`, `soft_mask_endpoint: [Param<Tensor<1>>; 3]`.
- `TripletStep::revealed_event_nll(gold: &JointGoldEvents, bytes) -> Tensor<1>`: existing `document_raw_event_nll` with conditioning = the state's revealed fields and the count upper limit (WP2 makes the count limit an input of the count node).
- `TripletStep::leave_one_out_log_probabilities(state) -> Vec<[Option<f64>;5]>` (WP2).

### D3. Work packages (disjoint files)

**WP1 — State and denoiser input** (worker A). Files: `crates/dre-relations/src/field_state.rs` (rewrite to `MaskedState`; delete Gaussian Y/log Z, `corrupt`, `bridge`, `transition`, `gaussian_affine`, time features, the GPU parity block), `triplet_head.rs` (query: revealed → value embedding, hidden → soft mask with λ Eq.(3); delete `time_input`/`time_output`, `previous_*` projections, `relation_state_evidence`/`endpoint_state_evidence` switches; revealed fields through the exact path), `diffusion_process.rs` and `gpu_diffusion_noise.rs` (delete), `count_field.rs` (delete `CountState`, Gaussian count bridges, materialisation; keep `CountLaw`/`CountRandom` only if `src/extract/count_score.rs` still needs them, else delete), `lib.rs`, `triplet_head_tests.rs`, `count_field_tests.rs` (delete), `graph_attention_tests.rs` (state construction only). Tests T7, T8 (state part).

**WP2 — Circuit queries** (worker A, after WP1's signatures). Files: `count_node.rs`, `triplet_count.rs`, `count_node_tests.rs`, new `leave_one_out.rs` (+ tests). Count upper limit from revealed EMPTY and lower limit from revealed positives as count-node inputs (replacing the count observation evidence L_c); revealed-event NLL with Eq.(9) flows (positive channel: event + revealed conditioning; negative: revealed conditioning only — the existing conditioning/event split); alias-alternative completion for partial documents in `triplet_count.rs` (`complete_counted` with C ≥ L instead of C = L: draw root and one alternative per labelled slot, never a suffix, return log r); exact leave-one-out conditionals (one forward–backward per slot chain plus prefix/suffix products over the count node, or batched evidence evaluations as S2 App. D.1). Tests T1, T3, T5, T8 (count part).

**WP3 — Training** (worker B). Files: `src/train/production_triplet.rs` (`rollout`: per-field u_f draws, x_j and R_j, alias completion on both document kinds without unknown completion, first pass with probability p_sm, attached pass, loss K/N·revealed-event NLL + (1/N) log r; delete forward pair, bridges, births/removals, self-conditioning coin, projected-state code), `production_count.rs`, `production_count_tuples.rs` (state type only), `count_network.rs` (summary semantics, format bump), `production_query.rs` (metrics: j, |R|, revealed fraction, mean λ and entropy per family, first-pass share), `src/config.rs` (delete Gaussian schedule/grid identities and state-evidence switches; add `soft_mask_probability = 0.8`, `soft_mask_learning_rate = 1e-2`; new objective/policy identity), `production_triplet_tests.rs`, `production_diffusion_smoke_tests.rs`, `production_update_replay_tests.rs`. Tests T1 (Rust side), T3 (Rust side), T4 (training half).

**WP4 — Extraction and evaluation** (worker C). Files: `src/extract.rs`, `src/counted.rs` (reverse call: pass, joint draw, Bernoulli reveal marks, re-masking selection, next soft mask; delete births/removals and count bridges), `src/extract/steps.rs`, `src/extract/count_score.rs`, `src/extract/tests.rs`, `src/counted_tests.rs`, `src/eval/loss_stages.rs`, `src/eval/modes.rs` (D9: two-pass last-call diagnostic, per-call λ/entropy, re-masked count, δ diagnostic; delete Gaussian sampler-comparison statistics that no longer exist). Re-masking (step 4 of §B4) needs WP2's leave-one-out; until then the loop runs steps 1–3, 5, 6. Tests T2, T4 (extraction half), T6.

**WP5 — Checkpoint migration** (worker C). Files: `src/train/checkpoint_conversion.rs`, `checkpoint_conversion_tests.rs`, `checkpoint_conversion/capacity.rs` (if touched), `checkpoint_bundle.rs` (drop schedule/grid hashes; new mechanism identity), `src/bin/convert_bundle.rs`, `production_checkpoint.rs`. Test T9.

**WP6 — optional circuit unary on the soft mask** (only if Main/owner decide, §0 item 2). Files: `triplet_head.rs` after WP1 lands; κ per family initialized 0, logged.

`config.rs` belongs to WP3; WP4/WP5 ask WP3 for any field.

### D4. Checkpoint migration

One converter output identity `soft_masked_v1` from two stored inputs:
- **Gaussian run's latest** (current native bundle): delete `time_input`, `time_output`, `previous_relation`, `previous_subject`, `previous_object` and their Adam moments; drop schedule/grid hashes and the state-evidence switches from config; add the six λ scalars (S1 initialization, zero moments, clock 0); count network: keep weights, set the three summary input columns to zero and their moments to zero, bump format; keep every other tensor, moment and clock byte-for-byte; clear best/latest validation F1 (new selection identity); keep data cursor, consumed tokens and learning-rate schedule. Write a retained/removed/initialized manifest.
- **7992** (stored pre-count form): the existing pre-count conversion first (READ §24.3 "Bundles"), then the step above. No separate path.
Never mutate the source bundle; write a new directory (READ §9 "Saved-state migration", kept).

### D5. Tests

- **T1 Masked bound on a toy law** (CPU, f64, enumeration): 2–3 slots, supports 3–4, count node with 2 roots, K = 4 and 12. Check (a) the step KL computed by enumerating q(x_{j−1}|x_j,x_0) against the joint reverse equals E_R[−log P(x_0,R | x_j)]; (b) with P_θ = the toy posterior, Σ_j of the enumerated expectations equals −log p(x_0); (c) with a perturbed P_θ, it is ≥ −log p_θ(x_0) of the generated law; (d) the sampled estimator (uniform j, weight K, drawn u) averages to the enumeration within 3 SE.
- **T2 Reversal**: K-call reverse with the exact toy denoiser and no re-masking regenerates the toy law (histogram, worst |z| < 4).
- **T3 Partial-label exactness**: on the toy law with O ⊂ fields, J_O (U hidden throughout, enumerated) equals −log p(x_0,O) for the exact model and J_O + |U| log K ≥ −log p_θ(x_0,O) for a perturbed one.
- **T4 First-pass consistency**: the first pass in training and the two-pass rule in extraction produce identical soft masks on the same state (same function, bitwise on CPU); one-pass vs two-pass last-call gold log-probability reported.
- **T5 Leave-one-out** conditionals equal enumeration (root, count node, aliases, supplied spans).
- **T6 Re-masking step**: the next state's revealed set is jointly possible (P > 0) and its size has the Bernoulli law; supplied fields never re-masked.
- **T7 Input**: revealed field input equals the value embedding; hidden with ω_s → 0 equals E_MASK; soft mask uses full support; λ matches S1 Eq.(3).
- **T8 Count evidence**: revealed positive at i ⇒ P(C ≤ i) = 0; revealed EMPTY at e ⇒ every slot > e EMPTY with probability 1; rows never depend on the gold count.
- **T9 Conversion**: retained tensors and moments exact; removed list exact; new scalars at their initial values; 7992 path and latest path both load.
- **M1 GPU** (milestone below).

### D6. Order of work and first milestone

1. WP1 signatures (D2) compile — day 0, worker A; WP3, WP4, WP5 start against them.
2. WP1 body + WP2 count limits and revealed-event NLL (worker A); WP3 rollout (worker B); WP4 reverse loop without re-masking + WP5 converter (worker C).
3. **Milestone M1: "the model trains one update and extracts one document with soft masking on the GPU"** — from the converted Gaussian latest: one optimizer update with the masked objective and two-pass soft mask (finite loss, finite Eq.(9) flows, nonzero gradient on the λ scalars), then one document extracted with 12 calls, soft masks and the expected-F1 readout. Tests T1, T4, T7, T8, T9 pass on CPU before M1.
4. WP2 leave-one-out + WP4 re-masking (T5, T6); D9 diagnostics; T2, T3.
5. Training resumes on the GPU (owner's existing cadence and validation; first/last call reports from the first validation).

Estimate (GUESS): lines removed ≈ 1,900–2,300 (Gaussian schedule and noise ≈ 380, field-state Gaussian parts and GPU parity ≈ 700, count Gaussian field and tests ≈ 250, births/removals and forward pair in training/extraction ≈ 400, time MLP and self-conditioning projections ≈ 80, Gaussian diagnostics and tests ≈ 300); added ≈ 800–1,000 (masked state ≈ 250, λ and query ≈ 60, count limits and leave-one-out ≈ 250, training draws and loss ≈ 150, reveal/re-mask loop ≈ 150, tests ≈ 300 incl. the toy enumerations).

## Appendix

### A1. Exact step KL for a joint denoiser

PROVEN. Take the masked forward process with reveal times u_f (§B3) and the reverse p_θ(x_{j−1}|x_j) = Σ_X P_θ(X|x_j) q(x_{j−1}|x_j, X), where q(x_{j−1}|x_j, X) reveals each hidden field of x_j independently with probability r_j and value X_f, and P_θ(·|x_j) puts mass only on X agreeing with the revealed fields of x_j. Under q(·|x_j, x_0) and p_θ(·|x_j) the reveal set R is drawn by the same independent coin flips, independent of the values. For a given R, q puts mass π(R) on x_{j−1} = (x_j with R set to x_0,R), and p_θ puts mass π(R) P_θ(X_R = x_0,R | x_j) on it. Hence
KL(q(·|x_j,x_0) ‖ p_θ(·|x_j)) = Σ_R π(R) log[π(R)/(π(R) P_θ(x_0,R|x_j))] = E_R[−log P_θ(x_0,R | x_j)].
At j = 1, r_1 = 1 and R is every hidden field. Linear schedule: r_j = 1/j.

### A2. The masked bound, its tightness, and the weights

PROVEN. The ELBO with prior p(x_K) = all hidden (a point mass, KL zero) is −log p_θ(x_0) ≤ L(x_0) = Σ_{j=1}^K E_{x_j}E_{R_j}[−log P_θ(x_0,R_j|x_j)]. Writing the path by reveal times τ: p_θ(x_0, τ) = P(τ) Π_j P_θ(x_0,R_j | z_j(τ, x_0)) and q(τ|x_0) = P(τ), so L(x_0) = −log p_θ(x_0) + KL(P(τ) ‖ p_θ(τ|x_0)). If P_θ is order-consistent (its chain-rule products agree for every reveal order, e.g. P_θ equals the conditionals of one joint law), the product is p_θ(x_0) for every τ, the posterior on τ is the prior, and L is exact. Since P_θ(x_0,R|x_j) ≥ P_θ(x_0,M_j|x_j) (R ⊆ M_j, marginalization), L ≤ Σ_j E[−log P_θ(x_0,M_j|x_j)], the K×CE form; and with a uniform j estimator both carry the factor K. In the limit where P_θ factorizes across fields, E_R[−log P(x_0,R)] = r_j Σ_{f∈M_j} −log P(x_f) = (1/j) Σ, so K·(1/j) = 1/t with t = j/K: S1 Eq.(2)'s weight. S2's Eq.(7) scores the joint of all masked positions with w = 1/t and is tied to the ELBO only through the block-length factor L (READ S2 App. E Eq.(19)–(21)); it is not an exact step term.

### A3. Properness

PROVEN. For fixed x_j, E_{x_0~q(·|x_j)} E_R[−log P(x_0,R|x_j)] = E_R[CE(q_R, P_R)] where q_R, P_R are the marginals on R; each term is minimized by P_R = q_R, simultaneously achieved by P = q(·|x_j). R = M_j has positive probability (r_j^{|M_j|} > 0), so the full joint is identified: the minimizer is unique on the support.

### A4. The masked posterior does not depend on time

PROVEN. Reveal times are drawn independently of values, so given which fields are revealed and their values, q(x_0,M | x_j) = q_data(x_0,M | x_0,revealed): neither j nor the pattern of the other hidden fields carries information beyond the revealed values. The Bayes denoiser needs no time input. On partly labelled documents, U is hidden at every j; with a time input the network could learn "hidden at low j ⇒ unlabelled", a cue that does not exist at extraction.

### A5. Soft mask from the same state; sufficiency; double counting

PROVEN. (i) If m = g_θ̄(x_j) (first pass, any fixed parameters θ̄), P̃_θ(X|x_j) := P_θ(X | x_j, m(x_j)) is a normalized law that is a function of x_j; A1–A3 apply to P̃, so the loss is the exact bound of the generative process that runs the first pass and then the second at every call, for parameters (θ, θ̄). With stop-gradient on m the update is the partial gradient in θ at θ̄ = θ (S1 App. C.3 found no gain from the full one, READ). An explicit unary u_f(v) = m_f(v)^κ inside the circuit, renormalized, is still a function of x_j, so (i) holds with it.
(ii) Sufficiency: the forward process is Markov and absorbing, x_{j+1}, …, x_K are functions of (x_j, the extra masks drawn after j) with those masks independent of x_0 given x_j's revealed set, so q(x_0 | x_j, …, x_K) = q(x_0 | x_j). Any m computed from the history is a function of (x_j, …, x_K, source) and cannot change the Bayes denoiser; the population optimum of P_θ(X|x_j, m) is q(X|x_j) for any m.
(iii) Double counting: if m = q(·|s) is already the calibrated posterior given information s and the second pass sees the same s, then q(x|s) m(x)^κ / Z is calibrated only for κ = 0 (it equals q(x|s)^{1+κ}/Z, a sharpened law unless κ = 0). This is the 2026-10-30 to 11-11 situation.
(iv) One pass per call (S1 Algorithm 2): m comes from the pass at x_{j+1} that itself read m from x_{j+2}, …; the reverse kernel depends on the whole history. The ELBO is still valid for such a kernel (the forward is Markov), but its training needs m computed by that recursion along the forward path (≈ K/2 detached passes per example). S1's two-pass training does not do this; that is the named mismatch.

### A6. Partial labels: unlabelled fields hidden throughout

PROVEN. Let U be fields never observed. Choose the variational path q(τ) = P(τ_O) · 1[τ_U = 1] (U revealed only at the last step, values summed). Generative reveal times are independent of values, so p_θ(x_0,O, τ) = P(τ) Σ_{x_U} Π_j P_θ(x_{R_j} | z_j) and, with U hidden until step 1, the U-values never enter the conditioning before the last step, where they are summed. ELBO = E_q[log p_θ(x_0,O, τ) − log q(τ)] = −J_O + log P(τ_U = 1) = −J_O − |U| log K (P(u_f = 1) = 1/K). Hence −log p_θ(x_0,O) ≤ J_O + |U| log K. For an order-consistent model p_θ(x_0,O, τ) = P(τ) p_θ(x_0,O) for every τ, the posterior on τ is the prior, the gap is KL(q(τ) ‖ P(τ)) = |U| log K exactly, and J_O = −log p_θ(x_0,O).

### A7. Reveal patterns, consistency of re-masking, and why it is outside the bound

PROVEN. (i) For 1 ≤ j ≤ K−1, every subset of fields is the revealed set of x_j with probability (1−j/K)^{|S|}(j/K)^{F−|S|} > 0. (ii) The candidates in §B4 step 4 are values of the single draw X̂, which agrees with every revealed field; any subset of a positive-probability complete assignment has positive probability, so the next state is jointly possible. (iii) With an exact model and a state drawn from the chain, a re-masking rule independent of the values (ReMDM's σ) keeps the forward marginals (READ ReMDM Theorem 3.1); a rule that depends on values does not in general: e.g. one field, re-mask v with probability 1 − P(v) and redraw from P gives T(v→v′) = (1−P(v))P(v′) + 1[v′=v]P(v), whose stationarity Σ_v P(v)T(v→v′) = P(v′) holds only if P(v′) = Σ_v P(v)². The same argument covers δ-based selection, which depends on X̂.

### A8. Readout under the chain

PROVEN. For any call, E_{x_j}[P_θ(g ∈ X | x_j)] = P_θ(g ∈ X | source) when x_j is drawn by the exact chain (total probability over the chain's state). The trajectory mean is an unbiased Monte Carlo estimate of it; at call 1 the state is fixed (all hidden) and the value is exact.

### A9. Count from relation reveals

PROVEN. Under the count node, slot i is EMPTY iff i ≥ C (READ §23). Revealed EMPTY at e ⇒ C ≤ e ⇒ every slot > e is EMPTY with probability 1; revealed positive (relation, or a non-⊥ endpoint) at i ⇒ C > i. Hence the count's evidence is the interval (max positive index, min EMPTY index], computed by the existing log-domain tails with the upper limit as an input; slots above the upper limit need no rows and contribute nothing beyond the limit.

Consequence for §B4 step 4: in a joint draw X̂ with count C*, revealing any field of a slot ≥ C* reveals that slot EMPTY, and the lowest such slot e implies every field above it. The masked reverse reveals EMPTY at the lowest marked slot from C*, so its count limits move by value-independent marks; §B4 step 4 does the same and costs one place per marked field of e.
