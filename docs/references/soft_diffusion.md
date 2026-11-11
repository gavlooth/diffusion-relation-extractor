# Soft-masked annotation diffusion: sources, contract and history

Set by the project owner on 2026-11-11. The relation head is **soft-masked diffusion over annotation fields of an immutable source text**. The head in production on that date does not meet this contract (see "How the mechanism was lost"); it is to be replaced, not tuned.

`AGENTS.md` ("Diffusion contract") makes this file binding for every change to the head, its training objective, its extraction loop and their documents.

## Sources

| # | Source | What this project takes from it |
|---|---|---|
| S0 | Original specification, bootstrap commit `0e493054` `docs/SPEC.md` (73,767 bytes, SHA256 `5c4699b1…349e88`): §0.1, §0.2, §6.1–6.5, §8.1 | The task definition and the owner's locked requirements. §0.2: the owner's requirements come first, then the papers' mathematics, then labeled task adaptations; no agent may silently change the denoising target. |
| S1 | Hersche et al., *Soft-Masked Diffusion Language Models*, [arXiv:2510.17206v2](https://arxiv.org/html/2510.17206v2), §2.1 Eq. (2), §3.1, Eq. (3), §3.2 Algorithm 1, §3.3. Code: [IBM/soft-masked-diffusion-language-models](https://github.com/IBM/soft-masked-diffusion-language-models) at `8c3ec65872f6943ad366ffac877a0d6d8cffe29e` | Forward corruption of clean data; a still-masked position's input is `(1−λ)·mask + λ·Σ π_i v_i`; two-pass training on corrupted data (first pass without gradient, loss on the second); soft masking switched on with probability `p_sm`. |
| S2 | Shao et al., *Learning to Couple: Context-Adaptive Joint Denoising* (Codpula), [arXiv:2610.25723v1](https://arxiv.org/html/2610.25723v1), Eq. (7), (10), (11), §5 Eq. (12), App. E | The joint model of the masked variables given the visible ones, trained with `E_{t,x0,xt}[w(t)·log p(x0 | xt)]`; exact conditional queries; the dependence score δ between proposals. |

The head is **soft masking (S1) with the Codpula circuit (S2)** on the task of S0. No other paper defines it. S1 and S2 were re-read on 2026-11-11. The 2026-10-28 paper audit (local, `.agents/paper-audit/soft_diffusion.md` and `joint_circuit.md` in the main checkout) holds the line-level comparison of earlier code with these papers.

## Contract

Each property names its source. "Field" means one of a slot's five variables: relation, subject start, subject end, object start, object end. EMPTY is an ordinary relation value.

- **D1 Immutable source.** Diffusion acts only on annotation fields. Source bytes and token ids never change; every emitted span is a span of the source. (S0 §0.1, §6.1)
- **D2 Soft state, no binary mask.** Every field carries a distribution `Z_f` over its legal values and a visibility `ρ_f ∈ [0,1]`. User-supplied fields are exact with `ρ=1` and remain fixed. Every unsupplied field stays revisable until the last step; no predicted value becomes an absorbing commitment. (S0 §6.3, §6.5; owner 2026-10-30 "no binary masking, progressive soft"; owner 2026-11-11 "masking should be soft")
- **D3 The state is the input.** The denoiser's query for a field is `(1−ρ_f)·E_MASK,f + ρ_f·Σ_v Z_f(v)·E_f(v)`. The same state conditions the circuit as soft evidence whose strength is zero at `ρ=0` and grows with `ρ`; it is applied to the encoder-conditioned circuit of the current step, never by multiplying earlier posteriors. (S0 §6.3; S1 §3.1; owner 2026-11-02 "essential is evidence soft masking")
- **D4 Training denoises corrupted states.** Draw a noise level and corrupt clean annotation fields into soft distributions and visibility values; include detached first-pass predictions so the model learns to use its own uncertain answers. Optimize the clean target's conditional likelihood under the declared corruption and noise weighting. Only exactly supplied correct fields may be excluded from the prediction target; softened or wrong fields still need denoising. Drawing discrete corruption events internally does not introduce a binary mask into the model state. A model trained only on its own predictions from all-hidden inputs does not satisfy this contract. (S0 §8.1; S1 Algorithm 1; S2 Eq. (7))
- **D5 Reverse process.** Extraction starts with every unsupplied field hidden and runs K steps. Each step predicts fields through the joint circuit and updates their soft state. Visibility progresses toward a clearer answer but can decrease when the model revises it; no per-field monotonicity requirement. K is chosen from measured gain per cost. The initial proposal is damped marginal updates with `η=0.5` and K=4, not a paper-mandated constant. (S0 §6.5; S1 App. A)
- **D6 Same state interface in training and extraction.** Both use the same legal supports, soft mixtures, evidence and progress conditioning. Training includes states produced by the reverse process; measure the remaining distribution mismatch rather than assuming corruption alone covers every reachable state. Gold has no inference-only shortcut.
- **D7 Slots see each other.** At every step a slot's representation reads the other slots' current field states in the same document, so slots can avoid repeating a fact and can agree on entities. The shared document latent of the circuit stays. (S0 §6.4 B; owner 2026-11-11)
- **D8 The circuit decides the output.** Facts, EMPTY decisions and their scores come from the circuit at the last step, not a separate learned scorer. Report normalized event probabilities as probabilities and probability-derived ranking quantities, such as log odds against EMPTY, as scores. The circuit may be improved while preserving exact normalization and measuring held-out likelihood and extraction quality. (S2; owner 2026-11-11)
- **D9 Signature checks.** Every validation report shows first-step and last-step gold log-probability and F1, paired on the same documents. Measure the effect of revealing other fields on a fixed hidden target, not likelihoods of progressively smaller target sets. Include a synthetic dependency task and a cross-slot perturbation check. Missing refinement benefit is a defect to report, not evidence to hide: the corruption and reverse process define the mechanism; measured gain and cost determine its usefulness. Use the experiment protocol for decisions, not an invented requirement that both F1 and likelihood improve at every checkpoint.
- **D10 Cost.** Report training and extraction time, memory, and quality for each tested step budget. Choose K by end-to-end gain versus cost; an intermediate step can enable a later improvement even without an immediate gain.

Task adaptations that are part of the contract, not deviations: fields instead of text tokens; gold triples are assigned to slots before corruption; pointers into the source instead of a vocabulary; `Z` uses the full legal support (S0 §6.3) where S1 uses renormalized top-k.

## Owner decisions

| Date | Decision |
|---|---|
| 2026-10-13 | S0 is the specification to implement. |
| 2026-10-19 | Remasking (revision) is learned, not a fixed rule. |
| 2026-10-22 | The circuit follows S2 except necessary adaptations; 64 states; AdamW instead of the paper's EM-style update. |
| 2026-10-30 | No binary masking; progressive soft. |
| 2026-11-02 | Evidence soft masking is essential; feeding the tuple MLP back between rounds is not. |
| 2026-11-11 | Masking is soft. No final scorer; circuit improvements for likelihood are allowed. Slots should see each other. The production head is to be replaced by real diffusion. |
| 2026-11-11 | Remaining design choices are delegated: priority is a diffusion that works with progressive soft masking; add what has the best return for its cost. The choices made under this delegation are the "Baseline design" below. |

## Approved deviations

A property above may be dropped or weakened only by an entry here, written after the owner agreed to a plain statement of what the model stops doing.

| Date | Property | What the model stops doing | Owner's words |
|---|---|---|---|
| — | — | none | — |

## How the mechanism was lost

No single change removed diffusion; each step was approved as a mechanism swap and none was described by what the model would stop doing.

1. **2026-10-20 – 10-28.** Outcome-trained remasking and retained answers, then hard commitments for the five circuit fields. The 10-28 audit recorded that the head was "not the Soft-Masked Diffusion paper's decoder": circuit fields used hard masks, and their soft marginals were read out but not fed back.
2. **2026-10-29.** Whole-triplet redesign. Its design note set training to "full-domain gold likelihood every round under its own continuous evidence". From here no training example contains a corrupted gold state (D4 lost).
3. **2026-10-30, `3ad77fad`.** "Continuous evidence (soft top-1) replaces top-8 feedback and all remasking." The masked/visible field input, the energy head and the subset sampler were deleted. Feedback became each slot's own detached marginals with a learned signed strength (D2, D3 reduced to a path the model learned to ignore: strengths −0.04 for relations, about 0.3 for tokens at update 2682).
4. **2026-11-02, `19fe9f09`, `20b54e19`.** Candidate pools and a final tuple MLP that scores only after round ten; the graph between slots became self-only (D7, D8 lost).
5. **Documents.** `docs/SPEC.md` was rewritten to describe each new head; S0's §0.2 precedence rule, its reference list and `docs/references/relations.md` (which pinned the S1 code) left the tree, so later reviews had nothing to compare against.

Measured result on 2026-11-11 (production mean, 216 validation documents): gold log-probability per factor at round 1 equals round 10 within 0.1 nat; rounds take 54% of update time.

### Planning corrections (2026-11-11)

The first restoration draft added requirements the owner had not set: simultaneous statistically significant F1 and likelihood gains at every validation, and a monotonically rising likelihood while the target set shrank. Those are replaced by paired utility measurements on fixed targets, without weakening the owner's soft-mask, revision, slot-communication or circuit-output requirements. Other corrected assumptions: document averaging is not `1/t` weighting; endpoint joint masses need normalization before entropy; averaged weights do not imply matching optimizer moments; an initially zero interaction path is not working communication; a production continuation is not automatically a matched comparison. The automatic 192-update comparison is withdrawn from the plan. These are corrections to the draft, not approved departures from the owner contract.

## Baseline design (chosen 2026-11-11 under the owner's delegation)

The owner's invariants above are fixed. The following is the initial engineering proposal, to be checked through the pre-registered cheap tests in `PLAN.md` before the full implementation. Numerical settings are starting hypotheses, not additional owner requirements.

**State.** Reuse relation, four endpoint and byte marginal tensors. Convert positive-branch endpoint masses to a documented normalized representation with explicit inactive/EMPTY mass before taking entropy or mixing embeddings. Do not treat subprobabilities as categorical distributions. Preserve byte/endpoint consistency and the existing joint circuit; marginal state is an input to joint inference, not a replacement for it. Hidden fields have a legal-support uniform distribution and exactly zero visibility.

**Visibility.** Use learned confidence-dependent visibility, initialized to a slow-start progressive schedule. Constrain its scale to `[0,1]` and its entropy slope to be nonnegative; handle legal-support sizes zero and one explicitly. Condition the denoiser on the current continuous noise/progress value as well as the soft state, since identical uncertain states can occur at different steps. Reuse the existing step-conditioning projection where possible; do not assume entropy alone identifies progress. Exact equations and parameter initialization are frozen in phase 0 after the S1/S2 derivation.

**Denoiser input (D3).** `(1−ρ_f)·mask_f + ρ_f·Σ_v Z_f(v)·E_f(v)` inside the existing field projections. Start with full legal support, including inactive mass. Confidence can damp a blurred mixture but does not prove it harmless.

**Circuit evidence (D3).** Initial proposal: `log L_f(v) = κ_f·ρ_f·(Z_f(v)−1)`, with `κ_f=softplus(raw)` and an initial value of 3 nats. Apply this likelihood once to the current step's potentials and compute the corresponding weighted normalizer. Establish how inactive endpoint states contribute before coding. This kernel is a task adaptation, not an equation attributed to S1 or S2; compare its odds and gradients with direct finite enumeration in phase 0.

**Slots see each other (D7).** All slots in one document exchange current field-state representations. Start with all-to-all attention; measure at the observed maximum Q=2,048, not just small fixtures. A migration interpolation `v_self + γ·(attention−v_self)` can start at `γ=0` to preserve the old first-step calculation while learning the new path. This initialization does not yet satisfy effective cross-slot communication: a trained state perturbation must change another slot's output. Do not promise an optimizer-dependent change in `γ` per update.

**Step and advance (D5).** Predict circuit marginals `Ẑ`; damp the update `Z ← (1−η)Z + ηẐ`, initially `η=0.5`. Update visibility from progress, confidence and learned revision through the same state interface used during training. K=4 is the initial probe budget; compare K=1,2,4 before choosing deployment K. Supplied fields stay exact, and unsupplied fields can recover from a wrong, high-confidence prediction.

**Training (D4).** Use an all-hidden no-gradient pass for existing gold-to-slot matching, a no-gradient denoising pass from corrupted gold, and one gradient-bearing pass that sometimes consumes the first prediction. Start with S1's two-pass soft-masking scheme and `p_sm=0.5`; task-specific corruption must also expose wrong confident states. Freeze its distribution and weighting before measurements. Derive the loss estimator explicitly from the chosen noise distribution: per-document averaging is not equivalent to `1/t` weighting. Softened correct fields and wrong fields remain prediction targets. Preserve independently justified negative, coverage, evidence-span, alias and duplicate losses with their own target masks; do not suppress them with one blanket "shown triple" mask. Unannotated facts on partially labeled sources remain unknown, not EMPTY.

**Output (D8).** Pool circuit samples from the reverse steps, then evaluate each candidate under the last step's circuit. Use normalized event probability for reporting and event log-probability minus EMPTY log-probability for abstention/ranking where required. Derive slot aggregation and duplicate handling explicitly so repeated proposals do not inflate confidence. Keep tuple features only for the evidence-span head; remove the separate scoring output, pool replay and scoring losses.

**Signature report (D9).** Paired first/last-step extraction and gold likelihood; fixed-target reveal effects; recovery from wrong soft inputs; cross-slot sensitivity; latency and peak memory. These distinguish unused feedback, harmful feedback, poor calibration and expensive refinement.

**Production during planned work.** Do not change the existing run while finishing this plan. Future GPU probes use the runner's save/pause/resume procedure. Continued old-head training consumes compute and energy; keep it only when its marginal value exceeds that cost, not on the premise that idle GPU time is free.

## Enhancement candidates

From the owner's research-watch notes (2026-10-18 to 2026-11-10). Optional, not defining references or prerequisites. Verify each paper's exact mechanism before registering it; rank by the measured baseline failure and incremental cost, not a fixed implementation queue.

| # | Candidate | Source | Use here | Cost |
|---|---|---|---|---|
| 1 | Dependence-aware visibility | Measured Coupling, [arXiv:2611.08307](https://arxiv.org/abs/2611.08307); S2 Eq. (12); slow-start discussion, [arXiv:2611.07845](https://arxiv.org/abs/2611.07845) | Delay confidence where within-slot circuit conditionals disagree. Check whether slow start and change-frequency already solve the measured failure. Cross-slot effects pass through the denoiser and are not generally free circuit queries. | Additional circuit queries; measure their count and latency |
| 2 | Learned revision | PURL, [arXiv:2611.11551](https://arxiv.org/abs/2611.11551) | Extend the baseline's revisable state with richer own-trajectory training if confident errors persist; test timing rather than hard-code a mid-trajectory restriction from another task. | Extra detached passes |
| 3 | Top-k renormalized query mixture | S1 §3.1 | Test only if full-support mixtures blur useful hypotheses. Any approximation must preserve full-support circuit probabilities and allow discarded input candidates to return; otherwise it needs owner approval under D2/D3. | Small query cost; possible loss of useful alternatives |
| 4 | Skip settled slots | DUET, [arXiv:2611.09239](https://arxiv.org/abs/2611.09239) | Reduce later-step work only after checking that skipped slots can reactivate and still provide their current state to other slots and the document latent. | Potential saving; changes scheduling |
| 5 | Fewer steps by distillation | BCSM, [arXiv:2611.04279](https://arxiv.org/abs/2611.04279) | Only after K is chosen from measured gain per step. | Extra training loss |
