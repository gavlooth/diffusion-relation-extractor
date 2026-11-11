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
- **D2 Soft state, no binary mask.** Every field carries a distribution `Z_f` over its legal values and a visibility `ρ_f ∈ [0,1]`. Supplied fields are exact with `ρ=1`. Nothing is absorbing: any field stays revisable until the last step. (S0 §6.3, §6.5; owner 2026-10-30 "no binary masking, progressive soft"; owner 2026-11-11 "masking should be soft")
- **D3 The state is the input.** The denoiser's query for a field is `(1−ρ_f)·E_MASK,f + ρ_f·Σ_v Z_f(v)·E_f(v)`. The same state conditions the circuit as soft evidence whose strength is zero at `ρ=0` and grows with `ρ`; it is applied to the encoder-conditioned circuit of the current step, never by multiplying earlier posteriors. (S0 §6.3; S1 §3.1; owner 2026-11-02 "essential is evidence soft masking")
- **D4 Training denoises corrupted states.** Each training example draws a noise level and builds every field's `(Z_f, ρ_f)` from gold by corruption (hidden, partly visible, or visible with a softened or wrong value) and from the model's own first-pass prediction taken without gradient. The loss is the gold likelihood of the fields that are not fully visible, given that state, weighted by the noise level. A model that only ever sees its own predictions computed from an all-hidden state is not trained under this contract. (S0 §8.1 and its exposure-bias warning; S1 Algorithm 1; S2 Eq. (7))
- **D5 Reverse process.** Extraction starts with every unsupplied field hidden and runs K steps. Each step predicts all fields jointly, updates `Z`, and raises or lowers `ρ`. K is a sampling budget chosen from measured gain per step, not a constant of the architecture. Baseline update: S0 §6.5 (`Z ← (1−η)Z + η·Ẑ`, `η=0.5`, visibility rising by 1/K). (S0 §6.5; S1 App. A)
- **D6 Same states in training and extraction.** Every state the reverse process can reach is one training produces. Training never shows gold through a path extraction lacks.
- **D7 Slots see each other.** At every step a slot's representation reads the other slots' current field states in the same document, so slots can avoid repeating a fact and can agree on entities. The shared document latent of the circuit stays. (S0 §6.4 B; owner 2026-11-11)
- **D8 The circuit decides the output.** Facts, EMPTY decisions and their scores come from the circuit's probabilities at the last step. There is no separate final scorer and no reranked candidate pool. The circuit may be changed when it stays exactly normalized and raises held-out gold likelihood. (S2; owner 2026-11-11)
- **D9 Signature checks.** Every validation report states, on held-out documents: (a) gold log-probability at the first and the last step; (b) F1 at the first and the last step; (c) gold log-probability of the hidden fields when k true fields are shown, for k = 0..4. The head counts as diffusion only while the last step beats the first on (a) and (b), and (c) rises with k, each by more than its bootstrap interval. A synthetic test in the integration suite, where one slot's answer depends on another slot's field, must show the same.
- **D10 Cost.** Report steps × time per step for training and extraction. A step that brings no measured gain is removed.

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

## Enhancement candidates

From the owner's research-watch notes (2026-10-18 to 2026-11-10). Not part of the contract and not references of the head. Each needs its own ledger entry and is tried only after D9 passes for the baseline.

| Candidate | Source | Use here | Cost |
|---|---|---|---|
| Dependence-aware visibility | Measured Coupling, [arXiv:2611.08307](https://arxiv.org/abs/2611.08307); S2 Eq. (12) | Raise `ρ` slowly for fields whose probability moves most when another field or slot is fixed. The circuit computes this influence exactly, with no extra denoiser pass. | Circuit queries only |
| Learned revision | PURL, [arXiv:2611.11551](https://arxiv.org/abs/2611.11551) | Train on states built with the model's own policy and learn where to lower `ρ` again; revision helps more once context has accumulated. Matches the 2026-10-19 decision. | Training objective change |
| Fewer steps | Distillation across steps, or skipping slots that have stopped changing | Only after the gain per step is measured. | Cost only |
