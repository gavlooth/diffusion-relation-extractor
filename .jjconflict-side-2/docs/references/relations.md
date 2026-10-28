# Reference note — relation slots, global reads, soft annotation diffusion (`crates/dre-relations`)

Spec sections: §4, §5, §6, §8.1, §9 (provided-entity mode). Plan milestones: M5 (pooling, pair features, baseline
head + loss) and M9 (banks, two reads, graph mixer, soft diffusion).

## Sources read

| Ref | Source | Version / commit | Used for |
|---|---|---|---|
| [9] | Hersche, Moor-Smith, Hofmann, Rahimi, *Soft-Masked Diffusion Language Models*, ICLR 2026, pp. 105685–105716 (proceedings PDF `ac6bd5acdf0c9446389e56e919f62ff0-Paper-Conference.pdf`) | official code https://github.com/IBM/soft-masked-diffusion-language-models @ `8c3ec65872f6943ad366ffac877a0d6d8cffe29e` (2026-09-17), file `language/transparency_head.py` | soft field embedding, two-pass self-conditioned training |
| [10] | Wang et al., *Masked Diffusion Decoding as x-Prediction Flow*, arXiv 2606.29066 | — | not implemented (spec §6.3: similarity at the revisable-progress level only) |
| [14] | Wang et al., *TPLinker*, arXiv 2010.13415 | https://github.com/131250208/TPlinker-joint-extraction @ `c9305b14aaa528aa0ecc69236e1fafac3e36f95f` | source-anchored semantics only: every output points at source positions (evidence `[B,M,T]`), no generated string |
| [22] | Beltagy, Peters, Cohan, *Longformer*, arXiv 2004.05150 | https://github.com/allenai/longformer @ `caefee668e39cacdece7dd603a0bebf24df6d8ca` | separate projections for the global (here: relation-to-source) attention; spec says the reads are an adaptation, not Longformer |

## Paper equations and what this crate implements

**Soft-masking [9] §3.1.** For a retained mask at position `l`:
`x̃ = (1 − λ(p)) · m + λ(p) · Σ_{i∈top-k(p)} π_i v_i`, `π_i = p_i / Σ_{j∈top-k} p_j`,
`λ(p) = ω_s · σ(ω_a(−H(p) − ω_b))` (Eq. 3, trainable `ω_s, ω_a, ω_b`); `transparency_head.py` computes the same
(`scale·sigmoid(steepness·(neg_entropy − centre))`, top-k `k = 3`, mixing over embedding-table rows).
Training in the paper (Alg. 1): corrupt, first pass with detached parameters, soft-mask feedback from its prediction,
second pass with gradient, masked-token loss; soft-masking is activated with probability `p_sm`. This crate no longer
implements that procedure: training uses the EXP-004 joint objective (see item 6 below).

Implemented (spec §6.3, normative): `u_f = (1 − rho_f) E_MASK,f + rho_f Σ_v Z_f,v E_f,v`,
`q = RMSNorm(p + Σ_f W_f u_f + E_step(s))`; update §6.5 `Z_{s+1} = (1 − η) Z_s + η softmax(ℓ/τ)`,
`rho_{s+1} = clip(rho_s + δ, 0, 1)`, `η = 0.5`, `δ = 1/K_diff`, `K_diff = 4` (≤ 8).

**Sparse global attention (`S1`, `S2`, spec §4.1).** Two modules, `SparseGlobalAttention1` (stage-5 bank) and
`SparseGlobalAttention2` (last-block bank: stage15 for A4, stage20 for grown A5) in
`src/sparse_global_attention.rs`, each with its own `W_Q,W_K,W_V,W_O`:
`a = q + W_O softmax(W_Q RMSNorm(q) K_earlyᵀ / √64 + mask) V_early` (`S1`); graph update;
`b = â + (same with S2's K_final, V_final)` (`S2`). Each module projects its bank once per batch
(`project_bank`, called by `AnnotationDenoiser::prepare`). Exact softmax over every valid position of the slot's
document; exact FP32 masked softmax with a `[B,heads,C,T]` mask (`C` = slot chunk). `M = 0` runs neither layer.
Layer metadata takes the actual configured early/final block positions; no fixed stage15 constant describes S2.

## Adaptations of the papers made by the spec (not by this crate)

1. Soft-masking is applied to **annotation fields** (relation label, evidence boundaries) of fixed source text, not
   to text tokens; label/pointer embeddings replace vocabulary embeddings (§6.3).
2. `rho` (the paper's `λ`) follows a fixed progressive schedule `s/K_diff` per spec §6.5 baseline, instead of the
   paper's learned entropy-dependent `λ(p)`; confidence-adaptive progress is ablation A8.
3. The full simplex `Z` is mixed, not the top-k renormalized distribution (§6.3 formula sums over all `v`).
4. `Z` is a running mixture (`η` update) instead of the paper's per-step fresh prediction.
5. The step embedding `E_step(s)` is time conditioning (the paper's MDLM run uses `time_conditioning: False`).
6. Self-conditioning (§8.1) originally followed Alg. 1's two-pass structure with a fraction ramped after a
   convergence criterion (the paper uses a fixed `p_sm`). EXP-004 removed it: the headless denoiser training path
   (`training_loss`, corruption and `SelfConditioningSchedule`) is deleted, and the phase-2 objective feeds
   predictions back in every round.

## Interpretations this crate had to make (spec silent; recorded for review)

- **Mention pooling** (§5): `AttnPool` = softmax over span tokens of `w_a·h_t`; `MentionPool` = softmax over the
  entity's mentions of `w_m·ẽ`; pooled from `H_final` (§9 pseudocode `pool_mentions(H_final, …)`). Type embedding
  added to `e_i` only for entities whose type is given.
- **`φ(i,j)`** = `[E_dist(bucket) + E_dir(direction); c_i; c_j]`, closest mention pair, 14 log-distance buckets,
  `d_φ = 64`; confidence 1 in provided-entity mode.
- **Graph step (B)**: "graph-neighbor attention/update … nonlinear relation update" (§0, §6.4) is one pre-norm
  residual attention over the explicit neighbor list (8×64 heads, self included) followed by one pre-norm residual
  `W_2 SiLU(W_1 ·)` with width `d_graph = 512`. Neighbors are same-document slots sharing a **known**
  subject or object entity, plus self. `usize::MAX` means unknown, not a shared entity identity.
  Source proposal queries have neither known entities nor known ontology-factor edges, so their graph
  neighborhoods are explicitly self-only; both exact all-source reads still execute. This follows the
  original supplied §6.4B entity/factor support, not a top-k or speed-based pruning policy. Once a plan
  contains real entity identities, every sharing edge is retained, without a neighbor cap (`SlotPlan`
  reports `max_degree` and `edge_count`); packed documents and execution padding remain isolated.
  CSR forward/backward keep separate FP32 row maxima and shifted totals `[slots,heads,2]`, reconstructing
  `exp(score-maximum)/total` in both Q and K/V adjoints. The state is `O(slots·heads)` with no score clipping.
  CPU and opt-in CUDA regressions exercise actual tensors at equal finite logits ±1e8, nonzero Q/K/V
  gradients, and transposed/sliced Q/K/V, upstream, output and normalization views. Unknown-query tensor
  regressions perturb other proposals and require unchanged values/adjoints of the retained query.
  These new regressions are authored; integrated verification is separate.
- **Evidence field**: values are source positions; `E_evidence,t = U_v H_final[t]`; start and end are two fields
  sharing one visibility column. Heads `ℓ_start = (W_s RMSNorm(b))·(U_s H_final)ᵀ/√h`, same for end; `-inf` outside
  the slot's document. Evidence loss only on slots with gold evidence.
- **Reads are pre-norm residual** (§9 pseudocode `pre_norm_residual`).
- **Corruption** (§8.1 does not fix the noise process): `Z_s = w·prior + (1−w)((1−κ) onehot(y) + κπ)` with
  `w = (1−η)^s` (the prior share left after `s` inference updates), `κ ~ U(0, max_noise)`, `π ~ Dirichlet(1)`,
  `y` = gold, flipped to a random other value with probability 0.1; step `s` sampled per slot.
- **`NO_RELATION` weighting**: weight 0.25 vs 1 for labeled relations (config), all hard negatives kept.
- **Decode (EXP-004)**: select a positive native relation label; `BoundaryPairScorer` selects source spans,
  `FactOutputDecider` decides output, `DuplicateFactDetector` selects duplicate representatives and
  `SameEntityLinker` groups mentions, followed by the final hard projection. Serialized relation `confidence`
  is `None`; `fact_probability` is the raw, uncalibrated Fact sigmoid (`uncalibrated_fact_head`), not a
  temperature-scaled relation score. See [learned-head details](span_pointer.md#outputs)
  and [hard projection](guidance.md).
- **Baseline head** (phase 1): `ℓ = W_rel RMSNorm(p + CrossAttn(p; K_final, V_final))`, the read being the head's
  own `SparseGlobalAttention2` instance (separate parameters from the denoiser's).
- Optional input-embedding skip into `K_early/V_early` (§4 "optionally") is not included: the encoder interface
  provides only `H_early, H_final`.

## Discrepancies

None blocking. The spec's `graph_neighbor_limit_initial: 16` (§13) is not applied by default, per PLAN M9.

## Learned same-entity linking (EXP-004 amendment, approved 2026-10-19)

`src/same_entity.rs`, `SameEntityLinker`. Not a published component; design from the approved EXP-004 heads
contract. Every unordered within-document mention pair of the physical batch is scored in one flat list (fixed
tiles of 4096 pairs): mention vector `a = [h_start; h_end; mean of the interior tokens [start+1, end−1)]` (interior
mean 0 for 1–2 token mentions; one row prefix sum), pair input
`[a_i+a_j; |a_i−a_j|; a_i⊙a_j; g_ij; p_i+p_j; |p_i−p_j|; p_i⊙p_j]` (exactly swap-symmetric), the shared
`LearnedOutputMlp` (2×512, GELU, LayerNorm, dropout 0.1), a 512→1 logit; link iff sigmoid ≥ 0.5.
Host features `g_ij`: exact text equality; equality after Unicode full case folding (`caseless` 0.2.2,
`default_case_fold_str`, Unicode 16.0.0 CaseFolding C+F: ß and ẞ → ss, ς → σ); Jaccard of the distinct character
3-grams of the folded text (texts shorter than 3 characters are one whole-text item, so they match only by equal
folded text); acronym (a single-word text whose folded alphanumerics equal the folded initials of all words, or of
the capitalized/numeric words, of a ≥2-word text, either direction); one-hot bucket (`distance_bucket`) of the token
gap. Targets: both mentions with an unambiguous gold identity → same 1 / different 0; otherwise no loss (pairs
removed before pooling and the MLP). Entities = connected components of the links; byte spans are kept unchanged.

Before the interior prefix sum, positions outside the union of the scored mentions' strict interiors are selected
to zero with `mask_fill`, not multiplied by zero, using the shared `plan::source_union_missing` mask.
Endpoints are gathered separately from the original source.
This prevents nonfinite unused tokens, unknown-only mentions or padded rows from contaminating valid interior
means. `exp004_same_entity_nonfinite_unused_tokens_preserve_real_head_values_and_gradients_cpu` compares the
actual head's logits, BCE, source/type gradients and all ten parameter gradients against clean inputs, including
one-/two-token mentions and three known pairs padded to four execution rows. It passed1/1 in the central
`runs/exp/exp004-heads-20261019/cpu-dirty-padding.json` gate.

The host-index audit adds debug-only checks before uploading known-label selectors and SameEntity mention,
type, compact-pair, endpoint and prefix selectors: indices must fit `i32` and lie inside their actual target
axis. Unassigned compact indices cannot enter a gather. Fact selection checks aligned feature row counts;
Duplicate checks host-generated endpoints and execution-tail ranges; shared output tiling checks bucket and
projection shapes. These checks cover the common training/inference paths without GPU index readbacks or
changes to learned decisions. No invalid host index producer was established in these four head modules.

The shared `learned_output::probability_entropy` uses the exact zero-mass convention without clipping:
zero entries are selected to 1 before `log`, then their entropy terms are selected to 0. This avoids `log(0)`
in both forward and backward while retaining every positive mass, including values below `1e-12`; invalid
NaN or negative inputs still produce errors. CPU regressions
`exp004_probability_entropy_exact_zero_onehot_and_allzero_have_finite_gradients_cpu` and
`exp004_probability_entropy_preserves_invalid_mass_errors_cpu` cover values, finite zero/one-hot/all-zero
adjoints, tiny-positive adjoints and invalid-input propagation. These two regressions are authored, not yet run.
