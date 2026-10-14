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
Training (Alg. 1): corrupt, first pass with detached parameters, soft-mask feedback from its prediction, second pass
with gradient, masked-token loss; soft-masking is activated with probability `p_sm`.

Implemented (spec §6.3, normative): `u_f = (1 − rho_f) E_MASK,f + rho_f Σ_v Z_f,v E_f,v`,
`q = RMSNorm(p + Σ_f W_f u_f + E_step(s))`; update §6.5 `Z_{s+1} = (1 − η) Z_s + η softmax(ℓ/τ)`,
`rho_{s+1} = clip(rho_s + δ, 0, 1)`, `η = 0.5`, `δ = 1/K_diff`, `K_diff = 4` (≤ 8).

**Sparse global attention (`S1`, `S2`, spec §4.1).** Two modules, `SparseGlobalAttention1` (stage-5 bank) and
`SparseGlobalAttention2` (stage-15 bank) in `src/sparse_global_attention.rs`, each with its own `W_Q,W_K,W_V,W_O`:
`a = q + W_O softmax(W_Q RMSNorm(q) K_earlyᵀ / √64 + mask) V_early` (`S1`); graph update;
`b = â + (same with S2's K_final, V_final)` (`S2`). Each module projects its bank once per batch
(`project_bank`, called by `AnnotationDenoiser::prepare`). Exact softmax over every valid position of the slot's
document; Burn `attention` with a `[B,heads,C,T]` mask (`C` = slot chunk). `M = 0` runs neither layer.

## Adaptations of the papers made by the spec (not by this crate)

1. Soft-masking is applied to **annotation fields** (relation label, evidence boundaries) of fixed source text, not
   to text tokens; label/pointer embeddings replace vocabulary embeddings (§6.3).
2. `rho` (the paper's `λ`) follows a fixed progressive schedule `s/K_diff` per spec §6.5 baseline, instead of the
   paper's learned entropy-dependent `λ(p)`; confidence-adaptive progress is ablation A8.
3. The full simplex `Z` is mixed, not the top-k renormalized distribution (§6.3 formula sums over all `v`).
4. `Z` is a running mixture (`η` update) instead of the paper's per-step fresh prediction.
5. The step embedding `E_step(s)` is time conditioning (the paper's MDLM run uses `time_conditioning: False`).
6. Self-conditioning (§8.1) follows Alg. 1's two-pass structure; the fraction is 0 until a convergence criterion
   holds, then ramps (spec §8.1 "schedule upward only after supervised convergence") — the paper uses a fixed `p_sm`.

## Interpretations this crate had to make (spec silent; recorded for review)

- **Mention pooling** (§5): `AttnPool` = softmax over span tokens of `w_a·h_t`; `MentionPool` = softmax over the
  entity's mentions of `w_m·ẽ`; pooled from `H_final` (§9 pseudocode `pool_mentions(H_final, …)`). Type embedding
  added to `e_i` only for entities whose type is given.
- **`φ(i,j)`** = `[E_dist(bucket) + E_dir(direction); c_i; c_j]`, closest mention pair, 14 log-distance buckets,
  `d_φ = 64`; confidence 1 in provided-entity mode.
- **Graph step (B)**: "graph-neighbor attention/update … nonlinear relation update" (§0, §6.4) is one pre-norm
  residual attention over the explicit neighbor list (8×64 heads, self included) followed by one pre-norm residual
  `W_2 SiLU(W_1 ·)` with width `d_graph = 512`. Neighbors = slots of the same document sharing the subject or the
  object entity. No neighbor cap (PLAN M9: the configured cap 16 waits for a coverage measurement; `SlotPlan`
  reports `max_degree` and `edge_count`).
- **Evidence field**: values are source positions; `E_evidence,t = U_v H_final[t]`; start and end are two fields
  sharing one visibility column. Heads `ℓ_start = (W_s RMSNorm(b))·(U_s H_final)ᵀ/√h`, same for end; `-inf` outside
  the slot's document. Evidence loss only on slots with gold evidence.
- **Reads are pre-norm residual** (§9 pseudocode `pre_norm_residual`).
- **Corruption** (§8.1 does not fix the noise process): `Z_s = w·prior + (1−w)((1−κ) onehot(y) + κπ)` with
  `w = (1−η)^s` (the prior share left after `s` inference updates), `κ ~ U(0, max_noise)`, `π ~ Dirichlet(1)`,
  `y` = gold, flipped to a random other value with probability 0.1; step `s` sampled per slot.
- **`NO_RELATION` weighting**: weight 0.25 vs 1 for labeled relations (config), all hard negatives kept.
- **Decode**: label `argmax Z_rel` of the final state, probability temperature-scaled `Z` (`T_cal = 1` until
  calibration, M14), evidence `argmax_{s≤e} log Z_start[s] + log Z_end[e]` inside the document.
- **Baseline head** (phase 1): `ℓ = W_rel RMSNorm(p + CrossAttn(p; K_final, V_final))`, the read being the head's
  own `SparseGlobalAttention2` instance (separate parameters from the denoiser's).
- Optional input-embedding skip into `K_early/V_early` (§4 "optionally") is not included: the encoder interface
  provides only `H_early, H_final`.

## Discrepancies

None blocking. The spec's `graph_neighbor_limit_initial: 16` (§13) is not applied by default, per PLAN M9.
