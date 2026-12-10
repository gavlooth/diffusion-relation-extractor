# Gate G3 — oHC (orthogonal hyper-connections on SO(4))

Implemented in `rust/crates/dre-ohc` (spec §1.2 stream init, §2.1 read/write wrapper, §4 bank readout).

## Sources read

| Source | Version | What was taken from it |
|---|---|---|
| Guo et al., *oHC: Orthogonal Hyper-Connections on SO(4) via Quaternions* | arXiv:2609.02672**v1** (HTML, 2 Sep 2026): §3.1–3.2, §3.6, §5, §6, Appendix 8–10 | quaternion-pair parameterization, Eq. (8), (12), (14), (15); `α_res` frozen; `Q = I` at `ℓ = 0` |
| Official oHC code | **none published** (the paper links no repository) | — |
| NVIDIA Megatron-LM, mHC implementation that the oHC paper says its mHC arm follows ([43], §7) and from which "everything else, `h_pre`, `h_post`, the gating and the optimizer, is identical" (§5) | https://github.com/NVIDIA/Megatron-LM — files `megatron/core/transformer/hyper_connection.py` at commit `4c3ff2a78fc3417088f289f61a2fe36809d6bb86` (last change before the paper, 2026-08-27) and `megatron/core/models/hybrid/hybrid_block.py` at `d7e06cffa6f37c845dfa35cbf0137191708d0a3c` (2026-08-30); both unchanged in what is used here at HEAD `3bb482c487cd447a2b40a3bf076ab14cad514e13` (2026-10-13). `transformer_config.py` at HEAD for defaults. | gate equations, epsilons, initialization (`mhc_init_gating_factor = 0.01`, zero bias, Xavier-uniform projection), stream expansion, final readout |

## Equations implemented

Per position `t`, streams `X_t ∈ R[4, d]` (row `s` = stream `s`), `x_t = vec(X_t) ∈ R[4d]`.

**Gates** (mHC Eq. 4 with the oHC replacement of `H_res`, oHC §5; Megatron `compute_mappings`/`_compute_h`):

```text
x'_t  = x_t / (sqrt(mean(x_t²)) + ε_g)                   (linked-mHC controller, no gain; ε_g = sqrt(512/640)·1e-6 ≈ 8.94e-7)
p_t   = x'_t W,   W ∈ R[4d, 16]                          (no bias in the projection)
a_t   = σ(α_read  · p_t[0..4]  + β_read) + 1e-6          (h_pre)
b_t   = 2 σ(α_write · p_t[4..8]  + β_write)              (h_post)
ℓ_t   = α_mix · p_t[8..16] + β_mix                       (8 logits of oHC Eq. 12)
```

The epsilon stays **outside** the controller root, as in pinned Megatron `native_proj_rms`.
At zero the composite `g(x) = x/(RMS(x)+ε)` is differentiable with `Dg(0) = I/ε`, even though the
standalone RMS is not differentiable there. The implementation replaces only exact-zero mean-square
inputs by 1 before `sqrt`, then selects their RMS back to 0. Both the forward and backward avoid an
undefined square-root intermediate; every nonzero controller input retains the linked formula.
This tensor-only selection runs on CPU and GPU and is used directly by `OhcStage::read`.


**Quaternion pair → `Q ∈ SO(4)`** (oHC Eq. 12, 8, 15):

```text
q = (1+ℓ0, ℓ1, ℓ2, ℓ3) / sqrt(|·|² + ε),   r = (1+ℓ4, ℓ5, ℓ6, ℓ7) / sqrt(|·|² + ε),   ε = 1e-12
Q = L_q R_r̄          (x ↦ q x r̄)

L_q = [[w,-x,-y,-z],[x,w,-z,y],[y,z,w,-x],[z,-y,x,w]]            q = (w,x,y,z)
R_r̄ = [[w',x',y',z'],[-x',w',-z',y'],[-y',z',w',-x'],[-z',-y',x',w']]   r = (w',x',y',z')
```

`vec(Q)` is a fixed `{0, ±1}` `[16,16]` matrix applied to `vec(q rᵀ)` (Appendix 8); the code builds that matrix
once from the two tables above and applies it with one matmul. `ℓ = 0` gives `Q = I` exactly in f32.

**Read / write** (spec §2.1):

```text
u_t   = Σ_s a_ts RMSNorm(X_ts)                (RMSNorm over d, trainable gain shared by the 4 streams, ε = 8e-6)
f_t   = F_l(u)_t
X'_t  = Q_t X_t + γ_l b_t f_tᵀ
```

**Stream init** (spec §1.2): `X_ts = scale_s ⊙ e_t + offset_s`, `scale, offset ∈ R[4, d]` trainable,
initialized `N(1, 0.02²)` and `N(0, 0.02²)`. Padded input features are selected to zero before the
trainable multiplication; initialized padded streams are then selected to zero again, removing the offsets.
This keeps inactive NaN/Inf values out of scale gradients rather than relying on multiplication by zero.
The CPU regression `exp004_ohc_stream_init_dirty_padding_preserves_parameter_gradients_cpu` compares clean
and dirty padding through the actual initializer, including empty physical rows and all-inactive inputs.

**Readout** for `H_early` / `H_final` (spec §4; Megatron hybrid stack `learned_output_contract` followed by the final norm):

```text
c_t = σ(s · (x_t W_c) / sqrt(mean(x_t²) + ε_n) + β_c) + ε,   W_c ∈ R[4d, 4],  ε_n = 8e-6, ε = 1e-5
H_t = RMSNorm(Σ_s c_ts X_ts)                                (RMSNorm ε = ε_n)
```

Both banks contain **source positions only**, not relays. A4 reads them after blocks **5 and 15**;
the grown A5 schedule reads them after blocks **5 and 20**, retaining separate early/final readout
parameters. H blocks are **6,11** in A4 and **6,12,13,19** in A5. Within an H block the source and
relay reads share that block's `OhcStage` controller, stream norm, mixer, biases and write scale;
relay initialization and attention projections are separate. The shared reads use pre-stage streams,
not source results that have already been written during the same stage.

The per-stream read norm, flattened controller norm and bank readout norms have different roles.
There is **no blanket second wrapper norm** on the summed operator input. Lngram keeps its required
internal discretizer/query/key/smoothing norms; Kron/HOLA keeps separate cache Q/K
RMSNorms and sigmoid-gated value-head output RMSNorm; attention and wavelet acquire
no extra wrapper pre-norm. The readout controller retains `sqrt(mean(x²)+ε)` and the
output RMSNorm retains its existing epsilon convention: the controller correction above does not
move any readout or per-stream-read epsilon.


## Initialization

| Parameter | Value | Source |
|---|---|---|
| `W` | `U(−k, k)`, `k = sqrt(6 / (4d + 24))` (Xavier limit of the reference `[4d → n²+2n = 24]` projection) | Megatron `nn.init.xavier_uniform_(mapping_proj.weight)` |
| `β_write, β_mix` | 0 | Megatron `bias = zeros` |
| `β_read` | `−ln 3` | the code's own choice, stated without a reason; the four read weights start at σ(−ln 3) = 1/4 |
| `α_read, α_write` | 0.01, trainable | Megatron `mhc_init_gating_factor = 0.01` |
| `α_mix` | 0.01, **fixed** | oHC §5 "Implementation": `α_res` frozen at its initial value for orthogonal mixers |
| stream RMSNorm gain | 1 | Burn `RmsNorm` |
| `γ_l` | 0.1, trainable scalar per stage | not in the paper (see adaptations) |
| `W_c` | `U(−k, k)`, `k = sqrt(6 / (4 + 4d))` | Megatron `hc_head_fn`, Xavier uniform |
| `β_c`, `s` | 0, 1 | Megatron `hc_head_base`, `hc_head_scale` |
| stream scales / offsets | `N(1, 0.02²)` / `N(0, 0.02²)` | spec §1.2 (reference replicates the input with no offsets) |

At init `a ≈ 0.25`, `b ≈ 1`, and `Q` is near, not exactly, `I` (`ℓ = 0.01 · p ≠ 0`); measured `max |Q − I|` ≈ 0.05–0.07.

## User-selected wrapper differences and other implementation choices

1. **Read normalizes each stream before the weighted sum** (spec §2.1 `Σ_s a_s RMSNorm(X_s)`). The reference
   computes `Σ_s a_s X_s` and leaves normalization to the layer's own input norm (`norm(Σ a_s X_s)`). For
   identical streams the two differ only by the factor `Σ_s a_s ≈ 1` at init; with distinct streams the spec form
   weighs each stream by its direction, not its length. The operators therefore see `rms(u) ≈ gain` at init.
2. **Write scale `γ_l`** (spec §2.1). The paper has none (its effective scale is 1, carried by `h_post ≈ 1`). The
   user asks for a conservative initialization; 0.1 is the local configurable initialization, originally
   motivated by the LayerScale value for depth ≤18 (Touvron et al., CaiT, arXiv:2103.17239 §2).
   A4 has 15 blocks and A5 has 20; this is not a paper-prescribed depth-dependent tuning rule.
3. **16 gate channels instead of 24.** oHC reads its 8 logits from the 16 `H_res` channels of mHC Eq. (4); the
   other 8 are unused. The module keeps only the 16 used outputs (4 read, 4 write, 8 rotation). Same function,
   no dead parameters; the init limit still uses the reference fan-out of 24.
4. **Controller zero-input derivative.** The linked mHC `x / (‖x‖/sqrt(K) + ε_g)` convention is restored, with `ε_g` = 8.94e-7 in place of Megatron's 1e-6.
   Only its exact-zero autodiff decomposition is repaired, as described above. Moving epsilon under
   the root would change active small-input gates and is not required for a finite composite derivative.
5. **`Q X` orientation.** The paper writes `X_{l+1} = H_res X_l`; Megatron applies `H_resᵀ X_l`. Both are in
   `SO(4)` and the logit map covers the group either way; this crate follows the paper and the spec (`Q X`).
6. **Stream initialization** with trainable perturbed scales/offsets (spec §1.2) instead of the reference's plain
   replication (`input_expand`).
7. **Readout.** The paper does not state its final readout. Megatron has two: the transformer block averages
   the streams then applies the final norm; the hybrid stack (`HybridStack`) uses the learned sigmoid-gated
   contraction above, then the final norm. Our backbone is a hybrid stack of five operator kinds, so the
   hybrid-stack readout is used, one independent `OhcReadout` per bank (early and final).
8. **ε of Eq. (12)** is not given numerically in the paper; Appendix 10 only requires that `1 + ε` round to 1 in
   fp32 (bit-exact identity at `ℓ = 0`). `ε = 1e-12` satisfies this and keeps the gradient finite at `v = 0`.

## Discrepancies / open points

- No official oHC code exists; anything beyond §5/Appendix 8 comes from the Megatron mHC code the paper says it
  shares. Spec §15 A14 (reference quaternion routine vs. an equivalent implementation) cannot be run against an
  official routine; the tests compare against an independent `f64` Hamilton-product construction instead.
- The Megatron hybrid-stack readout and transformer-block readout differ; the choice above is ours (item 7).

## Behavior regressions

- `ohc_controller_linked_mhc_zero_and_nonzero_vjp_cpu` checks actual stage read/write gates and input
  and projection-weight VJPs against the independent linked-mHC formula. Its mixed batch contains an
  exact-zero controller position with nonzero upstream gradient plus nonzero scales from `1e-7` to 1.
- `ohc_controller_linked_mhc_zero_and_nonzero_vjp_cuda` runs the same regression on the GPU (ignored,
  opt in with `DRE_TEST_GPU=1` and `--ignored`).
- Existing stage/readout forward and full-stage gradient oracles retain the user-selected stream
  normalization, gamma and affine initialization, and leave all readout norms unchanged.

