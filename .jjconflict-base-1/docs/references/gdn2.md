# Gated DeltaNet-2 reference

## Sources

- Paper: Hatamizadeh, Choi & Kautz, *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*, arXiv:2605.22791v1 (21 May 2026), §3.1 Eqs. (8)–(12), §3.3 Eqs. (18)–(25), §3.4 Eqs. (26)–(28), and Appendix B: <https://arxiv.org/html/2605.22791v1>.
- Official implementation: <https://github.com/NVlabs/GatedDeltaNet-2>, commit `de8476de0fecae08fc16f0bf3154900244c61c73` (HEAD read 2026-10-13). Relevant files: `lit_gpt/gdn2.py`, `lit_gpt/gdn2_ops/fused_recurrent_gdn2.py`, and `lit_gpt/gdn2_ops/chunk_gdn2.py`.

## Equations implemented

For one head, with key width `d_k=32` and value width `d_v=64`, inputs are `q,k,alpha,b ∈ R^d_k` and `v,w ∈ R^d_v`; state `S ∈ R^(d_k×d_v)`. Eqs. (8)–(10) define

```text
e = b ⊙ k                         [d_k]
z = w ⊙ v                         [d_v]
S_bar = Diag(alpha) S_prev        [d_k, d_v]
r = S_bar^T e                     [d_v]
S = S_bar + k (z-r)^T             [d_k, d_v]
o = S^T q                         [d_v]
```

Eq. (11) parameterizes erase and write independently:

```text
b = sigmoid(W_b x)                [d_k]
w = sigmoid(W_w x)                [d_v]
```

Eq. (12) parameterizes channel decay in FP32:

```text
g = -exp(a) ⊙ softplus(W_f x + delta)
alpha = exp(g)
```

The official mixer additionally projects q/k/v, applies short causal depthwise convolutions and SiLU, L2-normalizes q and k, and finishes with value-head RMSNorm, a SiLU output gate, then output projection. The gate code uses per-key-channel `dt_bias`, per-head `A_log` repeated over 32 key channels, sigmoid erase/write projections, and `f_proj` through an intermediate value-head width. The official q/k normalization uses `sqrt(sum(x²) + 1e-6)`.

## Spec adaptations and implementation decisions

- The normative spec fixes four heads per direction, `d_k=32`, `d_v=64`, and two directions. Each direction is a separate scan; the reverse direction reverses each document independently, applies its per-token output normalization and gate in reversed order, then realigns the finished outputs. Bidirectionality is this project's RE adaptation, not an experiment in the causal paper.
- The compact specification recurrence is exactly the tokenwise recurrence above. State resets at each document start; padding neither changes state nor emits nonzero output.
- The official code's training algorithm is a chunkwise WY/Triton schedule; value columns evolve independently. `backbone.gdn2.scan` selects `serial` (the retained checkpointed oracle) or `chunked` (the CubeCL chunkwise WY implementation). The default is `chunked`, promoted only after the Vulkan and Spark CUDA correctness gates passed. This switch adds no learned parameters and does not change checkpoint parameter shapes.
- The official implementation contains an optional beta-contrast guard which modifies `b`. Eqs. (8)–(12) and the locked spec do not include this behavior, so the baseline does not apply it.
- Paper discussion allows negative-eigenvalue erase gates up to `[0,2]`; the spec requires `[0,1]`, so the optional scaling is disabled.
- The paper's short convolutions are causal. To retain those exact inputs per direction, the bidirectional adaptation reverses each document before using the same causal convolution in the reverse direction.
- The causal depthwise convolution masks lag `l` at position `t` only when `t - doc_start[t] >= l` and `t` is valid. The position check is explicit: comparing a document-start marker against a zero-padded shifted marker incorrectly marks lagged values active at `t=0` when the true document start is also zero.
- The paper's output normalization and gating are applied per value head; the output projection returns the concatenated bidirectional width to 512.
- D1 specifies FP32 for this machine; all recurrence inputs/state and decay are FP32.
- All linear layers use the official Xavier-uniform gain `2^-2.5`. The official layer configures short convolutions with kernel width 4, no bias, and SiLU; this module initializes their taps with `U[-0.05,0.05]` rather than relying on the external `ShortConvolution` initializer. `A_log` and `dt_bias` use deterministic stratified samples across the official initialization intervals rather than independent pseudorandom draws; they retain the paper's parameterization and ranges.

## Checkpointed backward

The scan saves the state at each 32-token segment start and replays at most 32 tokens in each backward dispatch. Interval 32 reduces checkpoint storage by 32× versus retaining every token state: for one direction at `B=1,T=2048`, checkpoints occupy about 2 MiB (four heads, FP32), and both directions use about 4 MiB. One work item processes each value column; backward writes per-column partials for q, k, alpha, and erase, followed by a reduction across columns. These temporary partials occupy about 4 MiB at `B=1` for one 32-token segment, and the replay scratch occupies about 1 MiB (`B=1`, four heads, 64 value columns, 32 token segment, 32 key channels). The interval is configurable but defaults to 32, as used for the M7 reference gate. The final dispatch can contain fewer tokens than the configured interval, so gradient reduction decodes rows with the active chunk length, not the configured interval, and guards global token positions against the sequence length.

## Chunkwise WY forward and backward

`crates/dre-gdn2/src/chunked.rs` is an original implementation of the paper equations, not a copy of the proprietary official Triton source. The official pinned source was read for its score construction, triangular solve and gate-aware backward; its optional beta guard remains disabled here, as in the serial oracle.

For a chunk of `C=16` tokens (the official Triton implementation uses 64), the paper's Eqs. (18)–(22) give:

```text
gamma_r = product_{l=1..r} alpha_l
Ebar_r = gamma_r * (b_r * k_r)
Kbar_r = k_r / gamma_r
Z_r = w_r * v_r
T = tril(Ebar Kbar^T, -1)
A = (I + T)^-1
Y = A Ebar; U = A Z
R = U - Y S0 = A (Z - Ebar S0)
```

Equations (23)–(25) give the boundary recurrence and parallel outputs:

```text
Ktail_r = (gamma_C / gamma_r) * k_r
Qgamma_r = gamma_r * q_r
M_rs = 1[r >= s] dot(q_r, (gamma_r/gamma_s) * k_s)
S1 = Diag(gamma_C) S0 + Ktail^T R
O = Qgamma S0 + M R
```

The kernels form each causal decay ratio as a direct product of FP32 alpha values, never by division or inverse cumulative products. At a valid document start the effective transfer factor is zero (state reset); padding has identity transfer and zero query/key/write contribution. This implements documents crossing chunk boundaries, multiple documents in a chunk, internal padding and partial final chunks without overflow from inverse decay or a full-length token-pair buffer.

The backward uses the implicit transposed solve equivalent to the inverse VJP in Eq. (28), keeping the two independent gates inside their respective products:

```text
dR = M^T dO + Ktail dS1
dZ = A^T dR
dS0 = Diag(gamma_C) dS1 + Qgamma^T dO - Ebar^T dZ
```

Within every chunk, token states and adjoints are reconstructed independently by the causal decay products and saved `R`, not by serial token replay. For token `r`, let `G_r` be the adjoint of its updated state, `Sprev_r` its reset-aware previous state, and `Sbar_r = alpha_r * Sprev_r`. The gate-aware VJP is:

```text
G_r = Diag(gamma_C/gamma_r) dS1 + q_r dO_r^T
      + sum_{s>r} Diag(gamma_s/gamma_r) (q_s dO_s^T - e_s dZ_s^T)
dq_r = S_r dO_r
dk_r = G_r R_r - b_r * (Sbar_r dZ_r)
db_r = -k_r * (Sbar_r dZ_r)
dalpha_r = rowsum((G_r - e_r dZ_r^T) * Sprev_r)
dv_r = w_r * dZ_r; dw_r = v_r * dZ_r
```

These expressions include the write and erase contributions to `dA` from Eqs. (26)–(27); no scalar-beta post-scaling is used. Value-column reductions are done by token/key-channel owners, avoiding full-sequence per-value partial-gradient buffers. Only the boundary states/adjoints recur across chunks; score, inverse, output and input-gradient work is parallel across chunks or tokens. Saved forward data is one FP32 boundary state plus `R` per chunk. Decay tables have two **fixed chunk-size** token axes, never two full-sequence axes; all allocations use the backend allocator.

### Gate and rollout

`gdn2_chunked_packed_both_directions_f64_gate` compares forward and all six input gradients to the unquantized serial f64 reference under PLAN §8.1 at `T={5,33,64,257,2048}`. It reverses each document independently for the reverse traversal and includes packed documents, internal and trailing padding, nonuniform upstream gradients and resets inside/across chunks. Padded outputs and all padded gradients must be exactly zero. `gdn2_chunked_vs_serial_m0b_timing` measures one direction at B=4,T=2048 with nonzero deterministic inputs, three warm-ups and five synchronized forward-plus-backward runs.

Local Intel Arc Vulkan FP32 result (15 Oct 2026): **PASS**, all 70 forward/gradient comparisons over the five lengths and two traversals; masked outputs and gradients exactly zero. The largest absolute errors across those cases were:

| Quantity | Maximum absolute error |
| --- | ---: |
| output | 6.982e-7 |
| dq | 2.442e-6 |
| dk | 3.294e-6 |
| dv | 6.573e-7 |
| dalpha | 1.324e-6 |
| db | 7.313e-7 |
| dw | 6.752e-7 |

The largest reported p99 error/tolerance ratio was 0.02505. No FP32 tolerance was widened. The dispatch uses an explicit 64-unit workgroup, rather than assuming `CubeDim::new(client, 64)` actually returns 64 units: the local Vulkan subgroup workaround can report plane width 1, under which that heuristic returned only 8 units.

`gdn2_chunked_layer_matches_f64` also passed locally at T=5 and 33, covering the complete bidirectional layer, document reversal/realignment, input directional derivatives and selected parameter gradients. Maximum full-layer output errors were 2.920e-11 and 1.305e-10 respectively. The f64 oracle's own eight-direction check for each of the six recurrence input groups and the retained serial GPU forward/all-six-gradient regression both passed.

The orchestrator reported the same raw FP32 gate **PASS on Spark CUDA**, 1 test in 2.62 s, largest reported p99 error/tolerance ratio approximately 0.025, NVIDIA Xid count unchanged at 21→21. With both backend gates and the local complete-layer gate passing, `chunked` is now the default. CUDA timing remains orchestrator-owned and is not inferred from Vulkan timings.

Checkpoint configuration compatibility is tested: Burn's `Config` derive supplies constructor defaults but does not default newly added serde fields. The scan field therefore has optional storage; omission in an older checkpoint selects the current gated default, while newly saved configs write `"scan": "chunked"` or `"scan": "serial"`. Parameter records are unchanged. Rust callers can select the oracle with `Gdn2BidirectionalConfig::new().with_scan(Some("serial".to_string()))`.


## DGX Spark Xid 109

The GB10 Vulkan device intermittently hangs in SwiGLU after a completed GDN-2 forward/backward. The process then times out while resolving the SwiGLU result; the kernel driver reports Xid 109 (`CTX SWITCH TIMEOUT`). The repeated failure depends on workload order and was not reproduced on the Intel Arc GPU with checked indexing.

Observed Spark Xid counts and outcomes:

- The first checked-indexing stages 4–5 probe increased the count 6→7. Setting `CUBECL_AUTOTUNE_LEVEL=minimal` still failed (7→8); `CUBECL_DEBUG_LOG` captured the failing autotune path and the count increased 8→9. A separate `BURN_FUSION_LOG=full` stages 4–5 probe passed once without a new Xid (10→10), but logging changes scheduling.
- GDN-2 alone at B=4,T=64 passed without a new Xid (9→9). Its measured scan dispatches took 2.6–24.6 ms, backward dispatches 8.9–70.8 ms, and reductions 1.7–10.1 ms. A SwiGLU-only prewarm passed (9→9), but the subsequent stages 4–5 probe failed (9→10).
- A sync only after the gate projection did not prevent the hang (10→11). Skipping the product sync in the hand-written SwiGLU probe also failed (11→12). Limiting Fusion `max_graph_size` to 8 did not help (12→13).
- The Burn-only regression workload (20 512×512 matmuls followed by B=4,T=64 SwiGLU forward/backward) passed in 28.4 s. Its immediate pre-run Spark Xid count was not captured; the post-run count was 13.
- The production `SwiGluStage` experiment with `Device::flush()` timed out after stage 4 and was followed by count 14. Replacing it with `Device::sync()` also timed out; the subsequent count was 15. A later all-sync manual variant timed out after stage 4, with count 15→16. The earlier all-sync probe had passed once, so that outcome was not repeatable. The monotone sync-removal search was stopped because even the all-sync manual variant no longer reproduced a pass.

These observations do not isolate a faulty GDN-2 write or a single slow GDN-2 dispatch. The no-GDN-2 control passes, full Fusion logging changes the result, and repeated all-sync behavior is inconsistent. Together with Xid 109 and concurrent llama services on the Spark, the current diagnosis is a GB10 Vulkan driver/firmware scheduling issue, not a demonstrated GDN-2 correctness defect. No synchronization workaround is retained in the encoder.
