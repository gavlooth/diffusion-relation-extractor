# Gated DeltaNet-2 reference

## Sources

- Paper: Hatamizadeh, Choi & Kautz, *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*, arXiv:2605.22791v1 (21 May 2026), §3.1, Eqs. (8)–(12): <https://arxiv.org/html/2605.22791v1>.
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
- The official code's training algorithm is a chunkwise WY/Triton schedule; it confirms that value columns evolve independently. This implementation uses a serial time scan with checkpointed backward replay instead of that chunkwise algorithm and therefore does not reproduce its performance.
- The official implementation contains an optional beta-contrast guard which modifies `b`. Eqs. (8)–(12) and the locked spec do not include this behavior, so the baseline does not apply it.
- Paper discussion allows negative-eigenvalue erase gates up to `[0,2]`; the spec requires `[0,1]`, so the optional scaling is disabled.
- The paper's short convolutions are causal. To retain those exact inputs per direction, the bidirectional adaptation reverses each document before using the same causal convolution in the reverse direction.
- The causal depthwise convolution masks lag `l` at position `t` only when `t - doc_start[t] >= l` and `t` is valid. The position check is explicit: comparing a document-start marker against a zero-padded shifted marker incorrectly marks lagged values active at `t=0` when the true document start is also zero.
- The paper's output normalization and gating are applied per value head; the output projection returns the concatenated bidirectional width to 512.
- D1 specifies FP32 for this machine; all recurrence inputs/state and decay are FP32.
- All linear layers use the official Xavier-uniform gain `2^-2.5`. The official layer configures short convolutions with kernel width 4, no bias, and SiLU; this module initializes their taps with `U[-0.05,0.05]` rather than relying on the external `ShortConvolution` initializer. `A_log` and `dt_bias` use deterministic stratified samples across the official initialization intervals rather than independent pseudorandom draws; they retain the paper's parameterization and ranges.

## Checkpointed backward

The scan saves the state at each 32-token segment start and replays at most 32 tokens in each backward dispatch. Interval 32 reduces checkpoint storage by 32× versus retaining every token state: for one direction at `B=1,T=2048`, checkpoints occupy about 2 MiB (four heads, FP32), and both directions use about 4 MiB. One work item processes each value column; backward writes per-column partials for q, k, alpha, and erase, followed by a reduction across columns. These temporary partials occupy about 4 MiB at `B=1` for one 32-token segment, and the replay scratch occupies about 1 MiB (`B=1`, four heads, 64 value columns, 32 token segment, 32 key channels). The interval is configurable but defaults to 32, as used for the M7 reference gate. The final dispatch can contain fewer tokens than the configured interval, so gradient reduction decodes rows with the active chunk length, not the configured interval, and guards global token positions against the sequence length.

## DGX Spark Xid 109

The GB10 Vulkan device intermittently hangs in SwiGLU after a completed GDN-2 forward/backward. The process then times out while resolving the SwiGLU result; the kernel driver reports Xid 109 (`CTX SWITCH TIMEOUT`). The repeated failure depends on workload order and was not reproduced on the Intel Arc GPU with checked indexing.

Observed Spark Xid counts and outcomes:

- The first checked-indexing stages 4–5 probe increased the count 6→7. Setting `CUBECL_AUTOTUNE_LEVEL=minimal` still failed (7→8); `CUBECL_DEBUG_LOG` captured the failing autotune path and the count increased 8→9. A separate `BURN_FUSION_LOG=full` stages 4–5 probe passed once without a new Xid (10→10), but logging changes scheduling.
- GDN-2 alone at B=4,T=64 passed without a new Xid (9→9). Its measured scan dispatches took 2.6–24.6 ms, backward dispatches 8.9–70.8 ms, and reductions 1.7–10.1 ms. A SwiGLU-only prewarm passed (9→9), but the subsequent stages 4–5 probe failed (9→10).
- A sync only after the gate projection did not prevent the hang (10→11). Skipping the product sync in the hand-written SwiGLU probe also failed (11→12). Limiting Fusion `max_graph_size` to 8 did not help (12→13).
- The Burn-only regression workload (20 512×512 matmuls followed by B=4,T=64 SwiGLU forward/backward) passed in 28.4 s. Its immediate pre-run Spark Xid count was not captured; the post-run count was 13.
- The production `SwiGluStage` experiment with `Device::flush()` timed out after stage 4 and was followed by count 14. Replacing it with `Device::sync()` also timed out; the subsequent count was 15. A later all-sync manual variant timed out after stage 4, with count 15→16. The earlier all-sync probe had passed once, so that outcome was not repeatable. The monotone sync-removal search was stopped because even the all-sync manual variant no longer reproduced a pass.

These observations do not isolate a faulty GDN-2 write or a single slow GDN-2 dispatch. The no-GDN-2 control passes, full Fusion logging changes the result, and repeated all-sync behavior is inconsistent. Together with Xid 109 and concurrent llama services on the Spark, the current diagnosis is a GB10 Vulkan driver/firmware scheduling issue, not a demonstrated GDN-2 correctness defect. No synchronization workaround is retained in the encoder.
