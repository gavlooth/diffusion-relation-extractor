# Local window attention

## Reference

- Longformer version: arXiv:2004.05150v2, submitted 2 Dec 2020: https://arxiv.org/abs/2004.05150
- Official repository: https://github.com/allenai/longformer
- Repository commit: `caefee668e39cacdece7dd603a0bebf24df6d8ca` (latest commit returned by GitHub API).

The paper's §3.1 defines sliding-window attention: each token attends to a fixed window centered on itself, with local attention complexity linear in sequence length for fixed window width. Its Eq. (1) is scaled dot-product attention:

\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^T/\sqrt{d_k})V.
\]

## Implemented equations and adaptations

The encoder follows the normative local-attention equation in SPEC §3.1:

\[
L_t=\operatorname{softmax}\left(Q_tK_{\mathcal W(t)}^T/\sqrt{64}\right)V_{\mathcal W(t)}W_O,
\quad \mathcal W(t)=\{k:|t-k|\le128,\;doc\_start[t]\le k\le doc\_end[t]\}.
\]

The current implementation computes the exact bidirectional radius-128 window from `doc_start`/`doc_end` for each query. Source Q/K rotary coefficients come from one gather of Burn's `RotaryEncoding.freq_complex` indexed by `layout.position_ids`, which count from each document's start, so positions restart at every document; padded positions get zero. This replaces the earlier per-document RoPE loop, and the hybrid relay stages use the same gather for their source Q/K (relay Q/K stay unrotated). `relay::batch_tests::exp004_document_position_gather_matches_legacy_rotary_and_f64_cpu` compares the gather with the per-document rotary and an analytic `f64` reference. Padding queries write zero output and neutral normalization statistics `(maximum=0, total=1)`. These choices follow SPEC §3.1 and PLAN §2.2 rather than Longformer's global-token or dilation variants.

The CubeCL forward kernels perform online FP32 softmax and save output plus a `[B,H,T,2]` FP32 tensor containing each row's maximum and shifted normalizer `total = sum(exp(score - maximum))` separately. Every local and hybrid backward pass reconstructs probabilities as `exp(score - maximum) / total`. Saving only `maximum + ln(total)` loses the normalizer when the score magnitude exceeds FP32's precision: two equal scores near `-8e32` would both reconstruct as probability one instead of one half. Normalization statistics are accessed through their allocated strides, including pitched CUDA rows. Backward uses a query-owned dQ pass and a key-owned dK/dV pass without floating-point atomics. The local kernels tile source keys/values (and queries/output/gradients in key backward) through shared memory; the CPU f64 oracle and tensor-op oracle are in the attention crate for testing.

Backward reads the upstream gradient through its tensor strides because layer composition can provide transposed views. The `attention_kernel` test accepts `DRE_ATTN_T` as a comma-separated size selector and prints forward/backward timings for diagnosis. On the DGX Spark, isolated attention tests at T=257, 777, 2048, and 4097 passed with unchanged Xid counts; the unfiltered test hung during backward after earlier forward cases and produced Xid 109. The same large-size case passed alone. This multi-case Spark failure is recorded as a platform Xid issue; rerun the unfiltered test on the local Intel GPU.

Attention launches cap the X grid dimension to both the adapter limit and 65,535, place remaining workgroups on Y, and flatten the grid in each kernel. Excess workgroups terminate before reading document metadata or entering barrier-bearing work. Injected-X regressions verify the actual split geometry and compare local and hybrid source-attention forward and backward results against their oracles; a separate dispatch test covers the 65,535-workgroup boundary.

Both local-only and hybrid source-attention forward kernels initialize the online maximum from the first eligible score, not a finite negative sentinel. The streaming tensor-op oracle follows the same rule, gives masked keys exactly zero weight, and returns zero for padding with no eligible keys. This avoids a zero normalizer when every finite score lies below `-1e30`. `attention_extreme_negative_single_key_is_exact` checks the kernel and oracle against the exact one-key result (including zero Q/K gradients, unit V gradients, and zero padded outputs/gradients) at a score near `-8e32`; `relay_attention_extreme_negative_single_effective_key_is_exact` checks the hybrid kernel with lower-scoring relay keys whose relative weights underflow to zero. These regressions use the known result rather than agreement between implementations sharing the same initialization.

The equal-score regressions `attention_extreme_negative_equal_keys_preserve_backward_normalizer` and `relay_attention_extreme_negative_equal_keys_preserve_backward_normalizer` cover the multi-key case missed by an effective-single-key test. Both check custom kernels and tensor-op oracles against known probabilities: two equal source keys yield unit V gradients when summing both query outputs, and two source plus sixteen relay keys yield `1/18` V gradients for a loss on one query. Zero values make the expected Q/K gradients exactly zero; the local case also checks padded outputs, gradients and neutral statistics.

The separate-statistics change passed CUDA acceptance on the Spark with serial, guarded 600-second scopes and a fresh `CUBECL_ENVIRONMENT` per group: all four `extreme_negative` cases, five other `relay_tests` cases (including the 512-document and two-hop regressions), `attention_backward_tiny`, both `forced_split` cases, both BF16 f64-oracle cases, and isolated `attention_kernel` runs at `DRE_ATTN_T=100,257,777,2048,4097`. Each kernel size ran in its own process rather than repeating the previously recorded multi-size Spark failure. Logs and guarded command/resource reports are under `runs/prod/phase2-perf/hunt2-lse/` on the Spark.

## Differences from the publication

Longformer combines local window attention with task-selected global tokens; this encoder component has no global tokens. The paper also describes optional dilation and experiments with autoregressive attention. Neither is used here: the spec requires bidirectional non-dilated local attention. The paper does not specify document packing, padding behavior, per-document RoPE resets, the radius-128 configuration, or the exact offset-streaming implementation. These are explicit project adaptations, not exact Longformer reproductions.
