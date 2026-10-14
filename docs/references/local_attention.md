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

The current implementation computes the exact bidirectional radius-128 window from `doc_start`/`doc_end` for each query. The layer applies Burn's RotaryEncoding to each document slice, so positions restart at each document start. Padding queries write zero output and zero log-sum-exp. These choices follow SPEC §3.1 and PLAN §2.2 rather than Longformer's global-token or dilation variants.

The CubeCL forward kernel performs online FP32 softmax and saves output plus log-sum-exp. Its backward uses a query-owned dQ pass and a key-owned dK/dV pass without floating-point atomics. It uses per-thread register arrays and no shared-memory tiles, so its shared-memory use is zero. The CPU f64 oracle and tensor-op oracle are in the attention crate for testing.

Backward reads the upstream gradient through its tensor strides because layer composition can provide transposed views. The `attention_kernel` test accepts `DRE_ATTN_T` as a comma-separated size selector and prints forward/backward timings for diagnosis. On the DGX Spark, isolated attention tests at T=257, 777, 2048, and 4097 passed with unchanged Xid counts; the unfiltered test hung during backward after earlier forward cases and produced Xid 109. The same large-size case passed alone. This multi-case Spark failure is recorded as a platform Xid issue; rerun the unfiltered test on the local Intel GPU.

Attention launches cap the X grid dimension to both the adapter limit and 65,535, place remaining workgroups on Y, and flatten the grid in each kernel. Excess workgroups terminate before reading document metadata or entering barrier-bearing work. Injected-X regressions verify the actual split geometry and compare local and hybrid source-attention forward and backward results against their oracles; a separate dispatch test covers the 65,535-workgroup boundary.

## Differences from the publication

Longformer combines local window attention with task-selected global tokens; this encoder component has no global tokens. The paper also describes optional dilation and experiments with autoregressive attention. Neither is used here: the spec requires bidirectional non-dilated local attention. The paper does not specify document packing, padding behavior, per-document RoPE resets, the radius-128 configuration, or the exact offset-streaming implementation. These are explicit project adaptations, not claims of exact Longformer reproduction.
