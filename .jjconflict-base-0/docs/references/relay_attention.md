# Relay attention reference note

## Published foundations

- Iz Beltagy, Matthew E. Peters, and Arman Cohan, [*Longformer: The Long-Document Transformer*](https://arxiv.org/abs/2004.05150) (2020). The relevant precedent is sliding-window attention combined with global connectivity while keeping attention work linear in source length for a fixed window/global set.
- Joshua Ainslie et al., [*ETC: Encoding Long and Structured Inputs in Transformers*](https://aclanthology.org/2020.emnlp-main.19/) (EMNLP 2020). The relevant precedent is an added global-token bank, with global-local interactions distinct from source tokens.
- Hugging Face Transformers Longformer implementation, [`modeling_longformer.py`](https://github.com/huggingface/transformers/blob/59eed1a6ba3566d5d4e8bec23bc1a21bfbda3e84/src/transformers/models/longformer/modeling_longformer.py), commit `59eed1a6ba3566d5d4e8bec23bc1a21bfbda3e84` (2026-09-17). This is an immutable implementation reference for sliding-window/global attention behavior and separate projections. It designates source positions as global; this project does not adopt that API.
- Manzil Zaheer et al., [*Big Bird: Transformers for Longer Sequences*](https://arxiv.org/abs/2007.14062) (2020), is contextual comparison only. Random attention blocks and token-selection approximations are not part of this design.

## Project-specific adaptation

The [relay equations](../SPEC_v1_3_correction.md) are a project-specific adaptation,
not a faithful reproduction of one reference. Native A5 uses H6/H12/H13/H19.
Each uses separate source Q/K/V/O and relay K/V, eight heads x64 and16 document-local
relays; intermediate H also has relay Q/O. Source queries normalize once over
their inclusive radius128 window plus relays. Intermediate relay queries normalize
once over all valid own-document source positions plus relays. Both branches read
the same pre-stage state, never that stage's newly updated relay output.

Relays are an oHC sidecar `[number_of_documents,16,4,512]`; the flattened document index follows row order, then document order within packed rows. Packed examples never share relay state or source keys. Padding is excluded from source-key sets. Source positions and relays have separate learned projections; relays do not receive source RoPE positions or source offsets (relay Q/K are unrotated, as in earlier checkpoints). Their vectors cannot be span, evidence, or pointer candidates.

The terminal native A5 hybrid (block19) is source-only: its relay Q/O linears, relay-query read,
relay-output projection and oHC relay write do not exist/run. Relay K/V remain fully task-connected through
the source output. The sidecar returned after this stage is its unchanged input, the last state consumed by
source attention, not a new supervised output. This removes `2·(512²+512)=525312` task-unused parameters
without an auxiliary loss or an extra synchronous pass. `LocalGlobalRelayAttention::forward` returns
`(source_output, Option<relay_update>)`; `None` means the architecture has no later relay-update consumer.
Native configuration selects this from the actual last hybrid position, not a legacy-math runtime switch.

Native record loading is not migration. The explicit v9 importer intentionally
drops obsolete terminal `relay_query`/`relay_output` weights, biases and optimizer
state; the six retained projections and source-bank contracts remain.

Intermediate relay queries run as one read batched over documents, with scores of shape `[D_exec,H,16,T_physical+16]`. `D_exec` is the execution document axis, including padded documents. Each document's source rows are gathered with `layout.document_rows` and masked by `layout.document_outside`, and each document sees only its own16 relay keys. Padded documents are masked by `document_valid`, so their relay projection outputs and gradients are zero. The source-window kernels are unchanged; the wrapper reuses prebuilt `document_id`, rows, start and end metadata. Terminal hybrids omit this entire relay-query branch.

Mask layout fix (EXP-004): the private `relay_outside_mask` (called by `relay_read`) builds the document and relay base mask and then passes it to the new shared helper `materialized_attention_mask(mask, full_shape)` (`pub(crate)` in `relay.rs`), which expands it to the logical `[D, H, 16, T + 16]` boolean shape, flattens it to one dimension and restores the shape, so the full mask is materialized once in memory; the CubeCL reshape takes the recompute path for the `[K, 0, 0, 1]` broadcast strides. The test and timing callers that pass a generic mask (`relay_tests.rs`, two dense oracles; `tests.rs`, `dense_run`) now use the same helper; masks that were already dense only needed view changes. Before the fix the mask kept its broadcast (stride-0) layout: in a small GPU fixture with `D = 8`, `H = 8`, 16 relays and `T = 48` the old mask had 512 bytes of physical storage for 65,536 logical boolean elements. The main agent's CUDA memory-sanitizer run on the old code reported 2,241 errors, reading up to 231 bytes past a 512-byte allocation (reported by the main agent, not re-run here). No vendored code, kernel, weight or attention math changed. The new CUDA test checks the production helper's physical strides and storage bytes before attention, without running an unsafe broadcast baseline on the GPU. After the fix the two CPU tests passed (`runs/exp/exp004-heads-20261019/cpu-index-debug.json`) and the CUDA test passed under `compute-sanitizer --tool memcheck` with 0 errors (`runs/exp/exp004-heads-20261019/materialized-mask-probe.json`). Tests: `exp004_relay_mask_materializes_broadcast_layout_and_preserves_all_logical_values_cpu`, `exp004_eight_head_relay_read_matches_independent_dense_mask_values_and_gradients_cpu` and the CUDA test `exp004_cuda_production_relay_dense_mask_storage_and_attention_match_independent_oracle`, all in `relay_batch_tests.rs`.

The execution document axis is global: it flattens the real documents of all physical rows (`DocumentLayout::document_count`) and is padded to the next power of two (`document_capacity`, `with_document_padding`). Appended empty batch rows are not documents, and padded documents have the empty token range `T..T-1`. The cached `BatchLayout` holds per-token document-local positions (`position_ids = t - doc_start`), document IDs and per-document rows, start, end, validity and outside masks. The encoder's relay bank is initialized at `D_exec` with padded documents filled with zero; no parameters or stages are added. The denoiser's `SparseGlobalAttention1/2` banks stay source-only over `T` and have no relay axis.

The local-plus-relay source softmax is one normalization, not an addition of separately normalized outputs. Production score storage stays proportional to `T(257+16)+16(T+16)` per document/head at intermediate hybrids; terminal hybrids omit the second term. No stage materializes `[B,8,T,T]`. Non-hybrid blocks pass relay state through unchanged; intermediate hybrids update it synchronously and the terminal hybrid only reads it. The relay bank is complementary to, and does not replace, the denoiser's two exact source-position retrieval modules.

Custom backward kernels read upstream gradients through their tensor strides and write relay-key/value gradients through the allocated output strides. Relay-key backward workgroups are spread across both X and Y dispatch dimensions. Numerical coverage includes eight-head transposed source/relay tensors with nonuniform transposed upstream gradients; the encoder contract test runs actual stages 6–11 and checks relay identity through stages 7–10 plus stage-11 gradients to stage-6 relay state and learned initialization.
The encoder gradient regression uses source-only stage-11 objectives, with stage-6 source streams detached in both branches. One branch captures a detached stage-6 relay leaf; the other retains the relay graph back to learned initialization. Both require finite, nonzero gradients, so a direct final-relay residual loss cannot satisfy the test when relay-to-source gradients are disconnected. Distant forward communication is covered separately by the relay-stage-pair two-hop test.
Relay dispatches use the same device-aware X/Y grid split as local attention. All source and relay kernels flatten the grid and uniformly terminate excess groups before metadata access; the 512-document backward oracle checks every relay-gradient element, including the final element. An injected-X regression verifies the observed split geometry and compares hybrid source forward and backward results with the oracle.

CPU tests in `crates/dre-attention/src/relay_batch_tests.rs` compare the batched relay read with the earlier per-document computation: `exp004_batched_relay_read_matches_legacy_values_and_gradients_cpu` (values and gradients), `exp004_relay_batch_padding_preserves_values_leaf_and_parameter_gradients_cpu` (a `B4/D8` padded layout against `B2/D3`: values, source and relay leaf gradients, and gradients of all eight projection weights and biases) and `exp004_document_position_gather_matches_legacy_rotary_and_f64_cpu` (the shared rotary gather, see `local_attention.md`). The per-document CPU references exist only in tests; the production CubeCL kernels are unchanged.

The source-only terminal regression `terminal_relay_source_only_preserves_source_values_and_gradients_cpu`
(with an opt-in `_cuda` variant) compares actual full and terminal modules with identical six retained
projections on packed documents/padding. Its loss uses source outputs only: values, source/relay leaf
adjoints and every retained weight/bias adjoint agree; full-module terminal Q/O have no gradient, while
terminal K/V and relay inputs train. It also checks the removed parameter count. Whole-encoder gradient
coverage likewise uses only early/final source banks; it no longer adds a final-relay synthetic loss.
These new regressions are authored, not yet integrated-verification results.

