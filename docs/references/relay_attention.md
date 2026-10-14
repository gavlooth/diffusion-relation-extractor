# Relay attention reference note

## Published foundations

- Iz Beltagy, Matthew E. Peters, and Arman Cohan, [*Longformer: The Long-Document Transformer*](https://arxiv.org/abs/2004.05150) (2020). The relevant precedent is sliding-window attention combined with global connectivity while keeping attention work linear in source length for a fixed window/global set.
- Joshua Ainslie et al., [*ETC: Encoding Long and Structured Inputs in Transformers*](https://aclanthology.org/2020.emnlp-main.19/) (EMNLP 2020). The relevant precedent is an added global-token bank, with global-local interactions distinct from source tokens.
- Hugging Face Transformers Longformer implementation, [`modeling_longformer.py`](https://github.com/huggingface/transformers/blob/59eed1a6ba3566d5d4e8bec23bc1a21bfbda3e84/src/transformers/models/longformer/modeling_longformer.py), commit `59eed1a6ba3566d5d4e8bec23bc1a21bfbda3e84` (2026-09-17). This is an immutable implementation reference for sliding-window/global attention behavior and separate projections. It designates source positions as global; this project does not adopt that API.
- Manzil Zaheer et al., [*Big Bird: Transformers for Longer Sequences*](https://arxiv.org/abs/2007.14062) (2020), is contextual comparison only. Random attention blocks and token-selection approximations are not part of this design.

## Project-specific adaptation

The design in `SPEC_v1_3_correction.md` is a proposed architecture, not a faithful reproduction of any one reference. Exactly two existing encoder attention stages (6 and 11) become hybrid local/global-relay stages; no stage is added. Each stage has distinct source and relay Q/K/V/O projections, eight heads of width 64, and 16 learned relay slots. Source query `i` normalizes jointly over its source positions in the inclusive radius-128 window and all 16 relay keys. Relay query `a` normalizes jointly over every valid source key of its own document and all 16 relay keys. Source and relay outputs use the same pre-stage state.

Relays are an oHC sidecar `[number_of_documents,16,4,512]`; the flattened document index follows row order, then document order within packed rows. Attention is performed independently per document, so packed examples never share relay state or source keys. Padding is excluded from source-key sets. Source positions and relays have separate learned projections; relays do not receive source RoPE positions or source offsets. Their vectors cannot be span, evidence, or pointer candidates.

The local-plus-relay source softmax is one normalization, not an addition of independently normalized local and relay outputs. Production score storage must stay proportional to `T(257+16) + 16(T+16)` per document/head; it must not materialize a `[B,8,T,T]` attention matrix. Relay state passes unchanged through stages 7–10, updates synchronously with source state at stages 6 and 11, and has no role at stage 1. The relay bank is complementary to, and does not replace, the denoiser's two exact source-position retrieval modules.

Custom backward kernels read upstream gradients through their tensor strides and write relay-key/value gradients through the allocated output strides. Relay-key backward workgroups are spread across both X and Y dispatch dimensions. Numerical coverage includes eight-head transposed source/relay tensors with nonuniform transposed upstream gradients; the encoder contract test runs actual stages 6–11 and checks relay identity through stages 7–10 plus stage-11 gradients to stage-6 relay state and learned initialization.
Relay dispatches use the same device-aware X/Y grid split as local attention. All source and relay kernels flatten the grid and uniformly terminate excess groups before metadata access; the 512-document backward oracle checks every relay-gradient element, including the final element. An injected-X regression verifies the observed split geometry and compares hybrid source forward and backward results with the oracle.

