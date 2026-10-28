# Relay attention equations and native schedule

[SPEC](SPEC.md#2-backbone-tensor-contract-and-layer-accounting) defines native A5:
`LWNKFHWNKFKHHWNKFKHF`,20 stages, H at6/12/13/19 and source banks after5/20.
This reference retains the relay mathematics, not a separate configuration or
historical amendment workflow. It authorizes no launch or architecture change.

## Persistent source and relay state

Source streams are `[B,T,4,512]`; each document owns16 learned relay slots with
four-stream state `[N_doc,16,4,512]`. Non-H operators pass relay state through
unchanged. Stage1 is local-only. H6/H12/H13 update source and relays synchronously;
terminal H19 only reads relay K/V for source output and has no relay Q/O/update.
Relays are not tokenizer entries, source positions, entity spans or evidence.
They have no raw offsets or source RoPE positions. Packed documents never share
relay state, source keys or initialization instances.

## Required attention pattern

For a source query i, let

`W(i)={j in the same document: max(start,i-128)<=j<=min(end,i+128)}`.

With own-document relay set G of16 slots:

- Source i reads exactly `W(i) union G`.
- Each intermediate relay reads every valid source position of its document and G.
- Source and relay branches consume the same **pre-stage** state. Newly written
  relays cannot feed source output in the same stage.

Take oHC readouts U_source and U_relay, each width512. Independently project
source Q/K/V/O and relay K/V plus nonterminal relay Q/O, using8 heads x64.
For either valid query row, compute

`Y_i = concat_heads(sum_(j in allowed(i)) softmax_j(q_i^T k_j/sqrt(64)+b_ij) v_j) W_O`.

The source window and relays share **one softmax**, not independently normalized
outputs added together. Source padding and foreign documents are excluded before
normalization. Each nonterminal output enters its corresponding oHC write
`X_next=Q X + gamma b f^T`; terminal relay state remains its input. The orthogonal
term alone preserves norm, not the additive residual write.

This is a project adaptation of global-local attention, not a faithful reproduction
of one paper. Added oHC relays provide compressed document communication; they do
not promise exact arbitrary distant-token retrieval. The denoiser still executes
two independent exact all-source reads on every call, with source-only K/V length T
from stages5/20. Neither relay slots nor HOLA cache entries replace those positions.

## Shape, masking and complexity

A nonterminal hybrid has at most
`T*(2*r+1+G)+G*(T+G) = T*(2*r+1)+2*T*G+G^2` score entries per document/head,
with r128 and G16. Terminal H omits the relay-query term. Fixed window and relay
count give linear-in-T encoder attention; production never allocates source
`[B,8,T,T]`. Dense masked short-sequence attention is an independent oracle only.
Projection cost, memory traffic and runtime are not determined by score counts.

Document-indexed relay reads use a materialized full logical mask before backend
attention, excluding foreign/padded documents. Document-relative source positions,
strided upstream gradients and split X/Y dispatch remain explicit. Empty execution
documents have zero output/gradient and do not become real documents merely because
a physical batch row exists. [Relay implementation notes](references/relay_attention.md)
retain batching, mask layout, stride and backend regression details.

## Current numerical and functional requirements

- Check exact20-stage descriptors, three Lngrams and four SwiGLUs; only F20 is2048.
- Compare local and hybrid forward/VJP against independent dense masked references,
  including nonuniform transposed upstreams, padding and packed isolation.
- Check a single source window-plus-relay softmax, independent source/relay
  projections and no same-stage distant-source shortcut.
- Check relay persistence through non-H stages and nonzero source-loss gradients
  to earlier relay state/learned initialization, without a synthetic final-relay loss.
- Compare terminal source-only values, source/relay adjoints and all retained
  projection adjoints with the full-module source-output reference. Relay K/V
  remain trainable; absent terminal relay Q/O are not extra parameters to restore.
- Check actual launch-grid splitting, materialized masks, zero padded gradients,
  SO(4) orthogonality and immutable source bytes/token IDs.
- Check the two separate denoiser reads, full source support, early/final bank
  gradients and remote-needle access independently of relay communication.

These are test contracts, not new execution results or native-v10 admission.
[PLAN](../PLAN.md#focused-verification-contract) and [precision](references/precision.md)
define numerical tolerances and the separate quality/resource boundary.

## Published foundations and project adaptation

- [Longformer](https://arxiv.org/abs/2004.05150): local windows plus global
  connectivity with linear score work for fixed window/global count.
- [ETC](https://aclanthology.org/2020.emnlp-main.19/): added global-token roles,
  distinct from source positions. Our16-slot persistent four-stream sidecar,
  stage allocation and terminal source-only consumer are extraction adaptations.
- [Immutable Longformer implementation](https://github.com/huggingface/transformers/blob/59eed1a6ba3566d5d4e8bec23bc1a21bfbda3e84/src/transformers/models/longformer/modeling_longformer.py):
  separate projection and masking reference, not its designated-source-global API.
- [Big Bird](https://arxiv.org/abs/2007.14062): contextual comparison only.
  Random blocks, approximate token selection, hashing and new sparse patterns are
  not equivalent implementations of this contract.

The papers establish building blocks, not the integrated extractor's measured
quality. The [native mixer](references/kron_hola.md), [oHC](references/ohc.md),
[local attention](references/local_attention.md) and [circuit](references/joint_circuit.md)
references retain their own component equations and adaptation boundaries.
