# Relation slots, source reads and graph interaction

This reference describes native A5 relation representations. The
[joint circuit](joint_circuit.md) defines probability/loss, and
[learned selection](a5_mentions_first.md) defines the ten-call controller.
Historical soft-progress, corruption and alternate training drivers are not runtime policies.

## Sources and adaptation

- [Soft-Masked Diffusion Language Models](https://github.com/IBM/soft-masked-diffusion-language-models/tree/8c3ec65872f6943ad366ffac877a0d6d8cffe29e):
  soft field embedding precedent, not the current multi-call training objective.
- [TPLinker](https://arxiv.org/abs/2010.13415): source-anchored extraction semantics,
  not a source of generated entity strings.
- [Longformer](https://arxiv.org/abs/2004.05150): separate attention projections;
  the two relation-query-to-all-source reads here are an extraction adaptation.

Only annotation fields are refined. Raw source and tokens remain fixed; source
positions, not vocabulary-output embeddings, represent mention/evidence boundaries.

## Pooling and queries

Mention token pooling is attentive over each exact mention; entity pooling is
attentive over mentions. Supplied/gold banks preserve logical entity IDs and use
learned alias choice for the selected pair spans. Predicted banks link mentions,
then use learned component/alias utilities; no alias Cartesian product is added.
Type embeddings apply only when types are given.

Pair features combine endpoint entity vectors, direction and14 log-distance
buckets from the closest mention pair. Interleaved subject/object indices share
one gather without changing directed feature order. Mention pooling computes
source scores once and executes global tiles of64 mentions with host-built
padding. Dummy rows have one finite key and are removed; empty mention rows skip
the source projection. Every real mention remains represented.

The phase-1 baseline has its own final-bank attention/head. Its12 serialized
tensors and the10 frozen pair tensors remain native checkpoint records even when
not updated by phase2. Their presence is not an alternate deployed model.

## Two exact source reads

Every executed denoiser call performs S1 over the stage5 source bank, graph
interaction, then S2 over stage20. Each read has independent Q/K/V/O and projects
its source bank once, retaining the training graph. Per head:

`q_next = q + W_O softmax_t(W_Q RMSNorm(q) K^T / sqrt(64) + mask) V`.

The softmax includes every valid source position in the query's document. Scores
are query-to-source `[B,8,M,T]`, not source-to-source `[B,8,T,T]`. There is no
sampled-key/top-K retrieval or relay substitution. Slot chunking preserves support
and order; zero queries skip reads. Exact masked read arithmetic remains FP32.
Both early/final banks retain gradients and distant-source access independently
of encoder relay communication.

## Graph interaction

The graph step is pre-norm residual8-head attention on explicit CSR neighbors,
then a pre-norm residual width512 SwiGLU update. Neighbors are same-document slots
sharing a **known** subject/object identity plus self. Unknown identity is not a
shared entity. Source proposal queries are self-only until a real entity bank
exists; every entity-sharing edge then remains, with no neighbor cap. Packing and
execution padding never join documents.

CSR normalization saves separate FP32 maxima/shifted totals and reconstructs
`exp(score-maximum)/total` in both Q and K/V adjoints. No clipping or rounded
log-normalizer replaces this law. Independent references cover equal finite
scores at±1e8, nonzero gradients and strided/sliced inputs/upstreams.

## Evidence and output

Evidence start/end heads score all own-document source positions from final source
features; both share one visibility column. Only released gold evidence supervises
them. Missing evidence is unknown, not proof of absence or an invented sentence
span. Current evidence loss and soft updates remain separate from the five-field
relation/endpoint circuit.

Grounded output uses the exact sampled committed label, learned Fact validity,
compatible Duplicate group admission/representative utility, entity links and
mandatory hard projection. Raw Fact probability is not calibrated relation
confidence. Selected spans must belong to their entity groups. See
[shared heads and byte coordinates](span_pointer.md).

## Numerical requirements

Retain independent mention-pooling/pair-feature forward and repeated-index VJP
references, full-source read/remote-needle and both-bank gradient checks, graph
identity/isolation/stable-normalizer checks and dirty-padding safety. Select unused
positions before arithmetic; multiplication by zero does not isolate NaN/Inf.
Exact zero-mass entropy selects zero entries out before log, preserving every
positive value and invalid-mass errors. These are component requirements, not
quality or throughput measurements.
