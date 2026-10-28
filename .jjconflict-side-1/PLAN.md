# Current native v10 implementation contract

[SPEC](docs/SPEC.md) defines the task and architecture; component references retain
mathematics and independent numerical requirements. This document authorizes no
trainer lifecycle change, restoration or deployment.

## Source and runtime state

- Pinned remote v10 source: `fbfa23d0103aab7f5e1bed8ff78f84c6bef1c2f2`.
- Source recovery locators: pre-strip
  `d551da852cce45d1a71b1660be044bb64a39cd05` and verified pre-cap
  `5a843144fd9e043de1e1068e802bb864f5c464cc`. Historical implementation detail
  belongs in those source trees, not parallel runtime generations.
- Immutable native-v9 donor/rollback source:
  `ba30ca3e337f28f8a5f2ad5eefebafffa434d240`; clean stop **9520**,
  **103,890,599** consumed tokens. Preserve checkpoints and evidence.
- Native-v10 recall is **unmeasured**. Component/import/source checks establish
  neither quality nor workload admission. Live options, checkpoint/LR, allocation
  recovery, exclusions, heartbeat and rollback belong to the
  [production record](docs/benchmarks/prod_training.md).

## Current architecture

A5 is exactly `LWNKFHWNKFKHHWNKFKHF`: twenty oHC read/operator/write stages,
width512, four streams. L1 is local-only; W2/7/14 use fixed db10 WNet J4;
N3/8/15 use compact Lngram; K4/9/11/16/18 are independent bidirectional
KronLSTM/HOLA; H6/12/13/19 use16 document-local relays. F5/10/17 have inner1024
and F20 has2048. Source banks follow5/20; terminal H19 reads relay K/V but has no
unused relay Q/O/update.

Each K direction has four heads/key32/value64, independent projections,
convolution, state and cache. Reverse each packed document before convolution,
scan and HOLA, then realign. Logical span256, retained capacity64 and numerical
tile16 are independent. Memory reads only clean source, never labels, guesses,
padding or neighboring documents. The reusable mixer code source is
`delta-block-lm` revision `6231ba0ae9be3320fbe84b7888eed3b6fed6bc44`, not a
tensor donor. [Kron/HOLA](docs/references/kron_hola.md),
[relay](docs/references/relay_attention.md), [WNet](docs/references/wavelet.md),
[Lngram](docs/references/lngram.md) and [oHC](docs/references/ohc.md) retain details.

## Extraction and learning invariants

- Preserve raw UTF-8 and input token IDs. SentencePiece Unigram/byte fallback and
  raw/NFC alignment produce exact half-open source-byte spans, never generated text.
- Apply requested-schema legal labels, including NO_RELATION, before every
  normalization, target, sample, energy and projection operation. Namespace labels
  remain distinct. Unknown annotations are not negatives; gold IDs are not policy inputs.
- Encode/run H2 once. Full legal token-plus-NONE support remains. Learned component
  and alias utilities select at most32 predicted components/992 ordered non-self
  pairs; aliases remain metadata. Supplied/gold inventories are not truncated by
  that predicted-bank limit and share learned alias pooling.
- Learn per-document continue/form-bank and per-query continue/commit. Ten calls
  remain available with pair work reserved before exhaustion. Singleton zero
  dependence is not readiness. Commitments are absorbing; report forced completion
  separately and never impose a batch-wide readiness vote.
- Preserve K64/AdamW/no EM, homogeneous shared transition, full two-axis group gate,
  unrestricted leaves, stable log arithmetic and exact conditional inverse-CDF
  sampling. Indexed RNG uses source/schema/selected spans, call/field/update/
  occurrence, not bank rank, physical packing or retry order.
- Fact is trained validity. Duplicate handling uses compatible learned group
  admission/representative utility. Selected-label features use the exact sampled
  label and last-executed conditional excluding its own R commitment. Empty
  assertions stay zero-row; rejection cannot replace a committed label.
- Frozen mandatory ontology rules remain active with energy off. Energy-off
  bypasses learned features; uncertain predicted types never become hard facts.
- Joint full/partial-event NLL uses supplied-only evidence, equal available-call
  `/10D`, deterministic1:1 gold/predicted banks and coherent union alternatives.
  Missing calls have no invented loss; known-only auxiliary masks/detach rules stay.
- Action inputs/advantages are detached. Sum complete eligible trajectory scores
  with `refinement_action_loss_weight / D`, with no realized-count or horizon
  divisor. Baseline MSE alone averages eligible non-cap decisions per document.
  Unknown-owner/cap-only records supply no action supervision. Preserve the
  dimension-weighted compute proxy/coefficient0.01, not measured-second rewards.

## Native identity, import and strip boundary

Required identities:

- model: `multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10`;
- output: `learned_output_heads_v10`;
- mixer: `kron_hola_bidirectional_clean_source_v1`;
- circuit: `shared_hmm_group_width2_unrestricted_leaf_odds_v2`;
- commitment: `learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.

Ordinary resume rejects incompatible architecture. The sole explicit preparation
route is `prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT`, without launching
training. The new destination is outside the immutable checksummed source. The
[import ledger](docs/references/joint_circuit.md#extended-explicit-v9-to-v10-import-contract)
classifies each tensor exactly once as copy, row subset, drop or fresh; missing/
unexpected tensors fail. Preserve retained bytes/IDs/moments/clocks, effective LR,
Lngram profile, loader/RNG/history and token/update clocks. Fresh IDs are disjoint
from every donor ID, with lazy-zero/time0 Adam until the first gradient/time1.
Invalid calibration and previous selection/quality scores clear. Import does not
preserve the source function or promise equivalent F1.

Keep exactly **719 native parameter records:509 exact copies +2 row subsets +208
fresh** with names/shapes/dtypes/IDs, initialization/math/order and serialization
containers intact. This includes all five floating-consumed key/evidence biases,
12 phase-1-only baseline tensors and10 frozen pair tensors. Mathematical
redundancy or a few nonzero gradient groups do not establish leaf deletion safety.
Current import/reload, optimizer and meaningful safety/consumer assertions remain.

CPU-only `param_count --bundle NATIVE_V10_BUNDLE [--json]` or
`--config NATIVE_CONFIG.json` requires exactly one input and native20/10 identity.
Bundle accounting compares saved names/shapes/dtypes against constructed metadata
and retains stored IDs; it does not load payloads, check checksums or prove participation.

## Recall evidence and validation discipline

Historical cohort:54 row occurrences,53 unique hashes,287 gold relations,
validation identity prefix **`f1c5`**. Baseline **TP28/FP14/FN259**. The16 lost
recoveries partition exactly into **7 wrong-R +3 Duplicate +3 component-cap +3
alias-choice** losses. Retain all four repairs: schema/logical-RNG handling with
learned commitment, compatible Duplicate grouping/representative utility, learned
component admission and learned alias choice. These historical counts do not
measure native-v10 recall. Historical v6@9600 is not new v9 evidence. Immutable
locators: `~/.cache/dre-recall-trace/{full54,followup866,proposals027}/`.

Compare matching evaluator/cohort/row occurrences and exact native labels only.
Unknown/unmapped pairs remain unscored. Validation is selection data; frozen test
is a once-selected reporting action, never fitting data. Checked diagnostics are
non-selection data and historical overlap must remain disclosed.

## Focused verification contract

Keep independent f64 forward/VJP references, packed/cache/document isolation,
exact circuit events/observed gradients/zero mass, indexed RNG replay, UTF-8 byte
grounding, learned singleton deferral, logical `/10D`, detached actions, empty
groups and retained/fresh Adam/LR/import/reload checks. CUDA twins remain opt-in;
CPU checks are not native-v10 CUDA/BF16, quality or resource acceptance.

FP32 elementwise rule: `|x-ref| <= atol + rtol*|ref|`, `rtol=1e-4`,
`atol=1e-5*max(rms(ref),s0)` with declared positive s0. Masked zeros are exact.
Report max absolute/relative and p50/p99 normalized error. Validate independent
f64 analytic gradients in at least8 random unit directions, central difference
`h=1e-6*max(rms(x),1)`, tolerance
`1e-7*max(norm(gradient),g0)+1e-6*abs(d)`, positive declared g0, away from
nondifferentiable boundaries. Production gradients use the elementwise rule.
Discrete addressing uses its independent counterfactual-surrogate oracle, not
finite differences through hard bits. [Precision](docs/references/precision.md)
defines explicit component-gated mixed precision and backend safety.
