# Current v10 implementation and acceptance contract

This document describes the retained source and workflow. [SPEC](docs/SPEC.md)
defines the task and architecture; the component references define the mathematics.
It does not authorize stopping, starting, restoring or deploying a trainer.

## Source and runtime state

- Pinned remote v10 source: `fbfa23d0103aab7f5e1bed8ff78f84c6bef1c2f2`.
  The pipeline-audit P3 child `9c316129d89ba20b7d8db0dd8b50d982bd62bb29`
  is source-only and has not been deployed.
- The pre-strip restore snapshot is `d551da852cce45d1a71b1660be044bb64a39cd05`;
  forward history is `fbfa → 9c → d551 → strip`. The older pre-GDN-deletion
  tree is `f706cf12a739704130a3786565143d55770d1350`. These are source recovery
  locators, not instructions to overwrite a working tree or change a live run.
- Immutable native-v9 donor/rollback source:
  `ba30ca3e337f28f8a5f2ad5eefebafffa434d240`. Its clean stop was step **9520**,
  **103,890,599** consumed tokens. Preserve its checkpoints and evidence.
- An initial resource claim was withdrawn for record review. The first completed
  update9451 precedes the later refusal at pre-update step9451: the batch hashes
  differ. Both first v10 refusals match the corresponding v9 hashes, steps,
  8→4 plans and requested byte counts. This does not prove equal allocator peaks.
- The three excluded document identities/reasons are inherited unchanged from
  native9450, with **zero new v10 exclusions**. Sixteen v9 recoveries have sixteen
  root, supervisor and planning records each, not48 separate failures.
  Expected recovery is a warning, not an automatic fatal-state classification.
- Numerical/source checks do not grant workload admission or measure native-v10
  recall. Live operation belongs to the training operator; restoration or a new binary requires
  a separate decision, preserving the authorized checkpoint/options/LR.
  See the protected [production record](docs/benchmarks/prod_training.md).

## Current architecture

Native A5 is exactly `LWNKFHWNKFKHHWNKFKHF`, twenty oHC read/operator/write
stages at width512 with four residual streams. It has one local-only attention
stage, four hybrid relay stages, three WNet J4 stages, three compact Lngram stages,
five independent bidirectional KronLSTM/HOLA stages and four SwiGLUs. Original
SwiGLUs have inner width1024; only the final one has2048. Source banks are cached
after stages5/20. Terminal H retains relay K/V but has no unused relay Q/O/update.

Each K direction has four heads/key32/value64, independent parameters, convolution,
state and cache. Reverse each packed document before convolution/scan/cache, then
realign; reset at document boundaries. HOLA reads clean source only. Numerical
tile16, retained capacity64 and document-relative logical span256 are independent.
The exact reusable code source is `delta-block-lm` revision
`6231ba0ae9be3320fbe84b7888eed3b6fed6bc44`, not a learned-tensor donor.
See [Kron/HOLA](docs/references/kron_hola.md), [relay attention](docs/references/relay_attention.md),
[WNet](docs/references/wavelet.md), [Lngram](docs/references/lngram.md) and
[oHC](docs/references/ohc.md) for equations, initialization and adaptation rationale.

## Extraction and learning invariants

- Preserve raw UTF-8 bytes and input token IDs. SentencePiece Unigram, byte
  fallback and raw/NFC alignment support exact half-open source-byte spans;
  there is no text decoder or vocabulary-output head.
- Apply an explicit output-schema legal-label domain, including NO_RELATION,
  before normalization, targets, proposals, commitments, energy and projection.
  Namespace-qualified labels remain distinct. Unknown annotation coverage is not
  negative supervision; gold IDs never become deployed policy inputs.
- Encode and run the query-independent H2 mention head once. Source queries
  retain full legal token-plus-NONE support. Learned component admission and alias
  utility choose at most32 predicted components and992 ordered non-self pairs;
  aliases remain metadata rather than a Cartesian expansion.
- Learn per-document continue/form-bank and per-query continue/commit actions.
  Ten calls remain available, with pair work reserved before the cap. A singleton's
  zero dependence is not readiness. Commitments are absorbing; forced-cap
  completion is reported separately. Compatible buckets must not impose a
  batch-wide readiness vote.
- Keep K64/AdamW/no EM, the shared homogeneous transition, full two-axis group
  gate, unrestricted leaves, stable log-space arithmetic and exact conditional
  inverse-CDF sampling. Logical RNG keys use source/schema/selected spans,
  call/field/update/occurrence, not bank rank, packing or retry order.
- Fact is trained validity, not a recall-tuned cutoff. Duplicate handling uses
  compatible learned group admission and representative utility, not unrestricted
  transitive closure/max-Fact selection. Fact/utility consume the exact selected
  label and its last-executed conditional, excluding its own R commitment.
  Rejecting a committed label cannot silently replace it. Empty assertions remain
  zero-row; no placeholder fact is introduced.
- Mandatory frozen ontology rules remain enabled even with `--energy off`.
  Energy-off bypasses learned energy features. Complete trusted types can constrain
  output; uncertain predicted types cannot become invented hard facts.
- Joint full/partial-event conditional NLL uses supplied-only likelihood evidence
  and equal available-call weighting `/10D`, with logical document count D.
  Missing calls receive no invented loss. Keep the deterministic1:1 gold/predicted
  bank mix, selected-alias pooling, known-only auxiliaries and their detach rules.
- Action features and advantages are detached. Policy loss uses the complete
  eligible trajectory score sum times `refinement_action_loss_weight / D`, with
  no realized-count or `horizon * 993` divisor. Only baseline MSE averages eligible
  non-cap decisions per owner document. Unknown-owner/cap-only records provide
  no policy supervision. Retain the dimension-weighted compute proxy and0.01
  coefficient; diagnostic timing is not a measured-seconds objective.

Detailed [selection/action](docs/references/a5_mentions_first.md),
[circuit/event](docs/references/joint_circuit.md), [grounding](docs/references/span_pointer.md),
[guidance](docs/references/guidance.md) and [calibration](docs/references/calibration.md)
contracts remain current.

## Native identity, import and strip boundary

Required identities are model
`multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10`, output
`learned_output_heads_v10`, mixer `kron_hola_bidirectional_clean_source_v1`,
and commitment `learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.
Ordinary resume rejects incompatible architectures. The sole explicit preparation
route is `prod_train --import-v9 IMMUTABLE_V9_BUNDLE NEW_OUTPUT`; it launches nothing.
The destination is new and outside the checksummed source. Every tensor is
classified exactly once; missing/unexpected tensors fail. The
[full import contract](docs/references/joint_circuit.md#extended-explicit-v9-to-v10-import-contract)
retains exact copy/drop/row-subset/fresh mappings, Adam moments/clocks, effective
retained LR, Lngram optimizer profile, loader/RNG/history and token/update clocks.
Fresh IDs are disjoint from all donor IDs; Adam is lazy-zero/time0 until the first
real gradient, then time1. Invalid calibration and prior selection scores clear.
Import is deliberately not function-preserving and promises no equivalent F1.

This strip preserves **719 native parameter records: 509 exact copies + 2 row
subsets + 208 fresh**. Preserve names, shapes, IDs, model identity, constructors
and serialized parameter containers, including five floating-consumed key/evidence
biases. Three nonzero diagnostic groups do not prove every fresh leaf participates;
unverified gradient coverage is not deletion evidence. Importer, checkpoint,
optimizer, rollback, heartbeat and meaningful numerical/safety tests stay.

Native accounting is CPU-only:
`cargo run --release --features cpu --bin param_count -- --bundle NATIVE_V10_BUNDLE [--json]`,
or replace `--bundle` with `--config NATIVE_CONFIG.json` (exactly one input).
It requires native20-block/ten-call A5 and exact output/model/mixer identities.
Bundle reports compare saved names/shapes/dtypes against CPU-constructed model
metadata and retain stored IDs (`param_id` is a decimal JSON string). Accounting
does not load weight payloads or verify bundle checksums; it is not import/reload
or parameter-participation proof.

## Recall evidence and validation discipline

The retained historical native cohort has54 row occurrences,53 unique hashes and
287 gold relations; its validation identity is recorded with prefix **`f1c5`**.
The source baseline is **TP28/FP14/FN259**. The16 historical lost recoveries partition
exactly into **7 wrong-R + 3 Duplicate + 3 component-cap + 3 alias-choice** losses.
All four structural repairs remain: schema/logical-RNG handling with learned
commitment, compatible Duplicate grouping/representative utility, learned component
admission, and learned alias choice. This attribution is not a v10 recall result.
Historical v6 at step9600 is not a new v9 measurement. Immutable diagnosis locators
are `~/.cache/dre-recall-trace/{full54,followup866,proposals027}/`.

Compare only matching evaluator/cohort/record occurrences and exact native labels.
Unknown/unmapped pairs remain unscored. Validation is selection data; frozen test
is an explicit once-selected action, never fitting data. Checked diagnostics are
separate non-selection data and overlap with historical views must be disclosed.

## Focused verification contract

Integration owns one targeted CPU batch after all source changes land, not a full
suite, deployment or GPU measurement. [README](README.md#cpu-checks-and-diagnostic-tools)
locates the merged integration targets and focused filters. Retain independent
f64 component forward/VJP oracles, packed-document/cache isolation, exact circuit
events/observed gradients/zero mass, indexed RNG replay, byte grounding, learned
singleton deferral, logical `/10D` reduction, detached actions, empty groups,
retained/fresh Adam/LR behavior and immutable import/reload checks.

Elementwise FP32 comparisons use `|x-ref| <= atol + rtol*|ref|`, `rtol=1e-4`,
`atol=1e-5*max(rms(ref),s0)` with declared positive scale s0. Design-defined masked
zeros are exact. Report max absolute/relative error and p50/p99 normalized error.
Independent f64 analytic gradients are checked in at least8 random unit directions
with central differences, `h=1e-6*max(rms(x),1)`, tolerance
`1e-7*max(norm(gradient),g0)+1e-6*abs(d)`, positive declared g0, away from
nondifferentiable boundaries. Compare production gradients under the elementwise
rule. Discrete addressing uses an independent counterfactual-surrogate oracle,
not finite differences through hard bits. [Precision](docs/references/precision.md)
defines component-gated BF16 and current backend safety; past timings are not
native-v10 quality, throughput or resource acceptance.
