# Current implementation and acceptance plan

The current model is whole-triplet diffusion with continuous evidence and the retained source encoder. The executable design is [docs/triplet_diffusion_design.md](docs/triplet_diffusion_design.md); [docs/SPEC.md](docs/SPEC.md) maps its code. This replaces the obsolete inventory/commit/pair-phase plan. Historical measurements remain in `docs/benchmarks/` and jj history, not as another active model or deployment instruction.

## 1. Fixed architecture and scope

- Encode immutable source once with the retained Kron/HOLA, oHC, wavelet, Lngram and attention stack. Preserve tokenizer, ontology, schema, raw UTF-8 grounding and packed-document separation.
- Predict complete raw subject/relation/object tuples or EMPTY in ten revisable rounds. EMPTY means NO_RELATION with all endpoint/byte fields marginalized.
- Choose Q from source length: `next_power_of_two(max(256,ceil(T/2)))`. Default local circuit K64 and document Z16 are compute/capacity choices; capacity never uses gold.
- One Codpula combines current neural potentials with positive continuous evidence. Nine fields have raw centers and learned repeat levels initialized1/3,2/3,1. Total strength is softplus of a cardinality-dependent inverse-softplus base plus learned offset/context residual, initialized to9+max(0,ln(n-1)); learning total strength toward0 disables the entire penalty, not just a9-nat addend.
- Neural feedback uses the preceding weighted circuit's exact relation/token/byte marginals plus the chosen whole tuple. Field gates start zero; the chosen gate starts1 with a separate zero-output residual projection. The slot graph is self-only, not cross-slot neural communication; the document root supplies probabilistic coupling.
  Relation marginals include EMPTY; endpoint/byte neural weights are joint
  `P(positive,field=value)` with total mass P(positive), not full dummy-endpoint
  marginals or a renormalized conditional slice.
- Draw M16 exact joint document samples with replayable indexed randomness. Each slot takes the first source-valid draw in stratum order, not best-of-M. No top-eight list, epsilon-floor formula or SLERP remains.
- Remove remasking entirely: no energy, DP/subset sampler, exploration, cosine counts, visibility flag, ranking/comparison forks, warmup, config, metrics or tests. Positive support and own-evidence supervision supply recovery; useful recovery still requires measurement.

## 2. Mathematical and training fixes

1. Apply token/byte evidence only in the positive-relation branch in partitions, cavity messages, marginals, event NLL and sampling. Relation evidence applies to both branches. Test unchanged raw EMPTY mass and correct normalized probability, not normalized invariance.
2. Give equivalent token/offset encodings of a raw boundary identical evidence. Compute conditional byte evidence and exact marginal expectations in tiles, without source×byte×state tensors.
3. Train all ten full-domain document events under the model's own preceding evidence, including wrong centers. Initial complete-event Hungarian assignment stays fixed through the episode; alias alternatives form exact raw-event unions.
4. Normalize every document by `max(1,positive_gold_count)`, then average logical documents and rounds. Keep explicit exhaustive-EMPTY weighting. Partial-source rated negatives train the exact sampled-tuple complement, never fabricated EMPTY targets; unknowns remain unknown.
5. Keep gold relation corruption training-only with its dedicated RNG and declared distribution. Endpoint centers remain sampled. Learn cap/level/gate/prior scales through the consuming objective and log their values; the design's constants table explains what remains fixed.
6. Align duplicate training/inference features to detached weighted circuit marginals and current span features. Freshly initialize duplicate tensors whose input contract changed.
7. Make the actual production objective's round-local backward agree with a retained-all-round oracle, including auxiliaries and encoder/prior adjoints. One optimizer update per logical batch, no retained old round graph.
8. Exercise the reported failure path through `advance` on near-unit EMPTY probability and the real checkpoint. A forward-only checkpoint gate is insufficient; numerical probability repairs must be tolerance-limited and counted, with larger errors still failing.

## 3. Public output and migration

Final first-valid tuples produce entities, aliases, exact deduplication, tuple-conditioned source evidence and reported ontology repairs. Grounding stays each fact's own raw spans; grouping cannot invent a label, endpoint or new pair query. Exact-key ties use logical query identity. Report duplicate/closure and repair effects rather than implying those choices cannot lose recall.

Native bundles use the current identity; old bundles are import-only. The explicit migration accounts for every source/target tensor, changed duplicate contracts, learned evidence tensors and four endpoint-prior strengths. The design's **Exact checkpoint transfer** subsection and the generated `tensor_transfer.json` are the inventory references; do not copy stale transfer counts into this plan. Exact transfers preserve verified optimizer moments/clocks; new tensors start fresh. No live bundle or output is modified by import.

## 4. Required evidence before acceptance

- Independent FP64 circuit enumeration, weighted/byte/raw-alias events, positive-branch EMPTY checks, supplied-span factors, all-one/exact/impossible limits and gradients.
- Shared-root K>1 nonzero gradients, zero-residual imported parity, document isolation, physical-slot permutation equivariance and a trained cross-slot influence intervention with frozen neural logits.
- Continuous-center/repeat transitions, learned level/cap gradients, exact previous weighted marginal expectations, closed-gate parity, first-valid M16 and recovery from wrong centers without gold injection.
- Actual objective value/all-gradient equivalence, partial-negative complement semantics, complete denominators, source-known auxiliary masking and explicit capacity overflow.
- Native save/resume and exhaustive transfer inventory, including the real imported-checkpoint `advance` failure path.
- Exact raw output grounding, more than32 endpoint entities, duplicate/alias/constraint diagnostics and no obsolete inference branch.

The integrator owns builds and acceptance. A worker's source edit, old gate result, skipped GPU test or test-only reimplementation is not a newly exercised pass. Current continuous-head production latency, training/inference peak memory and extraction quality are **unmeasured**.

## 5. Exclusive GPU window and failure reproduction

Do not interrupt or share the GPU with live v10 training. Obtain an explicitly released exclusive DGX window; use the existing allocator limit80,000,000,000bytes and reserve27,000,000,000bytes. Keep the live checkpoint and output untouched.

The guarded entrypoint is:

```sh
DRE_GPU_WINDOW=1 \
DRE_V10_BUNDLE=/home/christos/.cache/dre-triplet-diffusion/checkpoint \
bash scripts/cuda_gates.sh
```

Record the current revision, command, environment, exit status and artifacts. The archived `smoke-training-b.log:2–37` records a261MiB eight-document OOM, fresh-process four-document replay at B4/T768/Q512, then the independent strict native-Boolean versus CUDA-U8 readback failure. Reproduce the real eight-document workload first. If it no longer OOMs, use a genuinely tightened allocator cap and label that induced failure explicitly. Retry four documents in a **new process**. Recovery passes only after an update completes, a checkpoint saves, and native resume completes the next update; no old log establishes that success.

Then measure cold/warm B4/T512/Q256/K64/M16/Z16 ten-round inference and training, actual live/backing/reserved memory, longer shapes and2Q-endpoint terminal stress. Report startup/JIT, encoder, head, matching, event scoring, transfers/checks and save/load costs separately where observed. No warm latency or fit guarantee is inferred from the old forced-round experiment.

The only temporary comparison switch is `contextual_feedback`, for scalar
versus small-context cap/gate residuals. Compare equal training steps, common
data/random inputs and the same native validation cohort in the exclusive
window. Record quality/likelihood, latency and memory; remove the loser and
the switch afterward. This exception does not restore remasking or create a
permanent family of model variants.

## 6. Quality and publication

On frozen native cohorts report exact TP/FP/FN, rated/unrated outputs, raw endpoint/pair/tuple coverage, later-round rescues and losses, stuck wrong centers, duplicate removals and hard repairs. Compare trained one-round and ten-round behavior under declared work; the old provided-entity gap is not a predicted gain.

Publish neutral described jj changes with concrete tests actually run and their outcomes, crash root cause with evidence, remaining unverified gates and the exclusive-window plan. No push, service change or deployment follows merely from this plan.
