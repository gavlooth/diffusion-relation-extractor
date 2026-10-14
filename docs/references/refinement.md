# Confidence-asynchronous refinement (spec §6.5, A8)

## Policies and unchanged baseline

`diffusion_scheduler::fixed` contains the original FP32 `SoftState::update` arithmetic: `softmax(logits / temperature)`, `Z' = (1-eta) Z + eta prediction`, and `rho' = clip(rho + MASKED_FIELDS / K_diff, 0, 1)`. `SoftState::update`, `AnnotationDenoiser::run`, and `training_loss` retain that fixed behavior. Four fixed passes remain the default until a real validation comparison demonstrates both non-lower relation F1 and fewer average passes per real slot.

`RefinementPolicy::Adaptive(AdaptiveConfig)` selects the A8 comparison. It adds no model parameters and changes annotation state only. Source features and both projected source banks remain cached and immutable. All new reductions, logits, distributions, and graph caches are FP32.

## Choices where the specification leaves options

For each categorical field use its current top-two probability margin `c` (one for a singleton legal-value set). Unlike entropy, this does not depend on padded evidence positions. The relation and evidence fields progress independently; the shared evidence visibility uses the minimum of the start and end margins.

- `eta = eta_min + (eta_max - eta_min) c`, defaults 0.35 to 0.8.
- `delta = (visibility_min + (visibility_max - visibility_min) c) / K_diff`, defaults 0.5 to 2.0 divided by the episode horizon.
- Apply the convex distribution mixture in §6.5; do not harden predictions when visible.
- If a field's margin falls by more than `regret_drop` (0.15), reset only that annotation field's visibility to zero. Either boundary can reset the shared evidence visibility. The probability distribution is retained and remains revisable. Subject/object provided-entity pointers, their visibilities, and all source data are unchanged.

The maximum absolute probability-coordinate change across relation, evidence start and evidence end determines slot convergence. After at least `minimum_steps` (2), stop after `stable_steps` (2) consecutive changes no larger than `change_epsilon` (0.01), or when every field's margin is at least `stop_margin` (0.9) **and** the change is no larger than `margin_change_epsilon` (0.03). A high top-1 score by itself never stops a slot. Every slot stops at the hard `schedule.steps` maximum, which must also fit the denoiser's step embedding table.

A document stops when all its real slots stop. Empty documents need no step. Packed rows may continue with other documents; stopped documents contribute no query rows. Padding is never a live slot and contributes no step to the average.

## Active execution and graph context

`AnnotationDenoiser::run_with_policy` returns `ScheduledOutput { output, slot_steps, average_steps }`. Slot counters use the original flat padded `[B,M]` order. The output distributions and last logits retain that layout, including each stopped slot's exact last values.

`run_with_policy_hooks` additionally accepts a logits transform and an iteration observer. The transform receives the full original annotation state, compact `[1,A,*]` logits and their original flat slot indices, allowing energy guidance to use stopped neighbors' frozen state without rerunning their denoiser queries. The observer runs after each complete executed iteration, for source/input invariants. The fixed path supplies all flattened positions, including padding, and uses the unchanged fixed update arithmetic.

Each iteration gathers active slots per original batch row **before** query assembly, both sparse source reads, graph query/update projections and output heads. Therefore stopped slots do not run these operations. It scatters only active state/logit updates back; stopped tensors and step indices stay unchanged. Source bank rows are views of the existing cache, not re-encoded documents.

The active graph preserves every original entity-sharing edge. `GraphMixer::forward_active` refreshes K/V only for active slots, caches K/V for stopped neighbors, and executes the existing FP32 CSR forward kernel with compact query offsets and original full-cache key indices. No edge is removed and no degree cap is introduced. Stopped slots can still provide their last graph message features without recomputation; active neighbors remain free to change. This is an inference-only entry point: the existing symmetric full-graph backward and training path are unchanged. Ordinary cache storage and scatter/index movement remain, but stopped slots perform no learned projection, source read, graph query, feed-forward update or head computation.

## Training consistency

`training_loss_with_policy` takes the original training arguments and a final `&RefinementPolicy`. The full unrolled chain starts from the same legal priors and applies `diffusion_scheduler::update` with the chosen policy at every intermediate transition. The default training horizon remains all eight supported steps, with the existing mean relation/evidence losses at every pass and the existing optional detach behavior. No stopping happens during training, so late step embeddings and difficult examples continue receiving supervision. Detached self-conditioning rollouts also use the selected rates and regret rule. The rate equations and regret rule are identical at inference; visibility increments use the episode horizon just as the existing fixed four/eight-step chains do. No extra loss or synthetic negative is added.

`update_field` exposes the same categorical transition to the span-pointer API. Its caller must restore observed values and `rho=1`; `PointerState::update_with_policy` does so. `run_pointer_with_policy` and `run_pointer_with_policy_hooks` use the same active-query/cache path, gather pointer distributions before query assembly and compute pointer heads only for active slots. A pointer-mode slot stops only when relation, evidence **and both masked pointer fields** have settled. Observed pointer fields contribute zero change and full confidence to this decision. The hooks variant accepts an optional initial pointer state, allowing subject and object to be observed independently; the standard variant starts all pointers from legal masked priors.

## Validation protocol

Use the production loader on small real `~/data/dre/relations/prepared/*/validation` slices on the Spark, with identical checkpoint, examples, candidate set, labels, encoder output and decoding settings. Compare four fixed steps against adaptive with a four-step maximum. Report micro relation F1 and average steps per real slot, plus dataset and document/slot counts. Silver unannotated pairs remain unknown; WebRED negatives cover rated candidates only; Re-DocRED absent-pair negatives follow its exhaustive annotations. Uniform label-set training targets and the production multi-label evaluation counts remain unchanged.

Select adaptive as the default only if its F1 is not lower **and** its average slot steps are fewer. An unavailable or failing comparison does not change the fixed default. A small validation slice is a screening result, not evidence of multilingual quality or a trained-model improvement beyond that slice.

`eval_refinement --bundle DIR --per-shard 1 --max-documents 8 --output REPORT.json` reads the production bundle's loader snapshot and `fixed_native_validation`; it rejects non-phase-2 bundles and non-native-validation records. The optional document limit is explicit in the report, along with the pre-limit count and selected source/language/document IDs. Each policy sees identical cached features and candidate sets; per-slice and overall counts retain all gold co-labels. This command writes a report only, never changes a bundle or the default policy.

On the Spark run it through `./scripts/remote.sh env CUBECL_ENVIRONMENT=UNIQUE_NAME timeout 600 cargo run --release --features cuda --bin eval_refinement -- ...`, after confirming no other repository GPU test process is active.

## Acceptance coverage

Targeted tests in `diffusion_scheduler::tests` cover host mixed stop times and maximum steps; an independent f64 adaptive-mixture reference; simplex preservation, provided-pointer freezing, annotation-only regret re-masking; exact stopped-state preservation and separate-slot equivalence; cached stopped graph neighbors compared with the unchanged full-graph result and an independent f64 attention calculation; and the gathered inference chain compared with full-slot adaptive updates when early stopping is disabled.

The expanded CUDA gate ran on the Spark with:

```sh
./scripts/remote.sh env CUBECL_ENVIRONMENT=refinement-a8-pointer-20261015-02 \
  timeout 600 cargo test --release --features cuda -p dre-relations \
  --lib diffusion_scheduler::tests -- --nocapture --test-threads=1
```

Result: **7 passed, 0 failed**, 29.84 seconds test runtime. It includes packed multi-document/multi-row equivalence with padding, fixed-policy bitwise regression, iteration observers, pointer-mode simplex/observed-value preservation and maximum steps, pointer changes preventing annotation-only premature stopping, frozen stopped pointers, and separate-slot/gathered pointer update equivalence. No local GPU was used.

The production label-set metric counter also passed its CPU-only test on the Spark: `timeout 600 cargo test --release --features cuda --lib eval::refinement::tests -- --nocapture --test-threads=1` (1 passed, 0 failed, no device initialization). Default-backend local `cargo check --release -p diffusion-relation-extractor` passed; CUDA acceptance uses the Spark only.

## Exploratory real-data pilot

The pilot uses unchanged native REDFM English and KLUE Korean train/validation shards through a symlink-only prepared-directory view on the Spark; no records or labels are rewritten. Options are `runs/refinement-pilot-options.json`: FP32, the production 131072-piece tokenizer, 16 documents per logical batch, 60 planned phase-1 steps followed by 40 planned phase-2 steps, adaptive updates, eight-step masked-pointer/relation/evidence training, and eight native validation records per shard. The explicit old curriculum budgets remain 500M/100M/100M tokens; this marked trial uses the fixed short step schedule, not the production data budget.

The actual pilot process used:

```sh
./scripts/remote.sh systemd-run --user --scope --quiet --unit=dre-refinement-pilot-01 \
  -p MemoryHigh=65G -p MemoryMax=70G -p MemorySwapMax=0 \
  env CUBECL_ENVIRONMENT=refinement-pilot-20261015-01 \
  DRE_CUDA_MEMORY_LIMIT_BYTES=70000000000 DRE_CUDA_MEMORY_RESERVE_BYTES=30000000000 \
  timeout 600 cargo run --release --features cuda --bin prod_train -- \
  --config runs/refinement-pilot-options.json
```

The first guarded 600-second process failed after 592.95 seconds with CUDA error 700 (`cuMemcpy2DAsync_v2`, device poisoned) at a guidance host read. The kernel log recorded Xid 31, an MMU PTE virtual-read fault. This is a real failure, not a passing training result; production readiness is not established by the isolated component tests.

The surviving latest checkpoint is phase 2 at optimizer step 64: 960 real phase-1 documents and 64 phase-2 documents, 100519 source tokens total, with four successful full unrolled adaptive phase-2 updates before the failure. Its model SHA-256 is `ec14304ebc31095ea3462fea663990967c678b75119e0f5d29d0734179ddc647`. An isolated copy, `runs/refinement-pilot-step64-eval`, preserves the exact weights and adds only explicit new resume-schema fields for the original curriculum choices, with the updated resume checksum. The original failed-run checkpoint remains unchanged for diagnosis.

The paired A8 evaluator uses provided entities and raw categorical argmax for both policies, with guidance and calibration omitted equally to isolate the scheduler. Results from this short interrupted pilot are exploratory and cannot justify a production quality conclusion.

### Paired native-validation measurement

Command (the same guarded scope/memory settings as the pilot, a fresh CubeCL environment and `timeout 600`):

```sh
./scripts/remote.sh systemd-run --user --scope --quiet --unit=dre-refinement-a8-eval-01 \
  -p MemoryHigh=65G -p MemoryMax=70G -p MemorySwapMax=0 \
  env CUBECL_ENVIRONMENT=refinement-a8-real-validation-20261015-04 \
  DRE_CUDA_MEMORY_LIMIT_BYTES=70000000000 DRE_CUDA_MEMORY_RESERVE_BYTES=30000000000 \
  timeout 600 cargo run --release --features cuda --bin eval_refinement -- \
  --bundle runs/refinement-pilot-step64-eval --per-shard 8 \
  --output runs/refinement-pilot-a8-report.json
```

The command completed successfully in 62.14 seconds. The production native-validation loader selected 8 KLUE Korean and 8 REDFM English documents, **16 real documents / 22 rated candidate slots**, with no skipped record and no document-count truncation. The full report includes every document ID and both per-source/language slices.

| Policy | Micro relation F1 | Average steps per real slot | Total slot updates | TP / FP / FN |
|---|---:|---:|---:|---:|
| Fixed, K=4 | 0.0000 | 4.0000 | 88 | 0 / 16 / 16 |
| Adaptive, maximum K=4 | 0.0000 | 3.8636 | 85 | 0 / 17 / 16 |

Adaptive used three fewer slot updates (3.41%). The arithmetic non-lower-F1/fewer-steps screening condition is true, but **neither policy produced any true positive** and the training process failed. This is not useful evidence of preserved extraction quality. **The shipped default remains fixed**, not adaptive. No production quality conclusion or successful full training run is inferred from this screening result.

Report: `runs/refinement-pilot-a8-report.json` on the Spark and copied into the local checkout. All model inference for this measurement ran on the Spark GPU; no synthetic validation slice or local GPU was used.
