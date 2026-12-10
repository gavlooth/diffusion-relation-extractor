# Real-checkpoint integration suite

`bun scripts/integration_suite.mjs` drives settings parity and opt-in CUDA checkpoint/update/extraction checks. The current checks target the v7 soft-state/circuit path, not the removed tuple MLP. This document lists required behavior; it does not report a new successful run. No checks, deployment, new experiment or long training were performed as part of this documentation migration.

The owner authorized completing the mandated refactor despite H016's `KILLED` verdict. That graph-communication failure and all frozen evidence stay unchanged. An integration pass establishes scoped execution/correctness, not useful refinement or deployment permission.

## Build and managed execution

Only the integration owner builds the settled caller migration. On Spark reuse `/tmp/dre-h016-source` and its existing `target/`, synchronizing commits by bundle/fetch and fast-forward only. Never reset/delete the cache or modify the pinned production source.

```sh
taskset -c 0-4,10-14 cargo build --release --features cuda \
  --bin prod_train --bin eval_modes --bin extract --bin convert_bundle
taskset -c 0-4,10-14 cargo test --release --features cuda \
  -p dre-relations -p diffusion-relation-extractor --lib --no-run
```

Run from that source directory so `burn.toml` (fusion beam search `max_blocks = 1`) and `cubecl.toml` (compilation cache, size-match memory) are applied; both are found from the working directory and its parents, and a run started elsewhere silently takes the defaults. Without `burn.toml` the fusion planner's default of five blocks spends minutes on one host thread with the GPU idle whenever a process meets a new operation pattern: update 7997 (52 documents, binary 70e04af, warm kernel cache) took 657 s with the first passes at 199/12/176 s, and 291 s with 19/12/8 s once `burn.toml` applied (same loss 1.31258). `bun scripts/prod_train.ts [--trainer PATH] ARGS...` is the default start for training runs: it runs the trainer (default this source's `target/release/prod_train`) from the source directory on fast cores5-9,15-19 with runner `GPU_ENV` and `RUST_MIN_STACK=16777216`; the caller holds the locks below. Build before pausing production. Every CUDA/model execution is wrapped by `experiments/tools/runner.mjs` `executionContext`/`withProductionService`: managed save/stop, exclusive root `runner.lock`, rolling240-minute daily budget, then always restart and verify the USER service active. GPU children use fast cores5-9,15-19, runner `GPU_ENV`, `RUST_MIN_STACK=16777216`, `DRE_PROD_TRAIN_CHILD=1` and `flock --no-fork /tmp/dre-gpu.lock`. Terminate only owned private descendants on timeout. The integration driver below does not operate services itself and must run inside this managed window, never with a competing lock already held.

Long runs that share the GPU go through `bun scripts/joint_run.ts run RUN_DIR` (settings in `RUN_DIR/run.json`, described at the top of the script; `bun test scripts/joint_run.test.ts` runs it against a fake trainer and test). Piece k ends at step `first_step + k·updates_per_piece`, so a piece cut short by a STOP or a crash resumes to the same grid step. The pinned trainer runs under `flock -F runner.lock`, which execs it, so the trainer process itself (and its child) holds the lock; a failed piece is retried after `retry_pause_seconds`, and the run stops only when a piece fails twice at the same step with the same exit code and last log line. A piece starts only when the trainer's filesystem holds one save and one snapshot. Each grid bundle is kept as a hard-linked snapshot and validated in lock holds of one or more documents: the native54 document test of the pinned library test binary on fixed cohort indices (R = 1, under `max_slots` and `max_calls`), with first- and last-call −log P per labelled fact at its own (fixed) slot and at its re-matched slot, judged counts, drawn and born counts paired per document and a document bootstrap of last minus first (D9). A slot lasts the document's call ceiling at its last measured seconds per call; the driver's timer ends it, a timed-out document is retried once with twice the slot and a failed one once, then recorded, and the summary names the requested, measured, timed-out and failed documents and says whether the step is complete. The whole set is validated after every `full_every`-th piece, the piece documents after the others and at the start bundle. Validated snapshots are deleted except every `full_every`-th piece's and the latest two. A `RUN_DIR/STOP` file ends the current piece after its update or the current slot, and the driver exits; a restart validates what is missing first. Set the trainer's `eval_interval` above the run's length so its own validation does not run inside a piece.

## Explicit current inputs

There is no safe current checkpoint/options default. Supply a current bundle with compatible Adam and saved options; an older stopped bundle goes through `convert_bundle` (README, Checkpoint conversion). Native resume never resets learned gamma or moments. Averaged initialization has explicitly fresh optimizer state.

```sh
bun scripts/integration_suite.mjs \
  --test-binary /private/current-source/bin/library-tests \
  --trainer /private/current-source/bin/prod_train \
  --evaluator /private/current-source/bin/eval_modes \
  --trainer-cwd /private/current-source \
  --evaluator-cwd /private/current-source \
  --bundle /private/current-v7-raw-resume \
  --options /private/current-options.json \
  --output /private/new-integration-results
```

`--compare-bundle PATH` optionally admits a second immutable snapshot. Its real native loader must accept the current architecture before model checks run; explicit architecture incompatibility is SKIP, while missing/corrupt bundles fail. No historical v6 comparison path is selected by default.

The driver uses fresh private bundle copies and removes them on exit; existing copy destinations reject rather than reusing stale weights. It never saves a checkpoint, changes production options, operates services or replaces production binaries. Pass actual trainer/evaluator working directories so their runtime policies are compared, not silently normalized. Their defaults are the `rust/` directory of the driver's repository, not a historical deployed directory.

`--settings-only` needs explicit bundle/options and trainer/evaluator but no test binary or GPU admission. Read-only `prod_train --settings-report BUNDLE --config OPTIONS` and `eval_modes --settings-report --bundle BUNDLE` use real CLI/runtime initialization without model tensors. Options are read unchanged; unsupported keys fail.

The driver takes `/tmp/dre-gpu.lock` (`--gpu-lock` overrides), checks for active CUDA compute processes, runs children sequentially at `nice -n 10`, and waits at most900 seconds for admission. The admitted suite has a600-second deadline and child tests300 seconds. `--test-timeout` may explicitly raise a child kill deadline to900 seconds for an admitted diagnostic, but a GPU sequence over300 seconds still fails its runtime row. This is not evidence that v7 fits the historical budget.

CUDA defaults remain `BURN_DEVICE=cuda`, `DRE_TEST_GPU=1`, `DRE_INTEGRATION_PROBE=1`, 80,000,000,000-byte backing cap, 27,000,000,000-byte reserve, 8,589,934,592-byte driver cache, the existing `cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5` cache path and `triplet-exact-output-20261031-radius24` environment. Explicit memory/cache/environment overrides are recorded; failing allocation limits never rise automatically.

## What is measured

Affected behavior checks include default γ0.1 cross-slot response and query/key gradients, one-slot/padded/document-isolated attention, indexed depths1..K−1 with packing/resume identity, all-hidden prefix equality with extraction, confident-error revisability, exact supplied relation/endpoint persistence, partial-unknown/negative masks and stable rare-event complements. An entity-span inventory restricts legal endpoints but never fixes slot answers. Run `gpu_soft_diffusion_exact_support` from the ordinary relation test surface; its former H016-only runner is removed.

Proposal diagnostics record actual random draw counts, mutually exclusive unsupported-token/byte, raw-boundary/order, supplied-inventory and unavailable-positive reasons, separate modal counts and valid unique slot/raw tuples. Final modal insertion follows the actual last step for K1/2/4. Keep unconditional marginal modes, max slot tuple-versus-EMPTY odds and the winning slot's probability. Paired labeled diagnostics attribute representability, proposal presence, EMPTY comparison, competing positive tuples/exact ties and final duplicate/ontology selection. A gold tuple beating EMPTY is not proof it wins its slot. Report total positive mass separately from the best retained exact tuple.

Training reports positive and conditional EMPTY, explicit partial-negative and retained source-false complements (weight1), coverage, evidence, alias and duplicate contributions separately. Depth/origin counts and actual physical detached passes are counts, not query-weighted means. Exactly one attached denoising pass remains. The retained-gradient oracle compares source/definition/prior/model adjoints against streaming, not only total loss.

`native54_real_bundle_step_diagnostics_and_document_cost_gpu` is an ignored CUDA check using explicit `DRE_INTEGRATION_BUNDLE` and saved `DRE_INTEGRATION_OPTIONS`. It builds the unchanged native54 cohort and exercises median-token, longest-token and most-gold representatives (deduplicated) through both actual modes with gold diagnostics. It records setup and per-document times, identities and first/final invariants; it has no F1/NLL improvement gate. Use those measured costs to size the full cohort's managed reservation. Representatives are not a measured full-cohort runtime or a guaranteed upper bound. The full paired cohort still runs once at the same checkpoint.

- **Overfit:** eight released short training records in `tests/fixtures/integration_documents.jsonl`, two each from REDFM, SREDFM, KLUE and WebRED, retaining original IDs/text/spans/labels/licences. Production preparation resolves native-to-canonical labels. Load real model and saved Adam state; perform5–10 actual production objectives, gradient accumulation/clipping and optimizer steps at the saved schedule's rates. Require the clean-target denoising event NLL to fall under the same step/random seeds and extracted TP not to fall. Auxiliary losses are separate. Record document identities/token counts/hashes, rates, finite gradient norms and actual times. No synthetic text pin, parameter-count pin or automatic learning-rate search substitutes for this path.
- **Final circuit event readout:** the extraction probe returns `records`, `logp` and `scores`. Records begin with retained proposals/EMPTY and end with unpooled diagnostic gold aliases. `logp` covers all records; `scores` covers only the retained prefix. Require each retained score to match its final exact event logP within `1e-5·(1+|logP|)`, permit equal mathematical `−infinity`, reject NaN/positive event logP, and require retained per-slot winners to agree up to that tolerance. Require nonempty finite gold-first slots before/after so the real gold path is exercised. Gold never enters the inference pool or reverse state.
- **Source truth diagnostics:** among gold-first circuit slots, report retained choices that are lower-circuit-ranked source-known false. This can reveal missing proposals, not an independent scorer reversal; it is diagnostic rather than an asserted improvement. Source-rated/boundary-error semantics stay production-consistent and partial unknowns are never called false. The removed `shifted_scores`/affine-logP-shift MLP probe has no replacement because no final MLP remains.
- **Settings parity:** separate trainer/evaluator processes must agree on serialized CubeCL configuration, CUDA environment, posterior-policy digest, K4/draws40, model identity and model checksum. Different weights, missing runtime TOML or different working-directory policies fail.
- **Memory:** reset allocator peaks before each update. After synchronized optimizer completion and production unused-page cleanup, record committed/peak backing bytes and cleanup-inclusive update time. Compare every committed value with the **first** update's peak; maximum ratio must be at most1.15. Later peaks cannot inflate the denominator. Evaluation/probe allocations are outside each measured update. These are allocator counters, not RSS, physical-device residency or a whole-training peak claim.
- **Retired experiments:** `--killed-only` is CPU-only. The existing literal source-identifier scan applies to entries marked `killed`, excluding vendor/build/dependency trees and symlinks but including ignored source. It does not rewrite ledgers or reinterpret the H016 verdict. Frozen experiment evidence is not production source.

Overfit, circuit readout and memory share one real update sequence per admitted bundle. The driver writes complete process stdout/stderr, settings and JSON metrics under a fresh output directory, prints one table and fails on failed rows.

The historical driver's overfit/TP and runtime rows are diagnostic outcomes, not completion gates for the owner's mandated mechanism. This implementation task uses correctness checks plus one real update/save/reload and proposed/provided extraction; quality numbers are reported honestly and do not authorize a retry series or block finishing. Use the actual production saved workload for production-shaped cost; a small smoke is not a substitute. Record checkpoint/cohort/document identities and first/last gold NLL plus TP/FP/FN/F1, with document bootstrap uncertainty where meaningful, separately from seed/checkpoint uncertainty.

## Evidence limits and historical timing

The old v6 checkpoint1823 five-update sequences measured195–237 seconds (one historical deploy suite191 seconds). Those observations do not predict v7 runtime, memory, quality or passing status. The original16GB cap did not fit that old real-checkpoint workload; the recorded80GB default is not a measured new-model requirement.

This suite does not establish held-out quality, long-run leak freedom, useful cross-slot communication or refinement benefit. D9/D10 separately require paired first/last gold likelihood and F1, fixed-target reveal, wrong-state recovery, synthetic dependency/cross-slot checks, uncertainty and actual per-budget cost. Main integration verification remains outstanding until its real evidence is recorded; no deployment follows automatically.

