# Real-checkpoint integration suite

`bun scripts/integration_suite.mjs` drives settings parity and opt-in CUDA checkpoint/update/extraction checks. The current checks target the v7 soft-state/circuit path, not the removed tuple MLP. This document lists required behavior; it does not report a new successful run. No checks, deployment, new experiment or long training were performed as part of this documentation migration.

The owner authorized completing the mandated refactor despite H016's `KILLED` verdict. That graph-communication failure and all frozen evidence stay unchanged. An integration pass establishes scoped execution/correctness, not useful refinement or deployment permission.

## Build and admission

Only the integration owner builds and verifies the complete source after caller migrations land. Use a private source export from the actual current revision, including runtime TOML and embedded data; never build in production or another worker's tree. Do not rebuild the historical working-1823/infrastructure-patch recipe as the current implementation.

On the CUDA host, hold the shared GPU lock while building and copying the matching artifacts into that private tree:

```sh
flock -w 900 /tmp/dre-gpu.lock bash
export CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused CARGO_BUILD_JOBS=12
cargo build --release --features cuda --bin prod_train --bin eval_modes
cargo test --release --features cuda --no-run --message-format=json
```

Copy the emitted root **library test** executable, trainer and evaluator into the same private tree before releasing the lock; the shared target's public binaries may have been overwritten by another source. The library test artifact is not a binary test harness. Do not run the driver while retaining the shell's lock: it acquires that lock itself.

## Explicit current inputs

There is no safe current checkpoint/options default. Supply a v7 **raw-resume** bundle with compatible saved Adam state and matching current options. A v6 bundle is not silently loaded or converted; use the explicit separate-output architecture converter first. An averaged initialization does not establish compatible raw optimizer moments.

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

The driver uses fresh private bundle copies and removes them on exit; existing copy destinations reject rather than reusing stale weights. It never saves a checkpoint, changes production options, operates services or replaces production binaries. Pass actual trainer/evaluator working directories so their runtime policies are compared, not silently normalized. Their defaults are the driver's repository root, not a historical deployed directory.

`--settings-only` needs explicit bundle/options and trainer/evaluator but no test binary or GPU admission. Read-only `prod_train --settings-report BUNDLE --config OPTIONS` and `eval_modes --settings-report --bundle BUNDLE` use real CLI/runtime initialization without model tensors. Options are read unchanged; unsupported keys fail.

The driver takes `/tmp/dre-gpu.lock` (`--gpu-lock` overrides), checks for active CUDA compute processes, runs children sequentially at `nice -n 10`, and waits at most900 seconds for admission. The admitted suite has a600-second deadline and child tests300 seconds. `--test-timeout` may explicitly raise a child kill deadline to900 seconds for an admitted diagnostic, but a GPU sequence over300 seconds still fails its runtime row. This is not evidence that v7 fits the historical budget.

CUDA defaults remain `BURN_DEVICE=cuda`, `DRE_TEST_GPU=1`, `DRE_INTEGRATION_PROBE=1`, 80,000,000,000-byte backing cap, 27,000,000,000-byte reserve, 8,589,934,592-byte driver cache, the existing `cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5` cache path and `triplet-exact-output-20261031-radius24` environment. Explicit memory/cache/environment overrides are recorded; failing allocation limits never rise automatically.

## What is measured

- **Overfit:** eight released short training records in `tests/fixtures/integration_documents.jsonl`, two each from REDFM, SREDFM, KLUE and WebRED, retaining original IDs/text/spans/labels/licences. Production preparation resolves native-to-canonical labels. Load real model and saved Adam state; perform5–10 actual production objectives, gradient accumulation/clipping and optimizer steps at the saved schedule's rates. Require the clean-target denoising event NLL to fall under the same step/random seeds and extracted TP not to fall. Auxiliary losses are separate. Record document identities/token counts/hashes, rates, finite gradient norms and actual times. No synthetic text pin, parameter-count pin or automatic learning-rate search substitutes for this path.
- **Final circuit event readout:** the extraction probe returns `records`, `logp` and `scores`. Records begin with retained proposals/EMPTY and end with unpooled diagnostic gold aliases. `logp` covers all records; `scores` covers only the retained prefix. Require each retained score to match its final exact event logP within `1e-5·(1+|logP|)`, permit equal mathematical `−infinity`, reject NaN/positive event logP, and require retained per-slot winners to agree up to that tolerance. Require nonempty finite gold-first slots before/after so the real gold path is exercised. Gold never enters the inference pool or reverse state.
- **Source truth diagnostics:** among gold-first circuit slots, report retained choices that are lower-circuit-ranked source-known false. This can reveal missing proposals, not an independent scorer reversal; it is diagnostic rather than an asserted improvement. Source-rated/boundary-error semantics stay production-consistent and partial unknowns are never called false. The removed `shifted_scores`/affine-logP-shift MLP probe has no replacement because no final MLP remains.
- **Settings parity:** separate trainer/evaluator processes must agree on serialized CubeCL configuration, CUDA environment, posterior-policy digest, K4/draws40, model identity and model checksum. Different weights, missing runtime TOML or different working-directory policies fail.
- **Memory:** reset allocator peaks before each update. After synchronized optimizer completion and production unused-page cleanup, record committed/peak backing bytes and cleanup-inclusive update time. Compare every committed value with the **first** update's peak; maximum ratio must be at most1.15. Later peaks cannot inflate the denominator. Evaluation/probe allocations are outside each measured update. These are allocator counters, not RSS, physical-device residency or a whole-training peak claim.
- **Retired experiments:** `--killed-only` is CPU-only. The existing literal source-identifier scan applies to entries marked `killed`, excluding vendor/build/dependency trees and symlinks but including ignored source. It does not rewrite ledgers or reinterpret the H016 verdict. Frozen experiment evidence is not production source.

Overfit, circuit readout and memory share one real update sequence per admitted bundle. The driver writes complete process stdout/stderr, settings and JSON metrics under a fresh output directory, prints one table and fails on failed rows.

## Evidence limits and historical timing

The old v6 checkpoint1823 five-update sequences measured195–237 seconds (one historical deploy suite191 seconds). Those observations do not predict v7 runtime, memory, quality or passing status. The original16GB cap did not fit that old real-checkpoint workload; the recorded80GB default is not a measured new-model requirement.

This suite does not establish held-out quality, long-run leak freedom, useful cross-slot communication or refinement benefit. D9/D10 separately require paired first/last gold likelihood and F1, fixed-target reveal, wrong-state recovery, synthetic dependency/cross-slot checks, uncertainty and actual per-budget cost. Main integration verification remains outstanding until its real evidence is recorded; no deployment follows automatically.

