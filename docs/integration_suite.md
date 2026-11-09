# Deploy integration suite

Run `bun scripts/integration_suite.mjs` before every deploy, in addition to the component filters in `.agents/dataset-labels-20261103/deploy-*/tests.tsv`. Add one deploy-list entry named `integration-suite` whose command is the invocation below; the deploy owner adds it to the next deployment, not to historical manifests. The driver prints one result table, exits nonzero on any failure, and saves JSON metrics plus complete process stdout/stderr under `--output`.

## Build and run on dgx-christos

Use your own private `/home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/infra-1823-source` export of working-1823 (`2bb0f9bd`) plus the ordered infrastructure patches, including `.cargo/config.toml` and excluding `target`. Never build in production or another worker's tree.

Export the base with `git archive`, apply the ordered patches, and hold `/tmp/dre-gpu.lock` for every build. Copy the resulting trainer, evaluator and test executables into the private tree's `bin/` before releasing that lock:

```sh
flock -w 900 /tmp/dre-gpu.lock bash
export CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused CARGO_BUILD_JOBS=12
cargo build --release --features cuda --bin prod_train --bin eval_modes
mkdir -p bin
cp "$CARGO_TARGET_DIR/release/prod_train" "$CARGO_TARGET_DIR/release/eval_modes" bin/
cargo test --release --features cuda --no-run --message-format=json
```

While this shell still holds the lock, copy the root library test executable emitted by Cargo to `bin/library-tests`, along with any other root test executables required for CPU tests. Then exit the shell to release the lock. Do not run the suite inside that shell: the driver acquires the same lock.

Use fresh source-export timestamps so the shared target does not reuse a different source variant. The killed-source check must pass on the actual private tree, not only the local checkout. Use a fresh `--output` directory for every suite invocation; existing bundle copies are rejected rather than reused.

The shared target directory's public binaries can be overwritten by another source tree. Refresh the trainer, evaluator and library test from the same private source under one held lock immediately before running the suite; do not reuse another agent's `release/prod_train` or `release/eval_modes`.

Use the emitted executable for the root package's **library test** artifact (not a binary test harness):

```sh
bun scripts/integration_suite.mjs \
  --test-binary /home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/infra-1823-source/bin/library-tests \
  --trainer /home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/infra-1823-source/bin/prod_train \
  --evaluator /home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/infra-1823-source/bin/eval_modes \
  --options /home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/infra-1823-source/.agents/options-1823.json \
  --output /home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/infra-1823-source/.agents/integration-results
```

The driver defaults to production `diagnosis-20261105/checkpoint-1823`, also attempts the native loader on `conditional-run-2/migrated-1823`, and tests that comparison architecture only if the real loader accepts it. An explicitly identified architecture incompatibility is SKIP; missing/corrupt bundles fail. Override `--bundle` and `--compare-bundle` to test other snapshots. All model work uses temporary private bundle copies, removed when the driver finishes. No checkpoint save, production option change, service operation or production binary replacement occurs.

The default trainer and evaluator working directory is `/home/christos/dre-scratch/triplet-runs/roi-gpu-20261103/source`. Pass their actual deployed directories with `--trainer-cwd` / `--evaluator-cwd`; do not normalize a bad evaluator directory to make parity pass. `--options` selects the deployed trainer JSON. The read-only `prod_train --settings-report BUNDLE --config OPTIONS` and `eval_modes --settings-report --bundle BUNDLE` actions use actual CLI parsing and shared runtime initialization, without allocating model tensors. This base has sixteen fixed draws per round, not a draw override.

`--settings-only` runs just the two CPU checks with `--trainer` and `--evaluator`, without a test executable or GPU admission. The suite reads the deployed options unchanged; it does not rewrite options or silently import unsupported live keys.

For checkpoint-1823 snapshot admission, `options-1823.json` is an unchanged private copy of its resume record's `recorded_options`. For a deploy gate, pass the actual deployed options instead; a wrong option format must fail rather than be silently converted.

`--test-timeout 900` is an explicit diagnostic override for a host run already admitted under the shared lock. The default is 300 s per child and 600 s for an admitted deploy suite. A completed GPU sequence longer than 300 s adds a failing Runtime budget row (five real updates on checkpoint 1823 measured 195–237 s); extending the kill deadline never turns a slow sequence into a passing deploy check.

The driver takes `/tmp/dre-gpu.lock` (override with `--gpu-lock`), checks for an existing CUDA compute process, runs processes sequentially, and uses `nice -n 10`. Coordinate with other GPU owners; they must use the same lock. Admission waits at most 900 seconds. After admission the whole suite has a 600-second deadline and every child test a 300-second deadline. Build time is separate. Three GPU checks share one five-update run rather than repeating training three times.

CUDA defaults are `BURN_DEVICE=cuda`, `DRE_TEST_GPU=1`, an **80,000,000,000-byte backing allocation limit** (real-checkpoint updates do not fit the original16GB limit), a 27,000,000,000-byte reserve, an 8,589,934,592-byte driver cache, the `cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5` cache directory, and the `triplet-exact-output-20261031-radius24` environment. `DRE_CUDA_MEMORY_LIMIT_BYTES` can explicitly select another limit; the chosen limit is recorded. The suite never raises a failing limit automatically.

## What is measured

* **Overfit:** eight fixed, released, short training records in `tests/fixtures/integration_documents.jsonl`, two each from REDFM, SREDFM, KLUE and WebRED. Original IDs, text, byte spans, labels, metadata and licences are retained; this is not a synthetic fixture or a validation/test sample. Preparation uses production native-to-canonical mappings. The test records token counts and text hashes, loads the real checkpoint **and saved AdamW state**, executes five real production triplet objectives, gradient accumulation/clipping and optimizer updates at the saved schedule's learning rates, and calls real proposed extraction before/after. It requires document event NLL to fall and extracted TP not to fall; TP/FP/FN use production scoring. NLL is the production ten-round weighted document positive/conditional-EMPTY event metric, measured with the same step and random seeds before/after, separately from auxiliary/scorer losses. `--updates` accepts 5–10; `--lr-scale` defaults to 1 and every actual learning rate/scale is recorded. No automatic search for a passing rate occurs.
* **Scorer/circuit consistency:** on actual terminal extraction frames, circuit-rank retained proposals, EMPTY and diagnostic-only exact gold aliases. Scorer choices use only the real retained proposals and EMPTY, reusing their actual production scores; gold is never injected into scorer choices, recurrence or final extraction. Count slots where a gold candidate has the greatest complete circuit logP, and the fraction whose independent shared-scorer winner is a strictly lower-circuit-ranked source-known-false candidate. Require nonempty eligible slots before and after and no increase in that fraction. Source-rated negatives and production boundary-error semantics are used; partial-source unknowns are never called false. Also report the fraction of real retained-pool slot winners changed by adding +8 to **every** logP, including EMPTY. The probe applies the algebraically equivalent `bias += 8 * W_logP` at the first affine use of logP, then runs the unchanged compact scorer. Shift invariance is diagnostic, not a gate.
* **Settings parity:** separate deployed trainer/evaluator processes must resolve identical serialized CubeCL runtime configuration, CUDA cache/allocation environment, posterior-policy digest, fixed draws, model identity and model checksum. Different working-directory memory policies, missing runtime TOML and different weights are not tolerated.
* **Memory:** reset allocator peaks immediately before each production update; record actual committed and peak committed backing bytes after synchronized optimizer parameter completion and the same unused-page cleanup as production, not process RSS or `nvidia-smi` memory. Cleanup preserves live parameters and Adam state, returns unused CubeCL pages to CUDA, and is included in update time. Compare **every** update's committed bytes to the **first single-update peak**, including persistent model/optimizer/pool footprint. The maximum ratio must be at most 1.15. Do not divide by the largest later peak: that would hide growth. Evaluation/probe allocations are outside each measured update. Each update also records its NLL and gradient norm for numerical comparisons.
* **Killed experiments:** `bun scripts/integration_suite.mjs --killed-only` is a CPU-only check. Every ledger entry whose status is `killed` must have a nonempty `code_identifiers` list. Literal, case-sensitive filename/content search covers non-vendor source under `src`, `crates`, `tests`, `examples`, and `scripts`, including ignored source files but excluding build/dependency trees and symlinks. A single hit fails. H003 is still registered and H005b survived, so neither is treated as killed. Historical ledgers and experiment-only analysis tools are not production source.

The suite catches disconnected objectives/extraction, scorer reversals as circuit mass changes, retained killed losses, evaluator runtime drift and update-to-update allocator growth. It is not a replacement for native quality evaluation, long-run leak checks or existing component/gradient tests; none of those tests are removed.
