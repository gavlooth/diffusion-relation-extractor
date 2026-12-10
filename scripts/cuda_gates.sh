#!/usr/bin/env bash
# Current small circuit oracles; real-checkpoint checks live in integration_suite.mjs.
# Never stop/start a training service here; the coordinator must release the GPU first.
set -euo pipefail
: "${DRE_GPU_WINDOW:?Set DRE_GPU_WINDOW=1 only after the coordinator releases the DGX GPU}"
[[ "$DRE_GPU_WINDOW" == 1 ]] || { echo 'GPU window is not open' >&2; exit 2; }
export DRE_TEST_GPU=1 BURN_DEVICE=cuda
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/home/christos/build-targets/diffusion-relation-extractor}"
cd "$(dirname -- "${BASH_SOURCE[0]}")/../rust"
# One compilation batch, then serialized exact-name test invocations. No full suites.
cargo test --features cuda -p dre-relations --lib --no-run
cargo test --features cuda -p dre-relations --lib shared_root_fp64_oracle_gpu -- --ignored --nocapture --test-threads=1
cargo test --features cuda -p dre-relations --lib shared_root_supplied_span_fp64_oracle_gpu -- --ignored --nocapture --test-threads=1
cargo test --features cuda -p dre-relations --lib joint_circuit::tests::shared_root_tests::shared_root_positive_only_mixed_evidence_fp64_gpu -- --exact --ignored --nocapture --test-threads=1
