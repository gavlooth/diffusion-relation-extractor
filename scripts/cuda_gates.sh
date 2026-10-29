#!/usr/bin/env bash
# Current small circuit oracles and explicit immutable-checkpoint initialization gate.
# Never stop/start a training service here; the coordinator must release the GPU first.
set -euo pipefail
: "${DRE_GPU_WINDOW:?Set DRE_GPU_WINDOW=1 only after the coordinator releases the DGX GPU}"
[[ "$DRE_GPU_WINDOW" == 1 ]] || { echo 'GPU window is not open' >&2; exit 2; }
: "${DRE_V10_BUNDLE:?Set the immutable frozen step-9646 v10 source bundle path}"
export DRE_TEST_GPU=1 BURN_DEVICE=cuda DRE_V10_BUNDLE
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/home/christos/build-targets/diffusion-relation-extractor}"
# One compilation batch, then serialized exact-name test invocations. No full suites.
cargo test --features cuda -p dre-relations -p diffusion-relation-extractor --lib --no-run
cargo test --features cuda -p dre-relations -p diffusion-relation-extractor --lib shared_root_fp64_oracle_gpu -- --ignored --nocapture --test-threads=1
cargo test --features cuda -p dre-relations -p diffusion-relation-extractor --lib shared_root_supplied_span_fp64_oracle_gpu -- --ignored --nocapture --test-threads=1
cargo test --features cuda -p dre-relations --lib joint_circuit::tests::shared_root_tests::shared_root_positive_only_mixed_evidence_fp64_gpu -- --exact --ignored --nocapture --test-threads=1
cargo test --features cuda -p diffusion-relation-extractor --lib real_v10_checkpoint_import_preserves_encoder_and_initial_source_call_cuda -- --ignored --nocapture --test-threads=1
