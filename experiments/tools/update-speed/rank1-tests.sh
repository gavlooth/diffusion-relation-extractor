#!/bin/bash
# Rank 1 tests again, each after a host check: the GPU equality test (both locks), then the root CPU
# tests of the training objective and the count reader without the CPU twin of the equality test
# (the real encoder on CPU did not finish in 3,600 s).
# usage: nohup bash us/src/experiments/tools/update-speed/rank1-tests.sh TAG > us/rank1-tests.out 2>&1 &
set -u
source "$(dirname "$0")/common.sh"
TAG=$1
free() { st "rank1 tests $TAG: waiting for the host before $1"; until host_free; do sleep 60; done; }
mkdir -p "$U/tests"
free "the GPU test"
(
  exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
  exec 8<>/tmp/dre-gpu.lock; flock -x 8
  cd "$U/src/rust" || exit 1
  export DRE_TEST_GPU=1 CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1
  timeout 1800 cargo test -j 6 --release --offline --features cuda --lib -- relations_once_per_update_equal_a_pass_per_microbatch_gpu \
    --test-threads 1 > "$U/tests/rank1-gpu-$TAG.log" 2>&1
  st "rank1 tests $TAG: root gpu exit $? $(grep '^test result' "$U/tests/rank1-gpu-$TAG.log" | tail -1)"
)
free "the CPU tests"
(
  exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
  cd "$U/src/rust" || exit 1
  timeout 3600 cargo test -j 6 --release --offline --features cuda --lib -- source_training::triplet::tests:: count_fit \
    --skip _gpu --skip _cuda --skip relations_once_per_update > "$U/tests/rank1-cpu-$TAG.log" 2>&1
  st "rank1 tests $TAG: root cpu exit $? $(grep '^test result' "$U/tests/rank1-cpu-$TAG.log" | tail -1)"
)
st "rank1 tests $TAG: done"
