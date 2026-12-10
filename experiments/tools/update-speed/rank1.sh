#!/bin/bash
# Rank 1 (relation definitions encoded once per update). Before every step it waits until no H107
# process runs and both locks are free, so it never queues behind (or between the arms of) another job.
#   1. builds prod_train from the base (us/base-src, slots-born f49f6bd) and the change (us/src),
#      unless already built;
#   2. runs the root CPU tests of the training objective and the count reader, then the GPU twin of
#      the equality test (both locks);
#   3. runs four profiled updates on the 8095 state, each at host load < 4: base warm-up, base, change
#      warm-up, change (a second measured update per version only when the difference is near the spread).
# usage: nohup bash us/src/experiments/tools/update-speed/rank1.sh > us/rank1.out 2>&1 &
set -u
source "$(dirname "$0")/common.sh"
free() { st "rank1: waiting for the host before $1"; until host_free; do sleep 60; done; st "rank1: host free for $1"; }
[ -d "$U/target" ] || cp -a "$R5/gw/build/target" "$U/target"
if [ ! -x "$U/bin-base/prod_train" ]; then free "the base build"; build "$U/base-src" "$U/bin-base" || { st "rank1: base build failed"; exit 1; }; fi
if [ ! -x "$U/bin-rank1/prod_train" ]; then free "the change build"; build "$U/src" "$U/bin-rank1" || { st "rank1: change build failed"; exit 1; }; fi
mkdir -p "$U/tests"
free "the CPU tests"
(
  exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
  cd "$U/src/rust" || exit 1
  timeout 3600 cargo test -j 6 --release --offline --features cuda --lib -- source_training::triplet::tests:: count_fit \
    --skip _gpu --skip _cuda > "$U/tests/rank1-cpu.log" 2>&1
  st "rank1: root cpu exit $? $(grep '^test result' "$U/tests/rank1-cpu.log" | tail -1)"
)
free "the GPU test"
(
  exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
  exec 8<>/tmp/dre-gpu.lock; flock -x 8
  cd "$U/src/rust" || exit 1
  export DRE_TEST_GPU=1 CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1
  timeout 1800 cargo test -j 6 --release --offline --features cuda --lib -- relations_once_per_update_equal_a_pass_per_microbatch_gpu \
    --test-threads 1 > "$U/tests/rank1-gpu.log" 2>&1
  st "rank1: root gpu exit $? $(grep '^test result' "$U/tests/rank1-gpu.log" | tail -1)"
)
for run in base-warm base; do free "$run"; update "$U/$run" "$U/bin-base"; done
for run in rank1-warm rank1; do free "$run"; update "$U/$run" "$U/bin-rank1"; done
st "rank1: done"
