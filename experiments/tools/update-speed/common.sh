#!/bin/bash
# Shared by the update-speed measurements on dgx-christos: paths, the build of prod_train from one
# source copy into one bin directory (shared target, runner.lock, -j 6), and one profiled update on
# the 8095 state under train11's conditions (gw/train.sh: H087's options, a copy of H096 final-A,
# stop at 8095, component profile on; h077_run takes both locks).
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
U=$R5/us
export PATH=/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export CARGO_TARGET_DIR=$U/target
st() { echo "$(date +%H:%M:%S) $*" >> "$U/status.txt"; }

# Neither H107 nor any other job holds the host: no H107 process and both locks free.
host_free() {
  ! pgrep -f 'run-all[.]sh|h107/tools/.*run[.]sh|eval_modes-(control|candidate)' > /dev/null \
    && flock -n /home/christos/dre-scratch/experiments/runner.lock true && flock -n /tmp/dre-gpu.lock true
}

# Host load below 4 (as for train9-train11), up to 20 minutes.
quiet() {
  for _ in $(seq 1 120); do awk -v l="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN{exit !(l<4)}' && return; sleep 10; done
}

# build SRC BIN: prod_train from SRC into BIN.
build() {
  local src=$1 bin=$2
  (
    exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
    cd "$src/rust" || exit 1
    timeout 2400 cargo build -j 6 --release --offline --features cuda --bin prod_train > "$bin.build.log" 2>&1
    rc=$?
    echo "build exit $rc" >> "$bin.build.log"
    [ $rc = 0 ] && mkdir -p "$bin" && cp "$U/target/release/prod_train" "$bin/" && sha256sum "$bin/prod_train" >> "$bin.build.log"
    exit $rc
  )
}

# update OUT BIN: one profiled update (8094 -> 8095) with BIN/prod_train, from this source's h077_run.
update() {
  local out=$1 bin=$2
  quiet
  st "$(basename "$out") start at load $(cut -d' ' -f1 /proc/loadavg) with $bin"
  ( while [ ! -e "$out/train.json" ]; do echo "$(date +%H:%M:%S) $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out.load.txt"; sleep 10; done ) &
  (
    source "$U/src/experiments/tools/h077/common.sh"
    H077_BIN=$bin H077_OPTIONS=$R5/h087/train/options.json H077_BUNDLE_FROM=$R5/h096/run/final-A h077_run "$out" 1260 8064 24 8095
  )
  st "$(basename "$out") $(tr -d '\n' < "$out/train.json") $(jq -c 'select(.kind=="step")|{step,seconds,loss,gradient_norm,peak:.cuda_memory.peak_committed_bytes}' "$out/metrics.jsonl" | head -1)"
}
