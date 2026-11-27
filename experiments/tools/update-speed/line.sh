#!/bin/bash
# Update-speed work on slots-born (v18), sourced on dgx-christos. One source copy ($M/build/src, synced from a
# local checkout per version), one target ($M/build/target), binaries per version in $M/bin-NAME. M is ms unless
# UPDATE_SPEED_DIR names another directory.
#   build NAME BIN...        release binaries under runner.lock at -j 6, copied to ms/bin-NAME
#   suite NAME LIMIT GPU ARGS  `cargo test` with ARGS under runner.lock (and the GPU lock when GPU is 1), log ms/tests/NAME.log
#   update OUT BIN           one profiled update 8094 -> 8095 on a copy of H096 final-A converted to v18 (both locks)
#   split OUT                that update's per-part seconds, peak memory, loss and gradient norm (OUT/split.json)
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
M=${UPDATE_SPEED_DIR:-$R5/ms}
export PATH=/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export CARGO_TARGET_DIR=$M/build/target
RUNNER_LOCK=/home/christos/dre-scratch/experiments/runner.lock GPU_LOCK=/tmp/dre-gpu.lock
st() { echo "$(date +%H:%M:%S) $*" >> "$M/status.txt"; }
# Host load below 4 (as for train9-train11), waiting up to 20 minutes.
quiet() { for _ in $(seq 1 120); do awk -v l="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN{exit !(l<4)}' && return; sleep 10; done; }
# locks GPU: runner.lock (and the GPU lock when GPU is 1) for the calling subshell, unless it runs inside a hold.
locks() {
  [ -n "${LOCKS_HELD:-}" ] && return
  exec 9<>"$RUNNER_LOCK"; flock -x 9
  if [ "$1" = 1 ]; then exec 8<>"$GPU_LOCK"; flock -x 8; fi
}
# hold NAME COMMAND...: COMMAND (a line function) with both locks taken once, so a run sharing runner.lock waits once
# for the steps of one hold. Keep a hold well under 10 minutes.
hold() {
  local name=$1; shift
  (
    exec 9<>"$RUNNER_LOCK"; flock -x 9; exec 8<>"$GPU_LOCK"; flock -x 8
    export LOCKS_HELD=1
    local t0; t0=$(date +%s)
    st "hold $name: locks held"
    "$@"; local rc=$?
    st "hold $name: released after $(( $(date +%s) - t0 )) s, exit $rc"
    exit $rc
  )
}
build() {
  local name=$1; shift
  local bins=(); for b in "$@"; do bins+=(--bin "$b"); done
  (
    locks 0
    st "build $name locks held"
    cd "$M/build/src" || exit 1
    local t0; t0=$(date +%s)
    timeout 1150 cargo build -j 6 --release --offline --features cuda "${bins[@]}" > "$M/build-$name.log" 2>&1
    local rc=$?
    mkdir -p "$M/bin-$name"
    [ $rc = 0 ] && for b in "$@"; do cp "$CARGO_TARGET_DIR/release/$b" "$M/bin-$name/"; done && (cd "$M/bin-$name" && sha256sum -- * > SHA256SUMS)
    st "build $name exit $rc $(( $(date +%s) - t0 )) s"
    exit $rc
  )
}
# GPU suites hold both locks; CPU suites only runner.lock and must not select a GPU test (filter with --skip _gpu).
suite() {
  local name=$1 limit=$2 gpu=$3; shift 3
  mkdir -p "$M/tests"
  (
    locks "$gpu"
    if [ "$gpu" = 1 ]; then export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda; fi
    st "suite $name locks held"
    cd "$M/build/src" || exit 1
    local t0; t0=$(date +%s)
    RUST_BACKTRACE=1 timeout -s TERM -k 30 "$limit" cargo test -j 6 --release --offline --features cuda "$@" > "$M/tests/$name.log" 2>&1
    local rc=$?
    st "suite $name exit $rc $(( $(date +%s) - t0 )) s: $(grep '^test result' "$M/tests/$name.log" | sed 's/; finished.*//' | paste -sd'|')"
    exit $rc
  )
}
# update OUT BIN: inside a hold it does not wait for a quiet host (the run sharing the locks is then paused).
update() {
  local out=$1 bin=$2
  [ -n "${LOCKS_HELD:-}" ] || quiet
  st "$(basename "$out") start at load $(cut -d' ' -f1 /proc/loadavg) with $bin"
  (
    source "$M/build/src/experiments/tools/h077/common.sh"
    H077_BIN=$bin H077_OPTIONS=$R5/h087/train/options.json H077_BUNDLE_FROM=$R5/h096/run/final-A-v18 h077_run "$out" 1100 8064 24 8095
  )
  st "$(basename "$out") $(tr -d '\n ' < "$out/train.json") $(split "$out" | jq -c '{update,peak_gb,loss,gradient_norm}')"
}
split() {
  local out=$1
  jq -s '
    def ph(n): [.[] | select(.kind=="phase_end" and .phase==n and .step!=null) | .wall_seconds] | add // 0;
    {update: ph("update"), relation_encoder: ph("relation_encoder"), relation_backward: ph("relation_encoder.backward"),
     encoder: ph("encoder"), backward: ph("step.backward"), optimizer_and_clip: (ph("optimizer") + ph("gradient_norm_clip")),
     microbatches: [.[] | select(.kind=="phase_end" and .phase=="microbatch") | .wall_seconds]}' "$out/phases.jsonl" > "$out/split-phases.json"
  jq -s 'group_by(.name) | map({key: .[0].name, value: {seconds: (map(.seconds) | add), calls: length, operations: (map(.operations // 0) | add)}}) | from_entries' \
    "$out/component-profile.jsonl" > "$out/split-components.json"
  jq -s '.[0] as $p | .[1] as $c | .[2] as $m | $p + {
      exposure: $c.exposure_total.seconds, attached_likelihood: $c.attached_event_likelihood.seconds, attached_targets: $c.attached_targets.seconds,
      pre_opening: $c.attached_pre_opening.seconds, content_pass: $c.attached_content_pass.seconds, metrics: $c.attached_metrics.seconds,
      setup: $c.rollout_setup.seconds, exposure_calls: $c.extract_call_draw.calls,
      peak_gb: ($m.cuda_memory.peak_committed_bytes / 1e9), loss: $m.loss, gradient_norm: $m.gradient_norm}
    | . + {rest: (.update - .exposure - .backward - .relation_backward - .attached_likelihood - .relation_encoder - .encoder - .attached_targets - .pre_opening - .content_pass - .metrics - .setup - .optimizer_and_clip)}' \
    "$out/split-phases.json" "$out/split-components.json" <(jq -c 'select(.kind=="step")' "$out/metrics.jsonl") > "$out/split.json"
  cat "$out/split.json"
}
# sync_source STAGE: the staged source (rsync'd from a local checkout's tracked files) into ms/build/src; only changed
# files are rewritten and get new times. No --delete: the copy also holds untracked inputs the tests read.
sync_source() {
  rsync -rlp --checksum --exclude /target --exclude /.git "$1/" "$M/build/src/"
}
# The suites this line runs on a merged change: dre-relations CPU, the root CPU selection (eval::, extract::, then
# production_gold, batched_, count_fit, the triplet objective, reverse::, slot_born, train::checkpoint, config::), the
# one test that must run alone, the default GPU tests. CPU runs skip every _gpu test. Each group but root-a-gold is one
# hold of under 10 minutes so a training run sharing runner.lock waits little; the tests that take minutes each run in
# their own groups.
# The gold measurement test alone takes 8 to 15 minutes on the CPU (492 s alone in h113, the long pole of 778 s and 872 s
# root-a runs in ms; past 540 s with the other slow tests), so it runs alone in root-a-gold with 900 s, the largest
# measured time with a margin, under the 20-minute limit.
# usage: suites TAG [GROUP...]; GROUPs from quick (test build, relations-cpu, root-alone, gpu) root-a root-a-slow
# root-a-gold root-b root-b-slow1 root-b-slow2, all by default. Returns non-zero when a group fails.
A_SLOW=(extract::tests::batched_documents_equal_each_document_alone_cpu extract::tests::extraction_count_context_follows_the_trainer_rule_cpu
  extract::tests::gold_likelihood_off_changes_only_the_gold_block_cpu extract::tests::listed_documents_extraction_equals_the_whole_call_cpu)
A_GOLD=extract::tests::gold_measurement_equals_one_query_at_a_time_cpu
T=train::production_loop::source_training::triplet::tests
B_SLOW1=(train::count_fit::tests::count_fit_layers_round_trip_into_a_bundle_copy_that_resumes_cpu
  train::count_fit::tests::count_fit_recovers_a_planted_law_of_a_state_scalar_and_ignores_a_noise_scalar_cpu
  $T::batched_objective_equals_each_document_alone_cpu $T::count_reader_reproduces_the_trainer_law_and_target_cpu)
B_SLOW2=($T::listed_documents_objective_equals_the_whole_call_cpu $T::objective_runs_both_branches_on_trusted_and_partial_documents_cpu
  $T::relations_once_per_update_equal_a_pass_per_microbatch_cpu $T::slot_born_trusted_vs_partial_consumer_cpu
  $T::warmup_updates_select_no_own_trajectory_then_the_mix_resumes_with_todays_draws_cpu)
CPU=(--skip _gpu --skip _cuda)
skips() { for name in "$@"; do printf -- '--skip\n%s\n' "$name"; done; }
quick_suites() {
  local tag=$1
  suite "$tag-build" 400 0 -p dre-relations -p diffusion-relation-extractor --lib --tests --no-run || return 1
  local rc=0
  suite "$tag-relations-cpu" 200 0 -p dre-relations -- "${CPU[@]}" --test-threads 4 || rc=1
  suite "$tag-root-alone" 100 0 -p diffusion-relation-extractor --lib -- the_same_seed_converts_to_the_same_bytes || rc=1
  suite "$tag-gpu" 200 1 -p diffusion-relation-extractor -p dre-relations --lib -- gpu --test-threads 1 || rc=1
  return $rc
}
# Run each slow extraction comparison alone: together they exceeded 540 s after the
# leaf-normaliser range repair, although no assertion failed. Each invocation keeps
# its full fixture and tolerances and returns inside the 20-minute check limit.
slow_extraction_suites() {
  local tag=$1 name rc=0
  for name in "${A_SLOW[@]}"; do
    hold "$tag-root-a-slow-${name##*::}" suite "$tag-root-a-slow-${name##*::}" 1100 0 \
      -p diffusion-relation-extractor --lib -- "$name" --exact --test-threads 1 || rc=1
  done
  return $rc
}
suites() {
  local tag=$1; shift
  local names=("$@"); [ ${#names[@]} = 0 ] && names=(quick root-a root-a-slow root-a-gold root-b root-b-slow1 root-b-slow2)
  local a_skip b_skip rc=0
  mapfile -t a_skip < <(skips "${A_SLOW[@]}" "$A_GOLD"); mapfile -t b_skip < <(skips "${A_SLOW[@]}" "$A_GOLD" "${B_SLOW1[@]}" "${B_SLOW2[@]}")
  for name in "${names[@]}"; do case $name in
    quick) hold "$tag-quick" quick_suites "$tag" ;;
    root-a) hold "$tag-$name" suite "$tag-$name" 540 0 -p diffusion-relation-extractor --lib -- eval:: extract:: "${CPU[@]}" "${a_skip[@]}" --test-threads 4 ;;
    root-a-slow) slow_extraction_suites "$tag" ;;
    root-a-gold) hold "$tag-$name" suite "$tag-$name" 900 0 -p diffusion-relation-extractor --lib -- "$A_GOLD" --exact --test-threads 1 ;;
    root-b) hold "$tag-$name" suite "$tag-$name" 540 0 -p diffusion-relation-extractor --lib -- production_gold batched_ count_fit $T \
      reverse:: slot_born train::checkpoint config:: "${CPU[@]}" "${b_skip[@]}" --skip the_same_seed_converts_to_the_same_bytes --test-threads 4 ;;
    root-b-slow1) hold "$tag-$name" suite "$tag-$name" 540 0 -p diffusion-relation-extractor --lib -- "${B_SLOW1[@]}" --exact --test-threads 4 ;;
    root-b-slow2) hold "$tag-$name" suite "$tag-$name" 540 0 -p diffusion-relation-extractor --lib -- "${B_SLOW2[@]}" --exact --test-threads 5 ;;
  esac || rc=1; done
  return $rc
}
