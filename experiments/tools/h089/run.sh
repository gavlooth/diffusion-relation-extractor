#!/bin/bash
# H089 tier 2 (dgx-christos): W = 8 mixed updates (registered 0.5 mix) with the new own-state count coverage,
# from a copy of H087's 8094 checkpoint (h087/train/latest, only read), with the one-document Tartu
# diagnostic after updates 4 and 8 and one same-session rerun of the 8094 diagnostic as the noise bound.
# Order: train 8094 -> 8098, diagnostic of 8098, train 8098 -> 8102, diagnostic of 8102, diagnostic of 8094.
# Training keeps H087's saved options. One status line per update and per diagnostic call goes to
# OUT/status.txt. The training part stops when two updates in a row exceed 1,260 s.
# usage: bash experiments/tools/h089/run.sh OUT_DIR    environment: H077_BIN (built from the H089 change)
source "$(dirname "$0")/../h077/common.sh"
OUT=$1
START=$R5/h087/train
EVAL=$R5/h089/build/bin/eval_modes
# The pin is set once eval_modes is built from the H089 commit. Tier 2 was not run (owner, 2026-11-25),
# so it was never built and this script refuses to start.
EVAL_SHA256=EVAL_SHA256_PIN
UPDATE_LIMIT=1260
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$EVAL_SHA256" ] || { status "eval_modes sha256 differs; not run"; exit 3; }
sha256sum "$START/latest/model.bpk" | cut -d' ' -f1 > "$OUT/start-model.sha256"
status "h089 start from $START/latest (optimizer_steps $(jq .optimizer_steps "$START/latest/manifest.json"), model.bpk $(cat "$OUT/start-model.sha256"))"

train() {
  local stop=$1 part=$2
  (
    set +e
    seen=0 slow=0 last=$(date +%s)
    while true; do
      if [ -f "$OUT/train/metrics.jsonl" ]; then
        jq -c 'select(.kind=="step") | {step,seconds,loss,gradient_norm,count_nll:.denoising.denoising_pass.count_nll,
          count_targets:.denoising.denoising_pass.count_targets,own_documents:.denoising.denoising_pass.own_documents,
          peak:.cuda_memory.peak_committed_bytes}' "$OUT/train/metrics.jsonl" 2>/dev/null > "$OUT/updates.tmp"
        total=$(wc -l < "$OUT/updates.tmp")
        while [ "$seen" -lt "$total" ]; do
          seen=$((seen + 1)); line=$(sed -n "${seen}p" "$OUT/updates.tmp"); last=$(date +%s)
          [ "$(echo "$line" | jq .step)" -gt "$(cat "$OUT/last-logged-step" 2>/dev/null || echo 0)" ] && { status "update $line"; echo "$line" | jq .step > "$OUT/last-logged-step"; }
          if [ "$(echo "$line" | jq ".seconds > $UPDATE_LIMIT")" = true ]; then slow=$((slow + 1)); else slow=0; fi
        done
      fi
      running=$(( $(date +%s) - last ))
      if [ "$slow" -ge 2 ] || { [ "$slow" -ge 1 ] && [ "$running" -gt "$UPDATE_LIMIT" ]; }; then
        status "STOP: two updates in a row over ${UPDATE_LIMIT}s"; echo stopped > "$OUT/training-stopped"
        pkill -TERM -f "prod_train --config $OUT/train/options.json"; exit 0
      fi
      sleep 20
    done
  ) &
  local watch=$!
  if [ "$part" = 1 ]; then
    H077_OPTIONS="$START/options.json" H077_BUNDLE_FROM="$START/latest" h077_run "$OUT/train" $((4 * UPDATE_LIMIT + 300)) 8064 24 "$stop"
  else
    local began rc
    began=$(date +%s.%N)
    set +e
    timeout -s TERM -k 60 $((4 * UPDATE_LIMIT + 300)) "$H077_BIN/prod_train" --config "$OUT/train/options.json" \
      --stop-at-step "$stop" >> "$OUT/train/train.out" 2>> "$OUT/train/train.err"
    rc=$?
    set -e
    jq -n --argjson exit "$rc" --argjson seconds "$(echo "$(date +%s.%N)-$began" | bc)" '{exit:$exit,seconds:$seconds}' > "$OUT/train/train-part2.json"
    grep '"kind":"opening_trace"' "$OUT/train/train.err" > "$OUT/train/opening-trace.jsonl" || true
  fi
  grep '"kind":"count_target"' "$OUT/train/train.err" > "$OUT/train/count-targets.jsonl" || true
  sleep 25; kill $watch 2>/dev/null || true; rm -f "$OUT/updates.tmp"
  status "training part $part ended at step $(jq -s '[.[]|select(.kind=="step")|.step]|max' "$OUT/train/metrics.jsonl")"
}

diagnose() {
  local bundle=$1 dir=$OUT/$2
  mkdir -p "$dir"
  status "diagnostic $2 on $bundle (optimizer_steps $(jq .optimizer_steps "$bundle/manifest.json"))"
  ( set +e; cd "$SRC/rust" && DRE_COMPONENT_PROFILE=1 CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 \
    timeout -s TERM -k 10 410 "$EVAL" --bundle "$bundle" --output "$dir/report.json" --max-slots 256 --max-calls 320 \
      --max-padded-tokens 1 --documents 20 --cohort /home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json \
      --trusted-inventory "$SRC/data/h070-trusted-facts.json" --trusted-inventory-sha256 bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1 \
      --modes proposed --threads 1 > "$dir/eval.out" 2> "$dir/eval.err"; echo "exit $?" > "$dir/exit.txt" )
  grep -E '"kind":"extract_(opening|call)"' "$dir/eval.err" > "$dir/trace.jsonl" || true
  while read -r line; do status "diagnostic $2 call $line"; done < <(jq -c 'select(.kind=="extract_call")|{call,widest_slots,seconds}' "$dir/trace.jsonl")
  status "diagnostic $2 ended: $(cat "$dir/exit.txt")"
}

train 8098 1
[ -e "$OUT/training-stopped" ] && { status "training stopped by the update limit; no diagnostics"; exit 3; }
cp -a "$OUT/train/latest" "$OUT/checkpoint-8098"
diagnose "$OUT/checkpoint-8098" diag-8098
train 8102 2
[ -e "$OUT/training-stopped" ] && { status "training stopped by the update limit after part 1"; exit 3; }
diagnose "$OUT/train/latest" diag-8102
diagnose "$START/latest" diag-8094-rerun
status "h089 ended"
