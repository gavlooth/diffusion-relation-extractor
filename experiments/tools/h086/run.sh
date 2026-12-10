#!/bin/bash
# H087 (H086 with the critic's R1-R3; dgx-christos): W_mix = 6 mixed updates (registered 0.5 mix) from a copy of H080's warmed checkpoint
# (step 8088), with the one-document extraction diagnostic (Tartu, 420 s) after updates 3 and 6 and one
# same-session rerun of the 8088 diagnostic as the noise bound.
# Order: train 8088 -> 8091, diagnostic of 8091, train 8091 -> 8094, diagnostic of 8094, diagnostic of 8088.
# Training keeps H080's saved options (the trainer refuses changed ones on resume; the warm-up window ended
# at 8087). One status line per update and per diagnostic call goes to OUT/status.txt. The training part
# stops when two updates in a row exceed 1,260 s (an update still running past 1,260 s counts).
# usage: bash experiments/tools/h086/run.sh OUT_DIR    environment: H077_BIN as in h077/common.sh
source "$(dirname "$0")/../h077/common.sh"
OUT=$1
WARM=$R5/h080/warm
EVAL=$R5/bin-h087-8ca6b1c/eval_modes
EVAL_SHA256=af733d31b0ea510bc9fbf3fbcfb363d904a0bbf657b805ddf2818394825197e0
UPDATE_LIMIT=1260
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$EVAL_SHA256" ] || { status "eval_modes sha256 differs; not run"; exit 3; }
status "h087 start from $WARM/latest (model.bpk $(cat "$WARM/final-model.sha256"))"

# One training part: resume OUT/train to STOP; per-update status lines and the two-in-a-row stop rule.
train() {
  local stop=$1 part=$2
  (
    set +e
    seen=0 slow=0 last=$(date +%s)
    while true; do
      if [ -f "$OUT/train/metrics.jsonl" ]; then
        jq -c 'select(.kind=="step") | {step,seconds,loss,gradient_norm,count_nll:.denoising.denoising_pass.count_nll,
          own_documents:.denoising.denoising_pass.own_documents,peak:.cuda_memory.peak_committed_bytes}' "$OUT/train/metrics.jsonl" 2>/dev/null > "$OUT/updates.tmp"
        total=$(wc -l < "$OUT/updates.tmp")
        while [ "$seen" -lt "$total" ]; do
          seen=$((seen + 1)); line=$(sed -n "${seen}p" "$OUT/updates.tmp"); last=$(date +%s)
          status "update $line"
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
    H077_OPTIONS="$WARM/options.json" H077_BUNDLE_FROM="$WARM/latest" h077_run "$OUT/train" $((3 * UPDATE_LIMIT + 300)) 8064 24 "$stop"
  else
    # Resume from OUT/train/latest with the same options (h077_run refuses an existing latest).
    local began rc
    began=$(date +%s.%N)
    set +e
    timeout -s TERM -k 60 $((3 * UPDATE_LIMIT + 300)) "${H077_BIN:-$R5/target/release}/prod_train" --config "$OUT/train/options.json" \
      --stop-at-step "$stop" >> "$OUT/train/train.out" 2>> "$OUT/train/train.err"
    rc=$?
    set -e
    jq -n --argjson exit "$rc" --argjson seconds "$(echo "$(date +%s.%N)-$began" | bc)" '{exit:$exit,seconds:$seconds}' > "$OUT/train/train-part2.json"
    grep '"kind":"opening_trace"' "$OUT/train/train.err" > "$OUT/train/opening-trace.jsonl" || true
    grep '"kind":"exposure_call"' "$OUT/train/train.err" > "$OUT/train/exposure-calls.jsonl" || true
  fi
  sleep 25; kill $watch 2>/dev/null || true; rm -f "$OUT/updates.tmp"
  status "training part $part ended at step $(jq -s '[.[]|select(.kind=="step")|.step]|max' "$OUT/train/metrics.jsonl")"
}

# The one-document diagnostic (Tartu, first cohort document; --max-padded-tokens 1), 420 s.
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

train 8091 1
[ -e "$OUT/training-stopped" ] && { status "training stopped by the update limit; no diagnostics"; exit 3; }
cp -a "$OUT/train/latest" "$OUT/checkpoint-8091"
diagnose "$OUT/checkpoint-8091" diag-8091
train 8094 2
[ -e "$OUT/training-stopped" ] && { status "training stopped by the update limit after part 1"; exit 3; }
diagnose "$OUT/train/latest" diag-8094
diagnose "$WARM/latest" diag-8088-rerun
status "h087 ended"
