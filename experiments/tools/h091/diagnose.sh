#!/bin/bash
# H091 tier 3 (dgx-christos): the one-document Tartu diagnostic (410 s, DRE_COMPONENT_PROFILE=1, every
# decision listing its fully revealed facts) on the unfitted 8094 checkpoint and on tier 2's two final
# fitted copies, with eval_modes built from the implementing commit. Both locks held.
# usage: bash experiments/tools/h091/diagnose.sh OUT_DIR   (tier 2's OUT_DIR, holding final-A and final-B)
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$1
START=$R5/h087/train/latest
EVAL=$R5/h091/build/bin/eval_modes
EVAL_SHA256=d575752670eaade9a3227ad4e4fe80bde210674ff2be72a5050b1b98e806e34e
case "$OUT" in "$R5"/h091/*) ;; *) echo "OUT must be under $R5/h091" >&2; exit 2;; esac
[ -d "$OUT/final-A" ] && [ -d "$OUT/final-B" ] || { echo "tier 2's final copies are missing" >&2; exit 2; }
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$EVAL_SHA256" ] || { status "eval_modes sha256 differs; tier 3 not run"; exit 3; }
diagnose() {
  local bundle=$1 dir=$OUT/diag-$2
  [ -e "$dir" ] && { status "$dir exists; not rerun"; exit 2; }
  mkdir -p "$dir"
  status "diagnostic $2 on $bundle (optimizer_steps $(jq .optimizer_steps "$bundle/manifest.json"), model.bpk $(sha256sum "$bundle/model.bpk" | cut -c1-12))"
  ( set +e; cd "$SRC/rust" && DRE_COMPONENT_PROFILE=1 CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 \
    timeout -s TERM -k 10 410 "$EVAL" --bundle "$bundle" --output "$dir/report.json" --max-slots 256 --max-calls 320 \
      --max-padded-tokens 1 --documents 20 --cohort /home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json \
      --trusted-inventory "$SRC/data/h070-trusted-facts.json" --trusted-inventory-sha256 bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1 \
      --modes proposed --threads 1 > "$dir/eval.out" 2> "$dir/eval.err"; echo "exit $?" > "$dir/exit.txt" )
  grep -E '"kind":"extract_(opening|call)"' "$dir/eval.err" > "$dir/trace.jsonl" || true
  while read -r line; do status "diagnostic $2 call $line"; done < <(jq -c 'select(.kind=="extract_call")|{call,widest_slots,seconds}' "$dir/trace.jsonl")
  status "diagnostic $2 ended: $(cat "$dir/exit.txt"), natural stops $(grep -c '"decision":"NaturalStop"' "$dir/trace.jsonl" || true)"
}
diagnose "$START" 8094-rerun
diagnose "$OUT/final-A" final-A
diagnose "$OUT/final-B" final-B
status "h091 tier 3 diagnostics ended"
