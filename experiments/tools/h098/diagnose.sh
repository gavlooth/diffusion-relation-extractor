#!/bin/bash
# H098 tier 2 (dgx-christos): the one-document Tartu diagnostic (410 s, DRE_COMPONENT_PROFILE=1; every
# decision lists its fully revealed facts, F*, the answer's size, expected correct count and stalled
# count) with the futility stop, on H096's two fitted copies (final-A; final-B the seed check), read in
# place, with eval_modes built from the implementing commit. Both locks held. The recorded H096 traces
# of the same rows are the reference (decide.mjs).
# usage: bash experiments/tools/h098/diagnose.sh OUT_DIR   (fresh, under slot-born-opbench/h098)
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$1
COPIES=$R5/h096/run
EVAL=$R5/h098/build/bin/eval_modes
EVAL_SHA256=a1d0685bc323e20623f4254ab2f6ba9e67979383fe6ef06ce62e1a56919f14b9
case "$OUT" in "$R5"/h098/*) ;; *) echo "OUT must be under $R5/h098" >&2; exit 2;; esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
[ "$(sha256sum "$COPIES/final-A/model.bpk" | cut -d' ' -f1)" = ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381 ] || { echo "final-A differs" >&2; exit 3; }
[ "$(sha256sum "$COPIES/final-B/model.bpk" | cut -d' ' -f1)" = 9d4466c9fb950d6307dc9947a8d29f48b5f8be36cf6806eff962d8f2d418c2ff ] || { echo "final-B differs" >&2; exit 3; }
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$EVAL_SHA256" ] || { status "eval_modes sha256 differs; tier 2 not run"; exit 3; }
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
  grep -E '"kind":"extract_(opening|call|readout)"' "$dir/eval.err" > "$dir/trace.jsonl" || true
  while read -r line; do status "diagnostic $2 call $line"; done < <(jq -c 'select(.kind=="extract_call")|{call,widest_slots,seconds}' "$dir/trace.jsonl")
  status "diagnostic $2 ended: $(cat "$dir/exit.txt"), natural stops $(grep -c '"decision":"NaturalStop"' "$dir/trace.jsonl" || true)"
}
diagnose "$COPIES/final-A" final-A
diagnose "$COPIES/final-B" final-B
status "h098 tier 2 diagnostics ended"
