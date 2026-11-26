#!/bin/bash
# H107 descriptive companion to the candidate-cohort arm (dgx-christos), the lead's choice under the owner's rule that
# every experiment be evaluable within 20 minutes; outside tests[2]'s verdict and deciding nothing. The 20
# already-seen report-cohort documents, gold likelihood off, final-A at seed 20261015, the same flags, document order
# and process grouping for both pinned binaries (manifest.json), both locks, the whole check inside one wall limit of
# LIMIT seconds from the moment both locks are held.
#   Grouping: chunks of CHUNK documents in cohort order, one process per chunk and arm, run as control chunk 1,
#   candidate chunk 1, control chunk 2, ... so that a wall cut leaves the reached documents paired. A process starts
#   only if at least MIN_CHUNK seconds remain and runs under `timeout` set to the seconds left; after a process is
#   cut off, or once too little time remains, nothing further starts; documents not reached are listed in status.txt.
# Each arm starts from its own fresh private copy of the pinned read-only kernel environment (pins.kernel_environment),
# checked against the pins and shared by that arm's processes; file listings before and after; a third verified copy
# is the baseline of autotune-audit.mjs (control against candidate, OUT/autotune-audit.json). The cohort files are
# built from the pinned singleton cohort shards (each checked against shards.json). No frames, no replay, no
# report.mjs verdict, no H105 reproduction. Budget lines go to budget.jsonl under test "owner_descriptive_check".
# usage: DRE_SOURCE_COMMIT=SHA bash experiments/tools/h107/look.sh PINS OUT   (OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") OUT=$(realpath -m "$2")
# 1200 s: the owner's rule that an experiment is evaluable within 20 minutes, both arms included.
LIMIT=1200
# 5: a cut-off process loses at most 5 of the 20 documents, at one process start (about 45 s on run2) per chunk.
CHUNK=5
# 120 s: one process start (about 45 s on run2) plus at least one cohort document (H106: about 16 s each, gold off).
MIN_CHUNK=120
pin() { jq -er "$1" "$PINS"; }
[ -n "${DRE_SOURCE_COMMIT:-}" ] || { echo "DRE_SOURCE_COMMIT names the tools commit" >&2; exit 2; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT"
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
SHARDS_DIR=$(pin .shards.dir) BUNDLE=$(pin .bundles.final_a.dir) KERNEL_BASE=$(pin .kernel_environment.base)
INVENTORY=$(pin .trusted_inventory.path) INVENTORY_SHA256=$(pin .trusted_inventory.sha256) DEADLINES=$(pin .deadlines.path)
BUDGET=$(pin .budget.file) ENTRY_ID=$(pin .entry) ENV_FILE=$(pin .environment_file.path)
check() { [ "$(sha "$1")" = "$2" ] || { status "$1 differs from its pin; not run"; exit 3; }; }
check "$(pin .binaries.control.path)" "$(pin .binaries.control.sha256)"
check "$(pin .binaries.candidate.path)" "$(pin .binaries.candidate.sha256)"
check "$BUNDLE/model.bpk" "$(pin .bundles.final_a.model_sha256)"
check "$BUNDLE/config.json" "$(pin .bundles.final_a.config_sha256)"
check "$SHARDS_DIR/shards.json" "$(pin .shards.sha256)"
check "$INVENTORY" "$INVENTORY_SHA256"
check "$DEADLINES" "$(pin .deadlines.sha256)"
check "$ENV_FILE" "$(pin .environment_file.sha256)"
(cd "$KERNEL_BASE" && find . -type f | sed 's#^\./##' | sort) | cmp -s - <(jq -r '.kernel_environment.files | keys[]' "$PINS" | sort) \
  && jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$KERNEL_BASE" && sha256sum -c --quiet - > /dev/null 2>&1) \
  || { status "kernel environment base differs from its pin; not run"; exit 3; }
# Cohort files from the pinned singletons, in cohort order: one per chunk, the same files for both arms.
mapfile -t COHORT < <(jq -r '.shards[] | select(.set == "cohort") | "\(.index) \(.file) \(.sha256)"' "$SHARDS_DIR/shards.json")
[ "${#COHORT[@]}" = 20 ] || { status "shards.json lists ${#COHORT[@]} cohort shards, not 20; not run"; exit 3; }
FILES=()
for line in "${COHORT[@]}"; do read -r index file shard_sha256 <<< "$line"; check "$SHARDS_DIR/$file" "$shard_sha256"; FILES+=("$SHARDS_DIR/$file"); done
cohort() { jq -s '.[0] + {records: [.[].records[]]}' "$@"; }
CHUNKS=$((20 / CHUNK))
for ((c = 1; c <= CHUNKS; c++)); do cohort "${FILES[@]:$(((c - 1) * CHUNK)):CHUNK}" > "$OUT/cohort-chunk-$c.json"; done
jq -n --argjson chunk "$CHUNK" --argjson limit "$LIMIT" --arg control "$(pin .binaries.control.sha256)" --arg candidate "$(pin .binaries.candidate.sha256)" \
  '{order:"control chunk 1, candidate chunk 1, control chunk 2, candidate chunk 2, ...",chunk_documents:$chunk,wall_limit_seconds:$limit,
    binaries:{control:$control,candidate:$candidate},chunks:[inputs | {file:input_filename,ids:[.records[].id]}]}' \
  "$OUT"/cohort-chunk-*.json > "$OUT/manifest.json"
listing() { (cd "$1" && find . -type f | sed 's#^\./##' | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done); }
source "$ENV_FILE"
status "waiting for both locks as pid $$ $(whoami)@$(hostname); tools $DRE_SOURCE_COMMIT"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
T0=$(date +%s.%N)
status "both locks held; wall limit $LIMIT s from now"
left() { echo "$LIMIT - ($(date +%s.%N) - $T0)" | bc | cut -d. -f1; }
# One process: BINARY_NAME NAME COHORT_FILE DOCUMENTS WORKDIR
process() {
  local binary=$1 name=$2 cohort=$3 documents=$4 workdir=$5 D=$OUT/$2 wall
  wall=$(left)
  mkdir -p "$D"
  local args=(--bundle "$BUNDLE" --output "$D/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents "$documents"
    --cohort "$cohort" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256" --deadlines "$DEADLINES"
    --gold-likelihood off --modes proposed --threads 1)
  local environment=(CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1)
  jq -n --arg binary "$(pin ".binaries.$binary.path")" --arg binary_sha256 "$(pin ".binaries.$binary.sha256")" --arg cohort "$cohort" \
    --arg cohort_sha256 "$(sha "$cohort")" --arg args "${args[*]}" --arg environment "${environment[*]}" --arg working_directory "$workdir" \
    --argjson wall "$wall" --arg tools_commit "$DRE_SOURCE_COMMIT" --arg pins_sha256 "$(sha "$PINS")" \
    '{binary:$binary,binary_sha256:$binary_sha256,cohort:$cohort,cohort_sha256:$cohort_sha256,args:$args,environment:$environment,
      working_directory:$working_directory,wall_seconds:$wall,tools_commit:$tools_commit,pins_sha256:$pins_sha256}' > "$D/provenance.json"
  status "$name start, $wall s left"
  local began from rc seconds
  began=$(date +%s.%N) from=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  set +e
  (cd "$workdir" && env "${environment[@]}" timeout -s TERM -k 30 "$wall" "$(pin ".binaries.$binary.path")" "${args[@]}") > "$D/eval.out" 2> "$D/eval.err"
  rc=$?
  set -e
  seconds=$(echo "$(date +%s.%N) - $began" | bc)
  jq -n --argjson exit "$rc" --argjson seconds "$seconds" '{exit:$exit,seconds:$seconds,gpu_minutes:($seconds/60),timed_out:($exit==124 or $exit==137)}' > "$D/run.json"
  jq -c -n --arg start "$from" --arg end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson seconds "$seconds" --arg entry "$ENTRY_ID" --arg note "H107 owner-directed descriptive check, $name, both locks held by look.sh" \
    '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:$entry,test:"owner_descriptive_check"}],note:$note}' >> "$BUDGET"
  status "$name ended: $(jq -c . "$D/run.json")"
}
arm_environment() {
  local workdir=$OUT/$1/kernel-environment
  mkdir -p "$OUT/$1"
  cp -a "$KERNEL_BASE" "$workdir" && chmod -R u+w "$workdir"
  jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$workdir" && sha256sum -c --quiet - > /dev/null 2>&1) \
    || { status "kernel environment copy for $1 differs from its pin; stopped"; exit 3; }
  # CubeCL's default cache root (cubecl-environment 0.11.3 persistence/root.rs, "target") is <the outermost directory
  # holding a Cargo.toml above the working directory>/target/environment, else the user cache directory. The master
  # came from a source tree with a Cargo.toml; this empty marker makes the copy that root (h107/run2 had none and
  # opened ~/.cache/cubecl instead).
  : > "$workdir/Cargo.toml"
  listing "$workdir" > "$OUT/$1/kernel-environment-before.txt"
}
jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" > "$OUT/kernel-environment.sha256"
mkdir -p "$OUT/audit-base"
cp -a "$KERNEL_BASE" "$OUT/audit-base/kernel-environment" && chmod -R u+w "$OUT/audit-base/kernel-environment"
(cd "$OUT/audit-base/kernel-environment" && sha256sum -c --quiet "$OUT/kernel-environment.sha256" > /dev/null 2>&1) || { status "audit baseline copy differs from its pin; stopped"; exit 3; }
arm_environment control
arm_environment candidate
# The first control process doubles as the check that the copy's database is the one opened: while it runs, the
# database files its processes hold open are read from /proc/PID/fd every 0.2 s (control/open-databases.txt); every
# file under the user cache directory is listed with sha256, size and mtime before and after. It passes only if a
# held database lies in the control copy's target/environment, none lies elsewhere, and the user cache is unchanged;
# otherwise nothing further starts (exit 4), so no candidate process runs.
USER_CUBECL=${XDG_CACHE_HOME:-$HOME/.cache}/cubecl
user_cache() { [ -d "$USER_CUBECL" ] && find "$USER_CUBECL" -type f | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done; true; }
held() { while :; do for p in $(pgrep -f -- "--output $OUT/control/chunk-1/report.json" || true); do for f in /proc/$p/fd/*; do readlink "$f" || true; done 2>/dev/null; done | { grep -F '.db' || true; } >> "$OUT/control/open-databases.raw"; sleep 0.2; done; }
user_cache > "$OUT/user-cache-before.txt"
checked=
stop=
for ((c = 1; c <= CHUNKS; c++)); do
  for arm in control candidate; do
    if [ -n "$stop" ] || [ "$(left)" -lt "$MIN_CHUNK" ]; then
      stop=${stop:-"$(left) s left of $LIMIT"}; status "$arm chunk $c not started ($stop): $(jq -r '[.records[].id] | join("; ")' "$OUT/cohort-chunk-$c.json")"; continue
    fi
    if [ -z "$checked" ]; then : > "$OUT/control/open-databases.raw"; held & SAMPLER=$!; fi
    process "$arm" "$arm/chunk-$c" "$OUT/cohort-chunk-$c.json" "$CHUNK" "$OUT/$arm/kernel-environment"
    if [ -z "$checked" ]; then
      checked=1
      kill "$SAMPLER"; wait "$SAMPLER" 2>/dev/null || true
      sort -u "$OUT/control/open-databases.raw" > "$OUT/control/open-databases.txt"
      user_cache > "$OUT/user-cache-after-first.txt"
      COPY_DB=$OUT/control/kernel-environment/target/environment/
      if ! grep -qF "$COPY_DB" "$OUT/control/open-databases.txt" || grep -vqF "$COPY_DB" "$OUT/control/open-databases.txt"; then
        status "check failed: the first control process did not hold only databases in $COPY_DB (control/open-databases.txt); stopped"; exit 4
      fi
      if ! cmp -s "$OUT/user-cache-before.txt" "$OUT/user-cache-after-first.txt"; then
        status "check failed: $USER_CUBECL changed during the first process; stopped"; exit 4
      fi
      status "check passed: the first control process held $(paste -sd' ' "$OUT/control/open-databases.txt") and $USER_CUBECL is unchanged"
    fi
    if jq -e '.timed_out' "$OUT/$arm/chunk-$c/run.json" > /dev/null; then stop="$arm chunk $c cut off at the wall limit"; status "$stop"; fi
  done
done
for arm in control candidate; do listing "$OUT/$arm/kernel-environment" > "$OUT/$arm/kernel-environment-after.txt"; done
status "done; $(left) s of $LIMIT left"
"$(pin .bun)" "$(dirname "$0")/autotune-audit.mjs" --master "$KERNEL_BASE" --base "$OUT/audit-base/kernel-environment/target/environment" \
  --arm "control=$OUT/control/kernel-environment/target/environment" --arm "candidate=$OUT/candidate/kernel-environment/target/environment" \
  --compare control,candidate > "$OUT/autotune-audit.json"
status "autotune audit written"
