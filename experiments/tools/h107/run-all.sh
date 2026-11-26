#!/bin/bash
# H107 tests[2] driver (dgx-christos), the order fixed in decision.tests_2_candidate_1_comparison_admission.disclosures:
#   gate: every pinned file's sha256 (both binaries, environment file, both bundles' model and config, the seed-4
#         manifest, shards.json, roster.json, deadlines.json, the trusted inventory, the validation records, H105's four
#         reports, every file of the read-only kernel-environment master) and every shard manifest against shards.json,
#         and the master holding exactly the pinned files with no write permission; then a fresh private writable copy
#         of the master at OUT_ROOT/kernel-environment-gate, checked against the manifest (the audit's snapshot
#         baseline; no process runs in it). Any difference: nothing starts (gate.txt, exit 3).
#   then, of the fixed order (control decision, control cohort, replay_control, replay_candidate, candidate decision,
#   control_seed4 decision, candidate cohort), the first COUNT arms through run.sh PINS ARM SET OUT (each arm from its
#   own fresh copy of the master, stopped by the test ceiling); COUNT 0 runs the gate alone.
#   last: autotune-audit.mjs over every arm's kernel environment against the gate copy, comparing control and
#   candidate extraction and control and candidate replay (OUT_ROOT/autotune-audit.json).
# usage: DRE_SOURCE_COMMIT=SHA bash experiments/tools/h107/run-all.sh PINS OUT_ROOT COUNT
set -euo pipefail
PINS=$(realpath "$1") ROOT=$(realpath -m "$2") COUNT=$3
ORDER=("control decision" "control cohort" "replay_control decision" "replay_candidate decision" "candidate decision" "control_seed4 decision" "candidate cohort")
[[ "$COUNT" =~ ^[0-7]$ ]] || { echo "COUNT must be 0 to 7" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
MASTER=$(jq -er .kernel_environment.base "$PINS") BUN=$(jq -er .bun "$PINS")
mkdir -p "$ROOT"
{
  jq -r '[.environment_file, .binaries.control, .binaries.candidate,
    {path:(.bundles.final_a.dir+"/model.bpk"),sha256:.bundles.final_a.model_sha256}, {path:(.bundles.final_a.dir+"/config.json"),sha256:.bundles.final_a.config_sha256},
    {path:(.bundles.seed4.dir+"/model.bpk"),sha256:.bundles.seed4.model_sha256}, {path:(.bundles.seed4.dir+"/config.json"),sha256:.bundles.seed4.config_sha256},
    {path:(.bundles.seed4.dir+"/manifest.json"),sha256:.bundles.seed4.manifest_sha256},
    {path:(.shards.dir+"/shards.json"),sha256:.shards.sha256}, {path:(.shards.dir+"/roster.json"),sha256:.shards.roster_sha256},
    .deadlines, .trusted_inventory, .records] + .h105.reports
    + [.kernel_environment as $k | $k.files | to_entries[] | {path:($k.base+"/"+.key),sha256:.value}] | .[] | "\(.sha256)  \(.path)"' "$PINS"
  SHARDS_DIR=$(jq -r .shards.dir "$PINS")
  jq -r --arg dir "$SHARDS_DIR" '.shards[] | "\(.sha256)  \($dir)/\(.file)"' "$SHARDS_DIR/shards.json"
} > "$ROOT/gate.sha256"
gate() { echo "$*" >> "$ROOT/gate.txt"; }
fail() { gate "GATE FAILED: $*; nothing started"; exit 3; }
gate "$(date -Is) gate: pins $(sha256sum "$PINS" | cut -d' ' -f1), tools $DRE_SOURCE_COMMIT, first $COUNT arms"
sha256sum -c "$ROOT/gate.sha256" >> "$ROOT/gate.txt" 2>&1 || fail "a pinned file differs"
(cd "$MASTER" && find . -type f | sed 's#^\./##' | sort) | cmp -s - <(jq -r '.kernel_environment.files | keys[]' "$PINS" | sort) || fail "the master holds other files than the pinned ones"
writable=$(find "$MASTER" -perm /222 | wc -l)
gate "master $MASTER: $(stat -c '%A %U %n' "$MASTER" "$MASTER"/target "$MASTER"/target/environment | tr '\n' ';') entries with any write bit: $writable"
[ "$writable" = 0 ] || fail "the master is writable"
COPY=$ROOT/kernel-environment-gate
if [ ! -e "$COPY" ]; then cp -a "$MASTER" "$COPY" && chmod -R u+w "$COPY"; fi
jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$COPY" && sha256sum -c -) >> "$ROOT/gate.txt" 2>&1 || fail "the private copy differs from the manifest"
gate "fresh private copy $COPY matches the manifest"
gate "GATE PASSED: $(wc -l < "$ROOT/gate.sha256") pinned files"
for arm in "${ORDER[@]:0:$COUNT}"; do
  set -- $arm
  echo "$(date -Is) $1 $2 start" >> "$ROOT/driver.txt"
  bash "$HERE/run.sh" "$PINS" "$1" "$2" "$ROOT"
  echo "$(date -Is) $1 $2 end" >> "$ROOT/driver.txt"
done
ARMS=()
for arm in "${ORDER[@]}"; do set -- $arm; e=$ROOT/$1-$2/kernel-environment/target/environment; [ -d "$e" ] && ARMS+=(--arm "$1-$2=$e"); done
"$BUN" "$HERE/autotune-audit.mjs" --master "$MASTER" --base "$COPY/target/environment" "${ARMS[@]}" \
  $( [ -d "$ROOT/control-decision/kernel-environment" ] && [ -d "$ROOT/candidate-decision/kernel-environment" ] && echo --compare control-decision,candidate-decision ) \
  $( [ -d "$ROOT/replay_control-decision/kernel-environment" ] && [ -d "$ROOT/replay_candidate-decision/kernel-environment" ] && echo --compare replay_control-decision,replay_candidate-decision ) \
  > "$ROOT/autotune-audit.json"
echo "$(date -Is) autotune audit written ($ROOT/autotune-audit.json)" >> "$ROOT/driver.txt"
