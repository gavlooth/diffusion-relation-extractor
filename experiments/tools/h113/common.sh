# H113 look helpers, sourced by look.sh (tier 2) and disjoint.sh (tier 3) after PINS, OUT, ENTRY and DRE_SOURCE_COMMIT
# are set. Each arm runs eval_modes from its own fresh private copy of the pinned kernel environment with the empty
# Cargo.toml marker (CubeCL's cache root is the outermost directory holding a Cargo.toml above the working directory;
# H107 run fault); the first arm's process is also the check that the copy's database is the one held open
# (/proc/PID/fd) and that the user cache is unchanged.
# 1200 s: the owner's rule that an experiment is readable within 20 minutes.
LIMIT=1200
# 41 s: the registered scoring reserve (report.mjs reads the reports and logs; the audit; writing the result).
SCORING=41
# 16.5 s: one process start, the H107 look's chunk-1 400.15 s minus its five documents' 383.62 s.
START=16.5
# The parent decoder: the H110 look's control binary (experiments/results/H110/look/sha256.txt), source 6c154bb9.
PARENT_BINARY=/home/christos/dre-scratch/experiments/slot-born-opbench/h110/look/bin/eval_modes-control
PARENT_SHA256=2cd4a2887d85d8c9a2dae4e8ecabe6d6a244f96b05eab3938d1717725f1e5969
# H112's reset bundle (experiments/results/H112/tier-1/summary.json .reset): the package's only bundle.
RESET=/home/christos/dre-scratch/experiments/slot-born-opbench/h112/tier-1/reset-bundle
RESET_MODEL_SHA256=23161d5ac9d364dd39419a2d44d1597558cb6cf2a74ae578f0c9fa6a81841373
RESET_CONFIG_SHA256=1c6a728898feb63e1ef8a36936a34bb8b9e64e3597b83b87fa8a3da0d7406d9c
pin() { jq -er "$1" "$PINS"; }
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
check() { [ "$(sha "$1")" = "$2" ] || { status "$1 differs from its pin; not run"; exit 3; }; }
# bc's result as a JSON number (bc writes .5 for 0.5).
calc() { printf '%.3f' "$(echo "$1" | bc -l)"; }
SHARDS_DIR=$(pin .shards.dir) FINAL_A=$(pin .bundles.final_a.dir) KERNEL_BASE=$(pin .kernel_environment.base) SEED=$(pin .bundles.final_a.sampling_seed)
INVENTORY=$(pin .trusted_inventory.path) INVENTORY_SHA256=$(pin .trusted_inventory.sha256)
BUDGET=$(pin .budget.file) ENV_FILE=$(pin .environment_file.path) BUN=$(pin .bun)
pinned_inputs() {
  check "$FINAL_A/model.bpk" "$(pin .bundles.final_a.model_sha256)"
  check "$FINAL_A/config.json" "$(pin .bundles.final_a.config_sha256)"
  check "$RESET/model.bpk" "$RESET_MODEL_SHA256"
  check "$RESET/config.json" "$RESET_CONFIG_SHA256"
  check "$SHARDS_DIR/shards.json" "$(pin .shards.sha256)"
  check "$INVENTORY" "$INVENTORY_SHA256"
  check "$ENV_FILE" "$(pin .environment_file.sha256)"
  (cd "$KERNEL_BASE" && find . -type f | sed 's#^\./##' | sort) | cmp -s - <(jq -r '.kernel_environment.files | keys[]' "$PINS" | sort) \
    && jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$KERNEL_BASE" && sha256sum -c --quiet - > /dev/null 2>&1) \
    || { status "kernel environment base differs from its pin; not run"; exit 3; }
}
shard() { # SET ID -> "FILE SHA256 RECORD_SHA256" of its singleton shard
  jq -er --arg set "$1" --arg id "$2" '.shards[] | select(.set == $set and .id == $id) | "\(.file) \(.sha256) \(.record_sha256)"' "$SHARDS_DIR/shards.json"
}
listing() { (cd "$1" && find . -type f | sed 's#^\./##' | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done); }
USER_CUBECL=${XDG_CACHE_HOME:-$HOME/.cache}/cubecl
user_cache() { [ -d "$USER_CUBECL" ] && find "$USER_CUBECL" -type f | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done; true; }
kernel_copy() { # ARM
  mkdir -p "$OUT/$1"
  cp -a "$KERNEL_BASE" "$OUT/$1/kernel-environment" && chmod -R u+w "$OUT/$1/kernel-environment"
  jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$OUT/$1/kernel-environment" && sha256sum -c --quiet - > /dev/null 2>&1) \
    || { status "kernel environment copy for $1 differs from its pin; stopped"; exit 3; }
  : > "$OUT/$1/kernel-environment/Cargo.toml"
  listing "$OUT/$1/kernel-environment" > "$OUT/$1/kernel-environment-before.txt"
}
# One arm's cohort and deadlines: ARM SET BUDGET ID=SECONDS...; a document's deadline = BUDGET x its seconds / the sum.
arm_inputs() {
  local dir=$OUT/$1 set=$2 budget=$3; shift 3
  local files=() total=0 pair id seconds file shard_sha256 record
  for pair in "$@"; do total=$(echo "$total + ${pair##*=}" | bc -l); done
  echo '{}' > "$dir/deadlines.json"
  for pair in "$@"; do
    id=${pair%=*} seconds=${pair##*=}
    read -r file shard_sha256 record <<< "$(shard "$set" "$id")"; check "$SHARDS_DIR/$file" "$shard_sha256"; files+=("$SHARDS_DIR/$file")
    jq --arg r "$record" --argjson ms "$(calc "$budget * $seconds / $total * 1000")" '.[$r] = $ms' "$dir/deadlines.json" > "$dir/deadlines.next"
    mv "$dir/deadlines.next" "$dir/deadlines.json"
  done
  jq -s '.[0] + {records: [.[].records[]]}' "${files[@]}" > "$dir/cohort.json"
}
process() { # ARM BUNDLE WALL DOCUMENTS GOLD(on|off) TEST
  local arm=$1 bundle=$2 wall=$3 count=$4 gold=$5 test=$6 D=$OUT/$1
  local args=(--bundle "$bundle" --output "$D/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents "$count"
    --cohort "$D/cohort.json" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256" --deadlines "$D/deadlines.json"
    --gold-likelihood "$gold" --modes proposed --threads 1)
  local environment=(CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1)
  jq -n --arg binary_sha256 "$(sha "$OUT/bin/eval_modes-$arm")" --arg cohort_sha256 "$(sha "$D/cohort.json")" --arg args "${args[*]}" \
    --arg deadlines_sha256 "$(sha "$D/deadlines.json")" --arg model_sha256 "$(sha "$bundle/model.bpk")" --arg config_sha256 "$(sha "$bundle/config.json")" \
    --arg environment "${environment[*]}" --arg working_directory "$D/kernel-environment" --argjson wall "$wall" --arg tools_commit "$DRE_SOURCE_COMMIT" \
    '{binary_sha256:$binary_sha256,cohort_sha256:$cohort_sha256,deadlines_sha256:$deadlines_sha256,model_sha256:$model_sha256,config_sha256:$config_sha256,
      args:$args,environment:$environment,working_directory:$working_directory,wall_seconds:$wall,tools_commit:$tools_commit}' > "$D/provenance.json"
  status "$arm start, $wall s wall, $(left) s left"
  local began from rc seconds
  began=$(date +%s.%N) from=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  set +e
  (cd "$D/kernel-environment" && env "${environment[@]}" timeout -s TERM -k 30 "$wall" "$OUT/bin/eval_modes-$arm" "${args[@]}") > "$D/eval.out" 2> "$D/eval.err"
  rc=$?
  set -e
  seconds=$(echo "$(date +%s.%N) - $began" | bc)
  jq -n --argjson exit "$rc" --argjson seconds "$seconds" '{exit:$exit,seconds:$seconds,gpu_minutes:($seconds/60),timed_out:($exit==124 or $exit==137)}' > "$D/run.json"
  jq -c -n --arg start "$from" --arg end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson seconds "$seconds" --arg entry "$ENTRY_ID" --argjson test "$test" \
    '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:$entry,test:$test}],note:"H113 look, both locks held"}' >> "$BUDGET"
  status "$arm ended: $(jq -c . "$D/run.json")"
}
# The first arm's process held only its copy's databases, and the user cache did not change.
held() { while :; do for p in $(pgrep -f -- "--output $OUT/$1/report.json" || true); do for f in /proc/$p/fd/*; do readlink "$f" || true; done 2>/dev/null; done | { grep -F '.db' || true; } >> "$OUT/$1/open-databases.raw"; sleep 0.2; done; }
copy_check() { # ARM
  sort -u "$OUT/$1/open-databases.raw" > "$OUT/$1/open-databases.txt"
  user_cache > "$OUT/user-cache-after-$1.txt"
  local db=$OUT/$1/kernel-environment/target/environment/
  if ! grep -qF "$db" "$OUT/$1/open-databases.txt" || grep -vqF "$db" "$OUT/$1/open-databases.txt"; then
    status "check failed: the $1 process did not hold only databases in $db; stopped"; exit 4
  fi
  cmp -s "$OUT/user-cache-before.txt" "$OUT/user-cache-after-$1.txt" || { status "check failed: $USER_CUBECL changed; stopped"; exit 4; }
  status "check passed: the $1 process held $(paste -sd' ' "$OUT/$1/open-databases.txt"); $USER_CUBECL unchanged"
}
