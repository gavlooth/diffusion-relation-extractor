#!/usr/bin/env bash
# H126 on the training host: stop slot-born-run-1 after its current update, run tests[1] and tests[2], pin the H126
# build only if both survive, and start the driver again in every case (on the new pin or on the unchanged one).
# Before it: H126/bin holds the binaries of COMMIT with built.sha256, H126/src the commit's tracked files with
# SOURCE_COMMIT, and work/h126-build the two unit-test logs of that build. Each run writes its test results to a
# new directory H126/runs/UTC-TIME and removes nothing an earlier run wrote.
# usage: run_and_pin.sh COMMIT
set -uo pipefail
COMMIT=$1; OLD=75c9f5c6; OLD_COMMIT=75c9f5c6491860904dd5b357a029e1f5b9f880c4
X=$HOME/dre-scratch/experiments; R=$X/slot-born-run-1; H=$X/H126; T=$X/work/src/experiments/tools/h126
UNIT=dre-joint-run@slot-born-run-1
log(){ echo "$(date -u +%FT%TZ) $*" >> "$H/deploy.log"; }
refuse(){ log "$1; nothing done"; exit 1; }

[ "$(tail -1 "$H/bin/built.sha256")" = "source $COMMIT" ] || refuse "built.sha256 is not of $COMMIT"
(cd "$H/bin" && sha256sum -c --quiet <(grep -v '^source' built.sha256)) || refuse "the H126 binaries differ from built.sha256"
[ "$(cat "$H/src/SOURCE_COMMIT")" = "$COMMIT" ] || refuse "the staged source is not $COMMIT"
# tests[0]: each unit-test log is written after this build and ends in a complete summary, every expected test
# passed and none failed (24: slot_born:: and triplet_head::tests; 10: extract::live_tests and the opening trace).
unit_tests_passed(){ # log expected-count
  [ "$1" -nt "$H/bin/built.sha256" ] && grep -q "^test result: ok\. $2 passed; 0 failed" "$1"
}
unit_tests_passed "$X/work/h126-build/final-relations-tests.log" 24 && unit_tests_passed "$X/work/h126-build/final-root-tests.log" 10 \
  || refuse "tests[0] has not passed on this build"
[ "$(tail -1 "$R/binaries.sha256")" = "source $OLD_COMMIT" ] || refuse "the run's pin is not $OLD_COMMIT"

start_driver(){
  rm -f "$R/STOP"
  systemctl --user reset-failed "$UNIT" 2>/dev/null
  if systemctl --user start "$UNIT"; then log "driver started on $(tail -1 "$R/binaries.sha256")"; else log "DRIVER START FAILED"; fi
}
RUN=$H/runs/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$H/runs" && mkdir "$RUN" || refuse "cannot create the new result directory $RUN"
touch "$R/STOP" || refuse "cannot write STOP"
trap start_driver EXIT
log "STOP written; waiting for the driver to end its current update or document"
while systemctl --user is-active -q "$UNIT"; do sleep 10; done
log "driver stopped; run/latest next_step $(jq .next_step "$R/run/latest/resume.json")"

# One test's verdict: only from the result its script wrote into this run's new directory, after exiting 0.
verdict_of(){ # tier script
  local out="$RUN/tier$1" rc=0
  OUT="$out" bash "$T/$2" > "$RUN/tier$1.log" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then echo "MISSING (script exit $rc)"; return; fi
  jq -er .verdict "$out/result.json" 2>/dev/null || echo "MISSING (no result)"
}
log "results of this run in $RUN"

VERDICT=$(verdict_of 2 tier2_fixed_check.sh)
log "tests[1] verdict $VERDICT"
[ "$VERDICT" = SURVIVES ] || { log "not deployed: tests[1] $VERDICT"; exit 0; }

VERDICT=$(verdict_of 3 tier3_train_probe.sh)
log "tests[2] verdict $VERDICT"
[ "$VERDICT" = SURVIVES ] || { log "not deployed: tests[2] $VERDICT"; exit 0; }

# Pin the H126 build; the earlier pin stays beside it under its commit's name.
pin(){
  cp -a --reflink=auto "$R/src/rust/target" "$H/src/rust/target" \
    && mv "$R/src" "$R/src-$OLD" && mv "$R/bin" "$R/bin-$OLD" && mv "$R/binaries.sha256" "$R/binaries-$OLD.sha256" \
    && mv "$H/src" "$R/src" && mkdir "$R/bin" && cp -a "$H/bin/prod_train" "$H/bin/eval_modes" "$H/bin/library-tests" "$R/bin/" \
    && (cd "$R/bin" && sha256sum prod_train eval_modes library-tests) > "$R/binaries.sha256" && echo "source $COMMIT" >> "$R/binaries.sha256" \
    && cmp -s "$R/binaries.sha256" "$H/bin/built.sha256"
}
if ! pin; then
  log "PIN FAILED; restoring the earlier pin"
  if [ -d "$R/src-$OLD" ]; then [ -e "$R/src" ] && mv "$R/src" "$R/src.failed-h126"; mv "$R/src-$OLD" "$R/src"; fi
  if [ -d "$R/bin-$OLD" ]; then [ -e "$R/bin" ] && mv "$R/bin" "$R/bin.failed-h126"; mv "$R/bin-$OLD" "$R/bin"; fi
  [ -f "$R/binaries-$OLD.sha256" ] && mv -f "$R/binaries-$OLD.sha256" "$R/binaries.sha256"
  exit 0
fi
STEP=$(jq .next_step "$R/run/latest/resume.json")
echo "$(date -u +%FT%TZ) deployed $COMMIT at $STEP (H126, opening rule only: no conversion, no policy identity change); previous pin kept as src-$OLD, bin-$OLD, binaries-$OLD.sha256" >> "$R/status"
log "deployed $COMMIT at $STEP"
