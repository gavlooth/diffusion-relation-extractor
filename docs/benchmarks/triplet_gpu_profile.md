# Bounded triplet production-objective profiling

**Historical B1/B2/B4 procedure, not the next retry's launch instructions.**
The original measured profile window is `local://gpu-window-20261030.md`.
The later warm attempt at `66c280f8` failed i64-to-I32 conversion at a
raw-coordinate constructor, not a flattened kernel address. The subsequent index
fix at `7b0f2cc9` passed the byte gate in 6.90 s, but its categorical-CDF gate
panicked in a zero-rank/reshape contract path after 0.62 s. That was not a
numerical mismatch. Shared-root, imports, profiles and triplet training did not
run; zero optimizer updates exist. Full evidence is
`local://gpu-window-warm2-20261030.md`. v10 was restored and saved checkpoint
9748 with installed guard pin 9747; future restarts read both dynamically.

Preserve all prior `profile-20261030/`, `warm-20261030/` and
`warm-index-fix-20261030/` evidence, including `attempt2/`. Use
[the rank-fix warm plan](triplet_warm_gpu_plan.md) and fresh
`warm-rank-fix-20261030` output/unit names next time. Its CPU prerequisites include
native rank-three `[B,Q,0]` / `[B,Q,1]` residual contracts across metadata, backend
and wrapper, plus all three shared CUDA-admission bodies (byte/CDF/shared-root)
executed on actual CPU CubeCL/LLVM Fusion with identical fixtures. Require
executed Custom IR inspection, including guarded sparse/empty CDF paths and
buffer liveness; smaller helper-only or graph-construction tests do not replace
that evidence. Retain I64 raw-coordinate/package-wide index regressions.
No new CUDA pass is claimed.

The next window must run **both byte and categorical admissions first** and
inspect both actual named passes before separately launching shared-root or any
imports/profiles/training. A byte pass alone is insufficient. Do not run the
legacy blocks below as the retry, prelaunch larger work, or rerun failed GPU
tests during CPU preparation. Preserve the hard 20-minute lease: work stops by
minute 14 with six minutes for cleanup and guarded restart.

A stopped `failed` unit may release ownership only when MainPID is 0, no trainer
process remains and a successful GPU compute-process query is empty. The current
plan records those proofs, resets failed state, and verifies inactive before GPU
work; active/deactivating or unknown ownership is never admitted.

## Scope and acceptance

Use the actual frozen step-9646 import and the production objective, including
all ten rounds, matching/loss construction and backward. Measure one physical
microbatch per process at **B1, B2, B4; T768/Q512**. No optimizer step, training
checkpoint, validation, indefinite loop, automatic OOM replay, or synthetic
full-model CPU run belongs in this experiment.

The CLI is:

```sh
prod_train --profile-microbatch 1 --config OPTIONS.json
prod_train --profile-microbatch 2 --config OPTIONS.json
prod_train --profile-microbatch 4 --config OPTIONS.json
```

`--profile-microbatch` accepts 1, 2, 4, 8 or 16 and executes directly, without the
normal production supervisor. This procedure uses B1/B2/B4; the larger-case and
real optimizer experiment is in [the warm GPU plan](triplet_warm_gpu_plan.md).
It reads `OPTIONS.output/latest`; run the explicit
one-time importer first. The helper selects actual prepared documents with
513–768 tokenized tokens **and at least one annotated non-`NO_RELATION` relation**
per document, so every row exercises positive-gold matching and backward rather
than only an empty-target path. It fixes one document per row with padding to
T768/Q512 and reports document identities. The same seeded loader and single
worker make the smaller cases prefixes of the larger eligible fixture, rather
than unrelated batches. Preserve the returned identities and actual layout; reject a report
whose measured shape is not the requested shape. No padding-only or generated
source documents may substitute for eligible prepared data.

Use [`scripts/triplet-profile-options.json`](../../scripts/triplet-profile-options.json).
Its `profile_phase_sync:true` is a diagnostic choice: phase boundaries explicitly
synchronize so elapsed times include GPU completion rather than only lazy graph
submission. Do not compare these timings directly with ordinary asynchronous
training throughput or label them a performance improvement.

A successful case must report all ten rounds and a completed backward with finite
objective/gradient diagnostics. A timeout is a useful **partial profile**, never
successful evidence for the missing rounds, backward, optimizer, or memory peak.
Do not extrapolate an update time by simply multiplying a partial round duration.

## Prepare outside the exclusive window

Do staging and CPU compilation before asking the coordinator to release the GPU.
Use the final profiling revision, not the old `9b9fc36c` binary (which has no
profiling CLI). Record that revision and binary checksum with the eventual data.
The original GPU-window source was `9b9fc36c`; it remains the comparison provenance,
not a claim that new profiling code was exercised there.

```sh
rsync -a --delete --exclude target --exclude .jj --exclude .git \
  ~/.cache/dre-triplet-head/ \
  dgx-christos:/home/christos/dre-scratch/dre-triplet-head/

ssh dgx-christos '
  cd /home/christos/dre-scratch/dre-triplet-head &&
  CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused \
  cargo build --release --locked --features cuda \
    -p diffusion-relation-extractor --bin import_triplet --bin prod_train
'
```

This document does not assert that this build or any check has run. Do not run a
GPU gate, importer, profiler, or CUDA smoke while v10 is active or deactivating.
Confirm `nsys` availability before the window if its optional capture is wanted;
do not install tools while the GPU clock is running.

## Window budget: at most 20 minutes

The authorized operator owns the entire stop/restart operation, including failure
paths. Start the wall clock **before** stopping v10. Reserve the final six minutes
for triplet cleanup, checkpoint-pinned guard preparation and restarting v10.
Stop profiling at minute 14, earlier if a case errors or times out. Never extend
the deadline to finish a round. Observe resumed v10's first checkpoint after GPU
ownership has been handed back; that observation does not justify keeping a
triplet process alive.

| Operation | Hard runtime cap |
|---|---:|
| Fresh immutable import | 90 s |
| B1 physical objective/backward | 180 s |
| B2 physical objective/backward | 180 s |
| B4 physical objective/backward | 180 s |
| Optional separate B1 Nsight capture | 45 s |
| Forced cleanup allowance per unit | 5 s |

Maximum commanded GPU runtime is 630 s without Nsight or 675 s with it, before
small launch/cleanup overhead. These are **timeouts, not predicted runtimes**.
There is no promise that this hardware/model can finish B4 in three minutes.
If B1 cannot complete, retain its last emitted phase and stop the suite; do not
spend the rest of the window starting larger unfinished cases.

### Authorized stop and fresh output

On DGX, record the live checkpoint step with Bun, then stop the live service and
wait for `inactive` and absence of every `prod_train` process. A failed state must
be investigated/cleared by the authorized coordinator; it is not equivalent to an
active lease. If any process remains, do not launch profiling.

```sh
export W=/home/christos/dre-scratch/triplet-runs/profile-20261030
export WORK=/home/christos/dre-scratch/dre-triplet-head
export BIN=/home/christos/dre-scratch/target-fused/release
export BUN=/home/christos/.bun/bin/bun
export LIVE=dre-v10-kron-hola-9450-fbfa23d0.service
export STARTED_AT=$(date +%s)

# Only after explicit exclusive-window authorization:
systemctl --user stop "$LIVE"
systemctl --user show "$LIVE" -p ActiveState -p SubState -p MainPID
test "$(systemctl --user is-active "$LIVE")" = inactive
pgrep -a -x prod_train || test "$?" -eq 1
nvidia-smi

# A pre-existing W is evidence from another attempt: do not overwrite it.
test ! -e "$W" && mkdir -p "$W" &&
  cp "$WORK/scripts/triplet-profile-options.json" "$W/options.json"
```

The service must actually be inactive and process-free before continuing; printing
its state alone is not admission. If `W` exists, abort and return GPU ownership;
choose a new explicitly recorded output root for another authorized attempt.
The immutable source must never be modified or used as an output directory.

### Common transient-unit launcher

Run this shell with the output variables above. Every import/profile process and
its descendants inherit the production memory protection and CUDA cache settings.
`RuntimeMaxSec`, `TimeoutStopSec` and `KillMode` bound the entire unit, including an
optional profiler's child. Record each launched unit for mandatory cleanup.

```sh
UNITS=()
run_profile_unit() {
  local name=$1 cap=$2
  shift 2
  # Leave the last six minutes for cleanup/restart, even after a slow launch.
  test $(( $(date +%s) - STARTED_AT + cap + 5 )) -lt 840 || return 1
  local unit="dre-triplet-profile-20261030-$name"
  UNITS+=("$unit.service")
  systemd-run --user --wait --unit="$unit" \
    --working-directory="$WORK" \
    -p "RuntimeMaxSec=${cap}s" -p TimeoutStopSec=5s \
    -p KillMode=control-group -p KillSignal=SIGINT \
    -p "StandardOutput=append:$W/$name.log" \
    -p "StandardError=append:$W/$name.log" \
    --setenv=BURN_DEVICE=cuda \
    --setenv=RUST_BACKTRACE=1 \
    --setenv=DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000 \
    --setenv=DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000 \
    --setenv=DRE_CUDA_BUDGET_DIAGNOSTICS=1 \
    --setenv=DRE_CUDA_ALLOCATION_LOG_MIN_BYTES=67108864 \
    --setenv=DRE_VALIDATION_DOCUMENT_WORKERS=1 \
    --setenv=CUDA_CACHE_MAXSIZE=8589934592 \
    --setenv=CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5 \
    --setenv="CUBECL_PTX_FAILURE_DIR=$W/ptx-failures-$name" \
    "$@"
}
```
Allocation diagnostics are enabled even when the objective times out before its
final allocator snapshot. Maxima from thresholded allocation log lines are not
complete peak counters. For additional individual host-readback begin/end events,
the operator may add `--setenv=DRE_TIME_PHASES=1` to this same launcher; label that
extra instrumentation in the report rather than silently mixing timing modes.


Run serialized; a failure must branch directly to cleanup/restart, not to a larger
case or a different cap. No tightened-limit test, silent microbatch split, recovery
retry, or alternate seed is part of this profile.

```sh
run_profile_suite() {
  run_profile_unit import 90 "$BIN/import_triplet" \
    --source /home/christos/.cache/dre-triplet-diffusion/checkpoint \
    --config "$W/options.json" &&
  run_profile_unit b1 180 "$BIN/prod_train" \
    --profile-microbatch 1 --config "$W/options.json" &&
  run_profile_unit b2 180 "$BIN/prod_train" \
    --profile-microbatch 2 --config "$W/options.json" &&
  run_profile_unit b4 180 "$BIN/prod_train" \
    --profile-microbatch 4 --config "$W/options.json"
}
run_profile_suite
PROFILE_STATUS=$?
# On nonzero PROFILE_STATUS, skip optional work and perform cleanup/restart.
```

Do not invoke plain `prod_train --config` with this options file: that is the
ordinary training loop and would run last-step validation, not the isolated
physical profile. `steps:1` does not by itself isolate one physical microbatch.

### Optional, separately bounded Nsight capture

Only after all three non-Nsight cases finish successfully and while enough time
remains, capture a separate B1 process. This is a separately labeled instrumented
repeat, not a substitute for the non-Nsight wall-time measurements. Resolve the
actual `nsys` path in preflight rather than assuming it is installed on PATH
inside a systemd unit.

```sh
if test "$PROFILE_STATUS" -eq 0; then
  export NSYS="$(command -v nsys)"
  if test -x "$NSYS"; then
    run_profile_unit b1-nsys 45 "$NSYS" profile \
      --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
      --duration=40 --force-overwrite=false --output="$W/b1-nsys" \
      "$BIN/prod_train" --profile-microbatch 1 --config "$W/options.json"
  fi
fi
```

`--duration=40` bounds capture; the enclosing 45 s transient-unit limit bounds
application lifetime as well. Do not let profiler/application children continue
after the capture. A truncated capture does not prove a completed backward.

### Mandatory cleanup and guarded restart

On success, nonzero exit, interruption, or timeout, stop **every** unit in `UNITS`.
The operator must perform this section even if an earlier shell command failed;
do not rely on `set -e` as a cleanup mechanism.

```sh
for unit in "${UNITS[@]}"; do systemctl --user stop "$unit"; done
systemctl --user list-units 'dre-triplet*' --all --no-pager
pgrep -af prod_train || test "$?" -eq 1
nvidia-smi
```

No triplet process may remain. Failed/nonrunning unit records may remain as
evidence. If any process is still alive or GPU ownership is uncertain, stop it
before running any v10 guard/start command.

Read `S` from live `latest/resume.json` with Bun. `PREVIOUS_STEP` is the step pinned
by the **currently installed** v10 guard/config, not an old handoff constant. The
completed preceding window installed the step-9688 guard, but a later window must
read the actual installed reference. Never edit a guard or manufacture its pass.

```sh
export D=/home/christos/.cache/dre-v10-transition/87b8572332016711eadf193b998a131c68a359db/launch-preparation
export V10=/home/christos/dre-scratch/burn0221-run/runs/exp/v10-kron-hola-9450-20261028
export PREVIOUS_STEP=$($BUN -e '
  const u=await Bun.file("/home/christos/.config/systemd/user/dre-v10-kron-hola-9450-fbfa23d0.service").text();
  const m=u.match(/guard-native-v10-(\d+)-continue\.mjs/);
  if(!m)throw Error("installed guard step missing"); console.log(m[1]);')
export S=$($BUN -e 'console.log((await Bun.file(process.argv[1]+"/latest/resume.json").json()).next_step)' "$V10")

RESTART_ADMITTED=0
if test "$S" -gt "$PREVIOUS_STEP"; then
  "$BUN" /home/christos/dre-scratch/prepare-v10-resume.mjs "$PREVIOUS_STEP" &&
    systemctl --user daemon-reload && RESTART_ADMITTED=1
elif test "$S" -eq "$PREVIOUS_STEP"; then
  # Reuse the existing pinned guard/config and unchanged installed unit.
  RESTART_ADMITTED=1
else
  printf 'Guarded recovery required: latest S=%s is below installed pin=%s\n' \
    "$S" "$PREVIOUS_STEP" >&2
fi
test "$RESTART_ADMITTED" = 1 &&
(
  cd /home/christos/dre-scratch/burn0221-run &&
  "$BUN" "$D/guard-native-v10-$S-continue.mjs" \
    "$D/launch-config-native-resume-$S.json"
) >"$W/v10-guard.json" &&
"$BUN" -e 'const g=await Bun.file(process.argv[1]).json(); if(g.passed!==true)throw Error("guard refused"); console.log(g);' "$W/v10-guard.json" &&
systemctl --user start --no-block "$LIVE" &&
systemctl --user show "$LIVE" -p ActiveState -p SubState -p MainPID
```

If `S` advanced, the helper prepares from the currently installed unit/config,
preserving its binary. If `S` equals the installed pin, skip preparation and
rerun the existing pinned guard/unit unchanged; the helper requires strict
advancement. If `S` is below the pin, refuse automatic preparation/start and report
both values and artifact paths for coordinator-led guarded recovery, with no
checkpoint rollback or file edits. Report any preparation/guard refusal verbatim;
never try guessed previous steps or bypass a guard. Confirm active v10, then
observe a new `kind:"checkpoint"` step beyond `S` in `metrics.jsonl` and matching
`latest/resume.json`. On the known fatal replay error, stop once and report the
failing batch; do not loop service restarts.

## Reporting

Retain the source revision, binary checksum, copied options, immutable transfer
manifest, selected document identities, each unit's exact result and stop reason,
raw phase JSON, final profile JSON, allocator counters, sampled system/process
memory, and optional `.nsys-rep` under `W`.

The standalone helper writes `OPTIONS.output/profile-b{B}-phases.jsonl`, separate
from the imported bundle and ordinary training metrics. Repeats append distinct
`session_id`/PID-tagged sessions; filter by that identity when separating the
optional Nsight repeat from ordinary B1. Preserve `phase_begin`, `phase_end`, and
`phase_values` events, including their step/microbatch/round context,
`wall_seconds`, `synchronized`, `readback_calls`, `readback_seconds`, and cumulative
readback counts. The phase catalog includes:

- `encoder`, `source_prior`;
- `round`, `round.prepare`, `round.denoiser`, `round.matching`, `round.advance`;
- `round.document_loss`, `round.negative_loss`, `round.coverage_loss`,
  `round.tuple_ranking_loss`, `round.evidence_loss`, `round.terminal_losses`;
- `round.metrics_readback`, `round.backward`, `prior.backward`, `encoder.backward`.

Conditional phases need not execute with a frozen encoder; distinguish skipped
work from a phase that was entered but did not finish. The helper deliberately
does **not load the optimizer** (`optimizer_loaded:false`), so its measured
objective/backward allocator peaks are not full Adam training-update peaks and
cannot establish that an optimizer update fits inside the cap.

Completed-round `phase_values` contain the forty production round metrics.
Nested phase durations overlap: do not sum a round total and all its children.
Synchronized wall durations still include host scheduling and compilation, not
only GPU kernel time. Additional head/circuit subphase names must be taken from
the actual emitted events rather than inferred from the aggregate denoiser timer.
An allocator refusal identifies a backing-page request, not necessarily the
exact tensor's byte count. The earlier 8,725,200,896-byte refusal alone cannot
establish a tensor origin. Correlate subsequent allocation diagnostics with the
entered/completed synchronized phases; preserve uncertainty when nested or queued
work prevents unique attribution.


For each B, report encoder/source-prior preparation; each of the ten rounds'
neural/circuit/advance/target/assignment/loss phases; backward; and total physical
objective time wherever the emitted instrumentation separates them. Do not invent
a split finer than the actual timer events. Mark synchronized timings explicitly,
and report compilation/cold-start inclusion rather than silently excluding the
first round. Report measured allocator peak committed/reserved counters separately
from sampled live/current values. Record invalid draws and chosen EMPTY only if
actual counters are emitted; never infer them from the absence of extracted facts.

A partial run reports its last entered/completed phase, elapsed time until the
unit cutoff, and which durations/rounds/backward are unavailable. It does not
satisfy the completed-objective criterion. Always finish the report with triplet
process cleanup, v10 guard result, final active state, first new checkpoint step,
and the measured total GPU-ownership interval.
