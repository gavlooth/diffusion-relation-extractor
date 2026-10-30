# Triplet token/slot packing GPU window — six saved optimizer updates

**Future, separately authorized GPU work only.** No GPU/check/build/live-service command was run while preparing this plan. Use the coordinated source/options revision and its ordinary production training path. This is a throughput/packing experiment, not a profile-only substitute for optimizer updates.

## Hard stop and success criteria

The whole **stop-v10 → v10-active** interval is at most **30 minutes**. GPU work (admissions, import, training and cleanup of triplet units) stops by minute 24; reserve the final six minutes for guarded restart. Success requires **six completed and saved native optimizer updates**, validated against imported `latest/resume.json`, manifest/checksums and optimizer clock. If fewer than six are saved by minute 24, report failure with exact count/reason. Never shrink the target, widen budgets, or extend GPU ownership.

`steps:10000`, `warmup_steps:212`, and base LR 0.0002 are deliberate. `train_indefinitely:true` plus the hard observer bounds this sample; a nominal four-step schedule would alter the optimizer warmup. Six saved updates means one priming plus five post-priming updates; no quality claim follows from this short throughput measurement.

## Prior measured rates and limits

The real `train-rate-20261030` window (candidate source `bbf0e799`) completed four
saved updates. Full evidence is `local://gpu-window-train-rate-20261030.md`;
extracted analysis is `local://triplet-packing-analysis.json`.

| Update | Kind | Actual docs | Valid tokens | Executed queries | Microbatches | Unsynchronized seconds/update | Process-lifetime committed/reserved peak bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Priming | 15 | 8128 | 7168 | 2 | 209.429 | 15,871,384,576 / same |
| 2 | Post-priming | 29 | 8170 | 7424 | 4 | 143.778 | 15,871,384,576 / same |
| 3 | Post-priming | 29 | 8105 | 7424 | 4 | 252.494 | 15,871,384,576 / same |
| 4 | Post-priming | 188 | 8188 | 48128 | 24 | 600.552 | 15,871,384,576 / same |

`batch_documents:128` is a loader/draw bound, not a guarantee that 128 examples
are the actual logical batch. `batch_tokens:8192` is the logical valid-token cap.
The old 188-document update **already filled** that token budget, required 24
physical microbatches and took 600.552 s. Never call it a 128-document update or
assume token-budgeted packing gives 128 actual docs. Update timing is host wall
through optimizer/parameter synchronization and loader snapshot, unsynchronized;
it excludes checkpoint/validation. The allocator maximum is a process-lifetime
high-water sampled after updates, not per-step peak.

Previous `profile_phase_sync:false` timings are host wall/enqueue plus encountered
readbacks, not isolated GPU kernel times. Nested phase totals overlap. For the
188-doc update: round 1 105.013 s total, rounds 2–10 480.863 s; matching totals for
updates 1–4 were 38.795, 10.458, 89.752, 22.003 s (58.6%, 25.9%, 74.1%, 21.0% of
round one). Individual event-message observations 16.551, 15.596, 14.834, 14.066,
10.511 and 5.627 s all occurred in first-round matching; those had zero wrapped
readbacks. These raw values describe this workload and host-time attribution, not
kernel latency or portable phase cost.

Packing may reduce repeated microbatch/round/matching setup and fixed launch/graph
overhead. It does not eliminate query work or prove proportional speedup. Six
updates within 24 minutes is **not guaranteed** by any earlier result: the slowest
previous update alone took 10 minutes. The new run is the measurement; do not claim
success or a speedup from fewer microbatches alone.

## Approved candidate budgets and memory caveat

Use [`scripts/triplet-packing-options.json`](../../scripts/triplet-packing-options.json):

- `row_tokens=512`, `row_slots=2048`;
- `max_padded_tokens=4096` (physical padded B×T budget);
- `max_padded_slots=8192` (physical padded B×Q budget);
- `batch_documents=128`, logical `batch_tokens=8192`, `accumulation=1`;
- no `max_documents_per_microbatch` normal-path field/cap.

The measured B8/T768/Q512 rectangle is 3,145,728. The new simple B×T×Q
rectangle is bounded by 4096×2048=8,388,608 (8/3 reference). Scaling the measured
15,871,384,576-byte lifetime peak by 8/3 gives 42,323,692,203 B; adding the
27,000,000,000-byte reserve gives 69,323,692,203 B versus the ordinary
80,000,000,000-byte CUDA limit. A representative four-row T512/Q2048 area is
4,194,304 (4/3 reference), yielding an illustrative scaled CUDA amount of 21.162
GB plus reserve 27 GB = 48.162 GB. These are **static workload-conditioned
proxies only, not measured peaks, universal upper bounds, or fit guarantees**.

The rectangle scaling omits data-dependent byte class width
`C=next_power_of_two(max raw byte-token width+1)`, matching groups `G`, alternate
rows `A`, pair density, same-entity/duplicate pair work, aliases, full `[A,K]`
scores and retained tiled MLP/AD ancestry. Such work may grow faster than B×T×Q.
Do not cap/truncate inventories or infer missing `C/G/A`. Record these values and
`round.same_entity` / `round.duplicate` timings only where existing output emits
them; otherwise say unavailable. The production 80 GB cap, 27 GB reserve, and
failure-only recovery/splitting remain authoritative. Preserve any refusal/OOM
journal. Do not widen budgets in this experiment.

## CPU preflight and correctness admissions

Stage the final source revision, build release/import/train and required GPU test
binaries outside the lease with the shared `target-fused` directory; run requested
CPU regressions before the stop. Retain exact revision, checksums and logs; do not
claim commands were run unless observed.

For this retry, run **byte and categorical exact admissions first, unconditionally**;
inspect both actual named passes before the separate shared-root gate. Inspect
that actual pass too. Only after all three gates pass may import/profile/training
begin. A failure aborts larger work; no stale result substitutes for a current
revision's run.

Exact CPU-side staging/build preflight (outside the stopped-service window):
```sh
set -o pipefail
jj log -r @ --no-graph >/tmp/packing-source-revision.txt
rsync -a --delete --exclude target --exclude .jj --exclude .git \
  ~/.cache/dre-triplet-head/ \
  dgx-christos:/home/christos/dre-scratch/dre-triplet-head/
ssh dgx-christos '
  set -e
  cd /home/christos/dre-scratch/dre-triplet-head
  export CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused
  /home/christos/.cargo/bin/cargo build --release --locked --features cuda \
    -p diffusion-relation-extractor --bin import_triplet --bin prod_train
  /home/christos/.cargo/bin/cargo test --features cuda -p dre-relations --lib --no-run
  sha256sum "$CARGO_TARGET_DIR/release/import_triplet" \
    "$CARGO_TARGET_DIR/release/prod_train"
' 2>&1 | tee /home/christos/dre-scratch/target-fused/packing-build-20261030.log
scp /tmp/packing-source-revision.txt \
  dgx-christos:/home/christos/dre-scratch/target-fused/packing-source-revision.txt
```

Record `jj log -r @ --no-graph` on the source workstation. Capture release checksums
in `/home/christos/dre-scratch/target-fused/packing-build-20261030.log`; copy that
file and source revision into the fresh W after setup. Never substitute an old
binary without revision/checksum comparison.

### CUDA admission sequence

Run these exact tests only after the preceding exclusivity block proves the GPU
free. They are serialized 60-second transient units: byte first, inspect its
named result, categorical second, inspect its named result, then shared-root
separately. Do not run import until every gate passes. On any failure/time limit,
skip all remaining GPU work and restart v10; no gate retry loop.

The commands below reuse `run_unit` from the exclusive-window block. All blocks
are run in order in the **same interactive Bash** so `W`, `UNITS`, deadline and
functions remain set. Execute the gate commands only after stop/exclusivity proof.

## Exclusive window and import

Fresh root: `/home/christos/dre-scratch/triplet-runs/packing-20261030/`. Preserve
all profile/warm/rank-fix/train-rate evidence. If this fresh root exists, stop and
obtain a different recorded root; never overwrite it.

Record current v10 `latest/resume.json.next_step` and installed guard pin dynamically
before stopping. Start 30-minute wall clock **before** requesting stop. GPU admission
requires stop completion; service inactive (or failed only with MainPID 0 plus
verified no workers); `pgrep` no `prod_train`; and a successful empty
`nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`. If failed
with no owners, reset-failed and then confirm inactive. Active/deactivating state,
any process, or failed inventory refuses all GPU work. A successful stop command
alone is not proof of exclusive ownership.

```sh
export W=/home/christos/dre-scratch/triplet-runs/packing-20261030
set -euo pipefail
export BIN=/home/christos/dre-scratch/target-fused/release
export WORK=/home/christos/dre-scratch/dre-triplet-head
export BUN=/home/christos/.bun/bin/bun
export LIVE=dre-v10-kron-hola-9450-fbfa23d0.service
export V10=/home/christos/dre-scratch/burn0221-run/runs/exp/v10-kron-hola-9450-20261028
export LIVE_UNIT=/home/christos/.config/systemd/user/dre-v10-kron-hola-9450-fbfa23d0.service
export D=/home/christos/.cache/dre-v10-transition/87b8572332016711eadf193b998a131c68a359db/launch-preparation
export STARTED_AT=$(date +%s)
export WORK_DEADLINE=$((STARTED_AT+1440)) # minute 24, six minutes for restart
UNITS=()
test ! -e "$W" && mkdir -p "$W"
cp /home/christos/dre-scratch/target-fused/packing-build-20261030.log "$W/source-build.txt"
cp /home/christos/dre-scratch/target-fused/packing-source-revision.txt "$W/source-revision.txt"

# Capture dynamic live step and installed guard pin BEFORE stopping v10.
"$BUN" -e '
  const live=process.argv[1],unit=process.argv[2],out=process.argv[3];
  const r=await Bun.file(live+"/latest/resume.json").json();
  const text=await Bun.file(unit).text(),m=text.match(/guard-native-v10-(\d+)-continue\.mjs/);
  if(!Number.isInteger(r.next_step)||!m)throw Error("cannot read live step/installed pin");
  await Bun.write(out+"/v10-before.json",JSON.stringify({next_step:r.next_step,pin:Number(m[1]),at:new Date().toISOString()},null,2)+"\n");
' "$V10" "$LIVE_UNIT" "$W"
systemctl --user stop "$LIVE"
systemctl --user show "$LIVE" -p ActiveState -p SubState -p MainPID

# A successful stop command does not prove ownership was released.
pgrep -a -x prod_train || test "$?" -eq 1
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
if test "$(systemctl --user show "$LIVE" -p ActiveState --value)" = failed; then
  test "$(systemctl --user show "$LIVE" -p MainPID --value)" = 0 &&
    ! pgrep -a -x prod_train &&
    test -z "$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)" &&
    systemctl --user reset-failed "$LIVE"
fi
test "$(systemctl --user is-active "$LIVE")" = inactive &&
  test "$(systemctl --user show "$LIVE" -p MainPID --value)" = 0 &&
  ! pgrep -a -x prod_train &&
test -z "$(systemctl --user list-units 'dre-triplet*' --state=active --no-legend --plain)"
```

If any stop/process/GPU-state command fails, refuse to launch GPU work and use the
cleanup/restart section. Do not normalize failed service state until MainPID is
zero and both process inventories are proven empty.

All workloads are serialized as transient user units with `KillMode=control-group`,
append-only logs, bounded `RuntimeMaxSec`, and `TimeoutStopSec`; never run two GPU
jobs concurrently. Use `BURN_DEVICE=cuda`, `RUST_BACKTRACE=1`, CUDA memory cap
80,000,000,000 B and reserve 27,000,000,000 B, validation workers 1, 8 GiB CUDA
cache, required `CUDA_CACHE_PATH`, fresh per-run `CUBECL_PTX_FAILURE_DIR`,
`DRE_CUDA_BUDGET_DIAGNOSTICS=1`, and
`DRE_CUDA_ALLOCATION_LOG_MIN_BYTES=67108864` for importer/trainer.

Define this common transient launcher after exclusivity is proved:

```sh
run_unit() {
  local label=$1 seconds=$2 wait_mode=$3
  shift 3
  test $(( $(date +%s) + seconds + 10 )) -lt "$WORK_DEADLINE" || return 1
  local unit="dre-triplet-packing-20261030-$label"
  UNITS+=("$unit.service")
  local wait_args=()
  test "$wait_mode" != wait || wait_args=(--wait)
  systemd-run --user "${wait_args[@]}" --unit="$unit" \
    --working-directory="$WORK" \
    -p "RuntimeMaxSec=${seconds}s" -p TimeoutStopSec=10s \
    -p KillMode=control-group -p KillSignal=SIGINT \
    -p "StandardOutput=append:$W/$label.log" \
    -p "StandardError=append:$W/$label.log" \
    --setenv=BURN_DEVICE=cuda --setenv=RUST_BACKTRACE=1 \
    --setenv=DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000 \
    --setenv=DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000 \
    --setenv=DRE_CUDA_BUDGET_DIAGNOSTICS=1 \
    --setenv=DRE_CUDA_ALLOCATION_LOG_MIN_BYTES=67108864 \
    --setenv=DRE_VALIDATION_DOCUMENT_WORKERS=1 \
    --setenv=CUDA_CACHE_MAXSIZE=8589934592 \
    --setenv=CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused \
    --setenv=CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5 \
    "$@"
}
```
```sh
check_one_test_pass() {
  "$BUN" -e '
    const [path,test]=process.argv.slice(1),text=await Bun.file(path).text();
    const lines=text.split("\n").filter(l=>l.startsWith("test "+test)||l.startsWith("test result:"));
    console.log(lines.join("\n"));
    if(!text.includes("test "+test+" ... ok")||
       !lines.some(l=>/^test result: ok\. 1 passed; 0 failed;/.test(l)))
      throw Error("required named one-test pass was not observed");
  ' "$1" "$2"
}
run_gate() {
  local label=$1 test=$2
  run_unit "$label" 60 wait /usr/bin/env DRE_TEST_GPU=1 \
    /home/christos/.cargo/bin/cargo test --features cuda -p dre-relations --lib \
    "$test" -- --ignored --exact --nocapture
  check_one_test_pass "$W/$label.log" "$test"
}
run_gate byte-gate \
  triplet_head::tests::fused_positive_byte_marginals_match_tiled_reference_gpu
# Inspect the completed named pass above before running the categorical gate.
run_gate cdf-gate \
  circuit_sample::tests::circuit_categorical_scan_matches_tensor_prefix_bits_gpu
# Inspect this named pass before the separate third gate.
run_gate shared-root-gate \
  joint_circuit::tests::shared_root_tests::shared_root_fp64_oracle_gpu
```

Run an explicit fresh import from the immutable source, then record import clock
and starting bundle manifest before launching training:

```sh
run_unit import 90 wait "$BIN/import_triplet" \
  --source /home/christos/.cache/dre-triplet-diffusion/checkpoint \
  --config "$W/options.json"
"$BUN" -e '
  const out=process.argv[1],w=process.argv[2];
  const resume=await Bun.file(out+"/latest/resume.json").json();

  const manifest=await Bun.file(out+"/latest/manifest.json").json();
  if(resume.next_step!==manifest.optimizer_steps)throw Error("import clocks differ");
  await Bun.write(w+"/training-start.json",JSON.stringify({
    output:out,start_step:resume.next_step,source_checkpoint_step:9646,
    total_steps:resume.total_steps,manifest_optimizer_steps:manifest.optimizer_steps,
    at:new Date().toISOString()
  },null,2)+"\n");
' "$W/train" "$W"
```

Start ordinary real optimizer training (not `--profile-microbatch`). Runtime cap
ends at minute 24 minus ten seconds; it cannot overrun the six-minute restart
reserve. `--wait` is intentionally omitted so the saved-checkpoint observer runs
while the transient user unit is active.

```sh
export TRAIN_CAP=$((WORK_DEADLINE - $(date +%s) - 30))
test "$TRAIN_CAP" -ge 60
run_unit training "$TRAIN_CAP" async "$BIN/prod_train" --config "$W/options.json"
export TRAIN_UNIT=dre-triplet-packing-20261030-training.service
```


Create and run this Bun observer immediately after the training unit starts. It
ignores only an unterminated metrics tail; malformed complete JSON, checksum
mismatch, or an inconsistent saved clock is fatal. It stops training when six
updates are proven saved or at the hard minute-24 deadline.

```sh
cat >"$W/observe.mjs" <<'BUN'
const [root, unit, startText, deadlineText] = process.argv.slice(2);
const start = Number(startText), deadline = (Number(deadlineText)-20) * 1000;
const metricsPath = `${root}/metrics.jsonl`, latest = `${root}/latest`;
async function run(args) {
  const p = Bun.spawn(args, {stdout:"pipe", stderr:"pipe"});
  const [stdout, stderr, code] = await Promise.all([
    new Response(p.stdout).text(), new Response(p.stderr).text(), p.exited
  ]);
  return {stdout, stderr, code};
}
async function state() {
  const r=await run(["systemctl","--user","show",unit,"-p","ActiveState","-p","SubState","-p","MainPID","-p","ExecMainStatus"]);
  if(r.code!==0) throw Error(`systemctl show failed: ${r.stderr}`);
  return Object.fromEntries(r.stdout.trim().split("\n").map(s=>{const i=s.indexOf("=");return [s.slice(0,i),s.slice(i+1)];}));
}
async function records(path) {
  const f=Bun.file(path);
  if(!(await f.exists())) return [];
  const text=await f.text(), end=text.lastIndexOf("\n");
  if(end<0) return [];
  return text.slice(0,end).split("\n").filter(Boolean).map(line=>JSON.parse(line));
}
let lastVerifiedStep=null;
async function verifiedLatest(){
  const resume=await Bun.file(`${latest}/resume.json`).json();
  if(resume.next_step!==lastVerifiedStep){
    const manifest=await Bun.file(`${latest}/manifest.json`).json();
    if(manifest.optimizer_steps!==resume.next_step) throw Error("manifest/resume optimizer clock mismatch");
    for(const item of manifest.files){
      const path=`${latest}/${item.file}`,bytes=await Bun.file(path).arrayBuffer();
      const actual=new Bun.CryptoHasher("sha256").update(new Uint8Array(bytes)).digest("hex");
      if(actual!==item.sha256) throw Error(`latest checksum mismatch: ${item.file}`);
    }
    lastVerifiedStep=resume.next_step;
  }
  return resume;
}
async function stop(signal) {
  const before=await state();
  if(["inactive","failed"].includes(before.ActiveState)) return before;
  const sent=await run(["systemctl","--user","kill","--kill-whom=main","--signal="+signal,unit]);
  if(sent.code!==0) throw Error(`cannot signal training: ${sent.stderr}`);
  for(let i=0;i<40;i++){
    const s=await state();
    if(["inactive","failed"].includes(s.ActiveState)) return s;
    await Bun.sleep(250);
  }
  const stopped=await run(["systemctl","--user","stop",unit]);
  if(stopped.code!==0) throw Error(`systemd stop failed: ${stopped.stderr}`);
  return await state();
}
let outcome="running";
while(true){
  const rows=await records(metricsPath);
  const stepRows=rows.filter(r=>r.kind==="step"&&r.step>start);
  for(const row of stepRows){
    if(row.optimizer_step!==true||!Number.isFinite(row.loss)||!Number.isFinite(row.gradient_norm)||
       !Number.isFinite(row.seconds)||!Number.isFinite(row.learning_rate))
      throw Error(`invalid optimizer metric at step ${row.step}`);
  }
  const saved=await verifiedLatest();
  const savedStep=saved.next_step;
  if(savedStep<start) throw Error("native clock moved behind imported start");
  const completed=stepRows.filter(r=>r.step<=savedStep);
  if(savedStep-start>completed.length) throw Error("native saved clock has no matching finite step rows");
  if(savedStep-start>=6){outcome="six-updates-saved";break;}
  if(Date.now()>=deadline){outcome="minute-24-deadline";break;}
  const s=await state();
  if(["inactive","failed"].includes(s.ActiveState)){outcome="training-unit-ended-before-six";break;}
  await Bun.write(`${root}/observer.json`,JSON.stringify({
    at:new Date().toISOString(),start_step:start,saved_next_step:savedStep,
    saved_updates:savedStep-start,steps:completed,state:s
  },null,2)+"\n");
  await Bun.sleep(500);
}
const finalState=await stop("SIGINT");
const rows=await records(metricsPath), finalResume=await verifiedLatest();
const steps=rows.filter(r=>r.kind==="step"&&r.step>start&&r.step<=finalResume.next_step);
const result={at:new Date().toISOString(),outcome,start_step:start,saved_next_step:finalResume.next_step,
  saved_updates:finalResume.next_step-start,steps,final_state:finalState};
await Bun.write(`${root}/observer.json`,JSON.stringify(result,null,2)+"\n");
console.log(JSON.stringify(result,null,2));
BUN

export START_STEP=$("$BUN" -e 'console.log((await Bun.file(process.argv[1]).json()).start_step)' "$W/training-start.json")
"$BUN" "$W/observe.mjs" "$W/train" "$TRAIN_UNIT" "$START_STEP" "$WORK_DEADLINE"
```

If the unit ended, observer throws, or saved count is below six, preserve its
output as failed/partial evidence and continue immediately to triplet cleanup and
the guarded restart. Never rerun training or lower the target.

### Exact workload and phase evidence

After stop, collect:

```sh
"$BUN" -e '
  const [root,w]=process.argv.slice(1),m=await Bun.file(root+"/metrics.jsonl").text();
  const end=m.lastIndexOf("\n"),rows=end<0?[]:m.slice(0,end).split("\n").filter(Boolean).map(JSON.parse);
  const phasePath=rows.find(r=>r.kind==="start")?.phase_file;
  if(!phasePath)throw Error("start metrics do not identify phase log");
  const p=await Bun.file(phasePath).text(),pe=p.lastIndexOf("\n");
  const phases=pe<0?[]:p.slice(0,pe).split("\n").filter(Boolean).map(JSON.parse);
  const steps=rows.filter(r=>r.kind==="step"),physical=phases.filter(r=>r.kind==="microbatch_objective_complete");
  const matching=phases.filter(r=>r.kind==="phase_counts"&&r.phase==="round.matching_workload");
  const matching_counts=matching.map(r=>({step:r.step,microbatch:r.microbatch,round:r.round,
    counts:Object.fromEntries(r.counts||[])}));
  const roundValues=phases.filter(r=>r.kind==="phase_values"&&r.phase==="round_metrics");
  const phase_counts={};
  for(const event of phases.filter(r=>r.kind==="phase_begin"||r.kind==="phase_end")){
    const key=`${event.phase}:${event.kind}`;phase_counts[key]=(phase_counts[key]||0)+1;
  }
  await Bun.write(w+"/workload-summary.json",JSON.stringify({
    start:rows.find(r=>r.kind==="start"),steps,physical_microbatches:physical,
    matching_workload:matching_counts,phase_counts,round_metric_events:roundValues,
    phase_file:phasePath
  },null,2)+"\n");
' "$W/train" "$W"
```

Report every step's configured budgets, valid docs/tokens, executed query rows,
physical microbatch count and each microbatch event's `logical_documents`, `tokens`,
`slots`, `byte_classes`, and `shape` (B/T/Q where emitted). The start `options`
record contains configured budgets; step `rounds` and `round_metrics` phase values
provide per-round executed query rows, feedback strengths/levels and gates.
The existing `round.matching_workload` `phase_counts` event records exact
`documents`, `targets`, `groups`, `alternatives`, `byte_aliases`,
`canonicalizations_before`, and `canonicalizations_after` per matching round.
Preserve those event counts and values; do not invent another alias counter.
`round.metrics_readback` phase-values provide `executed_query_rows`,
`feedback_strengths`, `feedback_levels` and feedback gates. Include
`round.matching`, `circuit.event_messages`, `circuit.event_partition`,
`circuit.prepare`, `round.same_entity`, `round.duplicate_detector` and any
`round.duplicate` phase begin/end counts, wall times, readback calls and time where
emitted. Nested phases overlap; unsynchronized wall/enqueue timings are not
isolated kernel time. Do not infer C/G/A or pair density from B/T/Q.

The current candidate adds the coordinated signed-strength model revision
`e20e603e` (`6*softsign(z-1)+3*SiLU(z)`, exact-zero initialized strength), fresh
imports with 38 new model tensors, alongside physical packing changes. Its training
options remove the retired contextual-feedback switch. The prior
`train-rate-20261030` rate run used a different model/import set; this is **not a
matched packing-only comparison**. Report a combined candidate-throughput
observation, not a causal packing-only rate or memory effect.
## Cleanup and exact dynamic v10 restart (complete by minute 30)

At/before minute 24, stop all units recorded in `UNITS`, then prove every launched
triplet process and GPU owner is gone. Failed unit records may remain; do not run
v10 guard/start while any triplet unit is active/deactivating or process remains.

```sh
for unit in "${UNITS[@]}"; do systemctl --user stop "$unit"; done
test -z "$(systemctl --user list-units 'dre-triplet*' --state=active --no-legend --plain)"
systemctl --user list-units 'dre-triplet*' --all --no-pager
pgrep -a -x prod_train || test "$?" -eq 1
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
test -z "$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
test -z "$(systemctl --user list-units 'dre-triplet*' --state=active --no-legend --plain)"

export PIN=$("$BUN" -e 'console.log((await Bun.file(process.argv[1]).json()).pin)' "$W/v10-before.json")
export S=$("$BUN" -e 'console.log((await Bun.file(process.argv[1]+"/latest/resume.json").json()).next_step)' "$V10")
if test "$S" -gt "$PIN"; then
  "$BUN" /home/christos/dre-scratch/prepare-v10-resume.mjs "$PIN" \
    | tee "$W/v10-prepare.json"
  systemctl --user daemon-reload
elif test "$S" -eq "$PIN"; then
  printf 'No checkpoint advance: reuse installed pinned artifacts for step %s\n' "$S" \
    | tee "$W/v10-prepare.json"
else
  printf 'GUARDED RECOVERY REQUIRED: latest step %s is below installed pin %s\n' "$S" "$PIN" \
    | tee "$W/v10-prepare.json"
  exit 1
fi

cd /home/christos/dre-scratch/burn0221-run
"$BUN" "$D/guard-native-v10-$S-continue.mjs" \
  "$D/launch-config-native-resume-$S.json" \
  >"$W/v10-guard.json"
"$BUN" -e '
  const g=await Bun.file(process.argv[1]).json();
  if(g.passed!==true)throw Error("guard refused restart");
  console.log(JSON.stringify(g));
' "$W/v10-guard.json"
systemctl --user start --no-block "$LIVE"
```

If prepare refuses, guard does not print `passed:true`, GPU ownership is not
exclusive, or the `S<pin` recovery branch is reached, do not bypass or edit
guard logic/checkpoint/live output. Report the exact state/artifact paths to the
coordinator. If `S==PIN`, preparation is skipped because it requires a strictly
advanced checkpoint; the existing step-pinned guard/unit are reused unchanged.

Observe `active` and a new checkpoint within the same 30-minute deadline:

```sh
"$BUN" -e '
  const [live,unit,root,startText,deadlineText]=process.argv.slice(1);
  const S=Number(startText),deadline=Number(deadlineText)*1000;
  const started=Number(process.env.STARTED_AT)*1000;
  async function run(args){
    const p=Bun.spawn(args,{stdout:"pipe",stderr:"pipe"});
    const [out,err,code]=await Promise.all([new Response(p.stdout).text(),new Response(p.stderr).text(),p.exited]);
    if(code!==0)throw Error(err);
    return out;
  }
  let checkedStep=null;
  while(Date.now()<deadline){
    const state=await run(["systemctl","--user","show",unit,"-p","ActiveState","-p","SubState","-p","MainPID","-p","ExecMainStatus"]);
    const values=Object.fromEntries(state.trim().split("\n").map(x=>{const i=x.indexOf("=");return[x.slice(0,i),x.slice(i+1)];}));
    const resume=await Bun.file(live+"/latest/resume.json").json();
    const manifest=await Bun.file(live+"/latest/manifest.json").json();
    if(manifest.optimizer_steps!==resume.next_step)throw Error("v10 resume/manifest clock mismatch");
    if(resume.next_step!==checkedStep){
      for(const item of manifest.files){
        const bytes=await Bun.file(live+"/latest/"+item.file).arrayBuffer();
        const actual=new Bun.CryptoHasher("sha256").update(new Uint8Array(bytes)).digest("hex");
        if(actual!==item.sha256)throw Error("v10 manifest checksum mismatch: "+item.file);
      }
      checkedStep=resume.next_step;
    }
    if(values.ActiveState==="active"&&resume.next_step>S){
      const result={state:values,S,first_checkpoint:resume.next_step,
        optimizer_steps:manifest.optimizer_steps,
        stop_to_active_seconds:(Date.now()-started)/1000,at:new Date().toISOString()};
      await Bun.write(root+"/v10-restart.json",JSON.stringify(result,null,2)+"\n");
      console.log(JSON.stringify(result));process.exit(0);
    }
    if(values.ActiveState==="failed"||values.ActiveState==="inactive"){
      await run(["systemctl","--user","stop",unit]);
      throw Error("single guarded restart did not remain active; no retry");
    }
    await Bun.sleep(5000);
  }
  throw Error("30-minute stop-to-active/checkpoint deadline expired; no GPU retry");
' "$V10" "$LIVE" "$W" "$S" "$((STARTED_AT+1800))"
```

If v10 encounters its known fatal replay error, stop once, preserve batch/error
evidence and report; do not loop restart attempts. Report the measured entire
stop-to-active duration, initial/final service state, `S`, first new checkpoint,
gate pass lines, six saved update status, and all output paths.
