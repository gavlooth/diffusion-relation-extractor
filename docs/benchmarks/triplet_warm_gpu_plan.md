# Rank-fix warm triplet window: byte/CDF admissions, B8/B16 and real updates

**Future, separately authorized GPU work only.** This plan and its options were
prepared CPU-side; they are not evidence of a build, a B8/B16 GPU run, a speedup,
or a completed optimizer update. Do not stop or otherwise touch live v10 while
preparing the candidate. The entire future stop-to-restart interval is limited to
20 minutes, with profiling/training cut off at minute 14 and the final six minutes
reserved for cleanup and guarded restart. Missing the update target is a failed
measurement, not permission to extend the lease or report partial work as success.

## Latest failed attempt and rank-contract prerequisites

`local://gpu-window-warm2-20261030.md` records the index-fix attempt at source
`7b0f2cc9a8db05b9c16cd71e43db77ce6d6b137d`. Its byte gate passed in 6.90 s, but
`circuit_sample::tests::circuit_categorical_scan_matches_tensor_prefix_bits_gpu`
then exited 101 after 0.62 s with:

```text
index out of bounds: the len is 1 but the index is 2
```

The historical backtrace identifies `cubecl-zspace` reshape, `Tensor::reshape`,
and `categorical` at `crates/dre-relations/src/circuit_sample.rs:128:54`.
This was a rank/shape-contract runtime panic in the categorical reshape path,
**not a measured numerical mismatch**. The shared-root gate, all imports,
B8/B16 profiles and triplet training were skipped. Zero triplet optimizer updates
were completed or saved. v10 was restored on the same refusal-fix binary and saved
checkpoint 9748; its installed guard pin was 9747. Read both dynamically next time.

The earlier `local://gpu-window-warm-20261030.md` failure at source `66c280f8` was
different: i64 raw-coordinate data inherited I32 tensor creation, not a flattened
kernel-address overflow. Its explicit-I64 correction subsequently passed the byte
gate at `7b0f2cc9`, but that historical pass does not admit the next candidate.
Preserve the old `profile-20261030/`, `warm-20261030/` and
`warm-index-fix-20261030/` trees, including the latter's `attempt2/`.
The next separately authorized attempt uses fresh
`/home/christos/dre-scratch/triplet-runs/warm-rank-fix-20261030/` output/unit names.

The rank-fix candidate keeps native **rank-three `[B,Q,0]` / `[B,Q,1]` residual
views** throughout metadata, backend execution and the public wrapper. It must
not flatten these into rank-one intermediates or permit zero-rank inference.
Require all **three shared CUDA-admission bodies—byte, categorical and shared-root
value/gradient—on actual CPU CubeCL/LLVM Fusion**, reusing the identical fixtures,
not smaller helper-only tests or an unrelated CPU tensor backend.

CPU evidence must include inspection of **executed Custom IR**, covering the CDF
guarded sparse/empty paths and buffer liveness, not merely graph construction.
Retain exact-bit CDF checks, byte tolerances, masks/aliases, >2 GiB raw coordinates,
the explicit-I64 constructor correction and package-wide index-width regressions.
These are correctness prerequisites, not a new CUDA-success or speedup claim.
No failed GPU test is rerun during this CPU-side preparation.

In the next authorized window, run **byte and categorical admissions first**.
They may share a first-phase invocation, but both must finish and their actual
named passing results must be inspected before a separate invocation can launch
the shared-root gate, imports, profiles or training. A byte pass alone is not
admission; never prelaunch larger work while the categorical result is unknown.


## Measured baseline and feasibility

The preceding window report is `local://gpu-window-20261030.md`; DGX evidence is
`/home/christos/dre-scratch/triplet-runs/profile-20261030/`, notably
`profile-summary.json`, `phase-timings.md`, and the session-tagged phase JSONL.
That report records source `01c83d90ff73d2006cf75f7e9fc01f5d89187615`:

| Measurement | Observed value | Limitation |
|---|---:|---|
| B4 T768/Q512 physical profile | 64.0010 s | Cold/startup work included |
| B4 objective/backward | 61.4607 s | No optimizer loaded or stepped |
| B4 peak committed/reserved | 5,456,661,504 B | Objective/backward only, not full Adam memory |
| Separate warm-cache B1 Nsight objective | 13.7540 s | Instrumented repeat; not ordinary training throughput |
| Separate warm-cache B1 full profile | 16.3473 s | Includes bundle/cohort/gradient diagnostics |

No warm B8/B16 throughput, real triplet optimizer-step time, or full-update peak
was measured in that report. Do not linearly scale the B4 memory peak into a claim
that B16 plus optimizer fits.

The production configuration has **two batch caps**: `batch_documents:128` and
`batch_tokens:8192`, with accumulation 1. It does not guarantee 128 actual documents
per optimizer update. Record `logical_documents`, actual valid tokens and physical
microbatch count for every update. If acceptance literally requires 128 actual
documents per update, a token-capped batch with fewer documents **does not satisfy
that criterion**; do not change the 8192-token budget or relabel the measured batch.

For feasibility scenarios only, [INFERENCE] reusing the measured long-cohort B1
cost gives 1760.5 s for 128 **550-token** documents. That hypothetical 70,400-token
batch violates the 8192-token cap and is **not a lower bound for production**.
If an actual capped update contains 128 documents, its average length must be at
most 64 tokens; those short-document shapes can have much cheaper token/query
and byte work than the T768/Q512 positive-gold profile. Three real updates might
therefore fit, but their time must be measured rather than inferred from B1.

Conversely, a hypothetical 550-token-average capped batch corresponds to about
14.9 documents and, if long-cohort per-document cost transferred unchanged, about
204.9 s/objective-update or 614.6 s for three updates; four would take 819.4 s
before optimizer/restart. These are **illustrative estimates, not predictions**.
Production shapes, packing, byte classes, compilation and synchronization differ.
Neither scenario proves feasibility or infeasibility. Actual batch composition
and the first full optimizer update drive admission; no general production time
floor or three-post-priming-update promise follows from the long-document profile.

## Candidate changes and expected gain hypotheses

Record the final source revision and binary checksums before the future window.
The candidate work is intended to address the measured costs without changing the
model objective or replacing production training with a synthetic fixture:

- Fused positive-byte contraction replaces a B4 round's roughly 1664 tile-graph
  constructions with a fixed kernel pipeline. It precomputes the old-style FP32
  `token_mass.exp()` once for reuse rather than recomputing it across 32 byte lanes.
  Expected benefit: less graph launch, temporary materialization and byte-marginal
  overhead; no measured speedup yet.
- Batched tuple-ranking scoring reduces per-document 2D calls to two batched calls
  while preserving document reduction order. Expected benefit: lower launch
  overhead; no measured full-update gain yet.
- Coverage vectorization uses four batched owner-gathers/softmax evaluations
  instead of four source slices per gold target, removing repeated full-source-
  shaped slice VJPs. Scalar/alias sums permit FP32 reassociation at relative
  tolerance 3e-5. The implementation coordinator reports a passing all-parameter
  CPU oracle; that is CPU algebra evidence, not a measured GPU speedup.
- Circuit categorical CDF sampling uses a dedicated scan kernel and exits at the
  first positive CDF crossing; theoretical full-scan addition counts are upper
  bounds, not measured work or speed predictions. Reverse-message backward reuses
  the `dt` column sum. Expected benefit: less sampling and backward reduction work.
  The exact-bit sampling and FP64 value/gradient gates below must pass before
  larger work; no measured end-to-end gain is claimed.

For scale, the old synchronized B4 profile assigned 11.5729 s to byte marginals,
2.9883 s to tuple-ranking loss, and 21.3049 s to round backward out of a 61.4607 s
objective. These are nested-profile observations, not three independent end-to-end
benchmarks. Even eliminating the first two listed costs entirely would give only
about a 1.31× idealized improvement on that cold objective. Real savings will be
smaller or differently distributed, and that bound does not predict warm Adam
throughput. The future measurements, not graph-count arithmetic, decide whether
the target is feasible.

## Experiment and acceptance

1. Fresh immutable step-9646 import; profile exactly one real positive-gold
   physical B8 T768/Q512 objective/backward and one B16 T768/Q512 objective/backward.
2. Select the better admissible physical-document cap using those observations,
   then run **ordinary `prod_train --config`**, with the optimizer loaded and stepped.
   The isolated profile is not a training update and must never be counted as one.
3. Require **four completed finite real optimizer updates: one explicitly labeled
   priming update plus three post-priming warm observations**, actual batch and
   throughput fields, and native checkpoints proving all four saved updates.
   Three total updates provide only two post-priming observations and are a
   **partial, unsuccessful warm benchmark**. Fewer observations permit raw partial
   evidence only, not a warm-throughput or quality conclusion.
4. Always stop triplet ownership and restart v10 within the lease. Confirm active
   state and observe its first new checkpoint; do not keep triplet work running
   while waiting for v10's checkpoint.

The new CLI accepts `--profile-microbatch 1|2|4|8|16 --config FILE`. The profiling
helper forces B/T768/Q512 independently of production packing limits, selects
real 513–768-token documents with at least one non-`NO_RELATION` annotation per row,
and uses deterministic first-B prefixes. Its result states `optimizer_loaded:false`.
Production packing remains unchanged: the chosen 8/16 document cap is a maximum,
not a promise that every physical microbatch has that many rows.

## CPU preflight before authorization

Stage/build the final candidate outside the exclusive GPU interval. No GPU checks
are authorized by this document's preparation. Compile the `dre-relations` library
test binary containing all three ignored gates without running it here; execute
the gates only inside the authorized exclusive window, before larger work.

```sh
rsync -a --delete --exclude target --exclude .jj --exclude .git \
  ~/.cache/dre-triplet-head/ \
  dgx-christos:/home/christos/dre-scratch/dre-triplet-head/
ssh dgx-christos '
  cd /home/christos/dre-scratch/dre-triplet-head &&
  CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused \
  /home/christos/.cargo/bin/cargo build --release --locked --features cuda \
    -p diffusion-relation-extractor --bin import_triplet --bin prod_train &&
  CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused \
  /home/christos/.cargo/bin/cargo test --features cuda -p dre-relations --lib --no-run &&
  sha256sum /home/christos/dre-scratch/target-fused/release/import_triplet \
    /home/christos/dre-scratch/target-fused/release/prod_train
'
```

Keep those build/checksum outputs with the eventual run. Use the unchanged driver
cache below; do not erase it to manufacture a cold run. Each fresh process still
has process-local initialization and possibly unseen kernel shapes. Profile B8
then B16 once each; their first rounds are not interchangeable warm repeats.

## Authorized window commands

Run on DGX in one operator shell. A pre-existing output root is prior evidence:
abort and return GPU ownership rather than overwrite it. Start the wall clock
before stopping v10. The current installed guard step must be read dynamically;
9747 was the last recorded installed pin after the categorical failure, and 9748
was the first observed resumed checkpoint. Read the actual current pin and latest
step; neither historical value is a constant for the next restart.

```sh
export W=/home/christos/dre-scratch/triplet-runs/warm-rank-fix-20261030
export WORK=/home/christos/dre-scratch/dre-triplet-head
export BIN=/home/christos/dre-scratch/target-fused/release
export BUN=/home/christos/.bun/bin/bun
export LIVE=dre-v10-kron-hola-9450-fbfa23d0.service
export STARTED_AT=$(date +%s)
export GPU_DEADLINE=$((STARTED_AT + 840))
UNITS=()

# Explicit authorization must already have been obtained.
systemctl --user stop "$LIVE"
systemctl --user show "$LIVE" -p ActiveState -p SubState -p MainPID
# A stopped failed unit is not automatically active ownership; verify it below.
nvidia-smi
# Do not launch GPU work until stop-exclusivity.json proves process-free ownership.
FRESH_OUTPUT=0
test ! -e "$W" && mkdir -p "$W" &&
  "$BUN" -e '
    const o=await Bun.file(process.argv[1]).json(),w=process.argv[2];
    o.output=w+"/train-b8";
    await Bun.write(w+"/train-b8-options.json",JSON.stringify(o,null,2)+"\n");
  ' "$WORK/scripts/triplet-warm-options.json" "$W" && FRESH_OUTPUT=1

test "$FRESH_OUTPUT" = 1 && "$BUN" -e '
  const p=process.argv[1], w=process.argv[2];
  const o=await Bun.file(p).json();
  Object.assign(o,{profile_phase_sync:true,workers:1});
  await Bun.write(w+"/profile-options.json",JSON.stringify(o,null,2)+"\n");
' "$W/train-b8-options.json" "$W"

test "$FRESH_OUTPUT" = 1 && "$BUN" -e '
  const w=process.argv[1],unit=process.argv[2];
  async function command(args){
    const p=Bun.spawn(args,{stdout:"pipe",stderr:"pipe"});
    const [out,err,code]=await Promise.all([new Response(p.stdout).text(),new Response(p.stderr).text(),p.exited]);
    return {out,err,code};
  }
  async function state(){
    const result=await command(["systemctl","--user","show",unit,"-p","ActiveState","-p","SubState","-p","MainPID","-p","ExecMainStatus"]);
    if(result.code!==0)throw Error("cannot read stopped unit state: "+result.err);
    return Object.fromEntries(result.out.trim().split("\n").map(l=>{const at=l.indexOf("=");return[l.slice(0,at),l.slice(at+1)];}));
  }
  const before=await state();
  const trainers=await command(["pgrep","-a","^prod_train"]);
  const gpu=await command(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"]);
  const admitted=["inactive","failed"].includes(before.ActiveState)&&before.MainPID==="0"&&
    trainers.code===1&&gpu.code===0&&gpu.out.trim()==="";
  const evidence={at:new Date().toISOString(),before,trainers,gpu,admitted};
  await Bun.write(w+"/stop-exclusivity.json",JSON.stringify(evidence,null,2)+"\n");
  if(!admitted)throw Error("GPU ownership not released; do not launch admissions");
  if(before.ActiveState==="failed"){
    evidence.reset=await command(["systemctl","--user","reset-failed",unit]);
    if(evidence.reset.code!==0)throw Error("cannot normalize stopped failed unit");
  }
  evidence.after=await state();
  await Bun.write(w+"/stop-exclusivity.json",JSON.stringify(evidence,null,2)+"\n");
  if(evidence.after.ActiveState!=="inactive"||evidence.after.MainPID!=="0")
    throw Error("stopped ownership normalization did not produce inactive MainPID=0");
' "$W" "$LIVE"
STOP_ADMITTED=$?
```

The template defaults to the fresh rank-fix root. Its derived B8 training options
explicitly bind the output path to this window's `W`; all other training fields
are unchanged. They retain the 128-document/8192-token policy, nominal
10,000-step schedule, seed, packing and configured `workers:6`. The derived
**read-only profile** options set `profile_phase_sync:true` and `workers:1` for
deterministic cohort selection, keeping the same imported output path. This is
legal because `profile_microbatch` does not perform native training continuation
or compare its diagnostic options with `recorded_options`; it does not internally
force the worker count. Never pass this diagnostic copy to ordinary training.
The selected training options are derived from the original B8 training options,
not the profile copy, so native import/training fields (including workers) match.

The previous window exposed a launcher false negative: v10 exited 70 during an
OOM replay while stopping, leaving `failed` with MainPID 0 and no CPU/GPU trainer.
A successful `systemctl stop` or the word `failed` alone is not admission. The
check above accepts only inactive/failed with MainPID 0, a successful empty GPU
compute-process query, and no process whose executable name starts `prod_train`.
Only after those proofs may it reset failed state and confirm inactive. Active,
activating or deactivating ownership, any remaining process, or a failed GPU query
must refuse GPU work and enter the cleanup/restart path.

### Bounded transient launcher

All import, profile and training processes use the production environment below.
The runtime cap applies to the whole cgroup; timeout stops cannot leave a GPU child
behind. `wait` blocks for import/profile; `async` returns after launching training
so the observer can enforce the completion target and admission inequality.

```sh
launch_unit() {
  test "$FRESH_OUTPUT" = 1 || return 1
  test "$STOP_ADMITTED" -eq 0 || return 1
  test "$(systemctl --user is-active "$LIVE")" = inactive || return 1
  if pgrep -a '^prod_train'; then
    printf '%s\n' 'GPU admission refused: a prod_train process remains' >&2
    return 1
  fi
  local label=$1 cap=$2 mode=$3
  shift 3
  test $(( $(date +%s) + cap + 5 )) -lt "$GPU_DEADLINE" || return 1
  local unit="dre-triplet-warm-rank-fix-20261030-$label"
  UNITS+=("$unit.service")
  local wait_args=()
  test "$mode" != wait || wait_args=(--wait)
  systemd-run --user "${wait_args[@]}" --unit="$unit" \
    --working-directory="$WORK" \
    -p "RuntimeMaxSec=${cap}s" -p TimeoutStopSec=5s \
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
    --setenv=CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5 \
    --setenv="CUBECL_PTX_FAILURE_DIR=$W/ptx-failures-$label" \
    "$@"
}
```

First allow at most 60 s **per gate** for three required CUDA admissions: fused
positive-byte contraction, exact-bit categorical CDF sampling, and the shared-root
FP64 value/gradient oracle guarding reverse-message/VJP changes. Then allow 45 s
for the initial B8 import and 120 s per physical profile. If B16 is selected,
budget an additional **90 s** for its fresh final-options import. These are
**hard cutoffs, not estimated completion times**. Candidate gate runtimes are not
yet measured.

The byte gate compares the custom kernel against the retained tiled GPU reference
at classes 32/33/64, with packed/padded/NONE, UTF-8 aliases, center masks and shifted
raw coordinates, at FP32 tolerance 5e-6. Its small H2/K2/B2/Q4/T70 case and the
categorical/gradient oracles are correctness admission, not B8/B16 throughput.

If any gate or profile fails or times out, skip all remaining screening/training
and proceed to cleanup/restart. Do not infer B16 success from B8 or from prior B4
memory. Preserve each exact gate name and `test result` line in `byte-gate.log`,
`cdf-gate.log` and `circuit-gradient-gate.log`; do not page cargo warnings. The gate
time reduces the remaining training budget; it does not move the minute-14 cutoff
or six-minute restart reserve.

### First phase: byte and categorical admissions, then inspect both passes

```sh
INITIAL_GATES_PASSED=0
first_admissions() {
  launch_unit byte-gate 60 wait /usr/bin/env DRE_TEST_GPU=1 \
    CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused \
    /home/christos/.cargo/bin/cargo test --features cuda -p dre-relations --lib \
    triplet_head::tests::fused_positive_byte_marginals_match_tiled_reference_gpu \
    -- --ignored --exact --nocapture &&
  launch_unit cdf-gate 60 wait /usr/bin/env DRE_TEST_GPU=1 \
    CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused \
    /home/christos/.cargo/bin/cargo test --features cuda -p dre-relations --lib \
    circuit_sample::tests::circuit_categorical_scan_matches_tensor_prefix_bits_gpu \
    -- --ignored --exact --nocapture
}
first_admissions
INITIAL_GATE_STATUS=$?
test "$INITIAL_GATE_STATUS" -eq 0 && "$BUN" -e '
  const w=process.argv[1],observed=[];
  for(const [label,name] of [
    ["byte","triplet_head::tests::fused_positive_byte_marginals_match_tiled_reference_gpu"],
    ["cdf","circuit_sample::tests::circuit_categorical_scan_matches_tensor_prefix_bits_gpu"]
  ]){
    const text=await Bun.file(`${w}/${label}-gate.log`).text();
    const lines=text.split("\n").filter(l=>l.startsWith("test "+name)||l.startsWith("test result:"));
    console.log(label+"\n"+lines.join("\n"));
    const summary=lines.find(l=>/^test result: ok\. 1 passed; 0 failed;/.test(l));
    if(!text.includes(name)||!summary)throw Error(label+" has no observed named one-test pass");
    const evidence={test:name,passed:true,exit_code:0,summary,observed_at:new Date().toISOString()};
    await Bun.write(`${w}/${label}-admission.json`,JSON.stringify(evidence,null,2)+"\n");
    observed.push(evidence);
  }
  await Bun.write(w+"/initial-admissions.json",JSON.stringify({passed:true,observed},null,2)+"\n");
' "$W" && INITIAL_GATES_PASSED=1
```

**Stop at this boundary and inspect both emitted passes and `initial-admissions.json`.**
A panic, assertion failure, timeout, zero matching tests or missing pass for
either test is failed admission: skip shared-root/import/profile/training and
proceed to cleanup/restart. Do not retry a failed gate in this window or reuse a
prior window's byte pass. No larger GPU work may precede both observed passes.

### Separate invocation after both observed admission passes

```sh
screen() {
  test "$INITIAL_GATES_PASSED" = 1 || return 1
  launch_unit circuit-gradient-gate 60 wait /usr/bin/env DRE_TEST_GPU=1 \
    CARGO_TARGET_DIR=/home/christos/dre-scratch/target-fused \
    /home/christos/.cargo/bin/cargo test --features cuda -p dre-relations --lib \
    joint_circuit::tests::shared_root_tests::shared_root_fp64_oracle_gpu \
    -- --ignored --exact --nocapture &&
  launch_unit import-b8 45 wait "$BIN/import_triplet" \
    --source /home/christos/.cache/dre-triplet-diffusion/checkpoint \
    --config "$W/train-b8-options.json" &&
  launch_unit profile-b8 120 wait "$BIN/prod_train" \
    --profile-microbatch 8 --config "$W/profile-options.json" &&
  launch_unit profile-b16 120 wait "$BIN/prod_train" \
    --profile-microbatch 16 --config "$W/profile-options.json"
}
screen
SCREEN_STATUS=$?
# On nonzero status: no training launch; mandatory cleanup/restart below.
```

### Select the physical cap from completed profiles

Only if screening succeeded, run this CPU calculation. It uses rounds 3–9 as a
common after-priming screen and reports total cold-inclusive objective time too.
This is not a measured optimizer-update rate: cohorts differ by additional prefix
documents, and compilation or later shape effects can remain. Prefer lower tail
seconds per document among finite cases with measured profile peak below 60 GB;
a tie favors B8. The 60 GB screening threshold leaves an **unproven** 20 GB margin
under the normal 80 GB cap for optimizer/update differences; it cannot guarantee
that the full update fits. Keep the full-training allocator protection enabled.

```sh
test "$SCREEN_STATUS" -eq 0 && "$BUN" -e '
  const w=process.argv[1], cases=[];
  for(const b of [8,16]){
    const rows=(await Bun.file(`${w}/train-b8/profile-b${b}-phases.jsonl`).text())
      .trim().split("\n").map(l=>JSON.parse(l));
    const r=rows.filter(r=>r.kind==="microbatch_profile_complete").at(-1);
    if(!r||r.finite!==true||r.shape.batch!==b||r.shape.tokens!==768||r.shape.queries!==512)
      throw Error(`B${b} did not complete the requested finite profile`);
    const tail=r.round_wall_seconds.slice(2,9);
    if(tail.length!==7||tail.some(v=>!Number.isFinite(v)||v<=0))throw Error("missing round timings");
    const peak=r.cuda_memory?.peak_committed_bytes;
    const score=tail.reduce((a,b)=>a+b,0)/7/b;
    cases.push({batch:b,session_id:r.session_id,tail_seconds_per_document_round:score,
      objective_seconds:r.objective_timing.wall_seconds,peak_committed_bytes:peak,
      eligible:Number.isFinite(peak)&&peak<60000000000});
  }
  const ranked=cases.filter(c=>c.eligible).sort((a,b)=>
    a.tail_seconds_per_document_round-b.tail_seconds_per_document_round||a.batch-b.batch);
  if(!ranked.length)throw Error("no candidate has screening memory headroom");
  const chosen=ranked[0].batch;
  await Bun.write(w+"/selection.json",JSON.stringify({cases,chosen,selection_is_provisional:true},null,2)+"\n");
  const o=await Bun.file(w+"/train-b8-options.json").json();
  o.output=`${w}/train-b${chosen}`;o.max_documents_per_microbatch=chosen;
  await Bun.write(w+"/selected-options.json",JSON.stringify(o,null,2)+"\n");
  console.log(chosen);
' "$W"
SELECTION_STATUS=$?
```

If B8 wins, its untrained import is already compatible with selected options. If
B16 wins, import a **fresh** B16 experiment with the final options and budget its
additional 90 s inside the unchanged lease. Native option equality permits only
the diagnostic `profile_phase_sync` difference; changing the physical cap or
packing policy is not a supported native-resume migration. Do not edit
`resume.json`/`recorded_options`, add a compatibility shim, or pretend the read-only
profiles updated Adam state.

```sh
TRAIN_READY=0
if test "$SELECTION_STATUS" -eq 0; then
  export CHOSEN=$($BUN -e 'console.log((await Bun.file(process.argv[1]+"/selection.json").json()).chosen)' "$W")
  if test "$CHOSEN" = 8; then
    TRAIN_READY=1
  elif test "$CHOSEN" = 16; then
    launch_unit import-b16 90 wait "$BIN/import_triplet" \
      --source /home/christos/.cache/dre-triplet-diffusion/checkpoint \
      --config "$W/selected-options.json" && TRAIN_READY=1
  fi
fi
# Any selection/import error goes directly to cleanup/restart.
```

### Real production training and admission

The training options deliberately use `profile_phase_sync:false` and ordinary
`prod_train --config`, not `--profile-microbatch`. The bounded external observer
stops the run. `train_indefinitely:true` prevents last-step validation from being
silently added to a throughput window; the hard transient-unit cap prevents an
unattended indefinite job. A very large eval interval prevents scheduled native
validation during these few updates. This is a throughput/optimizer/save test,
not a quality evaluation, and `throughput_only` remains false (not a trial run).
The nominal optimizer horizon is **`steps:10000`**, not four. The observer controls
the four measured updates; the options field controls the learning-rate schedule.
`learning_rate_at` clamps warmup to `min(warmup_steps,total_steps)`, so shortening
the horizon to four would silently replace the intended 212-step warmup with a
four-step warmup. Keep the horizon at 10,000, warmup at 212 and base LR at 0.0002.
No training-math change or accelerated schedule is part of this benchmark.

For an actually recorded starting `next_step:0`, the expected first four rates
from that unchanged schedule are as follows; these are **configuration-derived,
not measured GPU values**:

| Completed experiment update | Expected learning rate |
|---|---:|
| 1, priming | 9.433962264e-7 |
| 2 | 1.886792453e-6 |
| 3 | 2.830188679e-6 |
| 4 | 3.773584906e-6 |

Record the loaded `total_steps`, saved optimizer warmup/base LR and every emitted
step's actual `learning_rate`. If the loaded start is not zero, use its actual
clock; source step 9646 is not a reason to skip or reset the new schedule.


Before launch, calculate the remaining interval to minute 14. If fewer than 60 s
remain, do not launch. More importantly, do not describe four updates as feasible
unless the observed screen and prior costs support them. The baseline alone does
not establish this; the first full optimizer update is the decisive admission
measurement. Once priming completes, reserve three more updates plus checkpoint
and cleanup allowance:

`remaining >= (4 - completed_updates) * (observed_update_estimate_seconds + 10) + 30`

Initially use the measured priming-update duration as a provisional estimate.
Once post-priming updates exist, use the maximum observed post-priming duration.
The 10 s/update and 30 s final margins are planning reserves, not measured costs.
If the inequality fails, signal a stop and report the four-update target unmet;
do not downgrade three total updates to success. Later batches may differ, so
satisfying this necessary admission screen is not a completion guarantee.

```sh
test "$TRAIN_READY" = 1 && "$BUN" -e '
  const w=process.argv[1],o=await Bun.file(w+"/selected-options.json").json();
  const checkpoint=o.output+"/latest";
  const r=await Bun.file(checkpoint+"/resume.json").json();
  const config=await Bun.file(checkpoint+"/config.json").json();
  const optimizer=config.train.optimizer;
  if(!Number.isInteger(r.total_steps)||r.total_steps<optimizer.warmup_steps)
    throw Error("loaded nominal horizon truncates optimizer warmup");
  if(!Number.isInteger(r.next_step)||r.next_step<0)throw Error("invalid loaded native clock");
  await Bun.write(w+"/training-start.json",JSON.stringify({
    checkpoint,next_step:r.next_step,total_steps:r.total_steps,rng_seed:r.rng_seed,
    optimizer_schedule:{warmup_steps:optimizer.warmup_steps,learning_rate:optimizer.learning_rate},
    at:new Date().toISOString()
  },null,2)+"\n");
' "$W"
CLOCK_STATUS=$?
TRAIN_LAUNCHED=0
export TRAIN_CAP=$((GPU_DEADLINE - $(date +%s) - 15))
test "$CLOCK_STATUS" -eq 0 && test "$TRAIN_CAP" -ge 60 &&
  launch_unit training "$TRAIN_CAP" async "$BIN/prod_train" \
    --config "$W/selected-options.json" && TRAIN_LAUNCHED=1
export TRAIN_UNIT=dre-triplet-warm-rank-fix-20261030-training.service

test "$TRAIN_LAUNCHED" = 1 && "$BUN" -e '
  const w=process.argv[1],unit=process.argv[2],deadline=Number(process.argv[3])*1000;
  const options=await Bun.file(w+"/selected-options.json").json();
  const start=await Bun.file(w+"/training-start.json").json();
  let reason=null,signaledAt=0;
  async function command(args){const p=Bun.spawn(args,{stdout:"pipe",stderr:"pipe"});
    const [out,err,code]=await Promise.all([new Response(p.stdout).text(),new Response(p.stderr).text(),p.exited]);
    return{out,err,code};}
  while(true){
    const file=Bun.file(options.output+"/metrics.jsonl");
    const raw=await file.exists()?await file.text():"";
    const lastNewline=raw.lastIndexOf("\n");
    // Defer only an unterminated tail; malformed complete records still throw.
    const rows=lastNewline<0?[]:raw.slice(0,lastNewline).split("\n").map(l=>JSON.parse(l));
    const steps=rows.filter(r=>r.kind==="step"&&r.step>start.next_step);
    if(steps.some(r=>r.optimizer_step!==true||!Number.isFinite(r.loss)||!Number.isFinite(r.gradient_norm)))
      reason??="missing optimizer evidence or nonfinite update";
    const n=steps.length,postPriming=steps.slice(1);
    const estimate=Math.max(0,...(postPriming.length?postPriming:steps).map(r=>r.seconds));
    const remaining=(deadline-Date.now())/1000;
    if(n>=4)reason??="four completed updates";
    if(n>0&&remaining<Math.max(0,4-n)*(estimate+10)+30)reason??="four-update warm target no longer admitted";
    if(remaining<20)reason??="hard profiling/training deadline";
    const log=Bun.file(w+"/training.log");
    if(await log.exists()){
      const tail=await log.slice(-32768).text();
      if(/oom_process_replay|storage_cap allocated=|fatal CUDA execution/.test(tail))
        reason??="allocation refusal or CUDA failure; no throughput claim";
    }
    if(reason&&!signaledAt){await command(["systemctl","--user","kill","--kill-whom=main","--signal=SIGINT",unit]);signaledAt=Date.now();}
    const state=await command(["systemctl","--user","show",unit,"-p","ActiveState","-p","SubState","-p","MainPID","-p","ExecMainStatus"]);
    const evidence={at:new Date().toISOString(),reason,required_updates:4,completed_updates:n,
      post_priming_updates:Math.max(0,n-1),observed_update_estimate_seconds:estimate,steps,state};
    await Bun.write(w+"/training-observer.json",JSON.stringify(evidence,null,2)+"\n");
    if(/ActiveState=(inactive|failed)/.test(state.out))break;
    if(signaledAt&&Date.now()-signaledAt>15000){await command(["systemctl","--user","stop",unit]);break;}
    await Bun.sleep(250);
  }
' "$W" "$TRAIN_UNIT" "$GPU_DEADLINE"
```

The observer's completed-update count is not by itself checkpoint proof. After
shutdown, inspect the selected output's `latest/resume.json`, manifest/checksums,
optimizer state and loader/RNG state. A step row can precede its checkpoint.
`training-start.json` records the actual loaded native `next_step` before launch;
the observer counts only completed step rows beyond that clock. Compare the saved
ending clock against this recorded start, not an assumed 0 or source step 9646.
The latter is import provenance, not a new experiment's training counter. Save
only the measured optimizer clock and actual completed/saved count; an initial
import or an interrupted update does not count. If signal handling cannot
finish the current iteration within the remaining allowance, the unit is killed;
retain the last valid checkpoint and report exactly what was lost.

## Mandatory cleanup and restart by minute 20

On success, timeout, nonzero exit, failed admission or interruption, stop every
unit in `UNITS`; do not rely on `set -e` to perform cleanup. At minute 14, stop all
triplet work regardless of its current phase. The per-unit caps are backstops,
not permission for manual gaps to extend the wall-clock lease.

```sh
for unit in "${UNITS[@]}"; do systemctl --user stop "$unit"; done
systemctl --user list-units 'dre-triplet*' --all --no-pager
pgrep -af prod_train || test "$?" -eq 1
nvidia-smi
```

Do not restart while any triplet process remains. Read the current live `S` and
currently installed guard pin dynamically. Use the established prepare/guard
protocol; never edit guard logic, source checkpoint or live training output.

```sh
export D=/home/christos/.cache/dre-v10-transition/87b8572332016711eadf193b998a131c68a359db/launch-preparation
export V10=/home/christos/dre-scratch/burn0221-run/runs/exp/v10-kron-hola-9450-20261028
export PREVIOUS_STEP=$($BUN -e '
  const u=await Bun.file("/home/christos/.config/systemd/user/dre-v10-kron-hola-9450-fbfa23d0.service").text();
  const m=u.match(/guard-native-v10-(\d+)-continue\.mjs/);
  if(!m)throw Error("installed guard pin missing");console.log(m[1]);')
export S=$($BUN -e 'console.log((await Bun.file(process.argv[1]+"/latest/resume.json").json()).next_step)' "$V10")
RESTART_ADMITTED=0
if test "$S" -gt "$PREVIOUS_STEP"; then
  "$BUN" /home/christos/dre-scratch/prepare-v10-resume.mjs "$PREVIOUS_STEP" &&
    systemctl --user daemon-reload && RESTART_ADMITTED=1
elif test "$S" -eq "$PREVIOUS_STEP"; then
  # No new checkpoint: reuse the existing pinned artifacts and unchanged unit.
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
"$BUN" -e 'const g=await Bun.file(process.argv[1]).json();if(g.passed!==true)throw Error("guard refused");console.log(g);' "$W/v10-guard.json" &&
systemctl --user start --no-block "$LIVE" &&
systemctl --user show "$LIVE" -p ActiveState -p SubState -p MainPID
```

When `S` advanced, preparation copies the currently installed unit/config and
preserves its current binary, including the refusal fix; it does not restore an
older binary. When `S` equals the pin, skip preparation (which requires strict
advancement) and rerun the existing pinned guard against the unchanged unit.
When `S` is below the pin, refuse automatic preparation/start and preserve the
checkpoint and installed artifacts. Report both values and their exact paths to
the coordinator for authorized guarded recovery; do not edit files or roll back
the checkpoint. Any preparation or guard refusal must be reported verbatim, not
bypassed with guessed pins. Confirm active v10 and its first new checkpoint beyond
`S`. If its known fatal replay error recurs, stop once and report the failing batch;
no restart loop. Record stop-to-active duration, not only subprocess durations.

## Required result table and limits

Report B8/B16 actual shape, document identities/prefix, byte classes, finite
loss/norm, all ten round times, cold-inclusive objective time, after-priming screen,
peak committed/reserved and sampled host/live memory, with synchronization state.
These profile peaks exclude the optimizer.

For each real optimizer update report step; actual logical documents and tokens;
physical microbatch count and actual shapes; seconds/update; documents/s and
tokens/s; optimizer_step evidence; actual learning_rate and loaded horizon/warmup;
finite loss/norm; allocator peak committed and reserved; sampled host memory;
saved native next_step; and checkpoint time when
available. `step.seconds` ends after the optimizer recovery guard synchronizes the
updated parameters and snapshots the loader; it excludes validation/checkpoint and
later diagnostic readbacks. Report wall time including checkpoint overhead
separately. Do not sum overlapping nested phase durations.

Separate process/model initialization and first-optimizer/first-shape update from
updates 2 onward. Only publish a warm median/range after all three post-priming
updates and their native saved clock are proven; state the sample count. With
three total updates, report partial per-update evidence only, not a successful
warm benchmark or throughput/quality conclusion. Do not call new shapes warm
merely because the driver cache was preserved.

End with one explicit outcome: target achieved with at least four completed/saved
updates (native next_step advanced by at least four from the recorded loaded
clock), or target not achieved with the limiting profile/phase/update/admission
reason. No optimizer result may be substituted by a profile result, no token-first
batch may be relabeled as 128 actual documents, and no estimate may be reported as
measured speedup. Include all artifact paths under
`/home/christos/dre-scratch/triplet-runs/warm-rank-fix-20261030/`, triplet cleanup evidence,
v10 guard result, final active state and first new checkpoint.
