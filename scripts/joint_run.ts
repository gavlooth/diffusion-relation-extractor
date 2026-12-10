#!/usr/bin/env bun
// Long training run in pieces that share the GPU with other jobs through runner.lock.
//
//   bun scripts/joint_run.ts run RUN_DIR                 pieces and validations until RUN_DIR/STOP exists
//   bun scripts/joint_run.ts piece RUN_DIR [--updates N] one piece (default: up to the next grid step)
//   bun scripts/joint_run.ts validate RUN_DIR STEP [--indices 16,17]   validate the snapshot of STEP
//   bun scripts/joint_run.ts summary RUN_DIR STEP        rebuild STEP's summary from its slot outputs
//
// RUN_DIR/run.json holds the settings (see `Settings`). One driver runs per RUN_DIR (RUN_DIR/driver.pid).
// scripts/dre-joint-run@.service runs `run` under systemd: at boot and after a failure, unless STOP
// exists; the driver exits 3 when the run needs a person, which the unit does not restart.
//
// Pieces. Piece k ends at step first_step + k·updates_per_piece (the grid): a piece trains from the
// trainer's latest bundle to the next grid step, so a piece cut short by a STOP or a crash resumes to
// the same grid step. The trainer (pinned prod_train, from the source's rust/ directory for burn.toml and
// cubecl.toml, on the fast cores) runs under `flock -F runner.lock`, which execs it: the trainer
// process itself holds the lock and passes it to its own child. A piece's last bundle on the grid is
// kept as RUN_DIR/snapshots/STEP (hard links into a temporary name, then renamed; the trainer replaces
// `latest` by a new directory at each save, so the links stay whole). A failed piece is retried, and
// the run stops when a piece fails twice in a row at the same step with the same exit code and the
// same last log line (digits ignored), i.e. a failure that does not depend on the process or the
// machine; a failure with an environment exit (memory guard, full disk, GPU fault of a fresh
// process) is first retried after each of the longer `environment_pause_seconds`. A trainer that
// exits with STATE_FAILURE_EXIT (two different batches at one step failed
// with the same kind of failure, one not about a single document: the model's state is the cause)
// stops the run at once, with its reason. Each piece's log
// line counts the batches the trainer skipped and their documents. Before each piece the free
// space of the trainer's filesystem must hold one save (the trainer's `.latest.tmp`) and one
// snapshot (the bundle a snapshot keeps once `latest` is replaced), each the size of the current
// `latest`; otherwise the driver logs it and waits.
//
// Validation. A step's documents run in lock holds: one hold takes the documents in order while
// their time limits fit in `hold_seconds`, at least one, so other jobs run between holds, not
// between documents. Inside a hold each document is its own test process with its own timer, its
// limit: its call ceiling (the operational `max_calls`) times its last
// measured seconds per call, plus the setup, or `slot_seconds` if never measured (GNU timeout:
// SIGTERM, SIGKILL 60 s later). The hold has a timer too, the sum of its documents' limits and
// kill graces; the document it ends counts as timed out. A document counts only when its test passed (one test run) and printed the document's
// measurement. A document that runs out of time is retried once with twice its time, one that
// fails is retried once with the same time, in a later hold; after that it is recorded (timed out
// or failed with its exit code) and training continues. The summary lists the
// requested, measured, timed-out and failed documents and is marked incomplete unless every
// requested document was measured. Once a step's summary exists its snapshot is deleted, except
// the snapshots of every `full_every`-th piece and the latest two.
//
// The reverse process on fixed native-54 documents (R = the bundle's `guidance.readout_trajectories`, under `max_slots` and `max_calls`) through
// the native54 GPU test of the pinned library test binary. Per document, at the first and the last
// call: the untempered log P of each labelled fact at its own slot (the slot training's placement
// gave it on the first frame, held fixed), at its re-matched slot (training's placement on that
// call's frame) and at its cost-matched slot (the detached cost matching, training's placement
// before H120, kept so earlier summaries stay comparable), per scored fact; the judged-only counts;
// the drawn and born counts against the labelled count; calls and seconds. The summary pairs last
// minus first with a document bootstrap interval (D9).
// The whole set is validated after every `full_every`-th piece; the start bundle (piece 0) and the
// other pieces validate `piece_documents`.
//
// A STOP file ends the current piece after its update (the trainer saves) or the current slot, and
// the driver exits; a restart validates what is missing and continues from the trainer's latest
// bundle. Lock waits are logged every `lock_wait_report_seconds` while they last.
import { createHash } from 'node:crypto';
import { appendFileSync, closeSync, createReadStream, existsSync, fstatSync, fsyncSync, mkdirSync, openSync, readdirSync, readFileSync, readlinkSync, readSync,
  realpathSync, renameSync, rmSync, statSync, writeFileSync, writeSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { GPU_ENV } from '../experiments/tools/runner.mjs';

type Settings = {
  lock: string;                 // runner.lock
  source: string;               // source copy; its rust/ holds burn.toml and cubecl.toml and is the children's working directory
  binaries: string;             // sha256sum file pinning prod_train and library-tests
  prod_train: string; library_tests: string;
  options: string;              // prod_train options; output = the trainer's run directory
  first_step: number;           // first step on the validation grid
  updates_per_piece: number;    // the grid's spacing
  retry_pause_seconds: number;  // pause before a failed piece is retried
  environment_pause_seconds: number[]; // pauses before the retries of a piece failing with an environment exit, in turn
  lock_wait_report_seconds: number;
  frozen_step_report_seconds: number; // a piece's step unchanged this long after the grant is logged (step_frozen)
  maximum_update_seconds?: number; // slowest launch-note update plus the measured spread
  validation: {
    documents: number[];        // the fixed set (cohort indices)
    piece_documents: number[];  // validated after every piece
    full_every: number;         // the whole set after every n-th piece (n > 0)
    slot_seconds: number;       // time of a document never measured
    setup_seconds: number;      // bundle load and cohort tokenisation per document
    hold_seconds: number;       // the most the documents' time limits in one lock hold add up to (one document may exceed it alone)
    max_slots: number; max_calls: number;
    bootstrap_samples: number; bootstrap_seed: number;
  };
};
const FAST_CORES = '5-9,15-19';
const NATIVE54_TEST = 'eval::modes::tests::native54_real_bundle_step_diagnostics_and_document_cost_gpu';
const KILL_AFTER_SECONDS = 60;
// prod_train's exit when GPU allocation is refused / OOM (production_recovery.rs).
const ALLOCATION_FAILURE_EXIT = 70;
// prod_train's exit when two different batches failed alike at one step (production_recovery.rs).
const STATE_FAILURE_EXIT = 79;
// The driver's exit when the run needs a person (a trainer state failure, the same piece failure
// twice); the systemd unit does not restart it then (RestartPreventExitStatus).
const NEEDS_ATTENTION_EXIT = 3;
// prod_train's exits for the machine rather than the run: the memory guard or a full disk (75), a
// panic or CUDA fault of the training process (78).
const ENVIRONMENT_EXITS = [75, 78];
class NeedsAttention extends Error {}

const [command, runArgument, ...rest] = process.argv.slice(2);
if (!command || !runArgument) throw new Error('usage: joint_run.ts run|piece|validate|summary RUN_DIR ...');
const runDir = resolve(runArgument);
const settings: Settings = JSON.parse(readFileSync(join(runDir, 'run.json'), 'utf8'));
const rustDirectory = join(settings.source, 'rust');
const maximumUpdateSeconds = settings.maximum_update_seconds;
if (maximumUpdateSeconds !== undefined && (!Number.isFinite(maximumUpdateSeconds) || maximumUpdateSeconds <= 0)) {
  throw new Error('maximum_update_seconds must be finite and positive');
}
const options = JSON.parse(readFileSync(settings.options, 'utf8'));
const output: string = options.output;
const stopFile = join(runDir, 'STOP');
const log = (event: Record<string, unknown>) => {
  const line = JSON.stringify({ time: new Date().toISOString(), ...event });
  console.log(line); appendFileSync(join(runDir, 'driver.jsonl'), line + '\n');
};
// A file written in full or not at all: a temporary name, fsync, rename.
function writeDurable(path: string, text: string) {
  const temporary = `${path}.tmp`;
  const fd = openSync(temporary, 'w');
  try { writeSync(fd, text); fsyncSync(fd); } finally { closeSync(fd); }
  renameSync(temporary, path);
}
// JSON lines, ignoring a last line cut short by a crash.
function jsonLines<T>(path: string): T[] {
  const lines = readFileSync(path, 'utf8').split('\n').filter(Boolean);
  return lines.flatMap((line, at) => { try { return [JSON.parse(line) as T]; } catch (error) { if (at === lines.length - 1) return []; throw error; } });
}

type UpdateLogRow = { kind: string; phase?: string; step?: number; seconds?: number; unix_time?: number };

// Read the new complete lines of a trainer log without rereading earlier pieces.
function followUpdateLog(path: string) {
  let offset = existsSync(path) ? statSync(path).size : 0;
  return (): UpdateLogRow[] => {
    if (!existsSync(path)) return [];
    const fd = openSync(path, 'r');
    try {
      const length = fstatSync(fd).size - offset;
      if (length <= 0) return [];
      const chunk = Buffer.alloc(length);
      const bytes = readSync(fd, chunk, 0, length, offset);
      if (bytes === 0) return [];
      const end = chunk.lastIndexOf(10, bytes - 1) + 1;
      offset += end;
      return chunk.toString('utf8', 0, end).split('\n').filter(Boolean).map(line => JSON.parse(line));
    } finally { closeSync(fd); }
  };
}
const flag = (name: string) => { const at = rest.indexOf(name); return at < 0 ? undefined : rest[at + 1]; };
// Waits `seconds`, ending early at a STOP; true when it waited the whole time.
async function pause(seconds: number) {
  for (const end = Date.now() + seconds * 1000; Date.now() < end; await Bun.sleep(Math.min(1000, end - Date.now()))) {
    if (existsSync(stopFile)) return false;
  }
  return true;
}

// One driver per RUN_DIR: driver.pid, created only if absent, names it while it runs. A pid file
// whose process is gone, or is no joint_run.ts process on this RUN_DIR (a pid reused after a reboot,
// a shell that names joint_run.ts, a driver of another run), is stale.
function holdDriver() {
  const path = join(runDir, 'driver.pid');
  for (;;) {
    try { writeFileSync(path, String(process.pid), { flag: 'wx' }); return; }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error; }
    const pid = Number(readFileSync(path, 'utf8'));
    if (pid !== process.pid && drivesThisRun(pid)) throw new Error(`another driver (pid ${pid}) runs on ${runDir}`);
    rmSync(path, { force: true });
  }
}
// True when process `pid` runs joint_run.ts with this RUN_DIR (its argument resolved against that
// process's working directory, both sides without symbolic links).
function drivesThisRun(pid: number) {
  try {
    const argv = readFileSync(`/proc/${pid}/cmdline`, 'utf8').split('\0');
    const at = argv.findIndex(arg => arg.endsWith('joint_run.ts'));
    return at >= 0 && at + 2 < argv.length && realpathSync(resolve(readlinkSync(`/proc/${pid}/cwd`), argv[at + 2])) === realpathSync(runDir);
  } catch { return false; } // gone, or its directory is
}

async function sha256(path: string) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}
async function checkBinaries() {
  for (const file of ['burn.toml', 'cubecl.toml']) {
    if (!existsSync(join(rustDirectory, file))) throw new Error(`${file} missing from the Rust directory ${rustDirectory}`);
  }
  const pinned = new Map(readFileSync(settings.binaries, 'utf8').split('\n').filter(line => /^[0-9a-f]{64} /.test(line))
    .map(line => [line.slice(66).trim(), line.slice(0, 64)]));
  for (const path of [settings.prod_train, settings.library_tests]) {
    const name = path.split('/').pop()!;
    if (pinned.get(name) !== await sha256(path)) throw new Error(`${path} does not match its pinned sha256 in ${settings.binaries}`);
  }
}
const latestResume = () => JSON.parse(readFileSync(join(output, 'latest', 'resume.json'), 'utf8'));
const latestStep = () => latestResume().next_step as number;
// Batches the trainer skipped so far ({step, batch, kind, reason, documents} in resume.json; `kind`
// is the trainer's FailureKind, absent in skips recorded before it existed).
type Skip = { kind?: string; documents?: number };
const skippedBatches = (): Skip[] => latestResume().skipped_batches ?? [];
const droppedDocuments = (): number => {
  const path = join(output, 'allocation-recovery.json');
  if (!existsSync(path)) return 0;
  const journal = JSON.parse(readFileSync(path, 'utf8'));
  return Object.keys(journal.skipped_documents ?? {}).length;
};
// Skipped batches and their documents per failure kind.
function skipsByKind(skips: Skip[]) {
  const byKind: Record<string, { batches: number; documents: number }> = {};
  for (const skip of skips) {
    const counts = byKind[skip.kind ?? 'unrecorded'] ??= { batches: 0, documents: 0 };
    counts.batches += 1; counts.documents += skip.documents ?? 0;
  }
  return byKind;
}
const snapshotDir = (step: number) => join(runDir, 'snapshots', String(step));
const validationDir = (step: number) => join(runDir, 'validation', String(step));
const pieceIndex = (step: number) => (step - settings.first_step) / settings.updates_per_piece;
const onGrid = (step: number) => step >= settings.first_step && Number.isInteger(pieceIndex(step));
const fullPiece = (step: number) => onGrid(step) && pieceIndex(step) > 0 && pieceIndex(step) % settings.validation.full_every === 0;
// The first grid step after `step`.
const nextGridStep = (step: number) => step < settings.first_step
  ? settings.first_step
  : settings.first_step + settings.updates_per_piece * (Math.floor(pieceIndex(step)) + 1);

// One child under the lock: `flock -F` execs `sh`, which marks the lock grant in `started` and execs
// the child, so the child's own process holds the lock and `child.kill` reaches it. The driver's
// timer runs from the grant: past `limitSeconds` it sends SIGTERM, then SIGKILL. A STOP file sends
// SIGTERM once (the trainer saves after its update; a validation slot is read-only). `granted` runs
// every second after the grant.
async function underLock(argv: string[], env: Record<string, string>, logPath: string, limitSeconds?: number, granted?: () => void) {
  const out = openSync(logPath, 'a');
  const started = `${logPath}.started`;
  rmSync(started, { force: true });
  const child = Bun.spawn(['flock', '-F', settings.lock, 'sh', '-c', ': > "$0"; exec "$@"', started, ...argv],
    { cwd: rustDirectory, env: { ...process.env, ...env }, stdout: out, stderr: out });
  const began = Date.now();
  let stopped = false; let timedOut = false; let grantedAt: number | undefined; let reportAt = settings.lock_wait_report_seconds;
  const stop = () => { if (!stopped) { stopped = true; child.kill('SIGTERM'); } };
  const watch = setInterval(() => {
    if (existsSync(stopFile)) stop();
    if (grantedAt === undefined && existsSync(started)) {
      grantedAt = statSync(started).mtimeMs;
      if ((grantedAt - began) / 1000 >= settings.lock_wait_report_seconds) log({ kind: 'lock_granted', log: logPath, waited_seconds: (grantedAt - began) / 1000 });
    }
    if (grantedAt === undefined && (Date.now() - began) / 1000 >= reportAt) {
      log({ kind: 'lock_wait', log: logPath, waited_seconds: Math.round((Date.now() - began) / 1000), lock: settings.lock });
      reportAt += settings.lock_wait_report_seconds;
    }
    if (grantedAt !== undefined) granted?.();
    if (grantedAt !== undefined && limitSeconds !== undefined && !timedOut && (Date.now() - grantedAt) / 1000 >= limitSeconds) {
      timedOut = true; child.kill('SIGTERM');
      setTimeout(() => child.kill('SIGKILL'), KILL_AFTER_SECONDS * 1000).unref();
    }
  }, 1000);
  const signals = ['SIGINT', 'SIGTERM', 'SIGHUP'] as const;
  for (const signal of signals) process.on(signal, stop);
  const code = await child.exited;
  closeSync(out);
  clearInterval(watch);
  for (const signal of signals) process.off(signal, stop);
  rmSync(started, { force: true });
  return { code, stopped, timedOut, seconds: grantedAt === undefined ? 0 : (Date.now() - grantedAt) / 1000,
    lockWaitSeconds: ((grantedAt ?? Date.now()) - began) / 1000 };
}

function keepSnapshot(step: number) {
  if (existsSync(snapshotDir(step))) return;
  mkdirSync(join(runDir, 'snapshots'), { recursive: true });
  const temporary = join(runDir, 'snapshots', `.${step}.tmp`);
  rmSync(temporary, { recursive: true, force: true });
  const copy = Bun.spawnSync(['cp', '-al', join(output, 'latest'), temporary]);
  if (copy.exitCode !== 0) throw new Error(`cannot keep snapshot ${step}: ${copy.stderr}`);
  renameSync(temporary, snapshotDir(step));
}

const bundleBytes = (dir: string) => readdirSync(dir).reduce((sum, name) => sum + statSync(join(dir, name)).size, 0);
function freeBytes(path: string) {
  const df = Bun.spawnSync(['/usr/bin/df', '-B1', '--output=avail', path]);
  const value = Number(df.stdout.toString().trim().split('\n').pop());
  if (df.exitCode !== 0 || !Number.isFinite(value)) throw new Error(`/usr/bin/df ${path} failed: ${df.stderr}`);
  return value;
}
// Waits until the trainer's filesystem holds one save and one snapshot; false at a STOP.
async function awaitDisk() {
  for (;;) {
    const bundle = bundleBytes(join(output, 'latest'));
    const free = freeBytes(output); const needed = 2 * bundle;
    if (free >= needed) return true;
    log({ kind: 'disk_low', free_bytes: free, needed_bytes: needed, filesystem_of: output,
      message: `${(free / 1e9).toFixed(2)} GB free, a piece needs ${(needed / 1e9).toFixed(2)} GB (one save and one snapshot of a ${(bundle / 1e9).toFixed(2)} GB bundle); not starting it, checking again in ${settings.retry_pause_seconds} s` });
    if (!await pause(settings.retry_pause_seconds)) return false;
  }
}

// The last line a failed attempt wrote, digits ignored, identifies its failure.
function failureLine(logPath: string, from: number) {
  const text = readFileSync(logPath, 'utf8').slice(from);
  return (text.split('\n').map(line => line.trim()).filter(Boolean).pop() ?? '').replace(/\d+/g, '#');
}

async function piece(target: number) {
  await checkBinaries();
  const start = latestStep();
  const skippedBefore = skippedBatches().length;
  mkdirSync(join(runDir, 'pieces'), { recursive: true });
  const logPath = join(runDir, 'pieces', `${start}-${target}.log`);
  const from = existsSync(logPath) ? statSync(logPath).size : 0;
  log({ kind: 'piece_queued', start, target });
  // A step that has not moved for `frozen_step_report_seconds` of trainer time is logged, then again
  // after each further such time.
  let step = start; let movedAt: number | undefined;
  const phases = maximumUpdateSeconds === undefined ? undefined : followUpdateLog(join(output, 'phases.jsonl'));
  const metrics = maximumUpdateSeconds === undefined ? undefined : followUpdateLog(join(output, 'metrics.jsonl'));
  let currentUpdate: UpdateLogRow | undefined;
  const stopAfterUpdateFailure = (reason: string, update?: number, elapsed?: number) => {
    if (existsSync(stopFile)) return;
    writeDurable(stopFile, reason + '\n');
    log({ kind: 'training_update_stopped', reason, update, seconds: elapsed, maximum_update_seconds: maximumUpdateSeconds });
  };
  const watchStep = () => {
    if (maximumUpdateSeconds !== undefined && !existsSync(stopFile)) {
      for (const row of phases!()) {
        if (row.phase !== 'update') continue;
        if (row.kind === 'phase_begin') currentUpdate = row;
        if (row.kind === 'phase_end') currentUpdate = undefined;
      }
      for (const row of metrics!()) {
        if (row.kind === 'skipped_batch') stopAfterUpdateFailure('trainer skipped a logical batch', row.step);
        if (row.kind === 'step' && row.seconds !== undefined && row.seconds > maximumUpdateSeconds) {
          stopAfterUpdateFailure('optimizer update exceeded the launch-note time limit', row.step, row.seconds);
        }
      }
      if (currentUpdate?.unix_time !== undefined) {
        const elapsed = Date.now() / 1000 - currentUpdate.unix_time;
        if (elapsed > maximumUpdateSeconds) stopAfterUpdateFailure('optimizer update exceeded the launch-note time limit',
          currentUpdate.step === undefined ? undefined : currentUpdate.step + 1, elapsed);
      }
    }
    let now: number;
    try { now = latestStep(); } catch { return; } // `latest` is being replaced
    if (movedAt === undefined || now !== step) { step = now; movedAt = Date.now(); return; }
    const seconds = (Date.now() - movedAt) / 1000;
    if (seconds < settings.frozen_step_report_seconds) return;
    log({ kind: 'step_frozen', step, seconds: Math.round(seconds), target, log: logPath,
      message: `step ${step} has not moved for ${Math.round(seconds)} s of this piece; see ${logPath}` });
    movedAt = Date.now();
  };
  const { code, stopped, seconds, lockWaitSeconds } = await underLock(['taskset', '-c', FAST_CORES, settings.prod_train,
    '--config', settings.options, '--stop-at-step', String(target)],
    { ...GPU_ENV, RUST_MIN_STACK: '16777216', RUST_BACKTRACE: '1',
      ...(maximumUpdateSeconds === undefined ? {} : { DRE_PROD_TRAIN_CHILD: '1' }) }, logPath, undefined, watchStep);
  if (maximumUpdateSeconds !== undefined) watchStep();
  const reached = latestStep();
  const skipped = skippedBatches().slice(skippedBefore);
  const failure = code !== 0 && !stopped ? failureLine(logPath, from) : undefined;
  log({ kind: 'piece_done', start, target, reached, code, stopped, seconds, lock_wait_seconds: lockWaitSeconds, log: logPath, failure,
    skipped_batches: skipped.length, skipped_documents: skipped.reduce((sum, s) => sum + (s.documents ?? 0), 0),
    skipped_by_kind: skipsByKind(skipped), skipped_batches_total: skippedBefore + skipped.length });
  if (reached > start && onGrid(reached)) keepSnapshot(reached);
  return { start, target, reached, code, stopped, failure, logPath };
}

// Pieces to the next grid step, retried after a pause. A failure with an environment exit is
// retried after each of `environment_pause_seconds` in turn while it repeats, any other after
// `retry_pause_seconds`; the same failure (step, exit code, last line) once more after the last
// pause, or a trainer state failure, ends the run.
async function trainToGrid() {
  let previous: string | undefined; let repeats = 0;
  for (;;) {
    if (!await awaitDisk()) return { stopped: true };
    const result = await piece(nextGridStep(latestStep()));
    const dropped = droppedDocuments();
    if (result.code === ALLOCATION_FAILURE_EXIT || dropped > 0) {
      if (maximumUpdateSeconds !== undefined && !existsSync(stopFile)) {
        writeDurable(stopFile, 'GPU allocation refusal or dropped documents\n');
      }
      log({ kind: 'piece_oom_or_dropped_document', step: result.reached, code: result.code, dropped_documents: dropped,
        failure: result.failure, log: result.logPath });
      throw new NeedsAttention(`training stopped at step ${result.reached} after GPU allocation refusal (exit ${result.code}) ` +
        `or dropped documents (${dropped}); fix before restarting; see ${result.logPath}`);
    }
    if (result.stopped || (result.code === 0 && result.reached === result.target)) return { stopped: result.stopped };
    if (result.code === STATE_FAILURE_EXIT) {
      log({ kind: 'piece_state_failure', step: result.reached, code: result.code, failure: result.failure, log: result.logPath });
      throw new NeedsAttention(`the trainer stopped at step ${result.reached} for the model's state, not a batch: ${result.failure}; ` +
        `latest is unchanged since the last skip or retry; see ${result.logPath}`);
    }
    const identity = JSON.stringify([result.reached, result.code, result.failure]);
    repeats = identity === previous ? repeats + 1 : 0;
    previous = identity;
    const pauses = ENVIRONMENT_EXITS.includes(result.code) ? settings.environment_pause_seconds : [settings.retry_pause_seconds];
    if (repeats >= pauses.length) {
      log({ kind: 'piece_failed_again', step: result.reached, code: result.code, failure: result.failure, log: result.logPath, attempts: repeats + 1 });
      throw new NeedsAttention(`piece failed ${repeats + 1} times at step ${result.reached} with exit ${result.code} and the same last line; see ${result.logPath}`);
    }
    log({ kind: 'piece_failed', step: result.reached, code: result.code, failure: result.failure, log: result.logPath,
      attempt: repeats + 1, retry_after_seconds: pauses[repeats] });
    if (!await pause(pauses[repeats])) return { stopped: true };
  }
}

function documentsFor(step: number) {
  return fullPiece(step) ? settings.validation.documents : settings.validation.piece_documents;
}

// The native54 test's NATIVE54_DOCUMENT_COST measurement, the fields read here. A log P sum is null
// when a scored fact's event is impossible (serde writes −∞ as null). The cost-matched fields are
// absent from logs written before H120's report identity.
type GoldCall = { call: number; slots: number; revealed_fields: number;
  fixed_assigned: number; fixed_log_p_sum: number | null; rematched_assigned: number; rematched_log_p_sum: number | null;
  cost_matched_assigned?: number; cost_matched_log_p_sum?: number | null };
// Said in summary.json and summary.txt for a document whose validation log lacks them; no number
// stands in for them, so the step is summarised and the run goes on.
const COST_MATCHED_ABSENT = 'no cost-matched fields in the validation log: it was written by a library test binary from before '
  + 'H120 (report identity slot_born_first_settled_terminal_readouts_fixed_and_rematched_gold_log_p_v1); measure the step again with the current binary';
type Counts = [number, number, number]; // judged-only [tp, fp, missed]
type Measurement = { index: number; id: string; record_sha256: string; calls: number; tokens: number; max_calls: number;
  seconds_including_gold_diagnostics: number;
  steps: { step: number; counts: Counts; exhaustive_counts: Counts; drawn_facts: number; slots: number }[];
  gold_likelihood: { labelled_facts: number; exhaustive: boolean; calls: GoldCall[] } };
// One validation attempt of one document (validation/STEP/attempts.jsonl).
type Attempt = { index: number; slot: number; limit_seconds: number; code: number; outcome: 'measured' | 'timed_out' | 'failed'; reason?: string };

const slotLogs = (dir: string) => readdirSync(dir).filter(name => /^slot-\d+\.log$/.test(name))
  .sort((a, b) => Number(a.slice(5, -4)) - Number(b.slice(5, -4)));
const NATIVE54_RECEIPT = 'NATIVE54_DOCUMENT_COST ';
function logMeasurements(path: string): Measurement[] {
  const line = readFileSync(path, 'utf8').split('\n').find(row => row.startsWith(NATIVE54_RECEIPT));
  return line ? JSON.parse(line.slice(NATIVE54_RECEIPT.length)).measurements : [];
}
function measuredDocument(text: string, index: number, manifest: string) {
  const receipts = text.split('\n').filter(line => line.startsWith(NATIVE54_RECEIPT));
  if (receipts.length !== 1) return false;
  try {
    const receipt = JSON.parse(receipts[0].slice(NATIVE54_RECEIPT.length));
    return receipt.manifest_sha256 === manifest && Array.isArray(receipt.measurements)
      && receipt.measurements.length === 1 && receipt.measurements[0]?.index === index;
  } catch {
    return false;
  }
}
// Each document's first measurement at `step`, in slot order.
function slotMeasurements(step: number): Measurement[] {
  const dir = validationDir(step);
  if (!existsSync(dir)) return [];
  const byIndex = new Map<number, Measurement>();
  for (const name of slotLogs(dir)) for (const m of logMeasurements(join(dir, name))) if (!byIndex.has(m.index)) byIndex.set(m.index, m);
  return [...byIndex.values()];
}
const attemptsOf = (step: number): Attempt[] => {
  const path = join(validationDir(step), 'attempts.jsonl');
  return existsSync(path) ? jsonLines<Attempt>(path) : [];
};
// A document's last measurement before `before`.
function lastMeasurement(index: number, before: number) {
  const root = join(runDir, 'validation');
  let last: Measurement | undefined;
  if (existsSync(root)) for (const step of readdirSync(root).map(Number).filter(step => step < before).sort((a, b) => a - b)) {
    last = slotMeasurements(step).find(m => m.index === index) ?? last;
  }
  return last && last.calls > 0 ? last : undefined;
}
// A document's time: its call cap at its last measured seconds per call, plus the setup.
function slotSeconds(index: number, before: number) {
  const last = lastMeasurement(index, before);
  if (!last) return settings.validation.slot_seconds;
  return Math.ceil(settings.validation.setup_seconds + last.max_calls * last.seconds_including_gold_diagnostics / last.calls);
}
const quote = (text: string) => `'${text.replaceAll("'", `'\\''`)}'`;

async function validate(step: number, indices: number[]) {
  await checkBinaries();
  const bundle = snapshotDir(step);
  if (!existsSync(bundle)) throw new Error(`no snapshot for step ${step}`);
  const manifest = await sha256(join(bundle, 'manifest.json'));
  const dir = validationDir(step);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'requested.json'), JSON.stringify(indices));
  const { max_slots, max_calls } = settings.validation;
  for (;;) {
    const measured = new Set(slotMeasurements(step).map(m => m.index));
    const pending = indices.filter(index => !measured.has(index) && attemptsOf(step).filter(a => a.index === index).length < 2);
    if (!pending.length) break;
    if (existsSync(stopFile)) return false;
    // One lock hold: the pending documents in order while their limits fit in `hold_seconds`, at
    // least one. A document's limit is its slot time (`slot_seconds` if never measured), or its last
    // attempt's limit, doubled after a timeout.
    const base = attemptsOf(step).length;
    const slots: { index: number; slot: number; limit: number; logPath: string; from: number; started: string; codePath: string }[] = [];
    let total = 0;
    for (const index of pending) {
      const tries = attemptsOf(step).filter(a => a.index === index);
      const previous = tries[tries.length - 1];
      const limit = previous ? (previous.outcome === 'timed_out' ? 2 : 1) * previous.limit_seconds : slotSeconds(index, step);
      if (slots.length && total + limit > settings.validation.hold_seconds) break;
      const slot = base + slots.length; const logPath = join(dir, `slot-${slot}.log`);
      slots.push({ index, slot, limit, logPath, from: existsSync(logPath) ? statSync(logPath).size : 0,
        started: `${logPath}.started`, codePath: `${logPath}.code` });
      total += limit;
    }
    const hold = slots.map(s => s.index);
    // The hold's own timer: every document's limit and its SIGKILL grace, for a test that outlives its
    // own timer (a process in uninterruptible device wait).
    const holdLimit = total + KILL_AFTER_SECONDS * slots.length;
    for (const s of slots) { rmSync(s.started, { force: true }); rmSync(s.codePath, { force: true }); }
    // Each document's own process and timer; a STOP (SIGTERM to this shell) ends the running one.
    const script = ['pid=', "trap 'kill -TERM $pid 2>/dev/null; wait $pid; exit 143' TERM INT HUP",
      ...slots.map(s => `: > ${quote(s.started)}; DRE_NATIVE54_DOCUMENTS=${s.index} timeout --verbose -k ${KILL_AFTER_SECONDS} ${s.limit} ` +
        `taskset -c ${FAST_CORES} ${quote(settings.library_tests)} --ignored --exact --nocapture ${NATIVE54_TEST} >> ${quote(s.logPath)} 2>&1 & ` +
        `pid=$!; wait $pid; echo $? > ${quote(s.codePath)}`)].join('\n');
    log({ kind: 'validation_hold_queued', step, documents: hold, slots: slots.map(s => s.slot), limits_seconds: slots.map(s => s.limit),
      hold_limit_seconds: holdLimit });
    const { code: holdCode, stopped, timedOut: holdTimedOut, seconds, lockWaitSeconds } = await underLock(['sh', '-c', script], {
      ...GPU_ENV, RUST_MIN_STACK: '16777216', RUST_BACKTRACE: '1', DRE_TEST_GPU: '1', DRE_COMPONENT_PROFILE: '1',
      DRE_INTEGRATION_BUNDLE: bundle, DRE_INTEGRATION_OPTIONS: settings.options,
      DRE_MAX_SLOTS: String(max_slots), DRE_MAX_CALLS: String(max_calls) },
      join(dir, 'holds.log'), holdLimit);
    log({ kind: 'validation_hold_done', step, documents: hold, stopped, timed_out: holdTimedOut, seconds, lock_wait_seconds: lockWaitSeconds });
    for (const { index, slot, limit, logPath, from, started, codePath } of slots) {
      if (!existsSync(codePath)) {
        // The hold's timer ended the document that was running: a timed-out attempt. A document the
        // hold did not reach, or one a STOP ended, has no attempt and runs again.
        if (!holdTimedOut || stopped || !existsSync(started)) continue;
        const attempt: Attempt = { index, slot, limit_seconds: limit, code: holdCode, outcome: 'timed_out', reason: 'the hold ran out of time' };
        if (existsSync(logPath)) renameSync(logPath, join(dir, `failed-${slot}.log`));
        appendFileSync(join(dir, 'attempts.jsonl'), JSON.stringify(attempt) + '\n');
        log({ kind: 'validation_slot_done', step, ...attempt });
        rmSync(started, { force: true });
        continue;
      }
      const code = Number(readFileSync(codePath, 'utf8').trim());
      const text = readFileSync(logPath, 'utf8').slice(from);
      const timedOut = /^timeout: sending signal/m.test(text);
      const measuredHere = measuredDocument(text, index, manifest);
      const attempt: Attempt = timedOut ? { index, slot, limit_seconds: limit, code, outcome: 'timed_out' }
        : code === 0 && measuredHere ? { index, slot, limit_seconds: limit, code, outcome: 'measured' }
        : { index, slot, limit_seconds: limit, code, outcome: 'failed',
          reason: code !== 0 ? `exit ${code}` : 'expected one measurement of the document from the current snapshot' };
      if (attempt.outcome !== 'measured') renameSync(logPath, join(dir, `failed-${slot}.log`));
      appendFileSync(join(dir, 'attempts.jsonl'), JSON.stringify(attempt) + '\n');
      log({ kind: 'validation_slot_done', step, ...attempt, seconds: (statSync(codePath).mtimeMs - statSync(started).mtimeMs) / 1000 });
      rmSync(codePath, { force: true }); rmSync(started, { force: true });
    }
    if (stopped) { log({ kind: 'validation_hold_stopped', step, documents: hold }); return false; }
  }
  summary(step);
  pruneSnapshots();
  return true;
}

// Deletes the snapshots whose summary exists, except every `full_every`-th piece's and the latest two.
function pruneSnapshots() {
  const root = join(runDir, 'snapshots');
  const steps = readdirSync(root).filter(name => /^\d+$/.test(name)).map(Number).sort((a, b) => a - b);
  const latest = new Set(steps.slice(-2));
  for (const step of steps) {
    if (latest.has(step) || (onGrid(step) && pieceIndex(step) % settings.validation.full_every === 0)) continue;
    if (!existsSync(join(validationDir(step), 'summary.json'))) continue;
    rmSync(snapshotDir(step), { recursive: true, force: true });
    log({ kind: 'snapshot_deleted', step });
  }
}

// Deterministic document bootstrap (splitmix64 over the seed).
function bootstrap(n: number, statistic: (draw: number[]) => number | null) {
  const { bootstrap_samples, bootstrap_seed } = settings.validation;
  let state = BigInt(bootstrap_seed);
  const next = () => {
    state = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = state; z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn; z ^= z >> 31n;
    return Number(z % BigInt(n));
  };
  const values: number[] = [];
  for (let sample = 0; sample < bootstrap_samples; sample++) {
    const value = statistic(Array.from({ length: n }, next));
    if (value !== null && Number.isFinite(value)) values.push(value);
  }
  values.sort((a, b) => a - b);
  const at = (q: number) => values.length ? values[Math.min(values.length - 1, Math.floor(q * values.length))] : null;
  return { low: at(0.025), high: at(0.975), samples: values.length };
}

const ratio = (n: number, d: number) => d > 0 ? n / d : null;
const f1 = (precision: number | null, recall: number | null) =>
  precision === null || recall === null ? null : precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0;
function summary(step: number) {
  const dir = validationDir(step);
  const requestedPath = join(dir, 'requested.json');
  const requested: number[] = existsSync(requestedPath) ? JSON.parse(readFileSync(requestedPath, 'utf8')) : documentsFor(step);
  const measured = slotMeasurements(step).filter(m => requested.includes(m.index)).sort((a, b) => a.index - b.index);
  const measuredIndices = new Set(measured.map(m => m.index));
  const attempts = attemptsOf(step);
  const missing = requested.filter(index => !measuredIndices.has(index));
  const lastAttempt = (index: number) => attempts.filter(a => a.index === index).pop();
  const timedOut = missing.filter(index => lastAttempt(index)?.outcome === 'timed_out');
  const failed = missing.filter(index => lastAttempt(index)?.outcome === 'failed')
    .map(index => ({ index, reasons: attempts.filter(a => a.index === index).map(a => a.reason ?? a.outcome) }));
  const notTried = missing.filter(index => lastAttempt(index) === undefined);
  const documents = measured.map(m => {
    const calls = m.gold_likelihood.calls;
    const [first, last] = [calls[0], calls[calls.length - 1]];
    const steps = m.steps;
    const [firstStep, lastStep] = [steps[0], steps[steps.length - 1]];
    const facts = m.gold_likelihood.labelled_facts;
    // −log P per scored fact; ∞ when a scored fact's event is impossible, null when none was scored.
    const perFact = (sum: number | null, scored: number) => scored === 0 ? null : sum === null ? Infinity : -sum / scored;
    const call = (c: GoldCall, s: Measurement['steps'][number]) => ({ call: c.call, slots: s.slots, revealed_fields: c.revealed_fields,
      own_slot_facts: c.fixed_assigned, own_slot_per_fact: perFact(c.fixed_log_p_sum, c.fixed_assigned),
      rematched_facts: c.rematched_assigned, rematched_per_fact: perFact(c.rematched_log_p_sum, c.rematched_assigned),
      ...(c.cost_matched_assigned === undefined ? { cost_matched_absent: COST_MATCHED_ABSENT }
        : { cost_matched_facts: c.cost_matched_assigned, cost_matched_per_fact: perFact(c.cost_matched_log_p_sum ?? null, c.cost_matched_assigned) }),
      counts: s.counts, exhaustive_counts: s.exhaustive_counts, drawn: s.drawn_facts });
    return { index: m.index, id: m.id, record_sha256: m.record_sha256, exhaustive: m.gold_likelihood.exhaustive,
      labelled_facts: facts, calls: m.calls, seconds: m.seconds_including_gold_diagnostics,
      first: call(first, firstStep), last: call(last, lastStep) };
  });
  const n = documents.length;
  const quality = (draw: number[], at: 'first' | 'last') => {
    let [tp, fp, missed, tpExhaustive, fpExhaustive] = [0, 0, 0, 0, 0];
    for (const i of draw) {
      const c = documents[i][at];
      tp += c.counts[0]; fp += c.counts[1]; missed += c.counts[2];
      tpExhaustive += c.exhaustive_counts[0]; fpExhaustive += c.exhaustive_counts[1];
    }
    const precision = ratio(tpExhaustive, tpExhaustive + fpExhaustive); const recall = ratio(tp, tp + missed);
    return { tp, fp, missed, precision_exhaustive: precision, recall, f1: f1(precision, recall) };
  };
  const all = documents.map((_, i) => i);
  const meanDifference = (value: (d: typeof documents[number], at: 'first' | 'last') => number | null) => (draw: number[]) => {
    const values = draw.map(i => { const [a, b] = [value(documents[i], 'first'), value(documents[i], 'last')];
      return a === null || b === null ? null : b - a; }).filter((v): v is number => v !== null && Number.isFinite(v));
    return values.length ? values.reduce((s, v) => s + v, 0) / values.length : null;
  };
  const paired = (statistic: (draw: number[]) => number | null) => ({ estimate: statistic(all), interval: bootstrap(n, statistic) });
  const qualityDifference = (key: 'f1' | 'recall' | 'precision_exhaustive' | 'tp') => (draw: number[]) => {
    const [a, b] = [quality(draw, 'first')[key], quality(draw, 'last')[key]];
    return a === null || b === null ? null : b - a;
  };
  const withoutCostMatched = documents.filter(d => 'cost_matched_absent' in d.first || 'cost_matched_absent' in d.last).map(d => d.index);
  const report = {
    step, piece: pieceIndex(step), complete: missing.length === 0,
    requested, measured: documents.map(d => d.index), timed_out: timedOut, failed, not_tried: notTried,
    seconds: documents.reduce((s, d) => s + d.seconds, 0), calls: documents.reduce((s, d) => s + d.calls, 0),
    first: quality(all, 'first'), last: quality(all, 'last'),
    last_minus_first: {
      own_slot_per_fact: paired(meanDifference((d, at) => d[at].own_slot_per_fact)),
      rematched_per_fact: paired(meanDifference((d, at) => d[at].rematched_per_fact)),
      cost_matched_per_fact: withoutCostMatched.length ? { unavailable: `${COST_MATCHED_ABSENT}; documents ${withoutCostMatched.join(',')}` }
        : paired(meanDifference((d, at) => d[at].cost_matched_per_fact ?? null)),
      f1: paired(qualityDifference('f1')), recall: paired(qualityDifference('recall')),
      precision_exhaustive: paired(qualityDifference('precision_exhaustive')), tp: paired(qualityDifference('tp')),
      drawn_minus_labelled_absolute_exhaustive: paired(meanDifference((d, at) => d.exhaustive ? Math.abs(d[at].drawn - d.labelled_facts) : null)),
    },
    documents,
  };
  writeDurable(join(dir, 'summary.json'), JSON.stringify(report, null, 1));
  const number = (v: number | null | undefined, digits = 2) => v === null || v === undefined ? '–' : v.toFixed(digits);
  const lines = [`step ${step}: ${report.complete ? 'complete' : 'INCOMPLETE'}, documents ${report.measured.join(',')} of requested ${requested.join(',')}; ` +
    `${report.calls} calls, ${number(report.seconds, 0)} s` +
    (timedOut.length ? `; ran out of slot time twice: ${timedOut.join(',')}` : '') +
    (failed.length ? `; failed: ${failed.map(f => `${f.index} (${f.reasons.join(', ')})`).join(', ')}` : '') +
    (notTried.length ? `; not tried: ${notTried.join(',')}` : ''),
    ...(withoutCostMatched.length ? [`cost-matched: ${COST_MATCHED_ABSENT}; documents ${withoutCostMatched.join(',')}`] : []),
    'index  kind  facts  calls  s     | own-slot −logP/fact (facts) first  last | re-matched −logP/fact (facts) first  last | cost-matched −logP/fact (facts) first  last | drawn first last | born first last | tp fp missed first | last',
    ...documents.map(d => [String(d.index).padStart(5), d.exhaustive ? 'exh ' : 'part', String(d.labelled_facts).padStart(5),
      String(d.calls).padStart(5), number(d.seconds, 0).padStart(5), '|',
      `${number(d.first.own_slot_per_fact)} (${d.first.own_slot_facts})`, `${number(d.last.own_slot_per_fact)} (${d.last.own_slot_facts})`, '|',
      `${number(d.first.rematched_per_fact)} (${d.first.rematched_facts})`, `${number(d.last.rematched_per_fact)} (${d.last.rematched_facts})`, '|',
      ...[d.first, d.last].map(c => 'cost_matched_absent' in c ? 'not-in-log' : `${number(c.cost_matched_per_fact)} (${c.cost_matched_facts})`), '|',
      d.first.drawn, d.last.drawn, '|', d.first.slots, d.last.slots, '|', d.first.counts.join(' '), '|', d.last.counts.join(' ')].join(' ')),
    `first call: P(exh) ${number(report.first.precision_exhaustive, 3)} R ${number(report.first.recall, 3)} F1 ${number(report.first.f1, 3)} tp ${report.first.tp}`,
    `last call:  P(exh) ${number(report.last.precision_exhaustive, 3)} R ${number(report.last.recall, 3)} F1 ${number(report.last.f1, 3)} tp ${report.last.tp}`,
    ...Object.entries(report.last_minus_first).map(([k, v]) => 'unavailable' in v ? `last − first ${k}: unavailable: ${v.unavailable}`
      : `last − first ${k}: ${number(v.estimate, 3)} [${number(v.interval.low, 3)}, ${number(v.interval.high, 3)}]`)];
  writeFileSync(join(dir, 'summary.txt'), lines.join('\n') + '\n');
  log({ kind: 'validation_summary', step, complete: report.complete, path: join(dir, 'summary.txt') });
  console.log(lines.join('\n'));
}

// Snapshots without a readable summary (none yet, or one cut short by a crash).
function unvalidated() {
  const root = join(runDir, 'snapshots');
  if (!existsSync(root)) return [];
  const summarised = (step: number) => { try { JSON.parse(readFileSync(join(validationDir(step), 'summary.json'), 'utf8')); return true; } catch { return false; } };
  return readdirSync(root).filter(name => /^\d+$/.test(name)).map(Number).filter(step => !summarised(step)).sort((a, b) => a - b);
}

async function main() {
  if (command === 'summary') {
    summary(Number(rest[0]));
    return;
  }
  holdDriver();
  if (command === 'piece') {
    const updates = flag('--updates');
    const result = await piece(updates === undefined ? nextGridStep(latestStep()) : latestStep() + Number(updates));
    if (result.code !== 0 && !result.stopped) throw new Error(`piece ${result.start}-${result.target} failed with exit ${result.code}; see ${result.logPath}`);
  } else if (command === 'validate') {
    const step = Number(rest[0]);
    const indices = flag('--indices')?.split(',').map(Number) ?? documentsFor(step);
    await validate(step, indices);
  } else if (command === 'run') {
    if (!existsSync(join(output, 'latest'))) throw new Error(`${output}/latest is missing: place the start bundle there`);
    if (onGrid(latestStep())) keepSnapshot(latestStep());
    try {
      while (!existsSync(stopFile)) {
        let complete = true;
        for (const step of unvalidated()) if (!(complete = await validate(step, documentsFor(step)))) break;
        if (!complete || existsSync(stopFile)) break;
        if ((await trainToGrid()).stopped) break;
      }
    } catch (error) {
      if (!(error instanceof NeedsAttention)) throw error;
      log({ kind: 'needs_attention', step: latestStep(), message: error.message });
      console.error(error.message);
      process.exit(NEEDS_ATTENTION_EXIT);
    }
    log({ kind: 'stopped', step: latestStep(), stop_file: existsSync(stopFile) });
  } else {
    throw new Error(`unknown command ${command}`);
  }
}

// Every error the driver does not handle is logged before the driver exits with it.
try {
  await main();
} catch (error) {
  log({ kind: 'driver_error', command, message: error instanceof Error ? error.message : String(error),
    stack: error instanceof Error ? error.stack : undefined });
  throw error;
}
