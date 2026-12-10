// joint_run.ts against a fake trainer and a fake validation test: the piece grid after a STOP, the
// retry of a failed piece, the stop at a repeated identical failure or a trainer state failure, the
// skipped batches counted per piece, the lock held by the trainer's own process, lock-wait reports,
// a step's documents validated in one lock hold with a timer per document, failed and incomplete
// validations, de-duplication, a torn attempts line and the snapshots kept.
import { describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { appendFileSync, chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, readlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const DRIVER = resolve(import.meta.dir, 'joint_run.ts');

// The trainer: --config OPTIONS --stop-at-step N; one update per `update_ms`, a save after each;
// failures and a STOP from RUN_DIR/trainer.json; its open descriptors into RUN_DIR/trainer-fds.
const TRAINER = `#!/usr/bin/env bun
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, readlinkSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const args = process.argv.slice(2);
const output = JSON.parse(readFileSync(args[args.indexOf('--config') + 1], 'utf8')).output;
const target = Number(args[args.indexOf('--stop-at-step') + 1]);
const runDir = join(output, '..');
const behaviour = JSON.parse(readFileSync(join(runDir, 'trainer.json'), 'utf8'));
writeFileSync(join(runDir, 'trainer-fds'), readdirSync('/proc/self/fd').map(fd => { try { return readlinkSync('/proc/self/fd/' + fd); } catch { return ''; } }).join('\\n'));
let stopping = false;
process.on('SIGTERM', () => { stopping = true; });
const usedPath = join(runDir, 'trainer-failures-used.json');
const used = existsSync(usedPath) ? JSON.parse(readFileSync(usedPath, 'utf8')) : {};
let step = JSON.parse(readFileSync(join(output, 'latest', 'resume.json'), 'utf8')).next_step;
const skipped = JSON.parse(readFileSync(join(output, 'latest', 'resume.json'), 'utf8')).skipped_batches ?? [];
while (step < target) {
  if (behaviour.log_update_phase) appendFileSync(join(output, 'phases.jsonl'), JSON.stringify({
    kind: 'phase_begin', phase: 'update', step, unix_time: Date.now() / 1000 }) + '\\n');
  await Bun.sleep(behaviour.update_ms);
  const failure = (behaviour.failures ?? []).find(f => f.step === step && (used[step] ?? 0) < f.times);
  if (failure) {
    used[step] = (used[step] ?? 0) + 1; writeFileSync(usedPath, JSON.stringify(used));
    console.error('error: ' + failure.line + ' at address ' + Math.floor(Math.random() * 1e9));
    process.exit(failure.code);
  }
  for (const skip of behaviour.skips ?? []) if (skip.step === step && !skipped.some(s => s.step === step)) skipped.push(skip);
  step += 1;
  const temporary = join(output, '.latest.tmp');
  rmSync(temporary, { recursive: true, force: true }); mkdirSync(temporary);
  writeFileSync(join(temporary, 'resume.json'), JSON.stringify({ next_step: step, skipped_batches: skipped }));
  writeFileSync(join(temporary, 'model.bpk'), 'x'.repeat(1000));
  writeFileSync(join(temporary, 'manifest.json'), JSON.stringify({ step }));
  rmSync(join(output, 'latest.old'), { recursive: true, force: true });
  renameSync(join(output, 'latest'), join(output, 'latest.old')); renameSync(temporary, join(output, 'latest'));
  rmSync(join(output, 'latest.old'), { recursive: true, force: true });
  if (behaviour.stop_after === step) {
    writeFileSync(join(runDir, 'STOP'), '');
    for (let waited = 0; !stopping && waited < 20000; waited += 100) await Bun.sleep(100);
  }
  if (stopping) process.exit(0);
}
`;

// The native54 test: one document from DRE_NATIVE54_DOCUMENTS; per step and document a sleep, an
// exit code, no measurement or no test from RUN_DIR/tests.json.
const TESTS = `#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { basename, join } from 'node:path';
const bundle = process.env.DRE_INTEGRATION_BUNDLE;
const step = basename(bundle);
const behaviour = JSON.parse(readFileSync(join(bundle, '..', '..', 'tests.json'), 'utf8'))[step] ?? {};
const index = Number(process.env.DRE_NATIVE54_DOCUMENTS);
const own = behaviour[index] ?? {};
if (own.zero_tests) { console.log('running 0 tests'); console.log('test result: ok. 0 passed; 0 failed'); process.exit(0); }
console.log('running 1 test');
await Bun.sleep((own.sleep ?? 0.05) * 1000);
if (own.code) { console.log('panicked'); process.exit(own.code); }
const measurement = { index: own.missing ? index + 1000 : index, id: 'doc-' + index, record_sha256: 'h' + index, calls: 10, tokens: 100,
  max_calls: 320, seconds_including_gold_diagnostics: own.seconds ?? 0.01,
  steps: [{ step: 1, counts: [0, 0, 2], exhaustive_counts: [0, 0, 2], drawn_facts: 1, slots: 1 },
    { step: 10, counts: [1, 1, 1], exhaustive_counts: [1, 1, 1], drawn_facts: 3, slots: 3 }],
  gold_likelihood: { labelled_facts: 2, exhaustive: true, calls: [
    { call: 1, slots: 1, revealed_fields: 0, fixed_assigned: 1, fixed_log_p_sum: -2, rematched_assigned: 1, rematched_log_p_sum: -2,
      cost_matched_assigned: 1, cost_matched_log_p_sum: -3 },
    { call: 10, slots: 3, revealed_fields: 9, fixed_assigned: 1, fixed_log_p_sum: -1, rematched_assigned: 2, rematched_log_p_sum: null,
      cost_matched_assigned: 2, cost_matched_log_p_sum: -4 }] } };
// A log the library test binary wrote before H120: no cost-matched fields.
if (own.before_cost_matched) for (const call of measurement.gold_likelihood.calls) { delete call.cost_matched_assigned; delete call.cost_matched_log_p_sum; }
const manifest = createHash('sha256').update(readFileSync(join(bundle, 'manifest.json'))).digest('hex');
const receipt = 'NATIVE54_DOCUMENT_COST ' + JSON.stringify({
  manifest_sha256: own.stale_snapshot ? 'stale' : manifest, measurements: [measurement],
});
console.log(receipt);
if (own.duplicate_receipt) console.log(receipt);
if (!own.standalone) console.log('test result: ok. 1 passed; 0 failed');
`;

function makeRun(trainer: Record<string, unknown>, tests: Record<string, unknown> = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'joint-run-'));
  const bin = join(dir, 'bin'); const source = join(dir, 'src'); const rust = join(source, 'rust');
  mkdirSync(bin); mkdirSync(rust, { recursive: true }); mkdirSync(join(dir, 'run', 'latest'), { recursive: true });
  writeFileSync(join(rust, 'burn.toml'), ''); writeFileSync(join(rust, 'cubecl.toml'), '');
  writeFileSync(join(bin, 'prod_train'), TRAINER); writeFileSync(join(bin, 'library-tests'), TESTS);
  chmodSync(join(bin, 'prod_train'), 0o755); chmodSync(join(bin, 'library-tests'), 0o755);
  const pins = ['prod_train', 'library-tests'].map(name =>
    `${createHash('sha256').update(readFileSync(join(bin, name))).digest('hex')}  ${name}`).join('\n');
  writeFileSync(join(dir, 'binaries.sha256'), pins + '\n');
  writeFileSync(join(dir, 'options.json'), JSON.stringify({ output: join(dir, 'run') }));
  writeFileSync(join(dir, 'run', 'latest', 'resume.json'), JSON.stringify({ next_step: 100 }));
  writeFileSync(join(dir, 'run', 'latest', 'manifest.json'), JSON.stringify({ step: 100 }));
  writeFileSync(join(dir, 'trainer.json'), JSON.stringify({ update_ms: 200, ...trainer }));
  writeFileSync(join(dir, 'tests.json'), JSON.stringify(tests));
  writeFileSync(join(dir, 'run.json'), JSON.stringify({
    lock: join(dir, 'runner.lock'), source, binaries: join(dir, 'binaries.sha256'),
    prod_train: join(bin, 'prod_train'), library_tests: join(bin, 'library-tests'), options: join(dir, 'options.json'),
    first_step: 100, updates_per_piece: 2, retry_pause_seconds: 1, environment_pause_seconds: [1, 2, 3], lock_wait_report_seconds: 1,
    frozen_step_report_seconds: 2,
    validation: { documents: [1, 2], piece_documents: [1], full_every: 2, slot_seconds: 30, setup_seconds: 1, hold_seconds: 1000,
      max_slots: 320, max_calls: 320, bootstrap_samples: 10, bootstrap_seed: 1 } }));
  return dir;
}
const driver = (dir: string, ...args: string[]) => Bun.spawnSync(['bun', DRIVER, args[0], dir, ...args.slice(1)],
  { stdout: 'pipe', stderr: 'pipe' });
const events = (dir: string) => readFileSync(join(dir, 'driver.jsonl'), 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line));
const json = (path: string) => JSON.parse(readFileSync(path, 'utf8'));
const write = (path: string, value: unknown) => writeFileSync(path, JSON.stringify(value));
function mockSnapshot(dir: string, step: string) {
  const path = join(dir, 'snapshots', step);
  mkdirSync(path, { recursive: true });
  write(join(path, 'manifest.json'), { step });
}

describe('joint_run driver', () => {
  test('a standalone evaluator must report exactly one document from the requested snapshot', () => {
    const dir = makeRun({}, { 100: {
      1: { standalone: true }, 2: { stale_snapshot: true }, 3: { duplicate_receipt: true },
    } });
    mockSnapshot(dir, '100');
    expect(driver(dir, 'validate', '100', '--indices', '1,2,3').exitCode).toBe(0);
    const summary = json(join(dir, 'validation', '100', 'summary.json'));
    expect(summary.measured).toEqual([1]);
    expect(summary.failed.map((attempt: {index: number}) => attempt.index)).toEqual([2, 3]);
  });

  test('a warm start before the first validation step goes straight to that step', () => {
    const dir = makeRun({ stop_after: 106 });
    const run = join(dir, 'run.json');
    write(run, { ...json(run), first_step: 104 });
    expect(driver(dir, 'run').exitCode).toBe(0);
    const pieces = events(dir).filter(e => e.kind === 'piece_queued').map(e => [e.start, e.target]);
    expect(pieces).toEqual([[100, 104], [104, 106]]);
    expect(existsSync(join(dir, 'snapshots', '100'))).toBe(false);
    expect(existsSync(join(dir, 'snapshots', '102'))).toBe(false);
    expect(json(join(dir, 'validation', '104', 'summary.json')).complete).toBe(true);
  });

  test('an in-progress update exceeding the launch-note time limit stops the run', () => {
    const dir = makeRun({ update_ms: 2200, log_update_phase: true, stop_after: 102 });
    const run = join(dir, 'run.json');
    write(run, { ...json(run), maximum_update_seconds: 0.5 });
    expect(driver(dir, 'run').exitCode).toBe(0);
    expect(events(dir).find(e => e.kind === 'training_update_stopped')).toMatchObject({
      update: 101, maximum_update_seconds: 0.5,
    });
    expect(json(join(dir, 'run', 'latest', 'resume.json')).next_step).toBe(101);
  });

  test('a STOP mid-piece resumes to the grid step; snapshots of every full_every-th piece and the latest two stay', () => {
    const dir = makeRun({ stop_after: 103 });
    expect(driver(dir, 'run').exitCode).toBe(0);
    expect(json(join(dir, 'run', 'latest', 'resume.json')).next_step).toBe(103);
    expect(existsSync(join(dir, 'snapshots', '103'))).toBe(false);
    // The trainer's own process holds runner.lock.
    expect(readFileSync(join(dir, 'trainer-fds'), 'utf8').split('\n')).toContain(join(dir, 'runner.lock'));
    Bun.spawnSync(['rm', join(dir, 'STOP')]);
    write(join(dir, 'trainer.json'), { update_ms: 200, stop_after: 108 });
    expect(driver(dir, 'run').exitCode).toBe(0);
    const pieces = events(dir).filter(e => e.kind === 'piece_queued').map(e => [e.start, e.target]);
    expect(pieces).toEqual([[100, 102], [102, 104], [103, 104], [104, 106], [106, 108]]);
    // The start bundle validates the piece documents, every 2nd piece the whole set.
    expect(json(join(dir, 'validation', '100', 'requested.json'))).toEqual([1]);
    expect(json(join(dir, 'validation', '102', 'requested.json'))).toEqual([1]);
    expect(json(join(dir, 'validation', '104', 'requested.json'))).toEqual([1, 2]);
    expect(readdirSync(join(dir, 'snapshots')).sort()).toEqual(['100', '104', '106', '108']);
    const report = json(join(dir, 'validation', '104', 'summary.json'));
    expect(report.complete).toBe(true);
    // First and last call side by side: own slot per fact, re-matched per fact (an impossible fact: ∞, null in JSON)
    // and the cost-matched number beside it.
    expect([report.documents[0].first.own_slot_per_fact, report.documents[0].last.own_slot_per_fact]).toEqual([2, 1]);
    expect([report.documents[0].first.rematched_per_fact, report.documents[0].last.rematched_per_fact]).toEqual([2, null]);
    expect([report.documents[0].first.cost_matched_per_fact, report.documents[0].last.cost_matched_per_fact]).toEqual([3, 2]);
    expect(report.last_minus_first.cost_matched_per_fact.estimate).toBe(-1);
    expect([report.documents[0].first.drawn, report.documents[0].last.drawn, report.documents[0].last.slots]).toEqual([1, 3, 3]);
    expect(report.last_minus_first.own_slot_per_fact.estimate).toBe(-1);
    expect([report.first.recall, report.last.recall, report.last.precision_exhaustive]).toEqual([0, 0.5, 0.5]);
    expect(readFileSync(join(dir, 'validation', '104', 'summary.txt'), 'utf8')).toContain('2.00 (1) 1.00 (1) | 2.00 (1) Infinity (2) | 3.00 (1) 2.00 (2) |');
  });

  test('a failed piece is retried after the pause, an environment failure after each longer pause; the same failure once more ends the run', () => {
    const dir = makeRun({ stop_after: 102, failures: [{ step: 101, code: 75, line: 'memory guard: insufficient MemAvailable before training', times: 3 }],
      skips: [{ step: 100, batch: 'a', kind: 'dropped_fact', reason: 'x', documents: 68 }, { step: 101, batch: 'b', kind: 'packing', reason: 'y', documents: 5 }] });
    expect(driver(dir, 'run').exitCode).toBe(0);
    expect(events(dir).filter(e => e.kind === 'piece_failed').map(e => [e.step, e.code, e.attempt, e.retry_after_seconds]))
      .toEqual([[101, 75, 1, 1], [101, 75, 2, 2], [101, 75, 3, 3]]);
    expect(json(join(dir, 'run', 'latest', 'resume.json')).next_step).toBe(102);
    // The skipped batches show in the piece's log line, per failure kind.
    expect(events(dir).filter(e => e.kind === 'piece_done').map(e => [e.skipped_batches, e.skipped_documents, e.skipped_by_kind])).toEqual([
      [1, 68, { dropped_fact: { batches: 1, documents: 68 } }], [0, 0, {}], [0, 0, {}], [1, 5, { packing: { batches: 1, documents: 5 } }]]);
    Bun.spawnSync(['rm', join(dir, 'STOP')]);
    write(join(dir, 'trainer.json'), { update_ms: 200, failures: [{ step: 103, code: 1, line: 'deterministic', times: 2 }] });
    const failed = driver(dir, 'run');
    expect(failed.exitCode).toBe(3);
    expect(failed.stderr.toString()).toContain('piece failed 2 times at step 103 with exit 1');
    expect(events(dir).filter(e => e.kind === 'piece_failed_again').length).toBe(1);
  }, 30_000);

  test('a trainer state failure (exit 79) stops the run at once, without a retry', () => {
    const dir = makeRun({ failures: [{ step: 101, code: 79, line: 'update fails for the model\'s state, not the batch', times: 5 }] });
    const failed = driver(dir, 'run');
    expect(failed.exitCode).toBe(3);
    expect(failed.stderr.toString()).toContain('for the model\'s state, not a batch: error: update fails for the model\'s state');
    expect(events(dir).filter(e => e.kind === 'piece_failed').length).toBe(0);
    expect(events(dir).filter(e => e.kind === 'piece_state_failure').map(e => e.step)).toEqual([101]);
    expect(events(dir).filter(e => e.kind === 'piece_queued').length).toBe(1);
  });

  test('a piece whose step does not move for frozen_step_report_seconds is logged', () => {
    const dir = makeRun({ update_ms: 4500 });
    expect(driver(dir, 'piece', '--updates', '1').exitCode).toBe(0);
    const frozen = events(dir).filter(e => e.kind === 'step_frozen');
    expect(frozen.length).toBeGreaterThan(0);
    expect(frozen.every(e => e.step === 100 && e.seconds >= 2)).toBe(true);
  }, 30_000);

  test('an unhandled driver error is logged in driver.jsonl; driver.pid counts only a joint_run.ts process on this run directory', async () => {
    const dir = makeRun({});
    // A process naming joint_run.ts with another run directory does not hold this one.
    const other = Bun.spawn(['sh', '-c', 'sleep 30; true', 'joint_run.ts', 'run', '/elsewhere']);
    writeFileSync(join(dir, 'driver.pid'), String(other.pid));
    writeFileSync(join(dir, 'bin', 'library-tests'), TESTS + '\n// changed\n');
    const mismatch = driver(dir, 'piece');
    expect(mismatch.exitCode).not.toBe(0);
    expect(events(dir).filter(e => e.kind === 'driver_error').map(e => e.message)).toEqual([`${join(dir, 'bin', 'library-tests')} does not match its pinned sha256 in ${join(dir, 'binaries.sha256')}`]);
    // One naming this run directory, relative to its working directory, does.
    const same = Bun.spawn(['sh', '-c', 'sleep 30; true', 'joint_run.ts', 'run', '.'], { cwd: dir });
    writeFileSync(join(dir, 'driver.pid'), String(same.pid));
    expect(driver(dir, 'piece').stderr.toString()).toContain(`another driver (pid ${same.pid})`);
    other.kill(); same.kill(); await Promise.all([other.exited, same.exited]);
  });

  test('a step\'s documents run in one lock hold, each with its own timer; a timeout is retried with twice the time; failures are recorded and the summary is incomplete', async () => {
    const dir = makeRun({}, { 102: { 1: { sleep: 3 }, 2: { code: 101 }, 3: { missing: true }, 4: { zero_tests: true } } });
    for (const step of ['100', '102']) mockSnapshot(dir, step);
    expect(driver(dir, 'validate', '100', '--indices', '1').exitCode).toBe(0);
    // A second slot log with the same measurement counts once.
    const dir100 = join(dir, 'validation', '100');
    writeFileSync(join(dir100, 'slot-1.log'), readFileSync(join(dir100, 'slot-0.log')));
    driver(dir, 'summary', '100');
    expect(json(join(dir100, 'summary.json')).measured).toEqual([1]);
    // Another job holds the lock for 2.5 s: the wait is reported.
    const holder = Bun.spawn(['flock', join(dir, 'runner.lock'), 'sleep', '2.5']);
    while (Bun.spawnSync(['flock', '-n', join(dir, 'runner.lock'), 'true']).exitCode === 0) await Bun.sleep(20);
    expect(driver(dir, 'validate', '102', '--indices', '1,2,3,4').exitCode).toBe(0);
    await holder.exited;
    const attempts = readFileSync(join(dir, 'validation', '102', 'attempts.jsonl'), 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line));
    // Slot of document 1: 1 s setup + 8·⌈5·256/32⌉ calls · 0.001 s per call = 1.32 s, rounded up.
    expect(attempts.filter(a => a.index === 1).map(a => [a.outcome, a.limit_seconds])).toEqual([['timed_out', 2], ['measured', 4]]);
    expect(attempts.filter(a => a.index === 2).map(a => a.reason)).toEqual(['exit 101', 'exit 101']);
    for (const index of [3, 4]) expect(attempts.filter(a => a.index === index).map(a => a.reason))
      .toEqual(Array(2).fill('expected one measurement of the document from the current snapshot'));
    // One hold for the four documents, one for their retries.
    expect(events(dir).filter(e => e.kind === 'validation_hold_queued' && e.step === 102).map(e => e.documents)).toEqual([[1, 2, 3, 4], [1, 2, 3, 4]]);
    const report = json(join(dir, 'validation', '102', 'summary.json'));
    expect([report.complete, report.measured, report.failed.map((f: { index: number }) => f.index)]).toEqual([false, [1], [2, 3, 4]]);
    expect(readFileSync(join(dir, 'validation', '102', 'summary.txt'), 'utf8').split('\n')[0]).toStartWith('step 102: INCOMPLETE, documents 1 of requested 1,2,3,4');
    expect(events(dir).some(e => e.kind === 'lock_wait')).toBe(true);
    // A last attempts line cut short by a crash is ignored.
    appendFileSync(join(dir, 'validation', '102', 'attempts.jsonl'), '{"index":');
    expect(driver(dir, 'summary', '102').exitCode).toBe(0);
  }, 60_000);

  test('a step validated by a binary without the cost-matched fields is summarised with that named, no number in their place', () => {
    const dir = makeRun({}, { 100: { 2: { before_cost_matched: true } } });
    mockSnapshot(dir, '100');
    expect(driver(dir, 'validate', '100', '--indices', '1,2').exitCode).toBe(0);
    const report = json(join(dir, 'validation', '100', 'summary.json'));
    expect(report.complete).toBe(true);
    const [current, earlier] = report.documents;
    expect([current.first.cost_matched_per_fact, current.last.cost_matched_per_fact]).toEqual([3, 2]);
    for (const call of [earlier.first, earlier.last]) {
      expect(call.cost_matched_absent).toStartWith('no cost-matched fields in the validation log');
      expect('cost_matched_per_fact' in call || 'cost_matched_facts' in call).toBe(false);
    }
    expect(report.last_minus_first.cost_matched_per_fact).toEqual({ unavailable: expect.stringMatching(/before H120 .*; documents 2$/) });
    expect(report.last_minus_first.own_slot_per_fact.estimate).toBe(-1);
    const text = readFileSync(join(dir, 'validation', '100', 'summary.txt'), 'utf8');
    expect(text).not.toContain('NaN');
    expect(text).toContain('2.00 (1) Infinity (2) | not-in-log not-in-log |');
    expect(text).toContain('last − first cost_matched_per_fact: unavailable: no cost-matched fields');
  }, 30_000);

  test('holds take documents while their limits fit in hold_seconds; never-measured documents share a hold; the hold timer is the sum of limits and kill graces', () => {
    const dir = makeRun({});
    const settings = json(join(dir, 'run.json'));
    write(join(dir, 'run.json'), { ...settings, validation: { ...settings.validation, hold_seconds: 70 } });
    mockSnapshot(dir, '100');
    expect(driver(dir, 'validate', '100', '--indices', '1,2,3').exitCode).toBe(0);
    expect(events(dir).filter(e => e.kind === 'validation_hold_queued').map(e => [e.documents, e.limits_seconds, e.hold_limit_seconds]))
      .toEqual([[[1, 2], [30, 30], 180], [[3], [30], 90]]);
    expect(json(join(dir, 'validation', '100', 'summary.json')).complete).toBe(true);
  }, 30_000);
});
