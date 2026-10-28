import { afterEach, describe, expect, test } from 'bun:test';
import { appendFile, mkdir, mkdtemp, readFile, rename, rm, stat, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { argumentsFor, decide, matchGpuProcesses, observe, parseService, readMetrics, userUnits, type Config, type Gpu, type Memory, type RecallReference, type Service } from './training_heartbeat';

const minute = 60_000;
const now = Date.parse('2026-10-28T12:00:00Z');
const active: Service = { available: true, active: 'active', sub: 'running', pid: 123, result: 'success',
  exit_code: '0', exit_status: 0, started: 'Wed 2026-10-28 11:00:00 UTC', control_group: '/user.slice/dre-training.service' };
const noGpu: Gpu = { available: false, devices: [], processes: [], error: 'nvidia-smi unavailable' };
const directories: string[] = [];
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), 'dre-heartbeat-'));
  directories.push(root);
  const config: Config = { unit: 'dre-newv7-candidate.service', run: root, output: join(root, 'heartbeat'),
    metrics: join(root, 'metrics.jsonl'), checkpoint: join(root, 'resume.json'), stallMinutes: 45, validationMinutes: 180 };
  return { root, config, memory: { version: 1, key: 'fixture', observed_since: now } as Memory };
}
afterEach(async () => { await Promise.all(directories.splice(0).map(path => rm(path, { recursive: true, force: true }))); });

function records(rows: object[]) {
  return rows.map(row => JSON.stringify(row) + '\n').join('');
}

describe('heartbeat service and progress decisions', () => {
  test('failed service records CUDA exit 78 immediately without changing the trainer', async () => {
    const { config } = await fixture();
    const failed = parseService('LoadState=loaded\nActiveState=failed\nSubState=failed\nMainPID=0\nResult=exit-code\nExecMainCode=1\nExecMainStatus=78\n');
    const status = await observe(config, failed, noGpu, now);
    expect(status.health).toBe('failed');
    expect(status.alert).toBe(true);
    expect(status.service.exit_status).toBe(78);
    expect(status.completed_step).toBeNull();
    expect(JSON.parse(await readFile(join(config.output, 'latest.json'), 'utf8'))).toEqual(status);
    expect((await readFile(join(config.output, 'heartbeat.jsonl'), 'utf8')).trim().split('\n')).toHaveLength(1);
  });

  test('initial sample, healthy completed updates, tokens, checkpoint age, and no GPU utility', async () => {
    const { config } = await fixture();
    await writeFile(config.checkpoint, 'not JSON: heartbeat must not read checkpoint contents');
    await utimes(config.checkpoint, new Date(now - 10 * minute), new Date(now - 10 * minute));
    await writeFile(config.metrics, records([
      { kind: 'start', resume_step: 100, unix_time: now / 1000 - 30, options: { eval_interval: 50 } },
      { kind: 'step', step: 101, tokens: 8192, consumed_tokens: 9876543, unix_time: now / 1000 - 10 },
      { kind: 'microbatch', step: 102, tokens: 99999, unix_time: now / 1000 },
    ]));
    const first = await observe(config, active, noGpu, now);
    expect(first.initial_sample).toBe(true);
    expect(first.health).toBe('healthy');
    expect(first.alert).toBe(false);
    expect(first.completed_step).toEqual({ step: 101, unix_time: now / 1000 - 10, tokens: 8192, consumed_tokens: 9876543 });
    expect(first.checkpoint?.age_seconds).toBe(600);
    expect(first.gpu.training_process_present).toBeNull();
    expect((await observe(config, active, noGpu, now + 15 * minute)).metrics.bytes_read).toBe(0);
    await appendFile(config.metrics, records([{ kind: 'step', step: 102, tokens: 8000, consumed_tokens: 9884543, unix_time: (now + 20 * minute) / 1000 }]));
    const next = await observe(config, active, noGpu, now + 30 * minute);
    expect(next.initial_sample).toBe(false);
    expect(next.completed_step?.step).toBe(102);
    expect(next.progress_age_seconds).toBe(600);
    expect(next.health).toBe('healthy');
  });

  test('zero GPU utilization alone is not a failure; no progress eventually alerts', async () => {
    const { config } = await fixture();
    await writeFile(config.metrics, records([{ kind: 'step', step: 101, unix_time: now / 1000 }]));
    const gpu: Gpu = { available: true, devices: [{ utilization_percent: '0' }], processes: [{ pid: '123' }] };
    expect((await observe(config, active, gpu, now)).health).toBe('healthy');
    const status = await observe(config, active, gpu, now + 45 * minute);
    expect(status.health).toBe('stalled');
    expect(status.alert).toBe(true);
    expect(status.gpu.training_process_present).toBe(true);
    expect((await readFile(join(config.output, 'heartbeat.jsonl'), 'utf8')).trim().split('\n')).toHaveLength(2);
  });

  test('slow scheduled validation has longer grace but cannot hide an indefinite stall', async () => {
    const { config } = await fixture();
    await writeFile(config.metrics, records([
      { kind: 'start', resume_step: 149, unix_time: now / 1000 - 20, options: { eval_interval: 50, throughput_only: false } },
      { kind: 'eval', step: 100, f1: 0.31, unix_time: now / 1000 - 3600 },
      { kind: 'step', step: 150, consumed_tokens: 1234, unix_time: now / 1000 },
    ]));
    await observe(config, active, noGpu, now);
    const waiting = await observe(config, active, noGpu, now + 60 * minute);
    expect(waiting.health).toBe('validation_expected');
    expect(waiting.alert).toBe(false);
    expect(waiting.latest_validation).toEqual({ step: 100, unix_time: now / 1000 - 3600, f1: 0.31 });
    expect((await observe(config, active, noGpu, now + 180 * minute)).health).toBe('stalled');
    await appendFile(config.metrics, records([{ kind: 'eval', step: 150, f1: 0.35, unix_time: (now + 181 * minute) / 1000 }]));
    const finished = await observe(config, active, noGpu, now + 182 * minute);
    expect(finished.health).toBe('healthy');
    expect(finished.latest_validation?.f1).toBe(0.35);
    expect(finished.progress_age_seconds).toBe(60);
  });

  test('manual/inactive stops do not alert and a new process gets an initial grace interval', async () => {
    const { config, memory } = await fixture();
    memory.observed_since = now - 24 * 60 * minute;
    const stopped = { ...active, active: 'inactive', sub: 'dead', pid: 0 };
    expect(decide(config, memory, stopped, now).health).toBe('inactive');
    expect(decide(config, memory, stopped, now).alert).toBe(false);
    await observe(config, stopped, noGpu, now);
    expect((await observe(config, { ...active, pid: 456 }, noGpu, now + 4 * 60 * minute)).health).toBe('starting');
  });

  test('unavailable systemd is an observer error, not proof of a training failure', async () => {
    const { config, memory } = await fixture();
    expect(decide(config, memory, { ...active, available: false, error: 'no user bus' }, now)).toMatchObject({
      health: 'observer_error', alert: true,
    });
  });
});

describe('incremental complete JSONL records', () => {
  test('partial append waits for newline, tolerates malformed completed lines, and reads only additions', async () => {
    const { config, memory } = await fixture();
    const first = records([{ kind: 'step', step: 1, tokens: 100, consumed_tokens: 100, unix_time: now / 1000 }]);
    const second = JSON.stringify({ kind: 'step', step: 2, tokens: 200, consumed_tokens: 300, unix_time: now / 1000 + 10 });
    await writeFile(config.metrics, first + second.slice(0, 30));
    await readMetrics(config.metrics, memory);
    expect(memory.step?.step).toBe(1);
    expect(memory.cursor?.offset).toBe(Buffer.byteLength(first));
    await appendFile(config.metrics, second.slice(30));
    await readMetrics(config.metrics, memory);
    expect(memory.step?.step).toBe(1);
    await appendFile(config.metrics, '\ninvalid JSON\n');
    const result = await readMetrics(config.metrics, memory);
    expect(memory.step?.step).toBe(2);
    expect(result.invalid_lines).toBe(1);
    expect(memory.cursor?.offset).toBe((await stat(config.metrics)).size);
    expect((await readMetrics(config.metrics, memory)).bytes_read).toBe(0);
  });

  test('inode rotation and copy-truncate regrowth restart at the beginning', async () => {
    const { config, memory } = await fixture();
    await writeFile(config.metrics, records([{ kind: 'step', step: 1, unix_time: now / 1000 }]));
    await readMetrics(config.metrics, memory);
    await rename(config.metrics, config.metrics + '.old');
    await writeFile(config.metrics, records([{ kind: 'step', step: 2, unix_time: now / 1000 + 1 }]));
    expect((await readMetrics(config.metrics, memory)).rotated).toBe(true);
    expect(memory.step?.step).toBe(2);
    await writeFile(config.metrics, records([{ kind: 'step', step: 300, consumed_tokens: 123456789, unix_time: now / 1000 + 2 }]));
    expect((await readMetrics(config.metrics, memory)).rotated).toBe(true);
    expect(memory.step?.step).toBe(300);
    await writeFile(config.metrics, '\n');
    expect((await readMetrics(config.metrics, memory)).rotated).toBe(true);
    expect(memory.step).toBeUndefined();
  });

  test('large records crossing chunk edges are not mistaken for completed microbatches', async () => {
    const { config, memory } = await fixture();
    await writeFile(config.metrics, records([
      { kind: 'step', step: 7, unix_time: now / 1000, details: 'x'.repeat(150000) },
      { kind: 'allocation_failure', step: 8, unix_time: now / 1000 + 1 },
    ]));
    await readMetrics(config.metrics, memory);
    expect(memory.step?.step).toBe(7);
    expect(memory.cursor?.offset).toBe((await stat(config.metrics)).size);
  });
});

test('GPU children match the service cgroup while unrelated GPU processes do not', async () => {
  const { root } = await fixture();
  const proc = join(root, 'proc');
  const service = parseService('LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=91546\nResult=success\nControlGroup=/user.slice/dre-training.service\n');
  for (const pid of [91558, 777]) await mkdir(join(proc, String(pid)), { recursive: true });
  await writeFile(join(proc, '91558', 'cgroup'), '0::/user.slice/dre-training.service/worker\n');
  await writeFile(join(proc, '777', 'cgroup'), '0::/user.slice/dre-training.service-unrelated\n');
  const gpu: Gpu = { available: true, devices: [], processes: [{ pid: '91558' }, { pid: '777' }] };
  expect(await matchGpuProcesses(service, gpu, proc)).toEqual({ training_process_present: true, matched_training_pids: [91558] });
  expect(await matchGpuProcesses(service, { ...gpu, processes: [{ pid: '777' }] }, proc)).toEqual({
    training_process_present: false, matched_training_pids: [],
  });
  expect(await matchGpuProcesses(service, { ...gpu, processes: [{ pid: '999' }] }, proc)).toEqual({
    training_process_present: null, matched_training_pids: [],
  });
});

test('metadata-only rotation discards old progress and validation and starts a fresh observation interval', async () => {
  const { config } = await fixture();
  await writeFile(config.metrics, records([
    { kind: 'step', step: 101, consumed_tokens: 1000, unix_time: now / 1000 },
    { kind: 'eval', step: 101, f1: 0.31, unix_time: now / 1000 + 1 },
  ]));
  await observe(config, active, noGpu, now);
  await rename(config.metrics, config.metrics + '.old');
  await writeFile(config.metrics, records([
    { kind: 'start', resume_step: 101, unix_time: (now + 60 * minute) / 1000, options: { eval_interval: 50 } },
  ]));
  const status = await observe(config, active, noGpu, now + 60 * minute);
  expect(status.metrics.rotated).toBe(true);
  expect(status.completed_step).toBeNull();
  expect(status.latest_validation).toBeNull();
  expect(status.progress_age_seconds).toBe(0);
  expect(status.health).toBe('starting');
  expect((await observe(config, active, noGpu, now + 105 * minute)).health).toBe('stalled');
});

test('invalid unit names and nonpositive progress intervals are rejected', async () => {
  const { config } = await fixture();
  expect(() => argumentsFor(['--once', '--unit', 'bad\n.service', '--run', config.run])).toThrow();
  expect(() => argumentsFor(['--once', '--unit', config.unit, '--run', config.run, '--stall-minutes', '0'])).toThrow();
});

// Synthetic producer-contract fixtures, not measurements or evidence from a live run.
const historicalNative54 = 'f1c5eab7678be85f9b423a24c03ce74c0cbd46f458d20d0333862c0f5dc2a8d7';
const policy = 'a'.repeat(64);
type NaturalEvaluation = {
  kind: string; step: number; unix_time: number; model_identity: string; output_policy: string; run: string;
  validation_identity: string; native_validation_documents: number;
  metrics: { documents: number; evaluation_role: string; selection_eligible: boolean; selection_mode: string;
    selected_posterior_policy_sha256: string; counts: number[];
    modes: { proposed_entities: { counts: number[]; metrics: { recall: number }; posterior_policy_sha256: string } } };
};
async function qualityFixture() {
  const fixtureData = await fixture();
  const { config, root } = fixtureData;
  config.qualityReference = join(root, 'approved-reference.json');
  const reference: RecallReference = {
    version: 1, approval: 'fixture-approval-1',
    source: { tp: 28, fp: 14, fn: 259, gold: 287, validation_identity: historicalNative54,
      identity_schema: 'production_ordered_native_plus_checked_records_v1', native_documents: 54 },
    target: { run: config.run, metrics: config.metrics, model_identity: 'fixture-v10-config',
      output_policy: 'fixture-output-policy', policy_sha256: policy, mode: 'proposed_entities' },
  };
  await writeFile(config.qualityReference, JSON.stringify(reference));
  return { ...fixtureData, reference };
}
function natural(config: Config, step: number, tp: number): NaturalEvaluation {
  const counts = [tp, 14, 287 - tp];
  return { kind: 'eval', step, unix_time: now / 1000 + step,
    model_identity: 'fixture-v10-config', output_policy: 'fixture-output-policy', run: config.run,
    validation_identity: historicalNative54, native_validation_documents: 54,
    metrics: { documents: 54, evaluation_role: 'native_validation', selection_eligible: true,
      selection_mode: 'proposed_entities', selected_posterior_policy_sha256: policy, counts,
      modes: { proposed_entities: { counts, metrics: { recall: tp / 287 }, posterior_policy_sha256: policy } } } };
}

describe('opt-in historical native54 recall quality policy', () => {
  test('default observer does not infer quality from a low score', async () => {
    const { config } = await fixture();
    await writeFile(config.metrics, records([natural(config, 1, 7)]));
    const status = await observe(config, active, noGpu, now);
    expect('quality_action' in status).toBe(false);
    expect('quality' in status).toBe(false);
    expect(status.alert).toBe(false);
  });

  test('same historical cohort cold start alerts and persists count-derived recall without recommending stop', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 7)]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_action).toBe('alert');
    expect(status.alert).toBe(true);
    expect(status.quality?.decision).toMatchObject({ verified: true, action: 'alert', prior_best: null,
      result: { tp: 7, fp: 14, fn: 280, recall: 7 / 287 } });
    expect(status.quality?.stop).toBeNull();
    expect(status.quality?.source_recall).toBe(28 / 287);
    const state = JSON.parse(await readFile(join(config.output, 'state.json'), 'utf8'));
    expect(state.quality.prior_best.tp).toBe(7);
    expect(state.quality.first_alert.action).toBe('alert');
    expect(state.cursor.offset).toBe((await stat(config.metrics)).size);
  });

  test('improving and equal below-baseline recall do not stop a fresh architecture', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 7), natural(config, 2, 17),
      natural(config, 3, 17), natural(config, 4, 27)]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_events?.map(event => event.action)).toEqual(['alert', 'alert', 'alert', 'alert']);
    expect(status.quality_action).toBe('alert');
    expect(status.quality?.prior_best?.tp).toBe(27);
    expect(status.quality?.stop).toBeNull();
  });

  test('a decline below both source and previous compatible best recommends stop', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 17), natural(config, 2, 7)]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_action).toBe('stop');
    expect(status.alert).toBe(true);
    expect(status.quality?.stop).toMatchObject({ action: 'stop', verified: true,
      result: { tp: 7 }, prior_best: { tp: 17 } });
    expect(status.quality?.prior_best?.tp).toBe(17);
    await writeFile(config.checkpoint, 'a saved file alone is not qualified rollback evidence');
    expect((await observe(config, active, noGpu, now)).quality?.rollback_candidate).toBe('unknown');
  });

  test('passing the source baseline never stops even below a higher previous best', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 40), natural(config, 2, 28)]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_action).toBe('none');
    expect(status.quality?.prior_best?.tp).toBe(40);
    expect(status.quality?.stop).toBeNull();
    expect(status.alert).toBe(false);
  });

  test('every event in one chunk is retained and a later good score cannot hide an earlier stop', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 17), natural(config, 2, 7),
      { kind: 'diagnostics', step: 2, metrics: { counts: [100, 0, 187] } },
      natural(config, 3, 30), { kind: 'checkpoint', step: 3, bundle: 'best', f1: 0.9 }]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_events?.map(event => event.action)).toEqual(['alert', 'stop', 'none']);
    expect(status.quality_action).toBe('stop');
    expect(status.quality?.decision?.action).toBe('none');
    expect(status.quality?.stop?.result?.step).toBe(2);
    expect(status.quality?.prior_best?.tp).toBe(30);
    const persisted = JSON.parse((await readFile(join(config.output, 'heartbeat.jsonl'), 'utf8')).trim());
    expect(persisted.quality_events).toEqual(status.quality_events);
    const restarted = await observe(config, { ...active, pid: 456, started: 'new process' }, noGpu, now + minute);
    expect(restarted.metrics.bytes_read).toBe(0);
    expect(restarted.quality_events).toEqual([]);
    expect(restarted.quality_action).toBe('stop');
    expect(restarted.alert).toBe(true);
    expect(restarted.quality?.stop).toEqual(status.quality?.stop);
    expect(restarted.quality?.first_alert).toEqual(status.quality?.first_alert);
  });

  test('a first below-source result after a high result is both an alert event and a stop', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 40), natural(config, 2, 20)]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_action).toBe('stop');
    expect(status.quality?.first_alert?.result?.tp).toBe(20);
  });

  test('an alert earlier in a chunk is emitted even if the final result passes baseline', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 7), natural(config, 2, 28)]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_action).toBe('none');
    expect(status.alert).toBe(true);
    expect(status.quality?.first_alert?.result?.tp).toBe(7);
  });

  test('missing current producer identities report exact required fields, not fabricated recall', async () => {
    const { config } = await qualityFixture();
    const row: Record<string, unknown> = natural(config, 1, 7);
    delete row.model_identity;
    delete row.output_policy;
    delete row.run;
    await writeFile(config.metrics, records([row]));
    const status = await observe(config, active, noGpu, now);
    expect(status.quality_action).toBe('unverified');
    expect(status.alert).toBe(true);
    expect(status.quality?.decision?.required_fields).toEqual(['model_identity', 'output_policy', 'run']);
    expect(status.quality?.prior_best).toBeNull();
    expect(status.quality?.decision?.result).toBeUndefined();
  });

  const mismatches: [string, (row: NaturalEvaluation) => void][] = [
    ['model_identity', row => { row.model_identity = 'other-model'; }],
    ['output_policy', row => { row.output_policy = 'other-policy'; }],
    ['run', row => { row.run = '/different-run'; }],
    ['validation_identity', row => { row.validation_identity = 'b'.repeat(64); }],
    ['native_validation_documents', row => { row.native_validation_documents = 53; }],
    ['metrics.documents', row => { row.metrics.documents = 53; }],
    ['metrics.evaluation_role', row => { row.metrics.evaluation_role = 'checked_diagnostic'; }],
    ['metrics.selection_eligible', row => { row.metrics.selection_eligible = false; }],
    ['metrics.selection_mode', row => { row.metrics.selection_mode = 'provided_entities'; }],
    ['metrics.selected_posterior_policy_sha256', row => { row.metrics.selected_posterior_policy_sha256 = 'b'.repeat(64); }],
    ['metrics.modes.proposed_entities.posterior_policy_sha256', row => { row.metrics.modes.proposed_entities.posterior_policy_sha256 = 'b'.repeat(64); }],
    ['metrics.modes.proposed_entities.counts', row => { row.metrics.modes.proposed_entities.counts = [7, 14, 279]; }],
    ['metrics.modes.proposed_entities.counts', row => { row.metrics.modes.proposed_entities.counts = [7.5, 14, 279.5]; }],
    ['metrics.modes.proposed_entities.counts', row => { row.metrics.modes.proposed_entities.counts = [-1, 14, 288]; }],
    ['metrics.modes.proposed_entities.metrics.recall', row => { row.metrics.modes.proposed_entities.metrics.recall = 0.9; }],
    ['metrics.counts', row => { row.metrics.counts = [8, 14, 279]; }],
    ['metrics.modes.proposed_entities.counts', row => { Reflect.deleteProperty(row.metrics.modes.proposed_entities, 'counts'); }],
    ['metrics.modes.proposed_entities.metrics.recall', row => { Reflect.deleteProperty(row.metrics.modes.proposed_entities.metrics, 'recall'); }],
  ];
  for (const [path, mutate] of mismatches) {
    test(`inconsistent ${path} never participates in the recall decision`, async () => {
      const { config } = await qualityFixture();
      const row = natural(config, 2, 7);
      mutate(row);
      await writeFile(config.metrics, records([natural(config, 1, 17), row]));
      const status = await observe(config, active, noGpu, now);
      expect(status.quality_action).toBe('unverified');
      expect(status.quality?.decision?.required_fields).toContain(path);
      expect(status.quality?.decision?.result).toBeUndefined();
      expect(status.quality?.prior_best?.tp).toBe(17);
      expect(status.quality?.stop).toBeNull();
    });
  }

  test('rotation/replay retains prior best without treating older events as a decline', async () => {
    const { config } = await qualityFixture();
    const rows = [natural(config, 1, 7), natural(config, 2, 20)];
    await writeFile(config.metrics, records(rows));
    await observe(config, active, noGpu, now);
    await rename(config.metrics, config.metrics + '.old');
    await writeFile(config.metrics, records(rows));
    const replayed = await observe(config, active, noGpu, now);
    expect(replayed.metrics.rotated).toBe(true);
    expect(replayed.quality_events).toEqual([]);
    expect(replayed.quality?.prior_best?.tp).toBe(20);
    expect(replayed.quality?.stop).toBeNull();
    await appendFile(config.metrics, records([natural(config, 3, 21)]));
    expect((await observe(config, active, noGpu, now)).quality_action).toBe('alert');
    await writeFile(config.metrics, records([natural(config, 4, 10)]));
    const truncated = await observe(config, active, noGpu, now);
    expect(truncated.metrics.rotated).toBe(true);
    expect(truncated.quality_action).toBe('stop');
    await rename(config.metrics, config.metrics + '.stopped');
    await writeFile(config.metrics, records([{ kind: 'start', resume_step: 4 }]));
    const metadataOnly = await observe(config, active, noGpu, now);
    expect(metadataOnly.quality_action).toBe('stop');
    expect(metadataOnly.quality?.stop?.result?.tp).toBe(10);
  });

  test('stop survives incompatible events, missing metrics, checkpoint-path changes and invalid reference', async () => {
    const { config } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 17), natural(config, 2, 7)]));
    const stopped = await observe(config, active, noGpu, now);
    const incompatible = natural(config, 3, 40);
    incompatible.run = 'unrelated';
    await appendFile(config.metrics, records([incompatible, { kind: 'step', step: 4 }]));
    expect((await observe(config, active, noGpu, now)).quality_action).toBe('stop');
    await rename(config.metrics, config.metrics + '.missing');
    config.checkpoint = join(config.run, 'different-resume.json');
    expect((await observe(config, active, noGpu, now)).quality?.stop).toEqual(stopped.quality?.stop);
    await writeFile(config.qualityReference!, '{}');
    const invalid = await observe(config, active, noGpu, now);
    expect(invalid.quality_action).toBe('stop');
    expect(invalid.quality?.error).toContain('quality reference requires');
  });

  test('only an explicitly new approved reference or new run resets the stop latch', async () => {
    const { config, reference } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 17), natural(config, 2, 7)]));
    expect((await observe(config, active, noGpu, now)).quality_action).toBe('stop');
    reference.approval = 'fixture-approval-2';
    await writeFile(config.qualityReference!, JSON.stringify(reference));
    const reset = await observe(config, active, noGpu, now);
    expect(reset.quality_action).toBe('unverified');
    expect(reset.quality?.stop).toBeNull();
    expect(reset.quality?.prior_best).toBeNull();
    await appendFile(config.metrics, records([natural(config, 3, 7), natural(config, 4, 6)]));
    expect((await observe(config, active, noGpu, now)).quality_action).toBe('stop');
    config.run = join(config.run, 'new-run');
    reference.target.run = config.run;
    await writeFile(config.qualityReference!, JSON.stringify(reference));
    await writeFile(config.metrics, records([natural(config, 1, 7)]));
    const newRun = await observe(config, active, noGpu, now);
    expect(newRun.quality_action).toBe('alert');
    expect(newRun.quality?.stop).toBeNull();
  });

  test('incomplete approval or unlike fingerprint schema cannot authorize a comparison', async () => {
    const { config, reference } = await qualityFixture();
    await writeFile(config.metrics, records([natural(config, 1, 7)]));
    for (const invalid of [
      { ...reference, approval: '' },
      { ...reference, source: { ...reference.source, identity_schema: 'gold_pair_trace_fingerprint' } },
      { ...reference, target: { ...reference.target, model_identity: '' } },
      { ...reference, target: { ...reference.target, output_policy: '' } },
      { ...reference, target: { ...reference.target, run: '/different-run' } },
    ]) {
      await writeFile(config.qualityReference!, JSON.stringify(invalid));
      const status = await observe(config, active, noGpu, now);
      expect(status.quality_action).toBe('unverified');
      expect(status.quality?.prior_best).toBeNull();
      expect(status.quality?.error).toContain('quality reference requires');
    }
  });

  test('CLI quality opt-in is explicit and carried into generated observer units', async () => {
    const { config } = await qualityFixture();
    const args = argumentsFor(['--once', '--unit', config.unit, '--run', config.run,
      '--quality-reference', config.qualityReference!]);
    expect(args.config?.qualityReference).toBe(config.qualityReference);
    expect(userUnits(config, '/fixture/heartbeat.ts', '/fixture/bun').service).toContain('"--quality-reference"');
    delete config.qualityReference;
    expect(userUnits(config, '/fixture/heartbeat.ts', '/fixture/bun').service).not.toContain('--quality-reference');
  });
});
