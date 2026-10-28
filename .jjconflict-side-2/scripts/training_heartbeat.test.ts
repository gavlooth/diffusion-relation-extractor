import { afterEach, describe, expect, test } from 'bun:test';
import { appendFile, mkdir, mkdtemp, readFile, rename, rm, stat, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { argumentsFor, decide, matchGpuProcesses, observe, parseService, readMetrics, type Config, type Gpu, type Memory, type Service } from './training_heartbeat';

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
