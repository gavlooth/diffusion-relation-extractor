import { describe, expect, test } from 'bun:test';
import { argumentsFor, freshnessGraceMs, parseReport, shellQuote, sshArguments, waitForAlert, type Config } from './wait_training_alert';

const epoch = Date.parse('2026-10-28T12:00:00Z');
const remote: Config = { host: 'training-host', report: '/runs/current/heartbeat/latest.json', intervalSeconds: 900 };
const refreshUnit = 'dre-training-heartbeat.service';
function report(health = 'healthy', time = epoch, extra: Record<string, unknown> = {}) {
  return JSON.stringify({ timestamp: new Date(time).toISOString(), unit: 'dre-newv7-candidate.service', health,
    alert: ['failed', 'stalled', 'observer_error'].includes(health), reason: `fixture ${health}`,
    service: { pid: health === 'failed' || health === 'inactive' ? 0 : 123 },
    completed_step: { step: 9600, unix_time: time / 1000 },
    gpu: { available: false, training_process_present: null, devices: [], processes: [] }, ...extra });
}
// Fail closed if a scenario unexpectedly continues; no real clock, sleep, SSH, or timer changes.
async function scenario(samples: (string | Error | ((time: number) => string))[], config = remote) {
  let time = epoch;
  let reads = 0;
  const sleeps: number[] = [];
  const result = await waitForAlert(config, {
    read: async () => {
      const sample = samples[reads++];
      if (sample === undefined) throw new Error('fixture exhausted');
      if (sample instanceof Error) throw sample;
      return typeof sample === 'function' ? sample(time) : sample;
    },
    now: () => time,
    sleep: async ms => { sleeps.push(ms); time += ms; },
  });
  return { result, reads, sleeps, time };
}

describe('terminal assistant notices', () => {
  test('healthy, validation, and starting stay silent until a completed failure notice', async () => {
    const { result, reads, sleeps, time } = await scenario([
      report('starting', epoch, { completed_step: null }),
      time => report('healthy', time),
      time => report('validation_expected', time),
      time => report('failed', time, { reason: 'exit=78; round vector length assertion' }),
    ]);
    expect(reads).toBe(4);
    expect(sleeps).toEqual([900_000, 900_000, 900_000]);
    expect(result).toEqual({ event: 'training_alert', source: 'ssh://training-host/runs/current/heartbeat/latest.json',
      timestamp: new Date(time).toISOString(), report_timestamp: new Date(time).toISOString(), health: 'failed',
      pid: 0, step: 9600, reason: 'failed: exit=78; round vector length assertion' });
  });

  test('unknown GPU state and zero utilization do not override observer health', async () => {
    const { result, reads, sleeps } = await scenario([
      report('healthy', epoch, { gpu: { training_process_present: null, utilization_percent: 0 } }),
      time => report('validation_expected', time, { gpu: null }),
      time => report('inactive', time),
    ]);
    expect(reads).toBe(3);
    expect(sleeps).toHaveLength(2);
    expect(result.event).toBe('training_stopped');
  });

  test('inactive stop ends neutrally without assuming manual causality or polling again', async () => {
    const { result, reads, sleeps } = await scenario([report('inactive')]);
    expect(result).toMatchObject({ event: 'training_stopped', health: 'inactive', pid: 0, step: 9600 });
    expect(reads).toBe(1);
    expect(sleeps).toEqual([]);
  });

  for (const health of ['failed', 'stalled', 'observer_error']) {
    test(`${health} terminates immediately`, async () => {
      const { result, sleeps } = await scenario([report(health)]);
      expect(result.event).toBe('training_alert');
      expect(sleeps).toEqual([]);
    });
  }

  for (const action of ['alert', 'stop', 'unverified']) {
    test(`healthy service delivers quality ${action} without losing progress or polling again`, async () => {
      const reason = action === 'unverified' ? 'native54 identity mismatch' : 'native54 recall below approved reference';
      const { result, reads, sleeps } = await scenario([report('healthy', epoch, {
        alert: true, quality_action: action, quality: { reason },
      })]);
      expect(result).toMatchObject({ event: 'training_alert', health: 'healthy', pid: 123,
        step: 9600, reason: `healthy: quality_${action}: ${reason}` });
      expect(reads).toBe(1);
      expect(sleeps).toEqual([]);
    });
  }

  test('a recovered latest score cannot hide an earlier quality alert in the same observer record', async () => {
    const { result, sleeps } = await scenario([report('healthy', epoch, {
      alert: true, quality_action: 'none', quality: { reason: 'baseline passed' },
      quality_events: [{ action: 'alert', reason: 'earlier native54 recall was below reference' },
        { action: 'none', reason: 'baseline passed' }],
    })]);
    expect(result.reason).toBe('healthy: quality_alert: earlier native54 recall was below reference');
    expect(sleeps).toEqual([]);
  });

  test('awaiting the first qualified quality event stays silent but a suppressed stop is malformed', async () => {
    const waiting = report('healthy', epoch, { quality_action: 'unverified', quality: { reason: 'awaiting native54' } });
    const { reads } = await scenario([waiting, report('inactive')]);
    expect(reads).toBe(2);
    expect(() => parseReport(report('healthy', epoch, { quality_action: 'stop', quality: { reason: 'recall fell' } }))).toThrow();
  });

  test('stale means strictly more than two intervals plus explicit 60-second grace', async () => {
    const limit = 2 * remote.intervalSeconds * 1000 + freshnessGraceMs;
    const { result, reads, sleeps } = await scenario([report('healthy', epoch - limit), report('healthy', epoch - limit)]);
    expect(reads).toBe(2);
    expect(sleeps).toEqual([900_000]);
    expect(result.event).toBe('training_alert');
    expect(result.step).toBe(9600);
  });

  test('stale inactive report cannot hide a dead heartbeat observer', async () => {
    const { result, sleeps } = await scenario([report('inactive', epoch - 1_860_001)]);
    expect(result.event).toBe('training_alert');
    expect(sleeps).toEqual([]);
  });

  test('future timestamp beyond explicit clock-skew grace is malformed', async () => {
    const { result } = await scenario([report('healthy', epoch + freshnessGraceMs + 1)]);
    expect(result.event).toBe('training_alert');
  });

  test('missing report and SSH/refresh failures surface immediately without retry', async () => {
    for (const error of [new Error('ENOENT'), new Error('ssh exited 255'), new Error('observer start failed')]) {
      const { result, reads, sleeps } = await scenario([error], { ...remote, refreshUnit });
      expect(result).toMatchObject({ event: 'training_alert', health: null, pid: null, step: null });
      expect(reads).toBe(1);
      expect(sleeps).toEqual([]);
    }
    expect((await scenario([new Error('ENOENT')])).result.event).toBe('training_alert');
  });

  test('last validated progress remains available when the next read fails', async () => {
    const { result } = await scenario([report(), new Error('connection closed')]);
    expect(result).toMatchObject({ event: 'training_alert', health: 'healthy', pid: 123, step: 9600,
      report_timestamp: new Date(epoch).toISOString() });
  });

  test('heartbeat/training identity collision is rejected', async () => {
    const { result, sleeps } = await scenario([report('healthy', epoch, { unit: refreshUnit })], { ...remote, refreshUnit });
    expect(result.event).toBe('training_alert');
    expect(sleeps).toEqual([]);
  });

  test('expected training identity is checked without using the reported unit as a command', async () => {
    const config = { ...remote, refreshUnit, trainingUnit: 'dre-newv7-candidate.service' };
    for (const unit of ['other-training.service', undefined, 'bad; touch /tmp/nope']) {
      const { result, sleeps } = await scenario([report('healthy', epoch, { unit })], config);
      expect(result.event).toBe('training_alert');
      expect(sleeps).toEqual([]);
    }
    const { result } = await scenario([report('failed')], config);
    expect(result.event).toBe('training_alert');
  });

});

describe('untrusted report validation', () => {
  const invalid = [
    '', '{"timestamp":', 'null', '[]', '{}',
    report('healthy', epoch, { timestamp: 'yesterday' }),
    report('healthy', epoch, { timestamp: '2026-99-99T00:00:00Z' }),
    report('unknown'), report('healthy', epoch, { alert: 'false' }),
    report('healthy', epoch, { alert: true }), report('failed', epoch, { alert: false }),
    report('healthy', epoch, { service: { pid: -1 } }),
    report('healthy', epoch, { service: null }),
    report('healthy', epoch, { completed_step: undefined }),
    report('healthy', epoch, { completed_step: 9600 }),
    report('healthy', epoch, { completed_step: { step: '9600' } }),
    report('healthy', epoch, { completed_step: { step: 1.5 } }),
    report('healthy', epoch, { reason: '' }),
  ];
  test('partial, invalid, and structurally malformed input each produce one immediate notice', async () => {
    for (const text of invalid) {
      const { result, reads, sleeps } = await scenario([text]);
      expect(result.event).toBe('training_alert');
      expect(reads).toBe(1);
      expect(sleeps).toEqual([]);
    }
  });
  test('starting can lack a completed step and alert reasons stay short and single-line', () => {
    expect(parseReport(report('starting', epoch, { completed_step: null })).step).toBeNull();
    const parsed = parseReport(report('failed', epoch, { reason: '\nfailed\u0000\t' + 'x'.repeat(1000) }));
    expect(parsed.reason.length).toBeLessThanOrEqual(240);
    expect(parsed.reason).not.toMatch(/[\x00-\x1f\x7f]/);
  });
  test('oversized input fails closed', () => {
    expect(() => parseReport(report('failed', epoch, { reason: 'x'.repeat(1024 * 1024) }))).toThrow();
  });
});

describe('command boundary', () => {
  test('line breaks in shell arguments are rejected', () => {
    expect(() => shellQuote('a\nb')).toThrow();
  });

  test('training units and ambiguous identities cannot be refreshed', () => {
    expect(() => sshArguments({ ...remote, refreshUnit: 'dre-newv7-candidate.service' })).toThrow();
    expect(() => argumentsFor(['--host', 'training-host', '--report', remote.report!, '--refresh-unit', 'dre-newv7-candidate.service'])).toThrow();
    expect(() => argumentsFor(['--host', 'training-host', '--report', remote.report!, '--refresh-unit', refreshUnit])).toThrow();
    expect(() => argumentsFor(['--host', 'training-host', '--report', remote.report!, '--refresh-unit', refreshUnit,
      '--training-unit', refreshUnit])).toThrow();
    expect(() => argumentsFor(['--host', 'training-host', '--report', remote.report!, '--training-unit', 'bad;unit.service'])).toThrow();
  });

  test('invalid SSH destinations, paths, modes, intervals, and duplicate flags are rejected', () => {
    for (const host of ['-oProxyCommand=bad', 'host; touch /tmp/nope', 'host\nother', 'ssh://host', 'user@-bad', 'a/b']) {
      expect(() => argumentsFor(['--host', host, '--report', remote.report!])).toThrow();
    }
    for (const path of ['relative.json', '/', '/run/../latest.json', '/run/./latest.json', '/run/latest\n.json']) {
      expect(() => argumentsFor(['--host', 'training-host', '--report', path])).toThrow();
    }
    for (const interval of ['0', '-1', 'NaN', 'Infinity', '2147484']) {
      expect(() => argumentsFor(['--input', '/tmp/report.json', '--interval-seconds', interval])).toThrow();
    }
    expect(() => argumentsFor(['--input', '/tmp/report.json', '--host', 'training-host'])).toThrow();
    expect(() => argumentsFor(['--input', '/tmp/report.json', '--refresh-unit', refreshUnit])).toThrow();
    expect(() => argumentsFor(['--input', '/tmp/report.json', '--input', '/tmp/other.json'])).toThrow();
    expect(() => argumentsFor(['--host', 'training-host'])).toThrow();
    expect(() => argumentsFor(['--unexpected', 'value'])).toThrow();
  });
});
