#!/usr/bin/env bun
// Session-owned waiter: its terminal output is delivered by functions.bash async completion.
import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { posix, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { promisify } from 'node:util';

const exec = promisify(execFile);
export const freshnessGraceMs = 60_000; // Allow timer scheduling/SSH latency beyond two check intervals.
const maxReportBytes = 1024 * 1024;
const observerUnit = 'dre-training-heartbeat.service';
const healthyStates = ['healthy', 'validation_expected', 'starting'];
const failedStates = ['failed', 'stalled', 'observer_error'];
type Row = Record<string, unknown>;
export type Config = { host?: string; report?: string; input?: string; refreshUnit?: string; trainingUnit?: string; intervalSeconds: number };
type Report = {
  timestamp: string; time: number; health: string; alert: boolean; reason: string;
  pid: number; step: number | null; unit: string | null;
};
export type Notice = {
  event: 'training_alert' | 'training_stopped'; source: string; timestamp: string;
  report_timestamp: string | null; health: string | null; pid: number | null; step: number | null;
  reason: string;
};
export type Reader = { read: () => Promise<string>; now: () => number; sleep: (ms: number) => Promise<void> };

export function argumentsFor(argv: string[]): Config {
  const values = new Map<string, string>();
  const flags = ['--host', '--report', '--input', '--interval-seconds', '--refresh-unit', '--training-unit'];
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const value = argv[++i];
    if (!flags.includes(flag) || values.has(flag) || !value || value.startsWith('--') || /[\x00-\x1f\x7f]/.test(value)) {
      throw new Error('invalid, duplicate, or incomplete argument; use --help');
    }
    values.set(flag, value);
  }
  const intervalSeconds = Number(values.get('--interval-seconds') ?? 900);
  if (!Number.isFinite(intervalSeconds) || intervalSeconds <= 0 || intervalSeconds * 1000 > 2_147_483_647) {
    throw new Error('interval-seconds must be positive and fit a timer');
  }
  const input = values.get('--input');
  const host = values.get('--host');
  const report = values.get('--report');
  const refreshUnit = values.get('--refresh-unit');
  const trainingUnit = values.get('--training-unit');
  if (trainingUnit && (!/^[A-Za-z0-9_@.:-]+\.service$/.test(trainingUnit) || trainingUnit.startsWith('-'))) {
    throw new Error('--training-unit must be a systemd service name');
  }
  if (refreshUnit && refreshUnit !== observerUnit) throw new Error('--refresh-unit only permits dre-training-heartbeat.service');
  if (refreshUnit && (!trainingUnit || trainingUnit === refreshUnit)) {
    throw new Error('--refresh-unit requires a distinct --training-unit expected identity');
  }
  if (input) {
    if (host || report || refreshUnit || trainingUnit) throw new Error('--input cannot be combined with SSH options');
    return { input: resolve(input), intervalSeconds };
  }
  // A destination is data, never an ssh option, shell expression, URL, or arbitrary ssh command.
  if (!host || !/^(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(host)) {
    throw new Error('--host must be an SSH alias or hostname, optionally user@host');
  }
  if (!report || !posix.isAbsolute(report) || report.endsWith('/') || report.split('/').some(part => part === '.' || part === '..')) {
    throw new Error('--report must be an absolute remote file path without dot segments');
  }
  return { host, report, refreshUnit, trainingUnit, intervalSeconds };
}

export function shellQuote(value: string): string {
  if (/[\x00-\x1f\x7f]/.test(value)) throw new Error('shell argument contains control characters');
  return "'" + value.replaceAll("'", "'\\''") + "'";
}
export function sshArguments(config: Config): string[] {
  if (config.refreshUnit && config.refreshUnit !== observerUnit) throw new Error('refusing to start a non-observer unit');
  const command = `cat -- ${shellQuote(config.report!)}`;
  return ['-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ConnectionAttempts=1',
    '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', '--', config.host!,
    config.refreshUnit ? `systemctl --user start -- ${shellQuote(observerUnit)} && ${command}` : command];
}
function object(value: unknown): value is Row {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
function nonnegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}
function concise(value: string): string {
  return value.replace(/[\x00-\x1f\x7f]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 240);
}
export function parseReport(text: string): Report {
  if (Buffer.byteLength(text) > maxReportBytes) throw new Error('report exceeds 1 MiB');
  let row: unknown;
  try { row = JSON.parse(text); }
  catch { throw new Error('report is not complete JSON'); }
  if (!object(row)) throw new Error('report must be an object');
  if (typeof row.timestamp !== 'string' || !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,3})?(?:Z|[+-]\d\d:\d\d)$/.test(row.timestamp) || !Number.isFinite(Date.parse(row.timestamp))) {
    throw new Error('invalid report timestamp');
  }
  if (typeof row.health !== 'string' || ![...healthyStates, ...failedStates, 'inactive'].includes(row.health)) {
    throw new Error('invalid report health');
  }
  const qualityEvents = Array.isArray(row.quality_events) ? row.quality_events.filter(object).toReversed() : [];
  const qualitySignals = [
    ...(object(row.quality) ? [{ action: row.quality_action, reason: row.quality.reason }] : []),
    ...qualityEvents,
  ];
  const qualitySignal = qualitySignals.find(signal => ['alert', 'stop', 'unverified'].includes(String(signal.action)) &&
    typeof signal.reason === 'string' && concise(signal.reason));
  const failed = failedStates.includes(row.health);
  if (typeof row.alert !== 'boolean' || failed && !row.alert ||
    row.alert && !failed && !qualitySignal ||
    !row.alert && qualitySignal && ['alert', 'stop'].includes(String(qualitySignal.action))) {
    throw new Error('invalid or inconsistent report alert');
  }
  if (typeof row.reason !== 'string' || !concise(row.reason)) throw new Error('invalid report reason');
  if (!object(row.service) || !nonnegativeInteger(row.service.pid)) throw new Error('invalid report service.pid');
  let step: number | null = null;
  if (row.completed_step !== null) {
    if (!object(row.completed_step) || !nonnegativeInteger(row.completed_step.step)) throw new Error('invalid report completed_step');
    step = row.completed_step.step;
  }
  const reason = row.alert && !failed && qualitySignal
    ? `quality_${qualitySignal.action}: ${qualitySignal.reason}` : row.reason;
  return { timestamp: row.timestamp, time: Date.parse(row.timestamp), health: row.health, alert: row.alert,
    reason: concise(reason), pid: row.service.pid, step, unit: typeof row.unit === 'string' ? row.unit : null };
}

export function sourceFor(config: Config): string {
  return config.input ? `file://${config.input}` : `ssh://${config.host}${config.report}`;
}
function notice(config: Config, now: number, report: Report | null, reason: string, stopped = false): Notice {
  return { event: stopped ? 'training_stopped' : 'training_alert', source: sourceFor(config), timestamp: new Date(now).toISOString(),
    report_timestamp: report?.timestamp ?? null, health: report?.health ?? null,
    pid: report?.pid ?? null, step: report?.step ?? null, reason };
}

export async function waitForAlert(config: Config, reader: Reader): Promise<Notice> {
  let lastReport: Report | null = null;
  for (;;) {
    let text: string;
    try { text = await reader.read(); }
    catch { return notice(config, reader.now(), lastReport, config.refreshUnit
      ? 'observer_unreachable: heartbeat refresh or report read failed'
      : 'report_unreachable: cannot read existing heartbeat report'); }
    let report: Report;
    try { report = parseReport(text); }
    catch (error) { return notice(config, reader.now(), lastReport, `report_malformed: ${(error as Error).message}`); }
    if (config.refreshUnit && report.unit === config.refreshUnit) {
      return notice(config, reader.now(), report, 'observer_error: refusing heartbeat/training unit identity collision');
    }
    if (config.trainingUnit && report.unit !== config.trainingUnit) {
      return notice(config, reader.now(), report, 'observer_error: report training unit does not match --training-unit');
    }
    lastReport = report;
    const now = reader.now();
    const age = now - report.time;
    if (age < -freshnessGraceMs) return notice(config, now, report, 'report_malformed: heartbeat timestamp is more than 60 seconds in the future');
    if (age > 2 * config.intervalSeconds * 1000 + freshnessGraceMs) {
      return notice(config, now, report, `heartbeat_stale: age ${Math.floor(age / 1000)}s exceeds two intervals plus 60s grace`);
    }
    if (report.alert) return notice(config, now, report, `${report.health}: ${report.reason}`);
    if (report.health === 'inactive') {
      return notice(config, now, report, `training_stopped: ${report.reason}; cause unconfirmed; inspect user intent/journal before any resume`, true);
    }
    // GPU absence/unknown utilization is not a second health oracle. Trust the observer's decision.
    await reader.sleep(config.intervalSeconds * 1000);
  }
}

async function main() {
  if (Bun.argv.slice(2).length === 1 && Bun.argv[2] === '--help') {
    console.log('Usage: bun scripts/wait_training_alert.ts --host SSH_HOST --report /absolute/heartbeat/latest.json [--interval-seconds 900] [--training-unit TRAINING.service --refresh-unit dre-training-heartbeat.service]\n' +
      'Local delivery smoke: bun scripts/wait_training_alert.ts --input LOCAL_REPORT.json [--interval-seconds 0.01]\n' +
      'Default: read existing reports. --refresh-unit starts ONLY the fixed observer oneshot, then reads its atomic report.\n' +
      'Never changes a timer/trainer. Healthy checks are silent. The observer remains independently timer-driven.\n' +
      'One terminal JSON notice: training_alert exits 1; training_stopped exits 0, ends the wait, and requires intent/journal inspection before any resume.\n' +
      'Run with functions.bash async:true, timeout:0 for owning-session completion delivery.\n' +
      'No closed-session wake-up, model call, automatic repair, or persistent delivery guarantee; rearm after handling.');
    return;
  }
  const config = argumentsFor(Bun.argv.slice(2));
  const result = await waitForAlert(config, {
    read: config.input ? () => readFile(config.input!, 'utf8') : async () => {
      const { stdout } = await exec('ssh', sshArguments(config), { timeout: config.refreshUnit ? 330_000 : 30_000, maxBuffer: maxReportBytes, encoding: 'utf8' });
      return stdout;
    },
    now: Date.now,
    sleep,
  });
  console.log(JSON.stringify(result));
  process.exitCode = result.event === 'training_stopped' ? 0 : 1;
}
if (import.meta.main) main().catch(error => {
  console.log(JSON.stringify({ event: 'training_alert', source: 'configuration', timestamp: new Date().toISOString(),
    report_timestamp: null, health: null, pid: null, step: null, reason: `waiter_error: ${concise(String(error))}` }));
  process.exitCode = 1;
});
