#!/usr/bin/env bun
// Read-only local observer. --install writes user units; only explicit systemctl commands enable them.
import { execFile } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { appendFile, mkdir, open, readFile, rename, stat, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { promisify } from 'node:util';

const exec = promisify(execFile);
const minute = 60_000;
type Row = Record<string, unknown>;
type Sample = { step: number; unix_time: number | null; tokens?: number | null; consumed_tokens?: number | null; f1?: number | null };
type Cursor = { device: number; inode: number; offset: number; tail: string };
const native54Identity = 'f1c5eab7678be85f9b423a24c03ce74c0cbd46f458d20d0333862c0f5dc2a8d7';
// This is the production digest of ordered native + checked records, including duplicate
// occurrences. It is NOT the diagnostic fingerprint of rows + tokenizer + shard bytes.
// Historical native54 has 54 row occurrences (53 unique record hashes); a
// deduplicated 53-row evaluation cannot use this reference even with 287 gold.
// Approval is an externally reviewed, run-specific reference, not inferred from a
// checkpoint filename. model_identity is stable architecture/config identity,
// while policy_sha256 is the existing posterior-policy digest. Producer evals
// must independently attest model_identity, output_policy and run.
// Changing approval/target explicitly starts a fresh quality history at the current
// cursor; process restarts, log rotation and checkpoint-path changes do not.
export type RecallReference = {
  version: 1; approval: string;
  source: { tp: 28; fp: 14; fn: 259; gold: 287; validation_identity: string;
    identity_schema: 'production_ordered_native_plus_checked_records_v1'; native_documents: 54 };
  target: { run: string; metrics: string; model_identity: string; output_policy: string;
    policy_sha256: string; mode: 'proposed_entities' };
};
type RecallResult = { step: number; unix_time: number | null; tp: number; fp: number; fn: number; recall: number };
type QualityEvent = {
  step: number | null; unix_time: number | null; verified: boolean; action: 'none' | 'alert' | 'stop' | 'unverified';
  reason: string; required_fields: string[]; result?: RecallResult; prior_best?: RecallResult | null;
};
type QualityMemory = {
  reference_key: string; prior_best?: RecallResult; last_step?: number;
  decision?: QualityEvent; first_alert?: QualityEvent; stop?: QualityEvent;
};
export type Memory = {
  version: 1; key: string; cursor?: Cursor; step?: Sample; validation?: Sample;
  evaluation_interval?: number; throughput_only?: boolean; resume_step?: number;
  last_activity?: number;
  observed_since: number; process_id?: number; process_started?: string;
  quality?: QualityMemory;
};
export type Config = {
  unit: string; run: string; output: string; metrics: string; checkpoint: string;
  stallMinutes: number; validationMinutes: number; qualityReference?: string;
};
export type Service = {
  available: boolean; active: string; sub: string; pid: number; result: string;
  exit_code: string; exit_status: number | null; started: string; control_group: string; error?: string;
};
export type Gpu = { available: boolean; devices: Row[]; processes: Row[]; error?: string };
function number(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}
function timestamp(row: Row): number | null {
  const time = number(row.unix_time);
  return time === null ? null : time * 1000;
}

function field(row: Row, path: string): unknown {
  let value: unknown = row;
  for (const key of path.split('.')) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
    value = (value as Row)[key];
  }
  return value;
}
export function recallReference(value: unknown, config: Config): RecallReference {
  const ref = value as RecallReference;
  if (ref?.version !== 1 || typeof ref.approval !== 'string' || !ref.approval.trim() ||
    ref.source?.tp !== 28 || ref.source.fp !== 14 || ref.source.fn !== 259 || ref.source.gold !== 287 ||
    ref.source.validation_identity !== native54Identity || ref.source.native_documents !== 54 ||
    ref.source.identity_schema !== 'production_ordered_native_plus_checked_records_v1' ||
    ref.target?.run !== config.run || ref.target.metrics !== config.metrics ||
    ref.target.mode !== 'proposed_entities' ||
    ![ref.target.model_identity, ref.target.output_policy].every(value => typeof value === 'string' && value.trim()) ||
    !/^[a-f0-9]{64}$/.test(ref.target.policy_sha256)) {
    throw new Error('quality reference requires explicit approval, historical native54 counts/identity schema, and matching run/metrics/model/policy/mode bindings');
  }
  return ref;
}
function qualityEvent(memory: Memory, event: QualityEvent, events: QualityEvent[]) {
  const quality = memory.quality!;
  quality.decision = event;
  if (['alert', 'stop'].includes(event.action) && !quality.first_alert) quality.first_alert = event;
  if (event.action === 'stop' && !quality.stop) quality.stop = event;
  events.push(event);
}
function acceptQuality(memory: Memory, row: Row, ref: RecallReference, events: QualityEvent[]) {
  if (row.kind !== 'eval') return;
  const quality = memory.quality!;
  const step = number(row.step);
  const unix_time = number(row.unix_time);
  const required: string[] = [];
  const expect = (path: string, expected: unknown) => {
    if (field(row, path) !== expected) required.push(path);
  };
  // These event identities must come from the producer. Reference approval alone
  // cannot establish which model, output policy or run produced an evaluation.
  expect('model_identity', ref.target.model_identity);
  expect('output_policy', ref.target.output_policy);
  expect('run', ref.target.run);
  expect('validation_identity', ref.source.validation_identity);
  expect('native_validation_documents', 54);
  expect('metrics.documents', 54);
  expect('metrics.evaluation_role', 'native_validation');
  expect('metrics.selection_eligible', true);
  expect('metrics.selection_mode', ref.target.mode);
  expect('metrics.selected_posterior_policy_sha256', ref.target.policy_sha256);
  const mode = `metrics.modes.${ref.target.mode}`;
  expect(`${mode}.posterior_policy_sha256`, ref.target.policy_sha256);
  if (step === null || !Number.isSafeInteger(step) || step < 0) required.push('step');
  const counts = field(row, `${mode}.counts`);
  const validCounts = Array.isArray(counts) && counts.length === 3 &&
    counts.every(value => Number.isSafeInteger(value) && value >= 0) && counts[0] + counts[2] === 287;
  if (!validCounts) required.push(`${mode}.counts`);
  if (validCounts) {
    const recall = counts[0] / 287;
    // Counts define recall; contradictory reported metrics do not qualify.
    expect(`${mode}.metrics.recall`, recall);
    const primary = field(row, 'metrics.counts');
    if (!Array.isArray(primary) || primary.length !== 3 || primary.some((value, i) => value !== counts[i])) required.push('metrics.counts');
  }
  if (required.length) {
    qualityEvent(memory, { step, unix_time, verified: false, action: 'unverified',
      reason: 'native54 recall unverified: missing or inconsistent identity/counts', required_fields: required }, events);
    return;
  }
  // Rotation can replay earlier results. Never reinterpret them as a new decline.
  if (quality.last_step !== undefined && step! <= quality.last_step) return;
  const [tp, fp, fn] = counts as number[];
  const result: RecallResult = { step: step!, unix_time, tp, fp, fn, recall: tp / 287 };
  const prior = quality.prior_best ?? null;
  const belowSource = tp < ref.source.tp;
  const stop = belowSource && prior !== null && tp < prior.tp;
  qualityEvent(memory, { step, unix_time, verified: true,
    action: stop ? 'stop' : belowSource ? 'alert' : 'none',
    reason: stop ? 'STOP RECOMMENDATION: native54 recall is below source baseline and prior best compatible natural validation' :
      belowSource ? 'native54 recall below source baseline; no decline below prior best' : 'native54 source recall baseline passed',
    required_fields: [], result, prior_best: prior }, events);
  if (!prior || tp > prior.tp) quality.prior_best = result;
  quality.last_step = step!;
}
function accept(memory: Memory, row: Row, reference?: RecallReference, events: QualityEvent[] = []) {
  const time = timestamp(row);
  const step = number(row.step);
  if (row.kind === 'start') {
    const options = row.options as Row | undefined;
    memory.evaluation_interval = number(options?.eval_interval) ?? undefined;
    memory.throughput_only = options?.throughput_only === true;
    memory.resume_step = number(row.resume_step) ?? undefined;
  }
  // Only the trainer's post-optimizer `step` event represents a completed training update.
  if (row.kind === 'step' && step !== null) {
    memory.step = { step, unix_time: time === null ? null : time / 1000, tokens: number(row.tokens), consumed_tokens: number(row.consumed_tokens) };
  }
  if (row.kind === 'eval' && step !== null) {
    memory.validation = { step, unix_time: time === null ? null : time / 1000, f1: number(row.f1) };
  }
  if (['step', 'eval', 'diagnostics'].includes(String(row.kind)) && time !== null) memory.last_activity = time;
  if (reference) acceptQuality(memory, row, reference, events);
}

// Read complete JSONL records in fixed chunks. Leave a partial final record on disk, not in state.
// A short byte suffix detects copy-truncate-and-regrow as well as inode replacement/ordinary truncation.
export async function readMetrics(path: string, memory: Memory, reference?: RecallReference, events: QualityEvent[] = []) {
  let file;
  try { file = await open(path, 'r'); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { available: false, bytes_read: 0, invalid_lines: 0, rotated: false };
    throw error;
  }
  try {
    const info = await file.stat();
    const old = memory.cursor;
    let rotated = !!old && (old.device !== info.dev || old.inode !== info.ino || info.size < old.offset);
    if (old && !rotated && old.offset > 0) {
      const expected = Buffer.from(old.tail, 'hex');
      const actual = Buffer.alloc(expected.length);
      const result = await file.read(actual, 0, actual.length, old.offset - actual.length);
      rotated = result.bytesRead !== actual.length || !actual.equals(expected);
    }
    if (rotated) {
      delete memory.step;
      delete memory.validation;
      delete memory.last_activity;
      delete memory.evaluation_interval;
      delete memory.throughput_only;
      delete memory.resume_step;
    }
    const begin = old && !rotated ? old.offset : 0;
    let position = begin;
    let offset = begin;
    let pending = Buffer.alloc(0);
    let invalid = 0;
    const chunk = Buffer.alloc(64 * 1024);
    while (position < info.size) {
      const { bytesRead } = await file.read(chunk, 0, Math.min(chunk.length, info.size - position), position);
      if (!bytesRead) break;
      position += bytesRead;
      const data = Buffer.concat([pending, chunk.subarray(0, bytesRead)]);
      let start = 0;
      for (let end = data.indexOf(10); end !== -1; end = data.indexOf(10, start)) {
        const line = data.subarray(start, end).toString('utf8').trim();
        if (line) {
          try {
            const row = JSON.parse(line);
            if (!row || typeof row !== 'object' || Array.isArray(row)) invalid++;
            else accept(memory, row, reference, events);
          } catch { invalid++; }
        }
        offset += end + 1 - start;
        start = end + 1;
      }
      pending = Buffer.from(data.subarray(start));
    }
    const tail = Buffer.alloc(Math.min(64, offset));
    await file.read(tail, 0, tail.length, offset - tail.length);
    memory.cursor = { device: info.dev, inode: info.ino, offset, tail: tail.toString('hex') };
    return { available: true, bytes_read: position - begin, invalid_lines: invalid, rotated };
  } finally { await file.close(); }
}

export function parseService(text: string): Service {
  const fields = Object.fromEntries(text.split('\n').filter(line => line.includes('=')).map(line => {
    const equals = line.indexOf('=');
    return [line.slice(0, equals), line.slice(equals + 1)];
  }));
  return { available: !!fields.ActiveState && fields.LoadState !== 'not-found', active: fields.ActiveState ?? 'unknown',
    sub: fields.SubState ?? 'unknown', pid: Number(fields.MainPID) || 0, result: fields.Result ?? '',
    exit_code: fields.ExecMainCode ?? '', exit_status: fields.ExecMainStatus === undefined ? null : Number(fields.ExecMainStatus),
    started: fields.ExecMainStartTimestamp ?? '', control_group: fields.ControlGroup ?? '',
    ...(fields.LoadState === 'not-found' ? { error: 'training unit not found' } : {}) };
}
export async function readService(unit: string): Promise<Service> {
  try {
    const { stdout } = await exec('systemctl', ['--user', 'show', unit, '--no-pager',
      '--property=LoadState,ActiveState,SubState,MainPID,Result,ExecMainCode,ExecMainStatus,ExecMainStartTimestamp,ControlGroup'], { timeout: 10_000, maxBuffer: 1024 * 1024 });
    return parseService(stdout);
  } catch (error) {
    return { available: false, active: 'unknown', sub: 'unknown', pid: 0, result: '', exit_code: '', exit_status: null,
      started: '', control_group: '', error: String(error) };
  }
}
export async function readGpu(): Promise<Gpu> {
  const queries = [
    ['--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total', ['uuid', 'name', 'utilization_percent', 'memory_used_mib', 'memory_total_mib']],
    ['--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory', ['gpu_uuid', 'pid', 'name', 'memory_used_mib']],
  ] as const;
  const rows = await Promise.all(queries.map(async ([query, keys]) => {
    try {
      const { stdout } = await exec('nvidia-smi', [query, '--format=csv,noheader,nounits'], { timeout: 10_000, maxBuffer: 1024 * 1024 });
      const rows: Row[] = stdout.trim().split('\n').filter(Boolean).map(line =>
        Object.fromEntries(line.split(',').map((value, index) => [keys[index], value.trim()])));
      return { rows };
    } catch (error) { return { rows: [], error: String(error) }; }
  }));
  return { available: !rows[0].error, devices: rows[0].rows, processes: rows[1].rows,
    ...(rows.some(row => row.error) ? { error: rows.map(row => row.error).filter(Boolean).join('; ') } : {}) };
}

export function decide(config: Config, memory: Memory, service: Service, now: number) {
  if (!service.available) return { health: 'observer_error', alert: true, reason: service.error ?? 'cannot inspect training service' };
  if (service.active === 'failed' || (service.active === 'inactive' && service.result && service.result !== 'success')) {
    return { health: 'failed', alert: true, reason: `training service ${service.active}/${service.sub}; result=${service.result}; exit=${service.exit_status}` };
  }
  if (service.active === 'inactive' || service.active === 'deactivating') {
    return { health: 'inactive', alert: false, reason: `training service ${service.active}/${service.sub}; stopped or not started, no restart requested` };
  }
  if (service.active !== 'active') return { health: 'starting', alert: false, reason: `training service ${service.active}/${service.sub}` };
  if (service.pid === 0) return { health: 'failed', alert: true, reason: 'active training service has no main process' };
  const step = memory.step;
  const since = Math.max(memory.observed_since, memory.last_activity ?? 0);
  const quiet = Math.max(0, now - since);
  // The trainer has no validation-start event. Report the scheduled wait as an inference, not proof.
  const interval = memory.evaluation_interval;
  const validationExpected = !memory.throughput_only && !!interval && (
    (step !== undefined && step.step % interval === 0 &&
      (memory.validation === undefined || (step.unix_time ?? 0) > (memory.validation.unix_time ?? 0))) ||
    (step === undefined && memory.resume_step === 0 && memory.validation === undefined));
  const limit = (validationExpected ? config.validationMinutes : config.stallMinutes) * minute;
  if (quiet >= limit) return { health: 'stalled', alert: true,
    reason: `no completed training/validation progress for ${Math.floor(quiet / minute)} minutes${validationExpected ? ' (scheduled validation grace expired)' : ''}` };
  if (validationExpected) return { health: 'validation_expected', alert: false,
    reason: 'scheduled validation inferred from completed step and evaluation interval; longer progress grace applies' };
  return { health: step ? 'healthy' : 'starting', alert: false,
    reason: step ? 'completed training progress is within the configured interval' : 'initial sample; waiting for first completed training update' };
}

export async function atomicJson(path: string, value: unknown) {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.${randomUUID()}.tmp`;
  await writeFile(temporary, JSON.stringify(value) + '\n', { mode: 0o600 });
  await rename(temporary, path);
}
// systemd may supervise a separate GPU child. Match the whole service cgroup, not just MainPID.
export async function matchGpuProcesses(service: Service, gpu: Gpu, procRoot = '/proc') {
  const matched: number[] = [];
  if (!gpu.available || gpu.error) return { training_process_present: null, matched_training_pids: matched };
  let unknown = false;
  for (const process of gpu.processes) {
    const pid = Number(process.pid);
    if (!Number.isSafeInteger(pid) || pid <= 0) continue;
    if (pid === service.pid) { matched.push(pid); continue; }
    if (!service.control_group || service.control_group === '/') { unknown = true; continue; }
    try {
      const groups = await readFile(join(procRoot, String(pid), 'cgroup'), 'utf8');
      if (groups.split('\n').some(line => {
        const path = line.slice(line.indexOf(':', line.indexOf(':') + 1) + 1);
        return path === service.control_group || path.startsWith(service.control_group + '/');
      })) matched.push(pid);
    } catch { unknown = true; } // Process exit/permissions must not become proof of missing GPU work.
  }
  return { training_process_present: matched.length > 0 ? true : unknown ? null : false, matched_training_pids: matched };
}

export async function observe(config: Config, service: Service, gpu: Gpu, now = Date.now()) {
  await mkdir(config.output, { recursive: true });
  const key = JSON.stringify([config.unit, config.run, config.metrics, config.checkpoint]);
  const statePath = join(config.output, 'state.json');
  let memory: Memory = { version: 1, key, observed_since: now };
  try {
    const saved = JSON.parse(await readFile(statePath, 'utf8')) as Memory;
    if (saved.version === 1 && saved.key === key) memory = saved;
    else if (saved.version === 1 && JSON.parse(saved.key)[1] === config.run) memory.quality = saved.quality;
  } catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error; }
  const initial = memory.process_id === undefined;
  if (initial || memory.process_id !== service.pid || memory.process_started !== service.started) memory.observed_since = now;
  memory.process_id = service.pid;
  memory.process_started = service.started;
  const errors: string[] = [];
  const qualityEvents: QualityEvent[] = [];
  let reference: RecallReference | undefined;
  let referenceError: string | undefined;
  if (config.qualityReference) {
    try {
      reference = recallReference(JSON.parse(await readFile(config.qualityReference, 'utf8')), config);
      const referenceKey = createHash('sha256').update(JSON.stringify([
        reference.version, reference.approval, reference.source.identity_schema, reference.source.validation_identity,
        reference.target.run, reference.target.metrics, reference.target.model_identity, reference.target.output_policy,
        reference.target.policy_sha256, reference.target.mode,
      ])).digest('hex');
      if (memory.quality?.reference_key !== referenceKey) memory.quality = { reference_key: referenceKey };
    } catch (error) { referenceError = String(error); }
  }
  let metrics;
  try {
    metrics = await readMetrics(config.metrics, memory, reference, qualityEvents);
    if (metrics.rotated) memory.observed_since = now;
  }
  catch (error) { errors.push(`metrics: ${error}`); }
  let checkpoint: { path: string; unix_time: number; age_seconds: number } | null = null;
  try {
    // Only stat the committed bundle's resume file; never load its potentially huge loader state.
    const info = await stat(config.checkpoint);
    checkpoint = { path: config.checkpoint, unix_time: info.mtimeMs / 1000, age_seconds: Math.max(0, (now - info.mtimeMs) / 1000) };
  } catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') errors.push(`checkpoint: ${error}`); }
  const processMatch = await matchGpuProcesses(service, gpu);
  const decision = errors.length ? { health: 'observer_error', alert: true, reason: errors.join('; ') } : decide(config, memory, service, now);
  const quality = config.qualityReference ? {
    quality_action: memory.quality?.stop ? 'stop' : referenceError ? 'unverified' : memory.quality?.decision?.action ?? 'unverified',
    quality: { reference: config.qualityReference, source_recall: 28 / 287,
      reference_key: memory.quality?.reference_key ?? null, approved_reference: reference ?? null,
      prior_best: memory.quality?.prior_best ?? null, decision: memory.quality?.decision ?? null,
      first_alert: memory.quality?.first_alert ?? null, stop: memory.quality?.stop ?? null,
      ...(referenceError ? { error: referenceError } : {}),
      rollback_candidate: 'unknown', rollback_reason: 'no verified saved-checkpoint identity and qualified metrics',
      reason: referenceError ?? memory.quality?.stop?.reason ?? memory.quality?.decision?.reason ?? 'awaiting a qualified natural native54 validation' },
    quality_events: qualityEvents,
  } : undefined;
  const status = { timestamp: new Date(now).toISOString(), unix_time: now / 1000, initial_sample: initial,
    unit: config.unit, run: config.run, ...decision, ...(quality ? { ...quality,
      alert: decision.alert || !!referenceError || memory.quality?.decision?.action === 'unverified' ||
        ['alert', 'stop'].includes(quality.quality_action) ||
        qualityEvents.some(event => ['alert', 'stop', 'unverified'].includes(event.action)) } : {}), service, completed_step: memory.step ?? null,
    checkpoint, latest_validation: memory.validation ?? null, gpu: { ...gpu, ...processMatch },
    metrics: { path: config.metrics, ...metrics },
    progress_age_seconds: Math.max(0, (now - Math.max(memory.observed_since, memory.last_activity ?? 0)) / 1000),
    thresholds_minutes: { training: config.stallMinutes, scheduled_validation: config.validationMinutes } };
  // Persist the record before advancing the cursor. A crash may duplicate a sample, never skip it.
  await appendFile(join(config.output, 'heartbeat.jsonl'), JSON.stringify(status) + '\n', { mode: 0o600 });
  await atomicJson(join(config.output, 'latest.json'), status);
  await atomicJson(statePath, memory);
  return status;
}

export function userUnits(config: Config, script: string, bun: string) {
  const quote = (value: string) => '"' + value.replaceAll('\\', '\\\\').replaceAll('"', '\\"').replaceAll('%', '%%').replaceAll('$', '$$') + '"';
  const args = [bun, script, '--once', '--unit', config.unit, '--run', config.run, '--output', config.output,
    '--metrics', config.metrics, '--checkpoint', config.checkpoint, '--stall-minutes', String(config.stallMinutes),
    '--validation-minutes', String(config.validationMinutes)];
  if (config.qualityReference) args.push('--quality-reference', config.qualityReference);
  return {
    service: `[Unit]\nDescription=Training heartbeat observer\n\n[Service]\nType=oneshot\nExecStart=${args.map(quote).join(' ')}\nTimeoutStartSec=5min\nNice=10\nStandardOutput=journal\nStandardError=journal\n`,
    timer: '[Unit]\nDescription=Observe training every 15 minutes\n\n[Timer]\nOnActiveSec=1s\nOnUnitActiveSec=15min\nAccuracySec=1s\nUnit=dre-training-heartbeat.service\n\n[Install]\nWantedBy=timers.target\n',
  };
}

export function argumentsFor(argv: string[]) {
  const values = new Map<string, string>();
  let action = '';
  const flags: Record<string, true> = { '--unit': true, '--run': true, '--output': true, '--metrics': true,
    '--checkpoint': true, '--stall-minutes': true, '--validation-minutes': true, '--unit-dir': true, '--quality-reference': true };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (['--once', '--install', '--help'].includes(arg)) {
      if (action) throw new Error('choose exactly one of --once, --install, --help');
      action = arg;
    } else if (Object.hasOwn(flags, arg) && argv[i + 1] && !argv[i + 1].startsWith('--')) values.set(arg, argv[++i]);
    else throw new Error(`unknown or incomplete argument: ${arg}`);
  }
  if (action === '--help') return { action };
  if (!action || !values.get('--unit') || !values.get('--run')) throw new Error('required: --once or --install, --unit TRAINING.service, --run RUN_DIRECTORY; use --help');
  const unit = values.get('--unit')!;
  if (!/^[A-Za-z0-9_@.:-]+\.service$/.test(unit) || unit.startsWith('-')) throw new Error('unit must be a systemd service name');
  for (const value of values.values()) if (/[\r\n\0]/.test(value)) throw new Error('arguments cannot contain newline or NUL');
  const run = resolve(values.get('--run')!);
  const config: Config = { unit, run, output: resolve(values.get('--output') ?? join(run, 'heartbeat')),
    metrics: resolve(values.get('--metrics') ?? join(run, 'metrics.jsonl')),
    checkpoint: resolve(values.get('--checkpoint') ?? join(run, 'latest', 'resume.json')),
    stallMinutes: Number(values.get('--stall-minutes') ?? 45), validationMinutes: Number(values.get('--validation-minutes') ?? 180) };
  if (values.has('--quality-reference')) config.qualityReference = resolve(values.get('--quality-reference')!);
  if (![config.stallMinutes, config.validationMinutes].every(value => Number.isFinite(value) && value > 0) || config.validationMinutes < config.stallMinutes) {
    throw new Error('positive thresholds required; validation-minutes must be at least stall-minutes');
  }
  return { action, config, unitDir: resolve(values.get('--unit-dir') ?? join(homedir(), '.config', 'systemd', 'user')) };
}
async function main() {
  const args = argumentsFor(Bun.argv.slice(2));
  if (args.action === '--help') {
    console.log('Usage: bun scripts/training_heartbeat.ts --once|--install --unit TRAINING.service --run RUN_DIRECTORY\n' +
      'Options: --output DIRECTORY --metrics FILE --checkpoint FILE --stall-minutes 45 --validation-minutes 180 --unit-dir DIRECTORY\n' +
      'Optional: --quality-reference APPROVED_JSON (native54 recall alerts and latched stop recommendations only).\n' +
      'Reference JSON follows RecallReference in this script: version=1, nonempty approval, source TP28/FP14/FN259/gold287,\n' +
      'source.native_documents=54 and the historical production_ordered_native_plus_checked_records_v1 identity;\n' +
      'target binds exact run/metrics paths, model_identity, output_policy, policy_sha256 and proposed_entities mode.\n' +
      'Missing producer eval.model_identity/output_policy/run yields unverified quality; no reference is auto-approved.\n' +
      'First below-source recall alerts; only recall below BOTH source and prior compatible best recommends stop.\n' +
      'Stop is persisted until an explicit new reference/run; rotation/restart cannot clear it. Rollback remains unknown.\n' +
      '--once writes latest.json, heartbeat.jsonl, state.json and prints JSON; alerts also go to stderr/journal.\n' +
      '--install writes dre-training-heartbeat.service and .timer only. Then run:\n' +
      'systemctl --user daemon-reload\nsystemctl --user enable --now dre-training-heartbeat.timer\n' +
      'No trainer changes/restarts, inference, automatic rollback, or CUDA probes are performed.');
    return;
  }
  const config = args.config!;
  if (args.action === '--install') {
    const units = userUnits(config, resolve(import.meta.filename), process.execPath);
    await mkdir(args.unitDir!, { recursive: true });
    await writeFile(join(args.unitDir!, 'dre-training-heartbeat.service'), units.service);
    await writeFile(join(args.unitDir!, 'dre-training-heartbeat.timer'), units.timer);
    console.log(`Installed user unit files in ${args.unitDir}. Run systemctl --user daemon-reload && systemctl --user enable --now dre-training-heartbeat.timer`);
    return;
  }
  const [service, gpu] = await Promise.all([readService(config.unit), readGpu()]);
  const status = await observe(config, service, gpu);
  console.log(JSON.stringify(status));
  if (status.alert) console.error(`TRAINING HEARTBEAT ALERT ${status.health}: ${status.reason}` +
    (status.quality ? `; quality_action=${status.quality_action}: ${status.quality.reason}` : ''));
}
if (import.meta.main) main().catch(error => { console.error(`TRAINING HEARTBEAT ERROR: ${error}`); process.exitCode = 1; });
