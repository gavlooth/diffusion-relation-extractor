import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { createReadStream } from 'node:fs';
import { readFile, realpath, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

const fail = message => { throw new Error(message); };
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const sha256 = async path => {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
};
export const parseTrainingJSON = text => JSON.parse(text, (_key, value, context) =>
  typeof value === 'number' && Number.isInteger(value) && !Number.isSafeInteger(value) ? BigInt(context.source) : value);
const readJSON = async path => parseTrainingJSON(await readFile(path, 'utf8'));
const absent = async path => { try { return await readJSON(path); } catch (error) { if (error.code === 'ENOENT') return null; throw error; } };
const writeJSON = (path, value) => writeFile(path, JSON.stringify(value, null, 2) + '\n');

export function guardResumeErrors(action) {
  const policy = action.guard_resumes;
  if (policy === undefined) return [];
  if (action.kind !== 'train_probe' || !policy || typeof policy !== 'object' || Array.isArray(policy)
    || !Number.isSafeInteger(policy.max_restarts) || policy.max_restarts < 1 || policy.max_restarts > 15
    || Object.keys(policy).some(key => !['max_restarts', 'continuation'].includes(key))) return ['guard_resumes requires a train_probe policy with max_restarts in1..15'];
  const prior = policy.continuation;
  if (prior === undefined) return [];
  if (!prior || typeof prior !== 'object' || Array.isArray(prior)
    || Object.keys(prior).some(key => !['directory', 'manifest_sha256', 'previous_action_sha256', 'finish_sha256', 'timing', 'timing_sha256'].includes(key))
    || !['directory', 'timing'].every(key => typeof prior[key] === 'string' && isAbsolute(prior[key]))
    || !['manifest_sha256', 'previous_action_sha256', 'finish_sha256', 'timing_sha256'].every(key => /^[a-f0-9]{64}$/.test(prior[key] ?? ''))) return ['guard_resumes.continuation requires absolute directory/timing and pinned manifest, prior action, finish and timing SHA256s'];
  return [];
}

// Registered intermediate saves: the probe stops exactly at each step, keeps a reflinked copy and resumes.
export function snapshotErrors(action) {
  const steps = action.snapshot_steps;
  if (steps === undefined) return [];
  if (action.kind !== 'train_probe' || action.guard_resumes !== undefined || !Array.isArray(steps) || !steps.length
    || steps.some((step, i) => !Number.isSafeInteger(step) || step < 1 || (i && step <= steps[i - 1]))) return ['snapshot_steps requires a train_probe without guard_resumes and increasing positive steps'];
  return [];
}

export function segmentStop(action, current, target) {
  return (action.snapshot_steps ?? []).find(step => step > current && step < target) ?? target;
}

export async function keepSnapshot(probe, step) {
  const destination = join(probe, `snapshot-${step}`);
  const copied = spawnSync('cp', ['-a', '--reflink=auto', join(probe, 'latest'), destination], { stdio: 'pipe' });
  if (copied.status !== 0) fail(`Snapshot copy failed: ${copied.stderr}`);
  const { state } = await verifiedProbeBundle(destination);
  if (state.next_step !== step) fail(`Snapshot ${destination} is at ${state.next_step}, expected ${step}`);
  return destination;
}

export async function verifiedProbeBundle(directory, expectedManifest) {
  const manifestPath = join(directory, 'manifest.json');
  const manifestHash = await sha256(manifestPath);
  if (expectedManifest !== undefined && manifestHash !== expectedManifest) fail('Guard resume manifest pin differs');
  const manifest = await readJSON(manifestPath);
  if (!Array.isArray(manifest.files)) fail('Guard resume bundle has no file checksums');
  const seen = new Set();
  for (const member of manifest.files) {
    if (typeof member.file !== 'string' || !member.file || member.file !== basename(member.file)
      || member.file.includes('\\') || member.file === '.' || member.file === '..' || seen.has(member.file)
      || !/^[a-f0-9]{64}$/.test(member.sha256 ?? '')) fail('Guard resume bundle has invalid file checksums');
    seen.add(member.file);
    if (await sha256(join(directory, member.file)) !== member.sha256) fail(`Guard resume bundle checksum differs: ${member.file}`);
  }
  for (const name of ['model.bpk', 'optimizer.bpk', 'resume.json', 'config.json']) if (!seen.has(name)) fail(`Guard resume bundle missing ${name}`);
  const state = await readJSON(join(directory, 'resume.json'));
  if (!Number.isSafeInteger(state.next_step) || state.next_step < 0 || manifest.optimizer_steps !== state.next_step) fail('Guard resume bundle step differs');
  return { state, manifest_sha256: manifestHash };
}

export async function requireNoProbeRecovery(probe, initial) {
  const baseline = initial.loader?.allocation_recovery ?? { batches: {}, skipped_documents: {} };
  const state = await readJSON(join(probe, 'latest', 'resume.json'));
  const journal = await absent(join(probe, 'allocation-recovery.json'));
  for (const current of [journal, state.loader?.allocation_recovery]) {
    for (const field of ['batches', 'skipped_documents']) {
      if (Object.entries(current?.[field] ?? {}).some(([key, value]) => !isDeepStrictEqual(value, baseline[field]?.[key]))) fail(`Guard resume refuses new recovery/exclusions: ${field}`);
    }
  }
  if (!isDeepStrictEqual(state.loader?.allocation_recovery ?? { batches: {}, skipped_documents: {} }, baseline)) fail('Guard resume inherited recovery state differs');
  for (const field of ['nonfinite_gradient_retries', 'nonfinite_gradient_failures', 'failed_batch']) {
    if (!isDeepStrictEqual(state[field], initial[field])) fail(`Guard resume refuses new numerical recovery: ${field}`);
  }
  return state;
}

function records(bytes) {
  let offset = 0;
  return bytes.toString('utf8').split('\n').filter((line, index, all) => {
    if (!line && index === all.length - 1) return false;
    if (!line) fail('Guard resume metrics contains an empty record');
    return true;
  }).map(line => {
    const result = { offset, raw: line, value: parseTrainingJSON(line) };
    offset += Buffer.byteLength(line) + 1;
    return result;
  });
}

export async function verifiedGuardExit({ result, probe, offset, beforeStep, target, initial, options }) {
  if (result.killed || result.signal !== null || ![1, 75].includes(result.code)) fail(`Not a resumable guard exit: ${result.code}/${result.signal}`);
  const bytes = await readFile(join(probe, 'metrics.jsonl'));
  if (offset > bytes.length || (offset && bytes[offset - 1] !== 10)) fail('Guard resume metrics boundary differs');
  const fresh = records(bytes.subarray(offset));
  const finish = fresh.at(-1)?.value;
  if (finish?.kind !== 'finish' || finish.memory_guard !== true
    || !fresh.some(row => row.value.kind === 'start' && row.value.step === beforeStep)) fail('Guard exit lacks a new matching finish.memory_guard record');
  const bundle = await verifiedProbeBundle(join(probe, 'latest'));
  const saved = bundle.state;
  if (saved.next_step !== finish.step || saved.consumed_tokens !== finish.consumed_tokens
    || saved.next_step < beforeStep || saved.next_step > target || saved.failed_batch !== null) fail('Guard finish and saved latest step/state differ');
  for (const key of ['rng_seed', 'total_steps', 'learning_rate_decay', 'accumulation', 'batch_documents', 'batch_tokens', 'packing', 'packing_policy', 'validation_identity']) {
    if (!isDeepStrictEqual(saved[key], initial[key])) fail(`Guard resume invariant differs: ${key}`);
  }
  if (!isDeepStrictEqual(saved.recorded_options, parseTrainingJSON(options))) fail('Guard resume recorded options differ');
  await requireNoProbeRecovery(probe, initial);
  const sample = records(bytes).findLast(row => row.value.kind === 'step' && row.value.step === finish.step)?.value;
  if (!Number.isFinite(sample?.memory?.available_bytes) || !Number.isFinite(sample?.cuda_memory?.committed_bytes)) fail('Guard finish lacks saved-step memory evidence');
  return { step: finish.step, mem_available_bytes: sample.memory.available_bytes,
    committed_bytes: sample.cuda_memory.committed_bytes, memory_sample: 'last completed saved-step metric',
    finish_sha256: digest(fresh.at(-1).raw), manifest_sha256: bundle.manifest_sha256,
    exit_code: result.code, recorded_at: new Date().toISOString() };
}

export async function verifiedProbeContinuation(action, directory, initial, target, options, previous, environment) {
  const prior = action.guard_resumes?.continuation;
  if (!prior) return null;
  if (dirname(await realpath(prior.directory)) !== await realpath(directory) || !basename(prior.directory).startsWith('probe-')) fail('Continuation must be an existing probe child of this arm');
  previous ??= await readJSON(join(directory, 'action.json'));
  const { guard_resumes: _policy, ...unchanged } = action;
  if (previous.hash !== prior.previous_action_sha256 || previous.completed !== false || !isDeepStrictEqual(previous.action, unchanged)) fail('Continuation prior action differs');
  if (await sha256(prior.timing) !== prior.timing_sha256) fail('Continuation timing pin differs');
  const timing = await readJSON(prior.timing);
  if (!isDeepStrictEqual(timing.command, [action.prod_train, '--config', join(directory, 'options.json'), '--stop-at-step', String(target)])
    || timing.killed || !isDeepStrictEqual(timing.gpu_environment, environment)) fail('Continuation command/environment differs');
  await verifiedProbeBundle(join(prior.directory, 'latest'), prior.manifest_sha256);
  const all = records(await readFile(join(prior.directory, 'metrics.jsonl')));
  const start = all.findLast(row => row.value.kind === 'start');
  if (!start || digest(all.at(-1)?.raw ?? '') !== prior.finish_sha256) fail('Continuation finish pin differs');
  return { ...await verifiedGuardExit({ result: timing, probe: prior.directory, offset: start.offset,
    beforeStep: start.value.step, target, initial, options }), continuation: true, resumed: true };
}

export async function trainProbeSegments({ action, probe, directory, initial, target, options, optionsPath, context, continuation, environment }) {
  const policy = action.guard_resumes;
  const history = continuation ? [continuation] : [];
  const historyPath = join(directory, 'guard-resumes.json');
  if (policy) await writeJSON(historyPath, history);
  let attempt = 0;
  for (;;) {
    context.check();
    const before = await readJSON(join(probe, 'latest', 'resume.json'));
    if (before.next_step >= target) {
      if (before.next_step !== target) fail('Probe checkpoint overshot paired target');
      return;
    }
    const stop = segmentStop(action, before.next_step, target);
    const offset = policy ? (await stat(join(probe, 'metrics.jsonl')).catch(error => { if (error.code === 'ENOENT') return { size: 0 }; throw error; })).size : 0;
    // The trainer stops itself after saving `stop`; the monitor only guards against a missed stop.
    const result = await context.command([action.prod_train, '--config', optionsPath, '--stop-at-step', String(stop)], {
      directory, name: attempt ? `train-resume-${attempt}` : 'train', gpu: true,
      gpuEnvironment: environment, allowFailure: policy !== undefined,
      monitor: async () => {
        const current = await requireNoProbeRecovery(probe, initial);
        return current.next_step >= stop;
      },
    });
    await requireNoProbeRecovery(probe, initial);
    if (!policy) {
      const rows = records(await readFile(join(probe, 'metrics.jsonl')));
      if (rows.some(row => row.value.memory_guard === true)) fail('Probe refuses a new memory guard event');
      if (stop === target) return;
      const saved = await readJSON(join(probe, 'latest', 'resume.json'));
      if (saved.next_step !== stop) fail(`Probe segment saved ${saved.next_step}, expected snapshot step ${stop}`);
      await keepSnapshot(probe, stop);
      attempt++;
      continue;
    }
    if (result.code === 0 && result.signal === null) return;
    const exit = await verifiedGuardExit({ result, probe, offset, beforeStep: before.next_step, target, initial, options });
    if (exit.step === target) { history.push({ ...exit, resumed: false }); await writeJSON(historyPath, history); return; }
    if (history.filter(row => row.resumed).length >= policy.max_restarts) fail('Guard resume limit exhausted');
    history.push({ ...exit, resumed: true });
    await writeJSON(historyPath, history);
    attempt++;
  }
}
