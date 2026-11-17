import { afterEach, expect, test } from 'bun:test';
import { mkdtemp, mkdir, rm, readFile, appendFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { guardResumeErrors, parseTrainingJSON, requireNoProbeRecovery, snapshotErrors, verifiedProbeBundle, verifiedGuardExit, verifiedProbeContinuation, trainProbeSegments } from './probe-resume.mjs';
import { GPU_ENV } from './runner.mjs';

const roots = [];
afterEach(async () => { for (const path of roots.splice(0)) await rm(path, { recursive: true, force: true }); });
const digest = value => createHash('sha256').update(value).digest('hex');
const json = value => JSON.stringify(value);
const environment = { ...GPU_ENV, DRE_CUDA_MEMORY_LIMIT_BYTES: '90000000000' };
async function fixture() {
  const directory = await mkdtemp(join(tmpdir(), 'dre-guard-resume-')); roots.push(directory);
  const probe = join(directory, 'probe-fixture'), latest = join(probe, 'latest'); await mkdir(latest, { recursive: true });
  const options = json({ output: probe, seed: 71, eval_interval: 48 });
  const initial = { version: 1, next_step: 2, total_steps: 100, rng_seed: 71, consumed_tokens: 20,
    learning_rate_decay: null, accumulation: 1, batch_documents: 128, batch_tokens: 8192,
    packing: { row_tokens: 512 }, packing_policy: 'fixture', validation_identity: 'fixed-cohort',
    failed_batch: null, loader: { allocation_recovery: { batches: {}, skipped_documents: {} } }, recorded_options: JSON.parse(options) };
  const writeBundle = async state => {
    await Bun.write(join(latest, 'resume.json'), json(state));
    for (const [name, value] of [['model.bpk', 'fixture weights'], ['optimizer.bpk', 'fixture moments and clocks'], ['config.json', '{}']]) await Bun.write(join(latest, name), value);
    const files = [];
    for (const file of ['model.bpk', 'optimizer.bpk', 'resume.json', 'config.json']) files.push({ file, sha256: digest(await readFile(join(latest, file))) });
    await Bun.write(join(latest, 'manifest.json'), json({ optimizer_steps: state.next_step, files }));
  };
  const prefix = json({ kind: 'start', step: 1 }) + '\n' + json({ kind: 'finish', step: 2, consumed_tokens: 20, memory_guard: true }) + '\n';
  await Bun.write(join(probe, 'metrics.jsonl'), prefix); await writeBundle(initial);
  const advance = async (guard = true, step) => {
    const before = JSON.parse(await Bun.file(join(latest, 'resume.json')).text());
    step ??= before.next_step + 1;
    const state = { ...before, next_step: step, consumed_tokens: step * 10 };
    const finish = { kind: 'finish', step, consumed_tokens: state.consumed_tokens, memory_guard: guard };
    await appendFile(join(probe, 'metrics.jsonl'), [json({ kind: 'start', step: before.next_step }), json({ kind: 'step', step,
      memory: { available_bytes: 29000000000 }, cuda_memory: { committed_bytes: 88000000000 } }), json(finish)].join('\n') + '\n');
    await writeBundle(state);
    return finish;
  };
  await advance();
  const args = { result: { code: 1, signal: null }, probe, offset: Buffer.byteLength(prefix), beforeStep: 2, target: 10, initial, options };
  return { directory, probe, latest, initial, options, args, writeBundle, advance };
}

test('guard policies are bounded and scoped to training actions', () => {
  expect(guardResumeErrors({ kind: 'train_probe', guard_resumes: { max_restarts: 15 } })).toEqual([]);
  for (const max_restarts of [0, 16, -1, '15', Infinity]) expect(guardResumeErrors({ kind: 'train_probe', guard_resumes: { max_restarts } }).length).toBeGreaterThan(0);
  expect(guardResumeErrors({ kind: 'report', guard_resumes: { max_restarts: 1 } }).length).toBeGreaterThan(0);
  expect(guardResumeErrors({ kind: 'train_probe', guard_resumes: { max_restarts: 1, extra: true } }).length).toBeGreaterThan(0);
});
test('resume state parser retains every unsafe integer token', () => {
  expect(parseTrainingJSON('{"rng_seed":18446744073709551615}').rng_seed).toBe(18446744073709551615n);
});
for (const code of [1, 75]) test(`accepts only fully verified graceful guard exit${code}`, async () => {
  const f = await fixture(); const proof = await verifiedGuardExit({ ...f.args, result: { code, signal: null } });
  expect(proof).toMatchObject({ step: 3, exit_code: code, mem_available_bytes: 29000000000, committed_bytes: 88000000000 });
});
for (const result of [{ code: 2, signal: null }, { code: 78, signal: null }, { code: 1, signal: 'SIGTERM' }]) test(`rejects unrelated exit${json(result)}`, async () => {
  const f = await fixture(); await expect(verifiedGuardExit({ ...f.args, result })).rejects.toThrow('Not a resumable');
});
test('rejects an old guard finish from before this launch', async () => {
  const f = await fixture(); const offset = (await readFile(join(f.probe, 'metrics.jsonl'))).length;
  await expect(verifiedGuardExit({ ...f.args, offset })).rejects.toThrow('new matching finish');
});
for (const patch of [{ memory_guard: false }, { kind: 'step' }]) test(`rejects missing new guard finish${json(patch)}`, async () => {
  const f = await fixture(); const path = join(f.probe, 'metrics.jsonl'); const lines = (await Bun.file(path).text()).trimEnd().split('\n');
  lines[lines.length - 1] = json({ ...JSON.parse(lines.at(-1)), ...patch }); await Bun.write(path, lines.join('\n') + '\n');
  await expect(verifiedGuardExit(f.args)).rejects.toThrow('new matching finish');
});
test('rejects a saved step that differs from the finish record', async () => {
  const f = await fixture(); const state = await Bun.file(join(f.latest, 'resume.json')).json(); state.next_step = 4; await f.writeBundle(state);
  await expect(verifiedGuardExit(f.args)).rejects.toThrow('saved latest step/state');
});
test('rejects corrupted bundle payloads', async () => {
  const f = await fixture(); await Bun.write(join(f.latest, 'optimizer.bpk'), 'corrupted');
  await expect(verifiedGuardExit(f.args)).rejects.toThrow('checksum differs');
});
test('rejects unchecked optimizer payloads', async () => {
  const f = await fixture(); const manifest = await Bun.file(join(f.latest, 'manifest.json')).json(); manifest.files = manifest.files.filter(f => f.file !== 'optimizer.bpk');
  await Bun.write(join(f.latest, 'manifest.json'), json(manifest));
  await expect(verifiedGuardExit(f.args)).rejects.toThrow('missing optimizer.bpk');
});
for (const field of ['batches', 'skipped_documents']) for (const location of ['journal', 'saved']) test(`rejects new${field} in${location}`, async () => {
  const f = await fixture(); const recovery = { batches: {}, skipped_documents: {}, [field]: { added: { step: 2 } } };
  if (location === 'journal') await Bun.write(join(f.probe, 'allocation-recovery.json'), json(recovery));
  else { const state = await Bun.file(join(f.latest, 'resume.json')).json(); state.loader.allocation_recovery = recovery; await f.writeBundle(state); }
  await expect(verifiedGuardExit(f.args)).rejects.toThrow('recovery/exclusions');
});
test('rejects a changed seed, rate schedule, recorded setting, token cursor or unfinished batch', async () => {
  const f = await fixture(); const original = await Bun.file(join(f.latest, 'resume.json')).json();
  for (const patch of [{ rng_seed: 72 }, { learning_rate_decay: { start_step: 2 } }, { recorded_options: { ...original.recorded_options, seed: 72 } }, { consumed_tokens: 29 }, { failed_batch: 'pending' }]) {
    await f.writeBundle({ ...original, ...patch }); await expect(verifiedGuardExit(f.args)).rejects.toThrow();
  }
});
test('retains identical inherited recovery metadata rather than misclassifying it as new', async () => {
  const f = await fixture(); f.initial.loader.allocation_recovery.batches.old = { step: 1, max_documents: 3 };
  const state = await Bun.file(join(f.latest, 'resume.json')).json(); state.loader = structuredClone(f.initial.loader); await f.writeBundle(state);
  await expect(verifiedGuardExit(f.args)).resolves.toMatchObject({ step: 3 });
});
test('resumes a verified guard exit, records memory and preserves the complete environment', async () => {
  const f = await fixture(); await f.writeBundle(f.initial); const action = { prod_train: '/trainer', guard_resumes: { max_restarts: 15 } }; let calls = 0;
  const context = { check() {}, async command(_args, execution) { calls++; expect(execution.gpuEnvironment).toEqual(environment); expect(execution.allowFailure).toBe(true); await f.advance(calls === 1); return { code: calls === 1 ? 1 : 0, signal: null }; } };
  await trainProbeSegments({ ...f, action, target: 4, optionsPath: '/options', context, environment });
  expect(calls).toBe(2); expect(await Bun.file(join(f.directory, 'guard-resumes.json')).json()).toEqual([expect.objectContaining({ step: 3, resumed: true, committed_bytes: 88000000000 })]);
});
test('stops after fifteen verified resumes, never launching a sixteenth restart', async () => {
  const f = await fixture(); await f.writeBundle(f.initial); let calls = 0;
  const context = { check() {}, async command() { calls++; await f.advance(); return { code: 75, signal: null }; } };
  await expect(trainProbeSegments({ ...f, action: { prod_train: '/trainer', guard_resumes: { max_restarts: 15 } }, target: 99, optionsPath: '/options', context, environment })).rejects.toThrow('limit exhausted');
  expect(calls).toBe(16); expect((await Bun.file(join(f.directory, 'guard-resumes.json')).json()).length).toBe(15);
});
test('snapshot steps are increasing and exclude guard resumes', () => {
  expect(snapshotErrors({ kind: 'train_probe', snapshot_steps: [3, 4] })).toEqual([]);
  for (const action of [{ kind: 'report', snapshot_steps: [3] }, { kind: 'train_probe', snapshot_steps: [4, 3] },
    { kind: 'train_probe', snapshot_steps: [] }, { kind: 'train_probe', snapshot_steps: [3], guard_resumes: { max_restarts: 1 } }])
    expect(snapshotErrors(action).length).toBeGreaterThan(0);
});
test('stops at each snapshot step with --stop-at-step, keeps a verified copy and resumes to the target', async () => {
  const f = await fixture(); await f.writeBundle(f.initial); await Bun.write(join(f.probe, 'metrics.jsonl'), '');
  const stops = [];
  const context = { check() {}, async command(args) { stops.push(Number(args.at(-1))); expect(args.slice(0, 4)).toEqual(['/trainer', '--config', '/options', '--stop-at-step']);
    await f.advance(false, Number(args.at(-1))); return { code: 0, signal: null }; } };
  await trainProbeSegments({ ...f, action: { kind: 'train_probe', prod_train: '/trainer', snapshot_steps: [3, 4] }, target: 5, optionsPath: '/options', context, environment });
  expect(stops).toEqual([3, 4, 5]);
  for (const step of [3, 4]) expect((await verifiedProbeBundle(join(f.probe, `snapshot-${step}`))).state.next_step).toBe(step);
});
test('stops at the exact target reached during a guard exit instead of launching another process', async () => {
  const f = await fixture(); await f.writeBundle(f.initial); let calls = 0;
  const context = { check() {}, async command() { calls++; await f.advance(); return { code: 1, signal: null }; } };
  await trainProbeSegments({ ...f, action: { prod_train: '/trainer', guard_resumes: { max_restarts: 1 } }, target: 3, optionsPath: '/options', context, environment });
  expect(calls).toBe(1); expect((await Bun.file(join(f.directory, 'guard-resumes.json')).json())[0].resumed).toBe(false);
});
test('continuation requires the pinned unfinished action, finish, timing and complete bundle', async () => {
  const f = await fixture(); const previousAction = { kind: 'train_probe', prod_train: '/trainer', train_memory_limit_bytes: 90000000000 };
  const timing = join(f.directory, 'prior-timing.json'); await Bun.write(timing, json({ code: 1, signal: null, killed: false, command: ['/trainer', '--config', join(f.directory, 'options.json'), '--stop-at-step', '10'], gpu_environment: environment }));
  const prior = { directory: f.probe, manifest_sha256: digest(await readFile(join(f.latest, 'manifest.json'))), previous_action_sha256: 'a'.repeat(64), finish_sha256: digest((await Bun.file(join(f.probe, 'metrics.jsonl')).text()).trimEnd().split('\n').at(-1)), timing, timing_sha256: digest(await readFile(timing)) };
  const action = { ...previousAction, guard_resumes: { max_restarts: 15, continuation: prior } }, previous = { hash: prior.previous_action_sha256, action: previousAction, completed: false };
  await Bun.write(join(f.directory, 'action.json'), json(previous));
  const verify = (a = action, before = previous) => verifiedProbeContinuation(a, f.directory, f.initial, 10, f.options, before, environment);
  await expect(verify()).resolves.toMatchObject({ continuation: true, resumed: true, step: 3 });
  for (const field of ['manifest_sha256', 'timing_sha256', 'finish_sha256', 'previous_action_sha256']) await expect(verify({ ...action, guard_resumes: { ...action.guard_resumes, continuation: { ...prior, [field]: 'b'.repeat(64) } } })).rejects.toThrow();
  await expect(verify(action, { ...previous, completed: true })).rejects.toThrow('prior action');
  await expect(verify(action, { ...previous, action: { ...previousAction, learning_rate: 1 } })).rejects.toThrow('prior action');
  await expect(verifiedProbeBundle(f.latest, 'b'.repeat(64))).rejects.toThrow('manifest pin');
  const accepted = await verify();
  let launches = 0;
  await trainProbeSegments({ ...f, action, continuation: accepted, target: 4, optionsPath: '/options', environment,
    context: { check() {}, async command() { launches++; await f.advance(false); return { code: 0, signal: null }; } } });
  expect(launches).toBe(1);
  expect((await Bun.file(join(f.directory, 'guard-resumes.json')).json())[0]).toMatchObject({ continuation: true, step: 3, resumed: true });
  const changed = await Bun.file(timing).json(); changed.gpu_environment.DRE_CUDA_MEMORY_RESERVE_BYTES = '1';
  await Bun.write(timing, json(changed));
  await expect(verify({ ...action, guard_resumes: { ...action.guard_resumes, continuation: {
    ...prior, timing_sha256: digest(await readFile(timing)), manifest_sha256: digest(await readFile(join(f.latest, 'manifest.json'))),
  } } })).rejects.toThrow('environment differs');
});

test('rejects guard exits without a saved latest bundle', async () => {
  const f = await fixture(); await rm(f.latest, { recursive: true });
  await expect(verifiedGuardExit(f.args)).rejects.toThrow();
});
test('rejects a killed process even if an earlier guard record exists', async () => {
  const f = await fixture();
  await expect(verifiedGuardExit({ ...f.args, result: { code: 1, signal: null, killed: true } })).rejects.toThrow('Not a resumable');
});
test('rejects a saved checkpoint that overshot the paired target', async () => {
  const f = await fixture(); await f.advance(true, 11);
  await expect(verifiedGuardExit(f.args)).rejects.toThrow('saved latest step/state');
});

for(const arm of ['control','treatment'])test(`fresh ${arm} accepts inherited recovery and rejects new recovery or exclusion`,async()=>{
  const f=await fixture();
  f.initial.loader.allocation_recovery.batches.old={step:698,max_documents:64};
  const state=structuredClone(f.initial);state.next_step=3;
  await f.writeBundle(state);
  await Bun.write(join(f.probe,'allocation-recovery.json'),json(state.loader.allocation_recovery));
  await expect(requireNoProbeRecovery(f.probe,f.initial)).resolves.toMatchObject({next_step:3});
  for(const field of ['batches','skipped_documents'])for(const location of ['saved','journal']){
    const changed=structuredClone(state.loader.allocation_recovery);changed[field].new={step:1823};
    await f.writeBundle(state);await Bun.write(join(f.probe,'allocation-recovery.json'),json(state.loader.allocation_recovery));
    if(location==='saved')await f.writeBundle({...state,loader:{allocation_recovery:changed}});
    else await Bun.write(join(f.probe,'allocation-recovery.json'),json(changed));
    await expect(requireNoProbeRecovery(f.probe,f.initial)).rejects.toThrow('recovery/exclusions');
  }
  await Bun.write(join(f.probe,'allocation-recovery.json'),json({batches:{},skipped_documents:{}}));
  await f.writeBundle({...state,loader:{allocation_recovery:{batches:{},skipped_documents:{}}}});
  await expect(requireNoProbeRecovery(f.probe,f.initial)).rejects.toThrow('inherited recovery');
});

test('unguarded fresh training checks recovery during monitoring and after exit',async()=>{
  for(const monitor of [true,false]){
    const f=await fixture();await f.writeBundle(f.initial);
    const context={check(){},async command(_args,execution){
      await Bun.write(join(f.probe,'allocation-recovery.json'),json({batches:{new:{step:2}},skipped_documents:{}}));
      if(monitor)await execution.monitor();
      return {code:0,signal:null};
    }};
    await expect(trainProbeSegments({...f,action:{prod_train:'/trainer'},target:3,optionsPath:'/options',context,environment})).rejects.toThrow('recovery/exclusions');
  }
});

test('fresh arms retain old numerical recovery counters but reject new retry replay',async()=>{
  const f=await fixture();
  Object.assign(f.initial,{nonfinite_gradient_retries:3,nonfinite_gradient_failures:1,failed_batch:null});
  const state={...structuredClone(f.initial),next_step:3};await f.writeBundle(state);
  await expect(requireNoProbeRecovery(f.probe,f.initial)).resolves.toMatchObject({next_step:3});
  for(const patch of [{nonfinite_gradient_retries:4},{nonfinite_gradient_failures:2},{failed_batch:'retrying'}]){
    await f.writeBundle({...state,...patch});
    await expect(requireNoProbeRecovery(f.probe,f.initial)).rejects.toThrow('numerical recovery');
  }
});
