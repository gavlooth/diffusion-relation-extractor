#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { appendFile, copyFile, cp, mkdir, mkdtemp, open, readFile, readdir, realpath, rename, rm, stat } from 'node:fs/promises';
import { dirname, isAbsolute, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { isDeepStrictEqual } from 'node:util';
import { createReadStream } from 'node:fs';
import { reportIdentity } from './decide.mjs';
import { guardResumeErrors, parseTrainingJSON, requireNoProbeRecovery, snapshotErrors, trainProbeSegments, verifiedProbeBundle, verifiedProbeContinuation } from './probe-resume.mjs';

// DRE_EXPERIMENTS_ROOT moves the batch root for CPU-only (dedicated offline) batches run off the training host.
export const ROOT = process.env.DRE_EXPERIMENTS_ROOT || '/home/christos/dre-scratch/experiments';
// A dedicated offline test runs its registered command on the CPU; its stdout is the decision JSON.
export function dedicatedCommand(entryPath, index, directory, command) {
  return command.trim().split(/\s+/).map(word => word === 'bun' ? process.execPath : word === 'ENTRY' ? entryPath
    : word === 'TEST' ? String(index) : word === 'REPORTS_DIR' ? join(directory, 'reports') : word);
}
export const SERVICE = 'dre-shared-scorer-20261101.service';
export const TRAINING_RESUME = '/home/christos/dre-scratch/triplet-runs/dataset-labels-20261103/run-1823b/latest/resume.json';
export const GPU_ENV = Object.freeze({
  BURN_DEVICE: 'cuda',
  DRE_CUDA_MEMORY_LIMIT_BYTES: '80000000000',
  DRE_CUDA_MEMORY_RESERVE_BYTES: '27000000000',
  CUDA_CACHE_MAXSIZE: '8589934592',
  CUDA_CACHE_PATH: '/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5',
  CUBECL_ENVIRONMENT: 'triplet-exact-output-20261031-radius24',
});
const DAY = 86_400_000;
const STOP_TIMEOUT = 30 * 60_000;
const tools = dirname(fileURLToPath(import.meta.url));
const fail = message => { throw new Error(message); };
const positiveInteger = value => Number.isSafeInteger(value) && value > 0;
const nonnegative = value => typeof value === 'number' && Number.isFinite(value) && value >= 0;

async function fileHash(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}
export function evaluationEnvironment(action) {
  return action.eval_memory_limit_bytes === undefined ? GPU_ENV : { ...GPU_ENV,
    DRE_CUDA_MEMORY_LIMIT_BYTES: String(action.eval_memory_limit_bytes) };
}
export function trainingEnvironment(action) {
  return action.train_memory_limit_bytes === undefined ? GPU_ENV : { ...GPU_ENV,
    DRE_CUDA_MEMORY_LIMIT_BYTES: String(action.train_memory_limit_bytes) };
}
export function prerequisiteTests(entry, index) {
  return [...new Set([...entry.tests.flatMap((test, prior) => prior < index && test.tier < entry.tests[index].tier ? [prior] : []),
    ...(entry.tests[index].requires_survival ?? [])])].sort((a, b) => a - b);
}
export function skipReason(test, stopped) {
  for (const [index, verdict] of stopped.get(test.id) ?? []) {
    if (!test.runs_regardless_of.includes(index)) return `Earlier test ${index} returned ${verdict}`;
  }
  return null;
}
async function survivingDecision(test, index) {
  if (!test.prerequisites.includes(index)) fail(`Model reference test ${index} must be a registered prerequisite`);
  if (!test.entry_commit || !test.entry_sha256) fail('Prerequisite checks require committed entry provenance');
  const previous = join(dirname(test.directory), `test-${index}`);
  const decisionPath = join(previous, 'decision.json');
  const decision = await readJSON(decisionPath);
  if (decision.id !== test.id || decision.test_index !== index || decision.verdict !== 'SURVIVES'
    || decision.entry_commit !== test.entry_commit || decision.entry_sha256 !== test.entry_sha256) fail(`Prerequisite test ${index} did not survive under this committed entry`);
  if (test.dedicated) {
    const timing = await readJSON(join(previous, 'decide.timing.json'));
    if (timing.code !== 0 || timing.killed || await fileHash(decisionPath) !== await fileHash(join(previous, 'decide.stdout.log'))) {
      fail(`Prerequisite test ${index} dedicated command result changed or failed`);
    }
    return decision;
  }
  for (const arm of ['control', 'treatment']) {
    const inventory = decision.report_inventory?.[arm], path = decision.reports?.[arm];
    if (!inventory || typeof path !== 'string' || !isAbsolute(path) || inventory.sha256 !== await fileHash(path)) fail(`Prerequisite test ${index} ${arm} report identity changed or is missing`);
    const identity = reportIdentity(await readJSON(path));
    if (Object.entries(identity).some(([field, value]) => inventory[field] !== value)
      || identity.cohort_sha256 !== decision.cohort_sha256) fail(`Prerequisite test ${index} ${arm} inventory differs`);
  }
  return decision;
}
export async function requirePrerequisiteSurvival(test, pending = new Set()) {
  if (test.draft && test.prerequisites.length) fail('Draft dry runs cannot admit prerequisite survival');
  for (const index of test.prerequisites) {
    if (pending.has(`${test.entry}/${index}`)) continue;
    await survivingDecision(test, index);
  }
}
export async function requireReferencedModel(test, arm) {
  const reference = arm.action.model_from_test;
  if (reference === undefined) return;
  const decision = await survivingDecision(test, reference.test);
  const expected = decision.report_inventory[reference.arm].model_sha256;
  const manifest = await readJSON(join(arm.action.bundle, 'manifest.json'));
  const model = manifest.files?.find(file => file.file === 'model.bpk');
  if (model?.sha256 !== expected || await fileHash(join(arm.action.bundle, 'model.bpk')) !== expected) fail('Evaluation bundle differs from surviving prerequisite model SHA256');
  return expected;
}
export function requireReportModel(report, expected) {
  if (expected !== undefined && report.model_sha256 !== expected) fail('Evaluation report differs from surviving prerequisite model SHA256');
}

export async function resolveRegistration(path, { dryRun = false } = {}) {
  const { validateEntry, validateEntryFile } = await import('./validate-entry.mjs');
  try {
    const registered = await validateEntryFile(path);
    return { entry: registered.entry, entry_commit: registered.commit, entry_sha256: await fileHash(path) };
  } catch (error) {
    if (!dryRun) throw error;
    const entry = await readJSON(path), errors = validateEntry(entry);
    if (errors.length) fail(errors.join('\n'));
    return { entry, entry_sha256: await fileHash(path), draft: true };
  }
}

function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value && typeof value === 'object') return `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}`;
  return JSON.stringify(value);
}
export function actionHash(action) {
  return createHash('sha256').update(canonical(action)).digest('hex');
}

export function budgetArithmetic(history, requestedMinutes, cap, now = Date.now()) {
  if (!nonnegative(cap) || !nonnegative(requestedMinutes)) fail('Budget and requested minutes must be finite and nonnegative');
  let used = 0;
  for (const pause of history) {
    const start = Date.parse(pause.start), end = Date.parse(pause.end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end < start || !nonnegative(pause.minutes)) fail('Invalid pause in budget.jsonl');
    const overlap = Math.max(0, Math.min(end, now) - Math.max(start, now - DAY));
    // Prorate a pause spanning the rolling-window boundary; old pauses contribute zero.
    if (end > start) used += pause.minutes * overlap / (end - start);
  }
  const total = used + requestedMinutes;
  return { used, requested: requestedMinutes, cap, total, allowed: total <= cap,
    arithmetic: `${used.toFixed(3)} min used + ${requestedMinutes.toFixed(3)} min requested = ${total.toFixed(3)} min ${total <= cap ? '<=' : '>'} ${cap.toFixed(3)} min cap (last 24 h)` };
}

export function refusalReasons(entry, index) {
  const reasons = [];
  if (entry?.review?.status !== 'approved') reasons.push('review.status must be approved');
  if (['killed', 'deployed', 'withdrawn'].includes(entry?.status)) reasons.push(`status is ${entry.status}`);
  if (!/^H\d{3,}-[a-z0-9]+(?:-[a-z0-9]+)*$/.test(entry?.id ?? '')) reasons.push('invalid entry id');
  if (!Number.isSafeInteger(index) || index < 0 || !entry?.tests?.[index]) reasons.push('test index is out of range');
  return reasons;
}

function validateAction(action) {
  if (!action || !['report', 'fixed_checkpoint', 'train_probe'].includes(action.kind)) fail('Unknown action kind');
  const absolute = (key) => { if (typeof action[key] !== 'string' || !isAbsolute(action[key])) fail(`${action.kind}.${key} must be an absolute path`); };
  if (action.train_memory_limit_bytes !== undefined && (action.kind !== 'train_probe'
    || !positiveInteger(action.train_memory_limit_bytes) || action.train_memory_limit_bytes > 90000000000)) fail('train_memory_limit_bytes requires a train_probe integer in 1..90000000000');
  const guardErrors = [...guardResumeErrors(action), ...snapshotErrors(action)]; if (guardErrors.length) fail(guardErrors.join('; '));
  if (action.kind === 'report') { absolute('path'); return; }
  absolute('bundle'); absolute('eval');
  if (!positiveInteger(action.documents)) fail(`${action.kind}.documents must be a positive integer`);
  if (action.eval_memory_limit_bytes !== undefined && !positiveInteger(action.eval_memory_limit_bytes)) fail('eval_memory_limit_bytes must be a positive integer');
  const args = action.kind === 'fixed_checkpoint' ? (action.args ?? []) : (action.eval_args ?? []);
  if (!Array.isArray(args) || args.some(arg => typeof arg !== 'string')) fail('Evaluation arguments must be an array of strings');
  if (args.some(arg => /^(--bundle|--output|--documents|--modes|--bootstrap|--threads)(=|$)/.test(arg))) fail('Evaluation arguments cannot override bundle, output, cohort, modes, bootstrap, or threads');
  if (action.model_from_test !== undefined && (action.kind !== 'fixed_checkpoint'
    || !Number.isSafeInteger(action.model_from_test?.test) || action.model_from_test.test < 0
    || !['control', 'treatment'].includes(action.model_from_test.arm))) fail('model_from_test must name an earlier fixed-checkpoint prerequisite and arm');
  if (action.kind === 'train_probe') {
    absolute('prod_train'); absolute('options');
    if (action.paired_resume !== undefined) absolute('paired_resume');
    if (!(action.updates === undefined && action.paired_resume !== undefined) && !positiveInteger(action.updates)) fail('train_probe.updates must be a positive integer or use paired_resume');
    for (const field of ['prod_train_sha256', 'bundle_manifest_sha256']) if (action[field] !== undefined && !/^[a-f0-9]{64}$/.test(action[field])) fail(`${field} must be a SHA256`);
    const overrides = action.option_overrides ?? {};
    if (!overrides || Array.isArray(overrides) || typeof overrides !== 'object') fail('option_overrides must be an object');
    for (const key of Object.keys(overrides)) if (!['output', 'eval_interval'].includes(key)) fail(`Resume does not permit option override: ${key}`);
    if ('eval_interval' in overrides && !positiveInteger(overrides.eval_interval)) fail('eval_interval must be a positive integer');
  }
}

export function reuseReport(action, cache) {
  return action.kind === 'report' ? action.path : cache.get(actionHash(action)) ?? null;
}
export function evaluationCommand(action, report, bundle = action.bundle) {
  return [action.eval, '--bundle', bundle, '--output', report, '--documents', String(action.documents),
    '--modes', 'proposed', '--bootstrap', '200', '--threads', '1', ...(action.kind === 'train_probe' ? action.eval_args ?? [] : action.args ?? [])];
}

// Loaded entries are keyed by the absolute ledger path. The cache maps action hashes to reports.
export function buildPlan(batch, entries, { cache = new Map(), history = [], registrations = new Map(), now = Date.now(), root = ROOT, atStep = null } = {}) {
  if (!Array.isArray(batch?.entries) || !batch.entries.length) fail('Batch entries must be a nonempty array');
  if (atStep !== null && (!Number.isSafeInteger(atStep) || atStep < 0)) fail('--at-step must be a nonnegative integer');
  const seen = new Set();
  const tests = batch.entries.map(spec => {
    if (!spec || typeof spec.entry !== 'string' || !isAbsolute(spec.entry)) fail('Batch entry must be an absolute ledger path');
    const entry = entries.get(spec.entry);
    const reasons = refusalReasons(entry, spec.test);
    if (reasons.length) fail(`${spec.entry}: ${reasons.join('; ')}`);
    const key = `${entry.id}/test-${spec.test}`;
    if (seen.has(key)) fail(`Duplicate selected test: ${key}`);
    seen.add(key);
    const test = entry.tests[spec.test];
    if (![1, 2, 3, 4].includes(test.tier) || !nonnegative(test.cost_minutes)) fail(`${key}: invalid tier or cost_minutes`);
    const dedicated = entry.pipeline === 'dedicated';
    if (dedicated && test.kind !== 'offline') fail(`${key}: the runner executes dedicated tests of kind offline only`);
    if (!dedicated) {
      validateAction(test.control); validateAction(test.treatment);
      if (test.control.kind === 'train_probe' && test.treatment.kind === 'train_probe' && test.control.bundle !== test.treatment.bundle) fail(`${key}: paired probes must start from the same checkpoint`);
    }
    return { entry: spec.entry, id: entry.id, index: spec.test, tier: test.tier, cost_minutes: test.cost_minutes,
      directory: join(root, entry.id, `test-${spec.test}`), test, prerequisites: prerequisiteTests(entry, spec.test),
      runs_regardless_of: test.runs_regardless_of ?? [], dedicated,
      report_identities: test.report_identities, ...registrations.get(spec.entry) };
  }).sort((a, b) => a.tier - b.tier || a.cost_minutes - b.cost_minutes);
  // Keep selected prerequisites and explicitly ignored earlier verdicts in registration order.
  const pending = [...tests]; tests.length = 0;
  while (pending.length) {
    const next = pending.findIndex(test => ![...test.prerequisites, ...test.runs_regardless_of].some(index => pending.some(prior => prior.entry === test.entry && prior.index === index)));
    if (next < 0) fail('Selected prerequisite tests contain a cycle');
    tests.push(...pending.splice(next, 1));
  }
  const available = new Map(cache);
  // A cache source about to be overwritten by a different action is not reusable.
  const destinations = new Map(tests.filter(test => !test.dedicated).flatMap(test => ['control', 'treatment'].map(arm =>
    [join(test.directory, arm, 'report.json'), actionHash(test.test[arm])])));
  for (const [hash, report] of available) if (destinations.has(report) && destinations.get(report) !== hash) available.delete(hash);
  for (const selected of tests) {
    if (selected.dedicated) {
      selected.arms = [];
      selected.decision = join(selected.directory, 'decision.json');
      selected.decisionCommand = dedicatedCommand(selected.entry, selected.index, selected.directory, selected.test.command);
      delete selected.test;
      continue;
    }
    const [control, treatment] = [selected.test.control, selected.test.treatment];
    if (control.kind === 'train_probe' && treatment.kind === 'train_probe' && treatment.paired_resume) {
      if (control.paired_resume || control.guard_resumes || treatment.guard_resumes
        || !positiveInteger(control.updates) || control.updates !== treatment.updates) fail('Fresh paired probes require identical updates and no guard continuation');
      selected.fresh_pair = treatment.paired_resume;
      const paths = new Set(entries.get(selected.entry).tests.flatMap(test => ['control', 'treatment'].flatMap(arm => {
        const action = test[arm];
        return action?.model_from_test?.test === selected.index && action.model_from_test.arm === 'treatment' ? [action.bundle] : [];
      })));
      if (paths.size > 1) fail('Fresh paired treatment has multiple endpoint destinations');
      selected.saved_treatment = [...paths][0] ?? join(selected.directory, 'saved-treatment');
    }
    selected.arms = ['control', 'treatment'].map(arm => {
      const action = selected.test[arm];
      const directory = join(selected.directory, arm), report = join(directory, 'report.json');
      const reuse = selected.fresh_pair ? null : reuseReport(action, available);
      const hash = actionHash(action);
      const commands = reuse ? [] : action.kind === 'train_probe'
        ? [[action.prod_train, '--config', join(directory, 'options.json')], evaluationCommand(action, report, join(action.guard_resumes?.continuation?.directory ?? join(directory, 'probe-<fresh>'), 'latest'))]
        : [evaluationCommand(action, report)];
      if (!reuse) available.set(hash, report);
      return { arm, action, hash, directory, report, reuse, commands, gpu: action.kind !== 'report' && !reuse };
    });
    selected.decision = join(selected.directory, 'decision.json');
    selected.decisionCommand = [process.execPath, join(tools, 'decide.mjs'), selected.entry,
      selected.arms[0].report, selected.arms[1].report, '--test-index', String(selected.index)];
    delete selected.test;
  }
  const gpu = tests.some(test => test.arms.some(arm => arm.gpu));
  const budget = budgetArithmetic(history, tests.reduce((sum, test) => sum + test.cost_minutes, 0), batch?.budget?.daily_pause_minutes, now);
  if (gpu && !budget.allowed) fail(`Batch refused: ${budget.arithmetic}`);
  return { tests, budget, atStep, gpu };
}

// Preserve untouched numeric tokens (including u64 seeds above 2^53) byte-for-byte.
export function probeOptions(text, overrides, output) {
  const parsed = JSON.parse(text);
  if (!parsed || Array.isArray(parsed) || typeof parsed !== 'object') fail('Training options must be a JSON object');
  for (const key of Object.keys(overrides ?? {})) if (!['output', 'eval_interval'].includes(key)) fail(`Resume does not permit option override: ${key}`);
  const replacements = { ...overrides, output };
  const body = text.trim().slice(1, -1), members = [];
  let depth = 0, quoted = false, escaped = false, start = 0;
  for (let i = 0; i < body.length; i++) {
    const char = body[i];
    if (quoted) { if (escaped) escaped = false; else if (char === '\\') escaped = true; else if (char === '"') quoted = false; }
    else if (char === '"') quoted = true;
    else if (char === '{' || char === '[') depth++;
    else if (char === '}' || char === ']') depth--;
    else if (char === ',' && depth === 0) { members.push(body.slice(start, i)); start = i + 1; }
  }
  if (body.slice(start).trim()) members.push(body.slice(start));
  const found = new Set();
  const updated = members.map(member => {
    const match = member.match(/^\s*("(?:[^"\\]|\\.)*")\s*:/);
    const key = JSON.parse(match[1]);
    if (!(key in replacements)) return member;
    found.add(key);
    return `${JSON.stringify(key)}:${JSON.stringify(replacements[key])}`;
  });
  for (const [key, value] of Object.entries(replacements)) if (!found.has(key)) updated.push(`${JSON.stringify(key)}:${JSON.stringify(value)}`);
  return `{${updated.join(',')}\n}\n`;
}

export function probeTarget(initial, action, paired) {
  const target = paired === undefined ? initial.next_step + action.updates : paired.next_step;
  if (!Number.isSafeInteger(initial.next_step) || initial.next_step < 0 || !Number.isSafeInteger(target) || target <= initial.next_step) fail('Invalid probe start or target step');
  if (paired !== undefined && action.updates !== undefined && initial.next_step + action.updates !== target) fail('Registered updates do not reach paired_resume.next_step');
  return target;
}

export function assertPairedResume(controlText, treatmentText, configs) {
  const parse = text => JSON.parse(text, (_key, value, context) =>
    typeof value === 'number' && Number.isInteger(value) && !Number.isSafeInteger(value) ? BigInt(context.source) : value);
  const control = parse(controlText), treatment = parse(treatmentText);
  for (const field of ['next_step', 'rng_seed', 'consumed_tokens', 'accumulation', 'batch_documents', 'batch_tokens',
    'packing', 'packing_policy', 'total_steps']) {
    if (control[field] === undefined || treatment[field] === undefined || !isDeepStrictEqual(control[field], treatment[field])) fail(`Paired resume differs: ${field}`);
  }
  if (!positiveInteger(control.total_steps)) fail('Paired resume differs: invalid total_steps');
  if (!isDeepStrictEqual(control.learning_rate_decay, treatment.learning_rate_decay)) fail('Paired resume differs: learning_rate_decay');
  if (control.learning_rate_decay === undefined) {
    if (!configs?.control?.train?.optimizer || !configs?.treatment?.train?.optimizer
      || !isDeepStrictEqual(configs.control.train.optimizer, configs.treatment.train.optimizer)) fail('Paired resume differs: native optimizer configuration');
    const optimizer = configs.control.train.optimizer;
    if (!Number.isFinite(optimizer.learning_rate) || optimizer.learning_rate <= 0
      || !Number.isSafeInteger(optimizer.warmup_steps) || optimizer.warmup_steps < 0
      || !nonnegative(optimizer.final_learning_rate_fraction) || optimizer.final_learning_rate_fraction > 1) fail('Paired resume differs: native optimizer schedule is incomplete');
  }
  const loader = state => {
    if (!state.loader || typeof state.loader !== 'object' || !state.loader.config) fail('Paired resume needs a saved loader cursor/config');
    const { allocation_recovery, tokenizer_config, ...config } = state.loader.config;
    return { ...state.loader, config };
  };
  if (!isDeepStrictEqual(loader(control), loader(treatment))) fail('Paired resume differs: loader cursor');
  const options = state => {
    if (!state.recorded_options || typeof state.recorded_options !== 'object') fail('Paired resume needs recorded options');
    const { output, ...settings } = state.recorded_options;
    return settings;
  };
  if (!isDeepStrictEqual(options(control), options(treatment))) fail('Paired resume differs: recorded settings');
  return { next_step: treatment.next_step, seed: typeof treatment.rng_seed === 'bigint' ? treatment.rng_seed.toString() : treatment.rng_seed, data_cursor_equal: true, learning_rate_equal: true };
}

export async function publishPairedResume(destination, latest, identity = {}) {
  if (destination !== join(dirname(destination), 'resume.json')) fail('Fresh paired endpoint must name resume.json');
  const verified = await verifiedProbeBundle(latest);
  const bundle = dirname(destination);
  await mkdir(dirname(bundle), { recursive: true });
  await mkdir(bundle);
  for (const file of await readdir(latest)) await cp(join(latest, file), join(bundle, file),
    { recursive: true, dereference: true, errorOnExist: true, force: false });
  await verifiedProbeBundle(bundle, verified.manifest_sha256);
  const manifest = await readJSON(join(bundle, 'manifest.json'));
  const provenance = `${bundle}.provenance.json`;
  const file = await open(provenance, 'wx');
  try { await file.writeFile(`${JSON.stringify({ ...identity, source_bundle: latest,
    manifest_sha256: verified.manifest_sha256, next_step: verified.state.next_step }, null, 2)}\n`); }
  finally { await file.close(); }
  return { path: destination, sha256: await fileHash(destination), latest: bundle, probe: dirname(latest),
    manifest_sha256: verified.manifest_sha256, model_sha256: manifest.files.find(file => file.file === 'model.bpk').sha256,
    provenance, provenance_sha256: await fileHash(provenance) };
}

export async function readPairedResume(publication) {
  if (!publication || await fileHash(publication.path) !== publication.sha256) fail('Fresh paired endpoint changed or was not published by this comparison');
  if (await fileHash(publication.provenance) !== publication.provenance_sha256) fail('Fresh paired endpoint provenance changed');
  await verifiedProbeBundle(publication.latest, publication.manifest_sha256);
  return parseTrainingJSON(await readFile(publication.path, 'utf8'));
}

export function assertPairedUpdates(control, treatment, initialStep, updates) {
  const steps = rows => rows.filter(row => row.kind === 'step');
  const left = steps(control), right = steps(treatment);
  if (left.length !== updates || right.length !== updates) fail('Fresh paired updates have missing or extra steps');
  const fields = ['step', 'learning_rate', 'logical_documents', 'tokens', 'slots', 'physical_microbatches'];
  for (let i = 0; i < updates; i++) {
    if (left[i].step !== initialStep + i + 1 || !Number.isFinite(left[i].learning_rate) || left[i].learning_rate <= 0) fail('Fresh paired update has invalid step/rate');
    for (const field of fields) if (left[i][field] === undefined || !isDeepStrictEqual(left[i][field], right[i][field])) fail(`Fresh paired update differs: ${field}`);
  }
  return { updates, realized_learning_rates: left.map(row => row.learning_rate), physical_counts_equal: true };
}

export async function pairedUpdateEvidence(controlProbe, treatmentProbe, initialStep, updates) {
  const rows = async path => (await readFile(path, 'utf8')).trim().split('\n').map(parseTrainingJSON);
  const control = await rows(join(controlProbe, 'metrics.jsonl'));
  const treatment = await rows(join(treatmentProbe, 'metrics.jsonl'));
  const evidence = assertPairedUpdates(control, treatment, initialStep, updates);
  const plans = async records => {
    const path = records.find(row => row.kind === 'start')?.phase_file;
    if (typeof path !== 'string') fail('Fresh paired updates lack physical-plan evidence');
    const result = (await rows(path)).filter(row => row.kind === 'microbatch_objective_complete')
      .map(({ step, microbatch, tokens, slots, logical_documents, shape, placement }) => {
        if (!Array.isArray(placement) || !placement.length) fail('Fresh paired updates lack document placement');
        return { step, microbatch, tokens, slots, logical_documents, shape, placement };
      });
    if (result.length !== records.filter(row => row.kind === 'step').reduce((sum, row) => sum + row.physical_microbatches, 0)) fail('Fresh paired updates lack complete physical-plan evidence');
    return result;
  };
  if (!isDeepStrictEqual(await plans(control), await plans(treatment))) fail('Fresh paired physical plans differ');
  return { ...evidence, physical_plans_equal: true };
}

export function parseArgs(args) {
  const parsed = { batch: null, atStep: null, dryRun: false, serviceOwnedByCaller: false };
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--dry-run' && !parsed.dryRun) parsed.dryRun = true;
    else if (args[i] === '--service-owned-by-caller' && !parsed.serviceOwnedByCaller) parsed.serviceOwnedByCaller = true;
    else if (args[i] === '--batch' && parsed.batch === null && args[i + 1] && !args[i + 1].startsWith('--')) parsed.batch = args[++i];
    else if (args[i] === '--at-step' && parsed.atStep === null && /^\d+$/.test(args[i + 1] ?? '')) {
      parsed.atStep = Number(args[++i]);
      if (!Number.isSafeInteger(parsed.atStep)) fail('Invalid --at-step');
    } else fail(`Unknown or invalid argument: ${args[i]}`);
  }
  if (!parsed.batch) fail('Usage: runner.mjs --batch BATCH.json [--at-step N] [--dry-run] [--service-owned-by-caller]');
  if (parsed.serviceOwnedByCaller && parsed.atStep !== null) fail('--at-step waits on production training; it cannot be combined with --service-owned-by-caller');
  return parsed;
}

/**
 * Production-service handling around a GPU batch. By default the runner stops training, runs the batch,
 * restarts training and records the pause in the budget. When the caller owns the service, training must
 * already be stopped: the runner only checks that, never stops or starts it, and records no pause.
 * `run(args)` resolves to the command exit code.
 */
export async function withProductionService(run, serviceOwnedByCaller, batch, recordPause) {
  if (serviceOwnedByCaller) {
    if (await run(['systemctl', '--user', 'is-active', '--quiet', SERVICE]) === 0) fail(`${SERVICE} is active; --service-owned-by-caller requires it stopped`);
    return batch();
  }
  const start = Date.now();
  try {
    if (await run(['systemctl', '--user', 'stop', SERVICE]) !== 0) fail(`systemctl stop ${SERVICE} failed`);
    return await batch();
  } finally {
    try {
      if (await run(['systemctl', '--user', 'start', SERVICE]) !== 0) fail(`systemctl start ${SERVICE} failed`);
      if (await run(['systemctl', '--user', 'is-active', '--quiet', SERVICE]) !== 0) fail(`${SERVICE} did not become active`);
    } finally { await recordPause(start, Date.now()); }
  }
}

async function readJSON(path) { return JSON.parse(await readFile(path, 'utf8')); }
async function writeJSON(path, value) {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.${process.pid}.tmp`;
  await Bun.write(temporary, `${JSON.stringify(value, null, 2)}\n`);
  await rename(temporary, path);
}
async function budgetHistory() {
  let text;
  try { text = await readFile(join(ROOT, 'budget.jsonl'), 'utf8'); }
  catch (error) { if (error.code === 'ENOENT') return []; throw error; }
  return text.split('\n').filter(line => line.trim()).map(line => JSON.parse(line));
}
async function cachedReports() {
  const cache = new Map();
  if (!(await Bun.file(join(ROOT, 'budget.jsonl')).exists())) {
    try { await stat(ROOT); } catch (error) { if (error.code === 'ENOENT') return cache; throw error; }
  }
  for await (const name of new Bun.Glob('H*/test-*/{control,treatment}/action.json').scan({ cwd: ROOT, absolute: true })) {
    const metadata = await readJSON(name);
    if (metadata.completed !== true || metadata.hash !== actionHash(metadata.action)) continue;
    const report = join(dirname(name), 'report.json');
    try { await readJSON(report); cache.set(metadata.hash, report); }
    catch (error) { if (error.code !== 'ENOENT' && !(error instanceof SyntaxError)) throw error; }
  }
  return cache;
}

function showPlan(plan) {
  console.log(plan.budget.arithmetic);
  if (plan.gpu && plan.serviceOwnedByCaller) console.log(`Require ${SERVICE} inactive; never stop or start it; record no pause`);
  else if (plan.gpu) {
    if (plan.atStep !== null) console.log(`Wait for ${TRAINING_RESUME}: next_step >= ${plan.atStep}`);
    console.log(`systemctl --user stop ${SERVICE}`);
  }
  for (const test of plan.tests) {
    console.log(`${test.id} test ${test.index}, tier ${test.tier}, cost ${test.cost_minutes} min -> ${test.directory}`);
    for (const arm of test.arms) {
      if (arm.reuse) console.log(`  ${arm.arm}: reuse ${arm.reuse} -> ${arm.report}`);
      else {
        console.log(`  ${arm.arm}: action SHA256 ${arm.hash}`);
        if (arm.action.kind === 'train_probe') console.log(`  ${arm.action.guard_resumes?.continuation ? `Continue pinned ${arm.action.guard_resumes.continuation.directory}` : `Copy ${arm.action.bundle} to a fresh probe-*/latest`}; preserve model/data/RNG/LR/options; --stop-at-step ${arm.action.paired_resume ? `paired endpoint ${arm.action.paired_resume}` : `saved start+${arm.action.updates}`}${arm.action.snapshot_steps ? `, first stopping at ${arm.action.snapshot_steps.join(', ')} to keep probe-*/snapshot-STEP` : ''}; ${arm.action.guard_resumes ? `verify guard exits1/75 and allow at most${arm.action.guard_resumes.max_restarts} exact checkpoint resumes` : 'no guard resumes'}; wait up to ${STOP_TIMEOUT / 60_000} min after SIGTERM, SIGKILL and fail on timeout`);
        for (const command of arm.commands) console.log(`  ${Object.entries(command[0] === arm.action.prod_train ? trainingEnvironment(arm.action) : evaluationEnvironment(arm.action)).map(([key, value]) => `${key}=${value}`).join(' ')} ${command.map(value => JSON.stringify(value)).join(' ')}`);
      }
    }
    console.log(`  ${test.decisionCommand.map(value => JSON.stringify(value)).join(' ')} > ${test.decision}`);
  }
  if (plan.gpu && !plan.serviceOwnedByCaller) {
    console.log(`ALWAYS: systemctl --user start ${SERVICE}`);
    console.log(`systemctl --user is-active --quiet ${SERVICE}`);
    console.log(`Append actual pause {start,end,minutes,entries} to ${join(ROOT, 'budget.jsonl')}`);
  }
}

export function executionContext() {
  let signal = null, active = null;
  const check = () => { if (signal) fail(`Interrupted by ${signal}`); };
  const onSignal = name => { signal ??= name; active?.terminate(); };
  const handlers = Object.fromEntries(['SIGINT', 'SIGTERM', 'SIGHUP'].map(name => [name, () => onSignal(name)]));
  for (const [name, handler] of Object.entries(handlers)) process.on(name, handler);
  async function command(args, { directory, name = 'command', gpu = false, gpuEnvironment = GPU_ENV, critical = false, monitor, allowFailure = false } = {}) {
    if (!critical) check();
    const started = Date.now();
    const stdout = directory ? await open(join(directory, `${name}.stdout.log`), 'w') : null;
    const stderr = directory ? await open(join(directory, `${name}.stderr.log`), 'w') : null;
    let child, timer, killed = false, monitorError = null, monitorTimer, monitoring = false;
    const terminate = () => {
      if (!child || child.exitCode !== null || timer) return;
      child.kill('SIGTERM');
      timer = setTimeout(() => {
        killed = true;
        try { process.kill(-child.pid, 'SIGKILL'); } catch (error) { if (error.code !== 'ESRCH') console.error(error.message); }
      }, STOP_TIMEOUT);
    };
    try {
      if (!critical) check();
      child = spawn(args[0], args.slice(1), { detached: true, env: gpu ? { ...process.env, ...gpuEnvironment } : process.env,
        stdio: ['ignore', stdout?.fd ?? 'inherit', stderr?.fd ?? 'inherit'] });
      if (!critical) active = { terminate };
      const exited = new Promise((resolve, reject) => { child.once('error', reject); child.once('exit', (code, exitSignal) => resolve({ code, signal: exitSignal })); });
      if (monitor) {
        const poll = async () => {
          if (monitoring) return;
          monitoring = true;
          try { if (await monitor()) terminate(); }
          catch (error) { monitorError = error; terminate(); }
          finally { monitoring = false; }
        };
        monitorTimer = setInterval(poll, 1000);
      }
      const result = await exited;
      if (directory) await writeJSON(join(directory, `${name}.timing.json`), { command: args, gpu_environment: gpu ? gpuEnvironment : null, start: new Date(started).toISOString(), end: new Date().toISOString(), seconds: (Date.now() - started) / 1000, ...result, killed });
      if (killed) fail(`${name}: graceful stop timed out; process group killed`);
      if (monitorError) throw monitorError;
      if (result.code !== 0 && !allowFailure) fail(`${name} failed: exit=${result.code}, signal=${result.signal}`);
      if (!critical) check();
      return result;
    } finally {
      clearTimeout(timer); clearInterval(monitorTimer);
      if (!critical) active = null;
      await stdout?.close(); await stderr?.close();
    }
  }
  /** Short local command whose exit code is the result (no logs, not interrupted by signals). */
  async function status(args) {
    const child = spawn(args[0], args.slice(1), { stdio: 'ignore' });
    return new Promise((resolve, reject) => { child.once('error', reject); child.once('exit', code => resolve(code)); });
  }
  return { command, status, check, close() { for (const [name, handler] of Object.entries(handlers)) process.off(name, handler); } };
}

export async function preflight(plan) {
  const pending = new Set(plan.tests.map(test => `${test.entry}/${test.index}`));
  for (const test of plan.tests) {
    await requirePrerequisiteSurvival(test, pending);
    for (const destination of test.fresh_pair ? [dirname(test.fresh_pair), test.saved_treatment].flatMap(path => [path, `${path}.provenance.json`]) : []) {
      try { await stat(destination); fail('Fresh paired endpoint already exists'); }
      catch (error) { if (error.code !== 'ENOENT') throw error; }
    }
    for (const arm of test.arms) {
      await requireReferencedModel(test, arm);
      const action = arm.action;
      if (action.kind === 'report') {
        await readJSON(action.path);
        if (action.sha256 !== undefined && await fileHash(action.path) !== action.sha256) fail('Report differs from registered SHA256');
        continue;
      }
      if (arm.reuse) continue;
      if (!(await stat(action.bundle)).isDirectory()) fail(`Checkpoint is not a directory: ${action.bundle}`);
      if (action.bundle_manifest_sha256 !== undefined && await fileHash(join(action.bundle, 'manifest.json')) !== action.bundle_manifest_sha256) fail('Initial bundle differs from registered manifest SHA256');
      await stat(action.eval);
      const expected = test.report_identities?.[arm.arm];
      if (expected?.evaluator_sha256 && await fileHash(action.eval) !== expected.evaluator_sha256) fail('Evaluator differs from registered SHA256');
      if (action.kind === 'train_probe') {
        await stat(action.prod_train);
        if (action.prod_train_sha256 !== undefined && await fileHash(action.prod_train) !== action.prod_train_sha256) fail('Trainer differs from registered SHA256');
        const resume = await readJSON(join(action.bundle, 'resume.json'));
        const target = probeTarget(resume, action, test.fresh_pair ? undefined : action.paired_resume === undefined ? undefined : await readJSON(action.paired_resume));
        if ((action.snapshot_steps ?? []).some(step => step <= resume.next_step || step >= target)) fail('snapshot_steps must lie strictly between the probe start and target');
        const options = await readFile(action.options, 'utf8');
        probeOptions(options, action.option_overrides ?? {}, '/probe');
        if (!resume.recorded_options) fail('Checkpoint lacks recorded_options');
      }
    }
  }
}

export async function runArm(arm, context, test) {
  const start = Date.now();
  await mkdir(arm.directory, { recursive: true });
  context.check();
  let expectedModel = await requireReferencedModel(test, arm);
  if (arm.action.kind !== 'report') {
    arm.reuse = test.fresh_pair ? null : context.reports.get(arm.hash) ?? arm.reuse;
    if (arm.reuse) {
      try {
        const metadata = await readJSON(join(dirname(arm.reuse), 'action.json'));
        if (!metadata.completed || metadata.hash !== arm.hash) arm.reuse = null;
        else await readJSON(arm.reuse);
      } catch (error) {
        if (error.code === 'ENOENT' || error instanceof SyntaxError) arm.reuse = null;
        else throw error;
      }
    }
  }
  const action = arm.action;
  let preparedProbe;
  if (action.kind === 'train_probe' && !arm.reuse) {
    const initial = parseTrainingJSON(await readFile(join(action.bundle, 'resume.json'), 'utf8'));
    const paired = test.fresh_pair && arm.arm === 'treatment' ? await readPairedResume(test.paired_publication)
      : action.paired_resume === undefined ? undefined : await readJSON(action.paired_resume);
    const target = probeTarget(initial, action, paired);
    const probe = action.guard_resumes?.continuation?.directory ?? await mkdtemp(join(arm.directory, 'probe-'));
    const latest = join(probe, 'latest');
    if (!action.guard_resumes?.continuation) await cp(action.bundle, latest, { recursive: true, dereference: true, errorOnExist: true, force: false });
    const options = probeOptions(await readFile(action.options, 'utf8'), action.option_overrides ?? {}, probe);
    const continuation = await verifiedProbeContinuation(action, arm.directory, initial, target, options, undefined, trainingEnvironment(action));
    preparedProbe = { initial, target, probe, latest, options, continuation };
  }
  // Invalidate an older success before GPU work, after checking continuation provenance.
  await writeJSON(join(arm.directory, 'action.json'), { hash: arm.hash, action, completed: false });
  if (arm.reuse) {
    if (await realpath(arm.reuse) !== await realpath(arm.report).catch(error => { if (error.code === 'ENOENT') return arm.report; throw error; })) await copyFile(arm.reuse, arm.report);
    await Bun.write(join(arm.directory, 'reuse.log'), `Reused ${arm.reuse}\n`);
  } else if (action.kind === 'fixed_checkpoint') {
    await context.command(evaluationCommand(action, arm.report), { directory: arm.directory, name: 'eval', gpu: true, gpuEnvironment: evaluationEnvironment(action) });
  } else {
    const { initial, target, probe, latest, options, continuation } = preparedProbe;
    const optionsPath = join(arm.directory, 'options.json');
    await Bun.write(optionsPath, options);
    await trainProbeSegments({ action, probe, directory: arm.directory, initial, target, options, optionsPath,
      context, continuation, environment: trainingEnvironment(action) });
    const final = await readJSON(join(latest, 'resume.json'));
    if (final.next_step !== target) fail(`Probe did not stop at exact target: ${final.next_step} != ${target}`);
    await requireNoProbeRecovery(probe, initial);
    const identity = { entry: test.id, entry_commit: test.entry_commit, entry_sha256: test.entry_sha256,
      test_index: test.index, arm: arm.arm, action_sha256: arm.hash, action, source_manifest_sha256: await fileHash(join(action.bundle, 'manifest.json')) };
    if (test.fresh_pair && arm.arm === 'control') {
      test.pair_initial = initial;
      test.paired_publication = await publishPairedResume(test.fresh_pair, latest, identity);
    }
    if (test.fresh_pair && arm.arm === 'treatment') await readPairedResume(test.paired_publication);
    const paired = action.paired_resume === undefined ? null : assertPairedResume(
      await readFile(action.paired_resume, 'utf8'), await readFile(join(latest, 'resume.json'), 'utf8'),
      { control: await readJSON(join(test.paired_publication?.latest ?? dirname(action.paired_resume), 'config.json')),
        treatment: await readJSON(join(latest, 'config.json')) });
    if (paired) await writeJSON(join(arm.directory, 'paired-resume.json'), paired);
    if (test.fresh_pair && arm.arm === 'treatment') await writeJSON(join(arm.directory, 'paired-updates.json'),
      await pairedUpdateEvidence(test.paired_publication.probe, probe, initial.next_step, action.updates));
    await writeJSON(join(arm.directory, 'probe.json'), { directory: probe, start_step: initial.next_step, target_step: target, final_step: final.next_step, updates: final.next_step - initial.next_step });
    if (test.fresh_pair) {
      const endpoint = arm.arm === 'control' ? test.paired_publication
        : await publishPairedResume(join(test.saved_treatment, 'resume.json'), latest, identity);
      if (arm.arm === 'treatment') test.treatment_publication = endpoint;
      await writeJSON(join(arm.directory, 'endpoint.json'), endpoint);
      const manifest = await readJSON(join(endpoint.latest, 'manifest.json'));
      expectedModel = manifest.files.find(file => file.file === 'model.bpk').sha256;
    }
    await context.command(evaluationCommand(action, arm.report, latest), { directory: arm.directory, name: 'eval', gpu: true, gpuEnvironment: evaluationEnvironment(action) });
  }
  requireReportModel(await readJSON(arm.report), expectedModel);
  await writeJSON(join(arm.directory, 'timing.json'), { start: new Date(start).toISOString(), end: new Date().toISOString(), seconds: (Date.now() - start) / 1000, reused_from: arm.reuse });
  await writeJSON(join(arm.directory, 'action.json'), { hash: arm.hash, action, completed: true });
  context.reports.set(arm.hash, arm.report);
}

export async function assertFreshPair(test) {
  if (!test.paired_publication || !test.treatment_publication) fail('Fresh paired endpoints are not both published');
  const [control, treatment] = [test.paired_publication, test.treatment_publication];
  for (const endpoint of [control, treatment]) {
    await readPairedResume(endpoint);
    await requireNoProbeRecovery(endpoint.probe, test.pair_initial);
  }
  assertPairedResume(await readFile(control.path, 'utf8'), await readFile(treatment.path, 'utf8'),
    { control: await readJSON(join(control.latest, 'config.json')), treatment: await readJSON(join(treatment.latest, 'config.json')) });
  await pairedUpdateEvidence(control.probe, treatment.probe, test.pair_initial.next_step, test.arms[0].action.updates);
  for (const [index, endpoint] of [control, treatment].entries()) requireReportModel(await readJSON(test.arms[index].report), endpoint.model_sha256);
}

async function decideTest(test, context) {
  if (test.fresh_pair) await assertFreshPair(test);
  await mkdir(test.directory, { recursive: true });
  await context.command(test.decisionCommand, { directory: test.directory, name: 'decide' });
  const output = join(test.directory, 'decide.stdout.log');
  const decision = await readJSON(output);
  await copyFile(output, test.decision);
  console.log(`${test.id} test ${test.index}: ${decision.verdict} -> ${test.decision}`);
  return decision.verdict;
}

export async function execute(plan) {
  const context = executionContext();
  context.reports = new Map();
  const stopped = new Map();
  let cursor = 0;
  const skip = async (test, reason) => {
    await writeJSON(join(test.directory, 'skip.json'), { entry: test.id, test: test.index, reason });
    console.log(`${test.id} test ${test.index}: SKIPPED (${reason})`);
  };
  const finish = async test => {
    const verdict = await decideTest(test, context);
    if (verdict === 'KILLED' || verdict === 'INCONCLUSIVE') {
      if (!stopped.has(test.id)) stopped.set(test.id, new Map());
      stopped.get(test.id).set(test.index, verdict);
    }
  };
  try {
    // Complete the cheap prefix, including fully cached tests, before any pause.
    for (; cursor < plan.tests.length; cursor++) {
      const test = plan.tests[cursor];
      const reason = skipReason(test, stopped);
      if (reason) { await skip(test, reason); continue; }
      if (test.arms.some(arm => arm.gpu)) break;
      await requirePrerequisiteSurvival(test);
      for (const arm of test.arms) await runArm(arm, context, test);
      await finish(test);
    }
    if (cursor === plan.tests.length) return;
    if (plan.atStep !== null) {
      while (true) {
        context.check();
        const state = await readJSON(TRAINING_RESUME);
        if (!Number.isSafeInteger(state.next_step) || state.next_step < 0) fail('Training saved step is invalid');
        if (state.next_step >= plan.atStep) break;
        await Bun.sleep(1000);
      }
    }
    context.check();
    if (!plan.serviceOwnedByCaller) {
      const budget = budgetArithmetic(await budgetHistory(), plan.budget.requested, plan.budget.cap);
      if (!budget.allowed) fail(`Batch refused: ${budget.arithmetic}`);
    }
    // The default pause includes graceful saving and restart/active verification.
    await withProductionService(context.status, plan.serviceOwnedByCaller, async () => {
      for (; cursor < plan.tests.length; cursor++) {
        const test = plan.tests[cursor];
        const reason = skipReason(test, stopped);
        if (reason) { await skip(test, reason); continue; }
        await requirePrerequisiteSurvival(test);
        for (const arm of test.arms) await runArm(arm, context, test);
        await finish(test);
      }
    }, (start, end) => appendFile(join(ROOT, 'budget.jsonl'), `${JSON.stringify({ start: new Date(start).toISOString(), end: new Date(end).toISOString(), minutes: (end - start) / 60_000, entries: plan.tests.map(test => ({ entry: test.entry, test: test.index })) })}\n`));
  } finally { context.close(); }
}

export async function main(args = process.argv.slice(2)) {
  const options = parseArgs(args), batch = await readJSON(options.batch);
  const entries = new Map(), registrations = new Map();
  for (const spec of batch.entries ?? []) {
    if (typeof spec.entry !== 'string') fail('Batch entries require ledger paths');
    if (entries.has(spec.entry)) continue;
    const { entry, ...registration } = await resolveRegistration(spec.entry, { dryRun: options.dryRun });
    entries.set(spec.entry, entry);
    registrations.set(spec.entry, registration);
  }
  const makePlan = async () => ({ ...await buildPlan(batch, entries, { registrations, history: await budgetHistory(), cache: await cachedReports(), atStep: options.atStep }), serviceOwnedByCaller: options.serviceOwnedByCaller });
  if (options.dryRun) { const plan = await makePlan(); await preflight(plan); showPlan(plan); return; }
  await mkdir(ROOT, { recursive: true });
  const lockPath = join(ROOT, 'runner.lock');
  let lock;
  try { lock = await open(lockPath, 'wx'); }
  catch (error) { if (error.code === 'EEXIST') fail(`Another batch owns ${lockPath}; inspect its pid before removing a stale lock`); throw error; }
  try {
    await lock.writeFile(`${JSON.stringify({ pid: process.pid, start: new Date().toISOString(), batch: options.batch })}\n`);
    const plan = await makePlan();
    await preflight(plan);
    showPlan(plan);
    await execute(plan);
  } finally { await lock.close(); await rm(lockPath); }
}

if (import.meta.main) main().catch(error => { console.error(`runner: ${error.message}`); process.exitCode = 1; });
