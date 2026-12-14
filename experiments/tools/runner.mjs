#!/usr/bin/env bun
// Scores registered experiment tests from saved evidence: a report action pairs two saved reports for
// decide.mjs, and a dedicated offline test runs its registered CPU command. The runner starts no training
// or evaluation and never stops, starts or checks a training service; Python training and extraction are
// run by hand under the repository's cost and launch rules, and their saved reports enter as report actions.
import { createHash } from 'node:crypto';
import { copyFile, mkdir, open, readFile, rename, rm } from 'node:fs/promises';
import { dirname, isAbsolute, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { createReadStream } from 'node:fs';
import { reportIdentity } from './decide.mjs';

// DRE_EXPERIMENTS_ROOT moves the directory that receives decisions, copied reports and the runner lock.
export const ROOT = process.env.DRE_EXPERIMENTS_ROOT || '/home/christos/dre-scratch/experiments';
// A dedicated offline test runs its registered command on the CPU; its stdout is the decision JSON.
export function dedicatedCommand(entryPath, index, directory, command) {
  return command.trim().split(/\s+/).map(word => word === 'bun' ? process.execPath : word === 'ENTRY' ? entryPath
    : word === 'TEST' ? String(index) : word === 'REPORTS_DIR' ? join(directory, 'reports') : word);
}
// After SIGTERM, a command gets this long to exit before its process group is killed: a safety ceiling.
const GRACEFUL_STOP_MS = 30 * 60_000;
const tools = dirname(fileURLToPath(import.meta.url));
const fail = message => { throw new Error(message); };
const nonnegative = value => typeof value === 'number' && Number.isFinite(value) && value >= 0;

async function fileHash(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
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
  if (!test.prerequisites.includes(index)) fail(`Test ${index} must be a registered prerequisite`);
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

export function refusalReasons(entry, index) {
  const reasons = [];
  if (entry?.review?.status !== 'approved') reasons.push('review.status must be approved');
  if (['killed', 'deployed', 'withdrawn'].includes(entry?.status)) reasons.push(`status is ${entry.status}`);
  if (!/^H\d{3,}-[a-z0-9]+(?:-[a-z0-9]+)*$/.test(entry?.id ?? '')) reasons.push('invalid entry id');
  if (!Number.isSafeInteger(index) || index < 0 || !entry?.tests?.[index]) reasons.push('test index is out of range');
  return reasons;
}

// The ledger keeps fixed_checkpoint and train_probe actions of the retired Rust build as historical
// records (validate-entry.mjs still parses them); the runner scores only saved reports.
function validateAction(action) {
  if (action?.kind === 'fixed_checkpoint' || action?.kind === 'train_probe') {
    fail(`${action.kind} actions ran the retired Rust trainer and evaluator; run Python training or extraction by hand and register its saved report as a report action`);
  }
  if (action?.kind !== 'report') fail('Unknown action kind');
  if (typeof action.path !== 'string' || !isAbsolute(action.path)) fail('report.path must be an absolute path');
}

// Loaded entries are keyed by the absolute ledger path.
export function buildPlan(batch, entries, { registrations = new Map(), root = ROOT } = {}) {
  if (!Array.isArray(batch?.entries) || !batch.entries.length) fail('Batch entries must be a nonempty array');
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
    if (!dedicated) { validateAction(test.control); validateAction(test.treatment); }
    return { entry: spec.entry, id: entry.id, index: spec.test, tier: test.tier, cost_minutes: test.cost_minutes,
      directory: join(root, entry.id, `test-${spec.test}`), test, prerequisites: prerequisiteTests(entry, spec.test),
      runs_regardless_of: test.runs_regardless_of ?? [], dedicated, ...registrations.get(spec.entry) };
  }).sort((a, b) => a.tier - b.tier || a.cost_minutes - b.cost_minutes);
  // Keep selected prerequisites and explicitly ignored earlier verdicts in registration order.
  const pending = [...tests]; tests.length = 0;
  while (pending.length) {
    const next = pending.findIndex(test => ![...test.prerequisites, ...test.runs_regardless_of].some(index => pending.some(prior => prior.entry === test.entry && prior.index === index)));
    if (next < 0) fail('Selected prerequisite tests contain a cycle');
    tests.push(...pending.splice(next, 1));
  }
  for (const selected of tests) {
    if (selected.dedicated) {
      selected.arms = [];
      selected.decisionCommand = dedicatedCommand(selected.entry, selected.index, selected.directory, selected.test.command);
    } else {
      selected.arms = ['control', 'treatment'].map(arm => {
        const action = selected.test[arm], directory = join(selected.directory, arm);
        return { arm, action, directory, source: action.path, report: join(directory, 'report.json') };
      });
      selected.decisionCommand = [process.execPath, join(tools, 'decide.mjs'), selected.entry,
        selected.arms[0].report, selected.arms[1].report, '--test-index', String(selected.index)];
    }
    selected.decision = join(selected.directory, 'decision.json');
    delete selected.test;
  }
  return { tests };
}

export function parseArgs(args) {
  const parsed = { batch: null, dryRun: false };
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--dry-run' && !parsed.dryRun) parsed.dryRun = true;
    else if (args[i] === '--batch' && parsed.batch === null && args[i + 1] && !args[i + 1].startsWith('--')) parsed.batch = args[++i];
    else if (args[i] === '--at-step' || args[i] === '--service-owned-by-caller') fail(`${args[i]} belonged to the retired training pause; the runner scores saved reports only`);
    else fail(`Unknown or invalid argument: ${args[i]}`);
  }
  if (!parsed.batch) fail('Usage: runner.mjs --batch BATCH.json [--dry-run]');
  return parsed;
}

async function readJSON(path) { return JSON.parse(await readFile(path, 'utf8')); }
async function writeJSON(path, value) {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.${process.pid}.tmp`;
  await Bun.write(temporary, `${JSON.stringify(value, null, 2)}\n`);
  await rename(temporary, path);
}

function showPlan(plan) {
  for (const test of plan.tests) {
    console.log(`${test.id} test ${test.index}, tier ${test.tier}, cost ${test.cost_minutes} min -> ${test.directory}`);
    for (const arm of test.arms) console.log(`  ${arm.arm}: copy ${arm.source} -> ${arm.report}`);
    console.log(`  ${test.decisionCommand.map(value => JSON.stringify(value)).join(' ')} > ${test.decision}`);
  }
}

export function executionContext() {
  let signal = null, active = null;
  const check = () => { if (signal) fail(`Interrupted by ${signal}`); };
  const onSignal = name => { signal ??= name; active?.terminate(); };
  const handlers = Object.fromEntries(['SIGINT', 'SIGTERM', 'SIGHUP'].map(name => [name, () => onSignal(name)]));
  for (const [name, handler] of Object.entries(handlers)) process.on(name, handler);
  async function command(args, { directory, name = 'command' } = {}) {
    check();
    const started = Date.now();
    const stdout = await open(join(directory, `${name}.stdout.log`), 'w');
    const stderr = await open(join(directory, `${name}.stderr.log`), 'w');
    let child, timer, killed = false;
    const terminate = () => {
      if (!child || child.exitCode !== null || timer) return;
      child.kill('SIGTERM');
      timer = setTimeout(() => {
        killed = true;
        try { process.kill(-child.pid, 'SIGKILL'); } catch (error) { if (error.code !== 'ESRCH') console.error(error.message); }
      }, GRACEFUL_STOP_MS);
    };
    try {
      child = spawn(args[0], args.slice(1), { detached: true, env: process.env, stdio: ['ignore', stdout.fd, stderr.fd] });
      active = { terminate };
      const result = await new Promise((resolve, reject) => {
        child.once('error', reject); child.once('exit', (code, exitSignal) => resolve({ code, signal: exitSignal }));
      });
      await writeJSON(join(directory, `${name}.timing.json`), { command: args, start: new Date(started).toISOString(),
        end: new Date().toISOString(), seconds: (Date.now() - started) / 1000, ...result, killed });
      if (killed) fail(`${name}: graceful stop timed out; process group killed`);
      if (result.code !== 0) fail(`${name} failed: exit=${result.code}, signal=${result.signal}`);
      check();
      return result;
    } finally {
      clearTimeout(timer);
      active = null;
      await stdout.close(); await stderr.close();
    }
  }
  return { command, check, close() { for (const [name, handler] of Object.entries(handlers)) process.off(name, handler); } };
}

export async function preflight(plan) {
  const pending = new Set(plan.tests.map(test => `${test.entry}/${test.index}`));
  for (const test of plan.tests) {
    await requirePrerequisiteSurvival(test, pending);
    for (const arm of test.arms) {
      await readJSON(arm.source);
      if (arm.action.sha256 !== undefined && await fileHash(arm.source) !== arm.action.sha256) fail('Report differs from registered SHA256');
    }
  }
}

// The saved report is copied beside its decision, so the test directory keeps the exact bytes scored. The
// registered SHA256 is checked on the copied bytes in a temporary file beside the report, which is renamed
// into place only after it passes; a source that changes during the copy cannot reach decide.mjs.
export async function runArm(arm, context) {
  const start = Date.now();
  await mkdir(arm.directory, { recursive: true });
  context.check();
  await writeJSON(join(arm.directory, 'action.json'), { action: arm.action, completed: false });
  const copy = `${arm.report}.${process.pid}.copy`;
  try {
    await copyFile(arm.source, copy);
    if (arm.action.sha256 !== undefined && await fileHash(copy) !== arm.action.sha256) fail('Report differs from registered SHA256');
    await rename(copy, arm.report);
  } finally { await rm(copy, { force: true }); }
  await writeJSON(join(arm.directory, 'timing.json'), { start: new Date(start).toISOString(), end: new Date().toISOString(),
    seconds: (Date.now() - start) / 1000, copied_from: arm.source });
  await writeJSON(join(arm.directory, 'action.json'), { action: arm.action, completed: true });
}

async function decideTest(test, context) {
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
  const stopped = new Map();
  try {
    for (const test of plan.tests) {
      const reason = skipReason(test, stopped);
      if (reason) {
        await writeJSON(join(test.directory, 'skip.json'), { entry: test.id, test: test.index, reason });
        console.log(`${test.id} test ${test.index}: SKIPPED (${reason})`);
        continue;
      }
      await requirePrerequisiteSurvival(test);
      for (const arm of test.arms) await runArm(arm, context);
      const verdict = await decideTest(test, context);
      if (verdict === 'KILLED' || verdict === 'INCONCLUSIVE') {
        if (!stopped.has(test.id)) stopped.set(test.id, new Map());
        stopped.get(test.id).set(test.index, verdict);
      }
    }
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
  const plan = buildPlan(batch, entries, { registrations });
  if (options.dryRun) { await preflight(plan); showPlan(plan); return; }
  await mkdir(ROOT, { recursive: true });
  const lockPath = join(ROOT, 'runner.lock');
  let lock;
  try { lock = await open(lockPath, 'wx'); }
  catch (error) { if (error.code === 'EEXIST') fail(`Another batch owns ${lockPath}; inspect its pid before removing a stale lock`); throw error; }
  try {
    await lock.writeFile(`${JSON.stringify({ pid: process.pid, start: new Date().toISOString(), batch: options.batch })}\n`);
    await preflight(plan);
    showPlan(plan);
    await execute(plan);
  } finally { await lock.close(); await rm(lockPath); }
}

if (import.meta.main) main().catch(error => { console.error(`runner: ${error.message}`); process.exitCode = 1; });
