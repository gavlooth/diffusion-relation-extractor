#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { appendFile, mkdir, open, readFile, rm, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { isDeepStrictEqual } from 'node:util';
import { ROOT, budgetArithmetic, evaluationCommand, evaluationEnvironment, resolveRegistration } from './runner.mjs';
import { reportIdentity } from './decide.mjs';
import { subsetReport } from './subset-report.mjs';

const fail = message => { throw new Error(message); };
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const json = path => Bun.file(path).json();
const encode = value => `${JSON.stringify(value, null, 2)}\n`;
const identity = row => Object.fromEntries(['id', 'language', 'record_sha256', 'source'].map(field => [field, row[field]]));
const key = row => JSON.stringify(identity(row));
async function fileHash(path) {
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest('hex');
}
async function requireHash(path, expected) {
  if (await fileHash(path) !== expected) fail(`Changed preparation input: ${path}`);
}
async function save(path, value) {
  const text = encode(value);
  await writeFile(path, text, { flag: 'wx' });
  return { path, sha256: hash(text) };
}

export function preparationPlan(entry) {
  if (entry.id !== 'H009-trajectory-weight-average') fail('This preparation is registered only for H009');
  const settings = entry.confirmation.preparation_plan;
  if (!settings || !isAbsolute(settings.working_directory) || settings.budget_minutes !== entry.confirmation.cost_minutes_estimate) fail('Missing registered preparation settings or budget');
  const reference = settings.native216_reference;
  if (!isAbsolute(reference?.path) || !/^[a-f0-9]{64}$/.test(reference.sha256)
    || reference.cohort_sha256 !== entry.evidence.cohort.sha256) fail('Missing pinned native216 reference');
  const directory = dirname(entry.tests[0].control.path);
  const arms = ['control', 'treatment'].map(arm => {
    const input = settings[arm], expected = entry.tests[0].report_identities[arm];
    if (!isAbsolute(input?.bundle) || !/^[a-f0-9]{64}$/.test(input.bundle_manifest_sha256)
      || input.model_sha256 !== expected.model_sha256 || expected.evaluator_sha256 !== entry.evidence.evaluator.sha256) fail(`Unregistered ${arm} preparation identity`);
    const output = entry.tests[0][arm].path;
    if (!output.endsWith('-native784.json') || dirname(output) !== directory) fail('Unexpected confirmation output path');
    const full = output.replace(/-native784\.json$/, '-native1000.json');
    const action = { kind: 'fixed_checkpoint', bundle: input.bundle, eval: entry.evidence.evaluator.path,
      documents: 1000, args: ['--draws', '16'], eval_memory_limit_bytes: 16000000000 };
    const environment = evaluationEnvironment(action);
    const command = ['timeout', '--kill-after=30', '3960', 'flock', '--wait', '300', '/tmp/dre-gpu.lock',
      'timeout', '--kill-after=30', '3600', 'nice', '-n', '10', 'env',
      ...Object.entries(environment).map(([name, value]) => `${name}=${value}`), ...evaluationCommand(action, full)];
    return { arm, ...input, expected, output, full, command };
  });
  return { ...settings, directory, evaluator: entry.evidence.evaluator, arms,
    extension_reference: join(directory, 'native784-reference.json'), provenance: join(directory, 'preparation.json'),
    native216_output: entry.tests[2].control.path, decision: join(ROOT, entry.id, 'test-0', 'decision.json'),
    budget_file: join(ROOT, 'budget.jsonl'), lock: join(ROOT, 'runner.lock') };
}

export function requireCompleteReport(report, expected, rows) {
  const mode = report?.modes?.proposed_entities;
  const actual = reportIdentity(report);
  if (Object.entries(expected).some(([field, value]) => (actual[field] ?? report[field]) !== value)) fail('Report differs from registered model/evaluator/policy');
  if (report.cohort?.records?.length !== rows || mode?.documents?.length !== rows
    || (mode.status !== undefined && mode.status !== 'complete')
    || (mode.documents_total !== undefined && mode.documents_total !== rows)
    || (mode.documents_evaluated !== undefined && mode.documents_evaluated !== rows)
    || (mode.documents_skipped !== undefined && mode.documents_skipped !== 0)
    || (mode.failures !== undefined && (!Array.isArray(mode.failures) || mode.failures.length))) fail('Incomplete preparation report');
  if (!report.candidate_selection_policy || !report.posterior_policy_sha256) fail('Missing report policy identities');
  subsetReport(report, report);
}

export function extensionReference(full, base) {
  if (full.cohort?.name !== 'native-1000-v2' || full.cohort.records.length !== 1000
    || full.cohort.split !== 'validation' || full.cohort.test_splits_opened !== false
    || full.cohort.checked_diagnostics !== false || base.cohort.records.length !== 216) fail('Expected native1000 and native216 validation inventories');
  subsetReport(full, base);
  const baseHashes = new Set(base.cohort.records.map(row => row.record_sha256));
  const baseNames = new Set(base.cohort.records.map(({ source, language, id }) => JSON.stringify([source, language, id])));
  const records = full.cohort.records.filter(row => !baseHashes.has(row.record_sha256)).map(identity);
  if (full.cohort.records.length - records.length !== 216 || records.length !== 784
    || new Set(records.map(row => row.record_sha256)).size !== 784
    || records.some(({ source, language, id }) => baseNames.has(JSON.stringify([source, language, id])))) fail('Extension is not exactly 784 unique documents disjoint from native216');
  return { cohort: { name: 'native-784-H009-v1', sha256: hash(JSON.stringify(records)), records,
    seed: full.cohort.seed, split: 'validation', checked_diagnostics: false, test_splits_opened: false,
    record_rows: 784, unique_record_hashes: 784, duplicate_record_rows: 0,
    selection: 'all native1000 rows outside native216 canonical hashes; unchanged order; identities only' },
  modes: { proposed_entities: { documents: records } } };
}

export function projectConfirmation(control, treatment, base) {
  const reference = extensionReference(control, base);
  subsetReport(treatment, control);
  const outputs = new Set(['model_sha256', 'bundle', 'manifest', 'cohort', 'modes', 'latency', 'timing']);
  for (const field of new Set([...Object.keys(control), ...Object.keys(treatment)])) {
    if (!outputs.has(field) && !isDeepStrictEqual(control[field], treatment[field])) fail(`Preparation report settings differ: ${field}`);
  }
  for (const field of ['threads', 'document_execution']) if (control.latency?.[field] !== treatment.latency?.[field]) fail(`Preparation report settings differ: latency.${field}`);
  return { reference, control: subsetReport(control, reference), treatment: subsetReport(treatment, reference) };
}

async function verifyInputs(plan) {
  await requireHash(plan.evaluator.path, plan.evaluator.sha256);
  await requireHash(plan.native216_reference.path, plan.native216_reference.sha256);
  const base = await json(plan.native216_reference.path);
  if (base.cohort.sha256 !== plan.native216_reference.cohort_sha256) fail('Native216 cohort differs from registration');
  for (const arm of plan.arms) {
    await requireHash(join(arm.bundle, 'manifest.json'), arm.bundle_manifest_sha256);
    const manifest = await json(join(arm.bundle, 'manifest.json'));
    if (manifest.optimizer_steps !== arm.next_step || manifest.files?.find(file => file.file === 'model.bpk')?.sha256 !== arm.model_sha256) fail('Bundle step/model differs from registration');
    for (const file of manifest.files) {
      const path = resolve(arm.bundle, file.file);
      if (!path.startsWith(`${resolve(arm.bundle)}/`)) fail('Manifest file is outside its bundle');
      await requireHash(path, file.sha256);
    }
  }
  return base;
}

async function evaluate(arm, directory, cwd) {
  const stdout = await open(join(directory, `${arm.arm}.stdout.log`), 'wx');
  const stderr = await open(join(directory, `${arm.arm}.stderr.log`), 'wx');
  const start = Date.now();
  let child, interrupted = false, timer;
  const stop = () => {
    interrupted = true;
    if (!child?.pid) return;
    try { process.kill(-child.pid, 'SIGTERM'); } catch (error) { if (error.code !== 'ESRCH') throw error; }
    timer ??= setTimeout(() => { try { process.kill(-child.pid, 'SIGKILL'); } catch (error) { if (error.code !== 'ESRCH') throw error; } }, 30_000);
  };
  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(signal, stop);
  try {
    child = spawn(arm.command[0], arm.command.slice(1), { cwd, detached: true, stdio: ['ignore', stdout.fd, stderr.fd] });
    const result = await new Promise((resolve, reject) => {
      child.once('error', reject); child.once('close', (code, signal) => resolve({ code, signal }));
    });
    await save(join(directory, `${arm.arm}.timing.json`), { command: arm.command, cwd,
      start: new Date(start).toISOString(), end: new Date().toISOString(), seconds: (Date.now() - start) / 1000, ...result });
    if (interrupted || result.code !== 0) fail(`Preparation ${arm.arm} failed: exit=${result.code}, signal=${result.signal}`);
  } finally {
    clearTimeout(timer);
    for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.off(signal, stop);
    await stdout.close(); await stderr.close();
  }
}

async function prepare(plan, registration) {
  const base = await verifyInputs(plan);
  const budgetText = await readFile(plan.budget_file, 'utf8').catch(error => { if (error.code === 'ENOENT') return ''; throw error; });
  const history = budgetText.split('\n').filter(Boolean).map(line => JSON.parse(line));
  const budget = budgetArithmetic(history, plan.budget_minutes, plan.daily_pause_minutes);
  if (!budget.allowed) fail(budget.arithmetic);
  await mkdir(plan.directory);
  const start = Date.now();
  try {
    // Keep the full reports out of stdout; only identity inventories are read for selection.
    await evaluate(plan.arms[0], plan.directory, plan.working_directory);
    const controlBytes = await readFile(plan.arms[0].full);
    const control = JSON.parse(controlBytes);
    requireCompleteReport(control, plan.arms[0].expected, 1000);
    const reference = extensionReference(control, base);
    const referenceFile = await save(plan.extension_reference, reference);
    await evaluate(plan.arms[1], plan.directory, plan.working_directory);
    const treatmentBytes = await readFile(plan.arms[1].full);
    const treatment = JSON.parse(treatmentBytes);
    requireCompleteReport(treatment, plan.arms[1].expected, 1000);
    const projected = projectConfirmation(control, treatment, base);
    await verifyInputs(plan);
    const sources = {}, reports = {};
    for (const arm of plan.arms) {
      sources[arm.arm] = { path: arm.full, sha256: hash(arm.arm === 'control' ? controlBytes : treatmentBytes),
        ...reportIdentity(arm.arm === 'control' ? control : treatment), bundle: arm.bundle, bundle_manifest_sha256: arm.bundle_manifest_sha256 };
      await requireHash(arm.full, sources[arm.arm].sha256);
      reports[arm.arm] = { ...await save(arm.output, projected[arm.arm]), ...reportIdentity(projected[arm.arm]) };
      await save(`${arm.output}.provenance.json`, { source: sources[arm.arm], reference: referenceFile,
        native216_reference: plan.native216_reference, output: reports[arm.arm], selection: 'subset-report.mjs exact identity multiset; no metric selection' });
    }
    await save(plan.provenance, { entry_commit: registration.entry_commit, entry_sha256: registration.entry_sha256,
      tool_sha256: await fileHash(fileURLToPath(import.meta.url)), subset_tool_sha256: await fileHash(fileURLToPath(new URL('./subset-report.mjs', import.meta.url))),
      budget, native216_reference: plan.native216_reference, reference: referenceFile, sources, reports });
    console.log(JSON.stringify({ preparation: plan.provenance, documents: 784, cohort_sha256: reference.cohort.sha256 }));
  } finally {
    const end = Date.now();
    await appendFile(plan.budget_file, `${JSON.stringify({ start: new Date(start).toISOString(), end: new Date(end).toISOString(),
      minutes: (end - start) / 60_000, entries: [{ entry: registration.entry.id, test: 0 }],
      purpose: 'H009 confirmation preparation; production remains running; elapsed time charged conservatively' })}\n`);
  }
}

export function requireConfirmationDecision(decision, registration, preparation) {
  if (decision.id !== registration.entry.id || decision.test_index !== 0 || !['SURVIVES', 'KILLED'].includes(decision.verdict)
    || decision.entry_commit !== registration.entry_commit || decision.entry_sha256 !== registration.entry_sha256
    || preparation.entry_commit !== registration.entry_commit || preparation.entry_sha256 !== registration.entry_sha256) fail('Confirmation decision is not frozen under this registration');
  for (const arm of ['control', 'treatment']) {
    const report = preparation.reports[arm], inventory = decision.report_inventory?.[arm];
    if (decision.cohort_sha256 !== report.cohort_sha256 || Object.entries(inventory ?? {}).length === 0
      || ['sha256', 'model_sha256', 'evaluator_sha256', 'cohort_sha256'].some(field => inventory[field] !== report[field])) fail('Confirmation decision differs from prepared reports');
  }
}

async function reference216(plan, registration) {
  const preparation = await json(plan.provenance), decision = await json(plan.decision);
  requireConfirmationDecision(decision, registration, preparation);
  for (const file of [preparation.reference, ...Object.values(preparation.sources), ...Object.values(preparation.reports)]) await requireHash(file.path, file.sha256);
  for (const arm of ['control', 'treatment']) await requireHash(decision.reports[arm], decision.report_inventory[arm].sha256);
  await requireHash(plan.native216_reference.path, plan.native216_reference.sha256);
  const source = await json(plan.arms[0].full), base = await json(plan.native216_reference.path);
  requireCompleteReport(source, plan.arms[0].expected, 1000);
  const output = await save(plan.native216_output, subsetReport(source, base));
  await save(`${plan.native216_output}.provenance.json`, { source: preparation.sources.control,
    reference: plan.native216_reference, decision: { path: plan.decision, sha256: await fileHash(plan.decision) },
    preparation: { path: plan.provenance, sha256: await fileHash(plan.provenance) }, output,
    selection: 'subset-report.mjs exact native216 identity multiset; only after frozen confirmation decision' });
  console.log(JSON.stringify({ output, documents: 216, cohort_sha256: base.cohort.sha256 }));
}

export async function main(args = process.argv.slice(2)) {
  const [entryPath, step, dryRun] = args;
  if (!entryPath || !['prepare', 'reference216'].includes(step) || (dryRun !== undefined && dryRun !== '--dry-run') || args.length > 3) fail('Usage: prepare-h009-confirmation.mjs ENTRY prepare|reference216 [--dry-run]');
  const registration = await resolveRegistration(entryPath, { dryRun: dryRun === '--dry-run' });
  const plan = preparationPlan(registration.entry);
  if (dryRun) {
    console.log(encode({ step, draft: registration.draft === true, entry_sha256: registration.entry_sha256,
      budget_minutes: step === 'prepare' ? plan.budget_minutes : 0, daily_pause_minutes: plan.daily_pause_minutes,
      measured_native216_seconds: [463, 483], estimated_two_native1000_minutes: [2 * 463 * 1000 / 216 / 60, 2 * 483 * 1000 / 216 / 60],
      cwd: plan.working_directory, service_changes: 'none; production training stays running',
      inputs: { evaluator: plan.evaluator, native216_reference: plan.native216_reference },
      commands: step === 'prepare' ? plan.arms.map(({ arm, bundle, bundle_manifest_sha256, model_sha256, full, output, command }) => ({ arm, bundle, bundle_manifest_sha256, model_sha256, full, output, command })) : [],
      projection: step === 'prepare' ? 'Freeze identity-only native784 reference after control, before treatment; require complete native1000 reports, identical exact multisets, 784 unique hashes disjoint from native216; project both with subset-report.mjs; preserve hashes/provenance.'
        : { requires: plan.decision, verifies: 'same registration, admitted verdict, report byte hashes and identities', source: plan.arms[0].full, reference: plan.native216_reference.path, output: plan.native216_output } }));
    return;
  }
  if (registration.entry.review.status !== 'approved') fail('Independent review approval is required before preparation');
  const lock = await open(plan.lock, 'wx');
  try {
    await lock.writeFile(encode({ pid: process.pid, entry: registration.entry.id, step }));
    if (step === 'prepare') await prepare(plan, registration);
    else await reference216(plan, registration);
  } finally { await lock.close(); await rm(plan.lock); }
}

if (import.meta.main) main().catch(error => { console.error(`prepare-h009-confirmation: ${error.message}`); process.exitCode = 1; });
