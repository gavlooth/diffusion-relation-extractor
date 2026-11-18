#!/usr/bin/env bun
// H043 drift measurement: runs the unchanged completion-loop instrument on a trained bundle
// (and its registered probe snapshots) over the frozen 10-batch cohort and writes
// dre-completion-diagnostic-1 reports of each measured model's own unlabelled-slot statistics.
//
// Runner form:  drift-cohort-eval.mjs --bundle PROBE/latest --output REPORT --documents N
//                 --modes proposed --bootstrap 200 --threads 1 --law LAW --window S1,S2
//                 [--publish-endpoint DIR] [--paired-control DIR]
// Offline form: drift-cohort-eval.mjs --convert RAW.json --bundle BUNDLE --output REPORT --documents N --law LAW
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, readdir, rename, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';
import { assertPairedUpdates } from './runner.mjs';

export const COHORT = '/home/christos/dre-scratch/completion-loop-20261117/cohort-shaped.json';
export const INSTRUMENT = '/home/christos/dre-scratch/completion-loop-20261117/target/release/deps/diffusion_relation_extractor-152f5b0d7cc55bac';
const TEST = 'train::production_loop::source_training::triplet::completion_loop_diagnostic_tests::native_completion_loop_diagnostic';
// Measured 29-30 min per checkpoint (completion-loop-20261117); twofold headroom.
const MEASURE_SECONDS = 3600;
const fail = message => { throw new Error(message); };
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const fileSha = async path => sha256(await readFile(path));
const json = async path => JSON.parse(await readFile(path, 'utf8'));
const exists = path => stat(path).then(() => true, error => { if (error.code === 'ENOENT') return false; throw error; });
async function writeNew(path, value) { await writeFile(path, `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx' }); }

export function parseArgs(args) {
  const parsed = { window: null, publish: null, paired: null, convert: null };
  const single = { '--bundle': 'bundle', '--output': 'output', '--documents': 'documents', '--law': 'law',
    '--window': 'window', '--publish-endpoint': 'publish', '--paired-control': 'paired', '--convert': 'convert' };
  const ignored = new Set(['--modes', '--bootstrap', '--threads']);
  for (let i = 0; i < args.length; i += 2) {
    const value = args[i + 1];
    if (value === undefined) fail(`Missing value for ${args[i]}`);
    if (ignored.has(args[i])) continue;
    const key = single[args[i]];
    if (!key) fail(`Unknown argument ${args[i]}`);
    parsed[key] = value;
  }
  for (const key of ['bundle', 'output', 'documents', 'law']) if (!parsed[key]) fail(`--${key} is required`);
  parsed.documents = Number(parsed.documents);
  if (!Number.isSafeInteger(parsed.documents) || parsed.documents < 1) fail('--documents must be a positive integer');
  if (parsed.convert && (parsed.window || parsed.publish || parsed.paired)) fail('--convert measures nothing and accepts no window, publication or pairing');
  if (!parsed.convert && !parsed.window) fail('--window is required when measuring');
  parsed.window = parsed.window ? parsed.window.split(',').map(Number) : null;
  if (parsed.window && (!parsed.window.length || parsed.window.some(step => !Number.isSafeInteger(step) || step < 0)
    || parsed.window.some((step, i) => i && step <= parsed.window[i - 1]))) fail('--window must list increasing steps');
  return parsed;
}

// One measured checkpoint -> per-document statistics of the measured model's own completions.
export function documentRows(raw, cohort) {
  if (raw.format !== 'dre-completion-loop-attribution-1') fail('Raw instrument output has an unexpected format');
  if (raw.cohort_sha256 !== cohort.sha256) fail('Raw instrument output used a different cohort');
  if (raw.batches.length !== cohort.value.batches.length) fail('Raw instrument output lacks cohort batches');
  const rows = [];
  raw.batches.forEach((batch, index) => {
    const frozen = cohort.value.batches[index];
    if (batch.batch !== index || batch.native_batch_index !== frozen.native_batch_index) fail('Raw batch order differs from the cohort');
    const records = frozen.records;
    const component = batch.components.find(item => item.component === 'unknown')?.documents;
    if (!Array.isArray(component) || component.length !== records.length || batch.documents !== records.length) fail(`Batch ${index} document count differs from the cohort`);
    const seen = new Set();
    for (const row of component) {
      if (!Number.isSafeInteger(row.example) || row.example < 0 || row.example >= records.length || seen.has(row.example)) fail(`Batch ${index} has an invalid example index`);
      seen.add(row.example);
      const record = records[row.example];
      const record_sha256 = sha256(JSON.stringify(record));
      const base = { source: record.source, language: record.language, id: record.id, record_sha256,
        occurrence: `native${frozen.native_batch_index}:example${row.example}`, batch: index,
        native_batch_index: frozen.native_batch_index, unknown_slots: row.unknown_slots, gold_slots: row.gold_slots };
      if (row.unknown_slots === 0) { rows.push({ ...base, excluded: 'no unlabelled slot' }); continue; }
      const measurements = {
        unknown_empty_share: row.unknown_empty_mass / row.unknown_slots,
        unknown_entropy: row.unknown_q_marginal_entropy_nats / row.unknown_slots,
        gold_ce: row.gold_ce_objective * records.length,
      };
      if (Object.values(measurements).some(value => !Number.isFinite(value))) fail(`Nonfinite measurement in batch ${index} example ${row.example}`);
      for (const field of ['gold_event_sha256', 'matching_sha256']) if (!/^[a-f0-9]{64}$/.test(row[field] ?? '')) fail(`Batch ${index} example ${row.example} lacks the instrument ${field}`);
      rows.push({ ...base, gold_event_sha256: sha256(JSON.stringify([record_sha256, row.gold_event_sha256, row.unknown_slots])),
        matching_sha256: row.matching_sha256, measurements });
    }
  });
  return rows;
}

const SEMANTICS = {
  unknown_empty_share: 'Exact conditional EMPTY mass summed over unlabelled slots (shared root integrated, all observed gold events applied) divided by the number of unlabelled slots; the measured model\'s own all-hidden circuit.',
  unknown_entropy: 'One-draw Monte Carlo marginal entropy H(U|B) of the unlabelled-slot group divided by the number of unlabelled slots (nats per slot).',
  gold_ce: 'Instrument component-0 gold_ce_objective times the batch document count: K12 direct gold-slot CE plus own observed CE at fixed draws 8000+batch.',
  matching: 'Matching is recomputed by each measured checkpoint; matching_sha256 hashes each window checkpoint\'s instrument digest of which slot holds which observed event. gold_event_sha256 binds the record, the instrument digest of the observed gold fact identities (relation, known fields, source byte alternatives; slot-independent) and the unlabelled-slot count, so it must agree across window checkpoints and paired reports.',
  window: 'A multi-checkpoint report averages each document\'s measurements over the listed checkpoints with equal weight.',
};

export function buildReport({ checkpoints, documents, law, evaluator, cohortSha }) {
  const byOccurrence = new Map();
  for (const checkpoint of checkpoints) {
    const included = checkpoint.rows.filter(row => !row.excluded);
    if (included.length !== documents) fail(`Checkpoint ${checkpoint.step} has ${included.length} measured documents, registered ${documents}`);
    for (const row of included) {
      const prior = byOccurrence.get(row.occurrence);
      if (!prior) byOccurrence.set(row.occurrence, { row, values: [row.measurements], matchings: [row.matching_sha256] });
      else {
        if (prior.row.gold_event_sha256 !== row.gold_event_sha256) fail(`Document ${row.occurrence} changed between window checkpoints`);
        prior.values.push(row.measurements);prior.matchings.push(row.matching_sha256);
      }
    }
  }
  const rows = [...byOccurrence.values()].map(({ row, values, matchings }) => {
    if (values.length !== checkpoints.length) fail(`Document ${row.occurrence} is missing from a window checkpoint`);
    const measurements = Object.fromEntries(Object.keys(values[0]).map(key =>
      [key, values.reduce((sum, value) => sum + value[key], 0) / values.length]));
    return { source: row.source, language: row.language, id: row.id, record_sha256: row.record_sha256,
      occurrence: row.occurrence, batch: row.batch, native_batch_index: row.native_batch_index,
      unknown_slots: row.unknown_slots, gold_slots: row.gold_slots,
      matching_sha256: sha256(JSON.stringify(matchings)),
      gold_event_sha256: row.gold_event_sha256, replicates: [{ pool: 0, fresh: 0, measurements }] };
  });
  return { format: 'dre-completion-diagnostic-1', evaluator_sha256: evaluator, model_sha256: checkpoints.at(-1).model_sha256,
    bundle: { window_steps: checkpoints.map(item => item.step), checkpoints: checkpoints.map(({ rows: _rows, ...item }) => item) },
    cohort: { sha256: cohortSha, document_count: rows.length, excluded: checkpoints[0].rows.filter(row => row.excluded)
      .map(({ occurrence, id, source, gold_slots }) => ({ occurrence, id, source, gold_slots })) },
    completion_law: law, completion_replicates: { pools: 1, fresh_scores: 1 }, semantics: SEMANTICS,
    completion: { documents: rows } };
}

async function bundleIdentity(bundle) {
  const manifest = await json(join(bundle, 'manifest.json'));
  for (const entry of manifest.files) if (await fileSha(join(bundle, entry.file)) !== entry.sha256) fail(`Bundle member changed: ${bundle}/${entry.file}`);
  const resume = await json(join(bundle, 'resume.json'));
  return { step: resume.next_step, bundle, manifest_sha256: await fileSha(join(bundle, 'manifest.json')),
    model_sha256: manifest.files.find(entry => entry.file === 'model.bpk').sha256 };
}

async function measure(bundle, raw) {
  if (await exists(raw)) return;
  const directory = dirname(raw), stem = basename(raw).replace(/\.json$/, '');
  const partial = (await readdir(directory)).filter(name => name.startsWith(`${stem}.batch-`) || name === `${stem}.log`);
  if (partial.length) {
    const archive = join(directory, `${stem}.stopped-${Date.now()}`);
    await mkdir(archive);
    for (const name of partial) await rename(join(directory, name), join(archive, name));
  }
  const env = { ...process.env,
    PATH: `/home/christos/.bun/bin:/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:${process.env.PATH ?? ''}`,
    LD_LIBRARY_PATH: `/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:${process.env.LD_LIBRARY_PATH ?? ''}`,
    RUST_BACKTRACE: '1', RUST_MIN_STACK: '16777216', DRE_COMPLETION_DIAGNOSTIC_MODE: 'measure',
    DRE_COMPLETION_DIAGNOSTIC_INPUT: bundle, DRE_COMPLETION_DIAGNOSTIC_OUTPUT: raw, DRE_COMPLETION_DIAGNOSTIC_COHORT: COHORT };
  const log = Bun.file(join(directory, `${stem}.log`));
  const child = Bun.spawn(['timeout', '--foreground', '--signal=TERM', '--kill-after=60', String(MEASURE_SECONDS),
    'taskset', '-c', '5-9,15-19', INSTRUMENT, '--ignored', '--exact', TEST, '--nocapture', '--test-threads=1'],
  { env, stdout: log, stderr: log });
  const forward = () => child.kill('SIGTERM');
  process.on('SIGTERM', forward); process.on('SIGINT', forward);
  const code = await child.exited;
  process.off('SIGTERM', forward); process.off('SIGINT', forward);
  if (code !== 0 || !await exists(raw)) fail(`Instrument failed on ${bundle} (exit ${code}); see ${stem}.log`);
}

// Same start, per-update data/shape/LR and physical microbatch shapes as the reused control probe.
export async function pairedEvidence(controlProbe, treatmentProbe, initialStep, updates) {
  const rows = async path => (await readFile(path, 'utf8')).trim().split('\n').map(line => JSON.parse(line));
  const control = await rows(join(controlProbe, 'metrics.jsonl'));
  const treatment = await rows(join(treatmentProbe, 'metrics.jsonl'));
  const evidence = assertPairedUpdates(control, treatment, initialStep, updates);
  const plans = async records => {
    const files = [...new Set(records.filter(row => row.kind === 'start').map(row => row.phase_file))];
    if (!files.length || files.some(file => typeof file !== 'string')) fail('Probe lacks a phase file');
    const result = [];
    for (const file of files) for (const row of await rows(file)) if (row.kind === 'microbatch_objective_complete')
      result.push(JSON.stringify([row.step, row.microbatch, row.tokens, row.slots, row.logical_documents, row.shape]));
    return [...new Set(result)].sort();
  };
  if (JSON.stringify(await plans(control)) !== JSON.stringify(await plans(treatment))) fail('Paired physical microbatch plans differ');
  return { ...evidence, physical_microbatch_shapes_equal: true };
}

function validationSummary(metrics, step) {
  const record = metrics.findLast(row => row.kind === 'validation' && row.step === step);
  if (!record) return null;
  const mode = record.report?.modes?.proposed_entities;
  const perStep = mode?.diffusion?.per_step ?? [];
  return { step, f1: record.report.f1, step_1: perStep.find(row => row.step === 1) ?? null,
    step_12: perStep.find(row => row.step === 12) ?? null, paired_first_last: mode?.diffusion?.paired_first_last ?? null };
}

function costSummary(metrics) {
  const steps = [...new Map(metrics.filter(row => row.kind === 'step').map(row => [row.step, row])).values()];
  const seconds = steps.map(row => row.seconds);
  return { updates: steps.length, seconds_total: seconds.reduce((a, b) => a + b, 0),
    seconds_mean: seconds.reduce((a, b) => a + b, 0) / Math.max(1, seconds.length), seconds_max: Math.max(...seconds),
    per_update: steps.map(row => ({ step: row.step, seconds: row.seconds, loss: row.loss,
      completion_entropy: row.denoising?.denoising_pass?.completion_entropy ?? null,
      cuda_peak_bytes: row.cuda_memory?.peak_bytes ?? row.cuda_memory?.peak_committed_bytes ?? null })) };
}

export async function main(args = process.argv.slice(2)) {
  const options = parseArgs(args);
  const cohortBytes = await readFile(COHORT);
  const cohort = { sha256: sha256(cohortBytes), value: JSON.parse(cohortBytes) };
  const evaluator = sha256(`${await fileSha(INSTRUMENT)}:${await fileSha(new URL(import.meta.url).pathname)}`);
  const output = options.output, directory = dirname(output);
  if (options.convert) {
    const identity = await bundleIdentity(options.bundle);
    const raw = await json(options.convert);
    if (raw.model_sha256 !== undefined && raw.model_sha256 !== identity.model_sha256) fail('Raw output was measured on a different model');
    const rows = documentRows(raw, cohort);
    await writeNew(output, buildReport({ checkpoints: [{ ...identity, raw: options.convert, raw_sha256: await fileSha(options.convert), rows }],
      documents: options.documents, law: options.law, evaluator, cohortSha: cohort.sha256 }));
    return;
  }
  const probe = dirname(options.bundle);
  const final = await bundleIdentity(options.bundle);
  if (final.step !== options.window.at(-1)) fail(`Window must end at the probe endpoint ${final.step}`);
  const metrics = (await readFile(join(probe, 'metrics.jsonl'), 'utf8')).trim().split('\n').map(line => JSON.parse(line));
  if (options.paired) {
    const control = await json(join(options.paired, 'provenance.json'));
    const start = metrics.find(row => row.kind === 'start').step;
    await writeNew(join(directory, 'paired-updates.json'),
      await pairedEvidence(control.probe, probe, start, final.step - start));
  }
  const checkpoints = [];
  for (const step of options.window) {
    const bundle = step === final.step ? options.bundle : join(probe, `snapshot-${step}`);
    const identity = step === final.step ? final : await bundleIdentity(bundle);
    if (identity.step !== step) fail(`Snapshot ${bundle} is at ${identity.step}, expected ${step}`);
    const raw = join(directory, `raw-${step}.json`);
    await measure(bundle, raw);
    const value = await json(raw);
    if (value.model_sha256 !== identity.model_sha256) fail(`Instrument measured a different model at ${step}`);
    checkpoints.push({ ...identity, raw, raw_sha256: await fileSha(raw), rows: documentRows(value, cohort) });
  }
  for (const checkpoint of checkpoints) await writeNew(join(directory, `report-${checkpoint.step}.json`),
    buildReport({ checkpoints: [checkpoint], documents: options.documents, law: options.law, evaluator, cohortSha: cohort.sha256 }));
  await writeNew(join(directory, 'validation.json'), validationSummary(metrics, final.step));
  await writeNew(join(directory, 'cost.json'), costSummary(metrics));
  if (options.publish) {
    await mkdir(options.publish);
    for (const file of ['resume.json', 'config.json', 'manifest.json']) await copyFile(join(options.bundle, file), join(options.publish, file));
    await writeNew(join(options.publish, 'provenance.json'), { probe, bundle: options.bundle, ...final });
  }
  await writeNew(output, buildReport({ checkpoints, documents: options.documents, law: options.law, evaluator, cohortSha: cohort.sha256 }));
}

if (import.meta.main) main().catch(error => { console.error(`drift-cohort-eval: ${error.message}`); process.exitCode = 1; });
