#!/usr/bin/env bun
// H016 adapter: turns the frozen synthetic probe's raw output (synthetic.json +
// checkpoint-{40,48,56,64}.bpk module snapshots) into the paired arithmetic reports
// consumed by runner's offline decide. Mechanical sums/validation/hashes only:
// no learned-effect judgement, no tuning, no extra numerical work.
//
// Frozen probe contract:
//   - rust test `triplet_head::tests::gpu_soft_diffusion_synthetic`, env
//     DRE_TEST_GPU=1, DRE_SOFT_DIFFUSION_PROBE_OUTPUT=<absolute fresh output dir>
//   - rust writes raw synthetic.json + checkpoint-{40,48,56,64}.bpk
//   - JSON interface exactly as validated below
import { createHash } from 'node:crypto';
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { validateEntryFile } from './validate-entry.mjs';

export const POLICY = 'H016-synthetic-v1';
export const STEPS = [40, 48, 56, 64];
export const REQUIRED_CHECKS = ['state_normalization', 'source_immutability', 'detached_state', 'supplied_constraints', 'document_graph', 'finite_backward', 'last_circuit_output'];
const sha = value => createHash('sha256').update(value).digest('hex');
const canonical = value => Array.isArray(value) ? `[${value.map(canonical).join(',')}]`
  : value && typeof value === 'object' ? `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}` : JSON.stringify(value);
const mean = values => { for (const v of values) if (!Number.isFinite(v) || v < 0) throw Error('NLL aggregates must be finite and nonnegative'); if (!values.length) throw Error('empty aggregate'); return values.reduce((a, b) => a + b, 0) / values.length; };

export function validateRaw(raw, { fixture_sha256, heldout } = {}) {
  const errors = [];
  if (raw?.policy !== POLICY) errors.push(`policy must be ${POLICY}`);
  if (raw.completed_updates !== 64) errors.push('completed_updates must be 64');
  if (!Array.isArray(raw.checkpoints) || JSON.stringify(raw.checkpoints) !== JSON.stringify(STEPS)) errors.push(`checkpoints must be ${JSON.stringify(STEPS)}`);
  if (fixture_sha256 !== undefined) {
    if (typeof raw.fixture_sha256 !== 'string' || raw.fixture_sha256 !== fixture_sha256) errors.push('raw fixture_sha256 must equal the actual source fixture file hash');
  }
  if (!Array.isArray(raw.checks) || raw.checks.length !== REQUIRED_CHECKS.length) errors.push('checks length mismatch');
  for (const name of REQUIRED_CHECKS) {
    const check = raw.checks?.find(c => c.name === name);
    if (!check) errors.push(`missing check ${name}`);
    else if (check.executed !== true || check.passed !== true) errors.push(`check ${name} must be executed and passed`);
  }
  if (!Array.isArray(raw.documents) || raw.documents.length !== 32) errors.push('exactly 32 documents required');
  const seen = new Set();
  for (const doc of raw.documents ?? []) {
    const identity = canonical([doc?.source, doc?.language, doc?.id, doc?.record_sha256]);
    if (seen.has(identity)) errors.push(`duplicate document identity ${identity}`);
    seen.add(identity);
  }
  if (seen.size !== 32) errors.push('32 distinct complete canonical identities required');
  if (heldout !== undefined) {
    if (!Array.isArray(heldout) || heldout.length !== 32) errors.push('heldout fixture records must be exactly 32');
    else {
      const expected = new Map(heldout.map(record => [canonical([record.id, record.record_sha256]), record]));
      for (const doc of raw.documents ?? []) {
        const key = canonical([doc.id, doc.record_sha256]);
        if (!expected.has(key)) errors.push(`raw document ${doc?.id} is not a fixture heldout record`);
        else expected.delete(key);
      }
      if (expected.size !== 0) errors.push('raw documents do not cover every fixture heldout record');
    }
  }
  for (const doc of raw.documents ?? []) {
    for (const field of ['source', 'language', 'id', 'record_sha256']) if (typeof doc?.[field] !== 'string' || !doc[field].trim()) errors.push(`document ${field} required`);
    if (doc?.source !== 'synthetic' || doc?.language !== 'und') errors.push(`document ${doc?.id} source/language mismatch recorded contract`);
    if (!Array.isArray(doc.samples) || doc.samples.length !== 4) errors.push(`document ${doc?.id}: exactly 4 samples required`);
    const steps = new Set();
    for (const sample of doc.samples ?? []) {
      if (!STEPS.includes(sample.checkpoint)) errors.push(`document ${doc?.id}: unknown checkpoint ${sample?.checkpoint}`);
      if (steps.has(sample.checkpoint)) errors.push(`document ${doc?.id}: duplicate checkpoint ${sample.checkpoint}`);
      steps.add(sample.checkpoint);
      for (const key of ['first', 'last']) {
        const block = sample[key];
        for (const field of ['gold_nll', 'tp', 'fp', 'fn_', 'repeated', 'invalid']) {
          const v = block?.[field];
          if (!Number.isFinite(v) || v < 0) errors.push(`sample ${sample?.checkpoint} ${key}.${field} must be finite nonnegative`);
          if (field !== 'gold_nll' && !Number.isInteger(v)) errors.push(`sample ${sample?.checkpoint} ${key}.${field} must be an integer count`);
        }
      }
      if (!Array.isArray(sample.reveal_nll) || sample.reveal_nll.length !== 5 || sample.reveal_nll.some(v => !Number.isFinite(v) || v < 0)) errors.push(`sample ${sample?.checkpoint} reveal_nll must be [k0..k4] nonnegative`);
      for (const field of ['wrong_first_nll', 'wrong_last_nll']) if (!Number.isFinite(sample[field]) || sample[field] < 0) errors.push(`sample ${sample?.checkpoint} ${field} must be finite nonnegative`);
      const graph = sample.graph;
      for (const field of ['full_correct_nll', 'full_wrong_nll', 'self_correct_nll', 'self_wrong_nll', 'repeat_full_abs_nll', 'repeat_self_abs_nll']) if (!Number.isFinite(graph?.[field]) || graph[field] < 0) errors.push(`sample ${sample?.checkpoint} graph.${field} must be finite nonnegative`);
    }
  }
  return errors;
}

export function modelIdentity(checkpoints) {
  // model identity = SHA256 of canonical ordered [{step, sha256}] snapshots; multi-checkpoint summary.
  const ordered = STEPS.map(step => {
    const entry = checkpoints.find(c => c.step === step);
    if (!entry || !/^[a-f0-9]{64}$/.test(entry.sha256)) throw Error(`checkpoint snapshot ${step} missing or malformed`);
    return { step, sha256: entry.sha256 };
  });
  return sha(canonical(ordered));
}

export function evaluatorIdentity({ harness_sha256, adapter_sha256, source_commit }) {
  for (const [name, value] of Object.entries({ harness_sha256, adapter_sha256, source_commit })) if (typeof value !== 'string' || !value.trim()) throw Error(`${name} required for evaluator identity`);
  return sha(canonical({ kind: 'H016-synthetic-evaluator', harness_sha256, adapter_sha256, source_commit }));
}

export function documentMetrics(doc) {
  // Mechanical means across the 4 samples of this document.
  const s = (field, fn = x => x) => mean(doc.samples.map(sample => fn(sample[field])));
  return {
    fixed_target_k0: s('reveal_nll', arr => arr[0]),
    fixed_target_k4: s('reveal_nll', arr => arr[4]),
    wrong_first: s('wrong_first_nll'),
    wrong_last: s('wrong_last_nll'),
    graph_control: mean(doc.samples.map(sample => (sample.graph.full_wrong_nll + sample.graph.self_correct_nll) / 2)),
    graph_treatment: mean(doc.samples.map(sample => (sample.graph.full_correct_nll + sample.graph.self_wrong_nll + sample.graph.repeat_full_abs_nll + sample.graph.repeat_self_abs_nll) / 2)),
    first_gold_nll: s('first', x => x.gold_nll),
    last_gold_nll: s('last', x => x.gold_nll),
    first_tp: s('first', x => x.tp), first_fp: s('first', x => x.fp), first_fn: s('first', x => x.fn_),
    first_repeated: s('first', x => x.repeated), first_invalid: s('first', x => x.invalid),
    last_tp: s('last', x => x.tp), last_fp: s('last', x => x.fp), last_fn: s('last', x => x.fn_),
    last_repeated: s('last', x => x.repeated), last_invalid: s('last', x => x.invalid),
  };
}

export function buildReports({ raw, checkpoints, harness_sha256, adapter_sha256, source_commit, fixture_sha256, heldout }) {
  const errors = validateRaw(raw, { fixture_sha256, heldout });
  if (errors.length) throw Error(`raw synthetic output invalid: ${errors.join('; ')}`);
  const model = modelIdentity(checkpoints);
  const evaluator = evaluatorIdentity({ harness_sha256, adapter_sha256, source_commit });
  const identities = raw.documents.map(doc => ({ source: doc.source, language: doc.language, id: doc.id, record_sha256: doc.record_sha256 }));
  const cohort = { name: POLICY, sha256: sha(canonical({ policy: POLICY, identities, fixture_sha256, raw_sha256: sha(canonical(raw)) })), records: identities };
  const rows = raw.documents.map((doc, index) => {
    const m = documentMetrics(doc);
    return { identity: identities[index], stages: { gold: 1, fixed_target_nll: m.fixed_target_k0, wrong_state_nll: m.wrong_first, graph_nll: m.graph_control }, raw: m };
  });
  const treatmentRows = raw.documents.map((doc, index) => {
    const m = documentMetrics(doc);
    return { identity: identities[index], stages: { gold: 1, fixed_target_nll: m.fixed_target_k4, wrong_state_nll: m.wrong_last, graph_nll: m.graph_treatment }, raw: m };
  });
  const semantics = 'H016 synthetic probe: paired fixed-target reveal (k0 vs k4), wrong-state denoising (step1 vs step4), and graph communication noise-penalized difference-in-differences means. Mechanical sums only; learned effects are reported, not judged.';
  const report = (armRows, armLabel) => ({
    version: 1,
    evaluator_sha256: evaluator,
    model_sha256: model,
    cohort,
    semantics: `${semantics} arm=${armLabel}`,
    modes: {
      proposed_entities: {
        documents: armRows.map(row => ({ ...row.identity, counts: {} })),
        loss_stages: { documents: armRows.map(row => ({ ...row.identity, stages: row.stages })) },
      },
    },
  });
  const control = report(rows, 'control');
  const treatment = report(treatmentRows, 'treatment');
  for (const [label, value] of [['control', control], ['treatment', treatment]]) {
    if (value.modes.proposed_entities.documents.length !== 32 || value.modes.proposed_entities.loss_stages.documents.length !== 32) throw Error(`${label} report row parity failed`);
    for (const [i, identity] of identities.entries()) {
      const a = value.modes.proposed_entities.documents[i], b = value.modes.proposed_entities.loss_stages.documents[i];
      if (canonical(identity) !== canonical(Object.fromEntries(Object.entries(a).filter(([key]) => key !== 'counts'))) || canonical(Object.fromEntries(Object.entries(a).filter(([key]) => key !== 'counts'))) !== canonical(Object.fromEntries(Object.entries(b).filter(([key]) => key !== 'stages')))) throw Error(`${label} report identity parity failed at ${i}`);
    }
  }
  return { control, treatment, identities, model, evaluator, cohort };
}

export async function prepare(entryPath, probeDir, { harnessBinary, source_commit, outputPath, fixturePath } = {}) {
  const { entry, commit } = await validateEntryFile(resolve(entryPath));
  if (entry.id !== 'H016-synthetic-soft-denoising' || entry.review.status !== 'approved' || entry.tests?.[0]?.tier !== 2) throw Error('H016 registration not approved for synthetic execution');
  const adapter_sha256 = sha(await readFile(fileURLToPath(import.meta.url)));
  const harness_sha256 = sha(await readFile(resolve(harnessBinary)));
  const resolvedCommit = source_commit ?? (await Bun.$`git -C ${resolve(dirname(fileURLToPath(import.meta.url)), '../..')} rev-parse HEAD`.text()).trim();
  const fixtureBytes = await readFile(resolve(fixturePath));
  const fixture_sha256 = sha(fixtureBytes);
  const fixture = JSON.parse(fixtureBytes.toString('utf8'));
  const heldout = fixture.documents.filter(doc => doc.split === 'heldout').map(doc => ({ id: doc.id, record_sha256: doc.record_sha256 }));
  const rawPath = join(resolve(probeDir), 'synthetic.json');
  const raw = JSON.parse(await readFile(rawPath, 'utf8'));
  const checkpoints = [];
  for (const step of STEPS) {
    const file = join(resolve(probeDir), `checkpoint-${step}.bpk`);
    checkpoints.push({ step, file, sha256: sha(await readFile(file)) });
  }
  const { control, treatment, identities, model, evaluator, cohort } = buildReports({ raw, checkpoints, harness_sha256, adapter_sha256, source_commit: resolvedCommit, fixture_sha256, heldout });
  const out = resolve(outputPath ?? '/home/christos/dre-scratch/experiments/H016-synthetic-soft-denoising/reports');
  await mkdir(out, { recursive: true });
  const texts = {
    'reveal-k0.json': JSON.stringify(control, null, 2) + '\n',
    'reveal-k4.json': JSON.stringify(treatment, null, 2) + '\n',
    'evidence.json': JSON.stringify({ policy: POLICY, entry_commit: commit, adapter_sha256, harness_sha256, source_commit: resolvedCommit, fixture_sha256, model_sha256: model, evaluator_sha256: evaluator, cohort_sha256: cohort.sha256, checkpoints, raw_aggregates: raw.documents.map((doc, index) => ({ identity: identities[index], metrics: documentMetrics(doc) })), raw_checks: raw.checks, original_raw_sha256: sha(canonical(raw)) }, null, 2) + '\n',
  };
  texts['admission.json'] = JSON.stringify({ entry_commit: commit, entry_sha256: sha(await readFile(resolve(entryPath))), evaluator_sha256: evaluator, cohort_sha256: cohort.sha256, model_sha256: model, files: Object.entries(texts).map(([file, bytes]) => ({ file, sha256: sha(bytes) })), rows_per_arm: 32, all_invariants_passed: true, probe_seconds_cap: 300 }, null, 2) + '\n';
  for (const name of Object.keys(texts)) {
    try { await stat(join(out, name)); throw Error(`refusing existing output ${name}`); } catch (error) { if (error.code !== 'ENOENT') throw error; }
  }
  for (const [name, bytes] of Object.entries(texts)) await writeFile(join(out, name), bytes, { flag: 'wx' });
  return { out, control, treatment, identities, model, evaluator, cohort };
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  const opt = flag => { const i = args.indexOf(flag); return i >= 0 && args[i + 1] ? args[i + 1] : null; };
  if (args.length < 4 || !opt('--harness-binary')) throw Error('Usage: bun prepare-soft-diffusion-synthetic.mjs ENTRY PROBE_DIR --harness-binary PATH [--fixture PATH] [--source-commit HEX] [--output OUT]');
  prepare(opt('--entry'), opt('--probe-dir'), { harnessBinary: opt('--harness-binary'), fixturePath: opt('--fixture') ?? resolve(dirname(fileURLToPath(import.meta.url)), '../..', 'crates/dre-relations/tests/fixtures/soft_diffusion_synthetic.json'), source_commit: opt('--source-commit'), outputPath: opt('--output') ?? '/home/christos/dre-scratch/experiments/H016-synthetic-soft-denoising/reports' })
    .then(({ out }) => console.log(JSON.stringify({ out, ok: true })))
    .catch(error => { console.error(error.message); process.exitCode = 1; });
}
