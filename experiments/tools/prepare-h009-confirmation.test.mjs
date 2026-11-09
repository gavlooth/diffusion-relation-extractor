import { describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { preparationPlan, requireCompleteReport, extensionReference, projectConfirmation, requireConfirmationDecision } from './prepare-h009-confirmation.mjs';
import { validateEntry } from './validate-entry.mjs';
import { prerequisiteTests } from './runner.mjs';

const hash = value => createHash('sha256').update(String(value)).digest('hex');
const row = index => ({ id: `document-${index}`, language: 'en', record_sha256: hash(index), source: 'redfm' });
function report(records, model = 'fixed1823') {
  const documents = records.map(record => ({ ...record, counts: { tp: 2, fp: 1, fn: 3 } }));
  return { evaluator_sha256: 'validated-evaluator', model_sha256: model,
    posterior_policy_sha256: 'same-posterior', candidate_selection_policy: 'same-selection',
    cohort: { name: records.length === 1000 ? 'native-1000-v2' : 'native-216-v1', sha256: hash(JSON.stringify(records)),
      records, seed: 20261015, split: 'validation', checked_diagnostics: false, test_splits_opened: false },
    query_policy: { rounds: 10 }, local_attention_radius: 24,
    latency: { threads: 1, document_execution: 'inline_caller_thread' },
    modes: { proposed_entities: { status: 'complete', documents_total: records.length, documents_evaluated: records.length,
      documents_skipped: 0, failures: [], documents, overall: { must_be_removed: true },
      loss_stages: { documents: records.map(({ record_sha256, ...record }) => ({ ...record, stages: { gold_triples: 5 } })) } } } };
}
function fixture() {
  const records = Array.from({ length: 1000 }, (_, index) => row(index));
  // Preserve all historical duplicate exposures, not just the 213 canonical hashes.
  for (const index of [213, 214, 215]) records[index] = { ...records[index - 213] };
  return { control: report(records), treatment: report([...records].reverse(), 'fixed-mean'), base: report(records.slice(0, 216)) };
}
const expected = { evaluator_sha256: 'validated-evaluator', model_sha256: 'fixed1823' };

const entryPath = new URL('../ledger/H009-trajectory-weight-average.json', import.meta.url).pathname;

describe('H009 registered preparation plan', () => {
  test('the H009 entry validates and retains confirmation survival for every trajectory comparison', async () => {
    const entry = await Bun.file(entryPath).json();
    expect(validateEntry(entry)).toEqual([]);
    expect(entry.tests.map(test => test.runs_regardless_of)).toEqual([[], [], [1], [1, 2], [1, 2, 3]]);
    for (const index of [1, 2, 3, 4]) expect(prerequisiteTests(entry, index)).toEqual([0]);
    expect(entry.tests[0].cost_minutes).toBe(0);
  });
  test('plans only two sequential proposed native1000 evaluations with the required identities and GPU limits', async () => {
    const entry = await Bun.file(entryPath).json(), plan = preparationPlan(entry);
    expect(plan.budget_minutes).toBe(112);
    expect(plan.working_directory).toBe('/home/christos/dre-scratch/triplet-runs/roi-gpu-20261103/source');
    expect(plan.arms).toHaveLength(2);
    for (const arm of plan.arms) {
      expect(arm.command.slice(0, 13)).toEqual(['timeout', '--kill-after=30', '5760', 'flock', '--wait', '300', '/tmp/dre-gpu.lock', 'timeout', '--kill-after=30', '5400', 'nice', '-n', '10']);
      expect(arm.command).toContain('DRE_CUDA_MEMORY_LIMIT_BYTES=16000000000');
      expect(arm.command).toContain('DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000');
      expect(arm.command.slice(-12)).toEqual(['--output', arm.full, '--documents', '1000', '--modes', 'proposed', '--bootstrap', '200', '--threads', '1', '--draws', '16']);
      expect(arm.model_sha256).toBe(arm.expected.model_sha256);
      expect(arm.bundle_manifest_sha256).toMatch(/^[a-f0-9]{64}$/);
    }
    entry.confirmation.preparation_plan.treatment.model_sha256 = hash('wrong mean');
    expect(() => preparationPlan(entry)).toThrow('Unregistered treatment');
  });
});

describe('confirmation input completeness and exact identity projection', () => {
  test('keeps every one of the 784 disjoint identities and removes full-cohort aggregates', () => {
    const { control, treatment, base } = fixture();
    requireCompleteReport(control, expected, 1000);
    const projected = projectConfirmation(control, treatment, base);
    expect(projected.reference.cohort.records).toEqual(control.cohort.records.slice(216));
    expect(projected.reference.cohort.unique_record_hashes).toBe(784);
    for (const arm of ['control', 'treatment']) {
      const output = projected[arm];
      expect(output.cohort).toEqual(projected.reference.cohort);
      expect(output.modes.proposed_entities.documents).toHaveLength(784);
      expect(output.modes.proposed_entities.loss_stages.documents).toHaveLength(784);
      expect(output.modes.proposed_entities.overall).toBeUndefined();
      expect(output.modes.proposed_entities.status).toBeUndefined();
      const baseHashes = new Set(base.cohort.records.map(record => record.record_sha256));
      expect(output.cohort.records.some(record => baseHashes.has(record.record_sha256))).toBe(false);
    }
  });
  test('does not select by outcome and does not drop repeated native216 exposures', () => {
    const { control, base } = fixture();
    const before = extensionReference(control, base);
    for (const document of control.modes.proposed_entities.documents) document.counts = { tp: 0, fp: 99999, fn: 99999 };
    expect(extensionReference(control, base)).toEqual(before);
    const projected = projectConfirmation(control, structuredClone(control), base);
    expect(projected.control.modes.proposed_entities.documents.every(document => document.counts.fp === 99999)).toBe(true);
    base.cohort.records[215] = row(999999);
    base.modes.proposed_entities.documents[215] = { ...row(999999), counts: { tp: 0, fp: 0, fn: 0 } };
    expect(() => extensionReference(control, base)).toThrow('exact requested document multiset');
  });
  test('rejects partial or failed reports, missing identities, and changed policy/model/evaluator', () => {
    const { control } = fixture();
    for (const mutate of [report => report.modes.proposed_entities.status = 'partial',
      report => report.modes.proposed_entities.documents_skipped = 1,
      report => report.modes.proposed_entities.failures.push({ id: 'failed' }),
      report => report.modes.proposed_entities.documents.pop(),
      report => report.modes.proposed_entities.documents[999].record_sha256 = hash('changed'),
      report => report.posterior_policy_sha256 = '', report => report.model_sha256 = 'wrong',
      report => report.evaluator_sha256 = 'wrong']) {
      const changed = structuredClone(control); mutate(changed);
      expect(() => requireCompleteReport(changed, expected, 1000)).toThrow();
    }
    expect(() => requireCompleteReport(control, { ...expected, posterior_policy_sha256: 'wrong' }, 1000)).toThrow('registered');
  });
  test('rejects canonical overlap, extension duplicates and reused source/language/id keys', () => {
    for (const replacement of [row(0), row(216), { ...row(0), record_sha256: hash('changed base record') }]) {
      const { control, base } = fixture();
      control.cohort.records[999] = replacement;
      control.modes.proposed_entities.documents[999] = { ...replacement, counts: { tp: 2, fp: 1, fn: 3 } };
      control.modes.proposed_entities.loss_stages.documents = control.modes.proposed_entities.documents
        .map(({ counts, ...record }) => ({ ...record, stages: { gold_triples: 5 } }));
      expect(() => extensionReference(control, base)).toThrow('exactly 784 unique documents disjoint');
    }
  });
  test('requires identical full identity multisets and shared report settings', () => {
    for (const mutate of [report => report.cohort.records[0].record_sha256 = hash('wrong record'),
      report => report.query_policy.rounds = 9, report => report.latency.threads = 2]) {
      const { control, treatment, base } = fixture(); mutate(treatment);
      expect(() => projectConfirmation(control, treatment, base)).toThrow();
    }
  });
});

describe('native216 projection after the frozen confirmation decision', () => {
  function fixture() {
    const registration = { entry: { id: 'H009-trajectory-weight-average' }, entry_commit: 'committed', entry_sha256: hash('entry') };
    const reports = Object.fromEntries(['control', 'treatment'].map(arm => [arm, {
      path: `/confirmation/${arm}.json`, sha256: hash(arm), model_sha256: hash(`${arm} weights`),
      evaluator_sha256: hash('evaluator'), cohort_sha256: hash('extension'),
    }]));
    const preparation = { entry_commit: registration.entry_commit, entry_sha256: registration.entry_sha256, reports };
    const decision = { id: registration.entry.id, test_index: 0, verdict: 'SURVIVES', entry_commit: registration.entry_commit,
      entry_sha256: registration.entry_sha256, cohort_sha256: hash('extension'), report_inventory: structuredClone(reports) };
    return { registration, preparation, decision };
  }
  test('accepts a recorded decision only with matching registration and all report byte identities', () => {
    const { registration, preparation, decision } = fixture();
    expect(() => requireConfirmationDecision(decision, registration, preparation)).not.toThrow();
    decision.verdict = 'KILLED';
    expect(() => requireConfirmationDecision(decision, registration, preparation)).not.toThrow();
    for (const mutate of [value => value.verdict = 'PENDING', value => value.test_index = 1,
      value => value.entry_commit = 'stale', value => value.entry_sha256 = hash('revised'),
      value => value.report_inventory.treatment.sha256 = hash('changed bytes'),
      value => value.report_inventory.control.model_sha256 = hash('changed weights'),
      value => value.cohort_sha256 = hash('other cohort'), value => delete value.report_inventory]) {
      const changed = structuredClone(decision); mutate(changed);
      expect(() => requireConfirmationDecision(changed, registration, preparation)).toThrow();
    }
  });
});
