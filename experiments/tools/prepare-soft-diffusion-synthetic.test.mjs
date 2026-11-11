import { describe, expect, test } from 'bun:test';
import { POLICY, STEPS, REQUIRED_CHECKS, validateRaw, modelIdentity, evaluatorIdentity, documentMetrics, buildReports } from './prepare-soft-diffusion-synthetic.mjs';
import { decide } from './decide.mjs';
const sha = value => { const { createHash } = require('node:crypto'); return createHash('sha256').update(value).digest('hex'); };
const checkpoints = STEPS.map(step => ({ step, sha256: sha(String(step)) }));
const sample = (cp, over = {}) => ({
  checkpoint: cp,
  first: { gold_nll: 0.5, tp: 2, fp: 1, fn_: 1, repeated: 0, invalid: 0 },
  last: { gold_nll: 0.3, tp: 3, fp: 0, fn_: 0, repeated: 0, invalid: 0 },
  reveal_nll: [0.5, 0.45, 0.4, 0.35, 0.3],
  wrong_first_nll: 0.9,
  wrong_last_nll: 0.6,
  graph: { full_correct_nll: 0.2, full_wrong_nll: 0.8, self_correct_nll: 0.4, self_wrong_nll: 0.7, repeat_full_abs_nll: 0.1, repeat_self_abs_nll: 0.05 },
  ...over,
});
const heldoutFixture = Array.from({ length: 32 }, (_, d) => ({ split: 'heldout', id: `H016-heldout-${String(d).padStart(3, '0')}`, record_sha256: sha(String(d)) }));
const fixtureBytes = JSON.stringify({ policy: POLICY, documents: heldoutFixture });
const fixture_sha256 = sha(fixtureBytes);
const heldout = heldoutFixture.map(({ id, record_sha256 }) => ({ id, record_sha256 }));
const rawFixture = (over = {}) => ({
  policy: POLICY,
  completed_updates: 64,
  checkpoints: STEPS,
  fixture_sha256,
  checks: REQUIRED_CHECKS.map(name => ({ name, executed: true, passed: true })),
  documents: heldoutFixture.map((record, d) => ({
    source: 'synthetic', language: 'und', id: record.id, record_sha256: record.record_sha256,
    samples: STEPS.map((cp) => sample(cp)),
  })),
  ...over,
});

describe('validateRaw', () => {
  test('accepts the frozen valid fixture', () => { expect(validateRaw(rawFixture())).toEqual([]); });
  test('rejects wrong policy and checkpoint list', () => {
    expect(validateRaw(rawFixture({ policy: 'wrong' }))[0]).toContain('policy');
    expect(validateRaw(rawFixture({ checkpoints: [40, 48] })).some(e => e.includes('checkpoints'))).toBe(true);
  });
  test('rejects missing or failed required checks', () => {
    const missing = rawFixture(); missing.checks = missing.checks.slice(1);
    expect(validateRaw(missing).some(e => e.includes('missing check'))).toBe(true);
    const failed = rawFixture(); failed.checks[0].passed = false;
    expect(validateRaw(failed).some(e => e.includes('executed and passed'))).toBe(true);
  });
  test('rejects wrong document/sample counts and nonnegative violations', () => {
    expect(validateRaw(rawFixture({ documents: rawFixture().documents.slice(0, 31) })).some(e => e.includes('32'))).toBe(true);
    const bad = rawFixture(); bad.documents[0].samples = bad.documents[0].samples.slice(0, 3);
    expect(validateRaw(bad).some(e => e.includes('4 samples'))).toBe(true);
    const neg = rawFixture(); neg.documents[0].samples[0].reveal_nll[1] = -0.1;
    expect(validateRaw(neg).some(e => e.includes('nonnegative'))).toBe(true);
  });
});

describe('identities', () => {
  test('model identity is a canonical ordered multi-checkpoint summary', () => {
    const id = modelIdentity(checkpoints);
    expect(id).toMatch(/^[a-f0-9]{64}$/);
    expect(modelIdentity(checkpoints)).toBe(id);
    expect(modelIdentity([...checkpoints].reverse())).toBe(id); // canonical ordering not input order
    expect(modelIdentity(checkpoints.map((c, i) => i === 0 ? { ...c, sha256: 'b'.repeat(64) } : c))).not.toBe(id);
  });
  test('evaluator identity binds harness, adapter and source commit', () => {
    const base = { harness_sha256: 'a'.repeat(64), adapter_sha256: 'b'.repeat(64), source_commit: 'c'.repeat(40) };
    const id = evaluatorIdentity(base);
    expect(evaluatorIdentity(base)).toBe(id);
    expect(evaluatorIdentity({ ...base, source_commit: 'd'.repeat(40) })).not.toBe(id);
    expect(() => evaluatorIdentity({ ...base, harness_sha256: '' })).toThrow();
  });
});

describe('documentMetrics and reports', () => {
  test('mechanical means match the frozen formulas', () => {
    const doc = rawFixture().documents[0];
    const m = documentMetrics(doc);
    expect(m.fixed_target_k0).toBeCloseTo(0.5, 10);
    expect(m.fixed_target_k4).toBeCloseTo(0.3, 10);
    expect(m.wrong_first).toBeCloseTo(0.9, 10);
    expect(m.wrong_last).toBeCloseTo(0.6, 10);
    expect(m.graph_control).toBeCloseTo((0.8 + 0.4) / 2, 10);
    expect(m.graph_treatment).toBeCloseTo((0.2 + 0.7 + 0.1 + 0.05) / 2, 10);
    expect(m.first_tp).toBe(2);
    expect(m.last_tp).toBe(3);
  });
  test('buildReports emits paired 32-row reports with consistent identities and stages', () => {
    const { control, treatment, model, evaluator, cohort } = buildReports({ raw: rawFixture(), checkpoints, harness_sha256: 'a'.repeat(64), adapter_sha256: 'b'.repeat(64), source_commit: 'c'.repeat(40), fixture_sha256, heldout });
    expect(control.model_sha256).toBe(model);
    expect(treatment.model_sha256).toBe(model);
    expect(control.evaluator_sha256).toBe(evaluator);
    expect(treatment.evaluator_sha256).toBe(evaluator);
    expect(control.cohort.sha256).toBe(cohort.sha256);
    expect(treatment.cohort.sha256).toBe(cohort.sha256);
    expect(control.modes.proposed_entities.documents).toHaveLength(32);
    expect(control.modes.proposed_entities.loss_stages.documents).toHaveLength(32);
    const cs = control.modes.proposed_entities.loss_stages.documents[0].stages;
    expect(cs).toMatchObject({ gold: 1, fixed_target_nll: 0.5, wrong_state_nll: 0.9 });
    expect(cs.graph_nll).toBeCloseTo(0.6, 12);
    const ts = treatment.modes.proposed_entities.loss_stages.documents[0].stages;
    expect(ts).toMatchObject({ gold: 1, fixed_target_nll: 0.3, wrong_state_nll: 0.6 });
    expect(ts.graph_nll).toBeCloseTo(0.525, 12);
    const entry = {
      id: 'H016-report-comparability', created: '2026-11-11T00:00:00Z', status: 'registered',
      claim: 'Paired synthetic reports share measurement semantics.', mechanism: 'Frozen mechanical report adapter.',
      signature: [{ metric: 'stage:fixed_target_nll', direction: 'down', min_effect: 0 }], guardrails: [], confounders: [],
      tests: [{ tier: 1, kind: 'offline', cost_minutes: 0,
        control: { kind: 'report', path: '/reports/control.json' }, treatment: { kind: 'report', path: '/reports/treatment.json' } }],
      review: { status: 'approved', notes: 'Report-comparability behavioral regression.' }, decision: null,
    };
    expect(decide(entry, control, treatment).verdict).toBe('SURVIVES');

  });
});

describe('behavioral graph contrasts', () => {
  test('identical values with zero noise give x in both arms', () => {
    const doc = sample(40, { graph: { full_correct_nll: 1, full_wrong_nll: 1, self_correct_nll: 1, self_wrong_nll: 1, repeat_full_abs_nll: 0, repeat_self_abs_nll: 0 } });
    const m = documentMetrics({ samples: [doc, doc, doc, doc] });
    expect(m.graph_control).toBeCloseTo(1, 10);
    expect(m.graph_treatment).toBeCloseTo(1, 10);
  });
  test('directed improvement with noise penalty reduces treatment below control', () => {
    const plot = (repeatFull, repeatSelf) => documentMetrics({ samples: [sample(40, { graph: { full_correct_nll: 0.1, full_wrong_nll: 1, self_correct_nll: 0.5, self_wrong_nll: 0.9, repeat_full_abs_nll: repeatFull, repeat_self_abs_nll: repeatSelf } })] });
    const quiet = plot(0.2, 0.1);
    expect(quiet.graph_control).toBeCloseTo(0.75, 10);
    expect(quiet.graph_treatment).toBeCloseTo(0.65, 10);
    expect(quiet.graph_treatment).toBeLessThan(quiet.graph_control);
    const loud = plot(0.6, 0.5);
    expect(loud.graph_treatment).toBeCloseTo(1.05, 10);
    expect(loud.graph_treatment).toBeGreaterThan(quiet.graph_treatment);
  });
});

describe('identity and count strictness', () => {
  test('rejects duplicate document identities', () => {
    const raw = rawFixture();
    raw.documents[1].id = raw.documents[0].id;
    raw.documents[1].record_sha256 = raw.documents[0].record_sha256;
    expect(validateRaw(raw).some(e => e.includes('duplicate document identity'))).toBe(true);
  });
  test('rejects fractional primitive counts', () => {
    const raw = rawFixture();
    raw.documents[0].samples[0].first.tp = 1.5;
    expect(validateRaw(raw).some(e => e.includes('integer count'))).toBe(true);
  });
});

describe('fixture binding', () => {
  test('rejects mismatched fixture sha256', () => {
    const raw = rawFixture({ fixture_sha256: '0'.repeat(64) });
    expect(validateRaw(raw, { fixture_sha256, heldout }).some(e => e.includes('fixture_sha256'))).toBe(true);
  });
  test('rejects raw documents missing or exceeding fixture heldout records', () => {
    const swapped = rawFixture(); swapped.documents[3].id = 'H016-heldout-999'; swapped.documents[3].record_sha256 = 'f'.repeat(64);
    expect(validateRaw(swapped, { fixture_sha256, heldout }).some(e => e.includes('not a fixture heldout record'))).toBe(true);
    const duplicated = rawFixture(); duplicated.documents[1].id = duplicated.documents[0].id; duplicated.documents[1].record_sha256 = duplicated.documents[0].record_sha256;
    expect(validateRaw(duplicated, { fixture_sha256, heldout }).some(e => e.includes('do not cover every fixture heldout record'))).toBe(true);
  });
});
