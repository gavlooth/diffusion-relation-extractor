import { describe, expect, test } from 'bun:test';
import { anchorMetrics, documentMetrics, pairedBootstrap, verdict } from './metrics.mjs';
import { decide, ensemble } from './decide-probe.mjs';
import { TAG, eligibleAnchors, selectDocuments, sha256 } from './select-cohort.mjs';
import { boundFixture } from './fixtures.mjs';

describe('pair probe metrics', () => {
  test('AUC averages positive-negative pairs with half credit for ties', () => {
    expect(anchorMetrics([3, 2, 2, 0], [true, true, false, false]).auc).toBe(0.875);
    const result = anchorMetrics([0, 0, 0], [true, true, false]);
    expect(result.correct_probability).toBeCloseTo(2 / 3, 10);
    expect(result.union_ce).toBeCloseTo(Math.log(1.5), 10);
    expect(result.top1).toBe(1);
  });
  test('document macro weighting does not weight positive multiplicity', () => {
    const result = documentMetrics([
      { scores: [2, 1], positive: [true, false] },
      { scores: [0, 2, 3, 4], positive: [true, false, false, false] },
    ]);
    expect(result.auc).toBe(0.5);
    expect(() => anchorMetrics([1], [true])).toThrow('known-false');
  });
  test('paired document bootstrap is deterministic and preserves pairing', () => {
    const a = pairedBootstrap([0.02, 0.04, 0.06]);
    expect(a).toEqual(pairedBootstrap([0.02, 0.04, 0.06]));
    expect(a.estimate).toBeCloseTo(0.04, 10);
    expect(a.ci95[0]).toBeGreaterThanOrEqual(0.02);
    expect(a.ci95[1]).toBeLessThanOrEqual(0.06);
    expect(pairedBootstrap([0.03, 0.03]).ci95).toEqual([0.03, 0.03]);
  });
  test('three-point decision boundaries and clear top1 harm', () => {
    const auc = { estimate: 0.03, ci95: [0.001, 0.06] }, safe = { ci95: [-0.01, 0.02] };
    expect(verdict(auc, safe, [0.01, 0.02, 0.03]).verdict).toBe('SURVIVES');
    expect(verdict({ ...auc, estimate: 0.029 }, safe, [0.01, 0.02, 0.03]).verdict).toBe('INCONCLUSIVE');
    expect(verdict({ ...auc, ci95: [0, 0.06] }, safe, [0.01, 0.02, 0.03]).verdict).toBe('INCONCLUSIVE');
    expect(verdict(auc, safe, [0.01, 0, 0.03]).verdict).toBe('INCONCLUSIVE');
    expect(verdict({ estimate: 0.01, ci95: [-0.01, 0.0299] }, safe, [1, 1, 1]).verdict).toBe('KILLED');
    expect(verdict({ estimate: 0.01, ci95: [-0.01, 0.03] }, safe, [1, 1, 1]).verdict).toBe('INCONCLUSIVE');
    expect(verdict(auc, { ci95: [-0.1, -0.001] }, [1, 1, 1]).verdict).toBe('KILLED');
    expect(verdict(auc, safe, [1, 1, 1], 112).verdict).toBe('SURVIVES');
    expect(verdict(auc, safe, [1, 1, 1], 111).verdict).toBe('INCONCLUSIVE');
  });
  test('decision binds synthetic registration, ensembles paired seeds and reports diagnostics', async () => {
    const { input, features, cohort, registration } = await boundFixture();
    const result = decide(input, features, cohort, registration);
    expect(result.verdict).toBe('SURVIVES');
    expect(result.primary.differences.auc.documents).toBe(128);
    expect(result.primary.differences.auc.estimate).toBe(0.5);
    expect(result.seed_differences.map(value => value.auc)).toEqual([0.5, 0.5, 0.5]);
    expect(result.diagnostics.frozen_base_only.auc).toBe(0.5);
    expect(result.diagnostics.frozen_base_only.top1).toBe(0.5);
    expect(result.diagnostics.frozen_base_only.union_ce).toBeCloseTo(Math.log(3), 10);
    expect(result.diagnostics.control_auc_headroom).toBe(0.5);
    expect(result.diagnostics.identical_mention_start_support.identical_mention_start_support_pairs).toBe(128);
    expect(result.subject_permutation.coverage.fraction).toBe(1);
    expect(result.subject_permutation.original_minus_permuted.subject_aware.auc.estimate).toBe(1);
    expect(result.subject_permutation.original_minus_permuted.subject_aware.auc.ci95).toEqual([1, 1]);
    input.runs[0].predictions[0].textsha = 'changed';
    expect(() => decide(input, features, cohort, registration)).toThrow('identity');
  });
  test('log-space seed ensemble preserves ranking far below probability underflow', () => {
    const doc = { id: 'extreme', textsha: 'extreme', anchors: [{ id: 'a', positive: [true, false, false], scores: [-1000, -1001, 0] }] };
    const combined = ensemble([doc, structuredClone(doc), structuredClone(doc)]);
    expect(anchorMetrics(combined.anchors[0].scores, combined.anchors[0].positive).auc).toBe(0.5);
    expect(combined.anchors[0].scores[0]).toBeGreaterThan(combined.anchors[0].scores[1]);
  });
});

describe('pair probe cohort', () => {
  const record = (id, split, text = id) => ({ id, split, source: 'redocred', language: 'en', text,
    entities: [0, 1, 2, 3].map(id => ({ id, mentions: [{ start: 0, end: 1 }] })),
    relations: [{ subject: 0, object: 2, label: 'redocred:R' }, { subject: 1, object: 3, label: 'redocred:R' }] });
  test('eligibility requires nonidentical partner sets for multiple subjects', () => {
    expect(eligibleAnchors(record('a', 'train')).length).toBe(2);
    const identical = record('a', 'train'); identical.relations[1].object = 2;
    expect(eligibleAnchors(identical)).toEqual([]);
  });
  test('hash ordering, text deduplication and validation leakage exclusion', () => {
    const selected = selectDocuments([record('b', 'train'), record('a', 'train'), record('duplicate', 'train', 'a'), record('leak', 'train', 'val'), record('Nicky Ladanowski', 'train')], [record('v', 'validation', 'val')]);
    expect(selected.fit.documents.length).toBe(2);
    expect(selected.heldout.documents.length).toBe(1);
    const hashes = selected.fit.documents.map(doc => doc.key);
    expect(hashes).toEqual([...hashes].sort());
    for (const doc of selected.fit.documents) {
      expect(doc.key).toBe(sha256([TAG, 'train', 'redocred', 'en', doc.id, doc.textsha].join('\0')));
      expect(doc.anchors.map(anchor => anchor.key)).toEqual(doc.anchors.map(anchor => anchor.key).sort());
    }
    expect(selected.fit.digest).toBe(sha256(JSON.stringify(selected.fit.documents.map(({ id, textsha }) => ({ id, textsha })))));
    expect(() => selectDocuments([record('bad', 'test')], [])).toThrow('train/validation');
  });
});
