import { expect, test } from 'bun:test';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { random } from '../pair-probe/metrics.mjs';
import { BUCKETS, PairProbe, bestThreshold, bucketIndex, closestGap, fit, labelIndex, mentionGap, prepareDocuments, rowStatistics,
  scoreTriples, splitTraining, typePriorScorer } from './probe.mjs';

// Entities of class 0, 1, 2 with noisy one-hot rows; class 0 -> class 1 is "A", class 1 -> class 2 is "B".
function separableExport(count, seed, { hidden = 6, prefix = 'doc' } = {}) {
  const rng = random(seed), rows = [], documents = [];
  for (let d = 0; d < count; d++) {
    const entities = [], relations = [];
    for (let e = 0; e < 6; e++) {
      const kind = e % 3, row = rows.length / hidden;
      for (let i = 0; i < hidden; i++) rows.push((i === kind ? 2 : 0) + 0.3 * (rng() - 0.5));
      entities.push({ id: e, row, entity_type: kind === 2 ? 'DATE' : 'ORG', tokens: 1, mentions: [{ start: e * 150, end: e * 150 + 4 }] });
    }
    for (const s of entities) for (const o of entities) {
      if (s.id % 3 === 0 && o.id % 3 === 1) relations.push({ subject: s.id, object: o.id, label: 'A' });
      if (s.id % 3 === 1 && o.id % 3 === 2) relations.push({ subject: s.id, object: o.id, label: 'B' });
    }
    documents.push({ source: 'redocred', language: 'en', id: `${prefix}-${d}`, split: 'train', record_sha256: `${d}`, token_count: 10, entities, relations });
  }
  return { metadata: { format: 'entity-features-v1', hidden, rows: rows.length / hidden, model_sha256: 'm', records_sha256: 'r', skipped: [], documents }, rows: new Float32Array(rows) };
}
const span = (start, end) => ({ start, end });

test('closest mention gap uses the smallest max(0, later start - earlier end) over mention pairs', () => {
  expect(mentionGap(span(0, 5), span(5, 9))).toBe(0);
  expect(mentionGap(span(0, 5), span(3, 9))).toBe(0);
  expect(mentionGap(span(20, 25), span(0, 5))).toBe(15);
  expect(closestGap([span(0, 4), span(500, 504)], [span(1200, 1203), span(510, 512)])).toBe(6);
  expect([0, 0.5, 1, 99, 100, 299, 300, 999, 1000, 5000].map(bucketIndex)).toEqual([0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
  expect(BUCKETS).toEqual(['[0,1)', '[1,100)', '[100,300)', '[300,1000)', '[1000,inf)']);
});

test('pairs are all ordered distinct-entity pairs with their gold label sets and buckets', () => {
  const { metadata, rows } = separableExport(1, 1);
  metadata.documents[0].relations.push({ subject: 0, object: 1, label: 'C' }, { subject: 2, object: 2, label: 'A' }, { subject: 2, object: 0, label: 'NO_RELATION' });
  const [doc] = prepareDocuments(metadata, rows, rowStatistics(rows, 6));
  expect(doc.pairs).toBe(30);
  const at = (s, o) => [...doc.subject].findIndex((value, p) => value === s && doc.object[p] === o);
  expect(doc.labels[at(0, 1)]).toEqual(['A', 'C']);
  expect(doc.labels[at(2, 0)]).toBeNull();
  expect(doc.bucket[at(0, 1)]).toBe(2);
  expect(doc.bucket[at(0, 5)]).toBe(3);
});

test('analytic gradients agree with finite differences', () => {
  const { metadata, rows } = separableExport(1, 3, { hidden: 3 });
  const [doc] = prepareDocuments(metadata, rows, rowStatistics(rows, 3));
  const probe = new PairProbe(3, 2, 5, { width: 4, maxEntities: 6 });
  const pairs = [0, 1, 7, 12], targets = [[0], [], [1], [0, 1]];
  probe.train(doc, pairs, targets);
  const analytic = probe.gradients.slice(); probe.gradients.fill(0);
  const loss = () => { const value = probe.train(doc, pairs, targets); probe.gradients.fill(0); return value; };
  for (const index of [0, 5, 13, 20, 26, 40, 47, 48, 51, 52, 58, 59, 61]) {
    const value = probe.weights[index], epsilon = 1e-3;
    probe.weights[index] = value + epsilon; const high = loss();
    probe.weights[index] = value - epsilon; const low = loss(); probe.weights[index] = value;
    expect(analytic[index]).toBeCloseTo((high - low) / (2 * epsilon), 3);
  }
});

test('worker threads compute the same probabilities and updates as one thread', () => {
  const { metadata, rows } = separableExport(2, 4, { hidden: 8 });
  const docs = prepareDocuments(metadata, rows, rowStatistics(rows, 8));
  const one = new PairProbe(8, 3, 9, { width: 16, maxEntities: 6 }), three = new PairProbe(8, 3, 9, { width: 16, threads: 3, maxEntities: 6 });
  try {
    for (const probe of [one, three]) for (const doc of docs) { probe.train(doc, [0, 3, 8, 29], [[0], [1, 2], [], [2]]); probe.update(0.01); }
    const [a, b] = [one, three].map(probe => probe.probabilities(docs[1]));
    for (let i = 0; i < a.length; i++) expect(b[i]).toBeCloseTo(a[i], 5);
  } finally { three.close(); }
});

test('threshold search and triple scoring count TP/FP/FN overall and per bucket', () => {
  const { metadata, rows } = separableExport(1, 2);
  metadata.documents[0].relations.push({ subject: 3, object: 4, label: 'UNSEEN' });
  const [doc] = prepareDocuments(metadata, rows, rowStatistics(rows, 6));
  const index = new Map([['A', 0], ['B', 1]]);
  // Perfect on A, misses B, and one false A on pair (5, 0).
  const scorer = d => {
    const out = new Float32Array(d.pairs * 2);
    for (let p = 0; p < d.pairs; p++) {
      if (d.labels[p]?.includes('A')) out[p * 2] = 0.9;
      if (d.subject[p] === 5 && d.object[p] === 0) out[p * 2] = 0.8;
      if (d.labels[p]?.includes('B')) out[p * 2 + 1] = 0.0005;
    }
    return out;
  };
  // Gold: 4 A + 4 B + 1 unseen = 9; B scores fall below the 0.001 floor. Threshold 0.9 gives F1 8/13, 0.8 gives 8/14.
  const best = bestThreshold(scorer, [doc], index);
  expect(best.threshold).toBeCloseTo(0.9, 6); expect(best.f1).toBeCloseTo(8 / 13, 6);
  const scored = scoreTriples(scorer, [doc], index, 0.8);
  expect(scored.overall).toMatchObject({ tp: 4, fp: 1, fn: 5 });
  expect(scored.overall.precision).toBeCloseTo(0.8, 6);
  const bucketTotals = Object.values(scored.buckets).reduce((sum, b) => ({ tp: sum.tp + b.tp, fp: sum.fp + b.fp, fn: sum.fn + b.fn }), { tp: 0, fp: 0, fn: 0 });
  expect(bucketTotals).toEqual({ tp: 4, fp: 1, fn: 5 });
  expect(scored.buckets['[300,1000)'].fp).toBe(1);
});

test('type-prior baseline keys label frequencies by entity-type pair', () => {
  const { metadata, rows } = separableExport(4, 6);
  const docs = prepareDocuments(metadata, rows, rowStatistics(rows, 6)), index = labelIndex(docs);
  const prior = typePriorScorer(docs, index);
  expect(prior.keyed_by).toContain('entity_type pair');
  const probabilities = prior.scorer(docs[0]), p = [...docs[0].subject].findIndex((s, i) => s === 1 && docs[0].object[i] === 2);
  // ORG -> DATE pairs: 4 B of 8 per document.
  expect(probabilities[p * 2 + index.get('B')]).toBeCloseTo(0.5, 6);
});

test('probe reaches high F1 on separable synthetic relations', () => {
  const { metadata, rows } = separableExport(60, 11);
  const docs = prepareDocuments(metadata, rows, rowStatistics(rows, 6)), index = labelIndex(docs);
  const { fit: fitDocs, dev } = splitTraining(docs);
  const test = prepareDocuments(...Object.values(separableExport(10, 12, { prefix: 'test' })), rowStatistics(rows, 6));
  const result = fit(fitDocs, dev, index, 20261107, { hidden: 6, maxEntities: 6, width: 32, learningRate: 0.01 });
  try {
    expect(result.dev_f1).toBeGreaterThan(0.95);
    expect(scoreTriples(result.scorer, test, index, result.threshold).overall.f1).toBeGreaterThan(0.95);
  } finally { result.probe.close(); }
});

test('command line scores all eval documents and, separately, the listed ones', async () => {
  const directory = mkdtempSync(join(tmpdir(), 'body-probe-'));
  const write = async (name, { metadata, rows }) => {
    await Bun.write(join(directory, `${name}.json`), JSON.stringify(metadata));
    await Bun.write(join(directory, `${name}.f32`), rows);
  };
  await write('train', separableExport(30, 21));
  const validation = separableExport(6, 22, { prefix: 'validation' });
  validation.metadata.skipped.push({ source: 'redocred', language: 'en', id: 'long', record_sha256: 'x', reason: 'too_long', token_count: 9000 });
  await write('validation', validation);
  await Bun.write(join(directory, 'ids.json'), JSON.stringify([{ source: 'redocred', language: 'en', id: 'validation-1' }, { source: 'redocred', language: 'en', id: 'long' }]));
  const child = Bun.spawn(['bun', join(import.meta.dir, 'fit.mjs'), '--train', join(directory, 'train'), '--eval', join(directory, 'validation'),
    '--eval-ids', join(directory, 'ids.json'), '--output', join(directory, 'result.json'), '--threads', '1'], { stdout: 'pipe', stderr: 'pipe' });
  expect(await child.exited).toBe(0);
  const result = await Bun.file(join(directory, 'result.json')).json();
  expect(result.seeds.map(run => run.seed)).toEqual(result.protocol.seeds);
  const [all, listed] = result.evaluations;
  expect(result.evaluations).toHaveLength(2);
  expect(all.documents).toBe(6);
  expect(all.eval_ids).toBeNull();
  expect(listed.documents).toBe(1);
  expect(listed.eval_ids.missing).toEqual([{ source: 'redocred', language: 'en', id: 'long', reason: 'too_long' }]);
  for (const evaluation of [all, listed]) {
    expect(evaluation.probe.seeds).toHaveLength(3);
    expect(Object.keys(evaluation.probe.mean_over_seeds.buckets)).toEqual(BUCKETS);
    expect(evaluation.probe.mean_over_seeds.overall.f1.min).toBeLessThanOrEqual(evaluation.probe.mean_over_seeds.overall.f1.max);
    expect(evaluation.type_prior_baseline.overall.tp + evaluation.type_prior_baseline.overall.fn).toBe(evaluation.gold_triples);
  }
}, 60000);
