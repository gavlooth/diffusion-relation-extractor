import { expect, test } from 'bun:test';
import { Probe, evaluate, fit } from './fit-probe.mjs';
import { documentMetrics, mean } from './metrics.mjs';
const vector = (...values) => new Float32Array(values);
function plantedDocument(id, partition) {
  const subjects = [vector(1, 0, 0, 0), vector(-1, 0, 0, 0)];
  return { id, partition, textsha: id, starts: [vector(1, 0, 0, 0), vector(-1, 0, 0, 0)], control: vector(0, 0, 0, 0),
    anchors: subjects.map((s, i) => ({ id: `${id}-${i}`, primary: true, on_policy: false, relation: 'R', subject: i, h: vector(0, 0, 0, 0), r: vector(0, 0, 0, 0), s,
      permutedSubject: subjects[1 - i], permutable: true, base: vector(0, 0), candidates: [{ positive: i === 0, starts: [0] }, { positive: i === 1, starts: [1] }] })) };
}
test('rank32 architecture has exactly 65568 active parameters in each arm', () => {
  const probe = new Probe();
  expect(probe.weights.length).toBe(65568);
  expect(new Probe(512, 32, 9).weights).toEqual(new Probe(512, 32, 9).weights);
});
test('union-CE analytic gradients agree with finite differences', () => {
  const doc = plantedDocument('gradient', 'fit');
  // Exercise both multiple correct partners and mention log-mean-exp.
  doc.starts.push(vector(0, 1, 0, 0));
  doc.anchors[0].base = vector(0.2, -0.1, 0.3);
  doc.anchors[0].candidates = [{ positive: true, starts: [0, 2] }, { positive: true, starts: [1] }, { positive: false, starts: [2] }];
  doc.anchors = [doc.anchors[0]];
  const probe = new Probe(4, 2, 8);
  probe.document(doc, 'subject-aware', { gradient: true });
  const loss = () => mean(probe.document(doc, 'subject-aware').map(anchor => anchor.union_ce));
  for (const index of [0, 1, 8, 16, 17, 24, 25, 26, 32, 33]) {
    const value = probe.weights[index], epsilon = 0.001;
    probe.weights[index] = value + epsilon; const high = loss();
    probe.weights[index] = value - epsilon; const low = loss(); probe.weights[index] = value;
    expect(probe.gradients[index]).toBeCloseTo((high - low) / (2 * epsilon), 3);
  }
});
test('tiny probe learns planted subject-dependent partners while same-capacity control cannot', () => {
  const documents = [
    ...Array.from({ length: 8 }, (_, i) => plantedDocument(`fit-${i}`, 'fit')),
    ...Array.from({ length: 2 }, (_, i) => plantedDocument(`dev-${i}`, 'dev')),
    plantedDocument('heldout', 'heldout'),
  ];
  const settings = { hidden: 4, rank: 2, epochs: 20, learningRate: 0.03, weightDecay: 0.001 };
  for (const seed of [20261107, 20261108, 20261109]) {
    const subject = fit(documents, 'subject-aware', seed, settings), control = fit(documents, 'control', seed, settings);
    const heldout = documents.filter(doc => doc.partition === 'heldout');
    const aware = documentMetrics(evaluate(subject.probe, heldout, 'subject-aware')[0].anchors);
    const baseline = documentMetrics(evaluate(control.probe, heldout, 'control')[0].anchors);
    expect(aware.auc).toBe(1); expect(aware.top1).toBe(1); expect(aware.union_ce).toBeLessThan(0.1);
    expect(baseline.auc).toBe(0.5); expect(baseline.top1).toBe(0.5);
    expect(documentMetrics(evaluate(subject.probe, heldout, 'subject-aware', true)[0].anchors).auc).toBe(0);
    expect(subject.best_epoch).toBeGreaterThanOrEqual(1); expect(subject.best_epoch).toBeLessThanOrEqual(20);
  }
});
