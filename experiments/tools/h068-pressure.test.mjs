import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { assertPredictionCoverage, assertRawFactCount, assertRoster, createPredictionManifest, fitPredictions, rawFactKey, score, verifyPinnedPrediction, writeExclusive } from './h068-pressure.mjs';
import { decide } from './decide.mjs';

function call(step, offset) {
  return {
    step,
    features: {
      log_text_bytes: Math.log(800 + offset * 13), call_index: step,
      emitted_slots: offset + step, nonempty_mass: 0.25 * step + offset / 10,
      distinct_raw_tuples: offset % 5 + step, distinct_tuple_fact_mass: 0.3 * step + offset / 20,
    },
  };
}
function roster() {
  return Array.from({ length: 40 }, (_, index) => ({
    source: 'redocred', language: 'en', id: `doc-${index}`, record_sha256: `record-${index}`,
    text_sha256: `text-${index}`, partition: index < 20 ? 'choosing' : 'report',
    gold: index < 20 ? index % 7 + 3 : 700 + index,
    calls: [1, 2, 3, 4].map(step => ({ ...call(step, index), ...(index < 20 ? { right_count: Math.min(step, index % 3), right: [`gold-${step}`] } : { right_count: 900 + step, right: ['heldout-secret'] }) })),
  }));
}

const base = roster();
assert.deepEqual(assertRoster(base).choosing.length, 20);
assert.deepEqual(assertRoster(base).heldout.length, 20);
assert.throws(() => assertRoster(base.map((doc, i) => i === 39 ? { ...doc, record_sha256: base[0].record_sha256 } : doc)), /duplicate or missing record hashes/);
assert.throws(() => assertRoster(base.map((doc, i) => i === 39 ? { ...doc, text_sha256: base[0].text_sha256 } : doc)), /text overlap/);
assert.throws(() => assertRoster(base.slice(0, 39)), /20 choosing \/ 20 report/);

const first = fitPredictions({ choosing: base.slice(0, 20), heldout: base.slice(20) });
const poisoned = structuredClone(base);
for (const doc of poisoned.slice(20)) {
  doc.gold = -1_000_000;
  for (const row of doc.calls) { row.right_count = 1_000_000; row.right = ['poison']; }
}
const second = fitPredictions({ choosing: poisoned.slice(0, 20), heldout: poisoned.slice(20) });
assert.deepEqual(first.models, second.models);
assert.deepEqual(first.predictions, second.predictions);
assert.equal(first.predictions.length, 20);
assert.equal(first.predictions.every(doc => doc.calls.length === 4), true);
assert.equal(JSON.stringify(first.predictions).includes('heldout-secret'), false);
assert.equal(JSON.stringify(first.predictions).includes('right_count'), false);
for (const doc of first.predictions) for (const callRow of doc.calls) {
  for (const field of ['occupancy_q', 'content_q']) {
    const probabilities = callRow[field];
    assert.equal(probabilities.length, 513);
    assert.ok(Math.abs(probabilities.reduce((sum, probability) => sum + probability, 0) - 1) < 1e-9);
  }
}
const rawRows = [
  { subject: [0, 4], object: [9, 13], predicate_id: 'redocred:P1', text: 'same surface' },
  { subject: [15, 19], object: [24, 28], predicate_id: 'redocred:P1', text: 'same surface' },
];
assert.notEqual(rawFactKey(rawRows[0]), rawFactKey(rawRows[1]));
assert.equal(assertRawFactCount(rawRows, 2, 28), 2);
assert.throws(() => assertRawFactCount(rawRows, 1), /differs from distinct_raw_facts/);
assert.throws(() => assertRawFactCount(rawRows, 2, 27), /exceeds source text bytes/);

const pinnedManifest = createPredictionManifest(first);
const pinnedDigest = pinnedManifest.prediction_payload_sha256;
assertPredictionCoverage(first, base.slice(20).map(doc => doc.record_sha256));
assert.equal(verifyPinnedPrediction(first, pinnedManifest, pinnedDigest), pinnedDigest);
const duplicateStep = structuredClone(first);
duplicateStep.predictions[0].calls[3].step = duplicateStep.predictions[0].calls[2].step;
assert.throws(() => assertPredictionCoverage(duplicateStep), /duplicate prediction record-hash\/step/);
const alteredPayload = structuredClone(first);
alteredPayload.predictions[0].calls[0].content_q[0] += 0.01;
const recomputedSelfHash = { ...alteredPayload, prediction_sha256: createHash('sha256').update(JSON.stringify(alteredPayload)).digest('hex') };
assert.throws(() => verifyPinnedPrediction(recomputedSelfHash, pinnedManifest, pinnedDigest), /externally pinned digest/);
const scoreRoster = roster();
const heldout = scoreRoster.slice(20);
const sourceByLineHash = new Map();
for (const doc of heldout) {
  doc.gold = 6;
  for (const row of doc.calls) {
    row.right_count = row.step === 1 ? 6 : row.step % 4;
    row.right = Array.from({ length: row.right_count }, (_, index) => `right-${row.step}-${index}`);
  }
  sourceByLineHash.set(doc.record_sha256, { relations: Array.from({ length: 6 }, (_, index) => ({ subject: index, label: `p${index}`, object: index + 1 })) });
}
const output = await mkdtemp(join(tmpdir(), 'h068-pressure-test-'));
const manifestBytes = Buffer.from(`${JSON.stringify(pinnedManifest, null, 2)}\n`);
const manifestSha = createHash('sha256').update(manifestBytes).digest('hex');
try {
  const noOverwrite = join(output, 'immutable.json');
  await writeExclusive(noOverwrite, 'original');
  await assert.rejects(writeExclusive(noOverwrite, 'replacement'), { code: 'EEXIST' });
  assert.equal(await readFile(noOverwrite, 'utf8'), 'original');
  await score(first, pinnedManifest, pinnedDigest, manifestSha, { heldout, sourceByLineHash }, output, 'e'.repeat(64));
  const control = JSON.parse(await readFile(join(output, 'occupancy.json'), 'utf8'));
  const treatment = JSON.parse(await readFile(join(output, 'content.json'), 'utf8'));
  assert.equal(control.prediction_payload_sha256, pinnedDigest);
  assert.equal(treatment.prediction_payload_sha256, pinnedDigest);
  assert.equal(control.prediction_manifest_sha256, manifestSha);
  assert.equal(treatment.prediction_manifest_sha256, manifestSha);
  assert.equal(control.format, 'dre-completion-diagnostic-1');
  assert.equal(control.completion.documents.length, 20);
  assert.equal(control.completion_summary.reference_zero_states, 20);
  assert.equal(control.completion_summary.positive_states, 60);
  for (let i = 0; i < 20; i++) {
    assert.equal(control.completion.documents[i].matching_sha256, treatment.completion.documents[i].matching_sha256);
    assert.equal(control.completion.documents[i].gold_event_sha256, treatment.completion.documents[i].gold_event_sha256);
    assert.ok(Number.isFinite(control.completion.documents[i].replicates[0].measurements.missing_count_rps));
    assert.ok(Number.isFinite(treatment.completion.documents[i].replicates[0].measurements.none_missing_brier));
  }
  const entry = await Bun.file(new URL('../ledger/H068-slots-born.json', import.meta.url)).json();
  const decision = decide(entry, control, treatment);
  assert.equal(decision.n_documents, 20);
  assert.equal(decision.signature[0].metric, 'completion:missing_count_rps');
  assert.equal(decision.guardrails[0].metric, 'completion:none_missing_brier');
} finally {
  await rm(output, { recursive: true, force: true });
}
console.log('H068 pressure synthetic checks passed');
