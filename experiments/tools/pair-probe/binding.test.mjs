import { expect, test } from 'bun:test';
import { boundFixture } from './fixtures.mjs';
import { anchorId, validateCohort, validateFeatures } from './binding.mjs';
import { loadFeatures } from './fit-probe.mjs';
import { decide } from './decide-probe.mjs';

test('control averages distinct document span rows while retaining shared entity memberships', async () => {
  const fixture = await boundFixture(1);
  const doc = fixture.features.documents[0];
  expect(doc.mentions.length).toBe(4);
  expect(doc.mentions.filter(mention => mention.span_index === 2).map(mention => mention.entity)).toEqual([2, 3]);
  expect(doc.control[0]).toBe(4); // (1 + 2 + 9) / 3, not (1 + 2 + 9 + 9) / 4.
});
test('anchor identities include both raw endpoints and duplicate exported IDs are rejected', async () => {
  const { metadata, cohort, registration } = await boundFixture(1);
  const doc = metadata.documents[0], anchor = doc.anchors[0];
  const first = { ...anchor, primary: false, subject_raw: { start: 2, end: 3 } };
  const second = { ...first, subject_raw: { start: 2, end: 5 } };
  expect(anchorId(doc, first)).not.toBe(anchorId(doc, second));
  doc.anchors.push(structuredClone(anchor));
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('duplicate');
});
test('cohort binding recomputes ordered registration digests rather than trusting copied constants', async () => {
  const { cohort, registration } = await boundFixture(2);
  expect(() => validateCohort(cohort, registration)).not.toThrow();
  expect(() => validateCohort(cohort)).toThrow('ordered digest');
  cohort.digests.heldout = 'copied-but-not-recomputed';
  expect(() => validateCohort(cohort, registration)).toThrow('ordered digest');
});
test('feature reconciliation rejects unregistered and wrong-partition documents', async () => {
  const { metadata, cohort, registration } = await boundFixture(1);
  const original = structuredClone(metadata.documents[0]);
  metadata.documents[0].id = 'unregistered';
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('unregistered');
  metadata.documents[0] = { ...original, partition: 'heldout' };
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('wrong-partition');
});
test('feature reconciliation rejects unexplained omissions and exclusions', async () => {
  const { metadata, cohort, registration } = await boundFixture(1);
  const removed = metadata.documents.pop();
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('omissions');
  metadata.exclusions.push({ id: removed.id, partition: removed.partition, reason: '' });
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('unexplained exclusion');
  metadata.exclusions[0].reason = 'tokenization: no exact aliases';
  expect(() => validateFeatures(metadata, cohort, registration)).not.toThrow();
  metadata.exclusions.push({ ...metadata.exclusions[0] });
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('duplicate');
});
test('registered primary anchors and candidate entity identity/order/labels are required', async () => {
  const { metadata, cohort, registration } = await boundFixture(1);
  const doc = metadata.documents[0], originals = structuredClone(doc.anchors);
  doc.anchors.pop();
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('missing registered primary');
  doc.anchors = structuredClone(originals);
  doc.anchors[0].candidates[0].entity = 999;
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('candidate entity');
  doc.anchors = structuredClone(originals);
  doc.anchors[0].candidates[0].positive = !doc.anchors[0].candidates[0].positive;
  expect(() => validateFeatures(metadata, cohort, registration)).toThrow('label');
});
test('decision checks metadata hash and every run against exported held-out inventory', async () => {
  const { input, features, cohort, registration } = await boundFixture(1);
  const originalHash = input.feature_metadata_sha256;
  input.feature_metadata_sha256 = 'wrong';
  expect(() => decide(input, features, cohort, registration)).toThrow('feature_metadata_sha256 mismatch');
  input.feature_metadata_sha256 = originalHash;
  const original = structuredClone(input.runs[0].predictions);
  input.runs[0].predictions = [];
  expect(() => decide(input, features, cohort, registration)).toThrow('held-out inventory');
  input.runs[0].predictions = structuredClone(original);
  input.runs[0].predictions[0].anchors.pop();
  expect(() => decide(input, features, cohort, registration)).toThrow('missing or extra prediction anchors');
  input.runs[0].predictions = structuredClone(original);
  input.runs[0].predictions[0].partition = 'fit';
  expect(() => decide(input, features, cohort, registration)).toThrow('partition');
});
test('decision rejects candidate changes, anchor changes, and selection flag changes across seeds and arms', async () => {
  const { input, features, cohort, registration } = await boundFixture(1);
  const original = structuredClone(input.runs[2].predictions);
  for (const mutate of [
    anchor => { anchor.candidates[0].entity = 100; },
    anchor => { anchor.candidates.reverse(); },
    anchor => { anchor.candidates[0].positive = !anchor.candidates[0].positive; },
    anchor => { anchor.id += ':changed'; },
    anchor => { anchor.primary = false; },
    anchor => { anchor.on_policy = true; },
    anchor => { anchor.permutable = false; },
  ]) {
    input.runs[2].predictions = structuredClone(original);
    mutate(input.runs[2].predictions[0].anchors[0]);
    expect(() => decide(input, features, cohort, registration)).toThrow('identity, label, order or selection flags');
  }
});
test('feature metadata bytes bind the supplied banks and exclusions', async () => {
  const fixture = await boundFixture(1);
  fixture.metadata.exclusions.push({ id: 'unknown', partition: 'heldout', reason: 'tokenization: invalid' });
  await fixture.save();
  await expect(loadFeatures(fixture.directory, fixture.cohort, fixture.registration)).rejects.toThrow('unregistered');
});
