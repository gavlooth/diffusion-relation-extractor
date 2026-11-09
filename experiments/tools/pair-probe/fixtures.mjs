// Persistent test fixture builder: real compact feature banks plus a synthetic registration.
import { afterEach } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MODEL_SHA256, TAG, sha256 } from './select-cohort.mjs';
import { SLOT_RULES, anchorId, predictionIdentity } from './binding.mjs';
import { PROTOCOL, SEEDS, loadFeatures } from './fit-probe.mjs';
const directories = [];
afterEach(async () => { await Promise.all(directories.splice(0).map(path => rm(path, { recursive: true, force: true }))); });
export async function boundFixture(heldout = 128) {
  const directory = await mkdtemp(join(tmpdir(), 'dre-pair-probe-')); directories.push(directory);
  const registered = (id, partition) => {
    const doc = { id, partition, textsha: sha256(id), split: partition === 'heldout' ? 'validation' : 'train', source: 'redocred', language: 'en' };
    doc.key = sha256([TAG, doc.split, doc.source, doc.language, id, doc.textsha].join('\0'));
    doc.anchors = [0, 1].map(subject => ({ subject, relation: 'redocred:R', positive_objects: [subject === 0 ? 1 : 2],
      key: sha256([TAG, 'anchor', doc.source, doc.language, id, doc.textsha, String(subject), 'redocred:R'].join('\0')) })).sort((a, b) => a.key.localeCompare(b.key));
    return doc;
  };
  const lists = { fit: [registered('fit', 'fit')], dev: [registered('dev', 'dev')], heldout: Array.from({ length: heldout }, (_, i) => registered(`doc${i}`, 'heldout')).sort((a, b) => a.key.localeCompare(b.key)) };
  const registration = { counts: Object.fromEntries(Object.entries(lists).map(([partition, docs]) => [partition, docs.length])),
    digests: Object.fromEntries(Object.entries(lists).map(([partition, docs]) => [partition, sha256(JSON.stringify(docs.map(({ id, textsha }) => ({ id, textsha }))))])), slot_rule: 'subject' };
  const cohort = { format: TAG, model_sha256: MODEL_SHA256, optimizer_steps: 1946, digests: registration.digests, documents: Object.values(lists).flat() };
  const documents = cohort.documents.map(original => {
    const doc = { id: original.id, partition: original.partition, split: original.split, textsha: original.textsha, source: original.source, language: original.language, queries: 2,
      entities: [0, 1, 2, 3].map(id => ({ id })), starts: [0, 1, 2].map(token => ({ token, vector_index: token })),
      mentions: [0, 1, 2, 3].map(entity => { const span = Math.min(entity, 2); return { entity, span_index: span, raw: { start: span * 2, end: span * 2 + 1 }, canonical: [0, 0, span, span, 0, 1] }; }) };
    doc.anchors = original.anchors.map(registered => {
      const anchor = { primary: true, on_policy: false, subject: registered.subject, relation: registered.relation, owner_slot: registered.subject,
        subject_raw: doc.mentions[registered.subject].raw, subject_span_index: registered.subject, native_relation_index: 1, relation_index: 0, slot_index: registered.subject, base_offset: 0, provenance: [],
        candidates: doc.entities.filter(entity => entity.id !== registered.subject).map(entity => ({ entity: entity.id, positive: registered.positive_objects.includes(entity.id), known_false: !registered.positive_objects.includes(entity.id), starts: [Math.min(entity.id, 2)] })) };
      return { ...anchor, id: anchorId(doc, anchor) };
    });
    return doc;
  });
  const metadata = { format: 'pair-features-v1', status: 'complete', model_sha256: MODEL_SHA256, rounds: 1, hidden: 512, cohort_digests: registration.digests, slot_rule: SLOT_RULES[registration.slot_rule ?? 'subject'],
    documents, exclusions: [], relation_mapping: [{ native: 'redocred:R', model_index: 1, vector_index: 0 }], banks: {} };
  const values = { slots: new Float32Array(2 * 512), relations: new Float32Array(512), spans: new Float32Array(3 * 512), starts: new Float32Array(3 * 512), base: new Float32Array(3) };
  values.spans[0] = 1; values.spans[512] = 2; values.spans[1024] = 9;
  for (const [name, data] of Object.entries(values)) {
    const file = `${name}.f32`; await Bun.write(join(directory, file), data);
    metadata.banks[name] = { file, shape: name === 'base' ? [data.length] : [data.length / 512, 512], sha256: sha256(new Uint8Array(data.buffer)) };
  }
  const save = async () => { await Bun.write(join(directory, 'metadata.json'), JSON.stringify(metadata)); };
  await save();
  const features = await loadFeatures(directory, cohort, registration);
  const input = { format: 'pair-probe-v1', model_sha256: MODEL_SHA256, cohort_digests: registration.digests, protocol: PROTOCOL, exclusions: [], feature_metadata_sha256: features.metadata_sha256,
    runs: SEEDS.flatMap(seed => ['subject-aware', 'control'].map(arm => {
      const predictions = documents.filter(doc => doc.partition === 'heldout').map(doc => ({ id: doc.id, textsha: doc.textsha, partition: doc.partition,
        anchors: doc.anchors.map(anchor => ({ ...structuredClone(predictionIdentity(anchor)), permutable: true, positive: anchor.candidates.map(candidate => candidate.positive),
          scores: anchor.candidates.map(candidate => arm === 'control' ? 0 : candidate.positive ? 2 : 0) })) }));
      const subject_permutation = structuredClone(predictions);
      if (arm === 'subject-aware') for (const doc of subject_permutation) for (const anchor of doc.anchors) anchor.scores = anchor.positive.map(value => value ? 0 : 2);
      return { seed, arm, best_epoch: 1, predictions, subject_permutation };
    })) };
  return { directory, metadata, cohort, registration, features, input, save };
}
