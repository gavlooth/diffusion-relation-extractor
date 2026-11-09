import { DIGESTS, EXCLUDED_IDS, MODEL_SHA256, TAG, sha256 } from './select-cohort.mjs';
export const SLOT_RULES = {
  subject: 'maximum exact P(R=r,raw subject=s), object integrated out; lowest slot breaks ties',
  relation: 'maximum exact P(R=r), subject and object integrated out; lowest slot breaks ties' };
export const REGISTRATION = { digests: DIGESTS, counts: { fit: 256, dev: 64, heldout: 128 }, slot_rule: 'subject' };
export const withSlotRule = rule => {
  if (!Object.hasOwn(SLOT_RULES, rule)) throw new Error(`--slot-rule must be subject or relation, got ${rule}`);
  return { ...REGISTRATION, slot_rule: rule };
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const pair = anchor => JSON.stringify([anchor.subject, anchor.relation]);
const documentKey = doc => JSON.stringify([doc.partition, doc.id]);
export function anchorId(document, anchor) {
  return `${document.id}:${anchor.subject}:${anchor.relation}:${anchor.primary ? 'primary' : 'own'}:${anchor.owner_slot}:${anchor.subject_raw.start}:${anchor.subject_raw.end}`;
}
export function predictionIdentity(anchor) {
  return Object.fromEntries(['id', 'primary', 'on_policy', 'subject', 'relation', 'owner_slot', 'subject_raw', 'subject_span_index', 'native_relation_index', 'relation_index', 'slot_index', 'base_offset', 'candidates'].map(key => [key, anchor[key]]));
}
export function validateCohort(cohort, registration = REGISTRATION) {
  if (cohort.format !== TAG || cohort.model_sha256 !== MODEL_SHA256 || cohort.optimizer_steps !== 1946) throw new Error('cohort checkpoint identity mismatch');
  const documents = new Map(), texts = new Set();
  for (const doc of cohort.documents) {
    if (!Object.hasOwn(registration.counts, doc.partition) || doc.source !== 'redocred' || doc.language !== 'en' || doc.split !== (doc.partition === 'heldout' ? 'validation' : 'train') || EXCLUDED_IDS.includes(doc.id)) throw new Error('unregistered cohort partition/source');
    const key = documentKey(doc);
    if (documents.has(key) || texts.has(doc.textsha)) throw new Error('duplicate cohort document/text');
    if (doc.key !== sha256([TAG, doc.split, doc.source, doc.language, doc.id, doc.textsha].join('\0'))) throw new Error('cohort document hash mismatch');
    const anchors = new Set();
    if (!doc.anchors.length || doc.anchors.length > 16) throw new Error('invalid registered anchor count');
    for (const anchor of doc.anchors) {
      if (anchors.has(pair(anchor)) || !Number.isInteger(anchor.subject) || !anchor.positive_objects.length || anchor.positive_objects.includes(anchor.subject) || !same(anchor.positive_objects, [...new Set(anchor.positive_objects)].sort((a, b) => a - b))) throw new Error('invalid registered anchor');
      anchors.add(pair(anchor));
      if (anchor.key !== sha256([TAG, 'anchor', doc.source, doc.language, doc.id, doc.textsha, String(anchor.subject), anchor.relation].join('\0'))) throw new Error('registered anchor hash mismatch');
    }
    if (!same(doc.anchors.map(a => a.key), doc.anchors.map(a => a.key).toSorted())) throw new Error('registered anchor order mismatch');
    documents.set(key, doc); texts.add(doc.textsha);
  }
  for (const partition of Object.keys(registration.counts)) {
    const docs = cohort.documents.filter(doc => doc.partition === partition);
    const digest = sha256(JSON.stringify(docs.map(({ id, textsha }) => ({ id, textsha }))));
    if (docs.length !== registration.counts[partition] || digest !== registration.digests[partition] || cohort.digests[partition] !== digest) throw new Error(`registered ${partition} ordered digest mismatch`);
    if (!same(docs.map(doc => doc.key), docs.map(doc => doc.key).toSorted())) throw new Error('cohort hash order mismatch');
  }
  return documents;
}
export function validateFeatures(metadata, cohort, registration = REGISTRATION) {
  const registered = validateCohort(cohort, registration);
  if (metadata.format !== 'pair-features-v1' || metadata.model_sha256 !== MODEL_SHA256 || metadata.rounds !== 1 || metadata.hidden !== 512 || metadata.status !== 'complete') throw new Error('not a complete pinned round-one export');
  for (const partition of Object.keys(registration.digests)) if (metadata.cohort_digests?.[partition] !== registration.digests[partition]) throw new Error('feature cohort digest mismatch');
  if (metadata.slot_rule !== SLOT_RULES[registration.slot_rule]) throw new Error(`feature slot rule does not match registered ${registration.slot_rule} rule`);
  const accounted = new Set();
  for (const doc of [...metadata.documents, ...metadata.exclusions]) {
    const key = documentKey(doc), original = registered.get(key);
    if (!original || accounted.has(key)) throw new Error('unregistered/wrong-partition or duplicate exported document/exclusion');
    accounted.add(key);
    if (Object.hasOwn(doc, 'reason')) {
      if (typeof doc.reason !== 'string' || !/^tokenization:\s*\S/.test(doc.reason)) throw new Error('unexplained exclusion');
      continue;
    }
    if (doc.textsha !== original.textsha || doc.source !== original.source || doc.language !== original.language || doc.split !== original.split) throw new Error('exported document identity/partition mismatch');
    validateDocument(doc, original, metadata.relation_mapping, registration);
  }
  if (accounted.size !== registered.size) throw new Error('unexplained cohort omissions');
  return registered;
}
function validateDocument(doc, original, mapping, registration) {
  const ids = new Set(), primary = new Map(), sampled = new Set();
  const expected = new Map(original.anchors.map(anchor => [pair(anchor), anchor]));
  const entities = doc.entities.map(entity => entity.id);
  if (!entities.length || !same(entities, [...new Set(entities)].sort((a, b) => a - b))) throw new Error('invalid candidate entity inventory');
  const tokenIndex = new Map(doc.starts.map((start, i) => [start.token, i]));
  if (tokenIndex.size !== doc.starts.length) throw new Error('duplicate mention-start token');
  for (const anchor of doc.anchors) {
    if (ids.has(anchor.id) || anchor.id !== anchorId(doc, anchor)) throw new Error('duplicate or invalid anchor identity');
    ids.add(anchor.id);
    const originalAnchor = expected.get(pair(anchor));
    if (!originalAnchor || typeof anchor.primary !== 'boolean' || typeof anchor.on_policy !== 'boolean') throw new Error('unregistered anchor/selection flags');
    const relation = mapping.find(item => item.native === anchor.relation);
    if (!relation || relation.model_index !== anchor.native_relation_index || relation.vector_index !== anchor.relation_index) throw new Error('anchor native relation mapping mismatch');
    const mentions = doc.mentions.filter(mention => mention.entity === anchor.subject);
    const matching = mentions.find(mention => same(mention.raw, anchor.subject_raw) && mention.span_index === anchor.subject_span_index);
    if (!matching || !Number.isInteger(anchor.owner_slot) || anchor.owner_slot < 0 || anchor.owner_slot >= doc.queries) throw new Error('anchor subject/slot identity mismatch');
    if (anchor.primary && registration.slot_rule === 'relation') {
      const shared = doc.anchors.find(other => other.primary && other.relation === anchor.relation);
      if (shared.owner_slot !== anchor.owner_slot) throw new Error('relation-only slot rule: primary anchors of one relation must share their slot');
    }
    if (anchor.primary) {
      if (primary.has(pair(anchor))) throw new Error('duplicate primary anchor');
      const earliest = [...mentions].sort((a, b) => a.raw.start - b.raw.start || a.raw.end - b.raw.end)[0];
      if (!same(earliest.raw, anchor.subject_raw)) throw new Error('primary subject is not earliest mention');
      primary.set(pair(anchor), anchor);
    } else {
      if (!anchor.on_policy || !anchor.provenance?.length || anchor.provenance.some(proposal => proposal.kind !== 'own_positive_stratified' || proposal.round !== 1 || proposal.owner_slot !== anchor.owner_slot || proposal.raw_spans[0] !== anchor.subject_raw.start || proposal.raw_spans[1] !== anchor.subject_raw.end)) throw new Error('invalid own-sample selection/provenance');
      sampled.add(pair(anchor));
    }
    const candidates = anchor.candidates;
    if (!same(candidates.map(candidate => candidate.entity), entities.filter(entity => entity !== anchor.subject))) throw new Error('candidate entity identity/order mismatch');
    for (const candidate of candidates) {
      const positive = originalAnchor.positive_objects.includes(candidate.entity);
      if (candidate.positive !== positive || candidate.known_false !== !positive) throw new Error('candidate positive/known-false label mismatch');
      const starts = [...new Set(doc.mentions.filter(mention => mention.entity === candidate.entity).map(mention => tokenIndex.get(mention.canonical[2])))].sort((a, b) => a - b);
      if (!starts.length || starts.some(start => start === undefined) || !same(starts, candidate.starts)) throw new Error('candidate mention-start support mismatch');
    }
    if (!candidates.some(candidate => candidate.positive) || !candidates.some(candidate => !candidate.positive)) throw new Error('anchor lacks positive/known-false candidates');
  }
  if (primary.size !== expected.size) throw new Error('missing registered primary anchors');
  for (const [key, anchor] of primary) if (anchor.on_policy !== sampled.has(key)) throw new Error('primary own-sample coverage flag mismatch');
}
export function validatePredictions(predictions, exported) {
  const expected = new Map(exported.filter(doc => doc.partition === 'heldout').map(doc => [doc.id, doc]));
  if (predictions.length !== expected.size) throw new Error('prediction held-out inventory mismatch');
  const seen = new Set();
  for (const doc of predictions) {
    const source = expected.get(doc.id);
    if (!source || seen.has(doc.id) || doc.partition !== 'heldout' || doc.textsha !== source.textsha) throw new Error('prediction document identity/partition mismatch');
    seen.add(doc.id);
    if (doc.anchors.length !== source.anchors.length) throw new Error('missing or extra prediction anchors');
    for (let i = 0; i < source.anchors.length; i++) {
      const anchor = doc.anchors[i], original = source.anchors[i];
      const permutable = original.primary && source.anchors.some(other => other.primary && other.relation === original.relation && other.subject !== original.subject);
      if (!same(predictionIdentity(anchor), predictionIdentity(original)) || anchor.permutable !== Boolean(permutable)) throw new Error('prediction anchor/candidate identity, label, order or selection flags mismatch');
      if (!same(anchor.positive, original.candidates.map(candidate => candidate.positive)) || anchor.scores.length !== original.candidates.length || anchor.scores.some(score => !Number.isFinite(score))) throw new Error('invalid prediction scores/labels');
    }
  }
}
