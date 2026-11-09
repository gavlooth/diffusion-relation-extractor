// No model computation. Only released ReDocRED train and validation are read.
import { createInterface } from 'node:readline';
import { Readable } from 'node:stream';
import { resolve } from 'node:path';
export const TAG = 'subject-object-frozen-v1';
export const MODEL_SHA256 = '130146aeb1181657d4d3c963a41ca4a244fa4ff2da38f0af081677849339b6d5';
export const CHECKPOINT = '/home/christos/dre-scratch/experiments/H004-unknown-winner-scorer/test-0/control/probe-9HCcPC/latest';
export const DIGESTS = {
  fit: '7b176713b5c2a2c844e40a43bc69bf94c4130b589e949aa087c8f94076f74540',
  dev: '98bba2d854ce9a01812a353b366c75fc0776ad22777e23c13152dfbef2f4ce89',
  heldout: '9944c581cce27642aa2c9feac66f274edcffb02d4d0fde6b9a512c31a9fb052a',
};
export const EXCLUDED_IDS = ['Nicky Ladanowski', 'Association of Australian Artistes', 'Lehmann Bernheimer', 'Two Doors Down', 'ROKETSAN', 'Fyllingen Fotball', 'University College London Hospitals NHS Foundation Trust', 'Surreal (song)'];
export const sha256 = text => new Bun.CryptoHasher('sha256').update(text).digest('hex');
export function eligibleAnchors(record) {
  const relations = new Map();
  for (const triple of record.relations) {
    if (triple.label === 'NO_RELATION') continue;
    if (!relations.has(triple.label)) relations.set(triple.label, new Map());
    const subjects = relations.get(triple.label);
    if (!subjects.has(triple.subject)) subjects.set(triple.subject, new Set());
    subjects.get(triple.subject).add(triple.object);
  }
  const result = [];
  for (const [relation, subjects] of relations) {
    if (subjects.size < 2 || new Set([...subjects.values()].map(objects => [...objects].sort((a, b) => a - b).join(','))).size < 2) continue;
    for (const [subject, objects] of subjects) {
      if (record.entities.some(entity => entity.id !== subject && !objects.has(entity.id)) && [...objects].some(object => object !== subject)) {
        result.push({ subject, relation, positive_objects: [...objects].filter(object => object !== subject).sort((a, b) => a - b) });
      }
    }
  }
  return result;
}
export function selectDocuments(train, validation) {
  const eligible = (records, split) => {
    const ordered = records.flatMap(record => {
      if (record.source !== 'redocred' || record.language !== 'en' || record.split !== split) throw new Error('only ReDocRED English train/validation are allowed');
      if (EXCLUDED_IDS.includes(record.id)) return [];
      const anchors = eligibleAnchors(record);
      if (!anchors.length) return [];
      const textsha = sha256(record.text);
      const key = sha256([TAG, split, record.source, record.language, record.id, textsha].join('\0'));
      const selected = anchors.map(anchor => ({ ...anchor, key: sha256([TAG, 'anchor', record.source, record.language, record.id, textsha, String(anchor.subject), anchor.relation].join('\0')) }))
        .sort((a, b) => a.key.localeCompare(b.key) || a.subject - b.subject || a.relation.localeCompare(b.relation)).slice(0, 16);
      return [{ id: record.id, textsha, key, split, source: record.source, language: record.language, anchors: selected, mentions: record.entities.reduce((n, entity) => n + entity.mentions.length, 0) }];
    }).sort((a, b) => a.key.localeCompare(b.key) || a.id.localeCompare(b.id));
    const seen = new Set();
    return ordered.filter(record => { if (seen.has(record.textsha)) return false; seen.add(record.textsha); return true; });
  };
  const val = eligible(validation, 'validation'), valHashes = new Set(val.map(x => x.textsha));
  const fitting = eligible(train, 'train').filter(x => !valHashes.has(x.textsha));
  const partitions = { fit: fitting.slice(0, 256), dev: fitting.slice(256, 320), heldout: val.slice(0, 128) };
  return Object.fromEntries(Object.entries(partitions).map(([partition, records]) => [partition, {
    documents: records.map(record => ({ ...record, partition })),
    digest: sha256(JSON.stringify(records.map(({ id, textsha }) => ({ id, textsha })))),
  }]));
}
async function records(path) {
  const result = [];
  for await (const line of createInterface({ input: Readable.fromWeb(Bun.file(path).stream()), crlfDelay: Infinity })) if (line.trim()) result.push(JSON.parse(line));
  return result;
}
export function options(args, allowed) {
  const result = {};
  if (args.length % 2) throw new Error('each option needs a value');
  for (let i = 0; i < args.length; i += 2) {
    if (!allowed.includes(args[i])) throw new Error(`unknown option ${args[i]}`);
    if (Object.hasOwn(result, args[i].slice(2))) throw new Error(`duplicate option ${args[i]}`);
    result[args[i].slice(2)] = args[i + 1];
  }
  return result;
}
if (import.meta.main) {
  const args = options(Bun.argv.slice(2), ['--data-root', '--output']);
  if (!args.output) throw new Error('usage: select-cohort.mjs --data-root DIR --output cohort.json');
  const root = resolve(args['data-root'] ?? '/home/christos/data/dre/relations/prepared/redocred/en');
  const files = { train: resolve(root, 'train.jsonl'), validation: resolve(root, 'validation.jsonl') };
  const partitions = selectDocuments(await records(files.train), await records(files.validation));
  for (const partition of Object.keys(DIGESTS)) {
    if (partitions[partition].digest !== DIGESTS[partition]) throw new Error(`${partition} digest mismatch: ${partitions[partition].digest} != ${DIGESTS[partition]}`);
  }
  const manifest = { format: TAG, checkpoint: CHECKPOINT, model_sha256: MODEL_SHA256, optimizer_steps: 1946, files, excluded_ids: EXCLUDED_IDS,
    anchor_hash: 'SHA256(tag NUL anchor NUL source NUL language NUL id NUL textsha NUL subject-decimal NUL native-relation-label)',
    digests: DIGESTS, documents: Object.values(partitions).flatMap(partition => partition.documents) };
  await Bun.write(args.output, JSON.stringify(manifest, null, 2) + '\n');
  console.log(JSON.stringify(Object.fromEntries(Object.entries(partitions).map(([name, partition]) => [name, { documents: partition.documents.length, anchors: partition.documents.reduce((n, doc) => n + doc.anchors.length, 0), mentions: partition.documents.reduce((n, doc) => n + doc.mentions, 0), digest: partition.digest }]))));
}
