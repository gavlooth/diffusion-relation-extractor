#!/usr/bin/env bun
// Deterministic ReDocRED dev cohort preparation for the Step-0 yardstick.
// No model computation, no training-run access: reads a prepared ReDocRED dev
// JSONL and a supplied historical id list, and fixes two disjoint halves:
//   report   = `reportSize` documents outside the supplied historical id list;
//   choosing  = `chooseSize` documents including every supplied historical id.
// "Outside the supplied historical id list" means exactly that: it cannot
// establish global unseen status. Selection uses a stable hash with a pinned
// seed and is invariant to input row order. Rows carry the exact raw JSONL
// line SHA-256 plus source file bytes hash, so the Rust loader can bind rows
// and compute record hashes itself; this tool binds the unchanged file and lines.
import { createInterface } from 'node:readline';
import { Readable } from 'node:stream';
import { resolve } from 'node:path';
import { options } from './pair-probe/select-cohort.mjs';

export const FORMAT = 'diffusion-step0-cohort-v1';
export const DEFAULT_SEED = 'diffusion-step0-cohort-v1';
export const INPUT_DEFAULT = '/home/christos/data/dre/relations/prepared/redocred/en/validation.jsonl';
export const NATIVE_IDS_DEFAULT = '/home/christos/dre-scratch/experiments/evidence/component-attribution/body-probe/native216-redocred-ids.json';

export const sha256 = text => new Bun.CryptoHasher('sha256').update(text).digest('hex');
export async function fileSha256(path) {
  const hash = new Bun.CryptoHasher('sha256');
  for await (const chunk of Bun.file(path).stream()) hash.update(chunk);
  return hash.digest('hex');
}

export function normalizeObserved(ids) {
  const tuples = [];
  const bare = [];
  for (const entry of ids) {
    if (typeof entry === 'string') {
      if (!entry) throw new Error('empty native id');
      bare.push(entry);
    } else if (entry && typeof entry === 'object') {
      if (typeof entry.id !== 'string' || !entry.id) throw new Error('native id object requires a nonempty string id');
      tuples.push([entry.source ?? '*', entry.language ?? '*', entry.id]);
    } else {
      throw new Error('invalid native id entry');
    }
  }
  return { tuples, bare };
}
export function isObserved(record, observed) {
  if (observed.bare.includes(record.id)) return true;
  return observed.tuples.some(([source, language, id]) =>
    (source === '*' || source === record.source) && (language === '*' || language === record.language) && id === record.id);
}

export function selectCohort(entries, {
  observedIds, reportSize = 20, chooseSize = 20, seed = DEFAULT_SEED,
  expectSource = 'redocred', expectLanguage = 'en', expectSplit = 'validation',
} = {}) {
  if (!Number.isInteger(reportSize) || reportSize <= 0) throw new Error('report-size must be a positive integer');
  if (!Number.isInteger(chooseSize) || chooseSize <= 0) throw new Error('choose-size must be a positive integer');
  if (typeof seed !== 'string' || !seed) throw new Error('seed must be a nonempty string');
  const observed = normalizeObserved(observedIds);
  const identities = new Map();
  const lineHashes = new Map();
  for (const { line, record } of entries) {
    if (typeof line !== 'string' || !line) throw new Error('entry line must be a nonempty string');
    if (!record || typeof record !== 'object') throw new Error('record must be an object');
    if (typeof record.id !== 'string' || !record.id) throw new Error('record id must be a nonempty string');
    if (record.source !== expectSource) throw new Error(`record source ${record.source} != ${expectSource}`);
    if (record.language !== expectLanguage) throw new Error(`record language ${record.language} != ${expectLanguage}`);
    if (expectSplit && record.split && record.split !== expectSplit) throw new Error(`record split ${record.split} != ${expectSplit}`);
    const identity = `${record.source}/${record.language}/${record.id}`;
    if (identities.has(identity)) throw new Error(`duplicate canonical document id: ${identity}`);
    identities.set(identity, record);
    const lineHash = sha256(line);
    if (lineHashes.has(lineHash)) throw new Error(`duplicate line hash ${lineHash}`);
    lineHashes.set(lineHash, identity);
  }
  const missing = [];
  for (const bare of observed.bare) if (![...identities.values()].some(record => record.id === bare)) missing.push(bare);
  for (const [source, language, id] of observed.tuples) {
    const present = [...identities.values()].some(record =>
      (source === '*' || source === record.source) && (language === '*' || language === record.language) && record.id === id);
    if (!present) missing.push(`${source}/${language}/${id}`);
  }
  if (missing.length) throw new Error(`native ids not found in input: ${missing.join(', ')}`);

  const other = [];
  const observedRecords = [];
  for (const { record } of entries) {
    if (isObserved(record, observed)) observedRecords.push(record);
    else other.push(record);
  }
  if (observedRecords.length > chooseSize) {
    throw new Error(`observed set (${observedRecords.length}) exceeds choosing half size (${chooseSize})`);
  }
  const needOther = chooseSize - observedRecords.length;
  if (other.length < reportSize + needOther) {
    throw new Error(`insufficient unique eligible documents: ${other.length} available outside the historical id list, need ${reportSize}+${needOther}`);
  }
  const pickKey = record => sha256([seed, record.source, record.language, record.id].join('\0'));
  const byKey = (a, b) => pickKey(a).localeCompare(pickKey(b)) || a.id.localeCompare(b.id);
  const ordered = [...other].sort(byKey);
  const row = record => {
    const entry = entries.find(({ record: candidate }) => candidate === record);
    return {
      source: record.source, language: record.language, id: record.id,
      line_sha256: sha256(entry.line), key: pickKey(record),
    };
  };
  const report = ordered.slice(0, reportSize).map(row);
  const choosingOther = ordered.slice(reportSize, reportSize + needOther).map(row);
  const choosingObserved = [...observedRecords].sort(byKey).map(row);
  const choosing = [...choosingObserved, ...choosingOther];

  const reportIds = new Set(report.map(r => r.id));
  const overlap = choosing.filter(r => reportIds.has(r.id)).map(r => r.id);
  if (overlap.length) throw new Error(`cross-half overlap: ${overlap.join(', ')}`);
  for (const r of report) {
    if (isObserved({ source: r.source, language: r.language, id: r.id }, observed)) {
      throw new Error(`observed document landed in report half: ${r.id}`);
    }
  }
  if (report.length !== reportSize) throw new Error(`report half size ${report.length} != ${reportSize}`);
  if (choosing.length !== chooseSize) throw new Error(`choosing half size ${choosing.length} != ${chooseSize}`);
  const all = [...report, ...choosing];
  if (new Set(all.map(r => r.id)).size !== all.length) throw new Error('canonical ids not unique across cohort');
  if (new Set(all.map(r => r.line_sha256)).size !== all.length) throw new Error('line hashes not unique across cohort');
  const observedInChoosing = choosing.filter(r => isObserved({ source: r.source, language: r.language, id: r.id }, observed)).length;
  if (observedInChoosing !== observedRecords.length) throw new Error('not all observed documents are in choosing half');
  return {
    report, choosing, observedCount: observedRecords.length, otherEligible: other.length,
    validation: { unique_ids: true, disjoint: true, observed_not_in_report: true, observed_in_choosing: true },
  };
}

async function readEntries(path) {
  const result = [];
  for await (const line of createInterface({ input: Readable.fromWeb(Bun.file(path).stream()), crlfDelay: Infinity })) {
    if (line.trim()) result.push({ line, record: JSON.parse(line) });
  }
  return result;
}

if (import.meta.main) {
  const args = options(Bun.argv.slice(2), [
    '--input', '--native-ids', '--output', '--report-size', '--choose-size', '--seed',
    '--expected-input-sha256', '--dataset-id', '--dataset-revision',
  ]);
  if (typeof args.output !== 'string' || !args.output) {
    throw new Error('usage: prepare-diffusion-cohort.mjs --output cohort.json [--input validation.jsonl] [--native-ids ids.json] [--report-size 20] [--choose-size 20] [--seed ...] [--expected-input-sha256 hex] [--dataset-id ID] [--dataset-revision REV]');
  }
  const output = resolve(args.output);
  const input = resolve(args.input ?? INPUT_DEFAULT);
  const nativeIdsPath = resolve(args['native-ids'] ?? NATIVE_IDS_DEFAULT);
  const reportSize = Number(args['report-size'] ?? 20);
  const chooseSize = Number(args['choose-size'] ?? 20);
  if (!Number.isInteger(reportSize) || reportSize <= 0) throw new Error('report-size must be a positive integer');
  if (!Number.isInteger(chooseSize) || chooseSize <= 0) throw new Error('choose-size must be a positive integer');
  const sourceSha256 = await fileSha256(input);
  if (args['expected-input-sha256'] && args['expected-input-sha256'] !== sourceSha256) {
    throw new Error(`input SHA256 mismatch: got ${sourceSha256}, expected ${args['expected-input-sha256']}`);
  }
  const entries = await readEntries(input);
  const nativeIds = JSON.parse(await Bun.file(nativeIdsPath).text());
  const cohort = selectCohort(entries, {
    observedIds: nativeIds, reportSize, chooseSize, seed: args.seed ?? DEFAULT_SEED,
  });
  const records = [
    ...cohort.report.map(row => ({ ...row, partition: 'report' })),
    ...cohort.choosing.map(row => ({ ...row, partition: 'choosing' })),
  ];
  const manifest = {
    format: FORMAT,
    seed: args.seed ?? DEFAULT_SEED,
    source_file: input,
    source_sha256: sourceSha256,
    dataset: { id: args['dataset-id'] ?? null, revision: args['dataset-revision'] ?? null },
    eligibility: { total: entries.length, observed: cohort.observedCount, other: cohort.otherEligible },
    records,
    verification: cohort.validation,
  };
  await Bun.write(output, JSON.stringify(manifest, null, 2) + '\n');
  const idsFor = rows => rows.map(({ source, language, id }) => ({ source, language, id }));
  await Bun.write(output + '.choosing.ids.json', JSON.stringify(idsFor(cohort.choosing), null, 2) + '\n');
  await Bun.write(output + '.report.ids.json', JSON.stringify(idsFor(cohort.report), null, 2) + '\n');
  await Bun.write(output + '.sha256', `${await fileSha256(output)}  ${output}\n`);
  console.log(JSON.stringify({
    format: FORMAT, seed: args.seed ?? DEFAULT_SEED,
    source_file: input, source_sha256: sourceSha256,
    eligibility: { total: entries.length, observed: cohort.observedCount, other: cohort.otherEligible },
    halves: { choosing: cohort.choosing.length, report: cohort.report.length },
    verification: cohort.validation, output,
  }, null, 2));
}
