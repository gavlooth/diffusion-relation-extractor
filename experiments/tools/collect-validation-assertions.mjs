#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { assertionId, baselineTarget, recordHash } from './collect-training-assertions.mjs';
import { verifiedProbeBundle } from './probe-resume.mjs';

export const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const fail = message => { throw Error(message); };
export const identity = row => JSON.stringify([row?.source, row?.language, row?.id, row?.record_sha256]);
const decoder = new TextDecoder('utf-8', { fatal: true });
const partial = source => ['redfm', 'sredfm'].includes(source);
export function parseOptions(args) {
  const result = {};
  while (args.length) {
    const key = args.shift();
    if (!key.startsWith('--') || Object.hasOwn(result, key) || !args.length || args[0].startsWith('--')) fail(`invalid option ${key}`);
    result[key] = args.shift();
  }
  return result;
}
export function required(options, key) { if (!options[key]) fail(`${key} is required`); return options[key]; }
export function lines(bytes) { return bytes.toString('utf8').split(/\r?\n/).filter(Boolean); }
function checkedSpan(endpoint, bytes) {
  const start = endpoint?.start_byte, end = endpoint?.end_byte;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start >= end || end > bytes.length) fail('invalid emitted byte span');
  return { start_byte: start, end_byte: end, surface: decoder.decode(bytes.subarray(start, end)) };
}
export function inventory(report, sidecar, rawLines) {
  const rows = report?.modes?.proposed_entities?.documents, cohort = report?.cohort?.records;
  if (rows?.length !== 216 || cohort?.length !== 216 || rawLines.length !== 216 || sidecar?.documents?.length !== 216
      || sidecar.version !== 1 || sidecar.kind !== 'proposed_entity_relation_tuples') fail('expected complete ordered native216 inputs');
  if (report.cohort.split !== 'validation' || report.cohort.test_splits_opened !== false || report.cohort.checked_diagnostics !== false
      || sidecar.manifest?.cohort?.split !== 'validation' || sidecar.manifest?.cohort?.record_rows !== 216
      || sidecar.manifest?.model_sha256 !== report.model_sha256 || sidecar.manifest?.evaluator_sha256 !== report.evaluator_sha256
      || sidecar.manifest?.cohort?.sha256 !== report.cohort.sha256) fail('validation report/sidecar provenance differs');
  const hashes = new Set();
  const result = rawLines.map((raw, document_row) => {
    const record = JSON.parse(raw), digest = recordHash(raw);
    const id = { source: record.source, language: record.language, id: record.id, record_sha256: digest };
    hashes.add(digest);
    if (record.split !== 'validation' || [cohort[document_row], rows[document_row], sidecar.documents[document_row]].some(row => identity(row) !== identity(id))) fail(`ordered record identity differs at row ${document_row}`);
    const output = sidecar.documents[document_row], counts = rows[document_row].counts;
    if (!Array.isArray(output.tuples) || output.tuples.length !== counts?.emitted_positive_slots) fail(`tuple count differs at row ${document_row}`);
    for (const field of ['tp', 'fp', 'fn_']) if (!Number.isSafeInteger(counts[field]) || counts[field] < 0) fail('invalid native counts');
    const bytes = Buffer.from(record.text), unique = new Map();
    for (const [tuple_index, tuple] of output.tuples.entries()) {
      if (typeof tuple.predicate_id !== 'string' || !tuple.predicate_id.startsWith(`${record.source}:`)) fail('non-native emitted predicate');
      const subject = checkedSpan(tuple.subject, bytes), object = checkedSpan(tuple.object, bytes);
      const canonical_assertion_id = assertionId(digest, subject, tuple.predicate_id, object);
      if (unique.has(canonical_assertion_id)) { unique.get(canonical_assertion_id).tuple_indices.push(tuple_index); continue; }
      const baseline = baselineTarget(record, subject, object, tuple.predicate_id);
      unique.set(canonical_assertion_id, {
        candidate_id: sha(Buffer.from(`${document_row}\0${canonical_assertion_id}`)), canonical_assertion_id,
        document_row, record_sha256: digest, document_id: record.id, source: record.source, language: record.language,
        split: 'validation', subject_text: subject.surface, subject_span_bytes: [subject.start_byte, subject.end_byte],
        object_text: object.surface, object_span_bytes: [object.start_byte, object.end_byte], predicate_id: tuple.predicate_id,
        document_text: record.text, baseline_fact_target: baseline, tuple_indices: [tuple_index],
      });
    }
    const values = [...unique.values()];
    return { ...id, document_row, partial: partial(record.source), native_counts: counts,
      K_i: values.filter(item => item.baseline_fact_target.value === true).length,
      items: partial(record.source) ? values.filter(item => item.baseline_fact_target.value !== true) : [] };
  });
  if (hashes.size !== 213) fail(`expected213 unique records, got${hashes.size}`);
  return result;
}
export function samplingDesign(rows, cap = 600, seed = 'H012-checked-negative-quality-audit-v1') {
  if (!Number.isSafeInteger(cap) || cap < 1 || cap > 600) fail('sample cap must be1..600');
  const design = rows.map(row => ({ document_row: row.document_row, source: row.source, language: row.language,
    N_i: row.items.length, K_i: row.K_i, n_i: Math.min(2, row.items.length), quota: 0, remainder: 0,
    tie_rank: sha(Buffer.from(`${seed}\0${row.document_row}`)) }));
  const total = design.reduce((sum, row) => sum + row.N_i, 0), target = Math.min(cap, total);
  const minimum = design.reduce((sum, row) => sum + row.n_i, 0);
  if (minimum > target) fail('sample cap cannot cover minimum-two row allocation');
  const remaining = target - minimum, capacity = total - minimum;
  for (const row of design) {
    row.quota = capacity ? remaining * (row.N_i - row.n_i) / capacity : 0;
    const extra = Math.floor(row.quota); row.n_i += extra; row.remainder = row.quota - extra;
  }
  let left = target - design.reduce((sum, row) => sum + row.n_i, 0);
  for (const row of [...design].sort((a, b) => b.remainder - a.remainder || a.tie_rank.localeCompare(b.tie_rank))) {
    if (!left) break;
    if (row.n_i < row.N_i) { row.n_i++; left--; }
  }
  if (left) fail('sample allocation failed');
  const samples = [];
  for (const row of design) {
    row.inclusion_probability = row.N_i ? row.n_i / row.N_i : null;
    row.design_weight = row.n_i ? row.N_i / row.n_i : null;
    const ranked = rows[row.document_row].items.map(item => ({ ...item, rank: sha(Buffer.from(`${seed}\0${item.candidate_id}`)) }))
      .sort((a, b) => a.rank.localeCompare(b.rank) || a.candidate_id.localeCompare(b.candidate_id));
    for (const item of ranked.slice(0, row.n_i)) samples.push({ ...item, N_i: row.N_i, n_i: row.n_i,
      inclusion_probability: row.inclusion_probability, design_weight: row.design_weight, occurrence_count: item.tuple_indices.length });
  }
  return { design, samples };
}
export async function collect(options) {
  const bundlePath = path.resolve(required(options, '--bundle')), reportPath = path.resolve(required(options, '--report'));
  const sidecarPath = path.resolve(required(options, '--sidecar')), outputPath = path.resolve(required(options, '--output'));
  const bundle = await verifiedProbeBundle(bundlePath), preparedRoot = bundle.state.recorded_options?.prepared_root;
  if (typeof preparedRoot !== 'string' || !path.isAbsolute(preparedRoot)) fail('bundle lacks absolute prepared_root');
  const [reportBytes, sidecarBytes, modelBytes] = await Promise.all([reportPath, sidecarPath, path.join(bundlePath, 'model.bpk')].map(file => readFile(file)));
  const report = JSON.parse(reportBytes), sidecar = JSON.parse(sidecarBytes);
  if (report.model_sha256 !== sha(modelBytes)) fail('report model differs from supplied bundle');
  const shards = new Map(), rawLines = [];
  for (const id of report.cohort.records) {
    const shard = `${id.source}\0${id.language}`;
    if (!shards.has(shard)) {
      const found = new Map();
      for (const raw of lines(await readFile(path.join(preparedRoot, id.source, id.language, 'validation.jsonl')))) {
        const record = JSON.parse(raw);
        if (record.split !== 'validation' || record.source !== id.source || record.language !== id.language) fail('invalid prepared validation shard');
        found.set(identity({ ...record, record_sha256: recordHash(raw) }), raw);
      }
      shards.set(shard, found);
    }
    const raw = shards.get(shard).get(identity(id));
    if (!raw) fail('cohort row absent from prepared validation shard');
    rawLines.push(raw);
  }
  const rows = inventory(report, sidecar, rawLines), seed = options['--seed'] ?? 'H012-checked-negative-quality-audit-v1';
  const cap = Number(options['--max-items'] ?? 600), { design, samples } = samplingDesign(rows, cap, seed);
  const sampleBytes = Buffer.from(samples.map(item => `${JSON.stringify(item)}\n`).join(''));
  const recordsBytes = Buffer.from(rawLines.map(raw => `${raw}\n`).join('')), recordsPath = `${outputPath}.records.jsonl`;
  const manifest = { format: 'checked-validation-audit-items-v1', seed, cap, model_sha256: report.model_sha256,
    evaluator_sha256: report.evaluator_sha256, report_sha256: sha(reportBytes), sidecar_sha256: sha(sidecarBytes),
    cohort_sha256: report.cohort.sha256, cohort: report.cohort.records, records_path: recordsPath,
    input_records_sha256: sha(recordsBytes), sample_sha256: sha(sampleBytes), sampled_count: samples.length,
    candidate_count: design.reduce((sum, row) => sum + row.N_i, 0), record_rows: 216, unique_record_hashes: 213, strata: design };
  await mkdir(path.dirname(outputPath), { recursive: true });
  await writeFile(recordsPath, recordsBytes, { flag: 'wx' });
  await writeFile(outputPath, sampleBytes, { flag: 'wx' });
  await writeFile(`${outputPath}.manifest.json`, `${JSON.stringify(manifest, null, 2)}\n`, { flag: 'wx' });
  console.log(JSON.stringify({ sampled: samples.length, candidates: manifest.candidate_count, output: outputPath }));
  return manifest;
}
if (import.meta.main) collect(parseOptions(process.argv.slice(2))).catch(error => { console.error(error.message); process.exitCode = 1; });
