#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { verifiedProbeBundle } from './probe-resume.mjs';

const EXPECTED_COHORT = 'cfebfaef3b4dd45c42a6c5b5feb0f6cd06fd7fdc905d85fe2e842f14a097476f';
const EXPECTED_NATIVE_GOLD = 287;
const CONSUMED = new Set(['--native-evaluator', '--native-evaluator-sha256', '--coverage', '--coverage-sha256',
  '--bundle-manifest-sha256', '--expected-model-sha256']);
const fail = message => { throw new Error(message); };
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
async function hashFile(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}
async function requireAbsent(path) {
  try { await stat(path); } catch (error) { if (error.code === 'ENOENT') return; throw error; }
  fail(`refusing to overwrite existing output: ${path}`);
}
const isHash = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
const parseOptions = args => {
  const options = {}, nativeArgs = [];
  while (args.length) {
    const key = args.shift();
    if (CONSUMED.has(key)) {
      if (Object.hasOwn(options, key) || !args.length || args[0].startsWith('--')) fail(`invalid or duplicate option ${key}`);
      options[key] = args.shift();
    } else {
      nativeArgs.push(key);
      if (key.startsWith('--') && args.length && !args[0].startsWith('--')) nativeArgs.push(args.shift());
    }
  }
  for (const key of CONSUMED) if (!options[key]) fail(`${key} is required`);
  for (const key of ['--native-evaluator-sha256', '--coverage-sha256', '--bundle-manifest-sha256', '--expected-model-sha256']) {
    if (!isHash(options[key])) fail(`${key} must be a lowercase SHA256`);
  }
  return { options, nativeArgs };
};
const nativeValue = (args, flag) => {
  const values = [];
  for (let i = 0; i < args.length; i++) if (args[i] === flag) {
    if (!args[i + 1] || args[i + 1].startsWith('--')) fail(`${flag} needs a value`);
    values.push(args[++i]);
  }
  if (values.length !== 1) fail(`${flag} must occur exactly once`);
  return values[0];
};
const identity = row => [row?.source, row?.language, row?.id, row?.record_sha256];
const equalIdentity = (left, right) => identity(left).every((value, i) => value === identity(right)[i]);
function assertionKey(recordHash, subject, predicate, object) {
  return JSON.stringify([recordHash, subject[0], subject[1], predicate, object[0], object[1]]);
}
function spanBounds(span, bytes) {
  const start = Array.isArray(span) ? span[0] : span?.start_byte;
  const end = Array.isArray(span) ? span[1] : span?.end_byte;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start >= end || end > bytes.length) fail('invalid reviewed UTF-8 byte span');
  new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(start, end));
  return [start, end];
}
function spanBoundsWithoutText(span) {
  const start = Array.isArray(span) ? span[0] : span?.start_byte;
  const end = Array.isArray(span) ? span[1] : span?.end_byte;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start >= end) fail('invalid emitted UTF-8 byte span');
  return [start, end];
}
function validateCoverage(coverage) {
  const records = coverage?.records, cases = coverage?.cases;
  if (!Array.isArray(records) || records.length !== 54 || !Array.isArray(cases) || cases.length !== 135) fail('coverage must contain the frozen54 records and135 reviewed assertions');
  const unique = new Set(records.map(row => row?.record_sha256));
  if (unique.size !== 53 || records.some(row => !row || typeof row.source !== 'string'
    || typeof row.language !== 'string' || typeof row.id !== 'string' || !isHash(row.record_sha256))) fail('coverage has invalid ordered native54 identities');
  const counts = { supported: 0, unsupported: 0, uncertain: 0 }, caseKeys = new Set(), documentTexts = new Map();
  for (const item of cases) {
    if (!item || !['supported', 'unsupported', 'uncertain'].includes(item.verdict)
      || !isHash(item.record_sha256) || typeof item.source !== 'string' || typeof item.language !== 'string'
      || typeof item.document_id !== 'string' || typeof item.predicate_id !== 'string' || typeof item.document_text !== 'string') fail('coverage has an invalid reviewed assertion');
    const bytes = Buffer.from(item.document_text, 'utf8');
    const subject = spanBounds(item.subject_span_bytes, bytes), object = spanBounds(item.object_span_bytes, bytes);
    if (!records.some(row => row.record_sha256 === item.record_sha256 && row.source === item.source
      && row.language === item.language && row.id === item.document_id)) fail('reviewed assertion is outside the frozen cohort');
    const key = assertionKey(item.record_sha256, subject, item.predicate_id, object);
    if (caseKeys.has(key)) fail('coverage contains duplicate reviewed assertions');
    caseKeys.add(key);
    const priorText = documentTexts.get(item.record_sha256);
    if (priorText !== undefined && priorText !== item.document_text) fail('coverage document text differs within a record identity');
    documentTexts.set(item.record_sha256, item.document_text);
    counts[item.verdict]++;
  }
  if (counts.unsupported !== 105 || counts.supported !== 15 || counts.uncertain !== 15) fail('coverage verdict inventory differs from the frozen105/15/15 cases');
  const oldCounts = coverage.old_model_native_counts;
  if (!oldCounts || oldCounts.tp !== 114 || oldCounts.fn_ !== 173 || oldCounts.tp + oldCounts.fn_ !== EXPECTED_NATIVE_GOLD) fail('coverage native gold differs from the frozen287 positives');
  return { records, cases, counts, caseKeys, documentTexts };
}
function checkedReport({ report, sidecar, coverage, wrapperSha, nativeSha, coverageSha, expectedModel, expectedManifest }) {
  const { records, cases, caseKeys, documentTexts } = validateCoverage(coverage);
  if (report?.model_sha256 !== expectedModel || report?.cohort?.sha256 !== EXPECTED_COHORT
    || report?.cohort?.split !== 'validation' || report?.cohort?.test_splits_opened !== false
    || report?.cohort?.checked_diagnostics !== false || report?.cohort?.records?.length !== 54) fail('native report model/cohort differs from frozen screen');
  if (!Array.isArray(report.modes?.proposed_entities?.documents) || report.modes.proposed_entities.documents.length !== 54
    || !Array.isArray(report.modes.proposed_entities.loss_stages?.documents) || report.modes.proposed_entities.loss_stages.documents.length !== 54) fail('native report lacks complete54 document and loss-stage rows');
  if (sidecar?.version !== 1 || sidecar.kind !== 'proposed_entity_relation_tuples' || sidecar.documents?.length !== 54
    || sidecar.manifest?.model_sha256 !== expectedModel || sidecar.manifest?.evaluator_sha256 !== nativeSha
    || sidecar.manifest?.bundle_manifest_sha256 !== expectedManifest || sidecar.manifest?.cohort?.sha256 !== EXPECTED_COHORT
    || sidecar.manifest?.cohort?.split !== 'validation' || sidecar.manifest?.cohort?.record_rows !== 54) fail('native tuple sidecar provenance differs from frozen screen');
  const rowCounts = Array.from({ length: 54 }, () => ({ tp: 0, fp: 0, fn_: 0 }));
  const rowSets = [];
  let nativeTp = 0, nativeGold = 0, emittedTotal = 0, uniqueEmitted = 0, newUnjudged = 0, uncertainReviewed = 0;
  for (let index = 0; index < 54; index++) {
    const frozen = records[index], cohortRow = report.cohort.records[index], scoreRow = report.modes.proposed_entities.documents[index];
    const tuples = sidecar.documents[index], stage = report.modes.proposed_entities.loss_stages.documents[index];
    if (frozen.source !== cohortRow?.source || frozen.language !== cohortRow?.language || frozen.id !== cohortRow?.id
      || frozen.record_sha256 !== cohortRow?.record_sha256 || !equalIdentity(frozen, scoreRow)
      || !equalIdentity(frozen, tuples) || stage?.source !== frozen.source || stage?.language !== frozen.language || stage?.id !== frozen.id) fail(`ordered native54 identity differs at row ${index}`);
    if (!Array.isArray(tuples.tuples) || !Number.isSafeInteger(scoreRow.counts?.emitted_positive_slots)
      || tuples.tuples.length !== scoreRow.counts.emitted_positive_slots) fail(`native tuple count differs at row ${index}`);
    const nativeCounts = scoreRow.counts;
    if (!Number.isSafeInteger(nativeCounts.tp) || !Number.isSafeInteger(nativeCounts.fn_) || nativeCounts.tp < 0 || nativeCounts.fn_ < 0
      || stage.stages?.output !== nativeCounts.tp || stage.stages?.gold !== nativeCounts.tp + nativeCounts.fn_) fail(`native loss-stage counts differ at row ${index}`);
    nativeTp += nativeCounts.tp;
    nativeGold += nativeCounts.tp + nativeCounts.fn_;
    const tupleSet = new Set(), documentText = documentTexts.get(frozen.record_sha256);
    const documentBytes = documentText === undefined ? null : Buffer.from(documentText);
    for (const tuple of tuples.tuples) {
      if (!tuple || typeof tuple.predicate_id !== 'string') fail(`invalid native tuple at row ${index}`);
      const subject = documentBytes ? spanBounds(tuple.subject, documentBytes) : spanBoundsWithoutText(tuple.subject);
      const object = documentBytes ? spanBounds(tuple.object, documentBytes) : spanBoundsWithoutText(tuple.object);
      const key = assertionKey(frozen.record_sha256, subject, tuple.predicate_id, object);
      const added = !tupleSet.has(key);
      tupleSet.add(key);
      if (added && !caseKeys.has(key)) newUnjudged++;
    }
    emittedTotal += tuples.tuples.length;
    uniqueEmitted += tupleSet.size;
    rowSets.push(tupleSet);
  }
  if (nativeGold !== EXPECTED_NATIVE_GOLD || nativeTp < 0) fail('native gold total differs from frozen287 positives');
  if (report.evaluator_sha256 !== nativeSha) fail('native evaluator identity differs');
  for (const item of cases) {
    const bytes = Buffer.from(item.document_text, 'utf8');
    const key = assertionKey(item.record_sha256, spanBounds(item.subject_span_bytes, bytes), item.predicate_id,
      spanBounds(item.object_span_bytes, bytes));
    for (let index = 0; index < 54; index++) {
      if (records[index].record_sha256 !== item.record_sha256) continue;
      const emitted = rowSets[index].has(key);
      if (item.verdict === 'supported') {
        if (emitted) rowCounts[index].tp++;
        else rowCounts[index].fn_++;
      } else if (item.verdict === 'unsupported' && emitted) rowCounts[index].fp++;
      else if (item.verdict === 'uncertain' && emitted) uncertainReviewed++;
    }
  }
  const tp = rowCounts.reduce((sum, row) => sum + row.tp, 0);
  const fp = rowCounts.reduce((sum, row) => sum + row.fp, 0);
  const fn_ = rowCounts.reduce((sum, row) => sum + row.fn_, 0);
  const mode = {
    documents: report.modes.proposed_entities.documents.map((row, index) => ({
      ...records[index], counts: rowCounts[index], seconds: row.seconds,
    })),
    loss_stages: {
      documents: report.modes.proposed_entities.loss_stages.documents.map((stage, index) => ({
        ...records[index], stages: { gold: stage.stages.gold, native_tp: stage.stages.output },
      })),
    },
  };
  mode.checked_assertions = {
    tp, fp, fn_,
    emitted_total: emittedTotal,
    unique_emitted: uniqueEmitted,
    new_unjudged: newUnjudged,
    uncertain_reviewed: uncertainReviewed,
  };
  const { modes: _modes, ...metadata } = report;
  return { ...metadata, evaluator_sha256: wrapperSha, checked_assertion_scoring: {
    kind: 'frozen-reviewed-assertion-screen-v1', native_evaluator_sha256: nativeSha, coverage_sha256: coverageSha,
    cohort_sha256: EXPECTED_COHORT,
    unresolved_semantics: 'new_unjudged means outside the frozen reviewed set, not false or necessarily unknown to native annotations; uncertain_reviewed remains unscored',
  }, modes: { proposed_entities: mode } };
}
export function scoreCheckedAssertions(input) {
  return checkedReport(input);
}
function runNative(binary, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(binary, args, { stdio: 'inherit' });
    child.once('error', reject);
    child.once('close', (code, signal) => code === 0 ? resolve() : reject(new Error(`native evaluator failed${signal ? ` (${signal})` : ` with exit ${code}`}`)));
  });
}
export async function main(args = process.argv.slice(2)) {
  const { options, nativeArgs } = parseOptions([...args]);
  const binary = options['--native-evaluator'], coveragePath = options['--coverage'];
  const coverageBytes = await readFile(coveragePath);
  if (sha(coverageBytes) !== options['--coverage-sha256']) fail('coverage SHA256 differs from pin');
  const coverage = JSON.parse(coverageBytes);
  validateCoverage(coverage);
  if (await hashFile(binary) !== options['--native-evaluator-sha256']) fail('native evaluator SHA256 differs from pin');
  const bundle = nativeValue(nativeArgs, '--bundle'), output = nativeValue(nativeArgs, '--output');
  if (nativeValue(nativeArgs, '--documents') !== '54' || nativeValue(nativeArgs, '--modes') !== 'proposed'
    || nativeArgs.includes('--split') && nativeValue(nativeArgs, '--split') !== 'validation') fail('native evaluation must use validation proposed mode over54 documents');
  const checkedBundle = await verifiedProbeBundle(bundle, options['--bundle-manifest-sha256']);
  const manifest = JSON.parse(await readFile(join(bundle, 'manifest.json'), 'utf8'));
  const model = manifest.files.find(member => member.file === 'model.bpk');
  if (!model || model.sha256 !== options['--expected-model-sha256']) fail('bundle model SHA256 differs from pin');
  if (checkedBundle.manifest_sha256 !== options['--bundle-manifest-sha256']) fail('bundle manifest SHA256 differs from pin');
  const wrapperSha = await hashFile(fileURLToPath(import.meta.url));
  const rawReport = `${output}.native.json`;
  const rawSidecar = `${output}.native.proposed-tuples.json`;
  await Promise.all([rawReport, rawSidecar, output].map(requireAbsent));
  await runNative(binary, nativeArgs.map((value, index) => value === output && nativeArgs[index - 1] === '--output' ? rawReport : value));
  const [reportBytes, sidecarBytes] = await Promise.all([
    readFile(rawReport), readFile(rawSidecar),
  ]);
  if (await hashFile(coveragePath) !== options['--coverage-sha256']) fail('coverage changed during native evaluation');
  const result = scoreCheckedAssertions({ report: JSON.parse(reportBytes), sidecar: JSON.parse(sidecarBytes),
    coverage, wrapperSha, nativeSha: options['--native-evaluator-sha256'],
    coverageSha: options['--coverage-sha256'], expectedModel: options['--expected-model-sha256'],
    expectedManifest: options['--bundle-manifest-sha256'] });
  await writeFile(output, `${JSON.stringify(result, null, 2)}\n`, { flag: 'wx' });
}
if (import.meta.main) main().catch(error => { console.error(`eval-checked-assertions: ${error.message}`); process.exitCode = 1; });
