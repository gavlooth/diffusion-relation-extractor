#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { readFile, mkdir, writeFile, realpath, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { baselineTarget, recordHash } from './collect-training-assertions.mjs';
import { validateEntryFile } from './validate-entry.mjs';

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const assert = (value, message) => { if (!value) throw Error(message); };
function jsonl(bytes, label) {
  return bytes.toString('utf8').split(/\r?\n/).filter(Boolean).map((raw, index) => {
    try { return { value: JSON.parse(raw), raw, line: index + 1 }; }
    catch (error) { throw Error(`${label}:${index + 1}: ${error.message}`); }
  });
}
function endpoint(tuple, side, record) {
  const span = tuple[`${side}_span`];
  const bytes = Buffer.from(record.text);
  assert(span && Number.isSafeInteger(span.start_byte) && Number.isSafeInteger(span.end_byte)
    && span.start_byte >= 0 && span.start_byte < span.end_byte && span.end_byte <= bytes.length, 'invalid tuple source-byte span');
  const surface = new TextDecoder('utf8', { fatal: true }).decode(bytes.subarray(span.start_byte, span.end_byte));
  return { span, surface };
}
function candidateId(recordHash, subject, predicate, object) {
  return sha(Buffer.from(JSON.stringify({ record_sha256: recordHash,
    subject_span: [subject.start_byte, subject.end_byte], predicate_id: predicate,
    object_span: [object.start_byte, object.end_byte] })));
}

export async function prepare(args) {
  assert(args.length === 7, 'usage: bun prepare-checked-training-reports.mjs ENTRY SELECTION RECORDS TUPLES SAMPLE VERDICTS OUTPUT_DIR');
  const [entryPath, selectionPath, recordsPath, tuplesPath, samplePath, verdictPath, directory] = args.map(value => path.resolve(value));
  const { entry, commit } = await validateEntryFile(entryPath);
  assert(entry.id === 'H011-checked-training-negatives' && entry.review.status === 'approved', 'requires committed approved H011 availability registration');
  const inputs = await Promise.all([entryPath, selectionPath, recordsPath, tuplesPath, samplePath, verdictPath].map(file => readFile(file)));
  const [entryBytes, selectionBytes, recordBytes, tupleBytes, sampleBytes, verdictBytes] = inputs;
  const selection = JSON.parse(selectionBytes), tuples = JSON.parse(tupleBytes);
  const frozenSample = JSON.parse(await readFile(`${samplePath}.manifest.json`));
  const records = jsonl(recordBytes, recordsPath), samples = jsonl(sampleBytes, samplePath), verdicts = jsonl(verdictBytes, verdictPath);
  assert(selection.records_file_sha256 === sha(recordBytes) && tuples.input_records_sha256 === sha(recordBytes), 'input record bytes differ from frozen selection/outputs');
  assert(frozenSample.sample_sha256 === sha(sampleBytes), 'sample bytes differ from frozen sample manifest');
  assert(frozenSample.tuple_output_sha256 === sha(tupleBytes) && frozenSample.selection_identity === selection.selection_identity, 'sample output/selection binding differs');
  const fixedModel = entry.evidence.fixed_model.model_sha256;
  assert(tuples.model_sha256 === fixedModel && frozenSample.model_sha256 === fixedModel, 'unregistered source model');
  assert(records.length === selection.selected_records.length && records.length === tuples.records.length, 'input/output document inventories differ');
  const sampleById = new Map(), verdictById = new Map();
  for (const { value: sample } of samples) {
    assert(typeof sample.candidate_id === 'string' && !sampleById.has(sample.candidate_id), 'duplicate or invalid sample candidate');
    assert(sample.split === 'train', 'non-training sample');
    sampleById.set(sample.candidate_id, sample);
  }
  for (const { value: verdict } of verdicts) {
    assert(sampleById.has(verdict.candidate_id) && !verdictById.has(verdict.candidate_id), 'extra/duplicate judgment');
    assert(['supported', 'unsupported', 'uncertain'].includes(verdict.verdict), 'invalid judgment');
    if (verdict.verdict === 'unsupported') assert(verdict.relation_first?.label === 'false' && verdict.text_first?.label === 'false', 'negative requires two explicit false judgments');
    verdictById.set(verdict.candidate_id, verdict);
  }
  assert(verdictById.size === sampleById.size, 'missing judgments');
  const documents = [], additions = [], assertionProof = [], seenSample = new Set();
  let duplicateEmissions = 0;
  for (let index = 0; index < records.length; index++) {
    const { value: record, raw } = records[index], frozen = selection.selected_records[index], output = tuples.records[index];
    const digest = recordHash(raw);
    const identity = { source: record.source, language: record.language, id: record.id, record_sha256: digest };
    assert(record.split === 'train' && output.split === 'train', 'non-train record/output');
    for (const row of [frozen, output]) for (const key of ['source', 'language', 'id', 'record_sha256']) assert(row[key] === identity[key], 'ordered canonical document identity differs');
    const oldCounts = { tp: 0, fp: 0 }, newCounts = { tp: 0, fp: 0 };
    const negatives = [], unique = new Set();
    for (const tuple of output.tuples) {
      assert(typeof tuple.predicate_id === 'string' && tuple.predicate_id.startsWith(`${record.source}:`) && tuple.predicate_id !== 'NO_RELATION', 'invalid native predicate');
      const subject = endpoint(tuple, 'subject', record), object = endpoint(tuple, 'object', record);
      const id = candidateId(digest, subject.span, tuple.predicate_id, object.span);
      if (unique.has(id)) { duplicateEmissions++; continue; }
      unique.add(id);
      const baseline = baselineTarget(record, subject.span, object.span, tuple.predicate_id).value;
      if (baseline === true) { oldCounts.tp++; newCounts.tp++; }
      if (baseline === false) { oldCounts.fp++; newCounts.fp++; }
      const sample = sampleById.get(id);
      if (!sample) continue;
      seenSample.add(id);
      assert(sample.record_sha256 === digest && sample.document_id === record.id && sample.source === record.source && sample.language === record.language, 'sample document binding differs');
      assert(JSON.stringify(sample.subject_span_bytes) === JSON.stringify([subject.span.start_byte, subject.span.end_byte])
        && JSON.stringify(sample.object_span_bytes) === JSON.stringify([object.span.start_byte, object.span.end_byte])
        && sample.predicate_id === tuple.predicate_id && sample.subject_text === subject.surface && sample.object_text === object.surface
        && sample.document_text === record.text, 'sample tuple/text binding differs');
      assert(sample.baseline_fact_target.value === baseline, 'sample baseline truth differs from recomputation');
      const verdict = verdictById.get(id);
      const added = baseline === null && verdict.verdict === 'unsupported';
      if (added) {
        newCounts.fp++;
        negatives.push({ candidate_id: id, subject_span_bytes: sample.subject_span_bytes,
          predicate_id: tuple.predicate_id, object_span_bytes: sample.object_span_bytes,
          subject_text: subject.surface, object_text: object.surface });
      }
      assertionProof.push({ candidate_id: id, ...identity, baseline_fact_target: baseline,
        checked_verdict: verdict.verdict, added_negative: added });
    }
    assert(newCounts.tp === oldCounts.tp && newCounts.fp - oldCounts.fp === negatives.length, 'per-document accounting failed');
    documents.push({ identity, control: { ...identity, counts: oldCounts }, treatment: { ...identity, counts: newCounts } });
    additions.push({ ...identity, split: 'train', negative_assertions: negatives });
  }
  assert(seenSample.size === sampleById.size, 'sample contains an assertion absent from frozen model output');
  const scoringFile = fileURLToPath(import.meta.url), helperFile = fileURLToPath(new URL('./collect-training-assertions.mjs', import.meta.url));
  const evaluatorSha = sha(Buffer.from(JSON.stringify([sha(await readFile(scoringFile)), sha(await readFile(helperFile))])));
  const cohort = { name: 'H011-train-availability-v1', sha256: sha(Buffer.from(JSON.stringify(documents.map(row => row.identity)))),
    records: documents.map(row => row.identity), split: 'train', selection_identity: selection.selection_identity };
  const report = arm => ({ version: 1, model_sha256: fixedModel, evaluator_sha256: evaluatorSha, cohort,
    semantics: 'Unique exact emitted span/predicate assertions; current production partial-source FactTarget before and after independent explicit false ratings. Availability only, not native extraction quality.',
    output_inventory_sha256: sha(tupleBytes), modes: { proposed_entities: { documents: documents.map(row => row[arm]) } } });
  await mkdir(directory, { recursive: true });
  const names = ['train-known-annotations.json', 'train-known-plus-checked-false.json', 'checked-training-negatives.json', 'admission.json'];
  const inputPaths = new Set(await Promise.all(args.slice(0, 6).map(file => realpath(file))));
  for (const name of names) {
    const dest = path.join(directory, name);
    try { await stat(dest); throw Error(`refusing existing output ${dest}`); } catch (error) { if (error.code !== 'ENOENT') throw error; }
    assert(!inputPaths.has(dest), 'output aliases an input');
  }
  const control = JSON.stringify(report('control'), null, 2) + '\n', treatment = JSON.stringify(report('treatment'), null, 2) + '\n';
  const negativeData = { version: 1, kind: 'checked_training_negatives', source_model_sha256: fixedModel,
    input_records_sha256: sha(recordBytes), selection_sha256: sha(selectionBytes), verdicts_sha256: sha(verdictBytes), documents: additions };
  await writeFile(path.join(directory, names[0]), control, { flag: 'wx' });
  await writeFile(path.join(directory, names[1]), treatment, { flag: 'wx' });
  await writeFile(path.join(directory, names[2]), JSON.stringify(negativeData, null, 2) + '\n', { flag: 'wx' });
  const admission = { version: 1, entry_commit: commit, entry_sha256: sha(entryBytes), cohort, evaluator_sha256: evaluatorSha,
    records_sha256: sha(recordBytes), tuples_sha256: sha(tupleBytes), sample_sha256: sha(sampleBytes), verdicts_sha256: sha(verdictBytes),
    control_sha256: sha(control), treatment_sha256: sha(treatment), duplicate_emissions_deduplicated: duplicateEmissions,
    marginal_added_negatives: additions.reduce((sum, row) => sum + row.negative_assertions.length, 0), assertion_accounting: assertionProof };
  await writeFile(path.join(directory, names[3]), JSON.stringify(admission, null, 2) + '\n', { flag: 'wx' });
  console.log(JSON.stringify({ documents: documents.length, sampled_assertions: seenSample.size,
    added_negatives: admission.marginal_added_negatives, admission: path.join(directory, names[3]) }));
  return admission;
}
if (import.meta.main) prepare(process.argv.slice(2)).catch(error => { console.error(error.message); process.exitCode = 1; });
