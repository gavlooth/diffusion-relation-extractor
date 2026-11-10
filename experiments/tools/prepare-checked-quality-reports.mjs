#!/usr/bin/env bun
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { sha, identity, lines, inventory, samplingDesign, parseOptions, required } from './collect-validation-assertions.mjs';
const assert = (value, message) => { if (!value) throw Error(message); };
async function armEvidence(options, arm) {
  const reportPath = required(options, `--${arm}-report`), sidecarPath = required(options, `--${arm}-sidecar`);
  const samplePath = required(options, `--${arm}-sample`), verdictPath = required(options, `--${arm}-verdicts`);
  const manifestBytes = await readFile(`${samplePath}.manifest.json`), manifest = JSON.parse(manifestBytes);
  assert(path.isAbsolute(manifest.records_path ?? ''), 'sample lacks absolute frozen records path');
  const [reportBytes, sidecarBytes, sampleBytes, verdictBytes, recordBytes] = await Promise.all(
    [reportPath, sidecarPath, samplePath, verdictPath, manifest.records_path].map(file => readFile(file)));
  const report = JSON.parse(reportBytes), sidecar = JSON.parse(sidecarBytes);
  assert(manifest.format === 'checked-validation-audit-items-v1' && manifest.sample_sha256 === sha(sampleBytes)
    && manifest.report_sha256 === sha(reportBytes) && manifest.sidecar_sha256 === sha(sidecarBytes)
    && manifest.input_records_sha256 === sha(recordBytes) && manifest.cohort_sha256 === report.cohort.sha256
    && manifest.model_sha256 === report.model_sha256 && manifest.evaluator_sha256 === report.evaluator_sha256,
    `${arm}: frozen evidence hashes differ`);
  const rows = inventory(report, sidecar, lines(recordBytes));
  const { design, samples: expectedSamples } = samplingDesign(rows, manifest.cap, manifest.seed);
  const samples = lines(sampleBytes).map(JSON.parse), verdicts = lines(verdictBytes).map(JSON.parse);
  assert(isDeepStrictEqual(samples, expectedSamples) && isDeepStrictEqual(manifest.strata, design)
    && manifest.sampled_count === samples.length && manifest.candidate_count === design.reduce((sum, row) => sum + row.N_i, 0)
    && isDeepStrictEqual(manifest.cohort, report.cohort.records), `${arm}: frozen sampling rule or population differs`);
  const expected = new Map(samples.map(sample => [sample.candidate_id, sample])), votes = new Map();
  for (const vote of verdicts) {
    assert(expected.has(vote.candidate_id) && !votes.has(vote.candidate_id), `${arm}: extra or duplicate judgment`);
    assert(['supported', 'unsupported', 'uncertain'].includes(vote.verdict), `${arm}: invalid verdict`);
    const labels = [vote.relation_first?.label, vote.text_first?.label];
    assert(labels.every(label => ['true', 'false', 'uncertain'].includes(label)), `${arm}: incomplete order votes`);
    const category = labels.every(label => label === 'true') ? 'supported' : labels.every(label => label === 'false') ? 'unsupported' : 'uncertain';
    assert(vote.verdict === category, `${arm}: verdict disagrees with complete order votes`);
    votes.set(vote.candidate_id, vote);
  }
  assert(votes.size === samples.length, `${arm}: missing judgments invalidate the audit`);
  const sampleByRow = new Map();
  for (const sample of samples) {
    if (!sampleByRow.has(sample.document_row)) sampleByRow.set(sample.document_row, []);
    sampleByRow.get(sample.document_row).push(sample);
  }
  const estimates = [], documents = [], nativeStages = [];
  const totals = { supported: 0, false_conservative: 0, outputs: 0, sampled: samples.length };
  for (const row of rows) {
    const original = report.modes.proposed_entities.documents[row.document_row];
    const id = { source: row.source, language: row.language, id: row.id, record_sha256: row.record_sha256 };
    nativeStages.push({ ...id, stages: { gold: row.native_counts.tp + row.native_counts.fn_, native_tp: row.native_counts.tp } });
    if (!row.partial) { documents.push({ ...id, counts: row.native_counts }); continue; }
    const allocation = design[row.document_row], checked = sampleByRow.get(row.document_row) ?? [];
    const supported = checked.filter(sample => votes.get(sample.candidate_id).verdict === 'supported').length;
    const uncertain = checked.filter(sample => votes.get(sample.candidate_id).verdict === 'uncertain').length;
    const estimatedNew = allocation.n_i ? allocation.N_i * supported / allocation.n_i : 0;
    const tp = row.K_i + estimatedNew, fp = allocation.N_i - estimatedNew;
    assert(tp >= 0 && fp >= 0 && Math.abs(tp + fp - row.K_i - allocation.N_i) < 1e-7, 'invalid per-row weighted counts');
    // Source-positive recall is read from nativeStages, not these audited precision counts.
    documents.push({ ...id, counts: { tp, fp } });
    estimates.push({ ...id, ...allocation, sampled_supported: supported, sampled_uncertain: uncertain,
      sampled_unsupported: checked.length - supported - uncertain, estimated_supported: tp,
      estimated_false_conservative: fp, native_counts: original.counts });
    totals.supported += tp; totals.false_conservative += fp; totals.outputs += tp + fp;
  }
  const { modes: _modes, latency: _latency, ...metadata } = report;
  const rendered = { ...metadata, latency: { threads: report.latency?.threads, document_execution: report.latency?.document_execution },
    modes: { proposed_entities: { documents, loss_stages: { documents: nativeStages },
      checked_quality: { method: 'Ordered-row inverse-inclusion estimates over all non-positive partial-source assertions; exact source positives assumed true; complete uncertain votes contribute zero support.',
        human_accuracy_established: false, interval_conditions: 'Paired document bootstrap conditional on frozen sample estimates and model judgments; not audit-sampling or judge-accuracy uncertainty.',
        recall_counts: 'Only native_tp/gold loss-stage fields estimate source-positive recall; audited counts are precision estimates only.',
        ...totals, precision: totals.outputs ? totals.supported / totals.outputs : null, rows: estimates } } } };
  return { arm, source: report, rendered, hashes: { report: sha(reportBytes), sidecar: sha(sidecarBytes), sample: sha(sampleBytes),
    verdicts: sha(verdictBytes), records: sha(recordBytes), manifest: sha(manifestBytes) } };
}
export async function prepare(options) {
  const arms = await Promise.all(['control', 'treatment'].map(arm => armEvidence(options, arm)));
  assert(isDeepStrictEqual(arms[0].source.cohort, arms[1].source.cohort)
    && arms[0].source.evaluator_sha256 === arms[1].source.evaluator_sha256, 'arms differ in evaluator/cohort');
  assert(isDeepStrictEqual(arms[0].rendered.modes.proposed_entities.documents.map(identity), arms[1].rendered.modes.proposed_entities.documents.map(identity)), 'arms differ in ordered identity rows');
  const output = path.resolve(required(options, '--output-dir')); await mkdir(output, { recursive: true });
  const scoring = {
    method: 'ordered-row checked-assertion precision v1',
    report_preparer_sha256: sha(await readFile(new URL(import.meta.url))),
    assertion_sampler_sha256: sha(await readFile(new URL('./collect-validation-assertions.mjs', import.meta.url))),
    overrides: 'REDFM/SREDFM precision counts use the frozen per-row inclusion weights; exact source positives assumed true; only double-true votes add support. Complete uncertain votes add zero support. Other sources keep native counts; recall uses native_tp/gold.',
  };
  const provenance = { version: 1, kind: 'checked-negative-quality-report-preparation', scoring,
    cohort_sha256: arms[0].source.cohort.sha256, arms: {} };
  for (const arm of arms) {
    arm.rendered.checked_precision_scoring = scoring;
    const bytes = Buffer.from(`${JSON.stringify(arm.rendered, null, 2)}\n`), filename = path.join(output, `${arm.arm}-quality.json`);
    await writeFile(filename, bytes, { flag: 'wx' });
    provenance.arms[arm.arm] = { ...arm.hashes, prepared_report_sha256: sha(bytes), path: filename };
  }
  await writeFile(path.join(output, 'quality-provenance.json'), `${JSON.stringify(provenance, null, 2)}\n`, { flag: 'wx' });
  console.log(JSON.stringify(provenance)); return provenance;
}
if (import.meta.main) prepare(parseOptions(process.argv.slice(2))).catch(error => { console.error(error.message); process.exitCode = 1; });
