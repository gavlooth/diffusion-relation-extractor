#!/usr/bin/env bun
// CPU-only, split-blind missing-count pressure proxy for H068.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdir, open } from 'node:fs/promises';
import { dirname, relative, resolve } from 'node:path';

const SOURCE_SHA = '226982f6ee908615c67703727d391fec55248f8093ca87808f1cc97e1980412d';
const COHORT_FILE_SHA = '9674902a88fa0f0876e36bb100afbf1819011a3775e04706624420d7dff5a386';
const REPORT_COHORT_SHA = '3dc00905e67ceb5845998e0c52b79b621f524796eb27d3c8b250c81147ca2c1f';
const REPORT_SHA = '4ab80c1fc24707247a40e9eea5ee1d29e6b87651f246faf6e78c796cc5c2e775';
const MODEL_SHA = '3b8749a7a737171028f8bf5300d616a1c7c71901e99ed3a7670634d371c321a1';
const SUPPORT = 512;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const canonical = value => JSON.stringify(value);
const digest = value => sha(Buffer.from(canonical(value)));
const fail = message => { throw new Error(message); };

function readArgs(args) {
  const out = {};
  for (let i = 0; i < args.length; i += 2) {
    if (!args[i]?.startsWith('--') || !args[i + 1] || out[args[i].slice(2)] !== undefined) fail(`bad or repeated option ${args[i]}`);
    out[args[i].slice(2)] = args[i + 1];
  }
  return out;
}
async function json(path) { return JSON.parse(await Bun.file(path).text()); }
function lineRecords(bytes) {
  const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  const lines = text.split('\n');
  if (lines.at(-1) === '') lines.pop();
  return lines.map((line, index) => {
    if (!line) fail(`empty source line ${index + 1}`);
    return { line, value: JSON.parse(line) };
  });
}
function distinctRelations(record) {
  return new Set(record.relations.map(r => `${r.subject}\0${r.label}\0${r.object}`));
}
export function rawFactKey(row) {
  if (!Array.isArray(row.subject) || row.subject.length !== 2 || !Array.isArray(row.object) || row.object.length !== 2
    || !row.subject.every(Number.isSafeInteger) || !row.object.every(Number.isSafeInteger) || typeof row.predicate_id !== 'string'
    || row.subject[0] < 0 || row.subject[1] <= row.subject[0] || row.object[0] < 0 || row.object[1] <= row.object[0]) {
    fail('invalid archive raw-fact offsets or predicate');
  }
  return JSON.stringify([row.subject[0], row.subject[1], row.predicate_id, row.object[0], row.object[1]]);
}
export function assertRawFactCount(rows, expected, textByteLength = Infinity) {
  if (rows.some(row => row.subject?.[1] > textByteLength || row.object?.[1] > textByteLength)) fail('archive raw-fact offset exceeds source text bytes');
  const count = new Set(rows.map(rawFactKey)).size;
  if (!Number.isSafeInteger(expected) || count !== expected) fail(`archive raw-fact tuple count ${count} differs from distinct_raw_facts ${expected}`);
  return count;
}
export function assertRoster(docs) {
  const choosing = docs.filter(doc => doc.partition === 'choosing'), heldout = docs.filter(doc => doc.partition === 'report');
  if (choosing.length !== 20 || heldout.length !== 20) fail('frozen split is not 20 choosing / 20 report');
  if (new Set(docs.map(doc => doc.record_sha256)).size !== 40) fail('cohort contains duplicate or missing record hashes');
  const partitions = new Map();
  for (const doc of docs) {
    if (!doc.text_sha256) fail('cohort document lacks exact text hash');
    if (!partitions.has(doc.text_sha256)) partitions.set(doc.text_sha256, new Set());
    partitions.get(doc.text_sha256).add(doc.partition);
  }
  if ([...partitions.values()].some(value => value.size > 1)) fail('choosing/report text overlap');
  return { choosing, heldout };
}
export function assertPredictionCoverage(predictions, expectedRecordHashes = null) {
  if (predictions?.format !== 'h068-blind-pressure-predictions-1' || !Array.isArray(predictions.predictions)
    || predictions.predictions.length !== 20) fail('prediction roster must contain exactly 20 report documents');
  const documentHashes = [], keys = new Set();
  for (const doc of predictions.predictions) {
    if (typeof doc.record_sha256 !== 'string' || !doc.record_sha256 || !Array.isArray(doc.calls) || doc.calls.length !== 4) {
      fail('each predicted document must have a record hash and four calls');
    }
    documentHashes.push(doc.record_sha256);
    for (const call of doc.calls) {
      if (![1, 2, 3, 4].includes(call.step)) fail('prediction call step must be 1, 2, 3 or 4');
      const key = `${doc.record_sha256}:${call.step}`;
      if (keys.has(key)) fail(`duplicate prediction record-hash/step ${key}`);
      keys.add(key);
    }
    if (new Set(doc.calls.map(call => call.step)).size !== 4) fail(`prediction steps missing for ${doc.record_sha256}`);
  }
  if (new Set(documentHashes).size !== 20) fail('prediction documents contain duplicate record hashes');
  const sorted = documentHashes.sort();
  if (expectedRecordHashes && JSON.stringify(sorted) !== JSON.stringify([...expectedRecordHashes].sort())) {
    fail('prediction roster differs from the frozen report roster');
  }
  return sorted;
}
export function createPredictionManifest(predictions) {
  if (predictions.source_sha256 !== SOURCE_SHA || predictions.cohort_sha256 !== REPORT_COHORT_SHA
    || predictions.report_sha256 !== REPORT_SHA || predictions.model_sha256 !== MODEL_SHA) fail('prediction payload identity differs from registration');
  const reportHashes = assertPredictionCoverage(predictions);
  return {
    format: 'h068-blind-pressure-manifest-1',
    prediction_payload_sha256: digest(predictions),
    source_sha256: SOURCE_SHA,
    cohort_sha256: REPORT_COHORT_SHA,
    report_sha256: REPORT_SHA,
    model_sha256: MODEL_SHA,
    report_record_sha256: reportHashes,
    steps: [1, 2, 3, 4],
  };
}
export function verifyPinnedPrediction(predictions, manifest, externalDigest, expectedRecordHashes = null) {
  if (predictions.source_sha256 !== SOURCE_SHA || predictions.cohort_sha256 !== REPORT_COHORT_SHA
    || predictions.report_sha256 !== REPORT_SHA || predictions.model_sha256 !== MODEL_SHA) fail('prediction payload identity differs from registration');
  const coverage = assertPredictionCoverage(predictions, expectedRecordHashes);
  if (typeof externalDigest !== 'string' || !/^[a-f0-9]{64}$/.test(externalDigest)
    || manifest?.format !== 'h068-blind-pressure-manifest-1'
    || manifest.prediction_payload_sha256 !== externalDigest || digest(predictions) !== externalDigest) {
    fail('prediction payload does not match its externally pinned digest');
  }
  if (manifest.source_sha256 !== SOURCE_SHA || manifest.cohort_sha256 !== REPORT_COHORT_SHA
    || manifest.report_sha256 !== REPORT_SHA || manifest.model_sha256 !== MODEL_SHA
    || JSON.stringify(manifest.report_record_sha256) !== JSON.stringify(coverage)
    || JSON.stringify(manifest.steps) !== JSON.stringify([1, 2, 3, 4])) fail('prediction manifest identity or coverage mismatch');
  return externalDigest;
}
function assertCommittedManifest(path) {
  let root;
  try {
    root = execFileSync('git', ['rev-parse', '--show-toplevel'], { cwd: dirname(path), encoding: 'utf8' }).trim();
    const relativePath = relative(root, path);
    if (!relativePath || relativePath.startsWith('..')) fail('prediction manifest is outside its repository');
    execFileSync('git', ['-C', root, 'ls-files', '--error-unmatch', '--', relativePath], { stdio: 'ignore' });
    const status = execFileSync('git', ['-C', root, 'status', '--porcelain', '--', relativePath], { encoding: 'utf8' });
    if (status.trim()) fail('prediction manifest must be committed and unchanged before scoring');
  } catch (error) {
    if (error.message.includes('must be committed') || error.message.includes('outside its repository')) throw error;
    fail('prediction manifest must be tracked and committed before scoring');
  }
}
export async function writeExclusive(path, contents) {
  await mkdir(dirname(path), { recursive: true });
  const handle = await open(path, 'wx');
  try { await handle.writeFile(contents); }
  finally { await handle.close(); }
}
function buildData(report, cohort, sourceBytes, cohortBytes, reportBytes, scoreLabels = false) {
  if (sha(sourceBytes) !== SOURCE_SHA) fail('source SHA-256 differs from preregistered file');
  if (sha(cohortBytes) !== COHORT_FILE_SHA) fail('cohort file SHA-256 differs from pinned parent cohort');
  if (sha(reportBytes) !== REPORT_SHA) fail('archived report SHA-256 differs from registered report');
  if (report.model_sha256 !== MODEL_SHA || report.cohort?.sha256 !== REPORT_COHORT_SHA) fail('report model or cohort identity differs');
  const records = lineRecords(sourceBytes), sourceByLineHash = new Map();
  for (const item of records) sourceByLineHash.set(sha(Buffer.from(item.line)), item.value);
  const cohortByHash = new Map(cohort.records.map(row => [row.line_sha256, row]));
  if (cohortByHash.size !== 40 || sourceByLineHash.size !== records.length) fail('cohort/source identity cardinality is invalid');
  const docs = report.modes?.proposed_entities?.documents;
  if (!Array.isArray(docs) || docs.length !== 40) fail('archived report does not contain the frozen 40 documents');
  const out = [];
  for (const doc of docs) {
    const manifest = cohortByHash.get(doc.record_sha256), record = sourceByLineHash.get(doc.record_sha256);
    if (!manifest || !record || manifest.id !== doc.id || manifest.source !== doc.source || manifest.language !== doc.language
      || record.id !== doc.id || record.source !== doc.source || record.language !== doc.language) fail(`source/cohort/report identity mismatch for ${doc.id}`);
    const partition = manifest.partition;
    const rowsByStep = new Map();
    for (const row of doc.diffusion.rows) {
      if (row.step < 1 || row.step > 4 || row.record_sha256 !== doc.record_sha256) fail(`invalid call row for ${doc.id}`);
      if (!rowsByStep.has(row.step)) rowsByStep.set(row.step, []);
      rowsByStep.get(row.step).push(row);
    }
    const calls = doc.diffusion.steps.map(step => {
      if (![1, 2, 3, 4].includes(step.step)) fail(`missing or extra call snapshot for ${doc.id}`);
      const rows = rowsByStep.get(step.step) ?? [];
      const labelsAllowed = partition === 'choosing' || scoreLabels;
      const tuples = new Map(), right = new Set();
      for (const row of rows) {
        const key = rawFactKey(row);
        tuples.set(key, Math.max(tuples.get(key) ?? 0, row.fact_probability));
        if (labelsAllowed) for (const triple of row.judged_right ?? []) right.add(JSON.stringify(triple));
      }
      assertRawFactCount(rows, step.distinct_raw_facts, Buffer.byteLength(record.text, 'utf8'));
      const call = {
        step: step.step,
        features: {
          log_text_bytes: Math.log(Buffer.byteLength(record.text, 'utf8')),
          call_index: step.step,
          emitted_slots: step.emitted_slots,
          nonempty_mass: rows.reduce((sum, row) => sum + 1 - row.empty_probability, 0),
          distinct_raw_tuples: tuples.size,
          distinct_tuple_fact_mass: [...tuples.values()].reduce((sum, value) => sum + value, 0),
        },
      };
      if (labelsAllowed) Object.assign(call, { right: [...right].sort(), right_count: right.size });
      return call;
    });
    const gold = partition === 'choosing' ? distinctRelations(record).size : null;
    if (partition === 'choosing' && calls.some(call => call.right_count > gold)) fail(`right-triple count exceeds reference count for ${doc.id}`);
    out.push({ source: doc.source, language: doc.language, id: doc.id, record_sha256: doc.record_sha256,
      text_sha256: sha(Buffer.from(record.text, 'utf8')), partition, gold, calls });
  }
  const { choosing, heldout } = assertRoster(out);
  return { choosing, heldout, sourceByLineHash };
}
function logGamma(z) {
  const p = [676.5203681218851, -1259.1392167224028, 771.3234287776531, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z);
  let x = 0.9999999999998099, q = z - 1;
  for (let i = 0; i < p.length; i++) x += p[i] / (q + i + 1);
  const t = q + p.length - 0.5;
  return 0.9189385332046727 + (q + 0.5) * Math.log(t) - t + Math.log(x);
}
function solve(matrix, vector) {
  const n = vector.length, a = matrix.map((row, i) => [...row, vector[i]]);
  for (let k = 0; k < n; k++) {
    let pivot = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(a[i][k]) > Math.abs(a[pivot][k])) pivot = i;
    if (Math.abs(a[pivot][k]) < 1e-12) return Array(n).fill(0);
    [a[k], a[pivot]] = [a[pivot], a[k]];
    const d = a[k][k];
    for (let j = k; j <= n; j++) a[k][j] /= d;
    for (let i = 0; i < n; i++) if (i !== k) { const f = a[i][k]; for (let j = k; j <= n; j++) a[i][j] -= f * a[k][j]; }
  }
  return a.map(row => row[n]);
}
function trainNB(observations, arm) {
  const names = arm === 'occupancy'
    ? ['log_text_bytes', 'call_index', 'emitted_slots', 'nonempty_mass']
    : ['log_text_bytes', 'call_index', 'emitted_slots', 'nonempty_mass', 'distinct_raw_tuples', 'distinct_tuple_fact_mass'];
  const raw = observations.map(o => names.map(name => o.features[name]));
  const means = names.map((_, j) => raw.reduce((sum, x) => sum + x[j], 0) / raw.length);
  const scales = names.map((_, j) => Math.sqrt(raw.reduce((sum, x) => sum + (x[j] - means[j]) ** 2, 0) / raw.length) || 1);
  const x = raw.map(row => [1, ...row.map((v, j) => (v - means[j]) / scales[j])]);
  const y = observations.map(o => o.missing);
  function optimizeLogSize(logSize) {
    const size = Math.exp(logSize), beta = Array(x[0].length).fill(0);
    beta[0] = Math.log(y.reduce((a, b) => a + b, 0) / y.length + 0.1);
    let likelihood = -Infinity;
    const logLik = b => x.reduce((sum, row, i) => {
      const mu = Math.min(1e5, Math.max(1e-6, Math.exp(Math.max(-12, Math.min(12, row.reduce((s, v, j) => s + v * b[j], 0))))));
      return sum + logGamma(y[i] + size) - logGamma(size) - logGamma(y[i] + 1)
        + size * Math.log(size / (size + mu)) + y[i] * Math.log(mu / (size + mu));
    }, 0);
    for (let iteration = 0; iteration < 30; iteration++) {
      likelihood = logLik(beta);
      const gradient = Array(beta.length).fill(0), hessian = Array.from({ length: beta.length }, () => Array(beta.length).fill(0));
      for (let i = 0; i < x.length; i++) {
        const mu = Math.min(1e5, Math.max(1e-6, Math.exp(Math.max(-12, Math.min(12, x[i].reduce((s, v, j) => s + v * beta[j], 0))))));
        const residual = size * (y[i] - mu) / (size + mu), weight = size * mu * (size + y[i]) / ((size + mu) ** 2);
        for (let a = 0; a < beta.length; a++) { gradient[a] += x[i][a] * residual; for (let b = 0; b < beta.length; b++) hessian[a][b] += weight * x[i][a] * x[i][b]; }
      }
      for (let j = 1; j < beta.length; j++) { gradient[j] -= 1e-5 * beta[j]; hessian[j][j] += 1e-5; }
      const delta = solve(hessian, gradient);
      let step = 1, accepted = false;
      while (step > 1e-5) {
        const next = beta.map((v, j) => v + step * delta[j]);
        if (logLik(next) >= likelihood) { beta.splice(0, beta.length, ...next); accepted = true; break; }
        step /= 2;
      }
      if (!accepted || Math.max(...delta.map(Math.abs)) * step < 1e-7) break;
    }
    return { size, beta, means, scales, names, log_likelihood: logLik(beta) };
  }
  let best = null;
  for (let size = 0.1; size <= 1000; size *= 1.35) {
    const candidate = optimizeLogSize(Math.log(size));
    if (!best || candidate.log_likelihood > best.log_likelihood) best = candidate;
  }
  return best;
}
function distribution(model, features) {
  const row = [1, ...model.names.map((name, j) => (features[name] - model.means[j]) / model.scales[j])];
  const mu = Math.min(500, Math.max(1e-6, Math.exp(Math.max(-12, Math.min(12, row.reduce((sum, v, j) => sum + v * model.beta[j], 0))))));
  const r = model.size, p = r / (r + mu), q = Array(SUPPORT + 1);
  q[0] = Math.exp(r * Math.log(p));
  for (let k = 1; k <= SUPPORT; k++) q[k] = q[k - 1] * ((k - 1 + r) / k) * (1 - p);
  const norm = q.reduce((sum, v) => sum + v, 0);
  return q.map(v => v / norm);
}
export function fitPredictions(data) {
  const observations = data.choosing.flatMap(doc => doc.calls.map(call => {
    const missing = doc.gold - call.right_count;
    if (!Number.isSafeInteger(missing) || missing < 0) fail('invalid choosing missing-count target');
    return { features: call.features, missing };
  }));
  const models = { occupancy: trainNB(observations, 'occupancy'), content: trainNB(observations, 'content') };
  const predictions = data.heldout.map(doc => ({ source: doc.source, language: doc.language, id: doc.id,
    record_sha256: doc.record_sha256, calls: doc.calls.map(call => ({ step: call.step,
      snapshot_sha256: digest({ record_sha256: doc.record_sha256, step: call.step, features: call.features }),
      features: call.features,
      occupancy_q: distribution(models.occupancy, call.features), content_q: distribution(models.content, call.features),
    })) }));
  return { format: 'h068-blind-pressure-predictions-1', source_sha256: SOURCE_SHA, cohort_sha256: REPORT_COHORT_SHA,
    report_sha256: REPORT_SHA, model_sha256: MODEL_SHA, training_documents: 20, prediction_documents: predictions.length,
    support: SUPPORT, observations: observations.length, models, predictions };
}
export async function score(predictions, manifest, externalDigest, manifestSha, data, outDir, evaluatorSha) {
  const expectedHashes = data.heldout.map(doc => doc.record_sha256);
  const verifiedDigest = verifyPinnedPrediction(predictions, manifest, externalDigest, expectedHashes);
  const byHash = new Map(data.heldout.map(doc => [doc.record_sha256, doc]));
  for (const arm of ['occupancy', 'content']) {
    const stateCounts = { reference_zero_states: 0, positive_states: 0 };
    const documents = predictions.predictions.map(pred => {
      const targetDoc = byHash.get(pred.record_sha256);
      if (!targetDoc || pred.source !== targetDoc.source || pred.language !== targetDoc.language || pred.id !== targetDoc.id) {
        fail('prediction/document identity mismatch');
      }
      const callByStep = new Map(pred.calls.map(call => [call.step, call]));
      const metricTotals = { missing_count_rps: 0, none_missing_brier: 0 }, targetIds = [];
      for (const call of targetDoc.calls) {
        const p = callByStep.get(call.step);
        if (!p || p.snapshot_sha256 !== digest({ record_sha256: pred.record_sha256, step: p.step, features: call.features })
          || canonical(p.features) !== canonical(call.features)) fail('prediction snapshot identity mismatch');
        const gold = distinctRelations(data.sourceByLineHash.get(pred.record_sha256)).size;
        const missing = gold - call.right_count;
        if (missing < 0) fail('held-out judged-right facts exceed its reference count');
        if (missing === 0) stateCounts.reference_zero_states++;
        else stateCounts.positive_states++;
        const q = p[`${arm}_q`];
        if (!Array.isArray(q) || q.length !== SUPPORT + 1 || q.some(v => !Number.isFinite(v) || v < 0)) fail('invalid predictive distribution');
        let cdf = 0, rps = 0;
        for (let k = 0; k < SUPPORT; k++) { cdf += q[k]; rps += (cdf - (missing <= k ? 1 : 0)) ** 2; }
        metricTotals.missing_count_rps += rps / pred.calls.length;
        metricTotals.none_missing_brier += (q[0] - Number(missing === 0)) ** 2 / pred.calls.length;
        targetIds.push({ step: p.step, missing, right: call.right });
      }
      return { source: pred.source, language: pred.language, id: pred.id, record_sha256: pred.record_sha256,
        occurrence: 'step0', matching_sha256: digest(pred.calls.map(c => [c.step, c.snapshot_sha256])),
        gold_event_sha256: digest(targetIds), replicates: [{ pool: 0, fresh: 0, measurements: metricTotals }] };
    });
    const report = { format: 'dre-completion-diagnostic-1', completion_law: arm === 'occupancy' ? 'occupancy_only' : 'occupancy_plus_slot_content',
      version: 1, model_sha256: MODEL_SHA, evaluator_sha256: evaluatorSha,
      prediction_payload_sha256: verifiedDigest, prediction_manifest_sha256: manifestSha,
      cohort: { sha256: REPORT_COHORT_SHA, document_count: 20 }, completion_replicates: { pools: 1, fresh_scores: 1 },
      completion_summary: stateCounts, completion: { documents } };
    await Bun.write(resolve(outDir, `${arm}.json`), `${JSON.stringify(report, null, 2)}\n`);
  }
}

if (import.meta.main) {
  const [command, ...argv] = Bun.argv.slice(2), args = readArgs(argv);
  if (!['materialize', 'pin', 'score'].includes(command)) fail('usage: h068-pressure.mjs materialize|pin|score ...');
  if (command === 'pin') {
    if (!args.predictions || !args.manifest) fail('pin requires --predictions and --manifest');
    const predictions = await json(resolve(args.predictions));
    const manifest = createPredictionManifest(predictions), manifestPath = resolve(args.manifest);
    await writeExclusive(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
    console.log(`${manifestPath} ${manifest.prediction_payload_sha256}`);
  } else {
    if (!args.report || !args.cohort || !args.source || !args.output) fail('report, cohort, source and output paths are required');
    const reportPath = resolve(args.report), cohortPath = resolve(args.cohort), sourcePath = resolve(args.source);
    const [reportBytes, cohortBytes, sourceBytes] = await Promise.all([
      Bun.file(reportPath).bytes(), Bun.file(cohortPath).bytes(), Bun.file(sourcePath).bytes(),
    ]);
    const report = JSON.parse(new TextDecoder().decode(reportBytes)), cohort = JSON.parse(new TextDecoder().decode(cohortBytes));
    if (command === 'materialize') {
      const data = buildData(report, cohort, sourceBytes, cohortBytes, reportBytes);
      const predictions = fitPredictions(data), predictionPath = resolve(args.output);
      assertPredictionCoverage(predictions, data.heldout.map(doc => doc.record_sha256));
      await writeExclusive(predictionPath, `${JSON.stringify(predictions, null, 2)}\n`);
      console.log(`${predictionPath} ${digest(predictions)}`);
    } else {
      if (!args.manifest || !args['prediction-sha256'] || !args['output-dir']) {
        fail('score requires committed --manifest, external --prediction-sha256, and --output-dir');
      }
      const predictionPath = resolve(args.output), manifestPath = resolve(args.manifest);
      const [predictions, manifestBytes] = await Promise.all([json(predictionPath), Bun.file(manifestPath).bytes()]);
      assertCommittedManifest(manifestPath);
      const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
      const rosterData = buildData(report, cohort, sourceBytes, cohortBytes, reportBytes);
      const expected = verifyPinnedPrediction(predictions, manifest, args['prediction-sha256'],
        rosterData.heldout.map(doc => doc.record_sha256));
      const data = buildData(report, cohort, sourceBytes, cohortBytes, reportBytes, true);
      await mkdir(resolve(args['output-dir']), { recursive: true });
      await score(predictions, manifest, expected, sha(manifestBytes), data, args['output-dir'], sha(await Bun.file(import.meta.path).bytes()));
    }
  }
}
