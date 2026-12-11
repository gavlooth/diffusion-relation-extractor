import { createHash } from 'node:crypto';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

const hash = text => createHash('sha256').update(text).digest('hex');
const sum = values => values.reduce((total, value) => total + value, 0);
const mean = values => sum(values) / values.length;
const requiredSeconds = (value, label) => {
  if (!Number.isFinite(value) || value <= 0) throw new Error(`Missing timing for ${label}`);
  return value;
};

async function selectRows(path, first, last) {
  const lines = (await Bun.file(path).text()).split('\n');
  // The reader can reach a row that the trainer is still appending.
  lines.pop();
  return lines.flatMap(line => {
    const row = JSON.parse(line);
    return row.step >= first && row.step <= last ? [{ row, line }] : [];
  });
}

function f1([tp, fp, missed]) {
  const total = 2 * tp + fp + missed;
  return total ? 2 * tp / total : 1;
}

function inspectUpdate({ row, line }) {
  const { step, microbatches, profile_seconds: profile, seconds } = row;
  let complete = 0;
  let completeOwn = 0;
  const probes = [];
  for (const batch of microbatches) {
    if (batch.fully_labelled.length !== batch.documents || batch.own.length !== batch.documents
        || [...batch.fully_labelled, ...batch.own].some(flag => typeof flag !== 'boolean')) {
      throw new Error(`Missing occurrence flags at update ${step}`);
    }
    complete += batch.fully_labelled.filter(Boolean).length;
    completeOwn += batch.fully_labelled.filter((trusted, index) => trusted && batch.own[index]).length;
    const probe = batch.stop_probe ?? null;
    if (batch.stop_labelled !== Number(probe !== null)) throw new Error(`Bad stop counter at ${step}`);
    if (!probe) continue;
    if (!batch.fully_labelled[probe.row] || !batch.own[probe.row]) throw new Error(`Ineligible probe at ${step}`);
    for (const counts of [probe.finish_counts, probe.continued_counts]) {
      if (counts.length !== 3 || counts.some(value => !Number.isSafeInteger(value) || value < 0)) {
        throw new Error(`Bad terminal counts at ${step}`);
      }
    }
    const finishF1 = f1(probe.finish_counts);
    const continuedF1 = f1(probe.continued_counts);
    if (continuedF1 - finishF1 !== probe.advantage) throw new Error(`Signed F1 differs at ${step}`);
    const rollout = requiredSeconds(probe.seconds, `${step} finish and suffix`);
    const readout = requiredSeconds(profile.stop_readout, `${step} synchronized readout`);
    const own = requiredSeconds(profile.own_trajectory, `${step} synchronized whole own phase`);
    probes.push({ ...probe, finishF1, continuedF1, focused: rollout + readout,
      wholeOwnAndReadout: own + readout, fullUpdate: requiredSeconds(seconds, `${step} full update`) });
  }
  if (probes.length > 1 || sum(microbatches.map(batch => batch.documents)) !== row.documents) {
    throw new Error(`Logical update accounting differs at ${step}`);
  }
  return { step, complete, completeOwn, probes, seconds, oomRetries: row.oom_retries,
    peakAllocatedBytes: row.peak_memory_bytes, peakReservedBytes: row.peak_reserved_bytes, hash: hash(line) };
}

function probability({ complete, completeOwn }, rate) {
  return complete ? Math.min(1, complete * rate) * completeOwn / complete : 0;
}

function projection(rows, rate, charges) {
  const probs = rows.map(row => probability(row, rate));
  const average = mean(probs);
  return { ratePerOccurrence: rate, expectedAttempts: sum(probs), meanProbability: average,
    minProbability: Math.min(...probs), maxProbability: Math.max(...probs),
    attemptCountStandardDeviation: Math.sqrt(sum(probs.map(p => p * (1 - p)))),
    lotterySaturatesOnUpdates: rows.filter(row => row.complete * rate >= 1).length,
    secondsPerUpdate: Object.fromEntries(Object.entries(charges).map(([scope, charge]) => [scope, average * charge])) };
}

const [entryPath, metricsPath, validationPath, output] = Bun.argv.slice(2);
if (!output) throw new Error('Usage: bun h182-stop-probe-cost.mjs ENTRY METRICS VALIDATION OUTPUT');
const entry = await Bun.file(entryPath).json();
const raw = await selectRows(metricsPath, entry.calibration_steps[0], entry.descriptive_steps[1]);
const rows = raw.map(inspectUpdate);
for (const [index, row] of rows.entries()) {
  if (row.step !== entry.calibration_steps[0] + index) throw new Error(`Unexpected update order at ${row.step}`);
}
if (rows.at(-1)?.step !== entry.descriptive_steps[1]) throw new Error('Incomplete frozen metric window');
const calibration = rows.filter(row => row.step <= entry.calibration_steps[1]);
const descriptive = rows.filter(row => row.step >= entry.descriptive_steps[0]);
const probes = calibration.flatMap(row => row.probes);
if (probes.length !== 2) throw new Error('Expected the two registered probe updates');
const charges = Object.fromEntries(['focused', 'wholeOwnAndReadout', 'fullUpdate'].map(scope =>
  [scope, Math.max(...probes.map(probe => probe[scope]))]));
const allowance = entry.allowance_seconds;
const meanCompleteOwn = mean(calibration.map(row => row.completeOwn));
const legacyRate = allowance / (entry.legacy_inputs.complete_own_per_update * entry.legacy_inputs.cpu_probe_seconds);
const gpuRate = allowance / (meanCompleteOwn * charges.focused);
const summarize = cohort => ({ updates: cohort.length, meanCompleteOwn: mean(cohort.map(row => row.completeOwn)),
  observedLabels: sum(cohort.map(row => row.probes.length)), legacy: projection(cohort, legacyRate, charges),
  gpuBudget: projection(cohort, gpuRate, charges) });
const calibrationSummary = summarize(calibration);
if (calibrationSummary.gpuBudget.secondsPerUpdate.focused > allowance) {
  throw new Error('Calibration average exceeds the registered allowance');
}

const common = {
  evaluator_sha256: hash(await Bun.file(import.meta.path).text()),
  cohort: { sha256: hash(calibration.map(row => row.hash).join('\n')), document_count: calibration.length },
  semantics: { unit: 'logical training update', cost_reference: 'registered average allowance', charge: charges.focused },
};
function report(name, rate, candidate) {
  const documents = calibration.map(({ step, hash: record_sha256 }) =>
    ({ source: 'training-update', language: 'und', id: String(step), record_sha256 }));
  const stages = calibration.map((row, index) => ({ ...documents[index], stages: { gold: 1,
    expected_probe_probability: probability(row, rate),
    charge_against_allowance: candidate ? probability(row, rate) * charges.focused : allowance } }));
  return { ...common, model_sha256: hash(JSON.stringify({ policy: name, rate })), modes: { proposed_entities: {
    documents: documents.map(identity => ({ ...identity, counts: {} })), loss_stages: { documents: stages },
  } } };
}

const validation = await selectRows(validationPath, entry.calibration_steps[0], entry.descriptive_steps[1]);
const evidence = { allowance, charges, calibration: calibrationSummary, descriptive: summarize(descriptive), rows,
  validation: validation.map(({ row }) => row), sources: { metricsPath, validationPath,
    metricsSha256: hash(raw.map(({ line }) => `${line}\n`).join('')),
    validationSha256: hash(validation.map(({ line }) => `${line}\n`).join('')) } };
const files = { 'legacy.json': report('legacy', legacyRate, false),
  'gpu-budget.json': report('gpu-budget', gpuRate, true), 'evidence.json': evidence };
await mkdir(output, { recursive: false });
for (const [name, data] of Object.entries(files)) {
  await Bun.write(join(output, name), `${JSON.stringify(data, null, 2)}\n`);
}
for (const [name, selected] of [['metrics', raw], ['validation', validation]]) {
  await Bun.write(join(output, `frozen-${name}.jsonl`), selected.map(({ line }) => `${line}\n`).join(''));
}
console.log(JSON.stringify({ charges, calibration: calibrationSummary, descriptive: summarize(descriptive) }));
