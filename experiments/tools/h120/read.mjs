#!/usr/bin/env bun
// H120 readers. `probe`: tests[1]'s result; the only verdict is computed here, after probe.sh has finished.
// `report`: decision_rule's verdict from the validation windows (report.mjs).
// `first-frame`: where the before-window's re-measurement stands, as JSON (first-frame.sh reads it).
// Usage on dgx-christos: bun experiments/tools/h120/read.mjs probe RUN_DIR SNAPSHOT_STEP OUT
//                        bun experiments/tools/h120/read.mjs report RUN_DIR CONVERSION_STEP OUT
//                        bun experiments/tools/h120/read.mjs first-frame RUN_DIR CONVERSION_STEP OUT
import { createHash } from 'node:crypto';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const [action, runArgument, stepText, outArgument] = process.argv.slice(2);
if (!['probe', 'report', 'first-frame'].includes(action) || !runArgument || !stepText || !outArgument) {
  throw new Error('usage: read.mjs probe RUN_DIR SNAPSHOT_STEP OUT | read.mjs report|first-frame RUN_DIR CONVERSION_STEP OUT');
}
if (action !== 'probe') {
  const { report, firstFrame } = await import('./report.mjs');
  if (action === 'report') report(runArgument, Number(stepText), outArgument);
  else console.log(JSON.stringify(firstFrame(runArgument, Number(stepText), outArgument)));
  process.exit(0);
}
const run = resolve(runArgument); const step = Number(stepText); const out = resolve(outArgument);
if (!Number.isSafeInteger(step) || step <= 0) throw new Error('SNAPSHOT_STEP must be a positive integer');
const selectedStep = Number(readFileSync(join(out, 'snapshot-step.txt'), 'utf8').trim());
if (selectedStep !== step) throw new Error(`reader step ${step} differs from probe snapshot ${selectedStep}`);
const readJSON = path => JSON.parse(readFileSync(path, 'utf8'));
const lines = path => readFileSync(path, 'utf8').trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
const hash = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const settings = readJSON(join(run, 'run.json'));
const runOptions = readJSON(settings.options);
const runMetrics = lines(join(runOptions.output, 'metrics.jsonl'));
const changedMetrics = lines(join(out, 'changed', 'metrics.jsonl'));
const runDriver = lines(join(run, 'driver.jsonl'));
const provenance = readJSON(join(out, 'provenance.json'));
const conversion = readJSON(join(out, 'conversion.json'));
const statusPath = join(out, 'status.txt');
const statusText = readFileSync(statusPath, 'utf8');
const sourceManifest = join(run, 'snapshots', String(step), 'manifest.json');
const targetSteps = [step + 1, step + 2, step + 3];
const findStep = (rows, number) => {
  const matches = rows.filter(row => row.kind === 'step' && row.step === number);
  if (matches.length > 1) throw new Error(`duplicate metrics for update ${number}`);
  return matches[0] ?? null;
};
const saved = targetSteps.map(number => findStep(runMetrics, number));
const changed = targetSteps.map(number => findStep(changedMetrics, number));
const firstSaved = saved[0]; const firstChanged = changed[0];
// The trainer writes an update's sums under denoising.denoising_pass (denoising_report, rust/src/train/production_query.rs).
const denoise = row => row?.denoising?.denoising_pass;
// A value read for the verdict; null when the field is absent or not a finite number.
const numeric = (row, key) => {
  const value = denoise(row)?.[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
};
// A field the trainer wrote but not as a finite number (serde_json writes NaN and ±∞ as null):
// tests[1] calls that BROKEN, not a missing reading.
const nonFinite = (row, key) => {
  const sums = denoise(row);
  return sums !== undefined && sums !== null && key in sums && !(typeof sums[key] === 'number' && Number.isFinite(sums[key]));
};
const exactFields = ['documents', 'labelled_facts', 'own_documents', 'noise_time', 'pre_birth_slots', 'openings'];
const exactState = ['assigned_facts', 'empty_targets', 'repeat_excluded_slots', 'target_variables'];
const exactComparisons = (a, b, fields) => fields.map(field => ({ field, saved: numeric(a, field), changed: numeric(b, field), equal:
  numeric(a, field) !== null && numeric(a, field) === numeric(b, field) }));
const symmetricRelative = (a, b) => a === 0 && b === 0 ? 0 : Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b));
const sameData = exactComparisons(firstSaved, firstChanged, exactFields);
const countSaved = numeric(firstSaved, 'count_nll'); const countChanged = numeric(firstChanged, 'count_nll');
const forwardSaved = numeric(firstSaved, 'forward_hidden_nll'); const forwardChanged = numeric(firstChanged, 'forward_hidden_nll');
const relativeDifferences = {
  count_nll: countSaved === null || countChanged === null ? null : symmetricRelative(countSaved, countChanged),
  forward_hidden_nll: forwardSaved === null || forwardChanged === null ? null : symmetricRelative(forwardSaved, forwardChanged),
};
const relativeTolerance = 1e-4;
const v1 = saved[0] !== null && changed[0] !== null && sameData.every(item => item.equal)
  && Object.values(relativeDifferences).every(value => value !== null && value <= relativeTolerance);
const stateComparisons = exactComparisons(firstSaved, firstChanged, exactState);
const v4 = saved[0] !== null && changed[0] !== null && stateComparisons.every(item => item.equal);

const driverQueued = runDriver.filter(row => row.kind === 'piece_queued' && row.start === step).at(-1);
const driverDone = driverQueued && runDriver.filter(row => row.kind === 'piece_done' && row.start === step && row.target === driverQueued.target).at(-1);
const v3 = Boolean(driverQueued && driverDone && driverDone.code === 0 && driverDone.reached === driverQueued.target
  && driverDone.reached >= step + 3 && saved.every(Boolean));
const currentManifestSha = hash(sourceManifest);
const expectedCompletion = 'slot_born_forward_draw_placement_agreeing_slots_keep_their_fact_v2';
const expectedReport = 'slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_training_placement_cost_matched_beside_v2';
const convertedManifest = readJSON(join(out, '.converted-bundle-manifest.json'));
const conversionByteChecks = readJSON(join(out, '.conversion-byte-checks.json'));
// V2 rests on what probe.sh compared: the converted copy's members byte for byte with the
// snapshot's (each of the four, and no other), the snapshot manifest unchanged since it was pinned,
// the receipt naming that manifest, and the new identities in the receipt and the converted manifest.
const bytePinned = ['model.bpk', 'optimizer.bpk', 'optimizer_inventory.json', 'resume.json'];
const v2 = provenance.source_manifest_sha256 === currentManifestSha
  && conversion.report?.source_manifest_sha256 === currentManifestSha
  && conversion.report?.target?.completion_policy === expectedCompletion
  && conversion.report?.target?.report_policy === expectedReport
  && convertedManifest.ablation_switches?.completion_policy === expectedCompletion
  && convertedManifest.ablation_switches?.report_policy === expectedReport
  && JSON.stringify(conversionByteChecks.map(check => check.member)) === JSON.stringify(bytePinned)
  && conversionByteChecks.every(check => check.equal && check.source_sha256 === check.converted_sha256);

const finiteFields = row => ['loss', 'gradient_norm'].every(field => typeof row?.[field] === 'number' && Number.isFinite(row[field]));
const finishedChanged = changed.filter(Boolean);
const allFinishedFinite = finishedChanged.every(finiteFields);
// The sums the verdict reads, at the first update on both sides and at every finished update of the changed side.
const verdictSums = ['unit_remainder_nll', 'count_nll', 'forward_hidden_nll'];
const nonFiniteValues = [['saved', firstSaved, step + 1], ...changed.map((row, index) => ['changed', row, targetSteps[index]])]
  .flatMap(([side, row, number]) => row ? verdictSums.filter(field => nonFinite(row, field)).map(field => ({ side, step: number, field })) : []);
const unitSaved = numeric(firstSaved, 'unit_remainder_nll');
const unitChanged = numeric(firstChanged, 'unit_remainder_nll');
const maximumRelativeDifference = Math.max(...Object.values(relativeDifferences).filter(Number.isFinite));
const unitRelativeIncrease = unitSaved === null || unitChanged === null ? null :
  unitSaved === 0 ? (unitChanged > 0 ? Infinity : unitChanged === 0 ? 0 : -Infinity) : (unitChanged - unitSaved) / Math.abs(unitSaved);
const holdSeconds = Number(readFileSync(join(out, 'hold-seconds.txt'), 'utf8').trim());
const trainerExit = Number(readFileSync(join(out, 'trainer-exit.txt'), 'utf8').trim());
const timerEnded = trainerExit === 124;
const runFailed = ![0, 124].includes(trainerExit) || finishedChanged.length === 0 || !allFinishedFinite || nonFiniteValues.length > 0
  || !Number.isFinite(holdSeconds) || holdSeconds > 1200;
const validity = { V1: { pass: v1, exact_state: sameData, relative_differences: relativeDifferences, tolerance: relativeTolerance },
  V2: { pass: v2, source_manifest_sha256: currentManifestSha, conversion_byte_checks: conversionByteChecks,
    completion_policy: convertedManifest.ablation_switches?.completion_policy, report_policy: convertedManifest.ablation_switches?.report_policy },
  V3: { pass: v3, queued: driverQueued ?? null, completed: driverDone ?? null, saved_updates_present: saved.map(Boolean) },
  V4: { pass: v4, exact_targets: stateComparisons } };
const allValid = v1 && v2 && v3 && v4;
const marginPass = unitRelativeIncrease !== null && unitRelativeIncrease > maximumRelativeDifference;
const verdict = runFailed ? 'BROKEN' : !allValid ? 'NOT_MEASURED' : marginPass ? 'SHOWN' : 'NOT_SHOWN';
// Per update and side (tests[1] readings, D10): the sums, loss, gradient norm, seconds and memory.
const readings = targetSteps.map((number, index) => {
  const fields = ['assigned_facts', 'labelled_facts', 'assignment_coverage', 'target_variables', 'target_nll', 'unit_remainder_nll',
    'forward_hidden_nll', 'count_nll', 'empty_targets', 'repeat_excluded_slots'];
  const side = row => row ? { ...Object.fromEntries(fields.map(field => [field, numeric(row, field)])), loss: row.loss, gradient_norm: row.gradient_norm,
    seconds: row.seconds, memory: row.memory ?? null, cuda_memory: row.cuda_memory ?? null } : null;
  return { step: number, saved: side(saved[index]), changed: side(changed[index]) };
});
const result = { entry: 'H120-forward-draw-places-facts', tier: 3, snapshot_step: step, verdict,
  implementation_commit: provenance.implementation_commit, provenance_sha256: hash(join(out, 'provenance.json')),
  binary_sha256: provenance.prod_train_sha256, source_bundle_manifest_sha256: currentManifestSha,
  hold_seconds: holdSeconds, trainer_exit: trainerExit, timer_ended: timerEnded, validity,
  first_update: { saved_unit_remainder_nll: unitSaved, changed_unit_remainder_nll: unitChanged,
    changed_minus_saved: unitSaved === null || unitChanged === null ? null : unitChanged - unitSaved,
    relative_increase: Number.isFinite(unitRelativeIncrease) ? unitRelativeIncrease : null,
    maximum_relative_state_difference: maximumRelativeDifference, margin_pass: marginPass,
    exact_targets: stateComparisons },
  updates_with_finite_loss_and_gradient_norm_changed_side: finishedChanged.filter(finiteFields).length,
  updates_finished_changed_side: finishedChanged.length, all_finished_changed_updates_finite: allFinishedFinite,
  non_finite_values: nonFiniteValues,
  updates: readings,
  status: statusText.trim().split('\n') };
writeFileSync(join(out, 'result.json'), `${JSON.stringify(result, null, 2)}\n`, { flag: 'wx' });
appendFileSync(statusPath, `${new Date().toISOString()} reader verdict=${verdict}\n`);
console.log(JSON.stringify({ verdict, result: join(out, 'result.json'), validity }));
