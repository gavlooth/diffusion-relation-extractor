// H120 decision_rule reader: the verdict on the guess from the validation windows before and after
// the conversion step. It reads saved files only and writes OUT/report.json and OUT/report.txt.
//   bun experiments/tools/h120/read.mjs report RUN_DIR CONVERSION_STEP OUT
// Saved files read: RUN_DIR/run.json and its options file; RUN_DIR/validation/STEP/{summary.json,
// slot-*.log} (the NATIVE54_DOCUMENT_COST line and the terminal_slot lines of each document);
// RUN_DIR/snapshots/STEP/{manifest.json,config.json}; the validation records under the options'
// prepared_root (entity mentions); the trainer's metrics.jsonl (cost); and, for validations saved
// without the first slot's relation law, the re-measured call 1 of the entry's operations under
// OUT/first-frame/STEP/document-INDEX.log, with OUT/first-frame/STEP/repeat-INDEX.log the second
// run of one snapshot and document that measures the tolerance of that check and
// OUT/first-frame/STEP/conversion.json the snapshot and converted manifests it ran on.
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const ENTRY = 'H120-forward-draw-places-facts';
// Every value below is the entry's (readings.validation_window, readings.validation_validity,
// change.report); none is chosen here.
const OBJECTIVE_CHANGE_STEP = 8946;
const REGISTERED_BEFORE = [8958, 9006, 9054, 9102, 9150];
const DOCUMENTS = 12;
const LABELLED_FACTS = 95;
const MULTI_FACT_DOCUMENTS = 9;
const BOOTSTRAP = { samples: 2000, seed: 20261121 };
const KNOWN_POINT = { step: 9102, complete: 18 };
// Reading (2)'s known point in the entry's words: on the 46-fact document P131 was 0.249 at 9102
// against a label mix of 2 of 46 P131 and 13 of 46 P161. 0.249 is the law's P131 entry with the
// slot's EMPTY mass in it (revised: relation_reveal[0] of the fact on slot 0), compared at the three
// decimals the entry gives.
const KNOWN_LAW_POINT = { step: 9102, labelled_facts: 46, relation: 'P131', probability: '0.249', mix: { P131: 2, P161: 13 } };
// tests[1] V1's relative tolerance, the f32 tolerance of the objective's own CPU tests; the entry's
// operations use it as the floor of the re-measurement's tolerance.
const F32_TOLERANCE = 1e-4;
const MIGRATED = { completion_policy: 'slot_born_forward_draw_placement_agreeing_slots_keep_their_fact_v2',
  report_policy: 'slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_training_placement_cost_matched_beside_v2' };

const readJSON = path => JSON.parse(readFileSync(path, 'utf8'));
const sum = values => values.reduce((total, value) => total + value, 0);
const mean = values => values.length ? sum(values) / values.length : null;
const same = values => new Set(values.map(value => JSON.stringify(value))).size <= 1;
const relative = (a, b) => a === b ? 0 : Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b));

// One document's log: its NATIVE54_DOCUMENT_COST line and its terminal_slot lines.
function readLog(path) {
  const lines = readFileSync(path, 'utf8').split('\n');
  const cost = lines.find(row => row.startsWith('NATIVE54_DOCUMENT_COST '));
  if (!cost) return undefined;
  const top = JSON.parse(cost.slice('NATIVE54_DOCUMENT_COST '.length));
  const terminal = lines.filter(row => row.startsWith('{') && row.includes('"kind":"terminal_slot"')).map(row => JSON.parse(row));
  return { top, terminal, path };
}
// Each document's first measurement among a directory's logs, in the order of their numbers.
function logsOf(dir, pattern) {
  const byIndex = new Map();
  if (!existsSync(dir)) return byIndex;
  const number = name => Number(name.match(/\d+/)[0]);
  for (const name of readdirSync(dir).filter(name => pattern.test(name)).sort((a, b) => number(a) - number(b))) {
    const log = readLog(join(dir, name));
    for (const measurement of log?.top.measurements ?? []) {
      if (!byIndex.has(measurement.index)) byIndex.set(measurement.index, { ...log, measurement });
    }
  }
  return byIndex;
}

// scripts/joint_run.ts, the driver's document bootstrap (splitmix64 over the seed), at the entry's size and seed.
function bootstrap(n, statistic) {
  let state = BigInt(BOOTSTRAP.seed);
  const next = () => {
    state = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = state; z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn; z ^= z >> 31n;
    return Number(z % BigInt(n));
  };
  const values = [];
  for (let sample = 0; sample < BOOTSTRAP.samples; sample++) {
    const value = statistic(Array.from({ length: n }, next));
    if (value !== null && Number.isFinite(value)) values.push(value);
  }
  values.sort((a, b) => a - b);
  const at = q => values.length ? values[Math.min(values.length - 1, Math.floor(q * values.length))] : null;
  return { low: at(0.025), high: at(0.975), samples: values.length };
}

// −log P per scored fact from a call's sum; ∞ when a scored fact is impossible (serde writes −∞ as null).
const perFact = (logSum, facts) => facts === 0 ? null : logSum === null ? Infinity : -logSum / facts;
// Which binary wrote a gold call. The earlier one wrote no cost-matched field, on the call or on
// any target; the current one writes them on the call and on every target, null on a target the
// cost matching leaves without a slot. A call with them on some targets only is neither, and is
// not read. The form is decided per call over all its targets, never per target.
function costMatchedForm(call) {
  const onTargets = (call.targets ?? []).map(target => 'cost_matched' in target);
  if (call.cost_matched_assigned === undefined && !onTargets.some(Boolean)) return 'earlier';
  if (call.cost_matched_assigned !== undefined && onTargets.every(Boolean)) return 'current';
  return null;
}
// A gold call's three numbers. A log written before the conversion has no cost-matched fields:
// its re-matched number is the cost matching (readings.D9).
function goldNumbers(call) {
  if (!call) return null;
  const pair = (facts, logSum) => ({ facts, log_p_sum: logSum ?? null });
  const form = costMatchedForm(call);
  const costMatched = form === 'earlier'
    ? { ...pair(call.rematched_assigned, call.rematched_log_p_sum), source: 'rematched fields of a log saved under cost matching' }
    : form === 'current' ? { ...pair(call.cost_matched_assigned, call.cost_matched_log_p_sum), source: 'cost_matched fields' } : null;
  return { call: call.call, fixed: pair(call.fixed_assigned, call.fixed_log_p_sum),
    rematched: pair(call.rematched_assigned, call.rematched_log_p_sum), cost_matched: costMatched };
}
// The slot each target's cost matching gives it: the re-matched field in an earlier log, the
// cost-matched field in a current one (null there is a fact the cost matching left unplaced).
function costMatchedSlots(call) {
  const form = call && costMatchedForm(call);
  if (!form) return null;
  return call.targets.map(target => (form === 'earlier' ? target.rematched : target.cost_matched)?.slot ?? null);
}

// The run's settings and the two windows by the entry's letter: before = every full validation
// saved after 8946 and before the conversion step, after = the same number following it; a full
// validation at the conversion step itself is in neither.
function windows(run, conversionStep) {
  const settings = readJSON(join(run, 'run.json'));
  const options = readJSON(settings.options);
  const requested = settings.validation.documents;
  const pieceIndex = step => (step - settings.first_step) / settings.updates_per_piece;
  // scripts/joint_run.ts fullPiece: the steps whose validation takes the whole document set.
  const fullPiece = step => Number.isInteger(pieceIndex(step)) && pieceIndex(step) > 0 && pieceIndex(step) % settings.validation.full_every === 0;
  const validationDir = step => join(run, 'validation', String(step));
  const savedSummary = step => { try { return readJSON(join(validationDir(step), 'summary.json')); } catch { return null; } };
  const root = join(run, 'validation');
  const fullSteps = (existsSync(root) ? readdirSync(root) : []).filter(name => /^\d+$/.test(name)).map(Number)
    .filter(step => step > OBJECTIVE_CHANGE_STEP && fullPiece(step)).sort((a, b) => a - b);
  const saved = fullSteps.filter(step => savedSummary(step) !== null);
  const before = saved.filter(step => step < conversionStep);
  const atConversion = saved.filter(step => step === conversionStep);
  const following = saved.filter(step => step > conversionStep);
  return { settings, options, requested, validationDir, savedSummary, fullSteps, saved, before, atConversion, following, after: following.slice(0, before.length) };
}

const firstCall = log => log.measurement.gold_likelihood.calls[0];
// The tolerance of the re-measurement's check (the entry's operations): the larger of the largest
// relative difference between two runs of the new binary on one snapshot and document and the
// f32 tolerance tests[1] V1 uses; none without a measured repeat.
function repeatTolerance(firstFrameRoot) {
  const repeatDifferences = [];
  for (const name of existsSync(firstFrameRoot) ? readdirSync(firstFrameRoot).filter(name => /^\d+$/.test(name)) : []) {
    const [first, second] = [logsOf(join(firstFrameRoot, name), /^document-\d+\.log$/), logsOf(join(firstFrameRoot, name), /^repeat-\d+\.log$/)];
    for (const [index, repeat] of second) {
      const [a, b] = [first.get(index) && firstCall(first.get(index))?.cost_matched_log_p_sum, firstCall(repeat)?.cost_matched_log_p_sum];
      if (typeof a === 'number' && typeof b === 'number') repeatDifferences.push({ step: Number(name), index, relative_difference: relative(a, b) });
    }
  }
  const repeatDifference = repeatDifferences.length ? Math.max(...repeatDifferences.map(row => row.relative_difference)) : null;
  return { repeatDifferences, repeatDifference, tolerance: repeatDifference === null ? null : Math.max(repeatDifference, F32_TOLERANCE) };
}
// The record first-frame.sh writes when it converts a snapshot for the re-measurement:
// OUT/first-frame/STEP/conversion.json, with the sha256 of the snapshot's manifest it converted,
// of the converted manifest, and the max slots the processes were given.
const conversionOf = (firstFrameRoot, step) => {
  const path = join(firstFrameRoot, String(step), 'conversion.json');
  return existsSync(path) ? readJSON(path) : null;
};
// Every number of call 1 the old log also holds and that does not depend on where gold facts are
// placed, and whether the re-measurement ran on the bundle and settings the saved validation used.
function reproduce(old, again, tolerance, conversion) {
  const [a, b] = [firstCall(old), firstCall(again)];
  const exact = [['call', a.call, b.call], ['slots', a.slots, b.slots], ['revealed_fields', a.revealed_fields, b.revealed_fields],
    ['decoding_temperature', a.decoding_temperature, b.decoding_temperature],
    ['labelled_facts', old.measurement.gold_likelihood.labelled_facts, again.measurement.gold_likelihood.labelled_facts],
    ['first_call_judged_counts', old.measurement.steps[0].counts, again.measurement.steps[0].counts],
    ['first_call_drawn_facts', old.measurement.steps[0].drawn_facts, again.measurement.steps[0].drawn_facts],
    ['cost_matched_assigned', goldNumbers(a).cost_matched?.facts ?? null, goldNumbers(b).cost_matched?.facts ?? null]]
    .map(([field, x, y]) => ({ field, old: x, again: y, equal: x !== null && JSON.stringify(x) === JSON.stringify(y) }));
  const real = (field, x, y) => {
    const difference = x === null || y === null ? null : relative(x, y);
    return { field, old: x, again: y, relative_difference: difference, tolerance,
      equal: x === null && y === null ? true : difference !== null && tolerance !== null && difference <= tolerance };
  };
  const law = b.first_slot_relation_law ?? [];
  const reals = [real('cost_matched_log_p_sum', goldNumbers(a).cost_matched?.log_p_sum ?? null, goldNumbers(b).cost_matched?.log_p_sum ?? null),
    // relation_reveal[0] of the fact the old log put on slot 0 is one entry of the first slot's law (revised).
    ...(a.targets ?? []).filter(target => target.fixed?.slot === 0 && target.relation_reveal).map(target =>
      real(`first-slot law at relation ${target.entity_triple[2]} (the old log's relation_reveal[0].gold_probability of the fact on slot 0)`,
        target.relation_reveal[0].gold_probability, law[target.entity_triple[2]] ?? null))];
  // The bundle and settings: the snapshot manifest the saved validation read is the one the
  // conversion read, the converted manifest is the one the re-measurement read, and max slots agree.
  // The readout trajectories are the bundle config's, which the manifest's checksums pin.
  const bundle = [['snapshot manifest sha256 the saved validation used', old.top.manifest_sha256, conversion?.source_manifest_sha256],
    ['converted manifest sha256 the re-measurement used', conversion?.converted_manifest_sha256, again.top.manifest_sha256],
    ['max_slots', old.measurement.max_slots, again.measurement.max_slots]]
    .map(([field, expected, found]) => ({ field, expected: expected ?? null, found: found ?? null, equal: expected !== undefined && expected === found }));
  const differences = reals.map(row => row.relative_difference).filter(Number.isFinite);
  return { pass: exact.every(row => row.equal) && reals.every(row => row.equal), same_bundle: bundle.every(row => row.equal), exact, real: reals, bundle,
    largest_relative_difference: differences.length ? Math.max(...differences) : null };
}
const remeasurementFailure = check => !check.same_bundle
  ? `the re-measurement did not run on the bundle and settings the saved validation used (${check.bundle.filter(row => !row.equal).map(row => row.field).join(', ')})`
  : !check.pass ? 'the re-measured call 1 does not reproduce the saved one' : null;

// Where the before-window's re-measurement stands, for first-frame.sh and its closing check: per
// validation and document, whether the law is in the validation's own log, still to be measured,
// measured on another bundle or setting, reproduced or not reproduced; per validation the manifest
// sha256 and max slots its saved logs record, which the re-measurement must use.
export function firstFrame(runArgument, conversionStep, outArgument) {
  const run = resolve(runArgument); const root = join(resolve(outArgument), 'first-frame');
  const { requested, validationDir, before } = windows(run, conversionStep);
  const { tolerance, repeatDifference, repeatDifferences } = repeatTolerance(root);
  const documents = []; const validations = [];
  for (const step of before) {
    const [saved, again] = [logsOf(validationDir(step), /^slot-\d+\.log$/), logsOf(join(root, String(step)), /^document-\d+\.log$/)];
    const conversion = conversionOf(root, step);
    validations.push({ step, manifest_sha256: [...new Set([...saved.values()].map(log => log.top.manifest_sha256))],
      max_slots: [...new Set([...saved.values()].map(log => log.measurement.max_slots))] });
    for (const index of requested) {
      const [old, fresh] = [saved.get(index), again.get(index)];
      const check = old && firstCall(old) && fresh && firstCall(fresh) ? reproduce(old, fresh, tolerance, conversion) : null;
      const state = !old || !firstCall(old) ? 'no saved validation log' : 'first_slot_relation_law' in firstCall(old) ? 'saved in the validation log'
        : !check ? 'pending' : !check.same_bundle ? 'another bundle or setting' : !firstCall(fresh).first_slot_relation_law?.length ? 'written without the law'
        : check.pass ? 'reproduced' : 'not reproduced';
      documents.push({ step, index, state, ...(check ? { relative_difference: check.largest_relative_difference, reproduction: check } : {}) });
    }
  }
  const observed = documents.map(row => row.relative_difference).filter(Number.isFinite);
  return { conversion_step: conversionStep, before, repeat_difference: repeatDifference, f32_tolerance: F32_TOLERANCE, tolerance,
    largest_difference_between_saved_and_remeasured: observed.length ? Math.max(...observed) : null, repeat_pairs: repeatDifferences, validations, documents };
}

export function report(runArgument, conversionStep, outArgument) {
  const run = resolve(runArgument); const out = resolve(outArgument);
  if (!Number.isSafeInteger(conversionStep) || conversionStep <= OBJECTIVE_CHANGE_STEP) {
    throw new Error(`CONVERSION_STEP must be a step after ${OBJECTIVE_CHANGE_STEP}`);
  }
  const { settings, options, requested, validationDir, savedSummary, fullSteps, saved, before, atConversion, following, after } = windows(run, conversionStep);
  const windowSteps = [...before, ...after];
  const reasons = [];
  const fail = (check, detail) => reasons.push({ check, detail });

  // Entity mentions of a validation record (prepared_root/SOURCE/LANGUAGE/validation.jsonl).
  const recordFiles = new Map();
  const record = ({ source, language, id }) => {
    const path = join(options.prepared_root, source, language, 'validation.jsonl');
    if (!recordFiles.has(path)) recordFiles.set(path, readFileSync(path, 'utf8').split('\n'));
    const needle = JSON.stringify(id);
    const uniqueLines = [...new Set(recordFiles.get(path).filter(line => line.includes(needle)))];
    const found = uniqueLines.map(line => JSON.parse(line)).filter(row => row.id === id);
    if (found.length !== 1) throw new Error(`${path} holds ${found.length} distinct records with id ${id}`);
    return found[0];
  };
  const snapshot = step => {
    const dir = join(run, 'snapshots', String(step));
    try { return { manifest: readJSON(join(dir, 'manifest.json')), config: readJSON(join(dir, 'config.json')) }; } catch { return null; }
  };

  // The re-measured call 1 of a validation saved without the first slot's law (the entry's operations).
  const firstFrameRoot = join(out, 'first-frame');
  const remeasured = new Map();
  const { tolerance, repeatDifference, repeatDifferences } = repeatTolerance(firstFrameRoot);
  const reproduction = (step, old, again) => reproduce(old, again, tolerance, conversionOf(firstFrameRoot, step));

  // One document of one validation.
  const readDocument = (step, index, log, shot) => {
    const m = log.measurement; const gold = m.gold_likelihood; const notes = [];
    const targets = gold.calls[0]?.targets ?? [];
    const triples = targets.map(target => target.entity_triple);
    const labels = shot?.config.ontology.labels ?? null;
    const noRelationConfig = labels ? labels.indexOf(shot.config.ontology.no_relation) : null;
    const name = label => labels?.[label] ?? String(label);
    // (1), (3): the terminal non-EMPTY draws of all trajectories against the labelled facts.
    let terminal = null;
    if (!log.terminal.length) notes.push('no terminal_slot line');
    else if (noRelationConfig === null || noRelationConfig < 0) notes.push('no snapshot config names the EMPTY label');
    else {
      const mentions = record(log.top.cohort.records[index]).entities.map(entity => entity.mentions.map(span => `${span.start}-${span.end}`));
      const slots = new Map(log.terminal.map(line => [`${line.row}/${line.trajectory}/${line.slot}`, line.draw]));
      const draws = [...slots.values()].filter(draw => draw.relation !== noRelationConfig)
        .map(draw => ({ relation: draw.relation, subject: draw.subject.join('-'), object: draw.object.join('-') }));
      const complete = triples.filter(([subject, object, label]) => draws.some(draw => draw.relation === label
        && mentions[subject].includes(draw.subject) && mentions[object].includes(draw.object))).length;
      terminal = { draws: draws.length, distinct_tuples: new Set(draws.map(draw => `${draw.relation}|${draw.subject}|${draw.object}`)).size,
        labelled_facts_complete: complete, trajectories: new Set(log.terminal.map(line => line.trajectory)).size };
    }
    // (2): the first slot's relation law on the first frame at temperature 1, EMPTY removed and
    // the rest renormalised, against the label mix. Only the saved whole law is read. A log the
    // earlier binary wrote has no law field: call 1 is read from its re-measurement, which must
    // reproduce the saved call 1 on the saved validation's bundle; otherwise the document is not
    // read (operations), whatever its number of facts.
    const mix = new Map(); const mixCounts = {};
    for (const [, , label] of triples) { mix.set(label, (mix.get(label) ?? 0) + 1 / triples.length); mixCounts[name(label)] = (mixCounts[name(label)] ?? 0) + 1; }
    let lawLog = log; let reproduced = null; let lawNotRead = null;
    if (!firstCall(log)) lawNotRead = 'the validation log holds no gold call 1';
    else if (!('first_slot_relation_law' in firstCall(log))) {
      if (!remeasured.has(step)) remeasured.set(step, logsOf(join(firstFrameRoot, String(step)), /^document-\d+\.log$/));
      const again = remeasured.get(step).get(index);
      if (!again || !firstCall(again)) lawNotRead = 'first_slot_relation_law not saved and call 1 not re-measured';
      else {
        reproduced = reproduction(step, log, again);
        lawNotRead = remeasurementFailure(reproduced);
        lawLog = again;
      }
    }
    if (lawNotRead) { lawLog = null; notes.push(lawNotRead); }
    let firstSlot = null;
    const call = lawLog && firstCall(lawLog);
    if (call && call.call === 1 && call.first_slot_relation_law?.length && triples.length) {
      const law = call.first_slot_relation_law; const empty = call.no_relation_label;
      const held = sum(law.filter((_, label) => label !== empty));
      if (noRelationConfig !== null && noRelationConfig !== empty) notes.push('the saved EMPTY label differs from the snapshot config');
      else if (!(held > 0)) notes.push('the first slot holds no fact mass');
      else firstSlot = { empty_mass: law[empty], distance_to_label_mix: sum(law.map((p, label) => label === empty ? 0 : Math.abs(p / held - (mix.get(label) ?? 0)))) / 2,
        most_likely_relation: name(law.reduce((best, p, label) => label !== empty && (best === -1 || p > law[best]) ? label : best, -1)),
        law, source: lawLog === log ? 'validation log' : 'first-frame re-measurement' };
    } else if (call) notes.push(call.call !== 1 ? 'the saved law is not on call 1' : 'call 1 holds no first-slot law (no slot or no labelled fact)');
    // A gold call whose cost-matched fields are on some targets only is not read.
    const mixedForm = [...gold.calls, ...(gold.settled_calls ?? [])].filter(c => costMatchedForm(c) === null).map(c => c.call);
    if (mixedForm.length) notes.push(`cost-matched fields on some targets only at calls ${mixedForm.join(', ')}`);
    // (5): the relation of the fact the cost matching puts on the first slot of the first frame.
    const firstSlots = costMatchedSlots(gold.calls[0]);
    const onFirstSlot = firstSlots && targets.find((_, fact) => firstSlots[fact] === 0);
    const side = (outputStep, call) => outputStep && { call: outputStep.step, right: outputStep.counts[0], wrong: outputStep.counts[1],
      missed: outputStep.counts[2], emitted: outputStep.emitted_slots, drawn_facts: outputStep.drawn_facts, gold: goldNumbers(call) };
    const settled = gold.settled_calls ?? [];
    return { index, id: m.id, record_sha256: m.record_sha256, labelled_facts: gold.labelled_facts, label_mix_counts: mixCounts, max_slots: m.max_slots, max_calls: m.max_calls,
      calls: m.calls, seconds: m.seconds_including_gold_diagnostics,
      temperatures: [...new Set([...gold.calls.map(c => c.decoding_temperature), ...log.terminal.map(line => line.temperature)])],
      first: side(m.steps[0], gold.calls[0]), last: side(m.steps[m.steps.length - 1], gold.calls[gold.calls.length - 1]),
      growth_free_pair: settled.length ? { first: goldNumbers(settled[0]), last: goldNumbers(settled[settled.length - 1]) } : null,
      terminal, first_slot: firstSlot, first_slot_law_not_read: lawNotRead, first_slot_reproduction: reproduced, cost_matched_form_error: mixedForm.length > 0,
      cost_matched_first_slot_relation: onFirstSlot ? name(onFirstSlot.entity_triple[2]) : null, notes };
  };

  const validations = new Map();
  for (const step of [...windowSteps, ...atConversion]) {
    const summary = savedSummary(step); const shot = snapshot(step); const logs = logsOf(validationDir(step), /^slot-\d+\.log$/);
    const documents = requested.filter(index => logs.has(index)).map(index => readDocument(step, index, logs.get(index), shot));
    validations.set(step, { step, complete: summary.complete === true && documents.length === requested.length, summary, shot, documents,
      cohort: [...new Set([...logs.values()].map(log => log.top.cohort.sha256))], seconds: summary.seconds, calls: summary.calls });
  }
  const window = steps => steps.map(step => validations.get(step));
  const used = window(windowSteps);

  // Windows (decision_rule: NOT_MEASURED when a window is incomplete).
  const missingRegistered = REGISTERED_BEFORE.filter(step => step < conversionStep && !before.includes(step));
  if (missingRegistered.length) fail('window', `before-window lacks the registered validations ${missingRegistered.join(', ')}`);
  if (!before.length) fail('window', 'no full validation is saved before the conversion step');
  if (after.length < before.length) fail('window', `after-window holds ${after.length} of ${before.length} full validations`);
  for (const v of used) if (!v.complete) fail('window', `validation ${v.step} is incomplete`);

  // Validity (readings.validation_validity), over the window's validations.
  const complete = used.filter(v => v.complete);
  const identity = v => v.shot && { format: v.shot.manifest.format, phase: v.shot.manifest.phase, relation_prior: v.shot.manifest.relation_prior,
    ablation_switches: Object.fromEntries(Object.entries(v.shot.manifest.ablation_switches).filter(([key]) => !(key in MIGRATED)).sort()) };
  const withoutSnapshot = used.filter(v => !v.shot).map(v => v.step);
  if (withoutSnapshot.length) fail('identities', `no snapshot manifest and config kept for ${withoutSnapshot.join(', ')}`);
  const identities = used.filter(v => v.shot).map(identity);
  if (!same(identities)) {
    const keys = new Set(identities.flatMap(a => Object.keys(a.ablation_switches).filter(key => a.ablation_switches[key] !== identities[0].ablation_switches[key])));
    fail('identities', `a bundle identity other than the migrated ones changes: ${[...keys].join(', ') || 'format, phase or relation prior'}`);
  }
  for (const v of window(after)) for (const [key, value] of Object.entries(MIGRATED)) {
    if (v.shot && v.shot.manifest.ablation_switches[key] !== value) fail('identities', `validation ${v.step} does not carry the converted ${key}`);
  }
  const setting = (name, values) => { if (!same(values)) fail('decoding settings', `${name} changes: ${[...new Set(values.map(value => JSON.stringify(value)))].join(' / ')}`); };
  const documentsOf = v => v.documents;
  setting('decoding temperature', used.flatMap(v => [...documentsOf(v).flatMap(d => d.temperatures), ...(v.shot ? [v.shot.config.guidance.decoding_temperature] : [])]
    .map(value => Number(value.toFixed(6)))));
  // The trajectories a document ran are the bundle's setting; a trajectory that opens no slot leaves no terminal line.
  setting('readout trajectories', used.flatMap(v => v.shot ? [v.shot.config.guidance.readout_trajectories] : []));
  setting('dependence threshold', used.flatMap(v => v.shot ? [v.shot.config.guidance.dependence_threshold] : []));
  setting('max slots', used.flatMap(v => documentsOf(v).map(d => d.max_slots)));
  setting('max calls', used.flatMap(v => documentsOf(v).map(d => d.max_calls)));
  setting('documents', complete.map(v => documentsOf(v).map(d => [d.index, d.id, d.record_sha256, d.labelled_facts])));
  setting('cohort', used.flatMap(v => v.cohort));
  const reference = complete[0]?.documents ?? [];
  const multiFact = reference.filter(d => d.labelled_facts > 1).map(d => d.index);
  const labelled = sum(reference.map(d => d.labelled_facts));
  if (complete.length && (reference.length !== DOCUMENTS || labelled !== LABELLED_FACTS || multiFact.length !== MULTI_FACT_DOCUMENTS)) {
    fail('documents', `${reference.length} documents, ${labelled} labelled facts, ${multiFact.length} multi-fact documents; the entry names ${DOCUMENTS}, ${LABELLED_FACTS} and ${MULTI_FACT_DOCUMENTS}`);
  }
  // Readings every window validation must hold. Every document's first-slot law must be read, the
  // single-fact ones included: a before-window document whose re-measurement is missing, used
  // another bundle or does not reproduce leaves its window incomplete (operations).
  for (const v of complete) for (const d of v.documents) {
    if (!d.terminal) fail('terminal draws', `validation ${v.step} document ${d.index}: ${d.notes.join('; ')}`);
    if (d.first_slot_law_not_read) fail('first-slot relation law', `validation ${v.step} document ${d.index}: ${d.first_slot_law_not_read}`);
    else if (multiFact.includes(d.index) && !d.first_slot) fail('first-slot relation law', `validation ${v.step} document ${d.index}: ${d.notes.join('; ')}`);
    if (d.cost_matched_form_error) fail('cost-matched fields', `validation ${v.step} document ${d.index}: ${d.notes.join('; ')}`);
  }
  const completeAt = v => v.documents.every(d => d.terminal) ? sum(v.documents.map(d => d.terminal.labelled_facts_complete)) : null;
  // The entry's own points. Reading (1): 18 of 95 at 9102. A reader that does not find it reads another quantity.
  const known = validations.get(KNOWN_POINT.step);
  if (before.includes(KNOWN_POINT.step) && known.complete && completeAt(known) !== null && completeAt(known) !== KNOWN_POINT.complete) {
    fail('known point', `labelled facts complete among terminal draws at ${KNOWN_POINT.step}: ${completeAt(known)}, the entry records ${KNOWN_POINT.complete}`);
  }
  // Reading (2): the first slot's law on the 46-fact document at 9102, with that document's label mix.
  let knownLaw = null;
  const lawAt = validations.get(KNOWN_LAW_POINT.step);
  if (before.includes(KNOWN_LAW_POINT.step) && lawAt.complete) {
    const candidates = lawAt.documents.filter(d => d.labelled_facts === KNOWN_LAW_POINT.labelled_facts);
    const d = candidates.length === 1 ? candidates[0] : null;
    const resolveLabel = (labels, wanted) => {
      if (!labels) return -1;
      const exact = labels.indexOf(wanted);
      if (exact >= 0) return exact;
      return labels.indexOf(`wikidata:${wanted}`);
    };
    const labels = lawAt.shot?.config.ontology.labels ?? null;
    const relation = resolveLabel(labels, KNOWN_LAW_POINT.relation);
    const probability = d?.first_slot && relation >= 0 ? d.first_slot.law[relation] ?? null : null;
    const mixCounts = d ? Object.fromEntries(Object.keys(KNOWN_LAW_POINT.mix).map(label => {
      const idx = resolveLabel(labels, label);
      const key = idx >= 0 ? labels[idx] : label;
      return [label, d.label_mix_counts[key] ?? 0];
    })) : null;
    knownLaw = { step: KNOWN_LAW_POINT.step, document: d?.index ?? null, relation: KNOWN_LAW_POINT.relation, probability,
      entry_probability: KNOWN_LAW_POINT.probability, label_mix_counts: mixCounts, entry_label_mix_counts: KNOWN_LAW_POINT.mix };
    const decimals = KNOWN_LAW_POINT.probability.split('.')[1].length;
    if (!d) fail('known point', `${candidates.length} documents with ${KNOWN_LAW_POINT.labelled_facts} labelled facts at ${KNOWN_LAW_POINT.step}, the entry names one`);
    else if (d.first_slot && (probability === null || probability.toFixed(decimals) !== KNOWN_LAW_POINT.probability
      || JSON.stringify(mixCounts) !== JSON.stringify(KNOWN_LAW_POINT.mix))) {
      fail('known point', `first slot's law on the ${KNOWN_LAW_POINT.labelled_facts}-fact document at ${KNOWN_LAW_POINT.step}: ${KNOWN_LAW_POINT.relation} `
        + `${probability === null ? 'not in the law' : probability.toFixed(decimals)} with label mix ${JSON.stringify(mixCounts)}; the entry records `
        + `${KNOWN_LAW_POINT.probability} with ${JSON.stringify(KNOWN_LAW_POINT.mix)}`);
    }
  }

  // Per document each reading is averaged over its window's validations, then paired after minus before.
  const measured = reasons.length === 0;
  const windowMean = (steps, index, value) => mean(window(steps).map(v => value(v.documents.find(d => d.index === index))).filter(x => x !== null && Number.isFinite(x)));
  const paired = (indices, value, total) => {
    if (!measured) return null;
    const differences = indices.map(index => { const [a, b] = [windowMean(before, index, value), windowMean(after, index, value)]; return a === null || b === null ? null : b - a; });
    const statistic = draw => { const values = draw.map(i => differences[i]).filter(x => x !== null); return values.length ? (total ? sum(values) : mean(values)) : null; };
    return { estimate: statistic(indices.map((_, i) => i)), interval: bootstrap(indices.length, statistic), documents: indices.length,
      statistic: total ? 'sum over documents of the window means' : 'mean over documents of the window means',
      before: (total ? sum : mean)(indices.map(index => windowMean(before, index, value)).filter(x => x !== null)),
      after: (total ? sum : mean)(indices.map(index => windowMean(after, index, value)).filter(x => x !== null)) };
  };
  const costPerFact = at => d => { const g = d[at].gold?.cost_matched; return g ? perFact(g.log_p_sum, g.facts) : null; };
  const growthFreeCostPerFact = at => d => { const g = d.growth_free_pair?.[at]?.cost_matched; return g ? perFact(g.log_p_sum, g.facts) : null; };
  const differences = {
    labelled_facts_complete_among_terminal_draws: paired(requested, d => d.terminal.labelled_facts_complete, true),
    first_slot_relation_law_distance_to_label_mix: paired(multiFact, d => d.first_slot.distance_to_label_mix, false),
    last_call_right_facts: paired(requested, d => d.last.right, true),
    last_call_judged_wrong_facts: paired(requested, d => d.last.wrong, true),
    first_call_right_facts: paired(requested, d => d.first.right, true),
    first_call_judged_wrong_facts: paired(requested, d => d.first.wrong, true),
    last_call_missed_facts: paired(requested, d => d.last.missed, true),
    last_call_emitted_facts: paired(requested, d => d.last.emitted, true),
    terminal_draws: paired(requested, d => d.terminal.draws, true),
    terminal_distinct_tuples: paired(requested, d => d.terminal.distinct_tuples, true),
    first_call_cost_matched_per_fact: paired(requested, costPerFact('first'), false),
    last_call_cost_matched_per_fact: paired(requested, costPerFact('last'), false),
    growth_free_call_cost_matched_per_fact: paired(requested, growthFreeCostPerFact('first'), false),
    growth_free_pair_last_call_cost_matched_per_fact: paired(requested, growthFreeCostPerFact('last'), false),
  };
  const above = d => d.interval.low !== null && d.interval.low > 0;
  const below = d => d.interval.high !== null && d.interval.high < 0;
  let verdict = 'NOT_MEASURED'; let wording = null;
  if (measured) {
    const coverage = differences.labelled_facts_complete_among_terminal_draws; const distance = differences.first_slot_relation_law_distance_to_label_mix;
    const guardrailFails = below(differences.last_call_right_facts) || above(differences.last_call_judged_wrong_facts);
    verdict = above(coverage) && below(distance) && !guardrailFails ? 'SURVIVES' : 'KILLED';
    // decision_rule.note and no_effect: coverage up with the first-slot distance not down.
    if (verdict === 'KILLED' && above(coverage) && !below(distance)) wording = 'rose, not attributed to placement';
  }

  // Cost (D10): the trainer's seconds per update and peak memory before and after the conversion step.
  const cost = (() => {
    const path = join(options.output, 'metrics.jsonl');
    if (!existsSync(path) || !windowSteps.length) return null;
    const rows = readFileSync(path, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line)).filter(row => row.kind === 'step');
    const span = (from, to) => { const part = rows.filter(row => row.step > from && row.step <= to);
      const peaks = part.map(row => row.cuda_memory?.peak_committed_bytes).filter(Number.isFinite);
      return { updates: part.length, seconds_per_update: mean(part.map(row => row.seconds).filter(Number.isFinite)), peak_committed_bytes: peaks.length ? Math.max(...peaks) : null }; };
    return { before: span(OBJECTIVE_CHANGE_STEP, conversionStep), after: span(conversionStep, windowSteps[windowSteps.length - 1]) };
  })();

  // Per validation: first call and last call side by side (D9).
  const pooled = (documents, at, kind) => { const parts = documents.map(d => d[at]?.gold?.[kind]).filter(Boolean);
    return parts.length ? perFact(parts.some(g => g.facts > 0 && g.log_p_sum === null) ? null : sum(parts.map(g => g.log_p_sum ?? 0)), sum(parts.map(g => g.facts))) : null; };
  // The growth-free pair (readings.D9): fixed-target, re-matched and cost-matched, as the logs hold them.
  const pairPooled = (documents, at, kind) => { const parts = documents.map(d => d.growth_free_pair?.[at]?.[kind]).filter(Boolean);
    return parts.length ? perFact(parts.some(g => g.facts > 0 && g.log_p_sum === null) ? null : sum(parts.map(g => g.log_p_sum ?? 0)), sum(parts.map(g => g.facts))) : null; };
  const growthFree = (documents, kind) => ({ growth_free_call: pairPooled(documents, 'first', kind), last_call: pairPooled(documents, 'last', kind) });
  const call = (documents, at) => { const [right, wrong, missed] = ['right', 'wrong', 'missed'].map(key => sum(documents.map(d => d[at][key])));
    return { right, wrong, missed, emitted: sum(documents.map(d => d[at].emitted)),
      // Judged counts only, sums before the ratio (as H119 reads it); the driver's own F1 needs exhaustively labelled documents and these have none.
      judged_f1: 2 * right + wrong + missed > 0 ? 2 * right / (2 * right + wrong + missed) : null,
      fixed_target_per_fact: pooled(documents, at, 'fixed'), rematched_per_fact: pooled(documents, at, 'rematched'), cost_matched_per_fact: pooled(documents, at, 'cost_matched') }; };
  const row = (v, name) => ({ step: v.step, window: name, complete: v.complete, documents: v.documents.length, seconds: v.seconds, calls: v.calls,
    first_call: call(v.documents, 'first'), last_call: call(v.documents, 'last'),
    growth_free_pair: { documents: v.documents.filter(d => d.growth_free_pair).length, fixed_target_per_fact: growthFree(v.documents, 'fixed'),
      rematched_per_fact: growthFree(v.documents, 'rematched'), cost_matched_per_fact: growthFree(v.documents, 'cost_matched') },
    labelled_facts_complete_among_terminal_draws: completeAt(v),
    terminal_draws: v.documents.every(d => d.terminal) ? sum(v.documents.map(d => d.terminal.draws)) : null,
    terminal_distinct_tuples: v.documents.every(d => d.terminal) ? sum(v.documents.map(d => d.terminal.distinct_tuples)) : null,
    first_slot_distance_to_label_mix: mean(v.documents.filter(d => multiFact.includes(d.index) && d.first_slot).map(d => d.first_slot.distance_to_label_mix)),
    first_slot_documents_read: v.documents.filter(d => multiFact.includes(d.index) && d.first_slot).length,
    per_document: v.documents });
  const rows = [...window(before).map(v => row(v, 'before')), ...window(atConversion).map(v => row(v, 'at the conversion step, in neither window, not used')),
    ...window(after).map(v => row(v, 'after'))];
  const beforeDistances = rows.filter(r => r.window === 'before').map(r => r.first_slot_distance_to_label_mix).filter(x => x !== null);
  const observed = rows.flatMap(r => r.per_document.map(d => d.first_slot_reproduction?.largest_relative_difference)).filter(Number.isFinite);
  const observedDifference = observed.length ? Math.max(...observed) : null;
  const result = { entry: ENTRY, conversion_step: conversionStep, verdict, wording, not_measured_because: reasons,
    windows: { before, after, at_conversion_step_unused: atConversion, later_not_used: following.slice(before.length),
      full_grid_steps_without_a_saved_validation: fullSteps.filter(step => !saved.includes(step)),
      rule: 'before: every full validation saved after 8946 and before the conversion step; after: the same number following it; one at the conversion step is in neither' },
    bootstrap: { ...BOOTSTRAP, run_settings: { samples: settings.validation.bootstrap_samples, seed: settings.validation.bootstrap_seed } },
    documents: { indices: requested, multi_fact: multiFact, labelled_facts: labelled },
    signatures: { labelled_facts_complete_among_terminal_draws_after_window_minus_before_window: differences.labelled_facts_complete_among_terminal_draws,
      first_slot_relation_law_distance_to_label_mix_at_temperature_1_multi_fact_documents_after_window_minus_before_window: differences.first_slot_relation_law_distance_to_label_mix },
    guardrails: { last_call_right_facts_after_window_minus_before_window: differences.last_call_right_facts,
      last_call_judged_wrong_facts_after_window_minus_before_window: differences.last_call_judged_wrong_facts },
    readings: { ...differences, before_window_first_slot_distance_spread: beforeDistances.length ? { low: Math.min(...beforeDistances), high: Math.max(...beforeDistances) } : null,
      not_compared_across_the_conversion: 'fixed-target and re-matched gold log P change definition at the conversion (readings.D9), in the first and last calls and in the growth-free pair; only the cost-matched number spans both windows' },
    known_points: { labelled_facts_complete_among_terminal_draws: { step: KNOWN_POINT.step, read: validations.has(KNOWN_POINT.step) ? completeAt(validations.get(KNOWN_POINT.step)) : null, entry: KNOWN_POINT.complete },
      first_slot_relation_law: knownLaw },
    first_frame_remeasurement: { repeat_difference: repeatDifference, f32_tolerance: F32_TOLERANCE, tolerance,
      largest_difference_between_saved_and_remeasured: observedDifference, repeat_pairs: repeatDifferences },
    validity_not_recorded: 'evaluator: the saved validation files carry no identity of the judged-count evaluator, and the library test binary changes at deployment by design; the cohort identity and every document id and record hash are checked instead',
    cost, validations: rows };
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, 'report.json'), JSON.stringify(result, null, 1) + '\n');

  const number = (value, digits = 2) => value === null || value === undefined ? '–' : Number.isFinite(value) ? value.toFixed(digits) : '∞';
  const span = (d, digits = 3) => d ? `${number(d.estimate, digits)} [${number(d.interval.low, digits)}, ${number(d.interval.high, digits)}] (before ${number(d.before, digits)}, after ${number(d.after, digits)})` : 'not measured';
  const pair = (r, key, digits = 2) => `${number(r.first_call[key], digits)} ${number(r.last_call[key], digits)}`.padEnd(13);
  const table = [`H120 validation windows at conversion step ${conversionStep}: verdict ${verdict}${wording ? `, ${wording}` : ''}`,
    `before ${before.join(',') || 'none'}; after ${after.join(',') || 'none'}; at the conversion step, in neither window and not used: ${atConversion.join(',') || 'none'}`,
    ...reasons.map(reason => `not measured: ${reason.check}: ${reason.detail}`),
    'first call and last call side by side; −log P per scored fact; re-matched and fixed-target levels are not comparable across the conversion, cost-matched is',
    'step  window  right f l  wrong f l  missed f l judged F1 f l fixed f l     re-matched f l cost-matched f l growth-free pair g l (documents): fixed, re-matched, cost-matched  complete draws distinct first-slot distance',
    ...rows.map(r => [String(r.step).padEnd(5), r.window.slice(0, 6).padEnd(7), `${r.first_call.right} ${r.last_call.right}`.padEnd(10),
      `${r.first_call.wrong} ${r.last_call.wrong}`.padEnd(10), `${r.first_call.missed} ${r.last_call.missed}`.padEnd(10), pair(r, 'judged_f1', 3),
      pair(r, 'fixed_target_per_fact'), pair(r, 'rematched_per_fact').padEnd(14), pair(r, 'cost_matched_per_fact').padEnd(16),
      `(${r.growth_free_pair.documents})`.padEnd(5) + ['fixed_target_per_fact', 'rematched_per_fact', 'cost_matched_per_fact']
        .map(kind => `${number(r.growth_free_pair[kind].growth_free_call)} ${number(r.growth_free_pair[kind].last_call)}`.padEnd(14)).join(' '),
      String(r.labelled_facts_complete_among_terminal_draws ?? '–').padEnd(8), String(r.terminal_draws ?? '–').padEnd(5), String(r.terminal_distinct_tuples ?? '–').padEnd(8),
      `${number(r.first_slot_distance_to_label_mix, 3)} (${r.first_slot_documents_read} documents)`].join(' ')),
    'after window minus before window, per document window means, 95% document interval:',
    `signature  labelled facts complete among terminal draws (up):   ${span(differences.labelled_facts_complete_among_terminal_draws)}`,
    `signature  first-slot distance to the label mix (down):         ${span(differences.first_slot_relation_law_distance_to_label_mix)}`,
    `guardrail  last-call right facts (not down):                    ${span(differences.last_call_right_facts)}`,
    `guardrail  last-call judged wrong facts (not up):               ${span(differences.last_call_judged_wrong_facts)}`,
    `first-call right ${span(differences.first_call_right_facts)}; first-call judged wrong ${span(differences.first_call_judged_wrong_facts)}`,
    `last-call missed ${span(differences.last_call_missed_facts)}; last-call emitted ${span(differences.last_call_emitted_facts)}`,
    `terminal draws ${span(differences.terminal_draws)}; distinct tuples ${span(differences.terminal_distinct_tuples)}`,
    `cost-matched −log P per fact: first call ${span(differences.first_call_cost_matched_per_fact)}; last call ${span(differences.last_call_cost_matched_per_fact)}`,
    `cost-matched −log P per fact, growth-free pair: growth-free call ${span(differences.growth_free_call_cost_matched_per_fact)}; last call ${span(differences.growth_free_pair_last_call_cost_matched_per_fact)}`,
    `known point (1) at ${KNOWN_POINT.step}: ${result.known_points.labelled_facts_complete_among_terminal_draws.read ?? '–'} labelled facts complete among terminal draws, the entry records ${KNOWN_POINT.complete}`,
    knownLaw ? `known point (2) at ${knownLaw.step}, document ${knownLaw.document ?? '–'}: ${knownLaw.relation} ${number(knownLaw.probability, 3)} with label mix ${JSON.stringify(knownLaw.label_mix_counts)}; the entry records ${knownLaw.entry_probability} with ${JSON.stringify(knownLaw.entry_label_mix_counts)}`
      : `known point (2) at ${KNOWN_LAW_POINT.step}: not read`,
    `before-window first-slot distance per validation: ${beforeDistances.map(x => number(x, 3)).join(', ') || '–'}`,
    `re-measured call 1: repeat difference ${number(repeatDifference, 9)}, tolerance used ${number(tolerance, 9)} (floor ${F32_TOLERANCE}), largest difference between a saved log and its re-measurement ${number(observedDifference, 9)}`,
    'relation of the fact the cost matching puts on the first slot, per multi-fact document over the validations:',
    ...multiFact.map(index => `  ${String(index).padStart(3)}: ${rows.map(r => r.per_document.find(d => d.index === index)?.cost_matched_first_slot_relation ?? '–').join(' ')}`),
    cost ? `cost: seconds per update ${number(cost.before.seconds_per_update, 1)} before (${cost.before.updates} updates), ${number(cost.after.seconds_per_update, 1)} after (${cost.after.updates}); peak memory ${cost.before.peak_committed_bytes ?? '–'} and ${cost.after.peak_committed_bytes ?? '–'} bytes` : 'cost: no trainer metrics read',
    'evaluator identity is not recorded in the saved validation files; cohort, document ids and record hashes are checked instead'].join('\n');
  writeFileSync(join(out, 'report.txt'), table + '\n');
  console.log(table);
  return result;
}
