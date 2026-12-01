#!/usr/bin/env bun
// H126 readers:
//   bun experiments/tools/h126/read.mjs tier2 OUT
//   bun experiments/tools/h126/read.mjs tier3 OUT
//   bun experiments/tools/h126/read.mjs window RUN_DIR FIRST_STEP_AFTER_DEPLOYMENT OUT_JSON
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const ENTRY = 'H126-opening-call-keeps-at-least-half-the-level';
const BOOTSTRAP = { samples: 2000, seed: 20261121 };
const QUICK_DOCS = [16, 4, 17, 18];
const WINDOW_VALIDATIONS = 8;
const COST_LINE = 'NATIVE54_DOCUMENT_COST ';

const readJSON = path => JSON.parse(readFileSync(path, 'utf8'));
const readJSONL = path => readFileSync(path, 'utf8').trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
const sum = values => values.reduce((a, b) => a + b, 0);
const judgedF1 = ({ right, wrong, missed }) => 2 * right + wrong + missed === 0 ? null : 2 * right / (2 * right + wrong + missed);

// The 95% interval of `statistic(indices)` over resamples of n units, with the run's bootstrap seed.
function bootstrap(n, statistic) {
  let state = BigInt(BOOTSTRAP.seed);
  const next = () => {
    state = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
    z ^= z >> 31n;
    return Number(z % BigInt(n));
  };
  const values = [];
  for (let i = 0; i < BOOTSTRAP.samples; i++) {
    const value = statistic(Array.from({ length: n }, next));
    if (value !== null && Number.isFinite(value)) values.push(value);
  }
  values.sort((a, b) => a - b);
  const at = q => values.length ? values[Math.min(values.length - 1, Math.floor(q * values.length))] : null;
  return { low: at(0.025), high: at(0.975), samples: values.length };
}

function parseLog(path) {
  const lines = readFileSync(path, 'utf8').split('\n');
  const cost = lines.filter(line => line.startsWith(COST_LINE));
  if (cost.length !== 1) throw new Error(`${path} holds ${cost.length} document reports, not one`);
  const terminal = lines.filter(line => line.startsWith('{') && line.includes('"kind":"terminal_slot"')).map(line => JSON.parse(line));
  return { top: JSON.parse(cost[0].slice(COST_LINE.length)), terminal, path };
}

// The driver's saved validation of one document at one step.
function savedValidation(runDir, step, index) {
  const dir = join(runDir, 'validation', String(step));
  for (const file of readdirSync(dir).filter(name => /^slot-\d+\.log$/.test(name))) {
    const text = readFileSync(join(dir, file), 'utf8');
    const line = text.split('\n').find(row => row.startsWith(COST_LINE));
    if (line && JSON.parse(line.slice(COST_LINE.length)).measurements.some(m => m.index === index)) return parseLog(join(dir, file));
  }
  throw new Error(`no saved validation of document ${index} at step ${step}`);
}

function mentionsOf(preparedRoot, record, cache) {
  const path = join(preparedRoot, record.source, record.language, 'validation.jsonl');
  if (!cache.has(path)) cache.set(path, readFileSync(path, 'utf8').split('\n'));
  const needle = JSON.stringify(record.id);
  const found = [...new Set(cache.get(path).filter(line => line.includes(needle)))].map(line => JSON.parse(line)).filter(row => row.id === record.id);
  if (found.length !== 1) throw new Error(`${path} holds ${found.length} distinct records with id ${record.id}`);
  return found[0].entities.map(entity => entity.mentions.map(span => `${span.start}-${span.end}`));
}

// One document's reading: counts at the first and last call, the labelled facts some terminal slot of some
// trajectory holds whole (before selection), and the opening calls that lowered the level below half.
function reading(log, step, index, noRelation, preparedRoot, cache) {
  const m = log.top.measurements.find(item => item.index === index);
  if (!m) throw new Error(`no document ${index} in ${log.path}`);
  const counts = s => ({ right: s.counts[0], wrong: s.counts[1], missed: s.counts[2], returned: s.emitted_slots, unjudged: s.unjudged_slots });
  const triples = (m.gold_likelihood.calls[0]?.targets ?? []).map(target => target.entity_triple);
  const mentions = mentionsOf(preparedRoot, log.top.cohort.records[index], cache);
  const draws = [...new Map(log.terminal.map(line => [`${line.row}/${line.trajectory}/${line.slot}`, line.draw])).values()]
    .filter(draw => draw.relation !== noRelation)
    .map(draw => ({ relation: draw.relation, subject: draw.subject.join('-'), object: draw.object.join('-') }));
  const complete = triples.filter(([s, o, l]) =>
    draws.some(d => d.relation === l && mentions[s].includes(d.subject) && mentions[o].includes(d.object))).length;
  const pressure = m.refinement.steps.flatMap(s => s.pressure ?? []);
  const opening = pressure.filter(p => p.kind === 'Open' && !p.at_call_cap);
  const trajectories = new Map();
  for (const p of pressure) trajectories.set(p.trajectory, p.existing_slots + p.executed_openings);
  return {
    step, index, id: m.id, manifest: log.top.manifest_sha256, labelled_facts: m.gold_likelihood.labelled_facts,
    calls: m.calls, seconds: m.seconds_including_gold_diagnostics,
    slot_calls: sum(m.refinement.steps.map(s => s.slot_calls ?? 0)),
    slots_at_the_end: sum([...trajectories.values()]),
    opening_calls: opening.length,
    opening_calls_below_half_level: opening.filter(p => p.executed_next_level < p.level / 2).length,
    terminal_fact_slots: draws.length,
    terminal_complete_labelled_facts: complete,
    first: counts(m.steps[0]), last: counts(m.steps[m.steps.length - 1]),
  };
}

function totals(readings) {
  const add = key => sum(readings.map(r => r[key]));
  const call = which => Object.fromEntries(['right', 'wrong', 'missed', 'returned', 'unjudged'].map(key => [key, sum(readings.map(r => r[which][key]))]));
  const first = call('first'), last = call('last');
  return {
    documents: readings.length, calls: add('calls'), seconds: add('seconds'), slot_calls: add('slot_calls'),
    slots_at_the_end: add('slots_at_the_end'), opening_calls: add('opening_calls'),
    opening_calls_below_half_level: add('opening_calls_below_half_level'),
    terminal_fact_slots: add('terminal_fact_slots'),
    terminal_complete_labelled_facts: add('terminal_complete_labelled_facts'),
    first_call: { ...first, judged_f1: judgedF1(first) }, last_call: { ...last, judged_f1: judgedF1(last) },
  };
}

function runTier2(outDir) {
  const out = resolve(outDir);
  const meta = readJSON(join(out, 'meta.json'));
  const options = readJSON(meta.options_path);
  const cache = new Map();
  const noRelationAt = step => { const cfg = readJSON(join(meta.run_dir, 'snapshots', String(step), 'config.json')); return cfg.ontology.labels.indexOf(cfg.ontology.no_relation); };
  const pairs = meta.cells;
  const read = (log, step, index) => reading(log, step, index, noRelationAt(step), options.prepared_root, cache);
  const control = pairs.map(({ step, index }) => read(savedValidation(meta.run_dir, step, index), step, index));
  const treatment = pairs.map(({ step, index }) => read(parseLog(join(out, 'treatment', String(step), `doc-${index}.log`)), step, index));
  const rerun = meta.rerun_cells.map(({ step, index }) => {
    const again = read(parseLog(join(out, 'control-rerun', String(step), `doc-${index}.log`)), step, index);
    const saved = read(savedValidation(meta.run_dir, step, index), step, index);
    const same = ['manifest', 'calls', 'slot_calls', 'slots_at_the_end', 'opening_calls', 'opening_calls_below_half_level', 'terminal_fact_slots',
      'terminal_complete_labelled_facts'].every(key => again[key] === saved[key])
      && JSON.stringify([again.first, again.last]) === JSON.stringify([saved.first, saved.last]);
    return { step, index, same, saved, again };
  });
  // Documents are the resampled units; a document's value is the mean of its snapshots' differences.
  const documents = [...new Set(pairs.map(p => p.index))];
  const cellsOf = documents.map(index => pairs.flatMap((p, i) => p.index === index ? [i] : []));
  const paired = value => {
    const perDocument = cellsOf.map(cells => sum(cells.map(i => value(treatment[i]) - value(control[i]))) / cells.length);
    return { difference: sum(perDocument), per_document: documents.map((index, d) => ({ index, difference: perDocument[d] })),
      interval: bootstrap(documents.length, sample => sum(sample.map(d => perDocument[d]))) };
  };
  const f1Of = (arm, sample) => {
    const cells = sample.flatMap(d => cellsOf[d]);
    return judgedF1({ right: sum(cells.map(i => arm[i].last.right)), wrong: sum(cells.map(i => arm[i].last.wrong)), missed: sum(cells.map(i => arm[i].last.missed)) });
  };
  const all = documents.map((_, d) => d);
  const f1 = {
    difference: f1Of(treatment, all) - f1Of(control, all),
    interval: bootstrap(documents.length, sample => { const t = f1Of(treatment, sample), c = f1Of(control, sample); return t === null || c === null ? null : t - c; }),
  };
  const comparisons = {
    terminal_complete_labelled_facts_treatment_minus_control: paired(r => r.terminal_complete_labelled_facts),
    slots_at_the_end_treatment_minus_control: paired(r => r.slots_at_the_end),
    last_call_judged_f1_treatment_minus_control: f1,
    last_call_right_facts_treatment_minus_control: paired(r => r.last.right),
    last_call_judged_wrong_facts_treatment_minus_control: paired(r => r.last.wrong),
    last_call_returned_facts_treatment_minus_control: paired(r => r.last.returned),
    last_call_unjudged_facts_treatment_minus_control: paired(r => r.last.unjudged),
    terminal_fact_slots_treatment_minus_control: paired(r => r.terminal_fact_slots),
    first_call_right_facts_treatment_minus_control: paired(r => r.first.right),
    calls_treatment_minus_control: paired(r => r.calls),
    slot_calls_treatment_minus_control: paired(r => r.slot_calls),
    seconds_treatment_minus_control: paired(r => r.seconds),
  };
  const c = totals(control), t = totals(treatment);
  // The comparison measures the rule only if a rerun reproduces a saved validation, every cell's saved validation
  // has a call the two rules decide differently, and both arms read the same snapshot.
  const measured = rerun.length > 0 && rerun.every(r => r.same)
    && control.every(r => r.opening_calls_below_half_level > 0)
    && pairs.every((_, i) => control[i].manifest === treatment[i].manifest);
  const signature = {
    labelled_facts_reaching_a_terminal_slot_up: comparisons.terminal_complete_labelled_facts_treatment_minus_control.interval.low > 0,
    slots_at_the_end_up: comparisons.slots_at_the_end_treatment_minus_control.interval.low > 0,
  };
  const guardrails = {
    opening_calls_below_half_level_treatment: t.opening_calls_below_half_level,
    last_call_judged_f1_clearly_down: f1.interval.high !== null && f1.interval.high < 0,
  };
  const failed = [
    ...(signature.slots_at_the_end_up ? [] : ['slots at the end are not above the control beyond document noise']),
    ...(signature.labelled_facts_reaching_a_terminal_slot_up ? [] : ['labelled facts reaching a terminal slot are not above the control beyond document noise']),
    ...(guardrails.opening_calls_below_half_level_treatment === 0 ? [] : ['a treatment opening call lowered the level below half']),
    ...(guardrails.last_call_judged_f1_clearly_down ? ['last-call judged F1 is below the control beyond document noise'] : []),
  ];
  const steps = [...new Set(pairs.map(p => p.step))];
  const result = {
    entry: ENTRY, tier: 2, verdict: !measured ? 'NOT_MEASURED' : failed.length ? 'KILLED' : 'SURVIVES', measured, failed, meta,
    cells: pairs.length, documents: documents.length,
    control_rerun_reproduces_saved_validation: rerun.every(r => r.same), control_rerun: rerun,
    control: { aggregate: c, documents: control }, treatment: { aggregate: t, documents: treatment },
    by_step: steps.map(step => ({ step, control: totals(control.filter(r => r.step === step)), treatment: totals(treatment.filter(r => r.step === step)) })),
    comparisons, signature, guardrails,
  };
  writeFileSync(join(out, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify({ ...result, control: c, treatment: t, control_rerun: rerun.map(r => ({ step: r.step, index: r.index, same: r.same })) }, null, 2));
}

function runTier3(outDir) {
  const out = resolve(outDir);
  const meta = readJSON(join(out, 'meta.json'));
  const steps = Array.from({ length: meta.stop_step - meta.start_step }, (_, i) => meta.start_step + 1 + i);
  const arm = name => {
    const path = join(out, name, 'metrics.jsonl');
    const rows = existsSync(path) ? readJSONL(path).filter(row => row.kind === 'step') : [];
    const updates = steps.map(step => {
      const row = rows.find(r => r.step === step);
      const pass = row?.denoising?.denoising_pass ?? null;
      return {
        step, present: Boolean(row),
        finite: Boolean(row && Number.isFinite(row.loss) && Number.isFinite(row.gradient_norm) && pass && Number.isFinite(pass.count_nll)),
        loss: row?.loss ?? null, gradient_norm: row?.gradient_norm ?? null, seconds: row?.seconds ?? null,
        peak_reserved_bytes: row?.cuda_memory?.peak_reserved_bytes ?? null,
        documents: pass?.documents ?? null, own_documents: pass?.own_documents ?? null, noise_time: pass?.noise_time ?? null,
        pre_birth_slots: pass?.pre_birth_slots ?? null, openings: pass?.openings ?? null, count_nll: pass?.count_nll ?? null,
      };
    });
    const resume = join(out, name, 'latest', 'resume.json');
    const skipped = existsSync(resume) ? (readJSON(resume).skipped_batches ?? []).length - meta.source_skipped_batches : null;
    const peak = Math.max(...updates.map(u => u.peak_reserved_bytes ?? 0));
    const issues = (meta[name].exit === 0 ? 0 : 1) + updates.filter(u => !u.finite).length + (skipped ?? 1)
      + (peak >= meta.memory_limit_bytes ? 1 : 0);
    return { exit: meta[name].exit, wall_seconds: meta[name].wall_seconds, updates, new_skipped_batches: skipped,
      update_seconds: sum(updates.map(u => u.seconds ?? 0)), peak_reserved_bytes: peak, failed_or_missing_updates_or_skips_or_memory_limit: issues };
  };
  const control = arm('control'), treatment = arm('treatment');
  // The comparison is paired only if both arms trained on the same batches.
  const sameBatches = steps.every((_, i) => ['documents', 'own_documents', 'noise_time'].every(key =>
    control.updates[i][key] !== null && JSON.stringify(control.updates[i][key]) === JSON.stringify(treatment.updates[i][key])));
  // The arms start from one bundle on one batch, so different openings or slot counts are the rule alone.
  const exercised = steps.some((_, i) => ['openings', 'pre_birth_slots'].some(key =>
    control.updates[i][key] !== null && treatment.updates[i][key] !== null
    && JSON.stringify(control.updates[i][key]) !== JSON.stringify(treatment.updates[i][key])));
  const timedOut = [control, treatment].some(a => a.exit === 124);
  const controlComplete = control.failed_or_missing_updates_or_skips_or_memory_limit === 0;
  const treatmentComplete = treatment.failed_or_missing_updates_or_skips_or_memory_limit === 0;
  // No verdict without a complete control. With one, a treatment that fails is killed; a treatment that
  // completes survives only if it trained on the control's batches and the rule changed its openings.
  const verdict = timedOut || !controlComplete ? 'NOT_MEASURED'
    : !treatmentComplete ? 'KILLED'
    : !sameBatches || !exercised ? 'NOT_MEASURED' : 'SURVIVES';
  const result = {
    entry: ENTRY, tier: 3, verdict, meta,
    control_complete: controlComplete, same_batches_in_both_arms: sameBatches, rule_exercised: exercised,
    cost: {
      update_seconds_treatment_over_control: control.update_seconds > 0 ? treatment.update_seconds / control.update_seconds : null,
      peak_reserved_bytes_treatment_over_control: control.peak_reserved_bytes > 0 ? treatment.peak_reserved_bytes / control.peak_reserved_bytes : null,
      peak_reserved_share_of_memory_limit_treatment: treatment.peak_reserved_bytes / meta.memory_limit_bytes,
    },
    control, treatment,
  };
  writeFileSync(join(out, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result, null, 2));
}

// The four-document tables of the validations before and after the deployment, the same number on each side. A
// description only: there is no continued baseline, and the same reading inside the unchanged-rule series puts the
// judged-F1 interval wholly below 0 in four of five placements.
function runWindow(runDirArg, firstAfterArg, outPath) {
  const runDir = resolve(runDirArg), firstAfter = Number(firstAfterArg);
  const options = readJSON(join(runDir, 'options.json'));
  const cache = new Map();
  const complete = step => existsSync(join(runDir, 'validation', String(step), 'summary.txt'));
  const steps = readdirSync(join(runDir, 'validation')).map(Number).filter(Number.isFinite).filter(complete).sort((a, b) => a - b);
  const before = steps.filter(step => step < firstAfter).slice(-WINDOW_VALIDATIONS);
  const after = steps.filter(step => step >= firstAfter).slice(0, WINDOW_VALIDATIONS);
  if (after.length < WINDOW_VALIDATIONS) throw new Error(`${after.length} of ${WINDOW_VALIDATIONS} validations after the deployment are complete`);
  // The snapshots of most steps are deleted; every one of the run records the same ontology.
  const cfg = readJSON(join(runDir, 'run', 'latest', 'config.json'));
  const noRelation = cfg.ontology.labels.indexOf(cfg.ontology.no_relation);
  const table = step => totals(QUICK_DOCS.map(index => reading(savedValidation(runDir, step, index), step, index, noRelation, options.prepared_root, cache)));
  const side = list => list.map(step => ({ step, ...table(step) }));
  const b = side(before), a = side(after);
  const mean = (rows, value) => sum(rows.map(value)) / rows.length;
  const compare = value => ({
    before: mean(b, value), after: mean(a, value), difference: mean(a, value) - mean(b, value),
    // Validations are the units: each side resampled with replacement.
    interval: bootstrap(WINDOW_VALIDATIONS * 2, sample => {
      const pick = (rows, half) => half.map(i => rows[i % rows.length]);
      return mean(pick(a, sample.slice(0, WINDOW_VALIDATIONS)), value) - mean(pick(b, sample.slice(WINDOW_VALIDATIONS)), value);
    }),
  });
  const comparisons = {
    terminal_complete_labelled_facts_4doc_after_minus_before: compare(r => r.terminal_complete_labelled_facts),
    last_call_right_facts_4doc_after_minus_before: compare(r => r.last_call.right),
    last_call_judged_wrong_facts_4doc_after_minus_before: compare(r => r.last_call.wrong),
    last_call_judged_f1_4doc_after_minus_before: compare(r => r.last_call.judged_f1 ?? 0),
    first_call_right_facts_4doc_after_minus_before: compare(r => r.first_call.right),
    slots_at_the_end_4doc_after_minus_before: compare(r => r.slots_at_the_end),
    calls_4doc_after_minus_before: compare(r => r.calls),
    slot_calls_4doc_after_minus_before: compare(r => r.slot_calls),
    seconds_4doc_after_minus_before: compare(r => r.seconds),
  };
  const result = {
    entry: ENTRY, reading: 'deployment window, descriptive: no continued baseline, no verdict',
    interval_excludes_zero: {
      terminal_complete_up: comparisons.terminal_complete_labelled_facts_4doc_after_minus_before.interval.low > 0,
      judged_f1_down: comparisons.last_call_judged_f1_4doc_after_minus_before.interval.high < 0,
    },
    opening_calls_below_half_level_after: sum(a.map(r => r.opening_calls_below_half_level)),
    before: b, after: a, comparisons,
  };
  writeFileSync(resolve(outPath), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result, null, 2));
}

const [action, ...args] = process.argv.slice(2);
if (action === 'tier2' && args.length === 1) runTier2(args[0]);
else if (action === 'tier3' && args.length === 1) runTier3(args[0]);
else if (action === 'window' && args.length === 3) runWindow(args[0], args[1], args[2]);
else throw new Error('usage: read.mjs tier2 OUT | tier3 OUT | window RUN_DIR FIRST_STEP_AFTER_DEPLOYMENT OUT_JSON');
