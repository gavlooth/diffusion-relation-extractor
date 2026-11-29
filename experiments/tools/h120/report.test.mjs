// The validation-window reader on a synthetic run directory: every verdict, an incomplete window,
// a validation at the conversion step, and the first slot's law missing or not reproduced.
import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { firstFrame, report } from './report.mjs';

const LABELS = ['NO_RELATION', 'P131', 'P161', 'P17'];
// Twelve documents, 95 labelled facts, nine with more than one (the entry's set).
const FACTS = [1, 1, 1, 46, 10, 8, 7, 6, 5, 4, 3, 3];
const BEFORE = [8958, 9006, 9054, 9102, 9150];
const AFTER = [9198, 9246, 9294, 9342, 9390, 9438];
// 18 labelled facts complete among terminal draws, the entry's point at 9102.
const COMPLETE_BEFORE = [0, 0, 0, 3, 3, 2, 2, 2, 2, 2, 1, 1];
const OLD = { completion_policy: 'cost-matched', report_policy: 'cost-matched-report' };
const NEW = { completion_policy: 'slot_born_forward_draw_placement_agreeing_slots_keep_their_fact_v2',
  report_policy: 'slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_training_placement_cost_matched_beside_v2' };
const label = fact => 1 + fact % 3;
const span = entity => [10 * entity, 10 * entity + 5];

// One document's log. `spec`: complete facts among the draws, the law's weight on the label mix,
// last-call right and wrong facts, the decoding temperature, and whether the new binary wrote it.
function log(index, spec) {
  const facts = FACTS[index];
  const triples = Array.from({ length: facts }, (_, fact) => [fact, fact + 1, label(fact)]);
  const draw = (trajectory, slot, relation, subject, object) => JSON.stringify({ kind: 'terminal_slot', row: 0, trajectory, slot,
    temperature: spec.temperature, draw: { relation, subject, object } });
  const terminal = [...triples.slice(0, spec.complete).map(([s, o, l], slot) => draw(0, slot, l, span(s), span(o))),
    draw(1, 0, 1, [1, 2], [3, 4]), draw(1, 1, 0, [null, null], [null, null]),
    ...(spec.complete ? [draw(2, 0, triples[0][2], span(0), span(1))] : [])];
  const mix = LABELS.map((_, l) => triples.filter(triple => triple[2] === l).length / facts);
  const law = LABELS.map((_, l) => l === 0 ? 0.2 : 0.8 * ((1 - spec.toward) * (l === 1 ? 1 : 0) + spec.toward * mix[l]));
  const call = number => ({ call: number, slots: 2, revealed_fields: 0, decoding_temperature: spec.temperature,
    targets: triples.map((entity_triple, fact) => ({ entity_triple, rematched: { slot: fact, log_p: -2 },
      ...(spec.written_new ? { cost_matched: { slot: fact, log_p: -2 } } : {}) })),
    fixed_assigned: 1, fixed_log_p_sum: -3, rematched_assigned: 1, rematched_log_p_sum: spec.written_new ? -4 : -2 - (spec.log_p_shift ?? 0),
    ...(spec.written_new ? { cost_matched_assigned: 1, cost_matched_log_p_sum: -2 - (spec.log_p_shift ?? 0), first_slot_relation_law: law, no_relation_label: 0 } : {}) });
  const step = (number, right, wrong, drawn) => ({ step: number, counts: [right, wrong, facts - right], emitted_slots: right + wrong, drawn_facts: drawn });
  const measurement = { index, id: `doc-${index}`, record_sha256: `hash-${index}`, max_slots: 40, max_calls: 60, calls: 10, seconds_including_gold_diagnostics: 5,
    steps: [step(1, 0, 0, spec.drawn ?? 3), step(10, spec.right, spec.wrong, 5)],
    gold_likelihood: { labelled_facts: facts, calls: [call(1), call(10)], settled_calls: [call(4), call(10)] } };
  const cohort = { sha256: 'cohort', records: FACTS.map((_, i) => ({ source: 'redocred', language: 'en', id: `doc-${i}`, record_sha256: `hash-${i}` })) };
  return [...terminal, `NATIVE54_DOCUMENT_COST ${JSON.stringify({ cohort, measurements: [measurement] })}`, 'test result: ok. 1 passed'].join('\n') + '\n';
}

// A run directory with the before-window written by the earlier binary and re-measured under
// OUT/first-frame, and `after` validations written by the new one. `change(step, index, spec)`
// edits one document's spec; `options` removes parts.
function build({ after = AFTER.slice(0, 5), change = () => {}, firstFrame = true, remeasured = () => {} } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'h120-report-'));
  const [run, out, prepared, trainer] = ['run', 'out', 'prepared', 'trainer'].map(name => join(root, name));
  mkdirSync(join(prepared, 'redocred', 'en'), { recursive: true }); mkdirSync(trainer, { recursive: true }); mkdirSync(run, { recursive: true });
  writeFileSync(join(prepared, 'redocred', 'en', 'validation.jsonl'), FACTS.map((facts, index) => JSON.stringify({ id: `doc-${index}`,
    entities: Array.from({ length: facts + 1 }, (_, id) => ({ id, mentions: [{ start: span(id)[0], end: span(id)[1], text: 'x' }] })) })).join('\n') + '\n');
  writeFileSync(join(root, 'options.json'), JSON.stringify({ prepared_root: prepared, output: trainer }));
  writeFileSync(join(run, 'run.json'), JSON.stringify({ options: join(root, 'options.json'), first_step: 8910, updates_per_piece: 12,
    validation: { documents: FACTS.map((_, index) => index), full_every: 4, bootstrap_samples: 2000, bootstrap_seed: 20261121 } }));
  writeFileSync(join(trainer, 'metrics.jsonl'), [8950, 9160, 9200, 9300].map(step => JSON.stringify({ kind: 'step', step, seconds: 90,
    cuda_memory: { peak_committed_bytes: 80e9 } })).join('\n') + '\n');
  const write = (dir, name, index, spec) => { mkdirSync(dir, { recursive: true }); writeFileSync(join(dir, name), log(index, spec)); };
  for (const step of [...BEFORE, ...after]) {
    const written_new = !BEFORE.includes(step);
    for (const index of FACTS.keys()) {
      const spec = { complete: COMPLETE_BEFORE[index], toward: 0.2, right: 1, wrong: 0, temperature: 0.1, written_new };
      change(step, index, spec);
      write(join(run, 'validation', String(step)), `slot-${index}.log`, index, spec);
      if (!written_new && firstFrame) {
        const again = { ...spec, written_new: true };
        remeasured(step, index, again);
        write(join(out, 'first-frame', String(step)), `document-${index}.log`, index, again);
        if (step === BEFORE[0] && index === 0) write(join(out, 'first-frame', String(step)), 'repeat-0.log', 0, { ...again, log_p_shift: 1e-6 });
      }
    }
    writeFileSync(join(run, 'validation', String(step), 'summary.json'), JSON.stringify({ step, complete: true, seconds: 100, calls: 120 }));
    const snapshot = join(run, 'snapshots', String(step)); mkdirSync(snapshot, { recursive: true });
    writeFileSync(join(snapshot, 'manifest.json'), JSON.stringify({ format: 'bundle', phase: 2, optimizer_steps: step, relation_prior: 'prior',
      ablation_switches: { model: 'm', ...(written_new ? NEW : OLD) }, files: [] }));
    writeFileSync(join(snapshot, 'config.json'), JSON.stringify({ ontology: { labels: LABELS, no_relation: 'NO_RELATION' },
      guidance: { decoding_temperature: 0.1, readout_trajectories: 4, dependence_threshold: 0.05 } }));
  }
  return { root, run, out };
}
const read = (fixture, conversion = 9162) => { try { return report(fixture.run, conversion, fixture.out); } finally { rmSync(fixture.root, { recursive: true }); } };
const afterStep = step => !BEFORE.includes(step);
// More labelled facts among the draws on every document, and a first-slot law nearer the label mix.
const wider = (step, index, spec) => { if (afterStep(step)) { spec.complete += 1; spec.toward = 0.6; } };

test('both signatures on their side and no guardrail against: SURVIVES', () => {
  const result = read(build({ change: wider }));
  expect(result.verdict).toBe('SURVIVES');
  expect(result.windows).toMatchObject({ before: BEFORE, after: AFTER.slice(0, 5), at_conversion_step_unused: [] });
  const [coverage, distance] = Object.values(result.signatures);
  expect([coverage.before, coverage.after, coverage.estimate]).toEqual([18, 30, 12]);
  expect(coverage.interval.low).toBeGreaterThan(0);
  expect(distance.documents).toBe(9);
  expect(distance.interval.high).toBeLessThan(0);
  // The 46-fact document: all mass on P131 against a mix of 16, 15 and 15 of 46, moved 0.2 and 0.6 of the way.
  const law = step => result.validations.find(row => row.step === step).per_document[3].first_slot;
  expect(law(9102).distance_to_label_mix).toBeCloseTo(0.8 * 30 / 46, 9);
  expect(law(9198).distance_to_label_mix).toBeCloseTo(0.4 * 30 / 46, 9);
  expect([law(9102).source, law(9198).source]).toEqual(['first-frame re-measurement', 'validation log']);
  // Draws: two trajectories repeat one fact, one draw is EMPTY, one matches no labelled fact.
  expect(result.validations[0].per_document[3].terminal).toMatchObject({ draws: 5, distinct_tuples: 4, labelled_facts_complete: 3 });
  // The cost-matched number spans both windows: the earlier logs' re-matched fields, the later logs' own.
  expect(result.validations[0].last_call.cost_matched_per_fact).toBe(2);
  expect(result.validations[5].last_call).toMatchObject({ cost_matched_per_fact: 2, rematched_per_fact: 4 });
  expect(result.readings.last_call_cost_matched_per_fact.estimate).toBe(0);
});

test('coverage up with the first-slot distance not down: KILLED, rose, not attributed to placement', () => {
  const result = read(build({ change: (step, index, spec) => { if (afterStep(step)) spec.complete += 1; } }));
  expect([result.verdict, result.wording]).toEqual(['KILLED', 'rose, not attributed to placement']);
});

test('coverage not up: KILLED', () => {
  const result = read(build({ change: (step, index, spec) => { if (afterStep(step)) spec.toward = 0.6; } }));
  expect([result.verdict, result.wording]).toEqual(['KILLED', null]);
});

test('a guardrail wholly on the wrong side: KILLED', () => {
  const fewerRight = read(build({ change: (step, index, spec) => { wider(step, index, spec); if (afterStep(step)) spec.right = 0; } }));
  expect([fewerRight.verdict, fewerRight.wording]).toEqual(['KILLED', null]);
  expect(Object.values(fewerRight.guardrails)[0].interval.high).toBeLessThan(0);
  const moreWrong = read(build({ change: (step, index, spec) => { wider(step, index, spec); if (afterStep(step)) spec.wrong = 2; } }));
  expect(moreWrong.verdict).toBe('KILLED');
  expect(Object.values(moreWrong.guardrails)[1].interval.low).toBeGreaterThan(0);
});

test('an after-window short of the before-window: NOT_MEASURED', () => {
  const result = read(build({ after: AFTER.slice(0, 4), change: wider }));
  expect(result.verdict).toBe('NOT_MEASURED');
  expect(result.not_measured_because).toEqual([{ check: 'window', detail: 'after-window holds 4 of 5 full validations' }]);
  expect(result.signatures).toEqual(Object.fromEntries(Object.keys(result.signatures).map(key => [key, null])));
});

test('a full validation at the conversion step is in neither window', () => {
  const result = read(build({ after: AFTER, change: wider }), 9198);
  expect(result.windows).toMatchObject({ before: BEFORE, at_conversion_step_unused: [9198], after: AFTER.slice(1) });
  expect(result.verdict).toBe('SURVIVES');
  expect(result.validations.map(row => row.window)[5]).toBe('at the conversion step, in neither window, not used');
});

test('the first slot’s law not saved, or its re-measurement not reproduced: NOT_MEASURED', () => {
  const missing = read(build({ change: wider, firstFrame: false }));
  expect(missing.verdict).toBe('NOT_MEASURED');
  expect(missing.not_measured_because.length).toBe(9 * 5);
  expect(missing.not_measured_because[0]).toEqual({ check: 'first-slot relation law',
    detail: 'validation 8958 document 3: first_slot_relation_law not saved and call 1 not re-measured' });
  const moved = read(build({ change: wider, remeasured: (step, index, spec) => { if (step === 9006 && index === 4) spec.drawn = 4; } }));
  expect(moved.not_measured_because).toEqual([{ check: 'first-slot relation law',
    detail: 'validation 9006 document 4: the re-measured call 1 does not reproduce the saved one' }]);
  // A difference above the repeat's own and below the f32 tolerance passes and is printed; one above it does not.
  const near = read(build({ change: wider, remeasured: (step, index, spec) => { if (step === 9006 && index === 4) spec.log_p_shift = 1e-5; } }));
  expect(near.verdict).toBe('SURVIVES');
  expect(near.first_frame_remeasurement).toMatchObject({ f32_tolerance: 1e-4, tolerance: 1e-4 });
  expect(near.first_frame_remeasurement.repeat_difference).toBeCloseTo(5e-7, 9);
  expect(near.first_frame_remeasurement.largest_difference_between_saved_and_remeasured).toBeCloseTo(5e-6, 9);
  const shifted = read(build({ change: wider, remeasured: (step, index, spec) => { if (step === 9006 && index === 4) spec.log_p_shift = 1e-3; } }));
  expect(shifted.not_measured_because.length).toBe(1);
  expect(shifted.first_frame_remeasurement.largest_difference_between_saved_and_remeasured).toBeCloseTo(1e-3 / 2.001, 9);
});

test('where the re-measurement stands: pending, reproduced and not reproduced documents', () => {
  const state = fixture => { try { return firstFrame(fixture.run, 9162, fixture.out); } finally { rmSync(fixture.root, { recursive: true }); } };
  const none = state(build({ firstFrame: false }));
  expect(none).toMatchObject({ before: BEFORE, tolerance: null, repeat_difference: null });
  expect(none.documents.map(row => row.state)).toEqual(Array(5 * 12).fill('pending'));
  const done = state(build({ remeasured: (step, index, spec) => { if (step === 9054 && index === 7) spec.drawn = 4; } }));
  expect(done.tolerance).toBe(1e-4);
  expect(done.documents.filter(row => row.state !== 'reproduced').map(row => [row.step, row.index, row.state])).toEqual([[9054, 7, 'not reproduced']]);
});

test('a decoding setting that changes, or another point than the entry’s at 9102: NOT_MEASURED', () => {
  const warmer = read(build({ change: (step, index, spec) => { wider(step, index, spec); if (step === 9342) spec.temperature = 0.3; } }));
  expect(warmer.verdict).toBe('NOT_MEASURED');
  expect(warmer.not_measured_because[0].check).toBe('decoding settings');
  const other = read(build({ change: (step, index, spec) => { wider(step, index, spec); if (step === 9102 && index === 3) spec.complete = 4; } }));
  expect(other.not_measured_because).toEqual([{ check: 'known point', detail: 'labelled facts complete among terminal draws at 9102: 19, the entry records 18' }]);
});
