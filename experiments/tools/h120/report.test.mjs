// The validation-window reader on a synthetic run directory: every verdict, an incomplete window,
// a validation at the conversion step, the first slot's law missing, not reproduced or measured on
// another bundle, both known points, the cost-matched slot of a fact the cost matching left
// unplaced, the growth-free pair, and the validity checks on identities, windows and documents.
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
// The 46-fact document holds the entry's mix: 2 P131, 13 P161 and 31 P17; the others cycle.
const label = (index, fact) => index === 3 ? (fact < 2 ? 1 : fact < 15 ? 2 : 3) : 1 + fact % 3;
// Its first slot's EMPTY mass that puts the entry's 0.249 on P131 at the before-window's law.
const KNOWN_EMPTY = 1 - 0.249 / (0.8 + 0.2 * 2 / 46);
const span = entity => [10 * entity, 10 * entity + 5];

// One document's log. `spec`: complete facts among the draws, the law's weight on the label mix and
// its EMPTY mass, last-call right and wrong facts, the decoding temperature, whether the new binary
// wrote it, the manifest sha256 and max slots it ran under, and the parts a test changes.
function log(index, spec) {
  const facts = FACTS[index];
  const triples = Array.from({ length: facts }, (_, fact) => [fact, fact + 1, label(index, fact)]);
  const draw = (trajectory, slot, relation, subject, object) => JSON.stringify({ kind: 'terminal_slot', row: 0, trajectory, slot,
    temperature: spec.temperature, draw: { relation, subject, object } });
  const terminal = spec.no_terminal ? [] : [...triples.slice(0, spec.complete).map(([s, o, l], slot) => draw(0, slot, l, span(s), span(o))),
    draw(1, 0, 1, [1, 2], [3, 4]), draw(1, 1, 0, [null, null], [null, null]),
    ...(spec.complete ? [draw(2, 0, triples[0][2], span(0), span(1))] : [])];
  const mix = LABELS.map((_, l) => triples.filter(triple => triple[2] === l).length / facts);
  const law = LABELS.map((_, l) => l === 0 ? spec.empty : (1 - spec.empty) * ((1 - spec.toward) * (l === 1 ? 1 : 0) + spec.toward * mix[l]));
  const costMatched = spec.cost_matched ?? (fact => fact);
  const reveal = fact => Array(5).fill({ gold_probability: law[label(index, fact)], normalized_mass: 1, gold_is_unique_maximum: false });
  const call = number => ({ call: number, slots: 2, revealed_fields: 0, decoding_temperature: spec.temperature,
    targets: triples.map((entity_triple, fact) => ({ entity_triple, fixed: { slot: fact, log_p: -2 }, rematched: { slot: fact, log_p: -2 },
      ...(spec.written_new && fact !== spec.target_without_cost_matched
        ? { cost_matched: costMatched(fact) === null ? null : { slot: costMatched(fact), log_p: -2 } } : {}),
      relation_reveal: number === 1 && fact === 0 ? reveal(fact) : null })),
    fixed_assigned: 1, fixed_log_p_sum: -3, rematched_assigned: 1, rematched_log_p_sum: spec.written_new ? -4 : -2 - (spec.log_p_shift ?? 0),
    ...(spec.written_new ? { cost_matched_assigned: 1, cost_matched_log_p_sum: -2 - (spec.log_p_shift ?? 0), first_slot_relation_law: law, no_relation_label: 0 } : {}) });
  const step = (number, right, wrong, drawn) => ({ step: number, counts: [right, wrong, facts - right], emitted_slots: right + wrong, drawn_facts: drawn });
  const measurement = { index, id: `doc-${index}`, record_sha256: `hash-${index}`, max_slots: spec.max_slots, max_calls: 60, calls: 10, seconds_including_gold_diagnostics: 5,
    steps: [step(1, 0, 0, spec.drawn ?? 3), step(10, spec.right, spec.wrong, 5)],
    gold_likelihood: { labelled_facts: spec.labelled_facts ?? facts, calls: [call(1), call(10)], settled_calls: [call(4), call(10)] } };
  const cohort = { sha256: 'cohort', records: FACTS.map((_, i) => ({ source: 'redocred', language: 'en', id: `doc-${i}`, record_sha256: `hash-${i}` })) };
  return [...terminal, `NATIVE54_DOCUMENT_COST ${JSON.stringify({ manifest_sha256: spec.manifest, cohort, measurements: [measurement] })}`,
    'test result: ok. 1 passed'].join('\n') + '\n';
}

// A run directory with the before-window written by the earlier binary and re-measured under
// OUT/first-frame (with first-frame.sh's conversion record per validation), and `after`
// validations written by the new one. `change(step, index, spec)` edits one document's spec,
// `remeasured` its re-measurement's (returning false leaves it unmeasured), `conversion` the
// conversion record, `summary` the saved summary; `snapshot(step)` false leaves no snapshot kept.
function build({ before = BEFORE, after = AFTER.slice(0, 5), change = () => {}, firstFrame = true, remeasured = () => {}, conversion = () => {},
  summary = () => {}, snapshot = () => true, model = () => 'm' } = {}) {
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
  for (const step of [...before, ...after]) {
    const written_new = !BEFORE.includes(step);
    const frame = join(out, 'first-frame', String(step));
    for (const index of FACTS.keys()) {
      const spec = { complete: COMPLETE_BEFORE[index], toward: 0.2, empty: index === 3 ? KNOWN_EMPTY : 0.2, right: 1, wrong: 0, temperature: 0.1,
        written_new, manifest: `snapshot-${step}`, max_slots: 40 };
      change(step, index, spec);
      write(join(run, 'validation', String(step)), `slot-${index}.log`, index, spec);
      if (!written_new && firstFrame) {
        const again = { ...spec, written_new: true, manifest: `converted-${step}` };
        if (remeasured(step, index, again) === false) continue;
        write(frame, `document-${index}.log`, index, again);
        if (step === BEFORE[0] && index === 0) write(frame, 'repeat-0.log', 0, { ...again, log_p_shift: 1e-6 });
      }
    }
    if (!written_new && firstFrame) {
      const record = { source_manifest_sha256: `snapshot-${step}`, converted_manifest_sha256: `converted-${step}`, max_slots: 40 };
      conversion(step, record);
      mkdirSync(frame, { recursive: true }); writeFileSync(join(frame, 'conversion.json'), JSON.stringify(record));
    }
    const saved = { step, complete: true, seconds: 100, calls: 120 };
    summary(step, saved);
    writeFileSync(join(run, 'validation', String(step), 'summary.json'), JSON.stringify(saved));
    if (!snapshot(step)) continue;
    const shot = join(run, 'snapshots', String(step)); mkdirSync(shot, { recursive: true });
    writeFileSync(join(shot, 'manifest.json'), JSON.stringify({ format: 'bundle', phase: 2, optimizer_steps: step, relation_prior: 'prior',
      ablation_switches: { model: model(step), ...(written_new ? NEW : OLD) }, files: [] }));
    writeFileSync(join(shot, 'config.json'), JSON.stringify({ ontology: { labels: LABELS, no_relation: 'NO_RELATION' },
      guidance: { decoding_temperature: 0.1, readout_trajectories: 4, dependence_threshold: 0.05 } }));
  }
  return { root, run, out };
}
const read = (fixture, conversion = 9162) => { try { return report(fixture.run, conversion, fixture.out); } finally { rmSync(fixture.root, { recursive: true }); } };
const state = fixture => { try { return firstFrame(fixture.run, 9162, fixture.out); } finally { rmSync(fixture.root, { recursive: true }); } };
const afterStep = step => !BEFORE.includes(step);
// More labelled facts among the draws on every document, and a first-slot law nearer the label mix.
const wider = (step, index, spec) => { if (afterStep(step)) { spec.complete += 1; spec.toward = 0.6; } };
const at = (step, index, edit) => (s, i, spec) => { wider(s, i, spec); if (s === step && i === index) edit(spec); };

test('both signatures on their side and no guardrail against: SURVIVES', () => {
  const result = read(build({ change: wider }));
  expect(result.verdict).toBe('SURVIVES');
  expect(result.not_measured_because).toEqual([]);
  expect(result.windows).toMatchObject({ before: BEFORE, after: AFTER.slice(0, 5), at_conversion_step_unused: [] });
  const [coverage, distance] = Object.values(result.signatures);
  expect([coverage.before, coverage.after, coverage.estimate]).toEqual([18, 30, 12]);
  expect(coverage.interval.low).toBeGreaterThan(0);
  expect(distance.documents).toBe(9);
  expect(distance.interval.high).toBeLessThan(0);
  // The 46-fact document: all mass on P131 against a mix of 2, 13 and 31 of 46, moved 0.2 and 0.6 of the way.
  const law = step => result.validations.find(row => row.step === step).per_document[3].first_slot;
  expect(law(9102).distance_to_label_mix).toBeCloseTo(0.8 * 44 / 46, 9);
  expect(law(9198).distance_to_label_mix).toBeCloseTo(0.4 * 44 / 46, 9);
  expect([law(9102).source, law(9198).source]).toEqual(['first-frame re-measurement', 'validation log']);
  // Both known points are read and printed.
  expect(result.known_points.labelled_facts_complete_among_terminal_draws).toEqual({ step: 9102, read: 18, entry: 18 });
  expect(result.known_points.first_slot_relation_law).toMatchObject({ document: 3, relation: 'P131', entry_probability: '0.249',
    label_mix_counts: { P131: 2, P161: 13 } });
  expect(result.known_points.first_slot_relation_law.probability).toBeCloseTo(0.249, 9);
  // Draws: two trajectories repeat one fact, one draw is EMPTY, one matches no labelled fact.
  expect(result.validations[0].per_document[3].terminal).toMatchObject({ draws: 5, distinct_tuples: 4, labelled_facts_complete: 3 });
  // The cost-matched number spans both windows: the earlier logs' re-matched fields, the later logs' own.
  expect(result.validations[0].last_call.cost_matched_per_fact).toBe(2);
  expect(result.validations[5].last_call).toMatchObject({ cost_matched_per_fact: 2, rematched_per_fact: 4 });
  expect(result.readings.last_call_cost_matched_per_fact.estimate).toBe(0);
  // The growth-free pair shows fixed-target, re-matched and cost-matched; only the last is differenced.
  const pairOf = kind => [result.validations[0].growth_free_pair[kind], result.validations[5].growth_free_pair[kind]];
  expect(pairOf('fixed_target_per_fact')).toEqual([{ growth_free_call: 3, last_call: 3 }, { growth_free_call: 3, last_call: 3 }]);
  expect(pairOf('rematched_per_fact')).toEqual([{ growth_free_call: 2, last_call: 2 }, { growth_free_call: 4, last_call: 4 }]);
  expect(pairOf('cost_matched_per_fact')).toEqual([{ growth_free_call: 2, last_call: 2 }, { growth_free_call: 2, last_call: 2 }]);
  expect(result.readings.growth_free_call_cost_matched_per_fact.estimate).toBe(0);
  expect(result.readings.growth_free_pair_last_call_cost_matched_per_fact.estimate).toBe(0);
  // The relation of the fact the cost matching puts on the first slot.
  expect(result.validations.map(row => row.per_document[3].cost_matched_first_slot_relation)).toEqual(Array(10).fill('P131'));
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

test('a registered before-window validation not saved: NOT_MEASURED', () => {
  const result = read(build({ before: BEFORE.filter(step => step !== 9054), change: wider }));
  expect(result.verdict).toBe('NOT_MEASURED');
  expect(result.not_measured_because).toEqual([{ check: 'window', detail: 'before-window lacks the registered validations 9054' }]);
});

test('a window validation saved incomplete: NOT_MEASURED', () => {
  const result = read(build({ change: wider, summary: (step, saved) => { if (step === 9246) saved.complete = false; } }));
  expect(result.verdict).toBe('NOT_MEASURED');
  expect(result.not_measured_because).toEqual([{ check: 'window', detail: 'validation 9246 is incomplete' }]);
});

test('a full validation at the conversion step is in neither window', () => {
  const result = read(build({ after: AFTER, change: wider }), 9198);
  expect(result.windows).toMatchObject({ before: BEFORE, at_conversion_step_unused: [9198], after: AFTER.slice(1) });
  expect(result.verdict).toBe('SURVIVES');
  expect(result.validations.map(row => row.window)[5]).toBe('at the conversion step, in neither window, not used');
});

test('a bundle identity other than the migrated ones changes, or a snapshot is no longer kept: NOT_MEASURED', () => {
  const changed = read(build({ change: wider, model: step => step === 9294 ? 'another' : 'm' }));
  expect(changed.verdict).toBe('NOT_MEASURED');
  expect(changed.not_measured_because).toEqual([{ check: 'identities', detail: 'a bundle identity other than the migrated ones changes: model' }]);
  const missing = read(build({ change: wider, snapshot: step => step !== 9054 }));
  expect(missing.verdict).toBe('NOT_MEASURED');
  expect(missing.not_measured_because).toContainEqual({ check: 'identities', detail: 'no snapshot manifest and config kept for 9054' });
});

test('documents or labelled facts other than the entry names: NOT_MEASURED', () => {
  const result = read(build({ change: (step, index, spec) => { wider(step, index, spec); if (index === 0) spec.labelled_facts = 2; } }));
  expect(result.verdict).toBe('NOT_MEASURED');
  expect(result.not_measured_because).toEqual([{ check: 'documents',
    detail: '12 documents, 96 labelled facts, 10 multi-fact documents; the entry names 12, 95 and 9' }]);
  const once = read(build({ change: at(9246, 0, spec => { spec.labelled_facts = 2; }) }));
  expect(once.not_measured_because.map(reason => reason.check)).toContain('decoding settings');
  expect(once.not_measured_because.find(reason => reason.check === 'decoding settings').detail).toStartWith('documents changes');
});

test('a document without terminal_slot lines: NOT_MEASURED', () => {
  const result = read(build({ change: at(9150, 5, spec => { spec.no_terminal = true; }) }));
  expect(result.verdict).toBe('NOT_MEASURED');
  expect(result.not_measured_because).toEqual([{ check: 'terminal draws', detail: 'validation 9150 document 5: no terminal_slot line' }]);
});

test('the first slot’s law not saved, or its re-measurement not reproduced: NOT_MEASURED', () => {
  const missing = read(build({ change: wider, firstFrame: false }));
  expect(missing.verdict).toBe('NOT_MEASURED');
  expect(missing.not_measured_because.length).toBe(12 * 5);
  expect(missing.not_measured_because[3]).toEqual({ check: 'first-slot relation law',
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

test('a single-fact document not re-measured or not reproduced leaves the before-window NOT_MEASURED', () => {
  const moved = read(build({ change: wider, remeasured: (step, index, spec) => { if (step === 9006 && index === 0) spec.drawn = 4; } }));
  expect(moved.verdict).toBe('NOT_MEASURED');
  expect(moved.not_measured_because).toEqual([{ check: 'first-slot relation law',
    detail: 'validation 9006 document 0: the re-measured call 1 does not reproduce the saved one' }]);
  const unmeasured = read(build({ change: wider, remeasured: (step, index) => index !== 1 }));
  expect(unmeasured.verdict).toBe('NOT_MEASURED');
  expect(unmeasured.not_measured_because).toEqual(BEFORE.map(step => ({ check: 'first-slot relation law',
    detail: `validation ${step} document 1: first_slot_relation_law not saved and call 1 not re-measured` })));
});

test('the old log’s first-slot entry not reproduced by the re-measured law: NOT_MEASURED', () => {
  const result = read(build({ change: wider, remeasured: (step, index, spec) => { if (step === 9054 && index === 4) spec.toward = 0.3; } }));
  expect(result.verdict).toBe('NOT_MEASURED');
  expect(result.not_measured_because).toEqual([{ check: 'first-slot relation law',
    detail: 'validation 9054 document 4: the re-measured call 1 does not reproduce the saved one' }]);
  const checked = state(build({ remeasured: (step, index, spec) => { if (step === 9054 && index === 4) spec.toward = 0.3; } }))
    .documents.find(row => row.step === 9054 && row.index === 4);
  expect(checked.state).toBe('not reproduced');
  expect(checked.reproduction.real.map(row => [row.field.startsWith('first-slot law at relation 1'), row.equal])).toEqual([[false, true], [true, false]]);
});

test('a re-measurement on another bundle or max slots than the saved validation’s: NOT_MEASURED', () => {
  const otherSnapshot = read(build({ change: wider, conversion: (step, record) => { if (step === 9102) record.source_manifest_sha256 = 'replaced'; } }));
  expect(otherSnapshot.verdict).toBe('NOT_MEASURED');
  expect(otherSnapshot.not_measured_because).toEqual(FACTS.map((_, index) => ({ check: 'first-slot relation law',
    detail: `validation 9102 document ${index}: the re-measurement did not run on the bundle and settings the saved validation used (snapshot manifest sha256 the saved validation used)` })));
  const otherSlots = read(build({ change: wider, remeasured: (step, index, spec) => { if (step === 8958 && index === 7) spec.max_slots = 41; } }));
  expect(otherSlots.not_measured_because).toEqual([{ check: 'first-slot relation law',
    detail: 'validation 8958 document 7: the re-measurement did not run on the bundle and settings the saved validation used (max_slots)' }]);
  const where = state(build({ remeasured: (step, index, spec) => { if (step === 8958 && index === 7) spec.max_slots = 41; } }));
  expect(where.documents.filter(row => row.state !== 'reproduced').map(row => [row.step, row.index, row.state])).toEqual([[8958, 7, 'another bundle or setting']]);
  expect(where.validations[0]).toEqual({ step: 8958, manifest_sha256: ['snapshot-8958'], max_slots: [40] });
});

test('the fact the cost matching puts on the first slot: a fact it leaves unplaced is not read as training’s', () => {
  // On the later logs the cost matching leaves fact 0 (P131) unplaced and puts fact 2 (P161) on slot 0;
  // training's placement keeps fact 0 there.
  const result = read(build({ change: (step, index, spec) => { wider(step, index, spec);
    if (afterStep(step) && index === 3) spec.cost_matched = fact => fact === 0 ? null : fact === 2 ? 0 : fact; } }));
  expect(result.verdict).toBe('SURVIVES');
  expect(result.validations.map(row => row.per_document[3].cost_matched_first_slot_relation)).toEqual([...Array(5).fill('P131'), ...Array(5).fill('P161')]);
  // A call with the cost-matched field on some targets only is neither form and is not read.
  const mixed = read(build({ change: at(9294, 4, spec => { spec.target_without_cost_matched = 3; }) }));
  expect(mixed.verdict).toBe('NOT_MEASURED');
  expect(mixed.not_measured_because).toEqual([{ check: 'cost-matched fields',
    detail: 'validation 9294 document 4: cost-matched fields on some targets only at calls 1, 10, 4, 10' }]);
});

test('where the re-measurement stands: pending, reproduced and not reproduced documents', () => {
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
  const other = read(build({ change: at(9102, 3, spec => { spec.complete = 4; }) }));
  expect(other.not_measured_because).toEqual([{ check: 'known point', detail: 'labelled facts complete among terminal draws at 9102: 19, the entry records 18' }]);
  // Reading (2)'s point: the first slot's P131 entry on the 46-fact document at 9102.
  const otherLaw = read(build({ change: at(9102, 3, spec => { spec.empty = 0.5; }) }));
  expect(otherLaw.not_measured_because).toEqual([{ check: 'known point', detail: 'first slot\'s law on the 46-fact document at 9102: P131 0.404 '
    + 'with label mix {"P131":2,"P161":13}; the entry records 0.249 with {"P131":2,"P161":13}' }]);
});
