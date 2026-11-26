// replay.mjs on a synthetic look directory (one document, two trajectories); no real file is read.
import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decide, h070TotalCountLogMasses, levelMassBeyondCapacity, levelPosteriorLaw, nbFromMasses, priorMassBeyondCapacity, restrictedPriorLaw } from './reference.mjs';
import { load, replay } from './replay.mjs';

const MAX = 20, TEXT = 'x'.repeat(500);
// Per trajectory: [level, slots, empty_mass, stalled, U] per call; the last state of each is futile.
const PATHS = [
  [[1, 0, 0, 0, 0], [0.6, 2, 0.4, 0, 30], [0.05, 6, 1.2, 0, 12], [0.002, 9, 2.0, 0, 9], [0.001, 9, 2.0, 2, 9]],
  [[1, 0, 0, 0, 0], [0.7, 1, 0.2, 0, 40], [0.3, 3, 0.5, 1, 20], [0.3, 3, 0.5, 2, 20]],
];
const UNIFORMS = [[0.11, 0.42, 0.63, 0.94], [0.25, 0.5, 0.75, 0.05]];

function world({ corrupt = false } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'h108-replay-'));
  const masses = h070TotalCountLogMasses('redocred', 'en', Buffer.byteLength(TEXT), MAX);
  const steps = new Map(), openings = [], pressure = [];
  PATHS.forEach((path, trajectory) => path.forEach(([level, slots, empty, stalled, u], call) => {
    const nHat = Math.round(slots - empty), remaining = MAX - slots;
    const state = { uniforms: UNIFORMS[(call + trajectory) % 2], nHat, existingSlots: slots, maxSlots: MAX, level, contentChange: u, stalled, atCallCap: false };
    const law = restrictedPriorLaw(masses, nHat, remaining), d = decide(law, state, priorMassBeyondCapacity(masses, nHat, remaining));
    const trace = { trajectory, level, n_hat: nHat, existing_slots: slots, max_slots: MAX, count_uniforms: state.uniforms, content_change: u, stalled,
      at_call_cap: false, capacity_reached: remaining === 0, prior_probabilities: law, prior_count_draws: d.draws, prior_expected_f1: d.expectedF1,
      prior_tail_cut: d.tailCut, prior_kind: d.kind, prior_openings: d.openings, prior_next_level: d.nextLevel,
      prior_executed_openings: d.executed.openings, prior_executed_next_level: d.executed.nextLevel,
      prior_mass_beyond_capacity: priorMassBeyondCapacity(masses, nHat, remaining),
      kind: d.kind, tail_cut: d.tailCut, openings: d.openings, next_level: d.nextLevel, executed_openings: d.executed.openings, executed_next_level: d.executed.nextLevel };
    if (corrupt && call === 1 && trajectory === 0) trace.prior_count_draws = [0, 0, 0, 0];
    if (!steps.has(call)) steps.set(call, []);
    steps.get(call).push(trace);
    openings.push({ call, line: { kind: 'extract_opening', call, trajectory, slots, n_hat: nHat, empty_mass: empty, level, u, stalled } });
    pressure.push({ call: call + 1, trajectory, missing: 30 - call - trajectory });
  }));
  const report = { modes: { proposed_entities: { documents: [{ id: 'Doc', source: 'redocred', language: 'en', record_sha256: 'r',
    diffusion: { trusted_count: 30, pressure }, refinement: { steps: [...steps.entries()].map(([call, traces]) => ({ step: call + 1, pressure: traces })) } }] } } };
  mkdirSync(join(dir, 'chunk-1'));
  writeFileSync(join(dir, 'chunk-1', 'report.json'), JSON.stringify(report));
  const calls = Math.max(...PATHS.map(p => p.length));
  const lines = [];
  for (let call = 0; call < calls; call++) {
    for (const o of openings.filter(o => o.call === call)) lines.push(JSON.stringify(o.line));
    lines.push(JSON.stringify({ kind: 'extract_readout', call, document: 'Doc', pooled: [] }));
  }
  writeFileSync(join(dir, 'chunk-1', 'eval.err'), lines.join('\n') + '\n');
  writeFileSync(join(dir, 'records.jsonl'), JSON.stringify({ id: 'Doc', text: TEXT }) + '\n');
  return { dir, masses };
}

test('reproduces the archived prior decisions, pairs both arms on every state and finds each first zero cut', () => {
  const w = world();
  const result = replay(load(w.dir, join(w.dir, 'records.jsonl')));
  expect(result.validity.reproduced).toBe(true);
  expect(result.states_checked).toBe(PATHS.flat().length);
  const doc = result.documents[0], nb = nbFromMasses(w.masses);
  PATHS.forEach((path, trajectory) => {
    const t = doc.trajectories[trajectory];
    expect(t.rows.length).toBe(path.length);
    // Independent first zero cut per arm, among states before futility.
    const first = arm => {
      for (const [call, [level, slots, empty, stalled, u]] of path.entries()) {
        if (stalled >= 2) return null;
        const nHat = Math.round(slots - empty), remaining = MAX - slots;
        const state = { uniforms: UNIFORMS[(call + trajectory) % 2], nHat, existingSlots: slots, maxSlots: MAX, level, contentChange: u, stalled, atCallCap: false };
        const law = arm === 'control' ? restrictedPriorLaw(w.masses, nHat, remaining) : levelPosteriorLaw(nb, slots - empty, level, remaining);
        const d = decide(law, state, arm === 'control' ? priorMassBeyondCapacity(w.masses, nHat, remaining) : levelMassBeyondCapacity(nb, slots - empty, level, remaining));
        if (d.tailCut === 0) return { call, missing: 30 - call - trajectory, u };
      }
      return null;
    };
    for (const arm of ['control', 'treatment']) {
      const expected = first(arm), got = t[`${arm}_crossing`];
      expect(got === null ? null : { call: got.call, missing: got.missing, u: got.u }).toEqual(expected);
    }
    if (t.treatment_only) expect(t.treatment_crossing.control_on_same_state.tail_cut).toBeGreaterThan(0);
  });
  // The low level of trajectory 0's third state drives the new baseline's cut to zero; the old one keeps cutting.
  expect(doc.trajectories[0].treatment_crossing?.call).toBe(2);
  expect(doc.trajectories[0].control_crossing).toBe(null);
  expect(result.totals.treatment_only_crossings).toBeGreaterThan(0);
});

test('a state whose archived prior decision differs is reported, not passed', () => {
  const w = world({ corrupt: true });
  const result = replay(load(w.dir, join(w.dir, 'records.jsonl')));
  expect(result.validity.reproduced).toBe(false);
  expect(result.validity.problems).toEqual([{ document: 'Doc', call: 1, trajectory: 0, fields: ['prior_count_draws'] }]);
});

test('an opening line that disagrees with its pressure trace stops the replay', () => {
  const w = world();
  const err = join(w.dir, 'chunk-1', 'eval.err');
  writeFileSync(err, readFileSync(err, 'utf8').replace('"slots":2,', '"slots":3,'));
  expect(() => replay(load(w.dir, join(w.dir, 'records.jsonl')))).toThrow(/disagree/);
});
