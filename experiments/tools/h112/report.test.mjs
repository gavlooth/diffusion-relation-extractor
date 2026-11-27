// Synthetic checks of report.mjs (no real look output is read).
import { expect, test } from 'bun:test';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { byDocument, stopKind, trajectoryReading, tier2 } from './report.mjs';

const opening = (call, trajectory, o = {}) => ({ kind: 'extract_opening', call, trajectory, slots: 4, empty_mass: 1, n_hat: 3, mu: 2, c_star: 1, u: 3,
  stalled: 0, decision: 'Open', newborns: 1, terminal: false, cap_terminal: false, capacity_reached: false, p_zero: 0.1, ...o });
const slot = (trajectory, hidden, draw) => ({ kind: 'terminal_slot', trajectory, row: trajectory, hidden, draw });
const factDraw = (r, s, o) => ({ relation: r, subject: [s, s + 1], object: [o, o + 1] });
const empty = { relation: 0, subject: [null, null], object: [null, null] };
const readout = (document, call) => ({ kind: 'extract_readout', document, call });
const revealed = [false, false, false, false, false], hidden = [true, true, true, true, true];

test('stop kinds follow the terminal line', () => {
  expect(stopKind(null)).toBe('none by the deadline');
  expect(stopKind(opening(5, 0, { decision: 'NaturalStop', terminal: true, stalled: 2 }))).toBe('futility');
  expect(stopKind(opening(5, 0, { decision: 'NaturalStop', terminal: true, stalled: 1, c_star: 0, u: 0.2 }))).toBe('natural');
  expect(stopKind(opening(5, 0, { cap_terminal: true, terminal: true }))).toBe('call_cap');
});

test('lines go to the next readout document; duplicates and reveal shares count per trajectory', () => {
  const log = [opening(0, 0), opening(1, 0, { c_star: 0, decision: 'Continue' }),
    opening(2, 0, { c_star: 0, decision: 'NaturalStop', terminal: true, u: 0.1, stalled: 0 }),
    slot(0, revealed, factDraw(3, 1, 7)), slot(0, revealed, factDraw(3, 1, 7)), slot(0, hidden, empty), readout('A', 2),
    opening(0, 0, { decision: 'NaturalStop', terminal: true, stalled: 2 }), slot(0, hidden, factDraw(1, 1, 2)), readout('B', 0)];
  const groups = byDocument(log);
  expect(groups.get('A').opening.length).toBe(3);
  expect(groups.get('B').terminal.length).toBe(1);
  const a = trajectoryReading(groups.get('A').opening, groups.get('A').terminal);
  expect(a).toMatchObject({ kind: 'natural', first_cease_call: 1, stop_call: 2, slots_at_stop: 3, fully_revealed: 2, fully_hidden: 1,
    fact_slots: 2, distinct_facts: 1, duplicate_fact_slots: 1, ceased_before_futility: true });
  expect(a.after_cease.map(c => c.call)).toEqual([1, 2]);
  expect(a.by_call[0].n).toBe(3);
  const b = trajectoryReading(groups.get('B').opening, groups.get('B').terminal);
  expect(b).toMatchObject({ kind: 'futility', first_cease_call: null, ceased_before_futility: false });
});

test("a deadline document's lines after its last readout stay with it, not the next document", () => {
  const log = [opening(0, 0), readout('A', 0), opening(1, 0), readout('A', 1), opening(2, 0, { slots: 9 }),
    opening(0, 0), opening(1, 0, { decision: 'NaturalStop', terminal: true, stalled: 2 }), slot(0, hidden, empty), readout('B', 1)];
  const groups = byDocument(log);
  expect(groups.get('A').opening.map(l => l.call)).toEqual([0, 1, 2]);
  expect(groups.get('B').opening.map(l => l.call)).toEqual([0, 1]);
  expect(trajectoryReading(groups.get('B').opening, groups.get('B').terminal).kind).toBe('futility');
  expect(trajectoryReading(groups.get('A').opening, groups.get('A').terminal).kind).toBe('none by the deadline');
});

// A look directory: treatment over docs, control over its docs; `deadline` lists control documents ended by their deadline.
function look({ treatmentDeadline = [], controlDeadline = [], better = true } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'h112-report-'));
  const docs = ['T', 'G', 'O', 'C', 'S'], short = docs.slice(1);
  const arm = (name, ids, deadlines, natural) => {
    const dir = join(root, name); mkdirSync(dir, { recursive: true });
    const log = [], documents = [];
    ids.forEach((id, k) => {
      for (const t of [0, 1]) {
        const stop = deadlines.includes(id) ? opening(3, t) : opening(3, t, { decision: 'NaturalStop', terminal: true,
          stalled: natural ? 0 : 2, c_star: natural ? 0 : 2, u: natural ? 0.1 : 5 });
        log.push(opening(0, t), opening(1, t, { c_star: natural ? 0 : 1 }), stop);
        if (!deadlines.includes(id)) log.push(slot(t, natural ? revealed : hidden, factDraw(k, 1, 2)), slot(t, hidden, factDraw(k, 1, 2)));
      }
      log.push(readout(id, 3));
      documents.push({ id, seconds: 10 + k, diffusion: { termination: deadlines.includes(id) ? 'deadline' : natural ? 'natural_stop' : 'futility_stop', calls: 4,
        steps: [{ counts: [k, 1, 5] }, { counts: [k + (natural ? 1 : 0), 1, 5 - (natural ? 1 : 0)], emitted_slots: 3, unjudged_slots: 0 }] } });
    });
    writeFileSync(join(dir, 'eval.err'), log.map(l => JSON.stringify(l)).join('\n') + '\n');
    writeFileSync(join(dir, 'report.json'), JSON.stringify({ modes: { proposed_entities: { gold_likelihood: 'not_measured', documents } } }));
    writeFileSync(join(dir, 'run.json'), JSON.stringify({ exit: 0, seconds: 50, timed_out: false }));
  };
  arm('treatment', docs, treatmentDeadline, better);
  arm('control', short, controlDeadline, false);
  const saved = join(root, 'saved.err');
  writeFileSync(saved, [opening(0, 0), opening(1, 0), readout('T', 1)].map(l => JSON.stringify(l)).join('\n') + '\n');
  writeFileSync(join(root, 'manifest.json'), JSON.stringify({ treatment_documents: docs, control_documents: short, control_saved: { T: saved } }));
  return root;
}

test('the saved Tartu control is table only and censored; four pairs show the signature', () => {
  const result = tier2(look());
  expect(result.paired_documents).toEqual(['G', 'O', 'C', 'S']);
  expect(result.censored.map(c => c.id)).toEqual(['T']);
  expect(result.documents[0].control.cross_run).toBe(true);
  expect(result.verdict).toBe('SIGNATURE_SHOWN');
  expect(result.signature.trajectory_natural_stop_share).toBe('up');
  expect(result.implementation.trajectory_openings_ceased_before_futility_share).toBe(1);
  expect(result.intervals.duplicate_fact_slot_share.difference).toBe(0);
  expect(result.harm).toEqual([]);
});

test('a control deadline leaves the pairs; a treatment deadline makes the look not evaluable', () => {
  const censored = tier2(look({ controlDeadline: ['O'] }));
  expect(censored.paired_documents).toEqual(['G', 'C', 'S']);
  expect(censored.censored.map(c => c.id).sort()).toEqual(['O', 'T']);
  const stopped = tier2(look({ treatmentDeadline: ['G'] }));
  expect(stopped.verdict).toBe('NOT_EVALUABLE');
  expect(stopped.prediction_1_failed_by_deadline).toBe(true);
  expect(stopped.harm).toBe(null);
});

test('no difference in either signature reads as no effect', () => {
  expect(tier2(look({ better: false })).verdict).toBe('NO_EFFECT');
});
