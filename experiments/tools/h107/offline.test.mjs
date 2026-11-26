// Synthetic inputs only; no model output is read.
import { expect, test } from 'bun:test';
import { offlineReading, sha256 } from './offline.mjs';

const G = Math.fround(0.1);
// Two documents. doc-a: trajectories 0 and 1 stop jointly at call 2, 2 and 3 stop at call 1 while 0 and 1 continue
// (off-joint). doc-b: all four stop jointly at call 1. Every stopped trajectory has two slots at its stop.
const records = [
  { id: 'doc-a', source: 'redocred', language: 'en', text: 'Alpha Beta Gamma',
    entities: [{ id: 0, mentions: [{ start: 0, end: 5 }] }, { id: 1, mentions: [{ start: 6, end: 10 }] }, { id: 2, mentions: [{ start: 11, end: 16 }] }] },
  { id: 'doc-b', source: 'redocred', language: 'en', text: 'Delta Echo',
    entities: [{ id: 0, mentions: [{ start: 0, end: 5 }] }, { id: 1, mentions: [{ start: 6, end: 10 }] }] },
];
const recordLines = records.map(r => JSON.stringify(r));
const hashes = recordLines.map(sha256);
const trusted = { version: 1, records: [{ record_sha256: hashes[0], facts: [[0, 1, 'P1'], [1, 2, 'P2']] }, { record_sha256: hashes[1], facts: [[0, 1, 'P3']] }] };

function slot(trajectory, slot, hidden, pGamma, pUnit, drawn, extra = {}) {
  return { kind: 'terminal_slot', trajectory, row: trajectory, slot, hidden: [hidden, true, true, true, true],
    p_no_relation: pGamma, temperature: G, unit: { p_no_relation: pUnit, above_1pct: [], mass_below_1pct: 0 },
    draw: { relation: drawn ? 5 : 0, subject: [null, null], object: [null, null] }, ...extra };
}
const opening = (call, trajectory, terminal, slots = 2) => ({ kind: 'extract_opening', call, trajectory, slots, newborns: 0, terminal });

function world(mutate = {}) {
  const a = [
    opening(0, 0, false), opening(0, 1, false), opening(0, 2, false), opening(0, 3, false),
    opening(1, 0, false), opening(1, 1, false), opening(1, 2, true), opening(1, 3, true),
    slot(2, 0, true, 0.99, 0.4, false), slot(2, 1, false, 0.2, 0.2, true),
    slot(3, 0, true, 0.95, 0.5, false), slot(3, 1, true, 0.9, 0.9, false),
    { kind: 'extract_readout', document: 'doc-a', call: 1, pooled: [] },
    opening(2, 0, true), opening(2, 1, true),
    slot(0, 0, true, 0.999, 0.3, false), slot(0, 1, true, 0.8, 0.6, true),
    slot(1, 0, true, 0.7, 0.7, false), slot(1, 1, false, 1, 1, false),
    { kind: 'extract_readout', document: 'doc-a', call: 2, pooled: [
      [[0, 5], 'P1', [6, 10], 0.5, true, true],     // right (0,1,P1)
      [[6, 10], 'P2', [11, 16], 0.25, true, false], // right (1,2,P2), pooled only
      [[0, 5], 'P9', [11, 16], 0.25, true, false],  // wrong
      [[0, 4], 'P1', [6, 10], 0.25, true, false],   // unjudged (no exact mention)
      [[0, 5], 'P1', [6, 10], 0.25, false, false],  // not legal
    ] },
  ];
  const b = [
    opening(0, 0, false), opening(0, 1, false), opening(0, 2, false), opening(0, 3, false),
    opening(1, 0, true), opening(1, 1, true), opening(1, 2, true), opening(1, 3, true),
    ...[0, 1, 2, 3].flatMap(t => [slot(t, 0, true, 0.6, 0.5, false), slot(t, 1, true, 0.6, 0.6, false)]),
    { kind: 'extract_readout', document: 'doc-b', call: 1, pooled: [[[0, 5], 'P3', [6, 10], 0.25, true, false]] },
  ];
  const log = (mutate.log ?? (x => x))([...a, ...b]).map(o => JSON.stringify(o)).join('\n') + '\n';
  const report = { modes: { proposed_entities: { documents: [
    { id: 'doc-a', source: 'redocred', record_sha256: hashes[0], diffusion: { steps: [{ step: 1, counts: [0, 0, 2] }, { step: 2, counts: [mutate.tp ?? 1, 0, 1] }] } },
    { id: 'doc-b', source: 'redocred', record_sha256: hashes[1], diffusion: { steps: [{ step: 1, counts: [0, 0, 1] }] } },
  ] } } };
  const inputs = { logText: log, reportText: JSON.stringify(report), recordLines: mutate.recordLines ?? recordLines, trustedText: JSON.stringify(trusted) };
  const pins = { log: sha256(inputs.logText), report: sha256(inputs.reportText), trusted: sha256(inputs.trustedText), records: hashes, ...(mutate.pins ?? {}) };
  return offlineReading(inputs, pins);
}
const close = (x, y) => expect(Math.abs(x - y)).toBeLessThan(1e-9);

test('sums P_gamma(E) - P_1(E) on hidden relations, joint and off-joint stops apart', () => {
  const r = world();
  expect(r.status).toBe('MEASURED');
  const [a, b] = r.documents;
  expect(a.trajectories).toEqual({ 0: { stop_call: 2, joint: true, terminal_slots: 2 }, 1: { stop_call: 2, joint: true, terminal_slots: 2 },
    2: { stop_call: 1, joint: false, terminal_slots: 2 }, 3: { stop_call: 1, joint: false, terminal_slots: 2 } });
  // joint: (0.999-0.3) + (0.8-0.6) + (0.7-0.7); trajectory 1 slot 1 has a revealed relation.
  close(a.joint.expected_additional_positives, 0.699 + 0.2 + 0);
  expect(a.joint.eligible_hidden_relation).toBe(3); expect(a.joint.revealed_relation).toBe(1); expect(a.joint.archived_positive_draws).toBe(1);
  // off-joint: (0.99-0.4) + (0.95-0.5) + (0.9-0.9); trajectory 2 slot 1 is revealed.
  close(a.off_joint.expected_additional_positives, 0.59 + 0.45 + 0);
  close(a.off_joint.expected_positives_unit, 0.6 + 0.5 + 0.1);
  expect(a.off_joint.revealed_relation).toBe(1);
  close(b.joint.expected_additional_positives, 4 * 0.1); expect(b.off_joint.trajectories).toBe(0);
  close(r.totals.expected_additional_positives, 0.899 + 1.04 + 0.4);
});

test('scores pooled legal and emitted facts strictly', () => {
  const [a, b] = world().documents;
  expect(a.pooled_legal).toEqual({ facts: 4, right: 2, wrong: 1, mixed: 0, unjudged: 1, distinct_gold: 2 });
  expect(a.emitted).toEqual({ facts: 1, right: 1, wrong: 0, mixed: 0, unjudged: 0, distinct_gold: 1 });
  expect(b.pooled_legal.distinct_gold).toBe(1); expect(b.emitted.facts).toBe(0);
});

const fails = (mutate, pattern) => { const r = world(mutate); expect(r.status).toBe('NOT_MEASURED'); expect(r.problems.join('\n')).toMatch(pattern); expect(r.documents).toBeUndefined(); };

test('a (trajectory, slot) logged twice fails closed', () => fails({ log: l => [...l.slice(0, 9), l[8], ...l.slice(9)] }, /logged twice/));
test('a missing terminal slot fails closed', () => fails({ log: l => l.filter((o, i) => i !== 8) }, /logs 1 terminal slots against 2/));
test('a terminal slot of a trajectory without a terminal opening fails closed', () =>
  fails({ log: l => l.map(o => (o.kind === 'terminal_slot' && o.trajectory === 3 && o.slot === 1 && o.p_no_relation === 0.9 ? { ...o, trajectory: 7 } : o)) }, /trajectory 7, which has no terminal/));
test('a slot without a trajectory fails closed', () =>
  fails({ log: l => l.map((o, i) => (i === 8 ? (({ trajectory, ...rest }) => rest)(o) : o)) }, /lacks a required field/));
test('a temperature other than 0.1 fails closed', () => fails({ log: l => l.map((o, i) => (i === 8 ? { ...o, temperature: 1 } : o)) }, /logs temperature 1/));
test('fewer than four stopped trajectories fail closed', () => fails({ log: l => l.filter((o, i) => i !== 7) }, /not 0-3/));
test('a repeated extract_opening fails closed', () => fails({ log: l => [l[0], ...l] }, /extract_opening \(call 0, trajectory 0\) twice/));
test('emitted gold differing from the report fails closed', () => fails({ tp: 2 }, /differs from the report's last-call right count/));
test('an unpinned record line fails closed', () => fails({ recordLines: [recordLines[0], recordLines[1] + ' '] }, /not one of the pinned records/));
test('a changed input hash fails closed', () => fails({ pins: { log: '0'.repeat(64) } }, /eval.err differs/));
