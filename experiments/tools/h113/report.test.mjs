// Synthetic checks of report.mjs and summary.mjs (no real look output is read).
import { expect, test } from 'bun:test';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { stopReading, terminalBurden, tier2, tier3, trajectoryReading } from './report.mjs';
import { REQUIRED, summary } from './summary.mjs';

const opening = (call, trajectory, o = {}) => ({ kind: 'extract_opening', call, trajectory, slots: 2, empty_mass: 1, n_hat: 1, mu: 1, c_star: 1, u: 3,
  decision: 'Open', newborns: 1, level: 1, terminal: false, cap_terminal: false, capacity_reached: false, p_zero: 0.1, lowest_hidden: 0.5, ...o });
const stop = (call, trajectory, o = {}) => opening(call, trajectory, { c_star: 0, decision: 'NaturalStop', terminal: true, newborns: 0, ...o });
const slot = (trajectory, hidden, draw) => ({ kind: 'terminal_slot', trajectory, row: trajectory, hidden, draw });
const fact = (r, s, o) => ({ relation: r, subject: [s, s + 1], object: [o, o + 1] });
const empty = { relation: 0, subject: [null, null], object: [null, null] };
const readout = (document, call) => ({ kind: 'extract_readout', document, call });
const reveal = (document, call, trajectory, o = {}) => ({ kind: 'reveal_call', document, call, trajectory, held: [], selected: [[0, 0, 1], [0, 1, 1]],
  evicted: [[0, 0]], candidates: 4, deferred: 2, returned_changed: 1, returned_same: 2, ...o });
const H = [true, true, true, true, true], R = [false, false, false, false, false];

test('terminal burden counts the relation alone for EMPTY and all five fields for a fact', () => {
  const b = terminalBurden([slot(0, [false, true, true, true, true], empty), slot(0, [true, false, false, true, true], fact(3, 1, 4)), slot(0, H, empty)]);
  expect(b).toMatchObject({ realized: 7, hidden: 4, fact_realized: 5, fact_hidden: 3, empty_realized: 2, empty_hidden: 1 });
  expect(b.share).toBeCloseTo(4 / 7);
  expect(terminalBurden([]).share).toBeNull();
});

test('exit labels and triggers', () => {
  expect(stopReading(null, 'package')).toEqual({ exit: 'deadline', trigger: 'none by the deadline' });
  expect(stopReading(stop(4, 0, { cap_terminal: true }), 'package').exit).toBe('call_cap');
  expect(stopReading(stop(4, 0, { capacity_reached: true }), 'parent').exit).toBe('capacity');
  expect(stopReading(stop(4, 0), 'package')).toEqual({ exit: 'natural_stop', trigger: 'schedule' });
  expect(stopReading(stop(4, 0, { lowest_hidden: null }), 'package').trigger).toBe('schedule, nothing hidden');
  expect(stopReading(stop(4, 0, { stalled: 2 }), 'parent').trigger).toBe('patience');
  expect(stopReading(stop(4, 0, { stalled: 1, u: 0.2 }), 'h112').trigger).toBe('c* = 0 and U < 1/2');
});

test('zero cuts, reveal counts and duplicates per trajectory', () => {
  const t = trajectoryReading([opening(0, 0), opening(1, 0, { c_star: 0, decision: 'Continue' }), opening(2, 0, { c_star: 2 }), stop(3, 0)],
    [slot(0, R, fact(2, 1, 5)), slot(0, R, fact(2, 1, 5)), slot(0, [false, true, true, true, true], empty)],
    [reveal('A', 0, 0), reveal('A', 1, 0, { evicted: [] })], 'package');
  expect(t).toMatchObject({ first_zero_cut_call: 1, zero_cut_calls: 2, positive_cuts_after_first_zero: 1, commits: 4, evictions: 1,
    commits_minus_evictions: 3, returned_changed: 2, returned_same: 4, fact_slots: 2, distinct_facts: 1, duplicate_fact_slots: 1, exit: 'natural_stop' });
  expect(t.burden.share).toBe(0);
});

// One arm's files: per document a hidden share for trajectory 0 (1 - revealed) and one fact; `deadline` documents end
// without a stopping line; `gold` adds loss_stages targets.
function arm(dir, ids, { shareOf, deadline = [], stalled = 0, last = () => [2, 1, 3], gold = null, termination = 'natural_stop' }) {
  mkdirSync(dir, { recursive: true });
  const log = [], documents = [], stages = [];
  for (const id of ids) {
    const hiddenFields = shareOf(id);
    log.push(reveal(id, 0, 0), opening(0, 0));
    if (!deadline.includes(id)) log.push(stop(1, 0, { stalled }), slot(0, [...Array(5)].map((_, i) => i < hiddenFields), fact(4, 1, 7)));
    log.push(readout(id, 1));
    documents.push({ id, seconds: 10, diffusion: { termination: deadline.includes(id) ? 'deadline' : termination, calls: 2,
      steps: [{ counts: [1, 0, 4] }, { counts: last(id), emitted_slots: 3, unjudged_slots: 0 }], settled_steps: [{ counts: [2, 1, 3] }, { counts: last(id) }] } });
    if (gold) stages.push({ id, gold_likelihood: { calls: [1, 2].map(call => ({ call, targets: [{ entity_triple: [0, 1, 2], fixed: { log_p: gold(id, call) }, rematched: { log_p: gold(id, call) } },
      { entity_triple: [1, 2, 3], fixed: null, rematched: null }] })) } });
  }
  writeFileSync(join(dir, 'eval.err'), log.map(l => JSON.stringify(l)).join('\n') + '\n');
  writeFileSync(join(dir, 'report.json'), JSON.stringify({ gold_likelihood: gold ? 'measured' : 'not measured', memory: {},
    modes: { proposed_entities: { documents, loss_stages: { documents: stages } } } }));
  writeFileSync(join(dir, 'run.json'), JSON.stringify({ exit: 0, timed_out: false }));
}
const IDS = ['a', 'b', 'c', 'd', 'e'];
const sha = path => createHash('sha256').update(require('node:fs').readFileSync(path)).digest('hex');

function look2({ packageShare = () => 1, parentShare = () => 5, packageOptions = {}, packageLast } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'h113-')), archive = mkdtempSync(join(tmpdir(), 'h113-archive-'));
  arm(join(root, 'package'), IDS, { shareOf: packageShare, last: packageLast, ...packageOptions });
  arm(join(archive, 'parent'), IDS, { shareOf: parentShare, stalled: 2, termination: 'futility_stop' });
  arm(join(archive, 'h112'), IDS, { shareOf: parentShare, stalled: 2, termination: 'futility_stop' });
  const pin = n => ({ report: join(archive, n, 'report.json'), log: join(archive, n, 'eval.err'),
    report_sha256: sha(join(archive, n, 'report.json')), log_sha256: sha(join(archive, n, 'eval.err')) });
  writeFileSync(join(root, 'manifest.json'), JSON.stringify({ documents: IDS, parent: pin('parent'), h112: pin('h112') }));
  return root;
}

test('tier 2: a wholly lower share with no adverse guardrail shows the signature', () => {
  const r = tier2(look2());
  expect(r.verdict).toBe('SIGNATURE_SHOWN');
  expect(r.primary.intervals.terminal_realized_field_share.difference).toBeCloseTo(-0.8);
  expect(r.implementation.package_patience_stops_zero).toBe(true);
  expect(r.documents[0].parent.triggers).toEqual({ patience: 1 });
});

test('tier 2: a wholly adverse guardrail, a package deadline, a crossing share and a patience stop', () => {
  expect(tier2(look2({ packageLast: () => [2, 3, 3] })).verdict).toBe('SIGNATURE_WITH_HARM');
  expect(tier2(look2({ packageOptions: { deadline: ['c'] } })).verdict).toBe('INCOMPLETE');
  expect(tier2(look2({ packageShare: id => (id === 'a' || id === 'b' ? 5 : 0), parentShare: () => 2 })).verdict).toBe('NO_EFFECT');
  expect(tier2(look2({ packageOptions: { stalled: 2 } })).verdict).toBe('IMPLEMENTATION_CHECK_FAILED');
  expect(tier2(look2({ packageOptions: { termination: 'futility_stop' } })).verdict).toBe('IMPLEMENTATION_CHECK_FAILED');
});

test('tier 2: an archived file that differs from its pin makes the look incomplete', () => {
  const root = look2();
  writeFileSync(join(root, 'manifest.json'), JSON.stringify({ ...JSON.parse(require('node:fs').readFileSync(join(root, 'manifest.json'))), h112: { report: '/nonexistent', log: '/nonexistent', report_sha256: 'x', log_sha256: 'y' } }));
  expect(tier2(root).verdict).toBe('INCOMPLETE');
});

function look3({ packageLast = () => [2, 1, 3], packageShare = () => 1 } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'h113-t3-')), ids = ['a', 'b', 'c', 'd'];
  arm(join(root, 'package'), ids, { shareOf: packageShare, last: packageLast, gold: (id, call) => -2 - call });
  arm(join(root, 'parent'), ids, { shareOf: () => 5, stalled: 2, termination: 'futility_stop', gold: (id, call) => -1 - call });
  writeFileSync(join(root, 'manifest.json'), JSON.stringify({ documents: ids }));
  return root;
}

test('tier 3: gain against cost', () => {
  const ok = tier3(look3());
  expect(ok.verdict).toBe('EFFECT_WITHOUT_F1_HARM');
  expect(ok.intervals.last_call_fixed_gold_log_p_common_targets.difference).toBeCloseTo(-1);
  expect(ok.fixed_target_gold_log_p_wholly_lower).toBe(true);
  expect(ok.intervals.growth_free_f1.difference).toBeCloseTo(0);
  expect(tier3(look3({ packageLast: () => [0, 1, 5] })).verdict).toBe('EFFECT_WITH_F1_HARM');
  expect(tier3(look3({ packageShare: () => 5 })).verdict).toBe('UNRESOLVED');
});

test('tier-1 summary: every required test must pass; libtest counts must agree', () => {
  const ok = REQUIRED.map(n => `test ${n} ... ok`).concat(['test reverse::order_tests::x ... ok', `test result: ok. ${REQUIRED.length + 1} passed; 0 failed; 0 ignored`]).join('\n');
  expect(summary(ok, { commit: 'c', testsExit: 0, seconds: 1 }).pass).toBe(true);
  const short = ok.replace(`test ${REQUIRED[0]} ... ok\n`, '').replace(`${REQUIRED.length + 1} passed`, `${REQUIRED.length} passed`);
  expect(summary(short, { commit: 'c', testsExit: 0, seconds: 1 }).pass).toBe(false);
  expect(summary(ok.replace(`${REQUIRED[1]} ... ok`, `${REQUIRED[1]} ... FAILED`), { commit: 'c', testsExit: 101, seconds: 1 }).pass).toBe(false);
});
