import { expect, test } from 'bun:test';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { callReading, survivors, tier2 } from './report.mjs';

test('survivors: held first at equal score, then field order; null is -inf', () => {
  expect([...survivors([[0, 0, -1.0]], [[1, 0, -0.5]])]).toEqual([]);
  expect([...survivors([[0, 0, -0.5]], [[1, 0, -0.5]])]).toEqual(['0,0']);
  expect([...survivors([[0, 0, -1.0], [1, 0, -1.5]], [[2, 0, -0.2]])]).toEqual(['0,0']);
  expect([...survivors([[0, 0, null]], [[1, 0, -3]])]).toEqual([]);
  expect([...survivors([[0, 0, -0.1]], [])]).toEqual(['0,0']);
});

test('call reading: a parent eviction for a deferred mark is avoidable; the treatment rule has no mismatch', () => {
  // Witness: held A outranked only by deferred marks; C (below A) commits.
  const parent = callReading({ held: [[0, 0, -1.0]], selected: [[2, 0, -2.0]], evicted: [[0, 0]], deferred: 2, returned_changed: 0, returned_same: 0 });
  expect(parent).toMatchObject({ avoidable: 1, mismatch: true, commits: 1, remasks: 1 });
  const treatment = callReading({ held: [[0, 0, -1.0]], selected: [[2, 0, -2.0]], evicted: [], deferred: 2, returned_changed: 0, returned_same: 0 });
  expect(treatment).toMatchObject({ avoidable: 0, mismatch: false });
  const evict = callReading({ held: [[0, 0, -1.0], [1, 0, -1.5]], selected: [[2, 0, -0.2]], evicted: [[1, 0]], deferred: 1, returned_changed: 0, returned_same: 0 });
  expect(evict).toMatchObject({ avoidable: 0, mismatch: false, remasks: 1 });
});

function arm(root, name, docs, { timedOut = false } = {}) {
  const dir = join(root, name); mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'run.json'), JSON.stringify({ exit: timedOut ? 124 : 0, seconds: 100, gpu_minutes: 1.6, timed_out: timedOut }));
  const documents = [], log = [];
  for (const [id, avoidable] of docs) {
    documents.push({ id, seconds: 10, refinement: { steps: [{ trajectories: 1, openings: 2, natural_stops: 0, futility_stops: 0 },
      { trajectories: 1, openings: 0, futility_stops: 1 }] },
      diffusion: { termination: 'futility_stop', calls: 2, steps: [{ counts: [0, 1, 3] }, { counts: [1, 1, 2], emitted_slots: 2, right_slots: 1, wrong_slots: 1, mixed_slots: 0, unjudged_slots: 0 }], settled_steps: [] } });
    log.push({ kind: 'reveal_call', document: id, call: 1, trajectory: 0, held: [[0, 0, -1.0]], selected: [[2, 0, -2.0]],
      evicted: avoidable ? [[0, 0]] : [], candidates: 3, deferred: 2, returned_changed: 0, returned_same: 0 });
    log.push({ kind: 'terminal_slot', row: 0, trajectory: 0, slot: 0, hidden: [false, false, false, false, false] });
    log.push({ kind: 'terminal_slot', row: 0, trajectory: 0, slot: 1, hidden: [true, true, true, true, true] });
    log.push({ kind: 'extract_readout', document: id, call: 1 });
  }
  writeFileSync(join(dir, 'report.json'), JSON.stringify({ modes: { proposed_entities: { gold_likelihood: 'off', documents } } }));
  writeFileSync(join(dir, 'eval.err'), log.map(l => JSON.stringify(l)).join('\n') + '\n');
}

test('tier 2: signature shown when every document drops its avoidable evictions; incomplete on a timeout', () => {
  const ids = ['a', 'b', 'c'];
  const root = mkdtempSync(join(tmpdir(), 'h110-'));
  writeFileSync(join(root, 'manifest.json'), JSON.stringify({ pinned: ids }));
  arm(root, 'control', ids.map(id => [id, true]));
  arm(root, 'treatment', ids.map(id => [id, false]));
  const result = tier2(root);
  expect(result.verdict).toBe('SIGNATURE_SHOWN');
  expect(result.harm).toEqual([]);
  expect(result.intervals.avoidable_held_evictions_per_document.difference).toBe(-1);
  expect(result.documents[0].treatment).toMatchObject({ slots_at_stop: 2, fully_hidden_at_stop: 1, fully_revealed_at_stop: 1, commits: 1, deferrals: 2 });
  expect(result.label).toContain('mechanism-only');

  const cut = mkdtempSync(join(tmpdir(), 'h110-'));
  writeFileSync(join(cut, 'manifest.json'), JSON.stringify({ pinned: ids }));
  arm(cut, 'control', ids.map(id => [id, true]));
  arm(cut, 'treatment', ids.slice(0, 2).map(id => [id, false]), { timedOut: true });
  expect(tier2(cut).verdict).toBe('INCOMPLETE');
});

test('tier 2: a treatment eviction outside the oracle is a mismatch; none anywhere is no observed eviction', () => {
  const ids = ['a', 'b'];
  const root = mkdtempSync(join(tmpdir(), 'h110-'));
  writeFileSync(join(root, 'manifest.json'), JSON.stringify({ pinned: ids }));
  arm(root, 'control', ids.map(id => [id, true]));
  arm(root, 'treatment', ids.map(id => [id, true]));
  expect(tier2(root).verdict).toBe('TREATMENT_ORACLE_MISMATCH');
  const none = mkdtempSync(join(tmpdir(), 'h110-'));
  writeFileSync(join(none, 'manifest.json'), JSON.stringify({ pinned: ids }));
  arm(none, 'control', ids.map(id => [id, false]));
  arm(none, 'treatment', ids.map(id => [id, false]));
  expect(tier2(none).verdict).toBe('NO_OBSERVED_AVOIDABLE_EVICTION');
});
