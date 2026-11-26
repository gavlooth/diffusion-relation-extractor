// Synthetic run outputs only (synthetic.mjs); every verdict and quality outcome of report.mjs is reached.
import { expect, test } from 'bun:test';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { CASES, build } from './synthetic.mjs';
import { load, tier2 } from './report.mjs';

function run(kind) {
  const dir = mkdtempSync(join(tmpdir(), `h107-report-${kind}-`));
  const { pins, out } = build(kind, dir);
  const parsed = JSON.parse(readFileSync(pins, 'utf8'));
  return tier2({ root: out, pins: parsed, ...load(parsed) });
}

for (const [kind, [verdict, outcome]] of Object.entries(CASES)) {
  test(`${kind}: ${verdict}, quality ${outcome}`, () => {
    const result = run(kind);
    expect(result.verdict).toBe(verdict);
    expect(result.quality.outcome).toBe(outcome);
  });
}

test('every verdict and quality outcome is reached', () => {
  const verdicts = new Set(Object.values(CASES).map(([v]) => v)), outcomes = new Set(Object.values(CASES).map(([, o]) => o));
  expect([...verdicts].sort()).toEqual(['KILLED', 'NOT_MEASURED', 'SURVIVES']);
  expect([...outcomes].sort()).toEqual(['BEATS', 'DOWN', 'GUARDRAIL_DOWN', 'NOT_MEASURED', 'UNRESOLVED']);
});

test('beats: the readings as written', () => {
  const r = run('beats');
  expect(r.presence.interval.mean).toBeCloseTo(0.699, 6);
  expect(r.presence.interval.documents).toBe(47);
  expect(r.quality.signature.last_call_distinct_right.difference).toBe(47);
  expect(r.quality.signature.last_call_f1.control).toBeCloseTo(2 / 8, 12);
  expect(r.quality.signature.last_call_f1.treatment).toBeCloseTo(4 / 9, 12);
  expect(r.quality.guardrails.last_call_rematched_gold_log_p_common_targets.difference).toBe(0);
  expect(r.quality.contributions.length).toBe(47);
  expect(r.totals['control-decision'].emitted).toMatchObject({ facts: 47, right: 47, judged: 47, unmapped: 0 });
  expect(r.totals['control-decision'].frame_seconds).toBeCloseTo(47 * 0.4, 9);
  expect(r.cost.per_document_mean.seconds_without_frames.difference).toBeCloseTo(0.4, 9);
  expect(r.cost.circuit_pass_ratio_of_sums).toBe(3);
  expect(r.reproduction.status).toBe('REPRODUCED');
  expect(r.sensitivity_seed4_minus_20261015.outcome).toBe('UNRESOLVED');
  expect(r.arms['candidate-decision'].gpu_minutes).toBeCloseTo(23.5, 9);
});

test('deadline and no-readout outcomes are counted and kept in quality accounting', () => {
  const d = run('deadline');
  expect(d.totals['control-decision'].deadline).toBe(3);
  expect(d.presence.interval.documents).toBe(44);
  expect(d.presence.per_document.filter(p => p.excluded).length).toBe(3);
  const n = run('no_readout');
  expect(n.totals['candidate-decision'].no_readout).toBe(1);
  expect(n.quality.last_call.counts.treatment).toEqual([92, 46, 191]);
});

test('unfinished, paused, unpinned and unreproduced arms are named', () => {
  expect(run('unfinished').validity.join(' ')).toContain('candidate-decision unfinished');
  expect(run('pin_mismatch').validity.join(' ')).toContain('provenance binary_sha256');
  expect(run('reproduction').validity.join(' ')).toContain('does not reproduce H105');
  const s = run('seed4_paused');
  expect(s.sensitivity_seed4_minus_20261015.outcome).toBe('NOT_MEASURED');
  expect(s.sensitivity_seed4_minus_20261015.paused).toEqual({ next_shard: 11 });
  expect(run('missing_frame').presence.problems.join(' ')).toContain('trajectory 3 is in 0 frames');
  expect(run('replay_mismatch').presence.problems.join(' ')).toContain('differs from the logged law');
});
