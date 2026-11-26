// reference.mjs against the Rust behaviour it mirrors: slot_born.rs's own tests at 77a86359 and fixtures from
// experiments/tools/h070/cpu-check.mjs. Synthetic inputs only.
import { expect, test } from 'bun:test';
import { decide, executedBirths, h070TotalCountLogMasses, levelMassBeyondCapacity, levelPosteriorLaw, missingCountDraws, nbFromMasses,
  openingDecision, priorMassBeyondCapacity, restrictedPriorLaw } from './reference.mjs';

const close = (a, b, e = 1e-12) => expect(Math.abs(a - b)).toBeLessThanOrEqual(e);

test('restricted prior law as from_log_masses (law_conditions_total_count_and_restricts_capacity)', () => {
  const prior = [0, Math.log(3), Math.log(6), Math.log(2), -Infinity];
  restrictedPriorLaw(prior, 1, 2).forEach((p, i) => close(p, [3 / 11, 6 / 11, 2 / 11][i]));
  expect(() => restrictedPriorLaw(prior, 4, 2)).toThrow();
  expect(() => restrictedPriorLaw(prior, 3, 2)).toThrow();
  const residual = restrictedPriorLaw([Math.log(2), Math.log(3), 0], 0, 2, [0.2, -0.3, 0.7]);
  residual.forEach((p, i) => close(p, [0.36574349504561393, 0.33275196500343074, 0.3015045399509553][i]));
});

test('H062/H063 masses match the Rust fixture and are the NB recovered from them', () => {
  const klue = h070TotalCountLogMasses('klue', 'en', 100, 4);
  [-4.908275631904327, -3.944457729648873, -3.4197830673870726, -3.0981950684862394, -2.8960544755198203].forEach((v, i) => close(klue[i], v));
  const { k, q } = nbFromMasses(h070TotalCountLogMasses('redocred', 'en', 772, 10));
  close(k, Math.exp(1.3617281788779798), 1e-9);
  close(k * q / (1 - q), 24.52, 0.01);
});

test('opening decisions as empty_one_fact_and_opening_schedule_are_distinct', () => {
  const stop = openingDecision([1], 0, 0, 0, 1, [0, 0, 0, 0], 0, 0);
  expect([stop.kind, stop.openings, stop.nextLevel]).toEqual(['NaturalStop', 0, 0]);
  const opening = openingDecision([0, 1], 0, 0, 1, 1, [1, 1, 1, 1], 0, 0);
  expect([opening.kind, opening.openings, opening.nextLevel]).toEqual(['Open', 1, 0.5]);
  const terminal = openingDecision([1], 1, 1, 1, 0.5, [0, 0, 0, 0], 0, 0);
  expect([terminal.kind, terminal.nextLevel]).toEqual(['NaturalStop', 0]);
});

test('futility as futility_stops_after_patience_passes_and_not_before', () => {
  for (const stalled of [0, 1]) expect(openingDecision([0, 1], 0, 0, 1, 1, [1, 1, 1, 1], 5, stalled)).toMatchObject({ kind: 'Open', openings: 1 });
  expect(openingDecision([1, 0], 0, 0, 1, 0.5, [0, 0, 0, 0], 5, 1).kind).toBe('Continue');
  expect(openingDecision([1, 0], 0, 0, 1, 0.5, [0, 0, 0, 0], 0.1, 1)).toMatchObject({ kind: 'NaturalStop', futile: false });
  for (const stalled of [2, 5]) expect(openingDecision([0, 1], 0, 0, 1, 1, [1, 1, 1, 1], 5, stalled)).toMatchObject({ kind: 'NaturalStop', openings: 0, nextLevel: 0, futile: true });
});

test('the call cap opens the tail cut (final_call_opens_frozen_tail_cut_not_ordinary_doubling_batch)', () => {
  const decision = openingDecision([0, 0, 1], 0, 0, 2, 1, [2, 2, 2, 2], 0, 0);
  expect(executedBirths(decision, false)).toMatchObject({ openings: 1, nextLevel: 0.5 });
  expect(executedBirths(decision, true)).toMatchObject({ openings: 2, nextLevel: 0, capTerminal: true, terminal: false });
});

test('draws, capacity masses and decide()', () => {
  expect(missingCountDraws([0.2, 0.5, 0.3], [0.1, 0.2, 0.69, 0.999])).toEqual([0, 1, 1, 2]);
  close(priorMassBeyondCapacity([Math.log(0.5), Math.log(0.25), Math.log(0.125)], 1, 1), (0.5 - 0.375) / 0.5);
  const nb = { k: 2, q: 0.5 };
  close(levelMassBeyondCapacity(nb, 0, 1, 0), 1 - 0.25);
  expect(levelMassBeyondCapacity(nb, 3, 0, 0)).toBe(0);
  const state = { uniforms: [0.1, 0.4, 0.6, 0.9], nHat: 2, existingSlots: 3, maxSlots: 10, level: 0.4, contentChange: 3, stalled: 0, atCallCap: false };
  const law = levelPosteriorLaw(nb, 2.4, 0.4, 7);
  const d = decide(law, state, 0);
  expect(d.draws.length).toBe(4);
  expect(d.executed.openings).toBe(d.openings);
  expect(d.capacity).toBe(false);
});
