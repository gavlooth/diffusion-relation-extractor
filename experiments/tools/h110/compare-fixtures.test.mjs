import { expect, test } from 'bun:test';
import { compare, parse } from './compare-fixtures.mjs';

const line = (fixture, arm, evicted, extra = {}) => `H110_FIXTURE ${JSON.stringify({ fixture, arm, start: 'S', draw: 'D', held_scores: [[0, 0]],
  asked: [[[1, 0]]], seen: [['draw', true], ['dependence', arm === 'Treatment']], place_cutoff: -1,
  decisions: { committed: [[2, 0, 'Value(1)']], evicted, candidates: 2, deferred: 1, dependence_sum: 0.5, kept: 1, returned_changed: 0, returned_same: 0, state: 'X' }, ...extra })}`;
const log = lines => [...lines, 'test reverse::order_tests::a ... ok', 'test result: ok. 1 passed; 0 failed; 0 ignored'].join('\n');

test('a witness may differ, parity fixtures must agree', () => {
  const t = parse(log([line('witness', 'Treatment', []), line('tie', 'Treatment', [])]));
  const p = parse(log([line('witness', 'Parent', [[0, 0]]), line('tie', 'Parent', [])]));
  const result = compare(t, p);
  expect(result.pass).toBe(true);
  expect(result.parity_fixtures).toBe(1);
});

test('a parity fixture with different decisions fails', () => {
  const t = parse(log([line('tie', 'Treatment', [], { decisions: { committed: [], evicted: [], candidates: 2, deferred: 2, dependence_sum: 0.5, kept: 1, returned_changed: 0, returned_same: 0, state: 'Y' } })]));
  const p = parse(log([line('tie', 'Parent', [])]));
  expect(compare(t, p).pass).toBe(false);
});

test('a treatment query on another condition, a different draw, a missing line or a failed run fails', () => {
  const p = parse(log([line('w', 'Parent', [[0, 0]])]));
  expect(compare(parse(log([line('w', 'Treatment', [], { seen: [['dependence', false]] })])), p).pass).toBe(false);
  expect(compare(parse(log([line('w', 'Treatment', [], { draw: 'E' })])), p).pass).toBe(false);
  expect(compare(parse(log([])), p).pass).toBe(false);
  expect(compare(parse(line('w', 'Treatment', []) + '\ntest result: FAILED. 0 passed; 1 failed;'), p).pass).toBe(false);
});

test('a fixture line printed after the test name is not an outcome; a failures list is', () => {
  const interleaved = text => [`test reverse::order_tests::a ... ${text}`, 'ok', 'test result: ok. 1 passed; 0 failed; 0 ignored'].join('\n');
  const t = parse(interleaved(line('w', 'Treatment', []))), p = parse(interleaved(line('w', 'Parent', [[0, 0]])));
  expect(compare(t, p).pass).toBe(true);
  const failing = parse([line('w', 'Treatment', []), 'failures:', '    reverse::order_tests::a', 'test result: ok. 1 passed; 0 failed;'].join('\n'));
  expect(compare(failing, p).pass).toBe(false);
});
