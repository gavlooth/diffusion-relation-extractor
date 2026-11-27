// Synthetic checks of summary.mjs (libtest output shapes under --nocapture, one test thread).
import { expect, test } from 'bun:test';
import { outcomes, summary } from './summary.mjs';

const log = [
  'running 3 tests',
  'test slot_born::tests::clock_consistency_under_the_level_conditioned_baseline ... H112_CLOCK {"invariant_failures":0,"cease_failures":0,"rows":[]}',
  'ok',
  'test slot_born::tests::level_conditioned_baseline_equals_the_reference ... H112_BASELINE {"cases":800,"worst_absolute_difference":7e-13}',
  'ok',
  'test slot_born::tests::plain ... ok',
  'test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out; finished in 1.0s',
  'running 2 tests',
  'test triplet_head::tests::level_conditioned_count_law_batched_f32_equals_f64_reference_cpu ... H112_TENSOR {"rows":5}',
  'ok',
  'test reverse::order_tests::fixture ... H110_FIXTURE {"arm":"Treatment"}',
  'more printed text',
  'ok',
  'test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out; finished in 1.0s',
].join('\n');

test('outcomes on later lines belong to the last named test; printed H112 lines parse', () => {
  const { outcomes: o, printed } = outcomes(log);
  expect(o.map(t => t.name)).toEqual(['slot_born::tests::clock_consistency_under_the_level_conditioned_baseline',
    'slot_born::tests::level_conditioned_baseline_equals_the_reference', 'slot_born::tests::plain',
    'triplet_head::tests::level_conditioned_count_law_batched_f32_equals_f64_reference_cpu', 'reverse::order_tests::fixture']);
  expect(o.every(t => t.outcome === 'ok')).toBe(true);
  expect(printed.H112_BASELINE.cases).toBe(800);
});

test('pass needs every part; a failed test or a clock failure fails it', () => {
  const reset = { kind: 'reset_complete', model_sha256: 'b' };
  const options = { commit: 'c', finalA: 'a', testsExit: 0, buildExit: 0, resetExit: 0, seconds: 1 };
  expect(summary(log, reset, options).pass).toBe(true);
  expect(summary(log.replace('test slot_born::tests::plain ... ok', 'test slot_born::tests::plain ... FAILED'), reset, options).pass).toBe(false);
  expect(summary(log.replace('"invariant_failures":0', '"invariant_failures":1'), reset, options).pass).toBe(false);
  expect(summary(log, { ...reset, model_sha256: 'a' }, options).pass).toBe(false);
});
