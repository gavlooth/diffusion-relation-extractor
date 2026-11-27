#!/usr/bin/env bun
// H112 tests[0] summary from checks.sh's outputs (OUT/tests.log, OUT/reset.json and the exits checks.sh passes).
// Under --nocapture with one test thread libtest writes "test NAME ... " and the test's own printed lines on the same
// line, and the outcome (ok, FAILED, ignored) either at that line's end or alone on a later line; each outcome belongs
// to the last named test. The H112_* lines are read from the text after "... ".
// usage: bun summary.mjs OUT COMMIT FINAL_A_MODEL_SHA256 TESTS_EXIT BUILD_EXIT RESET_EXIT SECONDS > OUT/summary.json
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const OUTCOME = /^(ok|FAILED|ignored)$/;
export function outcomes(text) {
  const out = [], printed = {}; let current = null;
  for (const line of text.split('\n')) {
    const named = line.match(/^test (\S+) \.\.\. ?(.*)$/);
    let rest = line.trim();
    if (named) {
      current = named[1]; rest = named[2].trim();
      const tag = rest.match(/^(H112_[A-Z]+) (.*)$/);
      if (tag) { try { printed[tag[1]] = JSON.parse(tag[2]); } catch { printed[tag[1]] = null; } }
    }
    if (current && OUTCOME.test(rest)) { out.push({ name: current, outcome: rest }); current = null; }
  }
  return { outcomes: out, printed };
}

const REQUIRED = ['slot_born::tests::level_conditioned_baseline_equals_the_reference',
  'slot_born::tests::clock_consistency_under_the_level_conditioned_baseline',
  'triplet_head::tests::level_conditioned_count_law_batched_f32_equals_f64_reference_cpu'];

export function summary(text, reset, { commit, finalA, testsExit, buildExit, resetExit, seconds }) {
  const { outcomes: o, printed } = outcomes(text);
  const passed = [...text.matchAll(/^test result: \w+\. (\d+) passed; (\d+) failed/gm)].map(m => [Number(m[1]), Number(m[2])]);
  const s = { commit, seconds, tests_exit: testsExit, count_fit_build_exit: buildExit, reset_exit: resetExit,
    tests: o.length, libtest_passed: passed.reduce((a, p) => a + p[0], 0), libtest_failed: passed.reduce((a, p) => a + p[1], 0),
    failed: o.filter(t => t.outcome !== 'ok').map(t => t.name),
    required: REQUIRED.map(name => ({ name, ran: o.some(t => t.name === name && t.outcome === 'ok') })),
    reverse_order_fixtures: o.filter(t => t.name.startsWith('reverse::order_tests')).length,
    baseline: printed.H112_BASELINE ?? null, clock: printed.H112_CLOCK ?? null, tensor: printed.H112_TENSOR ?? null, reset,
    reset_is_not_final_a: Boolean(reset && reset.model_sha256 !== finalA), final_a_model_sha256: finalA };
  s.pass = s.tests_exit === 0 && s.reset_exit === 0 && s.tests > 0 && s.tests === s.libtest_passed && s.libtest_failed === 0 && !s.failed.length
    && s.required.every(r => r.ran) && s.reverse_order_fixtures > 0 && s.baseline !== null && s.clock !== null && s.tensor !== null
    && s.clock.invariant_failures === 0 && s.clock.cease_failures === 0 && s.reset?.kind === 'reset_complete' && s.reset_is_not_final_a;
  return s;
}

if (import.meta.main) {
  const [out, commit, finalA, testsExit, buildExit, resetExit, seconds] = Bun.argv.slice(2);
  const reset = existsSync(join(out, 'reset.json')) ? (() => { try { return JSON.parse(readFileSync(join(out, 'reset.json'), 'utf8')); } catch { return null; } })() : null;
  console.log(JSON.stringify(summary(readFileSync(join(out, 'tests.log'), 'utf8'), reset,
    { commit, finalA, testsExit: Number(testsExit), buildExit: Number(buildExit), resetExit: Number(resetExit), seconds: Number(seconds) }), null, 1));
}
