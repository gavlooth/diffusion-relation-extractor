#!/usr/bin/env bun
// H113 tests[0] summary from checks.sh's OUT/tests.log. Outcomes are read as H112's summary.mjs reads them (libtest
// under --nocapture writes a test's outcome after its own printed lines; each outcome belongs to the last named test).
// pass = the tests exited 0, every libtest outcome is ok, the counts agree with libtest's result lines, and every
// required test (the registered checks) ran and passed; a missing required test fails the tier.
// usage: bun summary.mjs OUT COMMIT TESTS_EXIT SECONDS > OUT/summary.json
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { outcomes } from '../h112/summary.mjs';

export const REQUIRED = [
  'slot_born::tests::schedule_stop_fires_exactly_when_the_halved_level_reaches_every_hidden_field',
  'slot_born::tests::clock_consistency_under_the_level_conditioned_baseline',
  'slot_born::tests::level_conditioned_baseline_equals_the_reference',
  'count_features::tests::carry_keeps_the_previous_measures_only',
  'reverse::tests::stored_levels_give_the_forward_law_on_mixed_grids',
  'reverse::tests::dependence_defers_correlated_fields_and_the_deferred_field_stays_due',
  'reverse::tests::supplied_empty_is_fixed_predicted_empty_can_reopen_and_neither_closes_later_slots',
  'reverse::tests::stored_marks_recover_the_fixed_joint_and_the_product_of_changing_conditionals',
  'reverse::tests::zero_birth_stop_completes_an_actual_joint_draw',
  'reverse::tests::local_observation_conflicts_fail_for_both_supplied_and_predicted_fields',
  'extract::live_tests::schedule_stop_is_the_natural_stop_and_capacity_and_cap_come_first_cpu',
  'extract::live_tests::detached_attached_and_extraction_decisions_agree_on_identical_clocks_cpu',
  'extract::live_tests::live_extraction_full_slots_with_prior_mass_beyond_end_for_capacity_cpu',
  'extract::live_tests::live_extraction_cap_records_executed_batches_not_natural_stop_cpu',
  'extract::live_tests::live_extraction_local_empty_is_revisable_without_erasing_later_slot_cpu',
  'train::production_loop::source_training::triplet::tests::forward_rows_reconstruct_their_keyed_reveal_levels_cpu',
  'train::production_loop::source_training::triplet::tests::count_reader_reproduces_the_trainer_law_and_target_cpu',
];

export function summary(text, { commit, testsExit, seconds }) {
  const { outcomes: o } = outcomes(text);
  const passed = [...text.matchAll(/^test result: \w+\. (\d+) passed; (\d+) failed/gm)].map(m => [Number(m[1]), Number(m[2])]);
  const s = { commit, seconds, tests_exit: testsExit, tests: o.length,
    libtest_passed: passed.reduce((a, p) => a + p[0], 0), libtest_failed: passed.reduce((a, p) => a + p[1], 0),
    failed: o.filter(t => t.outcome !== 'ok').map(t => t.name),
    required: REQUIRED.map(name => ({ name, ran: o.some(t => t.name === name && t.outcome === 'ok') })),
    reverse_order_fixtures: o.filter(t => t.name.startsWith('reverse::order_tests')).length,
    outcomes: o };
  s.pass = s.tests_exit === 0 && s.tests > 0 && s.tests === s.libtest_passed && s.libtest_failed === 0 && !s.failed.length
    && s.required.every(r => r.ran) && s.reverse_order_fixtures > 0;
  return s;
}

if (import.meta.main) {
  const [out, commit, testsExit, seconds] = Bun.argv.slice(2);
  console.log(JSON.stringify(summary(readFileSync(join(out, 'tests.log'), 'utf8'), { commit, testsExit: Number(testsExit), seconds: Number(seconds) }), null, 1));
}
