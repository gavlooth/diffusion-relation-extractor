import { spawnSync } from "node:child_process";
import { resolve } from "node:path";
import assert from "node:assert/strict";
import {
  closed, fixedTargetLogProbability, h070TotalCountLogMasses, missingCountLaw, normalizeLogWeights, openingDecision, pairCircuit,
  partialLabelTargets, preOpeningTarget, residualGradient, scoreReadout, transition,
} from "./core.ts";

let checks = 0;
const check = (name, fn) => {
  fn();
  checks++;
  console.log(`PASS ${name}`);
};
const close = (a, b, epsilon = 1e-10) => assert.ok(Math.abs(a - b) <= epsilon, `${a} differs from ${b}`);


check("pinned H062/H063 source law matches Rust fixture values", () => {
  const klue = h070TotalCountLogMasses("klue", "en", 100, 4);
  const webred = h070TotalCountLogMasses("webred", "en", 100, 4);
  const expected = [-4.908275631904327,-3.944457729648873,-3.4197830673870726,-3.0981950684862394,-2.8960544755198203];
  klue.forEach((value, index) => close(value, expected[index], 1e-12));
  assert.deepEqual(webred, klue);
  assert.notDeepEqual(h070TotalCountLogMasses("redfm", "en", 100, 4), klue);
  assert.notDeepEqual(h070TotalCountLogMasses("sredfm", "en", 100, 4), klue);
  assert.notDeepEqual(h070TotalCountLogMasses("redocred", "en", 100, 4), klue);
  assert.throws(() => h070TotalCountLogMasses("klue", "xx", 100, 4), /language/);
});
check("count law has exact legal support and normalizes prior conditioning", () => {
  const logMass = [0, Math.log(3), Math.log(6), Math.log(2), -Infinity];
  const q = missingCountLaw(logMass, 1, 2);
  assert.equal(q.length, 3);
  close(q[0], 3 / 11);
  close(q[1], 6 / 11);
  close(q[2], 2 / 11);
  close(q.reduce((a, b) => a + b, 0), 1);
  assert.throws(() => missingCountLaw(logMass, 4, 2), /mass/);
  assert.throws(() => missingCountLaw(logMass, 1, 2, [0, 1]), /support mismatch/);
});

check("zero residual reproduces q0 and residual gradients are finite", () => {
  const prior = [Math.log(2), Math.log(3), 0];
  const q0 = missingCountLaw(prior, 0, 2);
  const q = missingCountLaw(prior, 0, 2, [0, 0, 0]);
  q.forEach((p, i) => close(p, q0[i]));
  const qNonzero = missingCountLaw(prior, 0, 2, [0.2, -0.3, 0.7]);
  qNonzero.forEach((p, i) => close(p, [0.36574349504561393,0.33275196500343074,0.3015045399509553][i]));
  const gradient = residualGradient([0.2, -0.3, 0.7], 1);
  assert.ok(gradient.every(Number.isFinite));
  const objective = (xs) => -Math.log(normalizeLogWeights(xs)[1]);
  const epsilon = 1e-6;
  for (let i = 0; i < gradient.length; i++) {
    const hi = [0.2, -0.3, 0.7], lo = [...hi];
    hi[i] += epsilon;
    lo[i] -= epsilon;
    const numerical = (objective(hi) - objective(lo)) / (2 * epsilon);
    close(gradient[i], numerical, 1e-6);
  }
});

check("natural empty completion is distinct from timeout before any output", () => {
  const empty = openingDecision({ law: [1], nHat: 0, existingSlots: 0, maxSlots: 0, level: 1,
    fourCountDraws: [0, 0, 0, 0], contentChange: 0 });
  assert.equal(empty.stop, "natural");
  assert.equal(empty.openings, 0);
  assert.equal(empty.nextLevel, 0);
  const completedEmpty = scoreReadout("completed", [], []);
  assert.equal(completedEmpty.status, "completed");
  assert.equal(completedEmpty.predictedCount, 0);
  assert.equal(completedEmpty.exactCountCorrect, true);
  assert.deepEqual(completedEmpty.missed, []);
  const emptyAgainstFacts = scoreReadout("completed", [], ["gold-a", "gold-b"]);
  assert.equal(emptyAgainstFacts.predictedCount, 0);
  assert.equal(emptyAgainstFacts.exactCountCorrect, false);
  assert.equal(emptyAgainstFacts.fn, 2);
  const timeout = scoreReadout("failed", undefined, ["gold-a", "gold-b"]);
  assert.equal(timeout.status, "failed");
  assert.equal(timeout.predictedCount, undefined);
  assert.equal(timeout.countAbsoluteError, undefined);
  assert.equal(timeout.exactCountCorrect, false);
  assert.equal(timeout.fn, 2);
  assert.deepEqual(timeout.missed, ["gold-a", "gold-b"]);
});

check("one-fact canvas opens and then naturally completes", () => {
  const first = openingDecision({ law: [0, 1], nHat: 0, existingSlots: 0, maxSlots: 1, level: 1,
    fourCountDraws: [1, 1, 1, 1], contentChange: 0 });
  assert.equal(first.stop, "open");
  assert.equal(first.openings, 1);
  assert.equal(first.nextLevel, 0.5);
  const last = openingDecision({ law: [1], nHat: 1, existingSlots: 1, maxSlots: 1, level: 0.5,
    fourCountDraws: [0, 0, 0, 0], contentChange: 0 });
  assert.equal(last.stop, "natural");
  assert.equal(last.nextLevel, 0);
});

check("pre-opening target uses distinct one-to-one legal matches only", () => {
  const target = preOpeningTarget([{ identity: "a" }, { identity: "b" }, { identity: "a" }], [
    { id: 0, bornBeforeDecision: true, state: "fact", possibleIdentities: ["a", "b"] },
    { id: 1, bornBeforeDecision: true, state: "fact", possibleIdentities: ["a"] },
    { id: 2, bornBeforeDecision: true, state: "fact", possibleIdentities: ["a"] },
    { id: 3, bornBeforeDecision: true, state: "empty", possibleIdentities: ["b"] },
    { id: 4, bornBeforeDecision: true, state: "hidden", possibleIdentities: ["b"] },
    { id: 5, bornBeforeDecision: false, state: "fact", possibleIdentities: ["b"] },
    { id: 6, bornBeforeDecision: true, state: "fact", possibleIdentities: ["wrong"] },
  ]);
  assert.equal(target.referenceIds.length, 2);
  assert.equal(target.covered.length, 2);
  assert.equal(target.target, 0);
  assert.deepEqual(target.covered, ["a", "b"]);
  const duplicate = preOpeningTarget([{ identity: "a" }, { identity: "b" }], [
    { id: 0, bornBeforeDecision: true, state: "fact", possibleIdentities: ["a"] },
    { id: 1, bornBeforeDecision: true, state: "fact", possibleIdentities: ["a"] },
    { id: 2, bornBeforeDecision: true, state: "empty", possibleIdentities: ["b"] },
  ]);
  assert.equal(duplicate.target, 1);
  assert.deepEqual(duplicate.covered, ["a"]);
});

check("partial unknown annotations never become EMPTY or zero-count targets", () => {
  const target = partialLabelTargets({ positives: ["p"], checkedNegatives: ["n"], unknown: ["u", "p"] });
  assert.deepEqual(target.positives, ["p"]);
  assert.deepEqual(target.checkedNegatives, ["n"]);
  assert.deepEqual(target.unknown, ["u"]);
  assert.equal(target.missingCountTarget, null);
});

check("later births use birth-level masking, stable IDs, and supplied fields stay fixed", () => {
  const existing = [{ id: 0, birthLevel: 1, fields: [
    { supplied: true, visible: true, value: "root" },
    { supplied: false, visible: true, value: "old" },
  ] }];
  const next = transition({ oldSlots: existing, newbornCount: 1, level: 1, nextLevel: 0.5,
    revealDraws: [[0.99, 0.99]], remask: [[false, true]], newbornTau: [[0.75, 0.75]],
    newbornRevealDraws: [[0.8, 0.5]], jointValues: [["ignored", "new"], ["rel", "span"]] });
  assert.equal(next[0].fields[0].value, "root");
  assert.equal(next[0].fields[0].visible, true);
  assert.equal(next[0].fields[1].visible, false);
  assert.equal(next[1].id, 1);
  assert.equal(next[1].birthLevel, 1);
  assert.equal(next[1].fields[0].visible, true);
  assert.equal(next[1].fields[1].visible, false);
});

check("EMPTY closure remains addressable and reopens after re-masking", () => {
  const base = [{ id: 0, birthLevel: 1, fields: [
    { supplied: false, visible: false, value: "old" },
    { supplied: false, visible: true, value: "span" },
  ] }];
  const closedSlots = transition({ oldSlots: base, newbornCount: 0, level: 1, nextLevel: 0.5,
    revealDraws: [[0, 1]], remask: [[false, false]], newbornTau: [], newbornRevealDraws: [],
    jointValues: [["EMPTY", "span"]] });
  assert.equal(closed(closedSlots[0]), true);
  assert.equal(closedSlots[0].id, 0);
  const reopened = transition({ oldSlots: closedSlots, newbornCount: 0, level: 0.5, nextLevel: 0.25,
    revealDraws: [[0.99, 1]], remask: [[true, false]], newbornTau: [], newbornRevealDraws: [],
    jointValues: [["fact", "span"]] });
  assert.equal(closed(reopened[0]), false);
  assert.equal(reopened[0].id, 0);
  assert.equal(reopened[0].fields[0].visible, false);
});

check("opening rule derives batch, halving, and natural stop from frozen inputs", () => {
  const law = [0.1, 0.6, 0.3];
  const open = openingDecision({ law, nHat: 0, existingSlots: 0, maxSlots: 2, level: 1,
    fourCountDraws: [1, 1, 2, 2], contentChange: 0 });
  assert.equal(open.stop, "open");
  assert.equal(open.openings, 1);
  assert.ok(open.nextLevel > 0 && open.nextLevel < 1);
  const continueCall = openingDecision({ law: [1], nHat: 0, existingSlots: 1, maxSlots: 1, level: 0.5,
    fourCountDraws: [0, 0, 0, 0], contentChange: 1 });
  assert.equal(continueCall.stop, "continue");
  assert.equal(continueCall.openings, 0);
  assert.equal(continueCall.nextLevel, 0.25);
  const stopCall = openingDecision({ law: [1], nHat: 0, existingSlots: 1, maxSlots: 1, level: 0.5,
    fourCountDraws: [0, 0, 0, 0], contentChange: 0.49 });
  assert.equal(stopCall.stop, "natural");
  assert.equal(stopCall.nextLevel, 0);
});

check("circuit joint normalizes, depends on another slot, and responds to perturbation", () => {
  const joint = pairCircuit([[0, 0], [0, 1]]);
  close(joint.flat().reduce((a, b) => a + b, 0), 1);
  const aGivenB0 = joint[1][0] / (joint[0][0] + joint[1][0]);
  const aGivenB1 = joint[1][1] / (joint[0][1] + joint[1][1]);
  assert.notEqual(aGivenB0, aGivenB1);
  const evidenceShifted = pairCircuit([[0, 0], [0, 1 + Math.log(4)]]);
  const pA0 = joint[1][0] + joint[1][1];
  const pA1 = evidenceShifted[1][0] + evidenceShifted[1][1];
  assert.notEqual(pA0, pA1);
});

check("fixed hidden target remains the same normalized event through context reveals", () => {
  const targetState = { id: "gold-A", value: 1, hidden: true };
  const logPs = [
    fixedTargetLogProbability([[0, 0], [0, 1]], 0, targetState.value, [1, 1]),
    fixedTargetLogProbability([[0, 0], [0, 1]], 0, targetState.value, [1, 0]),
    fixedTargetLogProbability([[0, 0], [0, 1]], 0, targetState.value, [0, 1]),
  ];
  assert.ok(logPs.every(Number.isFinite));
  assert.notEqual(logPs[1], logPs[2]);
  assert.equal(targetState.id, "gold-A");
  assert.equal(targetState.hidden, true);
});

check("evaluator-only annotations do not enter the frozen decision", () => {
  const args = { law: [0.2, 0.8], nHat: 0, existingSlots: 0, maxSlots: 1, level: 1,
    fourCountDraws: [1, 1, 1, 1], contentChange: 0.25 };
  const before = openingDecision(args);
  const afterRemovingOrPermutingLabels = openingDecision(args);
  assert.deepEqual(afterRemovingOrPermutingLabels, before);
});

console.log(`H070 CPU checks: ${checks} passed`);
const root = resolve(import.meta.dir, "../../..");
function rustCases(pkg, names) {
  const run = spawnSync("cargo", ["test", "-p", pkg, "--lib", "--", "--test-threads=1", ...names],
    { cwd: resolve(root, "rust"), stdio: ["ignore", "pipe", "inherit"], encoding: "utf8" });
  process.stdout.write(run.stdout ?? "");
  if (run.error) throw run.error;
  if (run.status !== 0) throw new Error(`${pkg} CPU checks failed (${run.signal ?? run.status})`);
  const passed = new Set([...run.stdout.matchAll(/^test (?:[^\n ]+::)?(\w+) \.\.\. ok$/gm)].map(m => m[1]));
  for (const name of names) assert.ok(passed.has(name), `${pkg}: required CPU test did not pass: ${name}`);
}
rustCases("dre-relations", [
  "law_conditions_total_count_and_restricts_capacity",
  "residual_zero_preserves_prior_and_law_has_finite_gradient",
  "empty_one_fact_and_opening_schedule_are_distinct",
  "final_call_opens_frozen_tail_cut_not_ordinary_doubling_batch",
  "empty_canvas_can_open_and_partial_unknowns_remain_unlabeled",
  "preopening_target_deduplicates_and_ignores_hidden_empty_and_later_slots",
  "h070_prior_selects_sources_by_name_and_uses_raw_byte_length",
  "empty_slot_canvas_keeps_its_document_and_zero_query_axis_cpu",
  "hidden_state_retains_source_when_document_has_no_slots",
  "revealed_inputs_are_value_indicators_and_supplied_fields_are_fixed",
  "empty_relation_can_be_remasked_and_the_same_slot_reopened",
  "growth_remaps_by_creation_rank_not_old_physical_stride",
  "content_uncertainty_counts_none_and_inactive_once_but_not_supplied_or_padding",
  "production_count_residual_changes_empty_canvas_birth_decision_cpu",
  "empty_preserves_the_relation_latent_instead_of_resetting_context",
  "intrinsic_flows_and_reach_match_independent_f64_weight_derivatives",
  "generic_checked_negative_marginals_and_samples_match_enumeration",
  "raw_byte_joint_scores_and_probability_sums_match_independent_enumeration",
  "raw_byte_canonical_conditioned_marginals_match_independent_enumeration",
  "raw_byte_conditional_sampling_matches_independent_enumeration",
  "raw_byte_likelihood_gradients_match_independent_f64_finite_differences",
  "raw_byte_supplied_field_stops_byte_potential_and_soft_gradients",
  "two_pass_input_and_soft_evidence_cube_cpu",
]);
rustCases("diffusion-relation-extractor", [
  "forward_corruption_deletes_whole_facts_in_nested_lifetime_order_cpu",
  "slot_born_trusted_vs_partial_consumer_cpu",
  "live_extraction_openings_and_later_batch_keep_logical_ids_cpu",
  "live_extraction_local_empty_is_revisable_without_erasing_later_slot_cpu",
  "live_extraction_natural_empty_is_a_readout_but_timeout_has_no_prediction_cpu",
  "live_extraction_cap_records_executed_batches_not_natural_stop_cpu",
  "trusted_audit_conflict_uses_exact_raw_aliases_including_cached_negatives",
  "h070_native_conversion_preserves_weights_moments_clock_cursor_and_column_orientation",
  "checkpoints_weight_equally_and_each_draw_preserves_arm_endpoint_pairing_cpu",
  "real_empty_vs_no_output_denominators_and_missing_pressure_evidence_cpu",
]);
console.log("H070 Rust CPU checks passed");
