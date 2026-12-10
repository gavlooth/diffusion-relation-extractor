import { createHash } from "node:crypto";
import { isDeepStrictEqual } from "node:util";

// Identities serialized by rust/src/config.rs and checkpoint_bundle::ablation_switches.
// A twelve-row historical report is not evidence of the current mechanism.
const currentMechanism = {
  model: "multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12",
  state_policy: "canonical_raw_boundary_none_inactive_centered_y_log_simplex_v1",
  forward_policy: "support_calibrated_gaussian_markov_terminal_erasure_v1",
  reverse_policy: "whole_document_clean_joint_gaussian_bridge_mixture_v1",
  time_policy: "five_semantic_fields_j_a_sigma_silu15_64_2h_v1",
  completion_policy: "frozen_hidden_canonical_joint_completion_with_entropy_v1",
  candidate_selection_policy: "inclusion_probability_trajectory_mean_union_candidates_expected_f1_top_k_total160_v8",
  report_policy: "actual_noise_calls_fixed_document_targets_first_last_v1",
};
const identityFields = ["source", "language", "id"];
const counters = [
  "documents", "slots", "emitted_slots", "distinct_raw_facts", "right_slots",
  "wrong_slots", "mixed_slots", "unjudged_slots", "fixed_target_gold_targets",
  "gold_likelihood_unavailable_documents",
];
const assert = (condition, message) => { if (!condition) throw new Error(message); };
const integer = (value) => Number.isSafeInteger(value) && value >= 0;
const finite = (value) => typeof value === "number" && Number.isFinite(value);
function hash(value, label) {
  assert(typeof value === "string" && /^[a-f0-9]{64}$/.test(value), `${label} requires a SHA256`);
  return value;
}
function identity(row) {
  assert(identityFields.every((field) => typeof row?.[field] === "string" && row[field]), "Missing document identity");
  return JSON.stringify(identityFields.map((field) => row[field]));
}
function tripleKey(triple) {
  assert(Array.isArray(triple) && triple.length === 3 && triple.every(integer), "Invalid gold triple identity");
  return JSON.stringify(triple);
}
function tripleSet(triples, label) {
  assert(Array.isArray(triples), `${label} requires gold triple membership`);
  const keys = new Set(triples.map(tripleKey));
  assert(keys.size === triples.length, `${label} has duplicate fixed targets`);
  return keys;
}
function completeSteps(steps, expectedCalls, number, label) {
  assert(Array.isArray(steps) && steps.length === expectedCalls
    && steps.every((row, index) => number(row) === index + 1),
  `${label} requires complete ordered steps 1..${expectedCalls}; missing, reordered or duplicate calls are invalid`);
}
function add(total, row) {
  for (const field of counters) total[field] += row[field];
  total.fixed_target_gold_log_p_sum += row.fixed_target_gold_log_p_sum;
  row.counts.forEach((value, index) => { total.counts[index] += value; });
}
function totalStep(step) {
  return { step, ...Object.fromEntries(counters.map((field) => [field, 0])), counts: [0, 0, 0], fixed_target_gold_log_p_sum: 0 };
}
function finishStep(total) {
  return { ...total, fixed_target_gold_log_p: total.fixed_target_gold_targets > 0
    && total.gold_likelihood_unavailable_documents === 0
    ? total.fixed_target_gold_log_p_sum / total.fixed_target_gold_targets : null };
}
function gap(gaps, field, reason) { gaps.push({ field, reason }); }

function documentSteps(document, expectedCalls) {
  const steps = document.diffusion?.steps;
  completeSteps(steps, expectedCalls, (row) => row?.step, `${document.id} diffusion`);
  completeSteps(document.step_counts, expectedCalls, (row) => row?.[0], `${document.id} step_counts`);
  assert(document.diffusion.record_sha256 === document.record_sha256
    && document.diffusion.source === document.source, `${document.id} diffusion identity differs`);
  const gold = steps[0].counts?.[0] + steps[0].counts?.[2];
  for (const [index, row] of steps.entries()) {
    assert(counters.every((field) => integer(row[field])) && row.documents === 1
      && row.gold_likelihood_unavailable_documents <= 1, `${document.id}/${row.step} has invalid diagnostic counters`);
    assert(Array.isArray(row.counts) && row.counts.length === 3 && row.counts.every(integer), `${document.id}/${row.step} requires TP/FP/FN`);
    assert(isDeepStrictEqual(document.step_counts[index], [row.step, row.counts]), `${document.id}/${row.step} step counts differ`);
    assert(row.counts[0] + row.counts[2] === gold, `${document.id} changed fixed gold target count`);
    assert(row.slots === steps[0].slots && row.emitted_slots <= row.slots
      && row.distinct_raw_facts <= row.emitted_slots
      && row.right_slots + row.wrong_slots + row.mixed_slots + row.unjudged_slots === row.emitted_slots,
    `${document.id}/${row.step} has incoherent emitted/unjudged diagnostics`);
    assert(finite(row.fixed_target_gold_log_p_sum), `${document.id}/${row.step} requires a finite likelihood sum`);
    const unavailable = row.gold_likelihood_unavailable_documents === 1;
    assert(row.fixed_target_gold_targets === (unavailable ? 0 : gold), `${document.id}/${row.step} changed fixed likelihood target count`);
    assert(!unavailable || row.fixed_target_gold_log_p_sum === 0, `${document.id}/${row.step} unavailable likelihood must not contribute a sum`);
  }
  return steps;
}

function fixedEvents(document, likelihood, slots, expectedCalls) {
  const events = likelihood.fixed_events;
  assert(events && typeof events === "object", `${document.id} schema gap: fixed_events membership is absent`);
  const hashes = likelihood.fixed_event_sha256_by_step;
  assert(Array.isArray(hashes) && hashes.length === expectedCalls,
    `${document.id} requires fixed event hashes for every call 1..${expectedCalls}`);
  const digest = createHash("sha256").update(JSON.stringify(events)).digest("hex");
  for (const value of hashes) assert(hash(value, `${document.id} fixed event hash`) === digest,
    `${document.id} changed fixed event membership/hash`);
  assert(["owners", "values", "groups", "known", "bytes"].every((field) => Array.isArray(events[field]))
    && integer(events.group_count) && integer(events.byte_alias_count), `${document.id} invalid fixed event schema`);
  const rows = events.owners.length, positives = likelihood.triples.length;
  assert(events.values.length === rows * 5 && events.groups.length === rows && events.bytes.length === rows
    && events.known.length === events.group_count * 5, `${document.id} fixed event row dimensions differ`);
  assert(events.values.every(integer) && events.known.every((value) => typeof value === "boolean"),
    `${document.id} invalid fixed token/known inputs`);
  assert(events.group_count === (document.source === "redocred" ? slots : positives),
    `${document.id} changed fixed event group count`);
  const groups = Array.from({ length: events.group_count }, () => []);
  let aliases = 0;
  for (let row = 0; row < rows; row++) {
    const group = events.groups[row], owner = events.owners[row], bytes = events.bytes[row];
    assert(integer(group) && group < groups.length && integer(owner) && owner < slots,
      `${document.id} invalid fixed event owner/group`);
    assert(Array.isArray(bytes) && bytes.every((alias) => Array.isArray(alias) && alias.length === 4 && alias.every(integer))
      && new Set(bytes.map((alias) => JSON.stringify(alias))).size === bytes.length,
    `${document.id} invalid fixed byte alternatives`);
    aliases += bytes.length;
    groups[group].push({ owner, values: events.values.slice(row * 5, row * 5 + 5), bytes });
  }
  const owners = new Set();
  for (const [group, alternatives] of groups.entries()) {
    assert(alternatives.length > 0 && alternatives.every((row) => row.owner === alternatives[0].owner),
      `${document.id} fixed event group has missing or mixed owners`);
    const owner = alternatives[0].owner, positive = group < positives;
    assert(!owners.has(owner), `${document.id} duplicate fixed event owner`);
    owners.add(owner);
    assert(isDeepStrictEqual(events.known.slice(group * 5, group * 5 + 5),
      positive ? [true, true, true, true, true] : [true, false, false, false, false]),
    `${document.id} changed fixed known mask`);
    assert(new Set(alternatives.map((row) => JSON.stringify(row.values))).size === alternatives.length,
      `${document.id} duplicate fixed token alternative`);
    if (positive) {
      assert(owner === likelihood.training_assignment[group]
        && alternatives.every((row) => row.values[0] === likelihood.triples[group].triple[2] && row.bytes.length > 0),
      `${document.id} changed fixed positive owner/label/aliases`);
    } else {
      assert(!likelihood.training_assignment.includes(owner) && alternatives.length === 1
        && alternatives[0].values.slice(1).every((value) => value === 0) && alternatives[0].bytes.length === 0,
      `${document.id} changed fixed EMPTY owner/inputs`);
    }
  }
  assert(aliases === events.byte_alias_count, `${document.id} fixed byte alias count differs`);
  return { fixed_event_sha256: digest, fixed_event_sha256_by_step: [...hashes],
    fixed_event_group_count: events.group_count, fixed_event_alternative_rows: rows, fixed_event_byte_alias_count: aliases };
}

function fixedTargets(document, stage, steps, expectedCalls, gaps) {
  const field = `modes.proposed_entities.loss_stages.documents[${document.id}].gold_likelihood`;
  const targetCount = steps[0].counts[0] + steps[0].counts[2];
  let gold;
  if (stage?.gold_triples !== undefined) {
    gold = tripleSet(stage.gold_triples, document.id);
    assert(gold.size === targetCount, `${document.id} changed fixed gold membership/count`);
  } else {
    gap(gaps, `${field}/../gold_triples`, "Gold triple membership is absent; equal counts do not prove equal targets.");
  }
  const likelihood = stage?.gold_likelihood;
  const result = {
    source: document.source, language: document.language, id: document.id, record_sha256: document.record_sha256,
    target_count: targetCount, gold_triples: stage?.gold_triples ?? null,
    triple_membership_and_training_slots_verified: false,
    canonical_event_membership_immutable: false,
    unavailable: likelihood?.unavailable ?? null,
    unavailable_steps: steps.filter((row) => row.gold_likelihood_unavailable_documents === 1).map((row) => row.step),
  };
  if (!likelihood) {
    gap(gaps, field, "Fixed-target triples and first-call assignment are absent; membership cannot be proved from aggregate counts.");
    return result;
  }
  if (likelihood.unavailable !== undefined && likelihood.unavailable !== null) {
    assert(typeof likelihood.unavailable === "string" && likelihood.unavailable.length > 0, `${document.id} has an invalid unavailable reason`);
    assert(result.unavailable_steps.length === expectedCalls, `${document.id} unavailable likelihood was scored`);
    gap(gaps, field, `Fixed-target likelihood unavailable: ${likelihood.unavailable}`);
    // An explicit failure may leave a partial assignment/trace. Preserve it as
    // diagnostic evidence, never present it as complete fixed membership.
    return { ...result, triples: structuredClone(likelihood.triples ?? null), training_assignment: structuredClone(likelihood.training_assignment ?? null) };
  }
  if (!Array.isArray(likelihood.triples) || !Array.isArray(likelihood.training_assignment)) {
    gap(gaps, field, "Fixed-target triples or training_assignment are absent; fixed membership is not established.");
    return result;
  }
  const members = tripleSet(likelihood.triples.map((row) => row.triple), document.id);
  assert(members.size === targetCount && likelihood.training_assignment.length === targetCount,
    `${document.id} changed fixed target membership/count`);
  assert(!gold || (gold.size === members.size && [...gold].every((key) => members.has(key))), `${document.id} changed fixed target membership`);
  assert(likelihood.training_assignment.every((slot) => integer(slot) && slot < steps[0].slots)
    && new Set(likelihood.training_assignment).size === targetCount, `${document.id} has an invalid fixed target assignment`);
  const sums = Array(expectedCalls).fill(0);
  const available = Array(expectedCalls).fill(true);
  for (const [index, triple] of likelihood.triples.entries()) {
    completeSteps(triple.steps, expectedCalls, (row) => row?.step, `${document.id} fixed target ${index}`);
    for (const [call, row] of triple.steps.entries()) {
      assert(row.training_slot === likelihood.training_assignment[index], `${document.id}/${row.step} changed fixed training target slot`);
      // best_slot is deliberately not fixed: this summary uses training_slot.
      if (finite(row.training_joint_log_p)) sums[call] += row.training_joint_log_p;
      else {
        assert(row.training_joint_log_p === null, `${document.id}/${row.step} missing fixed target log probability`);
        available[call] = false;
      }
    }
  }
  for (const [call, row] of steps.entries()) {
    assert(available[call] === (row.gold_likelihood_unavailable_documents === 0), `${document.id}/${row.step} likelihood availability differs`);
    if (available[call]) assert(Math.abs(sums[call] - row.fixed_target_gold_log_p_sum)
      <= 1e-9 * Math.max(1, Math.abs(sums[call])), `${document.id}/${row.step} fixed target likelihood sum differs`);
  }
  const events = fixedEvents(document, likelihood, steps[0].slots, expectedCalls);
  return { ...result, ...events, triples: likelihood.triples.map((row) => structuredClone(row.triple)),
    training_assignment: [...likelihood.training_assignment], triple_membership_and_training_slots_verified: Boolean(gold),
    canonical_event_membership_immutable: true };
}

/**
 * Summarize the current eval_modes v3 schema, without any quality/admission rule.
 * Calls are actual ordered readouts, not vector-position relabeling. Gold means
 * are null if any document is unavailable; emitted unjudged slots are never FP.
 *
 * Fixed canonical event inputs are hashed on every call and checked against the
 * serialized union. This proves immutability of reported inputs, not their raw
 * boundary meaning without the immutable source/tokenizer. The report has no
 * evaluator source digest: binary/model/cohort expectations come from the caller.
 */
export function summarizer(report, { expectedCalls = 12, modelSha256, evaluatorSha256, cohortSha256 } = {}) {
  assert(Number.isSafeInteger(expectedCalls) && expectedCalls >= 2, "expectedCalls must be an integer >= 2");
  assert(report?.version === 3, "Requires eval_modes report version 3");
  for (const [field, expected] of [["model_sha256", modelSha256], ["evaluator_sha256", evaluatorSha256]]) {
    hash(expected, `Expected ${field}`);
    assert(hash(report[field], field) === expected, `${field} differs from the frozen expectation`);
  }
  hash(cohortSha256, "Expected cohort_sha256");
  assert(hash(report.cohort?.sha256, "cohort.sha256") === cohortSha256, "cohort.sha256 differs from the frozen expectation");
  hash(report.posterior_policy_sha256, "posterior_policy_sha256");
  const mechanism = report.manifest?.ablation_switches;
  for (const [field, expected] of Object.entries(currentMechanism)) {
    assert(mechanism?.[field] === expected, `Current mechanism identity required: manifest.ablation_switches.${field}`);
  }
  assert(mechanism.reverse_transitions === String(expectedCalls) && report.query_policy?.steps === expectedCalls,
    `Mechanism/query policy must declare ${expectedCalls} calls`);
  for (const field of ["circuit_policy", "gaussian_noise", "grid_family", "grid_solver", "grid_solver_hash", "relation_grid_hash"]) {
    assert(typeof mechanism[field] === "string" && mechanism[field], `Missing mechanism identity: ${field}`);
  }
  assert(report.candidate_selection_policy === mechanism.candidate_selection_policy, "Candidate selection policy identity differs");
  assert(Array.isArray(report.manifest.files), "Missing bundle file hashes");
  for (const file of report.manifest.files) hash(file.sha256, `manifest.files/${file.file}`);
  const weights = report.manifest.files.filter((file) => file.file === "model.bpk");
  assert(weights.length === 1 && weights[0].sha256 === report.model_sha256, "Manifest model hash differs");
  const records = report.cohort.records;
  const mode = report.modes?.proposed_entities;
  assert(Array.isArray(records) && records.length === 40 && Array.isArray(mode?.documents)
    && mode.documents.length === 40, "Scheduled summary requires exactly 40 documents");
  const keys = new Set(), hashes = new Set();
  for (const record of records) {
    const key = identity(record);
    hash(record.record_sha256, `${record.id} record_sha256`);
    assert(!keys.has(key) && !hashes.has(record.record_sha256), "Scheduled cohort requires 40 unique documents");
    keys.add(key); hashes.add(record.record_sha256);
  }
  assert(mode.status === "complete" && mode.documents_total === 40 && mode.documents_evaluated === 40
    && mode.documents_skipped === 0 && Array.isArray(mode.failures) && mode.failures.length === 0,
  "Scheduled summary requires complete document coverage without skips");
  const gaps = [];
  gap(gaps, "evaluator_source_sha256", "eval_modes v3 does not serialize an evaluator source-code digest; evaluator_sha256 is the binary SHA256, not source provenance.");
  if (report.cohort.manifest?.source_sha256 !== undefined) hash(report.cohort.manifest.source_sha256, "cohort.manifest.source_sha256");
  else gap(gaps, "cohort.manifest.source_sha256", "Cohort source-file bytes are not identified by this report.");
  const stages = mode.loss_stages?.documents;
  const stagesById = new Map();
  if (stages !== undefined) {
    assert(Array.isArray(stages) && stages.length === 40, "Fixed target documents require exact cohort coverage");
    for (const stage of stages) {
      const key = identity(stage);
      assert(keys.has(key) && !stagesById.has(key), "Fixed target document inventory differs");
      stagesById.set(key, stage);
    }
  }
  const first = totalStep(1), last = totalStep(expectedCalls), targets = [];
  const finalOutput = { emitted_positive_slots: 0, unscored_positive_slots: 0 };
  for (const [index, document] of mode.documents.entries()) {
    assert(identity(document) === identity(records[index]) && document.record_sha256 === records[index].record_sha256,
      "Ordered cohort and evaluated document identities differ");
    const steps = documentSteps(document, expectedCalls);
    targets.push(fixedTargets(document, stagesById.get(identity(document)), steps, expectedCalls, gaps));
    add(first, steps[0]); add(last, steps[expectedCalls - 1]);
    for (const field of Object.keys(finalOutput)) {
      assert(integer(document.counts?.[field]), `${document.id} missing final ${field}`);
      finalOutput[field] += document.counts[field];
    }
  }
  return {
    version: 1, kind: "scheduled-diffusion-summary", expected_calls: expectedCalls, documents: records.length,
    provenance: {
      report_version: report.version, bundle: report.bundle,
      evaluator_sha256: report.evaluator_sha256, model_sha256: report.model_sha256,
      posterior_policy_sha256: report.posterior_policy_sha256,
      manifest: structuredClone(report.manifest), cohort: structuredClone(report.cohort),
      query_policy: structuredClone(report.query_policy), candidate_selection_policy: report.candidate_selection_policy,
      diagnostic_soft_evidence: structuredClone(report.diagnostic_soft_evidence),
      diagnostic_oracle_gold_proposals: report.diagnostic_oracle_gold_proposals,
    },
    first: finishStep(first), last: finishStep(last),
    final_output_diagnostics: finalOutput,
    fixed_targets: { documents_verified: targets.filter((row) => row.triple_membership_and_training_slots_verified
        && row.canonical_event_membership_immutable).length,
      verification_scope: "Serialized gold triple IDs, frozen training slots, and identical canonical event owner/token/known/byte-alternative inputs at every call; raw boundary meaning still requires the immutable source/tokenizer.", documents: targets },
    schema_gaps: gaps,
  };
}
