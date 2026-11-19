import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { summarizer } from "./scheduled-diffusion-summary.mjs";

const sha = (value) => createHash("sha256").update(value).digest("hex");
const options = { modelSha256: sha("model"), evaluatorSha256: sha("evaluator"), cohortSha256: sha("cohort") };
const mechanism = {
  model: "multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12",
  state_policy: "canonical_raw_boundary_none_inactive_centered_y_log_simplex_v1",
  forward_policy: "support_calibrated_gaussian_markov_terminal_erasure_v1",
  reverse_policy: "whole_document_clean_joint_gaussian_bridge_mixture_v1",
  time_policy: "five_semantic_fields_j_a_sigma_silu15_64_2h_v1",
  completion_policy: "frozen_hidden_canonical_joint_completion_with_entropy_v1",
  candidate_selection_policy: "inclusion_probability_trajectory_mean_union_candidates_expected_f1_top_k_total160_v8",
  report_policy: "actual_noise_calls_fixed_document_targets_first_last_v1",
  circuit_policy: "codpula_weighted_shared_document_z16_v1",
  gaussian_noise: "indexed-mix32-open23-f32-box-muller-ordered-center-v1",
  grid_family: "unit-scale-map-excess-linear-v1",
  grid_solver: "normal-cdf-cephes-simpson64-check128-bisect48-f64-v1",
  grid_solver_hash: "0123456789abcdef", relation_grid_hash: "fedcba9876543210",
};
function eventUnion() {
  // Exact RawEvents layout: values flatten five token fields per alternative;
  // known flattens five flags per GROUP, not per alternative. Groups 2/3 EMPTY.
  return {
    owners: [0, 0, 1, 2, 3],
    values: [1, 2, 3, 4, 5, 1, 3, 3, 4, 5, 2, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    groups: [0, 0, 1, 2, 3],
    known: [true, true, true, true, true, true, true, true, true, true,
      true, false, false, false, false, true, false, false, false, false],
    bytes: [[[0, 1, 0, 1], [1, 1, 0, 1]], [[0, 1, 0, 1]], [[0, 1, 0, 1]], [], []],
    group_count: 4, byte_alias_count: 4,
  };
}
function rehash(likelihood, calls = 12) {
  likelihood.fixed_event_sha256_by_step = Array(calls).fill(sha(JSON.stringify(likelihood.fixed_events)));
}
function fixture(calls = 12) {
  const records = Array.from({ length: 40 }, (_, index) => ({
    source: "redocred", language: "en", id: `doc-${index}`, record_sha256: sha(`record-${index}`),
  }));
  const documents = records.map((record) => {
    const steps = Array.from({ length: calls }, (_, index) => ({
      step: index + 1, documents: 1, slots: 4, emitted_slots: 3, distinct_raw_facts: 3,
      right_slots: index === calls - 1 ? 2 : 1, wrong_slots: index === calls - 1 ? 0 : 1,
      mixed_slots: 0, unjudged_slots: 1, counts: index === calls - 1 ? [2, 0, 0] : [1, 1, 1],
      fixed_target_gold_log_p_sum: -3 * (index + 1), fixed_target_gold_targets: 2,
      gold_likelihood_unavailable_documents: 0,
    }));
    return { ...record, counts: { tp: 2, fp: 0, fn_: 0, emitted_positive_slots: 3, unscored_positive_slots: 1 },
      step_counts: steps.map((row) => [row.step, [...row.counts]]),
      diffusion: { source: record.source, record_sha256: record.record_sha256, steps, rows: [] } };
  });
  const stages = records.map(({ source, language, id }) => {
    const gold_triples = [[0, 1, 1], [1, 2, 2]];
    const gold_likelihood = {
      training_assignment: [0, 1], fixed_events: eventUnion(),
      triples: gold_triples.map((triple, target) => ({ triple: [...triple],
        steps: Array.from({ length: calls }, (_, call) => ({ step: call + 1,
          best_slot: (call + target) % 4, training_slot: target,
          joint_log_p: -0.1, factor_log_p: [-0.1, 0, 0, 0, 0],
          training_joint_log_p: -(target + 1) * (call + 1),
          training_factor_log_p: [-(target + 1) * (call + 1), 0, 0, 0, 0] })) })),
    };
    rehash(gold_likelihood, calls);
    return { source, language, id, gold_triples, gold_likelihood };
  });
  return {
    version: 3, bundle: "/immutable/bundle", model_sha256: options.modelSha256,
    evaluator_sha256: options.evaluatorSha256, posterior_policy_sha256: sha("posterior-policy"),
    manifest: { format: "dre-triplet-checkpoint-bundle-1", phase: 2, optimizer_steps: 100,
      relation_prior: "fixture", ablation_switches: { ...mechanism, reverse_transitions: String(calls) },
      files: [{ file: "model.bpk", sha256: options.modelSha256 }, { file: "config.json", sha256: sha("config") },
        { file: "tokenizer.json", sha256: sha("tokenizer") }] },
    candidate_selection_policy: mechanism.candidate_selection_policy,
    diagnostic_soft_evidence: { kind: "full" }, diagnostic_oracle_gold_proposals: false,
    query_policy: { minimum_slots: 256, long_document_slots: "next_power_of_two(max(256,ceil(tokens/2)))", steps: calls },
    cohort: { sha256: options.cohortSha256, records, manifest_sha256: sha("cohort-manifest"),
      manifest: { source_file: "/immutable/cohort.jsonl", source_sha256: sha("cohort-source") } },
    modes: { proposed_entities: { status: "complete", documents_total: 40, documents_evaluated: 40,
      documents_skipped: 0, failures: [], documents, loss_stages: { documents: stages } } },
  };
}
const document = (report) => report.modes.proposed_entities.documents[0];
const likelihood = (report) => report.modes.proposed_entities.loss_stages.documents[0].gold_likelihood;

test("sums exactly forty current twelve-call documents, preserving actual provenance and unscored diagnostics", () => {
  const report = fixture(), original = structuredClone(report);
  const summary = summarizer(report, options);
  expect(summary.expected_calls).toBe(12);
  expect(summary.documents).toBe(40);
  expect(summary.first).toMatchObject({ step: 1, counts: [40, 40, 40], documents: 40,
    fixed_target_gold_log_p_sum: -120, fixed_target_gold_targets: 80, fixed_target_gold_log_p: -1.5,
    gold_likelihood_unavailable_documents: 0, emitted_slots: 120, unjudged_slots: 40 });
  expect(summary.last).toMatchObject({ step: 12, counts: [80, 0, 0],
    fixed_target_gold_log_p_sum: -1440, fixed_target_gold_targets: 80, fixed_target_gold_log_p: -18,
    emitted_slots: 120, unjudged_slots: 40 });
  expect(summary.final_output_diagnostics).toEqual({ emitted_positive_slots: 120, unscored_positive_slots: 40 });
  expect(summary.provenance.model_sha256).toBe(options.modelSha256);
  expect(summary.provenance.evaluator_sha256).toBe(options.evaluatorSha256);
  expect(summary.provenance.posterior_policy_sha256).toBe(report.posterior_policy_sha256);
  expect(summary.provenance.manifest).toEqual(report.manifest);
  expect(summary.provenance.cohort).toEqual(report.cohort);
  expect(summary.fixed_targets.documents_verified).toBe(40);
  expect(summary.fixed_targets.documents[0]).toMatchObject({ target_count: 2, training_assignment: [0, 1],
    canonical_event_membership_immutable: true, fixed_event_byte_alias_count: 4,
    fixed_event_sha256: likelihood(report).fixed_event_sha256_by_step[0] });
  expect(summary.schema_gaps).toEqual([expect.objectContaining({ field: "evaluator_source_sha256" })]);
  expect(summary.admitted).toBeUndefined();
  expect(report).toEqual(original);
});

test("rejects historical four-call reports without a fallback and requires explicit coherent K", () => {
  expect(() => summarizer(fixture(4), options)).toThrow("12 calls");
  const report = fixture(7);
  expect(summarizer(report, { ...options, expectedCalls: 7 }).last.step).toBe(7);
  for (const expectedCalls of [0, 1, 1.5, "12"]) {
    expect(() => summarizer(fixture(), { ...options, expectedCalls })).toThrow("expectedCalls");
  }
});

test("rejects missing, reordered, duplicate and additional actual or target calls", () => {
  for (const select of [(report) => document(report).diffusion.steps,
    (report) => document(report).step_counts, (report) => likelihood(report).triples[0].steps]) {
    for (const mutate of [(rows) => rows.splice(5, 1),
      (rows) => { [rows[4], rows[5]] = [rows[5], rows[4]]; },
      (rows) => { rows[5] = structuredClone(rows[4]); }, (rows) => rows.push(structuredClone(rows.at(-1)))]) {
      const report = fixture(); mutate(select(report));
      expect(() => summarizer(report, options)).toThrow("complete ordered steps 1..12");
    }
  }
});

test("rejects changed fixed target counts, membership, assignment and likelihood sums", () => {
  for (const [mutate, message] of [
    [(report) => { document(report).diffusion.steps[5].fixed_target_gold_targets = 1; }, "fixed likelihood target count"],
    [(report) => { likelihood(report).triples[0].triple = [0, 2, 1]; }, "fixed target membership"],
    [(report) => { likelihood(report).triples[0].steps[5].training_slot = 3; }, "fixed training target slot"],
    [(report) => { likelihood(report).training_assignment = [0, 0]; }, "fixed target assignment"],
    [(report) => { likelihood(report).triples[0].steps[5].training_joint_log_p -= 1; }, "likelihood sum differs"],
    [(report) => { likelihood(report).triples.push(structuredClone(likelihood(report).triples[0])); }, "duplicate fixed targets"],
  ]) {
    const report = fixture(); mutate(report);
    expect(() => summarizer(report, options)).toThrow(message);
  }
});

test("requires twelve identical event hashes bound to the serialized canonical event union", () => {
  for (const [mutate, message] of [
    [(gold) => { delete gold.fixed_events; }, "schema gap: fixed_events"],
    [(gold) => { gold.fixed_event_sha256_by_step.pop(); }, "every call 1..12"],
    [(gold) => { gold.fixed_event_sha256_by_step[5] = sha("changed-event"); }, "changed fixed event membership/hash"],
    [(gold) => { gold.fixed_events.bytes[0][0][0] = 9; }, "changed fixed event membership/hash"],
    [(gold) => { gold.fixed_events.values[1] = 9; }, "changed fixed event membership/hash"],
  ]) {
    const report = fixture(); mutate(likelihood(report));
    expect(() => summarizer(report, options)).toThrow(message);
  }
});

test("rejects malformed fixed owners, known fields, token groups and byte aliases even with consistent hashes", () => {
  for (const [mutate, message] of [
    [(events) => { events.owners[0] = 3; }, "missing or mixed owners"],
    [(events) => { events.known[0] = false; }, "fixed known mask"],
    [(events) => { events.bytes[0] = []; }, "positive owner/label/aliases"],
    [(events) => { events.bytes[0][0].pop(); }, "fixed byte alternatives"],
    [(events) => { events.byte_alias_count++; }, "byte alias count differs"],
    [(events) => { events.groups[0] = 20; }, "owner/group"],
    [(events) => { events.values.pop(); }, "row dimensions"],
  ]) {
    const report = fixture(), gold = likelihood(report); mutate(gold.fixed_events); rehash(gold);
    expect(() => summarizer(report, options)).toThrow(message);
  }
});

test("retains explicit unavailable likelihood counts, reasons and unscored emissions without inventing a gold mean", () => {
  const report = fixture(), gold = likelihood(report);
  gold.unavailable = "gold triplet has no exact source representation";
  gold.triples = []; gold.training_assignment = []; gold.fixed_events = null; gold.fixed_event_sha256_by_step = [];
  for (const step of document(report).diffusion.steps) {
    step.fixed_target_gold_targets = 0; step.fixed_target_gold_log_p_sum = 0; step.gold_likelihood_unavailable_documents = 1;
  }
  const summary = summarizer(report, options);
  expect(summary.first).toMatchObject({ counts: [40, 40, 40], fixed_target_gold_targets: 78,
    fixed_target_gold_log_p_sum: -117, gold_likelihood_unavailable_documents: 1, fixed_target_gold_log_p: null, unjudged_slots: 40 });
  expect(summary.last).toMatchObject({ counts: [80, 0, 0], fixed_target_gold_targets: 78,
    fixed_target_gold_log_p_sum: -1404, gold_likelihood_unavailable_documents: 1, fixed_target_gold_log_p: null });
  expect(summary.fixed_targets.documents_verified).toBe(39);
  expect(summary.fixed_targets.documents[0]).toMatchObject({ unavailable: gold.unavailable,
    unavailable_steps: Array.from({ length: 12 }, (_, index) => index + 1), canonical_event_membership_immutable: false });
  expect(summary.schema_gaps.some((row) => row.reason.includes(gold.unavailable))).toBe(true);
  expect(summary.final_output_diagnostics.unscored_positive_slots).toBe(40);
});

test("retains a null gold probability at an actual call as unavailable, not a zero likelihood", () => {
  const report = fixture();
  likelihood(report).triples[0].steps[11].training_joint_log_p = null;
  Object.assign(document(report).diffusion.steps[11], {
    fixed_target_gold_targets: 0, fixed_target_gold_log_p_sum: 0, gold_likelihood_unavailable_documents: 1,
  });
  const summary = summarizer(report, options);
  expect(summary.first.fixed_target_gold_log_p).toBe(-1.5);
  expect(summary.last.fixed_target_gold_log_p).toBeNull();
  expect(summary.last.gold_likelihood_unavailable_documents).toBe(1);
  expect(summary.fixed_targets.documents[0].unavailable_steps).toEqual([12]);
});

test("reports absent target membership as a schema gap instead of asserting it from fixed counts", () => {
  const report = fixture(); delete report.modes.proposed_entities.loss_stages;
  const summary = summarizer(report, options);
  expect(summary.fixed_targets.documents_verified).toBe(0);
  expect(summary.fixed_targets.documents.every((row) => row.canonical_event_membership_immutable === false)).toBe(true);
  expect(summary.schema_gaps.some((row) => row.reason.includes("membership cannot be proved"))).toBe(true);
});

test("requires exactly forty unique documents and complete ordered cohort coverage", () => {
  for (const [mutate, message] of [
    [(report) => { report.cohort.records.pop(); }, "exactly 40"],
    [(report) => { report.cohort.records[1] = structuredClone(report.cohort.records[0]); }, "40 unique"],
    [(report) => { report.cohort.records[1].record_sha256 = report.cohort.records[0].record_sha256; }, "40 unique"],
    [(report) => { [report.modes.proposed_entities.documents[0], report.modes.proposed_entities.documents[1]]
      = [report.modes.proposed_entities.documents[1], report.modes.proposed_entities.documents[0]]; }, "Ordered cohort"],
    [(report) => { report.modes.proposed_entities.documents_skipped = 1; }, "without skips"],
    [(report) => { report.modes.proposed_entities.loss_stages.documents.pop(); }, "exact cohort coverage"],
  ]) {
    const report = fixture(); mutate(report);
    expect(() => summarizer(report, options)).toThrow(message);
  }
});

test("requires actual current mechanism and independently expected model/binary/cohort hashes", () => {
  for (const key of ["modelSha256", "evaluatorSha256", "cohortSha256"]) {
    expect(() => summarizer(fixture(), { ...options, [key]: sha("different") })).toThrow("frozen expectation");
    expect(() => summarizer(fixture(), { ...options, [key]: undefined })).toThrow("requires a SHA256");
  }
  for (const [mutate, message] of [
    [(report) => { delete report.posterior_policy_sha256; }, "posterior_policy_sha256"],
    [(report) => { report.manifest.ablation_switches.model = "historical-soft-mask-model"; }, "Current mechanism identity"],
    [(report) => { delete report.manifest.ablation_switches.report_policy; }, "Current mechanism identity"],
    [(report) => { report.manifest.files[0].sha256 = sha("different-model"); }, "Manifest model hash differs"],
    [(report) => { report.candidate_selection_policy = "other-policy"; }, "selection policy identity"],
    [(report) => { delete document(report).counts.unscored_positive_slots; }, "unscored_positive_slots"],
  ]) {
    const report = fixture(); mutate(report);
    expect(() => summarizer(report, options)).toThrow(message);
  }
});
