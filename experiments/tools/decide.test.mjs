import { afterEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { appendResult, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, decide } from "./decide.mjs";
import { parseMetric, validateEntry, validateEntryFile } from "./validate-entry.mjs";

const temporaryDirectories = [];
afterEach(async () => {
  await Promise.all(temporaryDirectories.splice(0).map((path) => rm(path, { recursive: true, force: true })));
});
async function temporaryDirectory() {
  const path = await mkdtemp(join(tmpdir(), "experiment-decisions-"));
  temporaryDirectories.push(path);
  return path;
}

function entry(signature = [{ metric: "precision", direction: "up", min_effect: 0 }], guardrails = []) {
  return {
    id: "H001-synthetic-signature",
    created: "2026-11-06T00:00:00Z",
    status: "registered",
    claim: "The treatment improves scored-output precision.",
    mechanism: "Changes selected endpoint boundaries.",
    signature,
    guardrails,
    confounders: ["Document length"],
    tests: [{ tier: 1, kind: "offline", cost_minutes: 0,
      control: { kind: "report", path: "/tmp/control.json" },
      treatment: { kind: "report", path: "/tmp/treatment.json" } }],
    review: { status: "approved", notes: "Criteria fixed before comparison." },
    decision: null,
  };
}

describe("historical trainer action schema", () => {
  function validateTreatment(fields) {
    const registration = entry();
    Object.assign(registration.tests[0], {
      kind: "train_probe",
      treatment: { kind: "train_probe", bundle: "/start", prod_train: "/trainer", options: "/options.json",
        eval: "/eval", documents: 2, eval_args: [], updates: 8, option_overrides: {}, ...fields },
    });
    return validateEntry(registration);
  }

  test("accepts a pinned guard restart and rejects malformed continuations", () => {
    const digest = "a".repeat(64);
    const continuation = { directory: "/run", timing: "/run/timing.json", manifest_sha256: digest,
      previous_action_sha256: digest, finish_sha256: digest, timing_sha256: digest };
    expect(validateTreatment({ guard_resumes: { max_restarts: 15, continuation } })).toEqual([]);
    for (const change of [{ directory: "relative" }, { timing_sha256: "wrong" }, { extra: true }]) {
      expect(validateTreatment({ guard_resumes: { max_restarts: 1, continuation: { ...continuation, ...change } } })
        .join(" ")).toContain("treatment.guard_resumes.continuation");
    }
    for (const max_restarts of [0, 16, -1, "15", Infinity]) {
      expect(validateTreatment({ guard_resumes: { max_restarts } }).join(" ")).toContain("treatment.guard_resumes");
    }
  });

  test("accepts increasing snapshot steps without guard restarts", () => {
    expect(validateTreatment({ snapshot_steps: [3, 4] })).toEqual([]);
    for (const fields of [{ snapshot_steps: [4, 3] }, { snapshot_steps: [3, 3] }, { snapshot_steps: [] },
      { snapshot_steps: [3], guard_resumes: { max_restarts: 1 } }]) {
      expect(validateTreatment(fields).join(" ")).toContain("treatment.snapshot_steps");
    }
  });
});

function document(id, counts = {}, source = "redfm", stages = {}) {
  return {
    id, source, language: "en", record_sha256: `record-${id}`,
    counts: { tp: 1, fp: 1, fn_: 1, span_matched: 1, span_gold: 2, pair_covered: 1, pair_gold: 2, ...counts },
    stages: { gold: 2, pair_not_in_pool: 1,
      pool_endpoint_widths: [0, 0, 0, 0, 0, 8, 2, 0, 0, 0, 0],
      chosen_endpoint_widths: [0, 0, 0, 0, 0, 4, 6, 0, 0, 0, 0], ...stages },
  };
}

function report(documents, cohort = "paired-cohort") {
  return {
    evaluator_sha256: "shared-evaluator",
    model_sha256: "shared-weights",
    cohort: { sha256: cohort, records: documents.map(({ id, source, language, record_sha256 }) => ({ id, source, language, record_sha256 })) },
    modes: { proposed_entities: {
      documents: documents.map(({ stages, ...row }) => row),
      // Match existing report rows: stages do not carry record_sha256.
      loss_stages: { documents: documents.map(({ id, source, language, stages }) => ({ id, source, language, stages })) },
    } },
  };
}

const metric = (name, direction = "up", min_effect = 0, sources) => ({ metric: name, direction, min_effect, ...(sources ? { sources } : {}) });

function simplePair(controlCounts, treatmentCounts) {
  return [report([document("one", controlCounts), document("two", controlCounts)]),
    report([document("one", treatmentCounts), document("two", treatmentCounts)])];
}

describe("paired document decisions", () => {
  test("computes precision, recall and F1 as ratios of sums, and tp/fp as sums", () => {
    const control = report([document("small", { tp: 1, fp: 0, fn_: 0 }), document("large", { tp: 0, fp: 9, fn_: 9 })]);
    const treatment = report([document("small", { tp: 1, fp: 0, fn_: 0 }), document("large", { tp: 4, fp: 5, fn_: 5 })]);
    const result = decide(entry([metric("precision"), metric("recall"), metric("f1"), metric("tp"), metric("fp", "down")]), control, treatment);
    for (const estimate of result.signature.slice(0, 3)) {
      expect(estimate.control).toBeCloseTo(0.1, 12);
      expect(estimate.treatment).toBeCloseTo(0.5, 12);
      expect(estimate.point_estimate).toBeCloseTo(0.4, 12);
      expect(estimate.n_documents).toBe(2);
    }
    expect(result.signature[3].point_estimate).toBe(4);
    expect(result.signature[4].point_estimate).toBe(-4);
  });

  test("filters by source and treats missing or empty sources as all", () => {
    const control = report([document("a", { tp: 1, fp: 9 }, "redfm"), document("b", { tp: 9, fp: 1 }, "sredfm")]);
    const treatment = report([document("a", { tp: 5, fp: 5 }, "redfm"), document("b", { tp: 1, fp: 9 }, "sredfm")]);
    const result = decide(entry([metric("precision", "up", 0.3, ["redfm"]), metric("precision"), metric("precision", "up", 0, [])]), control, treatment);
    expect(result.signature[0].point_estimate).toBeCloseTo(0.4, 12);
    expect(result.signature[0].n_documents).toBe(1);
    expect(result.signature[0].ci95).toBeNull();
    expect(result.signature[0].passed).toBe(false);
    expect(result.signature[1].point_estimate).toBeCloseTo(-0.2, 12);
    expect(result.signature[2]).toEqual(result.signature[1]);
    expect(() => decide(entry([metric("precision", "up", 0, ["missing"])]), control, treatment)).toThrow("No overlapping documents");
  });

  test("repeated exposure to one canonical document cannot pass a signature or clear a guardrail", () => {
    const early = document("one", { tp: 1, fp: 9 });
    const revised = document("one", { tp: 7, fp: 3 });
    const single = decide(entry([metric("precision")], [{ metric: "recall", direction: "not_down", tolerance: 0 }]),
      report([early, early]), report([revised, revised]));
    expect(single.n_documents).toBe(1);
    expect(single.signature[0].point_estimate).toBeCloseTo(0.6, 12);
    expect(single.signature[0].ci95).toBeNull();
    expect(single.guardrails[0].ci95).toBeNull();
    expect(single.verdict).toBe("INCONCLUSIVE");
  });

  test("requires predicted direction, strict exclusion of zero and minimum effect", () => {
    const [control, treatment] = simplePair({ tp: 2, fp: 8 }, { tp: 5, fp: 5 });
    expect(decide(entry([metric("precision", "up", 0.3)]), control, treatment).verdict).toBe("SURVIVES");
    const tooSmall = decide(entry([metric("precision", "up", 0.31)]), control, treatment);
    expect(tooSmall.verdict).toBe("KILLED");
    expect(tooSmall.reasons.join(" ")).toContain("min_effect");
    expect(decide(entry([metric("precision", "down")]), control, treatment).verdict).toBe("KILLED");
    expect(decide(entry([metric("precision", "down", 0.3)]), treatment, control).verdict).toBe("SURVIVES");
    expect(decide(entry(), control, control).verdict).toBe("KILLED");
    const mixed = report([document("one", { tp: 2, fp: 8 }), document("two", { tp: 2, fp: 8 })]);
    const mixedTreatment = report([document("one", { tp: 5, fp: 5 }), document("two", { tp: 2, fp: 8 })]);
    const uncertain = decide(entry(), mixed, mixedTreatment);
    expect(uncertain.signature[0].point_estimate).toBeGreaterThan(0);
    expect(uncertain.signature[0].ci95[0]).toBe(0);
    expect(uncertain.verdict).toBe("KILLED");
  });

  test("all signatures must pass", () => {
    const [control, treatment] = simplePair({ tp: 2, fp: 8, span_matched: 1 }, { tp: 5, fp: 5, span_matched: 1 });
    const result = decide(entry([metric("precision"), metric("span_recall")]), control, treatment);
    expect(result.signature[0].passed).toBe(true);
    expect(result.signature[1].passed).toBe(false);
    expect(result.verdict).toBe("KILLED");
  });

  test("guardrails enforce tolerance only when the adverse CI excludes zero", () => {
    const [control, treatment] = simplePair({ tp: 2, fp: 8, pair_covered: 8, pair_gold: 10 }, { tp: 5, fp: 5, pair_covered: 7, pair_gold: 10 });
    const guardrail = { metric: "pair_coverage", direction: "not_down", tolerance: 0.11 };
    expect(decide(entry(undefined, [guardrail]), control, treatment).verdict).toBe("SURVIVES");
    const failed = decide(entry(undefined, [{ ...guardrail, tolerance: 0.09 }]), control, treatment);
    expect(failed.guardrails[0].failed).toBe(true);
    expect(failed.verdict).toBe("KILLED");
    const reverse = { metric: "precision", direction: "not_up", tolerance: 0.29 };
    expect(decide(entry(undefined, [reverse]), control, treatment).verdict).toBe("KILLED");
    expect(decide(entry(undefined, [{ ...reverse, tolerance: 0.3 }]), control, treatment).verdict).toBe("SURVIVES");
    const uncertainControl = report([document("one", { tp: 2, fp: 8, pair_covered: 1 }), document("two", { tp: 2, fp: 8, pair_covered: 1 })]);
    const uncertainTreatment = report([document("one", { tp: 5, fp: 5, pair_covered: 0 }), document("two", { tp: 5, fp: 5, pair_covered: 1 })]);
    const uncertain = decide(entry(undefined, [{ ...guardrail, tolerance: 0 }]), uncertainControl, uncertainTreatment);
    expect(uncertain.guardrails[0].ci95[1]).toBe(0);
    expect(uncertain.guardrails[0].failed).toBe(false);
    expect(uncertain.verdict).toBe("SURVIVES");
  });

  test("uses gold-triple rates for stages and buckets 6 onward for width shares", () => {
    const control = report([document("one", {}, "redfm", { gold: 10, pair_not_in_pool: 8 }), document("two", {}, "redfm", { gold: 2, pair_not_in_pool: 2 })]);
    const treatment = report([document("one", {}, "redfm", { gold: 10, pair_not_in_pool: 4,
      pool_endpoint_widths: [0, 0, 0, 0, 0, 9, 0, 1, 0, 0, 0],
      chosen_endpoint_widths: [0, 0, 0, 0, 0, 2, 7, 1, 0, 0, 0] }),
      document("two", {}, "redfm", { gold: 2, pair_not_in_pool: 1,
        pool_endpoint_widths: [0, 0, 0, 0, 0, 9, 1, 0, 0, 0, 0],
        chosen_endpoint_widths: [0, 0, 0, 0, 0, 2, 8, 0, 0, 0, 0] })]);
    const result = decide(entry([metric("stage:pair_not_in_pool", "down"), metric("width_ge64:pool", "down"), metric("width_ge64:chosen", "up")]), control, treatment);
    expect(result.signature[0].control).toBeCloseTo(10 / 12, 12);
    expect(result.signature[0].treatment).toBeCloseTo(5 / 12, 12);
    expect(result.signature[1].control).toBeCloseTo(0.2, 12);
    expect(result.signature[1].treatment).toBeCloseTo(0.1, 12);
    expect(result.signature[2].control).toBeCloseTo(0.6, 12);
    expect(result.signature[2].treatment).toBeCloseTo(0.8, 12);
    expect(result.verdict).toBe("SURVIVES");
  });

  test("computes span and pair coverage as ratios of sums", () => {
    const control = report([document("one", { span_matched: 1, span_gold: 1, pair_covered: 1, pair_gold: 1 }), document("two", { span_matched: 1, span_gold: 9, pair_covered: 1, pair_gold: 9 })]);
    const treatment = report([document("one", { span_matched: 1, span_gold: 1, pair_covered: 1, pair_gold: 1 }), document("two", { span_matched: 5, span_gold: 9, pair_covered: 5, pair_gold: 9 })]);
    const result = decide(entry([metric("span_recall"), metric("pair_coverage")]), control, treatment);
    for (const estimate of result.signature) {
      expect(estimate.control).toBeCloseTo(0.2, 12);
      expect(estimate.treatment).toBeCloseTo(0.6, 12);
    }
  });

  test("computes output diagnostics from summed output, gold and endpoint counts", () => {
    const control = report([
      document("small", { outputs: 2, gold_relations: 1, endpoint_exact: 4, endpoint_unannotated: 0, endpoint_cuts_word: 0 }),
      document("large", { outputs: 18, gold_relations: 4, endpoint_exact: 6, endpoint_unannotated: 20, endpoint_cuts_word: 8 }),
    ]);
    const treatment = report([
      document("small", { outputs: 2, gold_relations: 1, endpoint_exact: 4, endpoint_unannotated: 0, endpoint_cuts_word: 0 }),
      document("large", { outputs: 8, gold_relations: 4, endpoint_exact: 12, endpoint_unannotated: 2, endpoint_cuts_word: 1 }),
    ]);
    const criteria = [metric("outputs_per_gold", "down"), metric("endpoint_exact_share"),
      metric("endpoint_unannotated_share", "down"), metric("endpoint_cuts_word_share", "down")];
    const result = decide(entry(criteria), control, treatment);
    for (const [index, [left, right]] of [[4, 2], [0.25, 0.8], [0.5, 0.1], [0.2, 0.05]].entries()) {
      expect(result.signature[index].control).toBeCloseTo(left, 12);
      expect(result.signature[index].treatment).toBeCloseTo(right, 12);
      expect(result.signature[index].point_estimate).toBeCloseTo(right - left, 12);
    }
    const reversed = structuredClone(treatment);
    reversed.modes.proposed_entities.documents.reverse();
    expect(decide(entry(criteria), control, reversed)).toEqual(result);
  });

  test("output diagnostic ratios handle zero denominators, sources and repeated rows", () => {
    const counts = { outputs: 2, gold_relations: 1, endpoint_exact: 2, endpoint_unannotated: 1, endpoint_cuts_word: 1 };
    const empty = { outputs: 0, gold_relations: 0, endpoint_exact: 0, endpoint_unannotated: 0, endpoint_cuts_word: 0 };
    const control = report([document("a", counts), document("a", counts), document("b", empty, "sredfm")]);
    const treatment = report([document("a", { ...counts, outputs: 4 }), document("a", { ...counts, outputs: 4 }), document("b", empty, "sredfm")]);
    const names = ["outputs_per_gold", "endpoint_exact_share", "endpoint_unannotated_share", "endpoint_cuts_word_share"];
    const result = decide(entry(names.map((name) => metric(name))), control, treatment);
    for (const [index, value] of [2, 0.5, 0.25, 0.25].entries()) expect(result.signature[index].control).toBe(value);
    for (const name of names) {
      const filtered = decide(entry([metric(name, "up", 0, ["sredfm"])]), control, treatment).signature[0];
      expect(filtered.control).toBe(0);
      expect(filtered.treatment).toBe(0);
    }
  });

  test("rejects absent and invalid output diagnostic counts instead of assuming zero", () => {
    const counts = { outputs: 2, gold_relations: 1, endpoint_exact: 2, endpoint_unannotated: 1, endpoint_cuts_word: 1 };
    for (const [name, field] of [["outputs_per_gold", "gold_relations"], ["endpoint_exact_share", "endpoint_exact"],
      ["endpoint_unannotated_share", "endpoint_unannotated"], ["endpoint_cuts_word_share", "endpoint_cuts_word"],
      ["endpoint_exact_share", "outputs"]]) {
      for (const invalid of [undefined, -1, NaN]) {
        const [control, treatment] = simplePair(counts, { ...counts, [field]: invalid });
        expect(() => decide(entry([metric(name)]), control, treatment)).toThrow(`count: ${field}`);
      }
    }
  });

  test("resamples canonical documents in pairs with deterministic row-order-independent intervals", () => {
    const a = document("one", { tp: 1, fp: 9 });
    const b = document("two", { tp: 3, fp: 7 });
    const x = document("one", { tp: 4, fp: 6 });
    const y = document("two", { tp: 6, fp: 4 });
    const first = decide(entry(), report([a, b]), report([x, y]));
    const reordered = decide(entry(), report([b, a]), report([y, x]));
    expect(first).toEqual(reordered);
    expect(first.bootstrap.resamples).toBe(BOOTSTRAP_RESAMPLES);
    expect(first.bootstrap.seed).toBe(BOOTSTRAP_SEED);
    expect(first.signature[0].ci95[0]).toBeCloseTo(0.3, 12);
    expect(first.signature[0].ci95[1]).toBeCloseTo(0.3, 12);
    const duplicate = decide(entry([metric("stage:pair_not_in_pool", "down")]), report([a, a, b]), report([x, x, y]));
    expect(duplicate.n_documents).toBe(2);
    expect(duplicate.signature[0].n_documents).toBe(2);
    expect(duplicate.signature[0].control).toBeCloseTo(0.5, 12);
  });

  test("refuses non-overlap, hash mismatches, different or absent cohorts", () => {
    const control = report([document("one")]);
    expect(() => decide(entry(), control, report([document("two")]))).toThrow("no overlapping documents");
    const changedHash = document("one"); changedHash.record_sha256 = "different-content";
    expect(() => decide(entry(), control, report([changedHash]))).toThrow("no overlapping documents");
    expect(() => decide(entry(), control, report([document("one")], "other-cohort"))).toThrow("cohorts differ");
    const absent = report([document("one")]); delete absent.cohort.sha256;
    expect(() => decide(entry(), control, absent)).toThrow("cohort.sha256");
  });

  test("refuses partial overlap and unequal duplicate multiplicities with row counts", () => {
    const control = report([document("one"), document("two")]);
    const treatment = report([document("one", { tp: 2 })]);
    expect(() => decide(entry(), control, treatment)).toThrow("document-key multisets differ");
    expect(() => decide(entry(), control, treatment)).toThrow("control=2 rows/2 keys, treatment=1 rows/1 keys");
    const left = report([document("one"), document("one"), document("two")]);
    const right = report([document("one"), document("two"), document("two")]);
    expect(() => decide(entry(), left, right)).toThrow("missing_from_treatment=1, missing_from_control=1");
  });

  test("rejects missing stage data or scalar counts", () => {
    const control = report([document("one")]);
    const treatment = report([document("one", { tp: 2 })]);
    delete treatment.modes.proposed_entities.documents[0].counts.tp;
    expect(() => decide(entry(), control, treatment)).toThrow("count: tp");
    const noStages = report([document("one")]); delete noStages.modes.proposed_entities.loss_stages;
    expect(() => decide(entry([metric("stage:pair_not_in_pool")]), control, noStages)).toThrow("loss_stages.documents");
    expect(() => decide(entry([metric("stage:gold_mentions_supported")]), control, report([document("one")]))).toThrow("gold_mentions_supported");
  });

  test("requires comparable evaluator and checkpoint identities unless explicitly declared", () => {
    for (const kind of ["offline", "fixed_checkpoint"]) {
      const hypothesis = entry();
      hypothesis.tests[0].kind = kind;
      const [control, treatment] = simplePair({ tp: 1, fp: 9 }, { tp: 5, fp: 5 });
      treatment.model_sha256 = "different-weights";
      expect(() => decide(hypothesis, control, treatment)).toThrow("model_sha256 differs");
      hypothesis.tests[0].differs = ["model"];
      expect(decide(hypothesis, control, treatment).verdict).toBe("SURVIVES");
      treatment.evaluator_sha256 = "different-evaluator";
      expect(() => decide(hypothesis, control, treatment)).toThrow("evaluator_sha256 differs");
      hypothesis.tests[0].differs.push("evaluator");
      expect(decide(hypothesis, control, treatment).verdict).toBe("SURVIVES");
    }
    const [control, treatment] = simplePair({ tp: 1, fp: 9 }, { tp: 5, fp: 5 });
    delete treatment.evaluator_sha256;
    expect(() => decide(entry(), control, treatment)).toThrow("Both reports require evaluator_sha256");
    delete control.evaluator_sha256;
    expect(() => decide(entry(), control, treatment)).toThrow("Both reports require evaluator_sha256");
    control.evaluator_sha256 = treatment.evaluator_sha256 = "shared-evaluator";
    delete treatment.model_sha256;
    expect(() => decide(entry(), control, treatment)).toThrow("Both reports require model_sha256");
  });

  test("allows training-probe weights to differ but still checks evaluator and settings", () => {
    const hypothesis = entry();
    hypothesis.tests[0].kind = "train_probe";
    const [control, treatment] = simplePair({ tp: 1, fp: 9 }, { tp: 5, fp: 5 });
    treatment.model_sha256 = "updated-weights";
    expect(decide(hypothesis, control, treatment).verdict).toBe("SURVIVES");
    treatment.evaluator_sha256 = "changed-evaluator";
    expect(() => decide(hypothesis, control, treatment)).toThrow("evaluator_sha256 differs");
    treatment.evaluator_sha256 = control.evaluator_sha256;
    treatment.draws_per_round = 32;
    expect(() => decide(hypothesis, control, treatment)).toThrow("settings differ: draws_per_round");
  });

  test("checks all recorded settings, including nested and one-sided fields", () => {
    const [control, treatment] = simplePair({ tp: 1, fp: 9 }, { tp: 5, fp: 5 });
    const settings = {
      draws_per_round: [16, 32],
      query_policy: [{ rounds: 10, minimum_slots: 256 }, { rounds: 9, minimum_slots: 256 }],
      candidate_selection_policy: ["shared", "changed"],
      posterior_policy_sha256: ["policy-a", "policy-b"],
      coherent_span_mix: [0, 0.5],
      local_attention_radius: [24, 32],
      future_setting: [true, false],
      retries: [{ limit: 1 }, { limit: 2 }],
      memory: [{ fraction: 0.8 }, { fraction: 0.5 }],
    };
    for (const [field, [left, right]] of Object.entries(settings)) {
      control[field] = left; treatment[field] = right;
      expect(() => decide(entry(), control, treatment)).toThrow(`settings differ: ${field}`);
      const hypothesis = entry(); hypothesis.tests[0].differs = ["settings"];
      expect(decide(hypothesis, control, treatment).verdict).toBe("SURVIVES");
      delete control[field];
      expect(() => decide(entry(), control, treatment)).toThrow(`settings differ: ${field}`);
      delete treatment[field];
    }
    control.query_policy = { rounds: 10, minimum_slots: 256 };
    treatment.query_policy = { minimum_slots: 256, rounds: 10 };
    control.latency = { threads: 1, document_execution: "inline", total_wall_seconds: 10 };
    treatment.latency = { threads: 1, document_execution: "inline", total_wall_seconds: 20 };
    control.memory = { host: { available_bytes: 100 }, cuda_allocator: { peak_committed_bytes: 50 } };
    treatment.memory = { host: { available_bytes: 70 }, cuda_allocator: { peak_committed_bytes: 80 } };
    control.retries = { attempted_groups: 0, accepted_groups: 0 };
    treatment.retries = { attempted_groups: 5, accepted_groups: 3 };
    control.bundle = "/tmp/control";
    treatment.bundle = "/tmp/treatment";
    control.manifest = { checkpoint: 10 };
    treatment.manifest = { checkpoint: 11 };
    expect(decide(entry(), control, treatment).verdict).toBe("SURVIVES");
    treatment.memory.cuda_allocator.limit = 200;
    expect(() => decide(entry(), control, treatment)).toThrow("settings differ: memory");
    delete treatment.memory.cuda_allocator.limit;
    treatment.latency.threads = 2;
    expect(() => decide(entry(), control, treatment)).toThrow("latency.threads");
  });

  test("does not implicitly exempt settings changed by action arguments", () => {
    const hypothesis = entry();
    hypothesis.tests[0].kind = "fixed_checkpoint";
    const action = { kind: "fixed_checkpoint", bundle: "/tmp/checkpoint", eval: "/tmp/evaluate", args: [], documents: 1 };
    hypothesis.tests[0].control = action;
    hypothesis.tests[0].treatment = { ...action, args: ["--coherent-span-mix", "0.5"] };
    const [control, treatment] = simplePair({ tp: 1, fp: 9 }, { tp: 5, fp: 5 });
    control.coherent_span_mix = 0;
    treatment.coherent_span_mix = 0.5;
    expect(() => decide(hypothesis, control, treatment)).toThrow("settings differ: coherent_span_mix");
    hypothesis.tests[0].differs = ["settings"];
    expect(decide(hypothesis, control, treatment).verdict).toBe("SURVIVES");
  });

  test("refuses ambiguous hashless stage joins and accepts explicit stage hashes", () => {
    const a = document("one");
    const b = { ...document("one"), record_sha256: "different-record" };
    const ambiguous = report([a, b]);
    const hypothesis = entry([metric("stage:pair_not_in_pool")]);
    expect(() => decide(hypothesis, ambiguous, ambiguous)).toThrow("ambiguous");
    ambiguous.modes.proposed_entities.loss_stages.documents.forEach((row, i) => { row.record_sha256 = [a, b][i].record_sha256; });
    expect(decide(hypothesis, ambiguous, ambiguous).n_documents).toBe(2);
  });

  test("zero denominators match evaluator convention and invalid test indices fail", () => {
    const [control, treatment] = simplePair({ tp: 0, fp: 0, fn_: 0 }, { tp: 0, fp: 0, fn_: 0 });
    const result = decide(entry([metric("precision"), metric("recall"), metric("f1")]), control, treatment);
    for (const estimate of result.signature) expect(estimate.control).toBe(0);
    expect(result.verdict).toBe("KILLED");
    expect(() => decide(entry(), control, treatment, { testIndex: -1 })).toThrow("test-index");
    expect(() => decide(entry(), control, treatment, { testIndex: 1 })).toThrow("test-index");
  });

  test("appends each result to the persisted result array", async () => {
    const directory = await temporaryDirectory();
    const path = join(directory, "results", "H001-synthetic-signature.json");
    const [control, treatment] = simplePair({ tp: 1, fp: 9 }, { tp: 5, fp: 5 });
    const result = decide(entry(), control, treatment);
    await appendResult(path, result);
    await appendResult(path, result);
    expect(await Bun.file(path).json()).toEqual([result, result]);
    await Bun.write(path, "{}");
    await expect(appendResult(path, result)).rejects.toThrow("must contain an array");
  });
});

describe("pre-registered entry validation", () => {
  test("accepts the schema and parses all supported metric forms", () => {
    expect(validateEntry(entry())).toEqual([]);
    for (const name of ["f1", "precision", "recall", "tp", "fp", "span_recall", "pair_coverage",
      "outputs_per_gold", "endpoint_exact_share", "endpoint_unannotated_share", "endpoint_cuts_word_share",
      "stage:pair_not_in_pool", "width_ge64:pool", "width_ge64:chosen"]) {
      expect(() => parseMetric(name)).not.toThrow();
    }
    expect(parseMetric("width_ge64:pool").field).toBe("pool_endpoint_widths");
    for (const invalid of ["accuracy", "stage:", "stage:pool_endpoint_widths[6]", "width_ge64:other", null]) expect(() => parseMetric(invalid)).toThrow("Unknown metric");
  });

  test("accepts dedicated pipelines while preserving registration and command validation", async () => {
    const hypothesis = await Bun.file(new URL("../ledger/H005-subject-conditioned-object.json", import.meta.url)).json();
    expect(validateEntry(hypothesis)).toEqual([]);
    const generic = structuredClone(hypothesis);
    delete generic.pipeline;
    expect(validateEntry(generic).join(" ")).toContain("Unknown metric");
    expect(validateEntry(generic).join(" ")).toContain("control must be an action");
    hypothesis.tests[0].command = "";
    hypothesis.decision_rule.command = "";
    hypothesis.created = "yesterday";
    hypothesis.pipeline = "unsupported";
    const reasons = validateEntry(hypothesis).join(" ");
    expect(reasons).toContain("pipeline must be dedicated");
    expect(reasons).toContain("ISO-8601");
    hypothesis.pipeline = "dedicated";
    expect(validateEntry(hypothesis).join(" ")).toContain("decision_rule.command");
    expect(validateEntry(hypothesis).join(" ")).toContain("dedicated command");
  });

  test("reports all missing fields, invalid enums and invalid thresholds", () => {
    expect(validateEntry({}).length).toBeGreaterThan(8);
    expect(validateEntry(null)).toEqual(["entry must be an object"]);
    const invalid = entry([{ metric: "wrong", direction: "not_down", min_effect: -1 }]);
    invalid.status = "unknown"; invalid.created = "yesterday"; invalid.review.status = "accepted";
    const reasons = validateEntry(invalid).join("\n");
    for (const name of ["Unknown metric", "direction", "min_effect", "status", "ISO-8601", "review.status"]) expect(reasons).toContain(name);
    const missing = entry(); delete missing.decision;
    expect(validateEntry(missing).join(" ")).toContain("decision");
  });

  test("accepts letter-suffixed follow-up ids and the withdrawn status, and still rejects malformed ids", () => {
    const followUp = entry(); followUp.id = "H005b-follow-up-claim"; followUp.status = "withdrawn";
    expect(validateEntry(followUp)).toEqual([]);
    for (const id of ["H05-short", "H005bb-two-letters", "H005B-upper", "H005-Upper"]) {
      const bad = entry(); bad.id = id;
      expect(validateEntry(bad).join(" ")).toContain("id must have the form");
    }
  });

  test("validates both actions, ascending tiers and resume-safe overrides", () => {
    const valid = entry();
    valid.tests.push({ tier: 2, kind: "fixed_checkpoint", cost_minutes: 3,
      control: { kind: "fixed_checkpoint", bundle: "/tmp/checkpoint", eval: "/tmp/evaluate", args: [], documents: 2 },
      treatment: { kind: "fixed_checkpoint", bundle: "/tmp/checkpoint", eval: "/tmp/evaluate", args: ["--coherent-span-mix", "0.5"], documents: 2 } });
    valid.tests.push({ tier: 3, kind: "train_probe", cost_minutes: 10,
      control: { kind: "train_probe", bundle: "/tmp/checkpoint", prod_train: "/tmp/train", options: "/tmp/options.json", option_overrides: { eval_interval: 100, output: "/tmp/output" }, updates: 20, eval: "/tmp/evaluate", eval_args: [], documents: 2 },
      treatment: { kind: "train_probe", bundle: "/tmp/checkpoint", prod_train: "/tmp/train", options: "/tmp/options.json", option_overrides: {}, updates: 20, eval: "/tmp/evaluate", eval_args: [], documents: 2 } });
    expect(validateEntry(valid)).toEqual([]);
    valid.tests[2].tier = 1;
    valid.tests[2].treatment.option_overrides.learning_rate = 0.01;
    valid.tests[0].control.kind = "unknown";
    delete valid.tests[1].treatment;
    const reasons = validateEntry(valid).join("\n");
    for (const term of ["ascending", "learning_rate", "control.kind", "treatment must be an action"]) expect(reasons).toContain(term);
  });

  test("validates optional declared difference categories", () => {
    const hypothesis = entry();
    hypothesis.tests[0].differs = ["model", "evaluator", "settings"];
    expect(validateEntry(hypothesis)).toEqual([]);
    hypothesis.tests[0].differs = [];
    expect(validateEntry(hypothesis)).toEqual([]);
    for (const invalid of ["settings", ["unknown"], ["settings", "settings"], [null]]) {
      hypothesis.tests[0].differs = invalid;
      expect(validateEntry(hypothesis).join(" ")).toContain(".differs must be an array of unique");
    }
  });

  test("rejects uncommitted ledger entries without making any commits", async () => {
    const directory = await temporaryDirectory();
    const initialized = Bun.spawnSync(["git", "init", directory], { stdout: "pipe", stderr: "pipe" });
    expect(initialized.exitCode).toBe(0);
    const path = join(directory, "H001-synthetic-signature.json");
    await Bun.write(path, JSON.stringify(entry()));
    await expect(validateEntryFile(path)).rejects.toThrow("must be committed before use");
  });
});

describe("registered comparison-specific criteria", () => {
  test("uses only the selected test's signature and guardrails", () => {
    const spec = entry([metric("precision")], [{ metric: "pair_coverage", direction: "not_down", tolerance: 0 }]);
    spec.tests.push({ ...spec.tests[0], tier: 3, signature: [metric("f1")], guardrails: [] });
    const [control, treatment] = simplePair({ tp: 2, fp: 0, fn_: 8 }, { tp: 5, fp: 5, fn_: 5 });
    expect(decide(spec, control, treatment).verdict).toBe("KILLED");
    const baseline = decide(spec, control, treatment, { testIndex: 1 });
    expect(baseline.verdict).toBe("SURVIVES");
    expect(baseline.signature.map(({ metric }) => metric)).toEqual(["f1"]);
    expect(baseline.guardrails).toEqual([]);
  });

  test("allows a registered guardrail-only comparison, but not an empty comparison", () => {
    const spec = entry();
    spec.tests[0].signature = [];
    spec.tests[0].guardrails = [{ metric: "f1", direction: "not_down", tolerance: 0 }];
    const [control] = simplePair({}, {});
    expect(decide(spec, control, control).verdict).toBe("SURVIVES");
    spec.tests[0].guardrails = [];
    expect(validateEntry(spec).join(" ")).toContain("at least one signature or guardrail");
    spec.tests[0].signature = [{ metric: "unknown", direction: "up", min_effect: 0 }];
    expect(validateEntry(spec).join(" ")).toContain("tests[0].signature[0]");
  });

  test("allows only explicitly registered model policy fields and still checks runtime settings", () => {
    const spec = entry();
    spec.tests[0].differs = ["model", "evaluator"];
    spec.tests[0].model_policy_fields = ["candidate_selection_policy", "posterior_policy_sha256"];
    const [control, treatment] = simplePair({ tp: 2, fp: 8 }, { tp: 5, fp: 5 });
    Object.assign(control, { candidate_selection_policy: "old", posterior_policy_sha256: "old-hash", draws_per_round: 16 });
    Object.assign(treatment, { candidate_selection_policy: "new", posterior_policy_sha256: "new-hash", draws_per_round: 16 });
    expect(decide(spec, control, treatment).verdict).toBe("SURVIVES");
    treatment.draws_per_round = 24;
    expect(() => decide(spec, control, treatment)).toThrow("draws_per_round");
    spec.tests[0].model_policy_fields.push("draws_per_round");
    expect(validateEntry(spec).join(" ")).toContain("model_policy_fields");
    spec.tests[0].model_policy_fields = ["posterior_policy_sha256"];
    spec.tests[0].differs = ["evaluator"];
    expect(validateEntry(spec).join(" ")).toContain("requires differs: model");
    spec.tests[0].differs = {};
    expect(validateEntry(spec).join(" ")).toContain("differs");
  });
});

test("historical schema compatibility checks recorded draws and shared scoring semantics", () => {
  const spec = entry([metric("f1")]);
  spec.tests[0].differs = ["model", "evaluator"];
  spec.tests[0].report_schema_compatibility = "native-v3-v4";
  const [control, treatment] = simplePair({ tp: 2, fp: 8 }, { tp: 5, fp: 5 });
  Object.assign(control, { version: 3, manifest: { ablation_switches: { joint_samples: "16" } }, semantics: { scoring: "unchanged" } });
  Object.assign(treatment, { version: 4, draws_per_round: 16, semantics: { scoring: "unchanged", endpoint_validity: "added diagnostic", output_validity: "added diagnostic" } });
  expect(decide(spec, control, treatment).verdict).toBe("SURVIVES");
  treatment.draws_per_round = 24;
  expect(() => decide(spec, control, treatment)).toThrow("draws_per_round");
  treatment.draws_per_round = 16;
  treatment.semantics.scoring = "different";
  expect(() => decide(spec, control, treatment)).toThrow("semantics");
  control.manifest.ablation_switches.joint_samples = "invalid";
  expect(() => decide(spec, control, treatment)).toThrow("joint_samples");
  control.version = 2;
  expect(() => decide(spec, control, treatment)).toThrow("version 3 or 4");
});

describe("frozen report admission identities", () => {
  test("declaring a model or evaluator difference never permits a missing or blank identity", () => {
    const spec = entry(); spec.tests[0].differs = ["model", "evaluator", "settings"];
    for (const field of ["evaluator_sha256", "model_sha256"]) for (const value of [undefined, "", "   ", null, 123]) {
      const [control, treatment] = simplePair({ tp: 2, fp: 8 }, { tp: 5, fp: 5 });
      treatment[field] = value;
      expect(() => decide(spec, control, treatment)).toThrow(`Both reports require ${field}`);
    }
    const [control, treatment] = simplePair({ tp: 2, fp: 8 }, { tp: 5, fp: 5 });
    spec.tests[0].kind = "train_probe";
    delete treatment.model_sha256;
    expect(() => decide(spec, control, treatment)).toThrow("model_sha256");
  });
  test("checks registered evaluator/model/policy inventory while still rejecting changed settings", () => {
    const spec = entry();
    Object.assign(spec.tests[0], { differs: ["model", "evaluator"], model_policy_fields: ["candidate_selection_policy", "posterior_policy_sha256"],
      report_identities: { control: { evaluator_sha256: "old-eval", model_sha256: "old-model", candidate_selection_policy: "old-policy" },
        treatment: { evaluator_sha256: "new-eval", model_sha256: "new-model", candidate_selection_policy: "new-policy" } } });
    const [control, treatment] = simplePair({ tp: 2, fp: 8 }, { tp: 5, fp: 5 });
    Object.assign(control, { evaluator_sha256: "old-eval", model_sha256: "old-model", candidate_selection_policy: "old-policy", posterior_policy_sha256: "old-digest", draws_per_round: 16 });
    Object.assign(treatment, { evaluator_sha256: "new-eval", model_sha256: "new-model", candidate_selection_policy: "new-policy", posterior_policy_sha256: "new-digest", draws_per_round: 16 });
    expect(decide(spec, control, treatment).verdict).toBe("SURVIVES");
    treatment.draws_per_round = 24;
    expect(() => decide(spec, control, treatment)).toThrow("settings differ: draws_per_round");
    treatment.draws_per_round = 16;
    treatment.evaluator_sha256 = "unregistered-eval";
    expect(() => decide(spec, control, treatment)).toThrow("does not match registered identity");
    treatment.evaluator_sha256 = "new-eval";
    treatment.posterior_policy_sha256 = "";
    expect(() => decide(spec, control, treatment)).toThrow("Both reports require posterior_policy_sha256");
  });
  test("validates registered prerequisite references and report inventory fields", () => {
    const spec = entry();
    spec.tests.push({ ...spec.tests[0], requires_survival: [0], report_identities: { treatment: { evaluator_sha256: "new-eval" } } });
    expect(validateEntry(spec)).toEqual([]);
    for (const value of [[1], [-1], [0, 0], "0"]) {
      spec.tests[1].requires_survival = value;
      expect(validateEntry(spec).join(" ")).toContain("requires_survival");
    }
    spec.tests[1].requires_survival = [0];
    spec.tests[1].report_identities.treatment.evaluator_sha256 = "  ";
    expect(validateEntry(spec).join(" ")).toContain("empty identity");
  });
});

test("a registered posterior digest rejects every other nonempty policy value", () => {
  const spec = entry(); Object.assign(spec.tests[0], { differs: ["model", "evaluator"],
    model_policy_fields: ["posterior_policy_sha256"],
    report_identities: { control: { posterior_policy_sha256: "frozen-control-digest" }, treatment: { posterior_policy_sha256: "frozen-treatment-digest" } } });
  const [control, treatment] = simplePair({ tp: 2, fp: 8 }, { tp: 5, fp: 5 });
  control.posterior_policy_sha256 = "frozen-control-digest"; treatment.posterior_policy_sha256 = "frozen-treatment-digest";
  expect(decide(spec, control, treatment).verdict).toBe("SURVIVES");
  treatment.posterior_policy_sha256 = "another-nonempty-digest";
  expect(() => decide(spec, control, treatment)).toThrow("treatment report posterior_policy_sha256 does not match registered identity");
});

test("model references require an explicitly registered earlier fixed-checkpoint prerequisite", () => {
  const spec = entry();
  const action = { kind: "fixed_checkpoint", bundle: "/checkpoint", eval: "/eval", args: [], documents: 216 };
  spec.tests.push({ tier: 4, kind: "fixed_checkpoint", cost_minutes: 1, requires_survival: [0],
    control: action, treatment: { ...action, model_from_test: { test: 0, arm: "treatment" } } });
  expect(validateEntry(spec)).toEqual([]);
  spec.tests[1].treatment.model_from_test.test = 1;
  expect(validateEntry(spec).join(" ")).toContain("explicitly required earlier test");
  spec.tests[1].treatment.model_from_test.test = 0; spec.tests[1].requires_survival = {};
  expect(validateEntry(spec).join(" ")).toContain("explicitly required earlier test");
});

describe("completion diagnostic decisions", () => {
  function registration(count = 2) {
    const value = entry([{ metric: "completion:direct_bound", direction: "down", min_effect: 0 }],
      [{ metric: "completion:gold_ce", direction: "not_up", tolerance: 0 }]);
    Object.assign(value.tests[0], { completion_laws: { control: "original", treatment: "restricted-gibbs" }, cohort_document_count: count });
    return value;
  }
  function diagnosticRow(id, values, occurrence = id) {
    return { id, source: "redfm", language: "en", record_sha256: `record-${id}`, occurrence,
      matching_sha256: `matching-${id}`, gold_event_sha256: `gold-${id}`,
      replicates: values.map((value, i) => ({ pool: Math.floor(i / 2), fresh: i % 2,
        measurements: { direct_bound: value, gold_ce: 2 } })) };
  }
  function diagnostic(rows, law) {
    return { format: "dre-completion-diagnostic-1", evaluator_sha256: "evaluator", model_sha256: "model",
      cohort: { sha256: "cohort", document_count: rows.length }, completion_law: law,
      completion_replicates: { pools: 2, fresh_scores: 2 }, completion: { documents: rows } };
  }
  function pair() {
    return [diagnostic([diagnosticRow("a", [-5, 7, -5, 7]), diagnosticRow("b", [1, 1, 1, 1])], "original"),
      diagnostic([diagnosticRow("a", [-6, 6, -6, 6]), diagnosticRow("b", [0, 0, 0, 0])], "restricted-gibbs")];
  }
  test("accepts signed values and averages replicates before document bootstrap", () => {
    const result = decide(registration(), ...pair());
    expect(result.verdict).toBe("SURVIVES");
    expect(result.n_documents).toBe(2);
    expect(result.signature[0].control).toBe(1);
    expect(result.signature[0].treatment).toBe(0);
    expect(result.signature[0].ci95).toEqual([-1, -1]);
    expect(result.guardrails[0].failed).toBe(false);
  });
  test("counts signed products of independent opening rewards once per document", () => {
    const spec = registration();
    spec.signature = [{ metric: "completion:count_reward_cross_seed", direction: "up", min_effect: 0 }];
    const reports = pair();
    for (const [arm, report] of reports.entries()) {
      for (const row of report.completion.documents) {
        for (const replicate of row.replicates) {
          replicate.measurements.count_reward_cross_seed = arm ? (replicate.fresh ? -.01 : .03) : 0;
        }
      }
    }
    const result = decide(spec, ...reports);
    expect(result.n_documents).toBe(2);
    expect(result.signature[0].point_estimate).toBeCloseTo(.01);
    expect(result.verdict).toBe("SURVIVES");
  });
  test("repeated occurrences retain equal canonical-document weighting", () => {
    const control = diagnostic([diagnosticRow("a", [100, 100, 100, 100], "a-1"),
      diagnosticRow("a", [100, 100, 100, 100], "a-2"), diagnosticRow("b", [0, 0, 0, 0])], "original");
    const treatment = structuredClone(control);
    treatment.completion_law = "restricted-gibbs";
    for (const row of treatment.completion.documents) if (row.id === "a") {
      for (const replicate of row.replicates) replicate.measurements.direct_bound = 99;
    }
    const result = decide(registration(3), control, treatment);
    expect(result.n_documents).toBe(2);
    expect(result.signature[0].control).toBe(50);
    expect(result.signature[0].treatment).toBe(49.5);
  });
  test("refuses missing or nonfinite measurements", () => {
    for (const invalid of [undefined, NaN, Infinity, -Infinity]) {
      const [control, treatment] = pair();
      treatment.completion.documents[0].replicates[0].measurements.direct_bound = invalid;
      expect(() => decide(registration(), control, treatment)).toThrow("nonfinite completion");
    }
  });
  test("refuses missing, duplicate or out-of-range replicates", () => {
    for (const change of [
      row => row.replicates.pop(),
      row => row.replicates[1].fresh = 0,
      row => row.replicates[1].pool = 2,
    ]) {
      const [control, treatment] = pair();
      change(treatment.completion.documents[0]);
      expect(() => decide(registration(), control, treatment)).toThrow(/replicate/);
    }
  });
  test("requires the frozen count and identical targets and settings", () => {
    for (const change of [
      treatment => treatment.cohort.document_count++,
      treatment => treatment.completion.documents[0].gold_event_sha256 = "changed",
      treatment => treatment.completion.documents[0].matching_sha256 = "changed",
      treatment => treatment.completion.documents[0].occurrence = "changed",
      treatment => treatment.completion_law = "different",
      treatment => treatment.completion_replicates.fresh_scores = 1,
    ]) {
      const [control, treatment] = pair();
      change(treatment);
      expect(() => decide(registration(), control, treatment)).toThrow();
    }
  });
  test("requires explicit laws/cardinality and refuses extraction metric mixing", () => {
    const value = registration();
    delete value.tests[0].cohort_document_count;
    expect(validateEntry(value).join(" ")).toContain("cohort_document_count");
    value.tests[0].cohort_document_count = 2;
    delete value.tests[0].completion_laws;
    expect(validateEntry(value).join(" ")).toContain("completion_laws");
    value.tests[0].completion_laws = { control: "original", treatment: "restricted-gibbs" };
    value.guardrails.push({ metric: "f1", direction: "not_down", tolerance: 0 });
    expect(() => decide(value, ...pair())).toThrow("cannot be mixed");
    expect(() => parseMetric("completion:invented")).toThrow("Unknown metric");
  });
  test("requires the registered paired corruption identity in both reports", () => {
    const spec = registration();
    spec.tests[0].report_identities = {
      control: { evaluation_coupling: "paired_direct_time_gaussian_v1" },
      treatment: { evaluation_coupling: "paired_direct_time_gaussian_v1" },
    };
    const [control, treatment] = pair();
    expect(validateEntry(spec)).toEqual([]);
    expect(() => decide(spec, control, treatment)).toThrow("control report evaluation_coupling does not match registered identity");
    control.evaluation_coupling = treatment.evaluation_coupling = "paired_direct_time_gaussian_v1";
    expect(decide(spec, control, treatment).verdict).toBe("SURVIVES");
    treatment.evaluation_coupling = "independent_noise";
    expect(() => decide(spec, control, treatment)).toThrow("treatment report evaluation_coupling does not match registered identity");
  });
  test("diagnostic intervals never become directional verdict gates", () => {
    const spec = registration();
    spec.tests[0].diagnostics = ["completion:latent_surprisal", "completion:latent_disagreement"];
    const [control, treatment] = pair();
    for (const row of control.completion.documents) for (const replicate of row.replicates) Object.assign(replicate.measurements, { latent_surprisal: 1.5, latent_disagreement: .25 });
    for (const row of treatment.completion.documents) for (const replicate of row.replicates) Object.assign(replicate.measurements, { latent_surprisal: 2, latent_disagreement: .75 });
    const result = decide(spec, control, treatment);
    expect(result.verdict).toBe("SURVIVES");
    expect(result.diagnostics[0].point_estimate).toBe(.5);
    expect(result.diagnostics[0].ci95).toEqual([.5, .5]);
    expect(result.diagnostics[0].passed).toBeUndefined();
    expect(result.diagnostics[1].point_estimate).toBe(.5);
    expect(result.diagnostics[1].ci95).toEqual([.5, .5]);
    expect(result.diagnostics[1].passed).toBeUndefined();
    spec.tests[0].diagnostics = ["f1"];
    expect(validateEntry(spec).join(" ")).toContain("diagnostics requires completion metrics");
  });
  test("per-checkpoint matching pairs trained endpoints on gold event and occurrence only", () => {
    const spec = registration();
    spec.tests[0].completion_matching = "per_checkpoint";
    expect(validateEntry(spec).join(" ")).toContain("needs a train_probe test or arm");
    spec.tests[0].kind = "train_probe";
    spec.tests[0].treatment = { kind: "train_probe", bundle: "/start", prod_train: "/prod_train", options: "/options.json",
      option_overrides: {}, updates: 72, eval: "/eval", documents: 2, eval_args: [] };
    expect(validateEntry(spec)).toEqual([]);
    for (const metric of ["completion:unknown_empty_share", "completion:unknown_entropy"]) expect(parseMetric(metric).kind).toBe("completion");
    const [control, treatment] = pair();
    treatment.model_sha256 = "trained";
    treatment.completion.documents[0].matching_sha256 = "recomputed";
    expect(decide(spec, control, treatment).verdict).toBe("SURVIVES");
    treatment.completion.documents[0].gold_event_sha256 = "changed";
    expect(() => decide(spec, control, treatment)).toThrow("fixed gold event");
    delete spec.tests[0].completion_matching;
    treatment.completion.documents[0].gold_event_sha256 = "gold-a";
    expect(() => decide(spec, control, treatment)).toThrow("fixed gold event");
    spec.tests[0].completion_matching = "anything";
    expect(validateEntry(spec).join(" ")).toContain("completion_matching must be per_checkpoint");
  });
});
