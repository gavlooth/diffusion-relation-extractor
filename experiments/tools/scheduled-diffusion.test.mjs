import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import {
  INTERVAL, SERVICE, parseArgs, validateConfig, nextBoundary, decision, checkpointIdentity,
  evaluationCommand, diagnosticCommand, restoreCommands, assertEvaluationLease, verifyReportCohort,
} from "./scheduled-diffusion.mjs";

// No main(), subprocess, evaluator, filesystem, service or GPU operation in these
// tests. Importing the module must not perform any scheduler/service action.
const sha = (value) => createHash("sha256").update(value).digest("hex");
const model = sha("current-model");
const config = () => ({
  bundle: "/current/run/latest", output: "/existing/scheduled40doc", cohort: "/existing/cohort.json",
  cohort_sha256: sha("cohort-file"), evaluator: "/current/bin/eval_modes", evaluator_sha256: sha("evaluator"),
  expected_calls: 12, evaluator_source_sha256: sha("externally-bound-source"),
  diagnostic_runner: "/home/christos/dre-scratch/refinement-training-exposure-20261112/scheduled40-runtime/diagnostic-eval.mjs",
  diagnostic_runner_sha256: sha("existing-helper"),
});
const state = () => ({ version: 1, anchor_step: 6960, next_boundary: 7200,
  models: [sha("historical-model")], outcome: "success", last_boundary: 6960, preserved_field: "untouched" });
const manifest = () => ({ format: "dre-triplet-checkpoint-bundle-1", phase: 2, optimizer_steps: 7203,
  files: [{ file: "model.bpk", sha256: model }], ablation_switches: {
    model: "multilingual_semantic_relation_gaussian_soft_diffusion_z16_v10", reverse_transitions: "12",
    report_policy: "actual_noise_calls_fixed_document_targets_first_last_v1",
  } });

test("preserves the existing interval240 boundary arithmetic including delayed observations", () => {
  expect(INTERVAL).toBe(240);
  for (const [step, expected] of [[0, 240], [6960, 7200], [7123, 7200], [7199, 7200], [7200, 7440], [7900, 7920]]) {
    expect(nextBoundary(step)).toBe(expected);
  }
  for (const step of [-1, 1.5, "7200", undefined, NaN, Infinity, Number.MAX_SAFE_INTEGER]) {
    expect(() => nextBoundary(step)).toThrow();
  }
});

test("uses the existing next boundary and model history without resetting or mutating state", () => {
  const current = state(), original = structuredClone(current);
  expect(decision(current, 7199, model)).toEqual({ action: "skip", reason: "not due", next_boundary: 7200 });
  expect(decision(current, 7203, model)).toEqual({ action: "evaluate", boundary: 7200, next_boundary: 7440 });
  expect(decision(current, 7900, model)).toEqual({ action: "evaluate", boundary: 7680, next_boundary: 7920 });
  expect(decision(current, 7203, current.models[0])).toEqual({ action: "duplicate", boundary: 7200, next_boundary: 7440 });
  expect(decision({ ...current, outcome: "running" }, 7203, model).action).toBe("blocked");
  expect(decision({ ...current, outcome: "running" }, 1, model).action).toBe("blocked");
  expect(decision({ ...current, outcome: "failed" }, 7203, model).action).toBe("evaluate");
  expect(current).toEqual(original);
  for (const invalid of [{ ...current, next_boundary: 7201 }, { ...current, models: ["not-a-hash"] },
    { ...current, models: [model, model] }, { ...current, outcome: "unknown" }]) {
    expect(() => decision(invalid, 7203, model)).toThrow();
  }
});

test("parses only explicit CLI arities and absolute paths, retaining initialize without overwriting semantics", () => {
  for (const mode of ["--initialize", "--check", "--run", "--restore"]) {
    expect(parseArgs([mode, "/forward/config.json"])).toEqual({ mode, configPath: "/forward/config.json", directory: undefined });
  }
  expect(parseArgs(["--evaluate", "/forward/config.json", "/existing/scheduled40doc/boundary-7200"]).directory)
    .toBe("/existing/scheduled40doc/boundary-7200");
  for (const args of [[], ["--other", "/config"], ["--run"], ["--run", "relative.json"],
    ["--check", "/config", "/extra"], ["--evaluate", "/config"], ["--evaluate", "/config", "relative"]]) {
    expect(() => parseArgs(args)).toThrow();
  }
});

test("requires current call assertion and absolute SHA-pinned existing diagnostic helper", () => {
  expect(validateConfig(config()).expected_calls).toBe(12);
  for (const [field, value] of [["expected_calls", 4], ["expected_calls", "12"], ["diagnostic_runner", "diagnostic-eval.mjs"],
    ["diagnostic_runner_sha256", undefined], ["evaluator_source_sha256", undefined], ["cohort_sha256", "invalid"],
    ["bundle", "relative"], ["output", "/bad\0path"]]) {
    expect(() => validateConfig({ ...config(), [field]: value })).toThrow();
  }
});

test("binds committed model, current mechanism and exact resume optimizer step", () => {
  expect(checkpointIdentity(manifest(), 12, { next_step: 7203 })).toEqual({ step: 7203, model });
  expect(() => checkpointIdentity(manifest(), 12, { next_step: 7202 })).toThrow("optimizer step disagree");
  expect(() => checkpointIdentity(manifest(), 4)).toThrow("current twelve-call mechanism");
  for (const mutate of [(value) => { value.phase = 0; }, (value) => { value.optimizer_steps = -1; },
    (value) => { value.files.push({ ...value.files[0] }); }, (value) => { value.files[0].sha256 = "invalid"; },
    (value) => { value.ablation_switches.model = "historical-model"; },
    (value) => { value.ablation_switches.reverse_transitions = "4"; },
    (value) => { delete value.ablation_switches.report_policy; }]) {
    const value = manifest(); mutate(value);
    expect(() => checkpointIdentity(value, 12)).toThrow();
  }
});

test("keeps forty-document evaluator arguments and never turns expected_calls into a runtime model knob", () => {
  const value = config(), report = "/existing/scheduled40doc/boundary-7200/report.json";
  expect(evaluationCommand(value, report)).toEqual(["taskset", "-c", "5-9,15-19", value.evaluator,
    "--bundle", value.bundle, "--cohort", value.cohort, "--documents", "40", "--modes", "proposed",
    "--threads", "1", "--output", report]);
  expect(evaluationCommand(value, report)).not.toContain("--steps");
  expect(evaluationCommand(value, report)).not.toContain("--expected-calls");
});

test("always routes scheduling through the configured existing helper and its marker/lock lifecycle", () => {
  const value = config(), directory = "/existing/scheduled40doc/boundary-7200";
  expect(diagnosticCommand(value, "/forward/config.json", directory, 7200, "/usr/bin/bun", "/committed/scheduled-diffusion.mjs"))
    .toEqual(["/usr/bin/bun", value.diagnostic_runner, "--log-dir", directory, "--minutes", "15", "--purpose",
      "scheduled40-boundary-7200", "--pause-marker", "/existing/scheduled40doc/pause-marker.json", "--",
      "/usr/bin/bun", "/committed/scheduled-diffusion.mjs", "--evaluate", "/forward/config.json", directory]);
});

test("restore can start only the exact existing active unit and refuses ambiguous status", () => {
  expect(SERVICE).toBe("dre-shared-scorer-20261101.service");
  const marker = { pid: 123, service: SERVICE };
  const active = ["timeout", "--kill-after=1s", "14s", "systemctl", "--user", "is-active", "--quiet", SERVICE];
  expect(restoreCommands(marker, 0)).toEqual([active]);
  expect(restoreCommands(marker, 3)).toEqual([
    ["timeout", "--kill-after=1s", "179s", "systemctl", "--user", "start", SERVICE], active,
  ]);
  for (const status of [1, 4, 124, null]) expect(() => restoreCommands(marker, status)).toThrow("active check failed");
  expect(() => restoreCommands({ service: "dre-prod-training.service" }, 3)).toThrow("only the existing active unit");
});

function lease() {
  const value = config(), directory = "/existing/scheduled40doc/boundary-7200", configSha256 = sha("forward-config");
  return { config: value, directory, configSha256, token: "scheduler-token",
    lock: { pid: 100, token: "scheduler-token", config_sha256: configSha256, directory },
    marker: { pid: 200, service: SERVICE }, runnerLock: { pid: 200 },
    state: { ...state(), outcome: "running", last_boundary: 7200, next_boundary: 7440 } };
}
test("internal evaluation requires scheduler ownership plus the helper's pause marker and runner lock", () => {
  expect(() => assertEvaluationLease(lease())).not.toThrow();
  for (const mutate of [(value) => { delete value.token; }, (value) => { value.lock.token = "other"; },
    (value) => { value.configSha256 = sha("replaced-config"); }, (value) => { value.state.outcome = "success"; },
    (value) => { value.directory = "/outside/boundary-7200"; }, (value) => { value.marker.service = "other.service"; },
    (value) => { value.runnerLock.pid = 201; }, (value) => { value.lock.pid = 0; }]) {
    const value = lease(); mutate(value);
    expect(() => assertEvaluationLease(value)).toThrow();
  }
});

function cohortFixture() {
  const cohort = { format: "diffusion-step0-cohort-v1", source_file: "/immutable/validation.jsonl", source_sha256: sha("source"),
    records: Array.from({ length: 40 }, (_, index) => ({ source: "redocred", language: "en", id: `doc-${index}`,
      line_sha256: sha(`line-${index}`), key: sha(`selection-${index}`), partition: index < 20 ? "report" : "choosing" })) };
  const records = cohort.records.map((row, index) => ({ ...row, record_sha256: sha(`canonical-${index}`) }));
  const fileSha256 = sha(`${JSON.stringify(cohort, null, 2)}\n`);
  return { cohort, fileSha256, report: { cohort: { name: cohort.format, manifest_sha256: fileSha256,
    manifest: structuredClone(cohort), split: "validation", checked_diagnostics: false, test_splits_opened: false,
    records, sha256: sha(JSON.stringify(records)) } } };
}
test("distinguishes frozen cohort file hash from report inventory hash and verifies actual ordered identities", () => {
  const { report, cohort, fileSha256 } = cohortFixture();
  expect(report.cohort.sha256).not.toBe(fileSha256);
  expect(verifyReportCohort(report, cohort, fileSha256)).toBe(report.cohort.sha256);
  for (const mutate of [(value) => { value.report.cohort.manifest_sha256 = sha("other-file"); },
    (value) => { value.report.cohort.manifest.source_file = "/other/source"; },
    (value) => { value.report.cohort.records[0].line_sha256 = sha("other-line"); },
    (value) => { value.report.cohort.records.reverse(); },
    (value) => { value.report.cohort.sha256 = value.fileSha256; },
    (value) => { value.report.cohort.test_splits_opened = true; }]) {
    const value = cohortFixture(); mutate(value);
    expect(() => verifyReportCohort(value.report, value.cohort, value.fileSha256)).toThrow();
  }
});
