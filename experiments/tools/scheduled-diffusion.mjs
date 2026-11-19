#!/usr/bin/env bun
// Current-only replacement for scheduled40's scheduler, not its diagnostic helper.
// Keep output/state.json and its 240-step boundaries/model history on cutover.
// diagnostic_runner is the existing absolute, SHA-pinned marker-capable helper:
// it owns runner.lock -> clean training stop -> GPU flock -> this --evaluate.
import { createHash, randomUUID } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdir, open, readFile, rename, rm } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isDeepStrictEqual } from "node:util";
import { summarizer } from "./scheduled-diffusion-summary.mjs";

export const INTERVAL = 240;
export const SERVICE = "dre-shared-scorer-20261101.service";
const RUNNER_LOCK = "/home/christos/dre-scratch/experiments/runner.lock";
const TOKEN_ENV = "DRE_SCHEDULED_DIFFUSION_EVALUATION_TOKEN";
const SELF = fileURLToPath(import.meta.url);
const MODEL = "multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12";
const fail = (message) => { throw new Error(message); };
const assert = (condition, message) => { if (!condition) fail(message); };
const nonnegative = (value) => Number.isSafeInteger(value) && value >= 0;
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
const json = async (path) => JSON.parse(await readFile(path, "utf8"));
function sha(value, label) {
  assert(typeof value === "string" && /^[a-f0-9]{64}$/.test(value), `${label} requires a SHA256`);
  return value;
}
function absolute(path, label) {
  assert(typeof path === "string" && isAbsolute(path) && !path.includes("\0"), `${label} must be an absolute path`);
  return path;
}
async function fileHash(path) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest("hex");
}
async function atomic(path, value) {
  const temporary = `${path}.${process.pid}.tmp`;
  const file = await open(temporary, "wx");
  try { await file.writeFile(`${JSON.stringify(value, null, 2)}\n`); }
  finally { await file.close(); }
  await rename(temporary, path);
}

export function parseArgs(args) {
  const [mode, configPath, directory] = args;
  assert(["--initialize", "--check", "--run", "--evaluate", "--restore"].includes(mode)
    && (mode === "--evaluate" ? args.length === 3 : args.length === 2),
  "Usage: scheduled-diffusion.mjs --initialize|--check|--run|--restore CONFIG; --evaluate CONFIG DIRECTORY (internal diagnostic payload)");
  absolute(configPath, "Config");
  if (mode === "--evaluate") absolute(directory, "Evaluation directory");
  return { mode, configPath, directory };
}
export function validateConfig(config) {
  assert(config && typeof config === "object", "Missing scheduler config");
  for (const field of ["bundle", "output", "cohort", "evaluator", "diagnostic_runner"]) absolute(config[field], field);
  for (const field of ["cohort_sha256", "evaluator_sha256", "diagnostic_runner_sha256", "evaluator_source_sha256"]) sha(config[field], field);
  assert(config.expected_calls === 12, "expected_calls must assert the current 12 calls, not configure the model");
  return config;
}
export function nextBoundary(step) {
  assert(nonnegative(step), "Invalid completed step");
  const boundary = (Math.floor(step / INTERVAL) + 1) * INTERVAL;
  assert(Number.isSafeInteger(boundary), "Next boundary exceeds safe integer range");
  return boundary;
}
function validateState(state) {
  assert(state?.version === 1 && nonnegative(state.anchor_step) && Number.isSafeInteger(state.next_boundary)
    && state.next_boundary > 0 && state.next_boundary % INTERVAL === 0, "Schedule not initialized or invalid boundary");
  assert(Array.isArray(state.models) && state.models.every((model) => typeof model === "string" && /^[a-f0-9]{64}$/.test(model))
    && new Set(state.models).size === state.models.length, "Invalid schedule model history");
  assert(["initialized", "running", "success", "duplicate", "failed"].includes(state.outcome), "Invalid schedule outcome");
}
export function decision(state, step, model) {
  validateState(state); assert(nonnegative(step), "Invalid completed step"); sha(model, "Checkpoint model");
  if (state.outcome === "running") return { action: "blocked", reason: "previous evaluation has ambiguous running outcome", next_boundary: state.next_boundary };
  if (step < state.next_boundary) return { action: "skip", reason: "not due", next_boundary: state.next_boundary };
  const boundary = Math.floor(step / INTERVAL) * INTERVAL;
  return { action: state.models.includes(model) ? "duplicate" : "evaluate", boundary, next_boundary: nextBoundary(step) };
}
export function checkpointIdentity(manifest, expectedCalls, resume) {
  const files = manifest?.files;
  const weights = Array.isArray(files) ? files.filter((file) => file.file === "model.bpk") : [];
  assert(manifest?.format === "dre-triplet-checkpoint-bundle-1" && manifest.phase === 2
    && nonnegative(manifest.optimizer_steps) && weights.length === 1, "Invalid committed checkpoint manifest");
  const switches = manifest.ablation_switches;
  assert(switches?.model === MODEL && switches.report_policy === "actual_noise_calls_fixed_document_targets_first_last_v1"
    && switches.reverse_transitions === String(expectedCalls) && expectedCalls === 12,
  "Checkpoint must identify the current twelve-call mechanism");
  const model = sha(weights[0].sha256, "Manifest model");
  if (resume !== undefined) assert(resume?.next_step === manifest.optimizer_steps, "Checkpoint manifest and resume optimizer step disagree");
  return { step: manifest.optimizer_steps, model };
}
export function evaluationCommand(config, reportPath) {
  return ["taskset", "-c", "5-9,15-19", config.evaluator, "--bundle", config.bundle,
    "--cohort", config.cohort, "--documents", "40", "--modes", "proposed", "--threads", "1", "--output", reportPath];
}
export function diagnosticCommand(config, configPath, directory, boundary, executable = process.execPath, script = SELF) {
  return [executable, config.diagnostic_runner, "--log-dir", directory, "--minutes", "15", "--purpose",
    `scheduled40-boundary-${boundary}`, "--pause-marker", join(config.output, "pause-marker.json"), "--",
    executable, script, "--evaluate", configPath, directory];
}
export function restoreCommands(marker, activeStatus) {
  assert(marker?.service === SERVICE, "Invalid pause marker service; only the existing active unit may be restored");
  assert(activeStatus === 0 || activeStatus === 3, `Production active check failed: ${activeStatus}`);
  const active = ["timeout", "--kill-after=1s", "14s", "systemctl", "--user", "is-active", "--quiet", SERVICE];
  return activeStatus === 3 ? [["timeout", "--kill-after=1s", "179s", "systemctl", "--user", "start", SERVICE], active] : [active];
}
export function assertEvaluationLease({ lock, state, marker, runnerLock, token, directory, config, configSha256 }) {
  validateState(state);
  assert(typeof token === "string" && token.length > 0 && token === lock?.token && lock.config_sha256 === configSha256,
    "--evaluate requires the owning scheduler lease; direct GPU evaluation is forbidden");
  assert(nonnegative(lock.pid) && lock.pid > 0 && state.outcome === "running"
    && lock.directory === directory && directory === join(config.output, `boundary-${state.last_boundary}`),
  "Evaluation lease does not match the running boundary");
  assert(marker?.service === SERVICE && Number.isSafeInteger(marker.pid) && marker.pid > 0
    && marker.pid === runnerLock?.pid, "Evaluation requires the existing diagnostic helper's pause marker and runner lock");
}
export function verifyReportCohort(report, cohort, cohortFileSha256) {
  const actual = report?.cohort;
  assert(cohort?.format === "diffusion-step0-cohort-v1" && Array.isArray(cohort.records) && cohort.records.length === 40,
    "Requires the existing forty-document frozen cohort manifest");
  assert(actual?.name === cohort.format && actual.manifest_sha256 === cohortFileSha256
    && isDeepStrictEqual(actual.manifest, cohort) && actual.split === "validation"
    && actual.checked_diagnostics === false && actual.test_splits_opened === false,
  "Report frozen cohort manifest identity differs");
  assert(Array.isArray(actual.records) && actual.records.length === cohort.records.length, "Report cohort inventory differs");
  for (const [index, record] of actual.records.entries()) {
    const { record_sha256, ...frozen } = record;
    sha(record_sha256, "Report canonical record hash");
    assert(isDeepStrictEqual(frozen, cohort.records[index]), "Report ordered cohort record/line identity differs");
  }
  const canonical = digest(JSON.stringify(actual.records));
  assert(sha(actual.sha256, "Report cohort hash") === canonical, "Report canonical cohort hash differs");
  return canonical;
}

async function checkpoint(config, committed = false) {
  const bytes = await readFile(join(config.bundle, "manifest.json"));
  const manifest = JSON.parse(bytes);
  const resume = committed ? await json(join(config.bundle, "resume.json")) : undefined;
  return { ...checkpointIdentity(manifest, config.expected_calls, resume), manifest, manifest_sha256: digest(bytes) };
}
async function staticInputs(config) {
  const inputs = [[config.evaluator, config.evaluator_sha256], [config.cohort, config.cohort_sha256],
    [config.diagnostic_runner, config.diagnostic_runner_sha256]];
  for (const [path, expected] of inputs) assert(await fileHash(path) === expected, `Pinned input checksum differs: ${path}`);
  return json(config.cohort);
}
async function command(args, { env = process.env, quiet = false, allowStatus = false } = {}) {
  const child = Bun.spawn(args, { env, stdout: quiet ? "ignore" : "inherit", stderr: quiet ? "ignore" : "inherit", stdin: "ignore" });
  const status = await child.exited;
  if (!allowStatus && status !== 0) fail(`${args[0]} exited ${status}`);
  return status;
}
async function restore(config) {
  const path = join(config.output, "pause-marker.json");
  let marker;
  try { marker = await json(path); } catch (error) { if (error.code === "ENOENT") return; throw error; }
  // Validate the exact service before even issuing an is-active request.
  const [active] = restoreCommands(marker, 0);
  const status = await command(active, { quiet: true, allowStatus: true });
  for (const args of restoreCommands(marker, status)) await command(args);
  await rm(path);
}
async function evaluate(config, configSha256, statePath, directory) {
  const state = await json(statePath);
  const lock = await json(join(config.output, "schedule.lock"));
  const marker = await json(join(config.output, "pause-marker.json"));
  const runnerLock = await json(RUNNER_LOCK);
  assertEvaluationLease({ lock, state, marker, runnerLock, token: process.env[TOKEN_ENV], directory, config, configSha256 });
  // The trusted helper created its marker while owning runner.lock, stopped the
  // trainer cleanly, then obtained GPU flock before invoking this payload.
  process.kill(lock.pid, 0); process.kill(marker.pid, 0);
  const identity = await checkpoint(config, true);
  state.actual_step = identity.step; state.model_sha256 = identity.model;
  if (state.models.includes(identity.model)) {
    state.outcome = "duplicate"; await atomic(statePath, state); return;
  }
  state.models.push(identity.model);
  await atomic(statePath, state);
  assert(await fileHash(join(config.bundle, "model.bpk")) === identity.model, "Checkpoint model checksum differs");
  const cohort = await staticInputs(config);
  const reportPath = join(directory, "report.json");
  await command(evaluationCommand(config, reportPath));
  const reportBytes = await readFile(reportPath), report = JSON.parse(reportBytes);
  assert(report.bundle === config.bundle && isDeepStrictEqual(report.manifest, identity.manifest), "Report committed checkpoint/optimizer identity differs");
  assert(report.diagnostic_soft_evidence?.mode === "full" && report.diagnostic_oracle_gold_proposals === false,
    "Scheduled report must use the unchanged full-evidence model, without oracle proposals");
  const cohortIdentity = verifyReportCohort(report, cohort, config.cohort_sha256);
  const summary = summarizer(report, { expectedCalls: config.expected_calls, modelSha256: identity.model,
    evaluatorSha256: config.evaluator_sha256, cohortSha256: cohortIdentity });
  for (const target of summary.fixed_targets.documents) assert(target.unavailable !== null
    || (target.triple_membership_and_training_slots_verified && target.canonical_event_membership_immutable),
  "Report schema gap: fixed target membership is not established");
  const after = await checkpoint(config, true);
  assert(after.manifest_sha256 === identity.manifest_sha256, "Committed checkpoint changed during the paused evaluation");
  await atomic(join(directory, "summary.json"), { ...summary, boundary: state.last_boundary, actual_step: identity.step,
    run_provenance: { evaluator_source_sha256: config.evaluator_source_sha256,
      evaluator_source_hash_scope: "Externally supplied evaluator source identity; not claimed to be serialized or recomputed from the report.",
      scheduler_sha256: await fileHash(SELF), summarizer_sha256: await fileHash(fileURLToPath(new URL("./scheduled-diffusion-summary.mjs", import.meta.url))),
      diagnostic_runner: config.diagnostic_runner, diagnostic_runner_sha256: config.diagnostic_runner_sha256,
      config_sha256: configSha256, bundle_manifest_sha256: identity.manifest_sha256,
      cohort_manifest_sha256: config.cohort_sha256, cohort_sha256: cohortIdentity, report_sha256: digest(reportBytes) } });
  state.outcome = "success"; await atomic(statePath, state);
}

export async function main(args = process.argv.slice(2)) {
  const { mode, configPath, directory } = parseArgs(args);
  const configBytes = await readFile(configPath), configSha256 = digest(configBytes);
  const config = validateConfig(JSON.parse(configBytes));
  const statePath = join(config.output, "state.json");
  if (mode === "--restore") return restore(config);
  if (mode === "--evaluate") return evaluate(config, configSha256, statePath, directory);
  await mkdir(config.output, { recursive: true });
  const lockPath = join(config.output, "schedule.lock");
  const lock = await open(lockPath, "wx").catch((error) => {
    if (error.code === "EEXIST") fail("Scheduler already running or stale schedule.lock requires inspection");
    throw error;
  });
  try {
    const identity = await checkpoint(config);
    await staticInputs(config);
    if (mode === "--initialize") {
      const initial = { version: 1, anchor_step: identity.step, next_boundary: nextBoundary(identity.step), models: [], outcome: "initialized" };
      const file = await open(statePath, "wx");
      try { await file.writeFile(`${JSON.stringify(initial, null, 2)}\n`); } finally { await file.close(); }
      console.log(JSON.stringify(initial)); return;
    }
    const state = await json(statePath), plan = decision(state, identity.step, identity.model);
    console.log(JSON.stringify({ ...plan, saved_step: identity.step, model_sha256: identity.model }));
    if (mode === "--check" || plan.action === "skip") return;
    if (plan.action === "blocked") fail(plan.reason);
    state.last_boundary = plan.boundary; state.next_boundary = plan.next_boundary;
    if (plan.action === "duplicate") {
      state.outcome = "duplicate"; state.actual_step = identity.step; state.model_sha256 = identity.model;
      await atomic(statePath, state); return;
    }
    state.outcome = "running"; state.actual_step = null; state.model_sha256 = null;
    await atomic(statePath, state);
    const evaluationDirectory = join(config.output, `boundary-${plan.boundary}`), token = randomUUID();
    await lock.writeFile(`${JSON.stringify({ pid: process.pid, token, config_sha256: configSha256, directory: evaluationDirectory })}\n`);
    try {
      await mkdir(evaluationDirectory, { recursive: false });
      await command(diagnosticCommand(config, configPath, evaluationDirectory, plan.boundary),
        { env: { ...process.env, [TOKEN_ENV]: token } });
      const result = await json(statePath);
      assert(["success", "duplicate"].includes(result.outcome), "Diagnostic finished without a completed outcome");
    } catch (error) {
      const result = await json(statePath); result.outcome = "failed"; result.error = String(error);
      await atomic(statePath, result); throw error;
    }
  } finally { await lock.close(); await rm(lockPath); }
}
if (import.meta.main) main().catch((error) => { console.error(`scheduled-diffusion: ${error.message}`); process.exitCode = 1; });
