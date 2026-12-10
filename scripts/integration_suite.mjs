#!/usr/bin/env bun
import { readdir, readFile, mkdir, rm } from "node:fs/promises";
import { resolve, dirname, relative, join, basename } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// The Rust directory: burn.toml and cubecl.toml are read from the binaries' working directory.
const rustRoot = join(root, "rust");
const { values } = parseArgs({ options: {
  bundle: { type: "string" },
  "compare-bundle": { type: "string" },
  options: { type: "string" },
  "test-binary": { type: "string" }, trainer: { type: "string" }, evaluator: { type: "string" },
  "trainer-cwd": { type: "string", default: rustRoot }, "evaluator-cwd": { type: "string", default: rustRoot },
  updates: { type: "string", default: "5" },
  "lr-scale": { type: "string", default: "1" }, output: { type: "string", default: `${root}/.agents/integration-${Date.now()}` },
  "gpu-lock": { type: "string", default: "/tmp/dre-gpu.lock" },
  "test-timeout": { type: "string", default: "300" },
  "killed-only": { type: "boolean", default: false }, locked: { type: "boolean", default: false },
  "settings-only": { type: "boolean", default: false },
}});
const testTimeout=Number(values["test-timeout"]);
if(!Number.isInteger(testTimeout)||testTimeout<1||testTimeout>900)throw Error("--test-timeout must be an integer in 1..900");
if(!values["killed-only"])for(const name of ["bundle","options"])
  if(!values[name])throw Error(`--${name} is required; supply an explicit current v7 bundle and matching options`);

async function killedExperiments() {
  const entries = [];
  for (const name of (await readdir(join(root, "experiments/ledger"))).sort()) {
    if (!name.endsWith(".json")) continue;
    const entry = JSON.parse(await readFile(join(root, "experiments/ledger", name), "utf8"));
    if (entry.status !== "killed") continue;
    if (!Array.isArray(entry.code_identifiers) || entry.code_identifiers.length === 0
      || entry.code_identifiers.some(id => typeof id !== "string" || id.length === 0))
      throw Error(`${entry.id}: killed entry requires nonempty code_identifiers`);
    entries.push(entry);
  }
  if (!entries.length) throw Error("No killed experiment entries found");
  const hits = [];
  const extensions = /\.(rs|mjs|cjs|js|ts|tsx|jsx|py|sh|clj|cljs|cljc|bb|cu|cuh|c|h|cpp|toml)$/;
  async function scan(directory) {
    for (const item of await readdir(directory, { withFileTypes: true })) {
      if (["vendor", "target", "node_modules", ".git", ".agents", ".jj"].includes(item.name) || item.isSymbolicLink()) continue;
      const path = join(directory, item.name);
      if (item.isDirectory()) { await scan(path); continue; }
      if (!extensions.test(item.name)) continue;
      const text = await readFile(path, "utf8");
      for (const entry of entries) for (const id of entry.code_identifiers) {
        if (relative(root, path).includes(id)) hits.push(`${entry.id}: ${relative(root, path)} (filename: ${id})`);
        text.split("\n").forEach((line, index) => {
          if (line.includes(id)) hits.push(`${entry.id}: ${relative(root, path)}:${index + 1}: ${id}`);
        });
      }
    }
  }
  for (const directory of ["rust/src", "rust/crates", "rust/tests", "tests", "scripts"]) await scan(join(root, directory));
  await scan(join(rustRoot, "examples")).catch(error => { if (error.code !== "ENOENT") throw error; });
  if (hits.length) throw Error(hits.join("\n"));
  return { entries: entries.map(entry => entry.id), hits };
}

if (values["killed-only"]) {
  try { console.log(JSON.stringify(await killedExperiments())); }
  catch (error) { console.error(String(error)); process.exitCode = 1; }
} else if (!values.locked && !values["settings-only"]) {
  // The entire admitted suite has a ten-minute deadline; lock admission may wait separately.
  const child = Bun.spawn(["flock", "-w", "900", values["gpu-lock"], "timeout", "--kill-after=5s", "600s",
    process.execPath, fileURLToPath(import.meta.url), ...process.argv.slice(2), "--locked"], { stdout: "inherit", stderr: "inherit" });
  process.exitCode = await child.exited;
} else {
  for (const name of values["settings-only"] ? ["trainer", "evaluator"] : ["test-binary", "trainer", "evaluator"])
    if (!values[name]) throw Error(`--${name} is required (build separately)`);
  for (const name of ["test-binary", "trainer", "evaluator", "options", "output", "bundle", "compare-bundle"])
    if (values[name]) values[name] = resolve(values[name]);
  await mkdir(values.output, { recursive: true });
  const env = { ...process.env, BURN_DEVICE: "cuda", DRE_TEST_GPU: "1", DRE_INTEGRATION_PROBE: "1",
    DRE_CUDA_MEMORY_LIMIT_BYTES: process.env.DRE_CUDA_MEMORY_LIMIT_BYTES ?? "80000000000",
    DRE_CUDA_MEMORY_RESERVE_BYTES: "27000000000", CUDA_CACHE_MAXSIZE: "8589934592",
    CUDA_CACHE_PATH: process.env.CUDA_CACHE_PATH ?? "/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5",
    CUBECL_ENVIRONMENT: process.env.CUBECL_ENVIRONMENT ?? "triplet-exact-output-20261031-radius24",
    DRE_INTEGRATION_OPTIONS: values.options, DRE_INTEGRATION_UPDATES: values.updates,
    DRE_INTEGRATION_LR_SCALE: values["lr-scale"], DRE_INTEGRATION_OUTPUT: values.output };
  const rows = [];
  const copies = [];
  async function run(name, command, cwd, extraEnv = {}) {
    const started = performance.now();
    const child = Bun.spawn(["timeout", "--kill-after=5s", `${testTimeout}s`, "nice", "-n", "10", ...command],
      { cwd, env: { ...env, ...extraEnv }, stdout: "pipe", stderr: "pipe" });
    const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
    const seconds = (performance.now() - started) / 1000;
    await Bun.write(join(values.output, `${name}.stdout`), stdout);
    await Bun.write(join(values.output, `${name}.stderr`), stderr);
    return { stdout, stderr, code, seconds };
  }
  function add(test, pass, seconds, detail) { rows.push({ test, result: pass ? "PASS" : "FAIL", seconds, detail }); }
  try {
  const killed = await run("killed-experiments", [process.execPath, fileURLToPath(import.meta.url), "--killed-only"], root);
  add("Killed experiments absent", killed.code === 0, killed.seconds, killed.code === 0 ? killed.stdout.trim() : killed.stderr.trim());
  async function copyBundle(source, name) {
    const target = join(values.output, name);
    await mkdir(target); // An existing copy must not silently select stale weights.
    copies.push(target);
    const copied = await run(`copy-${name}`, ["cp", "-a", "--reflink=auto", `${source}/.`, target], root);
    if (copied.code !== 0) throw Error(`Cannot copy ${source}: ${copied.stderr}`);
    return target;
  }
  const bundle = await copyBundle(values.bundle, "primary-bundle");
  const trainer = await run("trainer-settings", [values.trainer, "--settings-report", bundle, "--config", values.options], values["trainer-cwd"]);
  const evaluator = await run("evaluator-settings", [values.evaluator, "--settings-report", "--bundle", bundle], values["evaluator-cwd"]);
  let parity = false; let settings;
  try {
    const a = JSON.parse(trainer.stdout); const b = JSON.parse(evaluator.stdout);
    parity = trainer.code === 0 && evaluator.code === 0 && JSON.stringify(a) === JSON.stringify(b);
    settings = { trainer: a, evaluator: b };
  } catch { settings = { trainer, evaluator }; }
  await Bun.write(join(values.output, "settings.json"), JSON.stringify(settings, null, 2));
  add("Settings parity", parity, trainer.seconds + evaluator.seconds, parity ? "runtime, policy, draws and weights identical" : "see settings.json");
  if (!values["settings-only"]) {
  const activity = await run("gpu-admission", ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], root);
  if (activity.code !== 0 || activity.stdout.trim()) throw Error(`GPU is not free: ${activity.stdout} ${activity.stderr}`);
  async function train(path, label) {
    const result = await run(`${label}-gpu`, [values["test-binary"], "eval::integration_suite::checkpoint_training_extraction_gpu",
      "--exact", "--ignored", "--nocapture", "--test-threads=1"], values["trainer-cwd"], { DRE_INTEGRATION_BUNDLE: path });
    const line = result.stdout.split("\n").find(line => line.includes("INTEGRATION_RESULT "));
    const report = line ? JSON.parse(line.slice(line.indexOf("INTEGRATION_RESULT ")+"INTEGRATION_RESULT ".length)) : null;
    if (report) await Bun.write(join(values.output, `${label}-metrics.json`), JSON.stringify(report, null, 2));
    add(`${label}: Overfit`, report?.overfit_pass === true, result.seconds, report ? `NLL ${report.before_nll} -> ${report.after_nll}; TP ${report.before.tp} -> ${report.after.tp}` : `exit ${result.code}; see ${label}-gpu.stderr`);
    add(`${label}: Circuit event readout`, report?.consistency_pass === true, result.seconds, report ? `score mismatches ${report.before.event_score_mismatches} -> ${report.after.event_score_mismatches}; max error ${report.after.maximum_score_logp_error}; false choices ${report.before.false_choice_fraction} -> ${report.after.false_choice_fraction}` : "shared GPU sequence failed");
    add(`${label}: Memory growth`, report?.memory_pass === true, result.seconds, report ? `committed/first-update peak = ${report.memory_ratio}` : "shared GPU sequence failed");
    if (result.code !== 0 && report && report.overfit_pass && report.consistency_pass && report.memory_pass) add(`${label}: GPU process`, false, result.seconds, `exit ${result.code}`);
    // Overfit, circuit readout and memory share one sequence; historical v6 timings do not predict v7 cost.
    if(result.seconds>300)add(`${label}: Runtime budget`,false,result.seconds,"shared GPU sequence exceeded its 300-second deploy-test budget");
  }
  await train(bundle, basename(values.bundle));
  if(values["compare-bundle"]){
  const comparison = await copyBundle(values["compare-bundle"], "comparison-bundle");
  const compatibility = await run("comparison-compatibility", [values["test-binary"], "eval::integration_suite::checkpoint_compatibility_gpu",
    "--exact", "--ignored", "--nocapture", "--test-threads=1"], values["trainer-cwd"], { DRE_INTEGRATION_BUNDLE: comparison });
  if (compatibility.code !== 0) add("Comparison checkpoint load", false, compatibility.seconds, compatibility.stderr.trim());
  else if (compatibility.stdout.includes("INTEGRATION_COMPATIBILITY loadable")) await train(comparison, basename(values["compare-bundle"]));
  else if (compatibility.stdout.includes("INTEGRATION_COMPATIBILITY incompatible:")) rows.push({ test: "Other architecture", result: "SKIP", seconds: compatibility.seconds, detail: "real native loader rejects this architecture" });
  else add("Comparison checkpoint load", false, compatibility.seconds, "missing compatibility measurement");
  }
  }
  } catch (error) {
    add("Suite execution", false, 0, String(error));
  } finally {
    for (const path of copies) await rm(path, { recursive: true, force: true });
  }
  await Bun.write(join(values.output, "results.json"), JSON.stringify(rows, null, 2));
  console.log("Test\tResult\tSeconds\tDetail");
  for (const row of rows) console.log(`${row.test}\t${row.result}\t${row.seconds.toFixed(2)}\t${row.detail}`);
  console.log(`Evidence: ${values.output}; GPU rows share one measured sequence per bundle, not three runs.`);
  process.exitCode = rows.some(row => row.result === "FAIL") ? 1 : 0;
}
