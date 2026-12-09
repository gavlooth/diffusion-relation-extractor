#!/usr/bin/env bun
// Measured decision stability of the readout over the trajectory count R (config `readout_trajectories`).
//
// For each sampling seed s and each listed R the bundle is copied with hard links, its
// `train.sampling_seed` set to s and its `guidance.readout_trajectories` set to R (config.json, the
// manifest's copy and the config's checksum), and the one-document extraction test
// (`native54_real_bundle_step_diagnostics_and_document_cost_gpu`, which reads R from the bundle) runs
// every listed document. Two seeds give independent trajectory sets of the same R. Per document and R the agreement
// is the F1 between the two emitted fact sets (both empty: 1), averaged over seed pairs; then the mean
// over documents and its standard error over documents.
//
// Rule: R is the smallest listed count whose mean agreement is within one standard error (of the largest
// listed R) of the largest listed R's mean agreement. Run on a trained checkpoint only; the result goes
// to `readout_trajectories` with the measurement it came from.
//
// Usage (on Spark, cwd = the source directory, GPU environment and the runner lock as in the run scripts):
//   bun experiments/tools/trajectory-stability.mjs --executable <test executable> --bundle <bundle>
//     --options <production options json> --documents 0,16,30 --trajectories 1,2,4,8 --seeds 3,5,7
//     --scratch <directory> --out <report.json>
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, readdirSync, linkSync, writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";

const argument = (name) => {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0 || index + 1 >= process.argv.length) throw new Error(`missing --${name}`);
  return process.argv[index + 1];
};
const list = (name) => argument(name).split(",").map((value) => Number.parseInt(value.trim(), 10));
const [executable, bundle, options, scratch, out] = ["executable", "bundle", "options", "scratch", "out"].map(argument);
const [documents, trajectories, seeds] = ["documents", "trajectories", "seeds"].map(list);
if (seeds.length < 2) throw new Error("two seeds at least: agreement needs independent trajectory sets");
trajectories.sort((a, b) => a - b);

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

/** The text with the one integer field `name` set to `value`. */
function setNumber(text, name, value) {
  const pattern = new RegExp(`("${name}"\\s*:\\s*)\\d+`, "g");
  if ((text.match(pattern) ?? []).length !== 1) throw new Error(`the config must hold exactly one integer "${name}"`);
  return text.replace(pattern, (_, prefix) => `${prefix}${value}`);
}

/** The bundle with `train.sampling_seed` = seed and `guidance.readout_trajectories` = count: every file hard-linked but the config and the manifest. */
function seededBundle(seed, count) {
  const target = join(scratch, `bundle-seed-${seed}-r-${count}`);
  rmSync(target, { recursive: true, force: true });
  mkdirSync(target, { recursive: true });
  for (const file of readdirSync(bundle)) {
    if (file !== "config.json" && file !== "manifest.json") linkSync(join(bundle, file), join(target, file));
  }
  // The two values are replaced in the file's own text: a JSON round trip would write 1.0 as 1, which the loader rejects as a changed config.
  const configBytes = Buffer.from(setNumber(setNumber(readFileSync(join(bundle, "config.json"), "utf8"), "sampling_seed", seed), "readout_trajectories", count));
  writeFileSync(join(target, "config.json"), configBytes);
  const manifest = JSON.parse(readFileSync(join(bundle, "manifest.json"), "utf8"));
  if (manifest.ablation_switches && "sampling_seed" in manifest.ablation_switches) manifest.ablation_switches.sampling_seed = String(seed);
  for (const entry of manifest.files) if (entry.file === "config.json") entry.sha256 = sha256(configBytes);
  writeFileSync(join(target, "manifest.json"), JSON.stringify(manifest));
  return target;
}

/** Emitted fact keys per (R, document index) of one seed. */
function emitted(seed) {
  const sets = new Map();
  for (const count of trajectories) {
    for (const [index, facts] of emittedAt(seed, count)) sets.set(`${count}/${index}`, facts);
  }
  return sets;
}

/** Emitted fact keys per document index of one seed at one R. */
function emittedAt(seed, count) {
  const run = spawnSync(executable, ["--ignored", "--exact", "--nocapture",
    "eval::modes::tests::native54_real_bundle_step_diagnostics_and_document_cost_gpu"], {
    env: { ...process.env, DRE_INTEGRATION_BUNDLE: seededBundle(seed, count), DRE_INTEGRATION_OPTIONS: options,
      DRE_NATIVE54_DOCUMENTS: documents.join(",") },
    encoding: "utf8", maxBuffer: 1 << 30,
  });
  const line = run.stdout.split("\n").find((text) => text.startsWith("NATIVE54_DOCUMENT_COST "));
  if (run.status !== 0 || !line) throw new Error(`seed ${seed}, R ${count}: the extraction test failed (status ${run.status})\n${run.stderr.slice(-4000)}`);
  const report = JSON.parse(line.slice("NATIVE54_DOCUMENT_COST ".length));
  const sets = new Map();
  for (const measurement of report.measurements) {
    const facts = (measurement.last?.facts ?? []).filter((fact) => fact.emitted).map((fact) =>
      `${fact.predicate_id}|${fact.subject_span?.start_byte}:${fact.subject_span?.end_byte}|${fact.object_span?.start_byte}:${fact.object_span?.end_byte}`);
    sets.set(measurement.index, new Set(facts));
  }
  return sets;
}

const f1 = (a, b) => {
  if (a.size === 0 && b.size === 0) return 1;
  const both = [...a].filter((key) => b.has(key)).length;
  return (2 * both) / (a.size + b.size);
};

const bySeed = seeds.map(emitted);
const rows = trajectories.map((count) => {
  const perDocument = documents.map((document) => {
    const key = `${count}/${document}`;
    const values = [];
    for (let i = 0; i < seeds.length; i++) for (let j = i + 1; j < seeds.length; j++) values.push(f1(bySeed[i].get(key), bySeed[j].get(key)));
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  });
  const mean = perDocument.reduce((sum, value) => sum + value, 0) / perDocument.length;
  const variance = perDocument.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(perDocument.length - 1, 1);
  return { readout_trajectories: count, mean_agreement_f1: mean, standard_error: Math.sqrt(variance / perDocument.length), per_document: perDocument };
});
const largest = rows[rows.length - 1];
const chosen = rows.find((row) => row.mean_agreement_f1 >= largest.mean_agreement_f1 - largest.standard_error);
const report = { bundle, documents, seeds, rule: "smallest R whose mean agreement F1 is within one standard error of the largest listed R's",
  readout_trajectories: chosen.readout_trajectories, rows };
writeFileSync(out, JSON.stringify(report, null, 2));
console.log(JSON.stringify({ readout_trajectories: chosen.readout_trajectories, rows: rows.map(({ per_document, ...row }) => row) }));
