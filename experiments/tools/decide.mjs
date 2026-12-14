import { mkdir } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { criteriaForTest, parseMetric, validateEntry, validateEntryFile } from "./validate-entry.mjs";
import { isDeepStrictEqual } from "node:util";
import { createHash } from "node:crypto";

export const BOOTSTRAP_RESAMPLES = 2000;
export const BOOTSTRAP_SEED = 20261106;

function identity(row, includeHash = true) {
  const fields = includeHash ? ["source", "language", "id", "record_sha256"] : ["source", "language", "id"];
  if (!row || fields.some((field) => typeof row[field] !== "string" || row[field].length === 0)) {
    throw new Error(`Document requires ${fields.join("/")}`);
  }
  return JSON.stringify(fields.map((field) => row[field]));
}

function indexCompletionReport(report, label, test, fields) {
  if (report?.format !== "dre-completion-diagnostic-1" || !Array.isArray(report.completion?.documents)) {
    throw new Error(`${label}: missing completion diagnostic documents`);
  }
  const rows = report.completion.documents;
  if (rows.length !== test.cohort_document_count || report.cohort.document_count !== rows.length) {
    throw new Error(`${label}: completion cohort cardinality differs from registration`);
  }
  const { pools, fresh_scores } = report.completion_replicates ?? {};
  if (!Number.isSafeInteger(pools) || pools < 1 || !Number.isSafeInteger(fresh_scores) || fresh_scores < 1) {
    throw new Error(`${label}: completion replicate counts must be positive integers`);
  }
  const documents = new Map();
  for (const row of rows) {
    const key = identity(row);
    if (!Array.isArray(row.replicates) || row.replicates.length !== pools * fresh_scores
      || typeof row.matching_sha256 !== "string" || !row.matching_sha256
      || typeof row.gold_event_sha256 !== "string" || !row.gold_event_sha256
      || typeof row.occurrence !== "string" || !row.occurrence) {
      throw new Error(`${label}: incomplete completion replicate or fixed-target identity`);
    }
    const indices = new Set();
    const mean = Object.fromEntries(fields.map(field => [field, 0]));
    for (const replicate of row.replicates) {
      const { pool, fresh } = replicate;
      if (!Number.isSafeInteger(pool) || pool < 0 || pool >= pools
        || !Number.isSafeInteger(fresh) || fresh < 0 || fresh >= fresh_scores
        || indices.has(`${pool}:${fresh}`)) throw new Error(`${label}: invalid or repeated completion replicate`);
      indices.add(`${pool}:${fresh}`);
      for (const field of fields) {
        const value = replicate.measurements?.[field];
        if (!Number.isFinite(value)) throw new Error(`${label}: missing or nonfinite completion ${field}`);
        mean[field] += value / row.replicates.length;
      }
    }
    if (!documents.has(key)) documents.set(key, { source: row.source, counts: [], stages: [], targets: [] });
    const document = documents.get(key);
    if (document.targets.some(target => target[0] === row.occurrence)) throw new Error(`${label}: repeated completion occurrence`);
    document.counts.push(mean);
    // Trained checkpoints recompute matching; their pairing keeps the fixed gold event and occurrence only.
    document.targets.push(test.completion_matching === "per_checkpoint"
      ? [row.occurrence, row.gold_event_sha256] : [row.occurrence, row.matching_sha256, row.gold_event_sha256]);
  }
  return documents;
}

function indexReport(report, label, needStages) {
  const mode = report?.modes?.proposed_entities;
  if (!Array.isArray(mode?.documents)) throw new Error(`${label}: missing modes.proposed_entities.documents`);
  const documents = new Map();
  const identities = new Map();
  for (const row of mode.documents) {
    const key = identity(row);
    const base = identity(row, false);
    if (!documents.has(key)) documents.set(key, { source: row.source, counts: [], stages: [] });
    documents.get(key).counts.push(row.counts);
    if (!identities.has(base)) identities.set(base, new Set());
    identities.get(base).add(key);
  }
  if (needStages) {
    if (!Array.isArray(mode.loss_stages?.documents)) throw new Error(`${label}: missing loss_stages.documents`);
    for (const row of mode.loss_stages.documents) {
      // Existing reports omit the hash here. Resolve it only when the full
      // source/language/id identifies exactly one canonical count document.
      let key;
      if (row.record_sha256 !== undefined) key = identity(row);
      else {
        const candidates = identities.get(identity(row, false));
        if (!candidates || candidates.size !== 1) throw new Error(`${label}: ambiguous or missing loss-stage document identity`);
        key = candidates.values().next().value;
      }
      if (!documents.has(key)) throw new Error(`${label}: loss-stage document has no matching counts`);
      documents.get(key).stages.push(row.stages);
    }
  }
  return documents;
}

export function reportIdentity(report) {
  const fields = ["evaluator_sha256", "model_sha256"];
  for (const field of fields) if (typeof report?.[field] !== "string" || !report[field].trim()) throw new Error(`Both reports require ${field}`);
  if (typeof report?.cohort?.sha256 !== "string" || !report.cohort.sha256.trim()) throw new Error("Both reports require cohort.sha256");
  return { evaluator_sha256: report.evaluator_sha256, model_sha256: report.model_sha256, cohort_sha256: report.cohort.sha256 };
}

function assertComparableReports(test, control, treatment) {
  const differs = new Set(test.differs ?? []);
  for (const [arm, report] of [["control", control], ["treatment", treatment]]) {
    if (test.completion_laws && report.completion_law !== test.completion_laws[arm]) {
      throw new Error(`${arm} completion law differs from registration`);
    }
    const identity = reportIdentity(report);
    for (const field of test.model_policy_fields ?? []) if (typeof report[field] !== "string" || !report[field].trim()) throw new Error(`Both reports require ${field}`);
    for (const [field, expected] of Object.entries(test.report_identities?.[arm] ?? {})) {
      if ((field === "cohort_sha256" ? identity[field] : report[field]) !== expected) throw new Error(`${arm} report ${field} does not match registered identity`);
    }
  }
  for (const [category, field] of [["evaluator", "evaluator_sha256"], ["model", "model_sha256"]]) {
    if (differs.has(category) || (category === "model" && test.kind === "train_probe")) continue;
    if (control[field] !== treatment[field]) throw new Error(`Report ${field} differs; register tests[].differs: ["${category}"] to permit this treatment`);
  }
  if (!differs.has("settings")) {
    const legacy = test.report_schema_compatibility === "native-v3-v4";
    if (legacy && (![3, 4].includes(control.version) || ![3, 4].includes(treatment.version))) throw new Error("native-v3-v4 requires report version 3 or 4");
    const setting = (report, field) => {
      // Python extraction records measured memory and revision counts beside its settings.
      if (field === "memory" && report.memory?.host && report.memory?.cuda_allocator) {
        const { available_bytes, system_total_bytes, process_rss_bytes, process_peak_rss_bytes, ...host } = report.memory.host;
        const { committed_bytes, peak_committed_bytes, reserved_bytes, peak_reserved_bytes, ...cuda_allocator } = report.memory.cuda_allocator;
        return { ...report.memory, host, cuda_allocator };
      }
      if (field === "retries" && Number.isInteger(report.retries?.attempted_groups)
          && Number.isInteger(report.retries.accepted_groups)) {
        const { attempted_groups, accepted_groups, ...settings } = report.retries;
        return settings;
      }
      if (legacy && field === "draws_per_round" && report[field] === undefined) {
        const samples = report.manifest?.ablation_switches?.joint_samples;
        if (typeof samples !== "string" || !/^[1-9]\d*$/.test(samples) || !Number.isSafeInteger(Number(samples))) throw new Error("Historical report needs manifest joint_samples to compare draws_per_round");
        return Number(samples);
      }
      if (legacy && field === "semantics") {
        const { endpoint_validity, output_validity, ...shared } = report.semantics ?? {};
        return shared;
      }
      return report[field];
    };
    // Compare recorded configuration, not outputs, checkpoint locations or
    // checkpoint manifests (which legitimately change after training).
    const outputs = new Set(["model_sha256", "evaluator_sha256", "bundle", "manifest", "cohort", "modes", "latency", "timing",
      ...(test.completion_laws ? ["completion", "completion_law"] : []),
      ...(test.model_policy_fields ?? []), ...(legacy ? ["version"] : [])]);
    const fields = new Set([...Object.keys(control), ...Object.keys(treatment)]);
    const changed = [...fields].filter((field) => !outputs.has(field) && !isDeepStrictEqual(setting(control, field), setting(treatment, field)));
    for (const field of ["threads", "document_execution"]) {
      if (!isDeepStrictEqual(control.latency?.[field], treatment.latency?.[field])) changed.push(`latency.${field}`);
    }
    if (changed.length) throw new Error(`Report settings differ: ${changed.sort().join(", ")}; register tests[].differs: ["settings"] to permit this treatment`);
  }
}

function assertSameDocuments(control, treatment) {
  let controlRows = 0, treatmentRows = 0, missingTreatmentRows = 0, missingControlRows = 0;
  for (const [key, document] of control) {
    controlRows += document.counts.length;
    missingTreatmentRows += Math.max(0, document.counts.length - (treatment.get(key)?.counts.length ?? 0));
  }
  for (const [key, document] of treatment) {
    treatmentRows += document.counts.length;
    missingControlRows += Math.max(0, document.counts.length - (control.get(key)?.counts.length ?? 0));
  }
  if (missingTreatmentRows || missingControlRows) {
    const overlap = [...control.keys()].some((key) => treatment.has(key));
    throw new Error(`Report document-key multisets differ${overlap ? "" : " (no overlapping documents)"}: control=${controlRows} rows/${control.size} keys, treatment=${treatmentRows} rows/${treatment.size} keys, missing_from_treatment=${missingTreatmentRows}, missing_from_control=${missingControlRows}`);
  }
  for (const [key, document] of control) {
    if (document.targets && !isDeepStrictEqual([...document.targets].sort(), [...treatment.get(key).targets].sort())) {
      throw new Error("Completion fixed gold event, matching or occurrence identities differ");
    }
  }
  if (control.size === 0) throw new Error("Reports have no overlapping documents");
}

function count(row, field) {
  const value = row?.[field];
  if (!Number.isFinite(value) || value < 0) throw new Error(`Missing or invalid nonnegative count: ${field}`);
  return value;
}

function components(document, metric) {
  if (metric.kind === "completion") {
    // Repeated occurrences and pool/fresh draws never become extra bootstrap units.
    return [document.counts.reduce((total, row) => total + row[metric.field], 0) / document.counts.length, 1];
  }
  let numerator = 0;
  let denominator = 0;
  const stageMetric = metric.kind === "stage" || metric.kind === "width";
  const rows = stageMetric ? document.stages : document.counts;
  if (stageMetric && rows.length !== document.counts.length) throw new Error("Missing loss-stage rows for paired document");
  for (const row of rows) {
    switch (metric.kind) {
      case "tp": case "fp": numerator += count(row, metric.kind); break;
      case "precision": numerator += count(row, "tp"); denominator += count(row, "tp") + count(row, "fp"); break;
      case "recall": numerator += count(row, "tp"); denominator += count(row, "tp") + count(row, "fn_"); break;
      case "f1": numerator += 2 * count(row, "tp"); denominator += 2 * count(row, "tp") + count(row, "fp") + count(row, "fn_"); break;
      case "span_recall": numerator += count(row, "span_matched"); denominator += count(row, "span_gold"); break;
      case "pair_coverage": numerator += count(row, "pair_covered"); denominator += count(row, "pair_gold"); break;
      case "outputs_per_gold": numerator += count(row, "outputs"); denominator += count(row, "gold_relations"); break;
      case "endpoint_exact_share": numerator += count(row, "endpoint_exact"); denominator += 2 * count(row, "outputs"); break;
      case "endpoint_unannotated_share": numerator += count(row, "endpoint_unannotated"); denominator += 2 * count(row, "outputs"); break;
      case "endpoint_cuts_word_share": numerator += count(row, "endpoint_cuts_word"); denominator += 2 * count(row, "outputs"); break;
      case "stage": numerator += count(row, metric.field); denominator += count(row, "gold"); break;
      case "width": {
        const widths = row?.[metric.field];
        if (!Array.isArray(widths) || widths.length < 7) throw new Error(`Missing or invalid width histogram: ${metric.field}`);
        widths.forEach((_, index) => {
          const value = count(widths, index);
          denominator += value;
          if (index >= 6) numerator += value;
        });
        break;
      }
    }
  }
  return [numerator, denominator];
}

export function randomGenerator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = Math.imul(state ^ (state >>> 15), state | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

export function percentile(sorted, probability) {
  const position = (sorted.length - 1) * probability;
  const lower = Math.floor(position);
  const weight = position - lower;
  return sorted[lower] + weight * (sorted[Math.ceil(position)] - sorted[lower]);
}

function estimate(criterion, control, treatment, pairedKeys) {
  const metric = parseMetric(criterion.metric);
  const sources = new Set(criterion.sources ?? []);
  const keys = pairedKeys.filter((key) => sources.size === 0 || sources.has(control.get(key).source));
  if (keys.length === 0) throw new Error(`No overlapping documents for metric ${criterion.metric} and its sources filter`);
  const left = keys.map((key) => components(control.get(key), metric));
  const right = keys.map((key) => components(treatment.get(key), metric));
  const additive = metric.kind === "tp" || metric.kind === "fp";
  const value = (numerator, denominator) => additive ? numerator : denominator === 0 ? 0 : numerator / denominator;
  let cn = 0, cd = 0, tn = 0, td = 0;
  for (let i = 0; i < keys.length; i++) {
    cn += left[i][0]; cd += left[i][1]; tn += right[i][0]; td += right[i][1];
  }
  const controlValue = value(cn, cd);
  const treatmentValue = value(tn, td);
  const random = randomGenerator(BOOTSTRAP_SEED);
  // Resampling one canonical document only repeats its point estimate.
  const draws = new Array(keys.length > 1 ? BOOTSTRAP_RESAMPLES : 0);
  for (let sample = 0; sample < draws.length; sample++) {
    cn = 0; cd = 0; tn = 0; td = 0;
    for (let i = 0; i < keys.length; i++) {
      const index = Math.floor(random() * keys.length);
      cn += left[index][0]; cd += left[index][1]; tn += right[index][0]; td += right[index][1];
    }
    draws[sample] = value(tn, td) - value(cn, cd);
  }
  draws.sort((a, b) => a - b);
  return {
    metric: criterion.metric,
    sources: criterion.sources ?? [],
    direction: criterion.direction,
    control: controlValue,
    treatment: treatmentValue,
    point_estimate: treatmentValue - controlValue,
    ci95: draws.length ? [percentile(draws, 0.025), percentile(draws, 0.975)] : null,
    n_documents: keys.length,
  };
}

export function decide(entry, controlReport, treatmentReport, { testIndex = 0 } = {}) {
  const errors = validateEntry(entry);
  if (errors.length) throw new Error(errors.join("\n"));
  if (!Number.isSafeInteger(testIndex) || testIndex < 0 || testIndex >= entry.tests.length) throw new Error("test-index is outside the registered tests array");
  const criteria = criteriaForTest(entry, entry.tests[testIndex]);
  const cohort = controlReport?.cohort?.sha256;
  if (typeof cohort !== "string" || !cohort || typeof treatmentReport?.cohort?.sha256 !== "string") throw new Error("Both reports require cohort.sha256");
  if (cohort !== treatmentReport.cohort.sha256) throw new Error("Report cohorts differ (cohort.sha256)");
  assertComparableReports(entry.tests[testIndex], controlReport, treatmentReport);
  const metrics = [...criteria.signature, ...criteria.guardrails,
    ...(entry.tests[testIndex].diagnostics ?? []).map(metric => ({ metric }))].map(({ metric }) => parseMetric(metric));
  const completionFields = [...new Set(metrics.filter(metric => metric.kind === "completion").map(metric => metric.field))];
  if (completionFields.length && metrics.some(metric => metric.kind !== "completion")) {
    throw new Error("Completion diagnostics cannot be mixed with extraction metrics");
  }
  const needStages = metrics.some(metric => ["stage", "width"].includes(metric.kind));
  const index = (report, label) => completionFields.length
    ? indexCompletionReport(report, label, entry.tests[testIndex], completionFields) : indexReport(report, label, needStages);
  const control = index(controlReport, "control");
  const treatment = index(treatmentReport, "treatment");
  assertSameDocuments(control, treatment);
  // Sorting makes the fixed-seed computation independent of report row order.
  const keys = [...control.keys()].sort();
  const signature = criteria.signature.map((criterion) => {
    const result = estimate(criterion, control, treatment, keys);
    if (result.ci95 === null) {
      return { ...result, min_effect: criterion.min_effect, passed: false,
        reasons: ["a paired interval requires more than one canonical document"] };
    }
    const signedEffect = criterion.direction === "up" ? result.point_estimate : -result.point_estimate;
    const excludesZero = criterion.direction === "up" ? result.ci95[0] > 0 : result.ci95[1] < 0;
    const passed = excludesZero && signedEffect >= criterion.min_effect;
    const reasons = [];
    if (!excludesZero) reasons.push("95% CI does not exclude zero in the predicted direction");
    if (signedEffect < criterion.min_effect) reasons.push("predicted effect is below min_effect");
    return { ...result, min_effect: criterion.min_effect, passed, reasons };
  });
  const guardrails = criteria.guardrails.map((criterion) => {
    const result = estimate(criterion, control, treatment, keys);
    if (result.ci95 === null) {
      return { ...result, tolerance: criterion.tolerance, failed: false,
        reasons: ["a paired interval requires more than one canonical document"] };
    }
    const failed = criterion.direction === "not_down"
      ? result.point_estimate < -criterion.tolerance && result.ci95[1] < 0
      : result.point_estimate > criterion.tolerance && result.ci95[0] > 0;
    return { ...result, tolerance: criterion.tolerance, failed,
      reasons: failed ? ["adverse effect exceeds tolerance and 95% CI excludes zero"] : [] };
  });
  const reasons = [];
  signature.forEach((result, index) => { if (!result.passed) reasons.push(`signature[${index}] ${result.metric}: ${result.reasons.join("; ")}`); });
  guardrails.forEach((result, index) => { if (result.reasons.length) reasons.push(`guardrails[${index}] ${result.metric}: ${result.reasons.join("; ")}`); });
  const failed = signature.some(result => result.ci95 !== null && !result.passed) || guardrails.some(result => result.failed);
  const missingInterval = [...signature, ...guardrails].some(result => result.ci95 === null);
  return {
    id: entry.id,
    test_index: testIndex,
    tier: entry.tests[testIndex].tier,
    verdict: failed ? "KILLED" : missingInterval ? "INCONCLUSIVE" : "SURVIVES",
    reasons: reasons.length ? reasons : ["all predicted signatures pass and no guardrail fails"],
    cohort_sha256: cohort,
    n_documents: keys.length,
    bootstrap: { resamples: BOOTSTRAP_RESAMPLES, seed: BOOTSTRAP_SEED, confidence: 0.95, unit: "canonical_document", interval: "percentile", zero_denominator: 0 },
    signature,
    guardrails,
    ...(entry.tests[testIndex].diagnostics?.length ? { diagnostics: entry.tests[testIndex].diagnostics.map(metric =>
      estimate({ metric, direction: "diagnostic_only" }, control, treatment, keys)) } : {}),
  };
}

export async function appendResult(path, result) {
  const file = Bun.file(path);
  let results = [];
  if (await file.exists()) {
    results = await file.json();
    if (!Array.isArray(results)) throw new Error(`Results file must contain an array: ${path}`);
  }
  results.push(result);
  await mkdir(dirname(path), { recursive: true });
  await Bun.write(path, `${JSON.stringify(results, null, 2)}\n`);
}

export async function runDecision(entryPath, controlPath, treatmentPath, { testIndex = 0 } = {}) {
  const { entry, commit, root } = await validateEntryFile(entryPath);
  const paths = { control: resolve(controlPath), treatment: resolve(treatmentPath) };
  const texts = await Promise.all([Bun.file(controlPath).text(), Bun.file(treatmentPath).text()]);
  const [control, treatment] = texts.map(text => JSON.parse(text));
  const report_inventory = Object.fromEntries(["control", "treatment"].map((arm, index) => [arm, {
    sha256: createHash("sha256").update(texts[index]).digest("hex"), ...reportIdentity(index === 0 ? control : treatment),
  }]));
  for (const arm of ["control", "treatment"]) {
    const action = entry.tests[testIndex]?.[arm];
    if (action?.kind === "report" && action.sha256 !== undefined && action.sha256 !== report_inventory[arm].sha256) throw new Error(`${arm} report differs from registered SHA256`);
  }
  const result = {
    ...decide(entry, control, treatment, { testIndex }),
    entry_commit: commit,
    entry_sha256: createHash("sha256").update(await Bun.file(entryPath).text()).digest("hex"),
    report_inventory,
    reports: paths,
    decided_at: new Date().toISOString(),
  };
  await appendResult(join(root, "experiments", "results", `${entry.id}.json`), result);
  return result;
}

if (import.meta.main) {
  try {
    const args = Bun.argv.slice(2);
    if (args.length !== 3 && (args.length !== 5 || args[3] !== "--test-index" || !/^\d+$/.test(args[4]))) {
      throw new Error("Usage: bun experiments/tools/decide.mjs ENTRY.json CONTROL_REPORT.json TREATMENT_REPORT.json [--test-index i]");
    }
    const result = await runDecision(args[0], args[1], args[2], { testIndex: args.length === 5 ? Number(args[4]) : 0 });
    console.log(JSON.stringify(result, null, 2));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
