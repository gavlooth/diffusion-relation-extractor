import { dirname, isAbsolute, relative, resolve } from "node:path";

const STATUSES = new Set(["registered", "approved", "running", "killed", "survived", "deployed", "withdrawn"]);
const TEST_KINDS = new Set(["offline", "fixed_checkpoint", "train_probe"]);
const METRICS = new Set(["f1", "precision", "recall", "tp", "fp", "span_recall", "pair_coverage",
  "outputs_per_gold", "endpoint_exact_share", "endpoint_unannotated_share", "endpoint_cuts_word_share"]);
const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const text = (value) => typeof value === "string" && value.trim().length > 0;
const nonnegative = (value) => Number.isFinite(value) && value >= 0;
const strings = (value) => Array.isArray(value) && value.every(text);

// An entry id: H, at least three digits (a date-shaped number included), an optional lower-case letter,
// then lower-case words joined by single hyphens. It also names the entry's directory, so no path syntax.
export const ENTRY_ID = /^H\d{3,}[a-z]?-[a-z0-9]+(?:-[a-z0-9]+)*$/;

export function parseMetric(metric) {
  if (METRICS.has(metric)) return { kind: metric };
  if (["completion:direct_bound", "completion:gold_ce", "completion:latent_surprisal", "completion:latent_disagreement",
    "completion:unknown_empty_share", "completion:unknown_entropy", "completion:missing_count_rps", "completion:none_missing_brier",
    "completion:missing_count_nll", "completion:later_missing_count_nll", "completion:count_reward_cross_seed"].includes(metric)) {
    return { kind: "completion", field: metric.slice(11) };
  }
  if (typeof metric === "string" && /^stage:[a-z][a-z0-9_]*$/.test(metric)) {
    return { kind: "stage", field: metric.slice(6) };
  }
  if (metric === "width_ge64:pool" || metric === "width_ge64:chosen") {
    return { kind: "width", field: `${metric.slice(11)}_endpoint_widths` };
  }
  throw new Error(`Unknown metric: ${String(metric)}`);
}

// Historical train_probe actions of the retired Rust build may carry a guard-resume policy or registered
// intermediate saves; their schema is still checked so every ledger entry keeps parsing.
export function guardResumeErrors(action) {
  const policy = action.guard_resumes;
  if (policy === undefined) return [];
  if (action.kind !== 'train_probe' || !policy || typeof policy !== 'object' || Array.isArray(policy)
    || !Number.isSafeInteger(policy.max_restarts) || policy.max_restarts < 1 || policy.max_restarts > 15
    || Object.keys(policy).some(key => !['max_restarts', 'continuation'].includes(key))) return ['guard_resumes requires a train_probe policy with max_restarts in1..15'];
  const prior = policy.continuation;
  if (prior === undefined) return [];
  if (!prior || typeof prior !== 'object' || Array.isArray(prior)
    || Object.keys(prior).some(key => !['directory', 'manifest_sha256', 'previous_action_sha256', 'finish_sha256', 'timing', 'timing_sha256'].includes(key))
    || !['directory', 'timing'].every(key => typeof prior[key] === 'string' && isAbsolute(prior[key]))
    || !['manifest_sha256', 'previous_action_sha256', 'finish_sha256', 'timing_sha256'].every(key => /^[a-f0-9]{64}$/.test(prior[key] ?? ''))) return ['guard_resumes.continuation requires absolute directory/timing and pinned manifest, prior action, finish and timing SHA256s'];
  return [];
}

export function snapshotErrors(action) {
  const steps = action.snapshot_steps;
  if (steps === undefined) return [];
  if (action.kind !== 'train_probe' || action.guard_resumes !== undefined || !Array.isArray(steps) || !steps.length
    || steps.some((step, i) => !Number.isSafeInteger(step) || step < 1 || (i && step <= steps[i - 1]))) return ['snapshot_steps requires a train_probe without guard_resumes and increasing positive steps'];
  return [];
}

function validateAction(action, path, errors) {
  if (!object(action)) {
    errors.push(`${path} must be an action object`);
    return;
  }
  if (!["report", "fixed_checkpoint", "train_probe"].includes(action.kind)) {
    errors.push(`${path}.kind must be report, fixed_checkpoint, or train_probe`);
    return;
  }
  const paths = action.kind === "report" ? ["path"] : action.kind === "fixed_checkpoint"
    ? ["bundle", "eval"] : ["bundle", "prod_train", "options", "eval"];
  for (const field of paths) {
    if (!text(action[field]) || !isAbsolute(action[field])) errors.push(`${path}.${field} must be an absolute path`);
  }
  if (action.train_memory_limit_bytes !== undefined && (action.kind !== "train_probe"
    || !Number.isSafeInteger(action.train_memory_limit_bytes) || action.train_memory_limit_bytes < 1
    || action.train_memory_limit_bytes > 90000000000)) errors.push(`${path}.train_memory_limit_bytes requires a train_probe integer in 1..90000000000`);
  errors.push(...[...guardResumeErrors(action), ...snapshotErrors(action)].map(error => `${path}.${error}`));
  if (action.sha256 !== undefined && (action.kind !== "report" || !/^[a-f0-9]{64}$/.test(action.sha256))) errors.push(`${path}.sha256 must be a report SHA256`);
  if (action.model_from_test !== undefined && (action.kind !== "fixed_checkpoint" || !object(action.model_from_test)
    || !Number.isSafeInteger(action.model_from_test.test) || action.model_from_test.test < 0
    || !["control", "treatment"].includes(action.model_from_test.arm))) errors.push(`${path}.model_from_test must name a fixed-checkpoint prerequisite and arm`);
  if (action.kind !== "report") {
    if (!Number.isSafeInteger(action.documents) || action.documents < 1) errors.push(`${path}.documents must be a positive integer`);
    if (action.eval_memory_limit_bytes !== undefined && (!Number.isSafeInteger(action.eval_memory_limit_bytes) || action.eval_memory_limit_bytes < 1)) errors.push(`${path}.eval_memory_limit_bytes must be a positive integer`);
    const args = action.kind === "fixed_checkpoint" ? "args" : "eval_args";
    if (!Array.isArray(action[args]) || !action[args].every((arg) => typeof arg === "string")) errors.push(`${path}.${args} must be a string array`);
  }
  if (action.kind === "train_probe") {
    if (!(action.updates === undefined && action.paired_resume !== undefined) && (!Number.isSafeInteger(action.updates) || action.updates < 1)) errors.push(`${path}.updates must be a positive integer or use paired_resume`);
    if (action.paired_resume !== undefined && (!text(action.paired_resume) || !isAbsolute(action.paired_resume))) errors.push(`${path}.paired_resume must be an absolute path`);
    for (const field of ["prod_train_sha256", "bundle_manifest_sha256"]) if (action[field] !== undefined && !/^[a-f0-9]{64}$/.test(action[field])) errors.push(`${path}.${field} must be a SHA256`);
    if (!object(action.option_overrides)) errors.push(`${path}.option_overrides must be an object`);
    else for (const [field, value] of Object.entries(action.option_overrides)) {
      if (field === "output") {
        if (!text(value) || !isAbsolute(value)) errors.push(`${path}.option_overrides.output must be an absolute path`);
      } else if (field === "eval_interval") {
        if (!Number.isSafeInteger(value) || value < 1) errors.push(`${path}.option_overrides.eval_interval must be a positive integer`);
      } else errors.push(`${path}.option_overrides.${field} is not accepted when resuming`);
    }
  }
}

export function criteriaForTest(entry, test) {
  return {
    signature: test.signature === undefined ? entry.signature : test.signature,
    guardrails: test.guardrails === undefined ? entry.guardrails : test.guardrails,
  };
}

function validateCriteria(criteria, dedicated, errors, prefix = "", allowEmptySignature = false) {
  for (const [field, directions, threshold] of [["signature", ["up", "down"], "min_effect"], ["guardrails", ["not_down", "not_up"], "tolerance"]]) {
    if (!Array.isArray(criteria[field]) || (field === "signature" && !allowEmptySignature && criteria[field].length === 0)) {
      errors.push(`${prefix}${field} must be ${field === "signature" && !allowEmptySignature ? "a nonempty" : "an"} array`);
      continue;
    }
    criteria[field].forEach((criterion, index) => {
      const path = `${prefix}${field}[${index}]`;
      if (!object(criterion)) { errors.push(`${path} must be an object`); return; }
      if (dedicated) {
        if (!text(criterion.metric)) errors.push(`${path}.metric must be a nonempty dedicated metric`);
      } else {
        try { parseMetric(criterion.metric); } catch (error) { errors.push(`${path}: ${error.message}`); }
      }
      if (criterion.sources !== undefined && !strings(criterion.sources)) errors.push(`${path}.sources must be a string array`);
      if (!directions.includes(criterion.direction)) errors.push(`${path}.direction must be ${directions.join(" or ")}`);
      if (!nonnegative(criterion[threshold])) errors.push(`${path}.${threshold} must be a finite nonnegative number`);
    });
  }
  if (allowEmptySignature && criteria.signature?.length === 0 && criteria.guardrails?.length === 0) errors.push(`${prefix}needs at least one signature or guardrail`);
}

export function validateEntry(entry) {
  const errors = [];
  if (!object(entry)) return ["entry must be an object"];
  if (!ENTRY_ID.test(entry.id ?? "")) errors.push("id must have the form H001-hypothesis-name or H001b-hypothesis-name");
  if (entry.pipeline !== undefined && entry.pipeline !== "dedicated") errors.push("pipeline must be dedicated when supplied");
  const dedicated = entry.pipeline === "dedicated";
  if (dedicated && !text(entry.decision_rule?.command)) errors.push("dedicated pipeline needs decision_rule.command");
  if (!text(entry.created) || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/.test(entry.created) || !Number.isFinite(Date.parse(entry.created))) errors.push("created must be an ISO-8601 timestamp");
  if (!STATUSES.has(entry.status)) errors.push("status is not a recognized entry status");
  for (const field of ["claim", "mechanism"]) if (!text(entry[field])) errors.push(`${field} must be a nonempty string`);
  if (!strings(entry.confounders)) errors.push("confounders must be an array of nonempty strings");
  validateCriteria(entry, dedicated, errors);
  if (!Array.isArray(entry.tests) || entry.tests.length === 0) errors.push("tests must be a nonempty array");
  else {
    let previousTier = 0;
    entry.tests.forEach((test, index) => {
      const path = `tests[${index}]`;
      if (!object(test)) { errors.push(`${path} must be an object`); return; }
      if (!Number.isSafeInteger(test.tier) || test.tier < 1) errors.push(`${path}.tier must be a positive integer`);
      else {
        if (test.tier < previousTier) errors.push(`${path}.tier must be ascending (cheapest first)`);
        previousTier = test.tier;
      }
      if (!TEST_KINDS.has(test.kind)) errors.push(`${path}.kind is not recognized`);
      if (test.requires_survival !== undefined && (!Array.isArray(test.requires_survival)
        || test.requires_survival.some((prior) => !Number.isSafeInteger(prior) || prior < 0 || prior >= index)
        || new Set(test.requires_survival).size !== test.requires_survival.length)) errors.push(`${path}.requires_survival must contain unique earlier test indices`);
      if (test.runs_regardless_of !== undefined) {
        if (!Array.isArray(test.runs_regardless_of)
          || test.runs_regardless_of.some((prior) => !Number.isSafeInteger(prior) || prior < 0 || prior >= index)
          || new Set(test.runs_regardless_of).size !== test.runs_regardless_of.length) errors.push(`${path}.runs_regardless_of must contain unique earlier test indices`);
        else if (test.runs_regardless_of.some((prior) => entry.tests[prior]?.tier < test.tier
          || (Array.isArray(test.requires_survival) && test.requires_survival.includes(prior)))) errors.push(`${path}.runs_regardless_of cannot include survival prerequisites`);
      }
      if (test.report_identities !== undefined) {
        if (!object(test.report_identities) || Object.keys(test.report_identities).some((arm) => !["control", "treatment"].includes(arm))) errors.push(`${path}.report_identities must contain control/treatment identity objects`);
        else for (const [arm, identities] of Object.entries(test.report_identities)) {
          if (!object(identities) || !Object.keys(identities).length || Object.entries(identities).some(([field, value]) =>
            !["evaluator_sha256", "model_sha256", "cohort_sha256", "candidate_selection_policy", "posterior_policy_sha256", "evaluation_coupling"].includes(field) || !text(value))) errors.push(`${path}.report_identities.${arm} contains an invalid or empty identity`);
        }
      }
      if (!nonnegative(test.cost_minutes)) errors.push(`${path}.cost_minutes must be a finite nonnegative number`);
      if (test.differs !== undefined && (!Array.isArray(test.differs) || test.differs.some((field) => !["model", "evaluator", "settings"].includes(field)) || new Set(test.differs).size !== test.differs.length)) {
        errors.push(`${path}.differs must be an array of unique model, evaluator, or settings categories`);
      }
      if (test.signature !== undefined || test.guardrails !== undefined) validateCriteria(criteriaForTest(entry, test), dedicated, errors, `${path}.`, true);
      const completion = Object.values(criteriaForTest(entry, test)).some(criteria => Array.isArray(criteria)
        && criteria.some(criterion => typeof criterion?.metric === "string" && criterion.metric.startsWith("completion:")));
      if (completion) {
        if (!object(test.completion_laws) || !text(test.completion_laws.control) || !text(test.completion_laws.treatment)) {
          errors.push(`${path}.completion_laws must pin both diagnostic laws`);
        }
        if (!Number.isSafeInteger(test.cohort_document_count) || test.cohort_document_count < 1) {
          errors.push(`${path}.cohort_document_count must freeze the diagnostic cardinality`);
        }
        if (test.completion_matching !== undefined && (test.completion_matching !== "per_checkpoint"
          || (test.kind !== "train_probe" && ![test.control, test.treatment].some(action => action?.kind === "train_probe")))) {
          errors.push(`${path}.completion_matching must be per_checkpoint and needs a train_probe test or arm`);
        }
      } else if (test.completion_laws !== undefined || test.cohort_document_count !== undefined || test.completion_matching !== undefined) {
        errors.push(`${path} completion report settings require completion metrics`);
      }
      if (test.diagnostics !== undefined) {
        if (!completion || !Array.isArray(test.diagnostics) || !test.diagnostics.length) {
          errors.push(`${path}.diagnostics requires nonempty completion diagnostic metrics`);
        } else for (const metric of test.diagnostics) {
          try { if (parseMetric(metric).kind !== "completion") errors.push(`${path}.diagnostics requires completion metrics`); }
          catch (error) { errors.push(`${path}.diagnostics: ${error.message}`); }
        }
      }
      if (test.model_policy_fields !== undefined && (!strings(test.model_policy_fields)
        || test.model_policy_fields.some((field) => !["candidate_selection_policy", "posterior_policy_sha256"].includes(field))
        || new Set(test.model_policy_fields).size !== test.model_policy_fields.length
        || !Array.isArray(test.differs) || !test.differs.includes("model"))) {
        errors.push(`${path}.model_policy_fields requires differs: model and unique candidate_selection_policy or posterior_policy_sha256 fields`);
      }
      if (test.report_schema_compatibility !== undefined && (test.report_schema_compatibility !== "native-v3-v4"
        || !Array.isArray(test.differs) || !test.differs.includes("evaluator"))) {
        errors.push(`${path}.report_schema_compatibility must be native-v3-v4 with differs: evaluator`);
      }
      if (dedicated) {
        if (!text(test.command)) errors.push(`${path}.command must be a nonempty dedicated command`);
      } else {
        validateAction(test.control, `${path}.control`, errors);
        validateAction(test.treatment, `${path}.treatment`, errors);
        for (const arm of ["control", "treatment"]) {
          const reference = test[arm]?.model_from_test;
          if (reference !== undefined && (!Number.isSafeInteger(reference?.test) || reference.test >= index
            || !Array.isArray(test.requires_survival) || !test.requires_survival.includes(reference.test))) errors.push(`${path}.${arm}.model_from_test must name an explicitly required earlier test`);
        }
      }
    });
  }
  if (!object(entry.review)) errors.push("review must be an object");
  else {
    if (!["pending", "approved", "revise"].includes(entry.review.status)) errors.push("review.status must be pending, approved, or revise");
    if (typeof entry.review.notes !== "string") errors.push("review.notes must be a string");
  }
  if (entry.decision !== null && !object(entry.decision)) errors.push("decision must be null or an object");
  return errors;
}

function git(cwd, args) {
  return Bun.spawnSync(["git", "-C", cwd, ...args], { stdout: "pipe", stderr: "pipe" });
}

export async function validateEntryFile(path) {
  const absolute = resolve(path);
  const entry = await Bun.file(absolute).json();
  const errors = validateEntry(entry);
  const rootResult = git(dirname(absolute), ["rev-parse", "--show-toplevel"]);
  let root;
  let commit;
  if (rootResult.exitCode !== 0) errors.push("entry must be inside a git repository");
  else {
    root = rootResult.stdout.toString().trim();
    const file = relative(root, absolute);
    const log = git(root, ["log", "-1", "--format=%H", "--", file]);
    commit = log.stdout.toString().trim();
    if (log.exitCode !== 0 || !commit) errors.push("entry must be committed before use (no git history for this file)");
    const diff = git(root, ["diff", "--quiet", "HEAD", "--", file]);
    if (diff.exitCode !== 0) errors.push("entry differs from its committed HEAD version; pre-registered criteria cannot be edited");
  }
  if (errors.length) throw new Error(errors.join("\n"));
  return { entry, commit, root };
}

if (import.meta.main) {
  try {
    if (Bun.argv.length !== 3) throw new Error("Usage: bun experiments/tools/validate-entry.mjs ENTRY.json");
    const { entry, commit } = await validateEntryFile(Bun.argv[2]);
    console.log(JSON.stringify({ id: entry.id, valid: true, commit }));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
