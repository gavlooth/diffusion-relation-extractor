#!/usr/bin/env bun
// H125 readers:
//   bun experiments/tools/h125/read.mjs tier2 OUT H123_TIER2_JSON H124_TIER2_JSON
//   bun experiments/tools/h125/read.mjs tier3 OUT H120_METRICS_JSONL
//   bun experiments/tools/h125/read.mjs report RUN_DIR 9298 OUT
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const ENTRY = 'H125-source-ordered-prefix-training-and-nonnegative-soft-evidence';
const BOOTSTRAP = { samples: 2000, seed: 20261121 };
const QUICK_DOCS = [16, 4, 17, 18];
const FP32_TOL = 1e-4;
const EXPECTED_POLICIES = {
  reverse_policy: 'slot_born_count_law_openings_local_empty_joint_draw_held_row_remask_delta_threshold_v1',
  completion_policy: 'slot_born_source_ordered_prefix_diffusion_v3',
  report_policy: 'slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_source_order_cost_matched_beside_v3',
};

const readJSON = p => JSON.parse(readFileSync(p, 'utf8'));
const readJSONL = p => readFileSync(p, 'utf8').trim().split('\n').filter(Boolean).map(l => JSON.parse(l));
const sum = xs => xs.reduce((a, b) => a + b, 0);
const mean = xs => xs.length ? sum(xs) / xs.length : null;
const perFact = (logSum, facts) => facts === 0 ? null : logSum === null ? Infinity : -logSum / facts;
const symRel = (a, b) => (a === 0 && b === 0) ? 0 : Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b));

function bootstrap(n, statistic) {
  if (n <= 0) return { low: null, high: null, samples: 0 };
  let state = BigInt(BOOTSTRAP.seed);
  const next = () => {
    state = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
    z ^= z >> 31n;
    return Number(z % BigInt(n));
  };
  const values = [];
  for (let i = 0; i < BOOTSTRAP.samples; i++) {
    const v = statistic(Array.from({ length: n }, next));
    if (v !== null && Number.isFinite(v)) values.push(v);
  }
  values.sort((a, b) => a - b);
  const at = q => values.length ? values[Math.min(values.length - 1, Math.floor(q * values.length))] : null;
  return { low: at(0.025), high: at(0.975), samples: values.length };
}

function sparseCosine(a, b) {
  const mapA = new Map(a);
  let dot = 0, normA = 0, normB = 0;
  for (const [, v] of a) normA += v * v;
  for (const [k, v] of b) {
    normB += v * v;
    const va = mapA.get(k);
    if (va !== undefined) dot += va * v;
  }
  const denom = Math.sqrt(normA * normB);
  return denom > 0 ? dot / denom : null;
}

function hiddenSlotRelationCosine(terminalLines) {
  const byTraj = new Map();
  for (const line of terminalLines) {
    if (!line.hidden?.[0]) continue;
    const vec = line.unit?.above_1pct;
    if (!Array.isArray(vec) || vec.length === 0) continue;
    const key = `${line.row ?? 0}/${line.trajectory ?? 0}`;
    if (!byTraj.has(key)) byTraj.set(key, []);
    byTraj.get(key).push(vec);
  }
  const trajMeans = [];
  for (const vecs of byTraj.values()) {
    if (vecs.length < 2) continue;
    let total = 0, pairs = 0;
    for (let i = 0; i < vecs.length; i++) {
      for (let j = i + 1; j < vecs.length; j++) {
        const c = sparseCosine(vecs[i], vecs[j]);
        if (c !== null) { total += c; pairs += 1; }
      }
    }
    if (pairs > 0) trajMeans.push(total / pairs);
  }
  return trajMeans.length ? mean(trajMeans) : null;
}

function parseValidationLog(path) {
  const lines = readFileSync(path, 'utf8').split('\n');
  const costLine = lines.find(row => row.startsWith('NATIVE54_DOCUMENT_COST '));
  if (!costLine) return null;
  const top = JSON.parse(costLine.slice('NATIVE54_DOCUMENT_COST '.length));
  const terminal = [];
  const reveals = [];
  for (const row of lines) {
    if (!row.startsWith('{')) continue;
    if (row.includes('"kind":"terminal_slot"')) terminal.push(JSON.parse(row));
    else if (row.includes('"kind":"reveal_call"')) reveals.push(JSON.parse(row));
  }
  return { top, terminal, reveals, path };
}

function loadRecordMentions(preparedRoot, cohortRecord, cache) {
  const path = join(preparedRoot, cohortRecord.source, cohortRecord.language, 'validation.jsonl');
  if (!cache.has(path)) cache.set(path, readFileSync(path, 'utf8').split('\n'));
  const needle = JSON.stringify(cohortRecord.id);
  const uniqueLines = [...new Set(cache.get(path).filter(line => line.includes(needle)))];
  const found = uniqueLines.map(line => JSON.parse(line)).filter(row => row.id === cohortRecord.id);
  if (found.length !== 1) throw new Error(`${path} holds ${found.length} distinct records with id ${cohortRecord.id}`);
  return found[0].entities.map(entity => entity.mentions.map(span => `${span.start}-${span.end}`));
}

function summarizeDocLog(log, docIndex, noRelationIdx, preparedRoot, recordCache) {
  const m = log.top.measurements.find(item => item.index === docIndex);
  if (!m) throw new Error(`missing measurement for document ${docIndex} in ${log.path}`);
  const gold = m.gold_likelihood;
  const firstStep = m.steps[0];
  const lastStep = m.steps[m.steps.length - 1];
  const firstCall = gold.calls[0];
  const lastCall = gold.calls[gold.calls.length - 1];
  const targets = firstCall?.targets ?? [];
  const triples = targets.map(t => t.entity_triple);
  const mentions = loadRecordMentions(preparedRoot, log.top.cohort.records[docIndex], recordCache);
  const slots = new Map(log.terminal.map(line => [`${line.row}/${line.trajectory}/${line.slot}`, line.draw]));
  const draws = [...slots.values()]
    .filter(draw => draw.relation !== noRelationIdx)
    .map(draw => ({ relation: draw.relation, subject: draw.subject.join('-'), object: draw.object.join('-') }));
  const complete = triples.filter(([s, o, l]) =>
    draws.some(d => d.relation === l && mentions[s].includes(d.subject) && mentions[o].includes(d.object))
  ).length;
  const distinctTuples = new Set(draws.map(d => `${d.relation}|${d.subject}|${d.object}`)).size;
  const evictedFields = sum(log.reveals.map(r => (r.evicted ?? []).length));
  const selectedFields = sum(log.reveals.map(r => (r.selected ?? []).length));
  const returnedChanged = sum(log.reveals.map(r => r.returned_changed ?? 0));
  const returnedSame = sum(log.reveals.map(r => r.returned_same ?? 0));
  const cos = hiddenSlotRelationCosine(log.terminal);
  const callSummary = (s, c) => ({
    call: c.call,
    slots: s.slots,
    drawn_facts: s.drawn_facts,
    right: s.counts[0],
    wrong: s.counts[1],
    missed: s.counts[2],
    fixed_nll: perFact(c.fixed_log_p_sum, c.fixed_assigned),
    fixed_assigned: c.fixed_assigned,
    rematched_nll: perFact(c.rematched_log_p_sum, c.rematched_assigned),
    rematched_assigned: c.rematched_assigned,
    cost_matched_nll: c.cost_matched_assigned === undefined
      ? perFact(c.rematched_log_p_sum, c.rematched_assigned)
      : perFact(c.cost_matched_log_p_sum, c.cost_matched_assigned),
    cost_matched_assigned: c.cost_matched_assigned === undefined ? c.rematched_assigned : c.cost_matched_assigned,
  });
  return {
    index: docIndex,
    id: m.id,
    labelled_facts: gold.labelled_facts,
    calls: m.calls,
    seconds: m.seconds_including_gold_diagnostics,
    evicted_fields: evictedFields,
    selected_fields: selectedFields,
    returned_changed: returnedChanged,
    returned_same: returnedSame,
    terminal_draws: draws.length,
    distinct_terminal_tuples: distinctTuples,
    terminal_complete_labelled_facts: complete,
    hidden_slot_relation_cosine: cos,
    first: callSummary(firstStep, firstCall),
    last: callSummary(lastStep, lastCall),
  };
}

function runTier2(outDir, h123Tier2Path, h124Tier2Path) {
  const out = resolve(outDir);
  const meta = readJSON(join(out, 'meta.json'));
  const h123 = readJSON(resolve(h123Tier2Path));
  const h124 = readJSON(resolve(h124Tier2Path));
  const h123ReturnedChanged = h123.treatment.aggregate.returned_changed;
  const h124Wrong = h124.treatment.aggregate.last_call_wrong_facts;
  const cfg = readJSON(join(out, 'converted-9298', 'config.json'));
  const noRelationIdx = cfg.ontology.labels.indexOf(cfg.ontology.no_relation);
  const options = readJSON(meta.options_path);
  const cache = new Map();
  const readArm = dir => QUICK_DOCS.map(idx => {
    const log = parseValidationLog(join(out, dir, `doc-${idx}.log`));
    if (!log) throw new Error(`missing NATIVE54_DOCUMENT_COST in ${dir}/doc-${idx}.log`);
    return summarizeDocLog(log, idx, noRelationIdx, options.prepared_root, cache);
  });
  const control = readArm('control');
  const treatment = readArm('treatment');
  const agg = docs => {
    const cosines = docs.map(d => d.hidden_slot_relation_cosine).filter(v => v !== null);
    return {
      documents: docs.length,
      calls: sum(docs.map(d => d.calls)),
      seconds: sum(docs.map(d => d.seconds)),
      evicted_fields: sum(docs.map(d => d.evicted_fields)),
      selected_fields: sum(docs.map(d => d.selected_fields)),
      returned_changed: sum(docs.map(d => d.returned_changed)),
      returned_same: sum(docs.map(d => d.returned_same)),
      first_call_right_facts: sum(docs.map(d => d.first.right)),
      first_call_wrong_facts: sum(docs.map(d => d.first.wrong)),
      first_call_missed_facts: sum(docs.map(d => d.first.missed)),
      last_call_right_facts: sum(docs.map(d => d.last.right)),
      last_call_wrong_facts: sum(docs.map(d => d.last.wrong)),
      last_call_missed_facts: sum(docs.map(d => d.last.missed)),
      first_cost_matched_nll_mean: mean(docs.map(d => d.first.cost_matched_nll).filter(Number.isFinite)),
      last_cost_matched_nll_mean: mean(docs.map(d => d.last.cost_matched_nll).filter(Number.isFinite)),
      first_rematched_nll_mean: mean(docs.map(d => d.first.rematched_nll).filter(Number.isFinite)),
      last_rematched_nll_mean: mean(docs.map(d => d.last.rematched_nll).filter(Number.isFinite)),
      terminal_draws: sum(docs.map(d => d.terminal_draws)),
      distinct_terminal_tuples: sum(docs.map(d => d.distinct_terminal_tuples)),
      terminal_complete_labelled_facts: sum(docs.map(d => d.terminal_complete_labelled_facts)),
      hidden_slot_relation_cosine: mean(cosines),
      hidden_slot_relation_cosine_excluded_docs: docs.length - cosines.length,
    };
  };
  const c = agg(control);
  const t = agg(treatment);
  const diff = {
    last_call_judged_wrong_facts_4doc_h125_minus_h124: t.last_call_wrong_facts - h124Wrong,
    returned_changed_4doc_h125_minus_h123: t.returned_changed - h123ReturnedChanged,
    returned_changed_4doc_h125_minus_9298: t.returned_changed - c.returned_changed,
    evicted_fields_4doc_h125_minus_9298: t.evicted_fields - c.evicted_fields,
    last_call_right_facts_4doc_h125_minus_9298: t.last_call_right_facts - c.last_call_right_facts,
    last_call_judged_wrong_facts_4doc_h125_minus_9298: t.last_call_wrong_facts - c.last_call_wrong_facts,
    terminal_complete_labelled_facts_4doc_h125_minus_9298: t.terminal_complete_labelled_facts - c.terminal_complete_labelled_facts,
    distinct_terminal_tuples_4doc_h125_minus_9298: t.distinct_terminal_tuples - c.distinct_terminal_tuples,
    seconds_h125_minus_9298: t.seconds - c.seconds,
  };
  const pass = diff.last_call_judged_wrong_facts_4doc_h125_minus_h124 < 0
    && diff.returned_changed_4doc_h125_minus_h123 > 0
    && diff.last_call_right_facts_4doc_h125_minus_9298 >= 0
    && diff.terminal_complete_labelled_facts_4doc_h125_minus_9298 >= 0
    && diff.last_call_judged_wrong_facts_4doc_h125_minus_9298 <= 0;
  const result = {
    entry: ENTRY,
    tier: 2,
    verdict: pass ? 'SURVIVES' : 'KILLED',
    meta,
    h123_reference_returned_changed: h123ReturnedChanged,
    h124_reference_wrong_facts: h124Wrong,
    control: { aggregate: c, documents: control },
    treatment: { aggregate: t, documents: treatment },
    comparisons: diff,
  };
  writeFileSync(join(out, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result, null, 2));
}

function runTier3(outDir, h120MetricsPath) {
  const out = resolve(outDir);
  const meta = readJSON(join(out, 'meta.json'));
  const conversion = readJSON(join(out, 'conversion.json'));
  const manifest = readJSON(join(out, 'converted-manifest.json'));
  const resume = readJSON(join(out, 'probe-run', 'latest', 'resume.json'));
  const h125Metrics = readJSONL(join(out, 'probe-run', 'metrics.jsonl')).filter(r => r.kind === 'step');
  const h120Metrics = readJSONL(resolve(h120MetricsPath)).filter(r => r.kind === 'step');
  const findStep = (rows, step) => {
    const matches = rows.filter(r => r.step === step);
    return matches.length === 1 ? matches[0] : null;
  };
  const expectedSteps = [9299, 9300, 9301];
  const updates = expectedSteps.map(step => {
    const row = findStep(h125Metrics, step);
    const h120Row = findStep(h120Metrics, step);
    const dp = row?.denoising?.denoising_pass ?? null;
    const h120Dp = h120Row?.denoising?.denoising_pass ?? null;
    const se = dp?.soft_evidence_strength ?? null;
    const contentNll = (dp && Number.isFinite(dp.unit_remainder_nll) && Number.isFinite(dp.forward_hidden_nll))
      ? dp.unit_remainder_nll + dp.forward_hidden_nll : null;
    const h120ContentNll = (h120Dp && Number.isFinite(h120Dp.unit_remainder_nll) && Number.isFinite(h120Dp.forward_hidden_nll))
      ? h120Dp.unit_remainder_nll + h120Dp.forward_hidden_nll : null;
    const finite = Boolean(row && Number.isFinite(row.loss) && Number.isFinite(row.gradient_norm)
      && contentNll !== null && Number.isFinite(dp.count_nll)
      && se && Number.isFinite(se.relation) && Number.isFinite(se.endpoint) && se.relation > 0 && se.endpoint > 0);
    return {
      step,
      present: Boolean(row),
      finite,
      loss: row?.loss ?? null,
      h120_loss: h120Row?.loss ?? null,
      gradient_norm: row?.gradient_norm ?? null,
      h120_gradient_norm: h120Row?.gradient_norm ?? null,
      seconds: row?.seconds ?? null,
      memory: row?.memory ?? null,
      cuda_memory: row?.cuda_memory ?? null,
      soft_evidence_strength: se,
      content_nll: contentNll,
      h120_content_nll: h120ContentNll,
      unit_remainder_nll: dp?.unit_remainder_nll ?? null,
      h120_unit_remainder_nll: h120Dp?.unit_remainder_nll ?? null,
      count_nll: dp?.count_nll ?? null,
      h120_count_nll: h120Dp?.count_nll ?? null,
      forward_hidden_nll: dp?.forward_hidden_nll ?? null,
      h120_forward_hidden_nll: h120Dp?.forward_hidden_nll ?? null,
    };
  });
  const firstH125 = findStep(h125Metrics, 9299)?.denoising?.denoising_pass ?? null;
  const firstH120 = findStep(h120Metrics, 9299)?.denoising?.denoising_pass ?? null;
  const invariantKeys = ['documents', 'labelled_facts', 'own_documents', 'noise_time'];
  const diagnosticKeys = ['pre_birth_slots', 'openings', 'assigned_facts', 'empty_targets', 'repeat_excluded_slots', 'target_variables'];
  const compareKeys = keys => keys.map(k => ({
    field: k,
    h120: firstH120?.[k] ?? null,
    h125: firstH125?.[k] ?? null,
    equal: firstH120?.[k] !== undefined && firstH120?.[k] === firstH125?.[k],
  }));
  const invariantParity = compareKeys(invariantKeys);
  const diagnosticDiffs = compareKeys(diagnosticKeys);
  const countRel = (firstH120 && firstH125) ? symRel(firstH120.count_nll, firstH125.count_nll) : null;
  const fwdRel = (firstH120 && firstH125) ? symRel(firstH120.forward_hidden_nll, firstH125.forward_hidden_nll) : null;
  const unitRel = (firstH120 && firstH125) ? symRel(firstH120.unit_remainder_nll, firstH125.unit_remainder_nll) : null;
  const contentH125 = (firstH125) ? firstH125.unit_remainder_nll + firstH125.forward_hidden_nll : null;
  const contentH120 = (firstH120) ? firstH120.unit_remainder_nll + firstH120.forward_hidden_nll : null;
  const contentRel = (contentH120 !== null && contentH125 !== null) ? symRel(contentH120, contentH125) : null;
  const sigMargin = contentRel !== null ? contentRel - FP32_TOL : null;

  const policiesMatch = Object.entries(EXPECTED_POLICIES).every(([k, v]) => manifest.ablation_switches?.[k] === v);
  const manifestMatch = conversion.report?.source_manifest_sha256 === meta.source_manifest_sha256;
  const skippedBefore = meta.source_skipped_batches ?? 0;
  const skippedAfter = (resume.skipped_batches ?? []).length;
  const newSkips = skippedAfter - skippedBefore;
  const finiteUpdates = updates.filter(u => u.finite).length;
  const invariantsAllEqual = invariantParity.every(p => p.equal);
  const guardrailIssues = (meta.trainer_exit === 0 ? 0 : 1) + (3 - finiteUpdates) + newSkips
    + (policiesMatch ? 0 : 1) + (manifestMatch ? 0 : 1) + (invariantsAllEqual ? 0 : 1);
  const pass = guardrailIssues === 0 && sigMargin !== null && sigMargin > 0;
  const result = {
    entry: ENTRY,
    tier: 3,
    verdict: pass ? 'SURVIVES' : 'KILLED',
    meta,
    policies_match: policiesMatch,
    conversion_source_manifest_match: manifestMatch,
    finite_updates_completed: finiteUpdates,
    new_skipped_batches: newSkips,
    failed_or_missing_updates_or_skips_or_conversion_mismatch: guardrailIssues,
    step_9299_parity: {
      invariants_all_equal: invariantsAllEqual,
      invariants: invariantParity,
      diagnostics: diagnosticDiffs,
      count_nll_relative_diff: countRel,
      forward_hidden_nll_relative_diff: fwdRel,
      unit_remainder_nll_relative_diff: unitRel,
      content_nll_h120: contentH120,
      content_nll_h125: contentH125,
      content_nll_relative_diff_vs_h120: contentRel,
      fp32_tolerance: FP32_TOL,
      first_update_content_nll_relative_diff_vs_h120_minus_fp32_tol: sigMargin,
    },
    updates,
  };
  writeFileSync(join(out, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result, null, 2));
}

function runReport(runDirArg, conversionStepStr, outDirArg) {
  const runDir = resolve(runDirArg);
  const conversionStep = Number(conversionStepStr);
  const out = resolve(outDirArg);
  mkdirSync(out, { recursive: true });
  const settings = readJSON(join(runDir, 'run.json'));
  const options = readJSON(settings.options);
  const requested = settings.validation.documents;
  const cache = new Map();
  const readWindow = (valRoot, steps, configPath) => {
    const cfg = readJSON(configPath);
    const noRel = cfg.ontology.labels.indexOf(cfg.ontology.no_relation);
    return steps.map(step => {
      const dir = join(valRoot, String(step));
      if (!existsSync(dir)) return { step, complete: false, documents: [] };
      const files = readdirSync(dir).filter(f => /^slot-\d+\.log$/.test(f))
        .sort((a, b) => Number(a.slice(5, -4)) - Number(b.slice(5, -4)));
      const byDoc = new Map();
      for (const f of files) {
        const log = parseValidationLog(join(dir, f));
        for (const m of log?.top.measurements ?? []) {
          if (!byDoc.has(m.index)) byDoc.set(m.index, summarizeDocLog(log, m.index, noRel, options.prepared_root, cache));
        }
      }
      const docs = requested.map(idx => byDoc.get(idx)).filter(Boolean);
      return { step, complete: docs.length === requested.length, documents: docs };
    });
  };
  const preSteps = [8958, 9006, 9054, 9102, 9150, 9198, 9246, 9294];
  const afterSteps = [9342, 9390, 9438, 9486, 9534, 9582, 9630, 9678];
  const h120ValRoot = join(runDir, 'h120-killed-9298-10314', 'validation');
  const activeValRoot = join(runDir, 'validation');
  const cfgPath = join(runDir, 'run', 'latest', 'config.json');
  const pre = readWindow(activeValRoot, preSteps, cfgPath);
  const h120 = readWindow(h120ValRoot, afterSteps, cfgPath);
  const after = readWindow(activeValRoot, afterSteps, cfgPath);
  if (!pre.every(v => v.complete) || !h120.every(v => v.complete) || !after.every(v => v.complete)) {
    const incomplete = { entry: ENTRY, conversion_step: conversionStep, verdict: 'NOT_MEASURED',
      pre_complete: pre.filter(v => v.complete).length,
      h120_complete: h120.filter(v => v.complete).length,
      after_complete: after.filter(v => v.complete).length };
    writeFileSync(join(out, 'report.json'), JSON.stringify(incomplete, null, 2) + '\n');
    console.log(JSON.stringify(incomplete, null, 2));
    return;
  }
  const perDocMean = (win, fn) => requested.map((_, i) => mean(win.map(v => fn(v.documents[i])).filter(x => x !== null)));
  const pairedSum = (aWin, bWin, fn) => {
    const a = perDocMean(aWin, fn), b = perDocMean(bWin, fn);
    const stat = draw => sum(draw.map(i => a[i] - b[i]));
    return { estimate: stat(requested.map((_, i) => i)), interval: bootstrap(requested.length, stat) };
  };
  const pairedCosine = (aWin, bWin) => {
    const a = perDocMean(aWin, d => d.hidden_slot_relation_cosine);
    const b = perDocMean(bWin, d => d.hidden_slot_relation_cosine);
    const qual = requested.map((_, i) => i).filter(i => a[i] !== null && b[i] !== null);
    if (qual.length === 0) return { qualifying_docs: 0, excluded_docs: requested.length, estimate: null, interval: { low: null, high: null, samples: 0 } };
    const stat = draw => mean(draw.map(idx => a[qual[idx]] - b[qual[idx]]));
    return { qualifying_docs: qual.length, excluded_docs: requested.length - qual.length,
      estimate: stat(qual.map((_, i) => i)), interval: bootstrap(qual.length, stat) };
  };
  const cos = pairedCosine(after, h120);
  const sig = {
    labelled_facts_complete_among_terminal_draws_after_minus_h120: pairedSum(after, h120, d => d.terminal_complete_labelled_facts),
    distinct_terminal_tuples_after_minus_h120: pairedSum(after, h120, d => d.distinct_terminal_tuples),
    hidden_slot_relation_cosine_after_minus_h120: cos,
  };
  const guard = {
    last_call_right_facts_after_minus_pre_h120: pairedSum(after, pre, d => d.last.right),
    last_call_judged_wrong_facts_after_minus_pre_h120: pairedSum(after, pre, d => d.last.wrong),
    labelled_facts_complete_among_terminal_draws_after_minus_pre_h120: pairedSum(after, pre, d => d.terminal_complete_labelled_facts),
    distinct_terminal_tuples_after_minus_pre_h120: pairedSum(after, pre, d => d.distinct_terminal_tuples),
  };
  if (cos.qualifying_docs === 0) {
    const report = { entry: ENTRY, conversion_step: conversionStep, verdict: 'NOT_MEASURED', reason: '0 qualifying documents for hidden_slot_relation_cosine', signature: sig, guardrails: guard };
    writeFileSync(join(out, 'report.json'), JSON.stringify(report, null, 2) + '\n');
    console.log(JSON.stringify(report, null, 2));
    return;
  }
  const sigOk = sig.labelled_facts_complete_among_terminal_draws_after_minus_h120.interval.low > 0
    && sig.distinct_terminal_tuples_after_minus_h120.interval.low > 0
    && sig.hidden_slot_relation_cosine_after_minus_h120.interval.high < 0;
  const guardOk = guard.last_call_right_facts_after_minus_pre_h120.interval.high >= 0
    && guard.last_call_judged_wrong_facts_after_minus_pre_h120.interval.low <= 0
    && guard.labelled_facts_complete_among_terminal_draws_after_minus_pre_h120.interval.high >= 0
    && guard.distinct_terminal_tuples_after_minus_pre_h120.interval.high >= 0;
  const report = { entry: ENTRY, conversion_step: conversionStep, verdict: sigOk && guardOk ? 'SURVIVES' : 'KILLED', signature: sig, guardrails: guard };
  writeFileSync(join(out, 'report.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report, null, 2));
}

const [action, ...args] = process.argv.slice(2);
if (action === 'tier2' && args.length >= 3) runTier2(args[0], args[1], args[2]);
else if (action === 'tier3' && args.length >= 2) runTier3(args[0], args[1]);
else if (action === 'report' && args.length >= 3) runReport(args[0], args[1], args[2]);
else throw new Error('usage: read.mjs tier2 OUT H123_TIER2_JSON H124_TIER2_JSON | tier3 OUT H120_METRICS_JSONL | report RUN_DIR CONVERSION_STEP OUT');
