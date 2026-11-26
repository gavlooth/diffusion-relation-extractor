#!/usr/bin/env bun
// H098 tier 3 (from H084's report.mjs): extract the registered fields from the eval_modes report (mode key proposed_entities) into one JSON
// summary and a compact table. Descriptive: no quality threshold decides anything. COST_TOO_HIGH when the
// run script's kill rule stopped the run (rule.sh); NOT_MEASURED when a run check fails.
// Usage: bun experiments/tools/h098/report.mjs ENTRY OUT_DIR   (OUT_DIR/{report.json,run.json,projection.json})
export const COST_STOPS = ['first_batch_over_1500_s', 'projection_over_120_min'];
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';

export const MODEL_SHA256 = 'ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381', STEP = 8094;
const BOOTSTRAP = 2000;
const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
function rngFrom(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// Document bootstrap of the mean; 95% percentile interval.
function interval(values) {
  if (!values.length) return { point: null, ci95: null, n: 0 };
  const rng = rngFrom(20261125), means = new Float64Array(BOOTSTRAP);
  for (let b = 0; b < BOOTSTRAP; b++) { let s = 0; for (let i = 0; i < values.length; i++) s += values[(rng() * values.length) | 0]; means[b] = s / values.length; }
  means.sort();
  return { point: mean(values), ci95: [means[Math.floor(0.025 * (BOOTSTRAP - 1))], means[Math.ceil(0.975 * (BOOTSTRAP - 1))]], n: values.length };
}
const spread = xs => xs.length ? { min: Math.min(...xs), median: [...xs].sort((a, b) => a - b)[Math.floor((xs.length - 1) / 2)], mean: mean(xs), max: Math.max(...xs) } : null;
const METRICS = ['judged_only_precision', 'recall', 'f1', 'fixed_target_gold_log_p', 'rematched_gold_log_p', 'trusted_exact_count_accuracy', 'trusted_mean_absolute_count_error'];

function side(row) {
  if (!row) return null;
  return { counts: row.counts?.counts ?? null, distinct_predicted: row.counts?.distinct_predicted_entity_facts ?? null,
    reference_targets: row.counts?.reference_targets ?? null,
    ...Object.fromEntries(METRICS.flatMap(m => [[m, row[m] ?? null], [`${m}_ci95`, row[`${m}_ci95`] ?? null]])) };
}
function pair(p, [a, b]) {
  if (!p) return null;
  return { [a]: side(p[a]), [b]: side(p[b]),
    differences: Object.fromEntries(METRICS.map(m => [m, p.differences?.[m] ? { last_minus_first: p.differences[m].last_minus_first, ci95: p.differences[m].ci95 } : null])) };
}
// Readout size against the trusted count, per trusted document, at the first and the last call: the
// expected-F1 readout's distinct linked facts, which pick their own size (R1: "readout size bias").
function counts(documents, pick) {
  const rows = documents.filter(d => d.diffusion?.trusted_count != null && d.diffusion.steps?.length)
    .map(d => pick(d.diffusion.steps).distinct_predicted_entity_facts - d.diffusion.trusted_count);
  return { trusted_documents: rows.length, exact_share: rows.length ? rows.filter(e => e === 0).length / rows.length : null,
    mean_absolute_error: mean(rows.map(Math.abs)), signed_bias: interval(rows) };
}
// R1: the count law's own estimate at trajectory zero's last call (documents[i].refinement.steps[].pressure):
// n_hat, and n_hat + expected_missing, each against the trusted count.
function countLaw(documents) {
  const rows = documents.filter(d => d.diffusion?.trusted_count != null).flatMap(d => {
    const traces = (d.refinement?.steps ?? []).flatMap(s => (s.pressure ?? []).filter(t => t.trajectory === 0).map(t => ({ step: s.step, ...t })));
    if (!traces.length) return [];
    const last = traces.reduce((a, b) => (b.step >= a.step ? b : a));
    return [{ trusted: d.diffusion.trusted_count, n_hat: last.n_hat, total: last.n_hat + last.expected_missing, call: last.step }];
  });
  const of = errors => ({ exact_share: errors.length ? errors.filter(e => e === 0).length / errors.length : null,
    mean_absolute_error: mean(errors.map(Math.abs)), signed_bias: interval(errors) });
  return { trusted_documents: rows.length, n_hat: of(rows.map(r => r.n_hat - r.trusted)),
    n_hat_plus_expected_missing: { mean_absolute_error: mean(rows.map(r => Math.abs(r.total - r.trusted))), signed_bias: interval(rows.map(r => r.total - r.trusted)) },
    rows };
}
const reading = ci => !ci ? 'not measured' : ci[0] > 0 ? 'up' : ci[1] < 0 ? 'down' : 'flat';

export function summarize({ report, run, projection }) {
  if (COST_STOPS.includes(run?.stopped)) {
    return { status: 'COST_TOO_HIGH', reason: run.stopped, projection: projection ?? null, exit: run.exit, seconds: run.seconds,
      consequence: 're-register on a smaller cohort or setting' };
  }
  const mode = report?.modes?.proposed_entities;
  const documents = mode?.documents ?? [];
  const n = report?.cohort?.record_rows ?? documents.length;
  const withoutReadout = documents.filter(d => d.diffusion?.missed_without_readout != null).length;
  const checks = {
    loads_final_a_checkpoint: report?.manifest?.optimizer_steps === STEP && report?.model_sha256 === MODEL_SHA256,
    run_completed: run?.exit === 0 && !run?.stopped && !!mode,
    no_batch_failed: !!mode && (mode.failures ?? []).length === 0 && (mode.documents_skipped ?? 0) === 0,
    at_most_a_tenth_without_readout: !!mode && withoutReadout * 10 <= n,
  };
  const passed = Object.values(checks).every(Boolean);
  const terminations = {};
  for (const d of documents) { const t = d.diffusion?.termination ?? 'none'; terminations[t] = (terminations[t] ?? 0) + 1; }
  const last = steps => steps[steps.length - 1];
  const diffusion = mode?.overall?.diffusion ?? {};
  const first_last = pair(diffusion.paired_first_last, ['first', 'terminal']);
  const growthFree = documents.filter(d => d.diffusion?.settled_steps?.length).length;
  // R3: the refinement reading needs the growth-free pair on at least half of the cohort.
  const refinementMeasured = growthFree * 2 >= n;
  const settled = pair(diffusion.paired_settled_terminal, ['settled', 'terminal']);
  // R2 (H098): the readout at the best answer expected-correct pass beside the terminal one, and per document
  // the termination, the curve and the best and terminal judged counts; capacity and call-cap endings 'answer kept rising'.
  const best_terminal = pair(diffusion.paired_best_terminal, ['best', 'terminal']);
  const futility = diffusion.futility ?? null;
  const count = { first: counts(documents, s => s[0]), last: counts(documents, last) };
  const law = countLaw(documents);
  const above = ci => (ci ? ci[0] > 0 : null);
  return {
    status: passed ? 'MEASURED' : 'NOT_MEASURED', run_checks: { passed, checks }, stopped: run?.stopped ?? null, projection: projection ?? null,
    exit: run?.exit ?? null, seconds: run?.seconds ?? null, documents: n, documents_evaluated: documents.length,
    peak_cuda_committed_bytes: report?.memory?.cuda_allocator?.peak_committed_bytes ?? null,
    peak_cuda_reserved_bytes: report?.memory?.cuda_allocator?.peak_reserved_bytes ?? null,
    documents_without_readout: withoutReadout, trusted_documents: documents.filter(d => d.diffusion?.trusted_count != null).length,
    first_last, settled_terminal: settled, best_terminal, futility, growth_free_documents: growthFree, count, count_law: law, terminations,
    calls_per_document: spread(documents.map(d => d.diffusion?.calls ?? 0)),
    slots_at_end: spread(documents.filter(d => d.diffusion?.steps?.length).map(d => last(d.diffusion.steps).slots)),
    emitted_slots_at_end: spread(documents.filter(d => d.diffusion?.steps?.length).map(d => last(d.diffusion.steps).emitted_slots)),
    pooled_facts_at_end: spread(documents.filter(d => d.diffusion?.steps?.length).map(d => last(d.diffusion.steps).pooled_facts)),
    readings: {
      count_law_stops_by_itself: documents.length ? (terminations.natural_stop ?? 0) * 2 > documents.length : null,
      decoding_stops_by_itself: documents.length ? ((terminations.natural_stop ?? 0) + (terminations.futility_stop ?? 0)) * 2 > documents.length : null,
      overshoot_n_hat: above(law.n_hat.signed_bias.ci95),
      overshoot_n_hat_plus_expected_missing: above(law.n_hat_plus_expected_missing.signed_bias.ci95),
      readout_size_bias: reading(count.last.signed_bias.ci95),
      refinement_f1: refinementMeasured ? reading(settled?.differences?.f1?.ci95) : 'not measured',
      refinement_fixed_gold_log_p: refinementMeasured ? reading(settled?.differences?.fixed_target_gold_log_p?.ci95) : 'not measured',
    },
  };
}

const fmt = v => v == null ? '-' : typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : Array.isArray(v) ? `[${v.map(fmt).join(', ')}]` : String(v);
export function table(s) {
  const out = [`status ${s.status}; documents ${s.documents_evaluated}/${s.documents}; trusted ${s.trusted_documents}; without readout ${s.documents_without_readout}; peak CUDA committed ${fmt(s.peak_cuda_committed_bytes)} bytes; projection ${JSON.stringify(s.projection)}`];
  for (const [name, p, [a, b]] of [['first vs last', s.first_last, ['first', 'terminal']], ['growth-free vs last', s.settled_terminal, ['settled', 'terminal']], ['best pass vs last', s.best_terminal, ['best', 'terminal']]]) {
    out.push(`| ${name} | ${a} | ${b} | last minus ${a} [95%] |`, '|---|---|---|---|');
    if (!p) { out.push('| not available | | | |'); continue; }
    out.push(`| right/wrong/missed | ${fmt(p[a]?.counts)} | ${fmt(p[b]?.counts)} | |`);
    for (const m of METRICS) out.push(`| ${m} | ${fmt(p[a]?.[m])} ${fmt(p[a]?.[`${m}_ci95`])} | ${fmt(p[b]?.[m])} ${fmt(p[b]?.[`${m}_ci95`])} | ${fmt(p.differences[m]?.last_minus_first)} ${fmt(p.differences[m]?.ci95)} |`);
  }
  for (const k of ['first', 'last']) {
    const c = s.count[k];
    out.push(`readout size (${k} call): ${c.trusted_documents} trusted documents, exact ${fmt(c.exact_share)}, MAE ${fmt(c.mean_absolute_error)}, signed bias ${fmt(c.signed_bias.point)} ${fmt(c.signed_bias.ci95)}`);
  }
  const l = s.count_law;
  out.push(`count law n_hat (trajectory 0, last call): ${l.trusted_documents} trusted documents, exact ${fmt(l.n_hat.exact_share)}, MAE ${fmt(l.n_hat.mean_absolute_error)}, signed bias ${fmt(l.n_hat.signed_bias.point)} ${fmt(l.n_hat.signed_bias.ci95)}`);
  out.push(`count law n_hat + expected missing: MAE ${fmt(l.n_hat_plus_expected_missing.mean_absolute_error)}, signed bias ${fmt(l.n_hat_plus_expected_missing.signed_bias.point)} ${fmt(l.n_hat_plus_expected_missing.signed_bias.ci95)}`);
  out.push(`growth-free pair covers ${s.growth_free_documents} of ${s.documents} documents`);
  out.push(`terminations ${JSON.stringify(s.terminations)}; calls ${JSON.stringify(s.calls_per_document)}; slots at end ${JSON.stringify(s.slots_at_end)}; emitted ${JSON.stringify(s.emitted_slots_at_end)}`);
  if (s.futility) {
    out.push('| document | termination | calls | best decision step (answer expected) | best readout step: right/wrong/missed | terminal step: right/wrong/missed | answer expected curve |', '|---|---|---|---|---|---|---|');
    for (const r of s.futility.documents) out.push(`| ${r.id} | ${r.termination} | ${r.calls} | ${fmt(r.best_decision_step)} (${fmt(r.best_answer_expected)}) | ${fmt(r.best_readout_step)}: ${fmt(r.best_counts)} | ${fmt(r.terminal_readout_step)}: ${fmt(r.terminal_counts)} | ${(r.answer_expected ?? []).map(([, v]) => v.toFixed(1)).join(' ')} |`);
    out.push(`answer kept rising (capacity or call cap): ${JSON.stringify(s.futility.answer_kept_rising)}`);
  }
  out.push(`readings ${JSON.stringify(s.readings)}`);
  return out.join('\n');
}

if (import.meta.main) {
  const [entryPath, dir] = Bun.argv.slice(2);
  if (!entryPath || !dir) throw new Error('usage: report.mjs ENTRY OUT_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const read = async name => (await Bun.file(join(dir, name)).exists()) ? await Bun.file(join(dir, name)).json() : null;
  const s = summarize({ report: await read('report.json'), run: await read('run.json'), projection: await read('projection.json') });
  if (s.status !== 'COST_TOO_HIGH') console.error(table(s));
  console.log(JSON.stringify({ id: entry.id, ...s, entry_commit: commit, decided_at: new Date().toISOString() }));
}
