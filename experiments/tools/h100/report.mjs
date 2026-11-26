#!/usr/bin/env bun
// H100 report (from H098's report.mjs). Descriptive: no quality threshold decides anything.
//   D9 validation report: first-step and last-step precision, recall, F1 and gold log-probability
//   (fixed-target and re-matched), paired on the same documents, the growth-free pair, the count
//   against the trusted count, terminations, per document rows. Over the first three documents it is
//   eval_modes' own aggregate; over all 20 (first3 + rest) it pools the per-document rows of both runs
//   and draws a paired document bootstrap.
//   Stop and count measurement (count, gold likelihood off): only what D9 does not govern: per document
//   seconds, calls, slots, stop kind, count law n_hat and n_hat + expected missing against the trusted
//   count, readout size against the trusted count, terminations, documents without a readout. No
//   precision, recall or F1 is printed; right/wrong/missed stay in the JSON result only.
//   The gold step's cost per document and per labelled fact from the gold_measurement lines.
// COST_TOO_HIGH when rule.sh stopped a run; NOT_MEASURED when a run check fails.
// Usage: bun experiments/tools/h100/report.mjs ENTRY FIRST3_DIR [--rest REST_DIR | --count COUNT_DIR]
export const COST_STOPS = ['projection_over_limit', 'document_hang'];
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
const QUALITY = ['judged_only_precision', 'recall', 'f1', 'trusted_exact_count_accuracy', 'trusted_mean_absolute_count_error'];
const GOLD = ['fixed_target_gold_log_p', 'rematched_gold_log_p'];
const METRICS = [...QUALITY, ...GOLD];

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
// Per document: seconds, calls, slots at the stop, stop kind, trusted count, the count law at trajectory zero's
// last call (n_hat, n_hat + expected missing), readout size and right/wrong/missed at the first, last and best pass.
function perDocument(documents, futility) {
  const best = new Map((futility?.documents ?? []).map(r => [r.id, r]));
  return documents.map(d => {
    const steps = d.diffusion?.steps ?? [], first = steps[0], last = steps[steps.length - 1];
    const traces = (d.refinement?.steps ?? []).flatMap(s => (s.pressure ?? []).filter(t => t.trajectory === 0).map(t => ({ step: s.step, ...t })));
    const law = traces.length ? traces.reduce((a, b) => (b.step >= a.step ? b : a)) : null;
    const b = best.get(d.id);
    return { id: d.id, seconds: d.seconds ?? null, calls: d.diffusion?.calls ?? null, slots: last?.slots ?? null,
      termination: d.diffusion?.termination ?? null, trusted: d.diffusion?.trusted_count ?? null,
      n_hat: law?.n_hat ?? null, n_hat_plus_expected_missing: law ? law.n_hat + law.expected_missing : null,
      readout_size: last?.distinct_predicted_entity_facts ?? null,
      first: first?.counts ?? null, last: last?.counts ?? null, best: b?.best_counts ?? null, best_step: b?.best_readout_step ?? null,
      without_readout: d.diffusion?.missed_without_readout != null };
  });
}
const reading = ci => !ci ? 'not measured' : ci[0] > 0 ? 'up' : ci[1] < 0 ? 'down' : 'flat';
const terminationsOf = documents => { const t = {}; for (const d of documents) { const k = d.diffusion?.termination ?? 'none'; t[k] = (t[k] ?? 0) + 1; } return t; };
const lastOf = steps => steps[steps.length - 1];

function runChecks(report, run, n, gold) {
  const mode = report?.modes?.proposed_entities;
  const documents = mode?.documents ?? [];
  const withoutReadout = documents.filter(d => d.diffusion?.missed_without_readout != null).length;
  return {
    loads_final_a_checkpoint: report?.manifest?.optimizer_steps === STEP && report?.model_sha256 === MODEL_SHA256,
    run_completed: run?.exit === 0 && !run?.stopped && !!mode,
    no_batch_failed: !!mode && (mode.failures ?? []).length === 0 && (mode.documents_skipped ?? 0) === 0,
    at_most_a_tenth_without_readout: !!mode && withoutReadout * 10 <= n,
    gold_likelihood_as_registered: gold ? report?.gold_likelihood === 'measured' : report?.gold_likelihood === 'not measured: eval_modes --gold-likelihood off',
  };
}
function costStop(run, projection) {
  return COST_STOPS.includes(run?.stopped) ? { status: 'COST_TOO_HIGH', reason: run.stopped, projection: projection ?? null, exit: run.exit, seconds: run.seconds } : null;
}
function goldCost(goldLines) {
  const cost = goldLines.map(g => ({ document: g.document, labelled_facts: g.labelled_facts, queries: g.queries, host_reads: g.host_reads,
    host_read_seconds: g.host_read_seconds, seconds: g.seconds, seconds_per_labelled_fact: g.labelled_facts ? g.seconds / g.labelled_facts : null }));
  return { documents: cost, per_document_seconds: spread(cost.map(c => c.seconds)),
    per_labelled_fact_seconds: spread(cost.filter(c => c.seconds_per_labelled_fact != null).map(c => c.seconds_per_labelled_fact)) };
}
function countSummary(documents) {
  return { readout_size: { first: counts(documents, s => s[0]), last: counts(documents, lastOf) }, count_law: countLaw(documents) };
}

// The D9 report over one eval_modes run (its own aggregates and bootstrap).
export function d9Run({ report, run, goldLines, n }) {
  const stop = costStop(run, null);
  if (stop) return stop;
  const mode = report?.modes?.proposed_entities;
  const documents = mode?.documents ?? [];
  const checks = runChecks(report, run, n, true);
  const diffusion = mode?.overall?.diffusion ?? {};
  const growthFree = documents.filter(d => d.diffusion?.settled_steps?.length).length;
  return { status: Object.values(checks).every(Boolean) ? 'MEASURED' : 'NOT_MEASURED', checks, exit: run?.exit ?? null, seconds: run?.seconds ?? null,
    documents: documents.length, bootstrap: 'eval_modes document bootstrap',
    peak_cuda_committed_bytes: report?.memory?.cuda_allocator?.peak_committed_bytes ?? null,
    first_last: pair(diffusion.paired_first_last, ['first', 'terminal']),
    settled_terminal: pair(diffusion.paired_settled_terminal, ['settled', 'terminal']),
    best_terminal: pair(diffusion.paired_best_terminal, ['best', 'terminal']),
    growth_free_documents: growthFree, ...countSummary(documents), terminations: terminationsOf(documents),
    without_readout: documents.filter(d => d.diffusion?.missed_without_readout != null).map(d => d.id),
    per_document: perDocument(documents, diffusion.futility), gold_cost: goldCost(goldLines),
    answer_kept_rising: diffusion.futility?.answer_kept_rising ?? null };
}

// Pooled paired metrics of per-document rows: precision, recall, F1 from summed right/wrong/missed;
// gold log-probability from summed log mass over summed assigned facts (unavailable when a sum is not finite).
function pooled(rows) {
  let tp = 0, fp = 0, mi = 0, lp = 0, ln = 0, rp = 0, rn = 0, lpOk = true, rpOk = true;
  for (const r of rows) {
    const [a, b, c] = r.counts; tp += a; fp += b; mi += c;
    if (r.labelled_facts > 0) { if (r.labelled_log_p_sum == null) lpOk = false; else { lp += r.labelled_log_p_sum; ln += r.labelled_facts; } }
    if (r.rematched_assigned > 0) { if (r.rematched_log_p_sum == null) rpOk = false; else { rp += r.rematched_log_p_sum; rn += r.rematched_assigned; } }
  }
  return { counts: [tp, fp, mi], judged_only_precision: tp + fp ? tp / (tp + fp) : 0, recall: tp + mi ? tp / (tp + mi) : 0,
    f1: 2 * tp + fp + mi ? 2 * tp / (2 * tp + fp + mi) : 1,
    fixed_target_gold_log_p: lpOk && ln ? lp / ln : null, rematched_gold_log_p: rpOk && rn ? rp / rn : null };
}
const POOLED = ['judged_only_precision', 'recall', 'f1', 'fixed_target_gold_log_p', 'rematched_gold_log_p'];
function pairedBootstrap(pairs, [a, b]) {
  if (!pairs.length) return null;
  const point = { [a]: pooled(pairs.map(p => p[0])), [b]: pooled(pairs.map(p => p[1])) };
  const rng = rngFrom(20261126), draws = { [a]: {}, [b]: {}, diff: {} };
  for (const m of POOLED) { draws[a][m] = []; draws[b][m] = []; draws.diff[m] = []; }
  for (let i = 0; i < BOOTSTRAP; i++) {
    const sample = pairs.map(() => pairs[(rng() * pairs.length) | 0]);
    const x = pooled(sample.map(p => p[0])), y = pooled(sample.map(p => p[1]));
    for (const m of POOLED) { if (x[m] != null) draws[a][m].push(x[m]); if (y[m] != null) draws[b][m].push(y[m]); if (x[m] != null && y[m] != null) draws.diff[m].push(y[m] - x[m]); }
  }
  const ci = xs => { if (xs.length < BOOTSTRAP / 2) return null; const s = [...xs].sort((u, v) => u - v); return [s[Math.floor(0.025 * (s.length - 1))], s[Math.ceil(0.975 * (s.length - 1))]]; };
  const side = k => ({ counts: point[k].counts, ...Object.fromEntries(POOLED.flatMap(m => [[m, point[k][m]], [`${m}_ci95`, ci(draws[k][m])]])) });
  return { [a]: side(a), [b]: side(b), documents: pairs.length,
    differences: Object.fromEntries(POOLED.map(m => [m, point[a][m] != null && point[b][m] != null ? { last_minus_first: point[b][m] - point[a][m], ci95: ci(draws.diff[m]) } : null])) };
}
// The D9 report over both gold-on runs (first3 + rest), pooled per document.
export function d9Pooled({ runs }) {
  for (const r of runs) { const stop = costStop(r.run, r.projection); if (stop) return { ...stop, part: r.part }; }
  const documents = runs.flatMap(r => r.report?.modes?.proposed_entities?.documents ?? []);
  const checks = Object.fromEntries(runs.map(r => [r.part, runChecks(r.report, r.run, r.n, true)]));
  const passed = Object.values(checks).every(c => Object.values(c).every(Boolean));
  const withSteps = documents.filter(d => d.diffusion?.steps?.length);
  const firstLast = withSteps.map(d => [d.diffusion.steps[0], lastOf(d.diffusion.steps)]);
  const settled = documents.filter(d => d.diffusion?.settled_steps?.length === 2).map(d => d.diffusion.settled_steps);
  const futility = runs.flatMap(r => r.report?.modes?.proposed_entities?.overall?.diffusion?.futility?.documents ?? []);
  const bestRows = documents.flatMap(d => { const f = futility.find(x => x.id === d.id); return f?.best_counts && f?.terminal_counts ? [[{ counts: f.best_counts }, { counts: f.terminal_counts }]] : []; });
  return { status: passed ? 'MEASURED' : 'NOT_MEASURED', checks, documents: documents.length, seconds: runs.map(r => r.run?.seconds ?? null),
    bootstrap: 'paired document bootstrap over the pooled per-document rows of both runs (2,000 draws, seed 20261126)',
    peak_cuda_committed_bytes: runs.map(r => r.report?.memory?.cuda_allocator?.peak_committed_bytes ?? null),
    first_last: pairedBootstrap(firstLast, ['first', 'terminal']), settled_terminal: pairedBootstrap(settled, ['settled', 'terminal']),
    best_terminal: pairedBootstrap(bestRows, ['best', 'terminal']), growth_free_documents: settled.length,
    ...countSummary(documents), terminations: terminationsOf(documents),
    without_readout: documents.filter(d => d.diffusion?.missed_without_readout != null).map(d => d.id),
    per_document: perDocument(documents, { documents: futility }), gold_cost: goldCost(runs.flatMap(r => r.goldLines)),
    answer_kept_rising: runs.flatMap(r => r.report?.modes?.proposed_entities?.overall?.diffusion?.futility?.answer_kept_rising ?? []) };
}
// The stop and count measurement (gold likelihood off): no precision, recall or F1.
export function stopAndCount({ report, run, projection }) {
  const stop = costStop(run, projection);
  if (stop) return stop;
  const documents = report?.modes?.proposed_entities?.documents ?? [];
  const checks = runChecks(report, run, 20, false);
  return { status: Object.values(checks).every(Boolean) ? 'MEASURED' : 'NOT_MEASURED', checks, exit: run?.exit ?? null, seconds: run?.seconds ?? null,
    projection: projection ?? null, documents: documents.length, gold_log_probability: report?.gold_likelihood ?? null,
    peak_cuda_committed_bytes: report?.memory?.cuda_allocator?.peak_committed_bytes ?? null,
    ...countSummary(documents), terminations: terminationsOf(documents),
    without_readout: documents.filter(d => d.diffusion?.missed_without_readout != null).map(d => d.id),
    per_document: perDocument(documents, report?.modes?.proposed_entities?.overall?.diffusion?.futility),
    calls_per_document: spread(documents.map(d => d.diffusion?.calls ?? 0)) };
}

const fmt = v => v == null ? '-' : typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : Array.isArray(v) ? `[${v.map(fmt).join(', ')}]` : String(v);
function countLines(s, out) {
  for (const k of ['first', 'last']) {
    const c = s.readout_size[k];
    out.push(`readout size against trusted count (${k} call): ${c.trusted_documents} trusted documents, exact share ${fmt(c.exact_share)}, MAE ${fmt(c.mean_absolute_error)}, signed bias ${fmt(c.signed_bias.point)} ${fmt(c.signed_bias.ci95)}`);
  }
  const l = s.count_law;
  out.push(`count law n_hat against trusted count (trajectory 0, last call): ${l.trusted_documents} trusted documents, exact share ${fmt(l.n_hat.exact_share)}, MAE ${fmt(l.n_hat.mean_absolute_error)}, signed bias ${fmt(l.n_hat.signed_bias.point)} ${fmt(l.n_hat.signed_bias.ci95)}`);
  out.push(`count law n_hat + expected missing against trusted count: MAE ${fmt(l.n_hat_plus_expected_missing.mean_absolute_error)}, signed bias ${fmt(l.n_hat_plus_expected_missing.signed_bias.point)} ${fmt(l.n_hat_plus_expected_missing.signed_bias.ci95)}`);
  out.push(`terminations ${JSON.stringify(s.terminations)}; without readout ${s.without_readout.length} ${JSON.stringify(s.without_readout)}`);
}
export function d9Table(s, title) {
  const out = [];
  if (s.status === 'COST_TOO_HIGH') return `${title}: COST_TOO_HIGH (${s.reason}); seconds ${fmt(s.seconds)}; projection ${JSON.stringify(s.projection)}`;
  out.push(`${title}: status ${s.status}; documents ${s.documents}; run seconds ${JSON.stringify(s.seconds)}; peak CUDA committed ${JSON.stringify(s.peak_cuda_committed_bytes)} bytes; ${s.bootstrap}`);
  out.push(`checks ${JSON.stringify(s.checks)}`);
  out.push('| document | seconds | calls | slots at stop | stop kind | trusted | n_hat | n_hat + expected missing | readout size | first r/w/m | last r/w/m | best r/w/m (step) |', '|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (const r of s.per_document) out.push(`| ${r.id} | ${fmt(r.seconds)} | ${fmt(r.calls)} | ${fmt(r.slots)} | ${fmt(r.termination)} | ${fmt(r.trusted)} | ${fmt(r.n_hat)} | ${fmt(r.n_hat_plus_expected_missing)} | ${fmt(r.readout_size)} | ${fmt(r.first)} | ${fmt(r.last)} | ${fmt(r.best)} (${fmt(r.best_step)}) |`);
  for (const [name, p, [a, b]] of [['first vs last', s.first_last, ['first', 'terminal']], ['growth-free vs last', s.settled_terminal, ['settled', 'terminal']], ['best pass vs last', s.best_terminal, ['best', 'terminal']]]) {
    out.push(`| ${name} (${s.documents} documents) | ${a} | ${b} | ${b} minus ${a} [95%] |`, '|---|---|---|---|');
    if (!p) { out.push('| not available | | | |'); continue; }
    out.push(`| right/wrong/missed | ${fmt(p[a]?.counts)} | ${fmt(p[b]?.counts)} | |`);
    for (const m of ['judged_only_precision', 'recall', 'f1', 'fixed_target_gold_log_p', 'rematched_gold_log_p'])
      out.push(`| ${m} | ${fmt(p[a]?.[m])} ${fmt(p[a]?.[`${m}_ci95`])} | ${fmt(p[b]?.[m])} ${fmt(p[b]?.[`${m}_ci95`])} | ${fmt(p.differences[m]?.last_minus_first)} ${fmt(p.differences[m]?.ci95)} |`);
  }
  out.push(`growth-free pair covers ${s.growth_free_documents} of ${s.documents} documents`);
  countLines(s, out);
  out.push(`answer kept rising (capacity or call cap): ${JSON.stringify(s.answer_kept_rising)}`);
  const g = s.gold_cost;
  out.push('| gold step: document | labelled facts | calls measured | conditioning queries | score evaluations | reveal queries | host reads | host-read s | seconds | s per labelled fact |', '|---|---|---|---|---|---|---|---|---|---|');
  for (const c of g.documents) out.push(`| ${c.document} | ${c.labelled_facts} | ${c.queries.calls} | ${c.queries.conditioning} | ${c.queries.score_evaluations} | ${c.queries.reveal_queries} | ${c.host_reads} | ${fmt(c.host_read_seconds)} | ${fmt(c.seconds)} | ${fmt(c.seconds_per_labelled_fact)} |`);
  out.push(`gold step cost per document ${JSON.stringify(g.per_document_seconds)}; per labelled fact ${JSON.stringify(g.per_labelled_fact_seconds)}`);
  return out.join('\n');
}
export function countTable(s) {
  const out = [];
  if (s.status === 'COST_TOO_HIGH') return `stop and count measurement: COST_TOO_HIGH (${s.reason}); seconds ${fmt(s.seconds)}; projection ${JSON.stringify(s.projection)}`;
  out.push(`stop and count measurement (gold likelihood off; no precision, recall or F1): status ${s.status}; documents ${s.documents}; run ${fmt(s.seconds)} s; peak CUDA committed ${fmt(s.peak_cuda_committed_bytes)} bytes; projection ${JSON.stringify(s.projection)}`);
  out.push(`checks ${JSON.stringify(s.checks)}`);
  out.push('| document | seconds | calls | slots at stop | stop kind | trusted | n_hat | n_hat + expected missing | readout size |', '|---|---|---|---|---|---|---|---|---|');
  for (const r of s.per_document) out.push(`| ${r.id} | ${fmt(r.seconds)} | ${fmt(r.calls)} | ${fmt(r.slots)} | ${fmt(r.termination)} | ${fmt(r.trusted)} | ${fmt(r.n_hat)} | ${fmt(r.n_hat_plus_expected_missing)} | ${fmt(r.readout_size)} |`);
  countLines(s, out);
  out.push(`calls per document ${JSON.stringify(s.calls_per_document)}`);
  return out.join('\n');
}

if (import.meta.main) {
  const [entryPath, first3, flag, other] = Bun.argv.slice(2);
  if (!entryPath || !first3 || (flag && !['--rest', '--count'].includes(flag))) throw new Error('usage: report.mjs ENTRY FIRST3_DIR [--rest REST_DIR | --count COUNT_DIR]');
  const { entry, commit } = await validateEntryFile(entryPath);
  const read = async (dir, name) => (await Bun.file(join(dir, name)).exists()) ? await Bun.file(join(dir, name)).json() : null;
  const gold = async dir => ((await Bun.file(join(dir, 'eval.err')).exists()) ? await Bun.file(join(dir, 'eval.err')).text() : '')
    // serde_json sorts the keys, so "kind" is not the first key of a gold_measurement line.
    .split('\n').filter(l => l.startsWith('{') && l.includes('"kind":"gold_measurement"')).map(l => JSON.parse(l));
  const load = async (dir, part, n) => ({ part, n, report: await read(dir, 'report.json'), run: await read(dir, 'run.json'), projection: await read(dir, 'projection.json'), goldLines: await gold(dir) });
  const a = await load(first3, 'first3', 3);
  const result = { id: entry.id, first3: d9Run(a) };
  console.error(d9Table(result.first3, 'D9 validation report, first three documents (3 of 20, by cost)'));
  if (flag === '--rest') {
    const b = await load(other, 'rest', 17);
    result.all20 = d9Pooled({ runs: [a, b] });
    console.error(d9Table(result.all20, 'D9 validation report, 20 documents (first3 + rest)'));
  } else if (flag === '--count') {
    const c = await load(other, 'count', 20);
    result.stop_and_count = stopAndCount(c);
    console.error(countTable(result.stop_and_count));
  }
  console.log(JSON.stringify({ ...result, entry_commit: commit, decided_at: new Date().toISOString() }));
}
