#!/usr/bin/env bun
// H086 decision: the one-document extraction diagnostic (Tartu, 420 s) after 3 and 6 mixed updates from 8088,
// compared call by call with the recorded 8088 diagnostic; the same-session rerun of 8088 gives the noise
// bound. Prints one JSON decision on stdout.
// Usage: bun experiments/tools/h086/decide.mjs ENTRY 0 OUT_DIR
//   OUT_DIR/train/{metrics.jsonl,phases.jsonl,convert.log,opening-trace.jsonl}, OUT_DIR/training-stopped (if any),
//   OUT_DIR/status.txt, OUT_DIR/{diag-8091,diag-8094,diag-8088-rerun}/trace.jsonl
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';

export const START = 8088, UPDATES = 6, MODEL_SHA256 = '18cd78e8c9e272d1607c520b72b42f7054262a5ed06de22a84d80d150829319f';
export const BASELINE = join(import.meta.dir, '..', '..', 'results', 'H085-diagnostic-8088-trace.jsonl');
export const BASELINE_SHA256 = '5914039fc0aef0deaab53b8ba0154b2dfae07b379b065d47f2e05475e1d95cf9';
const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
const finite = x => typeof x === 'number' && Number.isFinite(x);

// Per call of one diagnostic: the mean over its rows with slots of n_hat/slots and EMPTY mass/slots.
export function perCall(trace) {
  const calls = new Map();
  for (const t of trace.filter(t => t.kind === 'extract_opening' && t.slots > 0)) {
    if (!calls.has(t.call)) calls.set(t.call, { n: [], e: [] });
    calls.get(t.call).n.push(t.n_hat / t.slots); calls.get(t.call).e.push(t.empty_mass / t.slots);
  }
  return new Map([...calls].map(([call, v]) => [call, { n_hat_per_slot: mean(v.n), empty_per_slot: mean(v.e) }]));
}
export function shape(trace) {
  const openings = trace.filter(t => t.kind === 'extract_opening');
  const decisions = {};
  for (const t of openings) decisions[t.decision] = (decisions[t.decision] ?? 0) + 1;
  return { calls_completed: trace.filter(t => t.kind === 'extract_call').length, decisions,
    natural_stops: openings.filter(t => t.decision === 'NaturalStop').length, c_star_zero: openings.filter(t => t.c_star === 0).length,
    max_slots_reached: openings.length ? Math.max(...openings.map(t => t.slots + t.newborns)) : 0,
    capacity_rows: openings.filter(t => t.slots + t.newborns >= 256).length };
}
// Treatment minus baseline at the calls both have; per metric the mean over those calls and the per-call values.
export function difference(treatment, baseline) {
  const a = perCall(treatment), b = perCall(baseline);
  const common = [...a.keys()].filter(c => b.has(c)).sort((x, y) => x - y);
  const of = key => common.map(c => a.get(c)[key] - b.get(c)[key]);
  const n = of('n_hat_per_slot'), e = of('empty_per_slot');
  return { calls: common, n_hat_per_slot: { mean: mean(n), per_call: n }, empty_per_slot: { mean: mean(e), per_call: e } };
}
const bound = d => d.calls.length ? Math.max(...d.n_hat_per_slot.per_call.map(Math.abs)) : Infinity;
const boundE = d => d.calls.length ? Math.max(...d.empty_per_slot.per_call.map(Math.abs)) : Infinity;

export function verdictOf({ point3, point6, rerun }) {
  const noise = { n_hat_per_slot: bound(rerun), empty_per_slot: boundE(rerun) };
  const moved = (d, key, sign) => d.calls.length > 0 && Math.sign(d[key].mean) === sign && Math.abs(d[key].mean) > noise[key];
  const stops = shape(point3.trace).natural_stops + shape(point6.trace).natural_stops > 0;
  const toward = [point3.diff, point6.diff].every(d => moved(d, 'n_hat_per_slot', -1) && moved(d, 'empty_per_slot', 1));
  const worse = [point3.diff, point6.diff].every(d => moved(d, 'n_hat_per_slot', 1));
  const verdict = stops ? 'STOPS' : toward ? 'MOVES_TOWARD_STOPPING' : worse ? 'WORSE' : 'NO_EFFECT';
  const consequence = { STOPS: 'a row reached a natural stop within 420 s',
    MOVES_TOWARD_STOPPING: 'more mixed updates may be registered as a new entry sized from this trend',
    NO_EFFECT: 'mixed training at this scale does not fix the overshoot; examine the count-law targets, starting with the branches\' disagreement on when a fact counts as covered',
    WORSE: 'the overshoot grows under mixed training' }[verdict];
  const both = key => mean([point3.diff[key].mean, point6.diff[key].mean]);
  return { verdict, consequence, noise_bound: noise, mean_of_points: { n_hat_per_slot: both('n_hat_per_slot'), empty_per_slot: both('empty_per_slot') } };
}

// The H082 run checks over every update of the training part.
export function runChecks({ metrics, phases, convertLog, stopped, status }) {
  const steps = metrics.filter(m => m.kind === 'step');
  const starts = metrics.filter(m => m.kind === 'start');
  const failures = [...metrics.filter(m => ['skipped_batch', 'state_failure'].includes(m.kind)),
    ...phases.filter(p => p.kind === 'microbatch_failed' || (p.kind === 'microbatch_objective_complete' && p.attempt >= 2))]
    .map(r => ({ kind: r.kind, step: r.step, microbatch: r.microbatch ?? null, error: r.error ?? r.reason ?? null, batch: r.batch ?? null, attempt: r.attempt ?? null }));
  const loaded = step => new RegExp(`diagnostic \\S+ on \\S+ \\(optimizer_steps ${step}\\)`).test(status);
  const checks = {
    starts_at_8088: starts[0]?.step === START,
    copied_model_is_h080_warmed: /model\.bpk sha256 ([0-9a-f]{64})/.exec(convertLog)?.[1] === MODEL_SHA256,
    six_finite_updates_8089_to_8094: !stopped && steps.length === UPDATES && steps.every((s, i) => s.step === START + i + 1 && finite(s.loss) && finite(s.gradient_norm)),
    own_trajectory_in_every_update: steps.length > 0 && steps.every(s => (s.denoising?.denoising_pass?.own_documents ?? 0) >= 1),
    no_failure_skip_or_second_attempt: failures.length === 0,
    diagnostics_load_8091_8094_8088: loaded(8091) && loaded(8094) && loaded(8088),
  };
  return { passed: Object.values(checks).every(Boolean), checks, failures };
}

// Reported, not gates: per update, and own rows of the training part (exposure calls, final levels, overshoot).
export function training({ metrics, traces }) {
  const updates = metrics.filter(m => m.kind === 'step').map(s => ({ step: s.step, seconds: s.seconds, loss: s.loss, gradient_norm: s.gradient_norm,
    count_nll: s.denoising?.denoising_pass?.count_nll ?? null, own_documents: s.denoising?.denoising_pass?.own_documents ?? null,
    peak_committed_bytes: s.cuda_memory?.peak_committed_bytes ?? null }));
  const rows = []; let current = null, later = false, step = null;
  for (const t of traces) {
    if (t.step !== step || (later && t.call === 0)) { current = new Map(); rows.push(current); later = false; step = t.step; }
    if (t.call > 0) later = true;
    if (!current.has(t.row)) current.set(t.row, []);
    current.get(t.row).push(t);
  }
  const own = rows.flatMap(m => [...m.values()].map(calls => {
    const last = calls[calls.length - 1], before = calls.length > 1 ? calls[calls.length - 2].next_level : 1;
    return { step: last.step, row: last.row, exposure_calls: calls.length, slots: last.slots + last.newborns, fact_target_slots: last.fact_target_slots,
      n_hat: last.n_hat, final_level: last.next_level, sampled_level_between: [last.next_level, before] };
  }));
  return { updates, own_rows: own, overshoot_rows: own.filter(r => r.n_hat > 2 * Math.max(1, r.fact_target_slots)) };
}

if (import.meta.main) {
  const [entryPath, test, dir] = Bun.argv.slice(2);
  if (!entryPath || test !== '0' || !dir) throw new Error('usage: decide.mjs ENTRY 0 OUT_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const text = async path => (await Bun.file(path).exists()) ? await Bun.file(path).text() : '';
  const lines = async path => (await text(path)).split('\n').filter(Boolean).flatMap((line, i, all) => {
    try { return [JSON.parse(line)]; } catch (error) { if (i === all.length - 1) return []; throw error; }
  });
  const baselineText = await text(BASELINE);
  if (createHash('sha256').update(baselineText).digest('hex') !== BASELINE_SHA256) throw new Error('recorded 8088 diagnostic differs from its registered sha256');
  const baseline = baselineText.split('\n').filter(Boolean).map(l => JSON.parse(l));
  const metrics = await lines(join(dir, 'train', 'metrics.jsonl'));
  const checks = runChecks({ metrics, phases: await lines(join(dir, 'train', 'phases.jsonl')), convertLog: await text(join(dir, 'train', 'convert.log')),
    stopped: await Bun.file(join(dir, 'training-stopped')).exists(), status: await text(join(dir, 'status.txt')) });
  const trace = async name => lines(join(dir, name, 'trace.jsonl'));
  const [t3, t6, rr] = [await trace('diag-8091'), await trace('diag-8094'), await trace('diag-8088-rerun')];
  const point3 = { trace: t3, diff: difference(t3, baseline) }, point6 = { trace: t6, diff: difference(t6, baseline) }, rerun = difference(rr, baseline);
  const decided = checks.passed ? verdictOf({ point3, point6, rerun }) : { verdict: 'NOT_MEASURED', consequence: 'a run check failed' };
  console.log(JSON.stringify({ id: entry.id, test_index: 0, tier: 1, ...decided, run_checks: checks,
    differences: { after_3: point3.diff, after_6: point6.diff, rerun_minus_8088: rerun },
    shapes: { baseline_8088: shape(baseline), rerun_8088: shape(rr), after_3: shape(t3), after_6: shape(t6) },
    training: training({ metrics, traces: await lines(join(dir, 'train', 'opening-trace.jsonl')) }),
    baseline: { path: 'experiments/results/H085-diagnostic-8088-trace.jsonl', sha256: BASELINE_SHA256 },
    decided_at: new Date().toISOString(), entry_commit: commit, entry_sha256: createHash('sha256').update(await Bun.file(entryPath).bytes()).digest('hex'), reports_dir: dir }));
}
