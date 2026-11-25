#!/usr/bin/env bun
// H080 decision (H079 revised with R1-R4): the opening trace of the warmed weights against the same-session
// trace of unchanged 8064, paired by row (same microbatch, row index and keys); the noise bound is the
// paired interval of that rerun against H078's recorded trace. Prints one JSON decision on stdout.
// Usage: bun experiments/tools/h079/decide.mjs ENTRY 0 REPORTS_DIR
//   REPORTS_DIR/warm/{metrics.jsonl,final-model.sha256}
//   REPORTS_DIR/trace-warm/{metrics.jsonl,convert.log,opening-trace.jsonl}
//   REPORTS_DIR/trace-base/{metrics.jsonl,convert.log,opening-trace.jsonl}
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';
import { tier1 } from '../h077/decide.mjs';

const BASE = join(import.meta.dir, '..', '..', 'results', 'H078-forward-warmup-counterfactual-trace.json');
const BASE_SHA256 = '83748ae607d46564f72fb779758523e7c39fdb87e4ce456d676c9340d059ac8f';
const START = 8064, UPDATES = 24, BOOTSTRAP = 2000;
const fail = message => { throw new Error(message); };
const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
function rngFrom(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function interval(values) {
  if (!values.length) return { point: null, lo: null, hi: null, n: 0 };
  const rng = rngFrom(20261125), means = new Float64Array(BOOTSTRAP);
  for (let b = 0; b < BOOTSTRAP; b++) { let s = 0; for (let i = 0; i < values.length; i++) s += values[(rng() * values.length) | 0]; means[b] = s / values.length; }
  means.sort();
  return { point: mean(values), lo: means[Math.floor(0.025 * (BOOTSTRAP - 1))], hi: means[Math.ceil(0.975 * (BOOTSTRAP - 1))], n: values.length };
}
const readLines = async path => (await Bun.file(path).exists()) ? (await Bun.file(path).text()).split('\n').filter(Boolean).map(l => JSON.parse(l)) : [];

// Per row: the scale-free gap (R1) over calls after the first with fact-target slots >= 1, the raw gap, the
// next level by call, and the reported quantities.
function rows(perCall) {
  const out = new Map();
  for (const c of perCall) {
    if (!out.has(c.row)) out.set(c.row, { rel: [], raw: [], next: new Map(), empty: [], one: 0, after: 0, births: [], targets: [], nhat: [] });
    const r = out.get(c.row);
    r.next.set(c.call, c.next_level);
    if (c.slots > 0) r.empty.push(c.empty_mass / c.slots);
    if (c.call >= 1) {
      r.after++; r.one += c.branch === 'OPEN_ONE_N0' ? 1 : 0; r.births.push(c.newborns); r.raw.push(c.fact_target_slots - c.n_hat);
      r.targets.push(c.fact_target_slots); r.nhat.push(c.n_hat);
      if (c.fact_target_slots >= 1) r.rel.push((c.fact_target_slots - c.n_hat) / c.fact_target_slots);
    }
  }
  return out;
}
export function perRowSummary(perCall) {
  return [...rows(perCall)].map(([row, r]) => ({ row, calls_after_first: r.after, mean_fact_target_slots: mean(r.targets), mean_n_hat: mean(r.nhat),
    mean_empty_mass_over_slots: mean(r.empty), open_one_n0_share: r.after ? r.one / r.after : null, relative_gap: mean(r.rel),
    level_after_call_16: r.next.get(16) ?? null, last_call: Math.max(...r.next.keys()), level_after_last_call: r.next.get(Math.max(...r.next.keys())) }));
}
// Paired by row: later minus earlier, scale-free gap and the next level at the last call index present in both.
export function paired(earlier, later) {
  const a = rows(earlier), b = rows(later), rel = [], level = [], used = [];
  for (const [row, x] of a) {
    const y = b.get(row);
    if (!y || !x.rel.length || !y.rel.length) continue;
    const last = Math.max(...[...x.next.keys()].filter(call => y.next.has(call)));
    rel.push(mean(y.rel) - mean(x.rel)); level.push(y.next.get(last) - x.next.get(last)); used.push({ row, last_common_call: last });
  }
  return { relative_gap: interval(rel), level_after_last_common_call: interval(level), rows_used: used };
}
const bound = ci => ci.n ? Math.max(Math.abs(ci.lo), Math.abs(ci.hi)) : Infinity;
// R2: an effect counts only when its interval excludes zero and its point estimate exceeds the noise bound.
function move(effect, noise) {
  const b = bound(noise);
  if (!effect.n) return { moved: 'none', noise_bound: b };
  if (effect.hi < 0 && Math.abs(effect.point) > b) return { moved: 'down', noise_bound: b };
  if (effect.lo > 0 && Math.abs(effect.point) > b) return { moved: 'up', noise_bound: b };
  return { moved: 'none', noise_bound: b };
}
// R3: outcomes and consequences fixed in advance.
export function verdictOf(effect, noise) {
  const gap = move(effect.relative_gap, noise.relative_gap), clock = move(effect.level_after_last_common_call, noise.level_after_last_common_call);
  const verdict = gap.moved === 'up' || clock.moved === 'up' ? 'WRONG_SIDE'
    : gap.moved === 'down' && clock.moved === 'down' ? 'SURVIVES'
    : clock.moved === 'down' ? 'MIXED_CLOCK' : gap.moved === 'down' ? 'MIXED_MECHANISM' : 'NO_EFFECT';
  const consequence = { SURVIVES: 'mechanism credited; follow-up mixed-update cost entry allowed',
    MIXED_CLOCK: 'follow-up mixed-update cost entry allowed; mechanism not credited',
    MIXED_MECHANISM: 'mechanism credited; no follow-up cost entry', WRONG_SIDE: 'warm-up dropped',
    NO_EFFECT: 'warm-up dropped; about 68 GPU-minutes was its price' }[verdict];
  return { verdict, consequence, relative_gap: gap, clock };
}
// R4: the run checks.
export function runChecks(warmMetrics, finalSha, warmTraceMetrics, warmConvert, baseTraceMetrics) {
  const start = m => m.find(x => x.kind === 'start')?.step ?? null;
  const steps = warmMetrics.filter(x => x.kind === 'step');
  const grafted = /model\.bpk from .* sha256 ([0-9a-f]{64})/.exec(warmConvert)?.[1] ?? null;
  const checks = {
    trace_warm_starts_at_8064: start(warmTraceMetrics) === START,
    trace_base_starts_at_8064: start(baseTraceMetrics) === START,
    grafted_model_is_final_warm_checkpoint: grafted !== null && grafted === finalSha.trim(),
    warm_24_finite_updates_8064_to_8088: start(warmMetrics) === START && steps.length === UPDATES
      && steps.every((s, i) => s.step === START + i + 1 && typeof s.loss === 'number' && Number.isFinite(s.loss)
        && typeof s.gradient_norm === 'number' && Number.isFinite(s.gradient_norm)),
  };
  return { passed: Object.values(checks).every(Boolean), checks };
}

if (import.meta.main) {
  const [entryPath, test, dir] = Bun.argv.slice(2);
  if (!entryPath || test !== '0' || !dir) fail('usage: decide.mjs ENTRY 0 REPORTS_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const entrySha = createHash('sha256').update(await Bun.file(entryPath).bytes()).digest('hex');
  const baseBytes = await Bun.file(BASE).bytes();
  if (createHash('sha256').update(baseBytes).digest('hex') !== BASE_SHA256) fail('H078 result differs from the registered sha256');
  const h078 = JSON.parse(new TextDecoder().decode(baseBytes))[0].per_call;
  const text = async path => (await Bun.file(path).exists()) ? await Bun.file(path).text() : '';
  const checks = runChecks(await readLines(join(dir, 'warm', 'metrics.jsonl')), await text(join(dir, 'warm', 'final-model.sha256')),
    await readLines(join(dir, 'trace-warm', 'metrics.jsonl')), await text(join(dir, 'trace-warm', 'convert.log')),
    await readLines(join(dir, 'trace-base', 'metrics.jsonl')));
  const warm = tier1(await readLines(join(dir, 'trace-warm', 'opening-trace.jsonl'))).per_call ?? [];
  const rerun = tier1(await readLines(join(dir, 'trace-base', 'opening-trace.jsonl'))).per_call ?? [];
  const effect = paired(rerun, warm), noise = paired(h078, rerun);
  const decided = checks.passed ? verdictOf(effect, noise) : { verdict: 'NOT_MEASURED', consequence: 'run checks failed (R4)' };
  console.log(JSON.stringify({ id: entry.id, test_index: 0, tier: 1, ...decided, run_checks: checks,
    effect_warm_minus_rerun: effect, noise_rerun_minus_h078: noise,
    rows: { h078: perRowSummary(h078), rerun: perRowSummary(rerun), warm: perRowSummary(warm) },
    base_result: { path: 'experiments/results/H078-forward-warmup-counterfactual-trace.json', sha256: BASE_SHA256 },
    decided_at: new Date().toISOString(), entry_commit: commit, entry_sha256: entrySha, reports_dir: dir }));
}
