#!/usr/bin/env bun
// H079 decision: the opening trace of the warmed weights against H078's recorded 8064 trace, paired by row
// (same microbatch, row index and keys). Prints one JSON decision on stdout.
// Usage: bun experiments/tools/h079/decide.mjs ENTRY 0 REPORTS_DIR
//   REPORTS_DIR/trace-warm/opening-trace.jsonl   warmed trace (raw trainer lines)
//   REPORTS_DIR/trace-base/opening-trace.jsonl   optional: 8064 rerun in the same session (null diagnostic)
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';
import { tier1 } from '../h077/decide.mjs';

const BASE = join(import.meta.dir, '..', '..', 'results', 'H078-forward-warmup-counterfactual-trace.json');
const BASE_SHA256 = '83748ae607d46564f72fb779758523e7c39fdb87e4ce456d676c9340d059ac8f';
const BOOTSTRAP = 2000;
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
const lines = async path => (await Bun.file(path).text()).split('\n').filter(Boolean).map(line => JSON.parse(line));

// Per row: mean (fact-target slots - n_hat) over calls after the first, and next level by call.
function rows(perCall) {
  const out = new Map();
  for (const c of perCall) {
    if (!out.has(c.row)) out.set(c.row, { gaps: [], next: new Map(), empty: [], one: 0, after: 0, births: [] });
    const r = out.get(c.row);
    r.next.set(c.call, c.next_level);
    if (c.slots > 0) r.empty.push(c.empty_mass / c.slots);
    if (c.call >= 1) { r.gaps.push(c.fact_target_slots - c.n_hat); r.after++; r.one += c.branch === 'OPEN_ONE_N0' ? 1 : 0; r.births.push(c.newborns); }
  }
  return out;
}
function summary(perCall) {
  const r = [...rows(perCall).values()];
  const calls = r.reduce((s, x) => s + x.after, 0);
  return { calls_after_first: calls, open_one_n0_share: calls ? r.reduce((s, x) => s + x.one, 0) / calls : null,
    mean_empty_mass_over_slots: mean(r.flatMap(x => x.empty)), mean_births_after_first: mean(r.flatMap(x => x.births)),
    mean_row_gap: mean(r.filter(x => x.gaps.length).map(x => mean(x.gaps))) };
}
// Paired by row: warmed minus base, n_hat gap and the next level at the last call index present in both.
export function compare(base, warm) {
  const b = rows(base), w = rows(warm), gap = [], level = [], used = [];
  for (const [row, x] of b) {
    const y = w.get(row);
    if (!y || !x.gaps.length || !y.gaps.length) continue;
    const common = [...x.next.keys()].filter(call => y.next.has(call));
    const last = Math.max(...common);
    gap.push(mean(y.gaps) - mean(x.gaps));
    level.push(y.next.get(last) - x.next.get(last));
    used.push({ row, last_common_call: last });
  }
  const g = interval(gap), l = interval(level);
  const includesZero = ci => ci.n === 0 || (ci.lo <= 0 && ci.hi >= 0);
  const verdict = g.n && l.n && g.hi < 0 && l.hi < 0 ? 'SURVIVES' : includesZero(g) && includesZero(l) ? 'NO_EFFECT' : 'MIXED';
  return { verdict, n_hat_gap_warm_minus_base: g, level_after_last_common_call_warm_minus_base: l, rows_used: used,
    base: summary(base), warm: summary(warm) };
}

if (import.meta.main) {
  const [entryPath, test, dir] = Bun.argv.slice(2);
  if (!entryPath || test !== '0' || !dir) fail('usage: decide.mjs ENTRY 0 REPORTS_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const entrySha = createHash('sha256').update(await Bun.file(entryPath).bytes()).digest('hex');
  const baseBytes = await Bun.file(BASE).bytes();
  if (createHash('sha256').update(baseBytes).digest('hex') !== BASE_SHA256) fail('H078 result differs from the registered sha256');
  const base = JSON.parse(new TextDecoder().decode(baseBytes))[0].per_call;
  const warm = tier1(await lines(join(dir, 'trace-warm', 'opening-trace.jsonl'))).per_call;
  const nullPath = join(dir, 'trace-base', 'opening-trace.jsonl');
  const nullDiagnostic = await Bun.file(nullPath).exists() ? compare(base, tier1(await lines(nullPath)).per_call) : null;
  console.log(JSON.stringify({ id: entry.id, test_index: 0, tier: 1, ...compare(base, warm), null_diagnostic: nullDiagnostic,
    base_result: { path: 'experiments/results/H078-forward-warmup-counterfactual-trace.json', sha256: BASE_SHA256 },
    decided_at: new Date().toISOString(), entry_commit: commit, entry_sha256: entrySha, reports_dir: dir }));
}
