#!/usr/bin/env bun
// H076 tier 1 decision: dominance per law row (R1, R2, R3, low pressure) under seeds 20261125 and 20261126, as the
// entry's tests[0].no_effect states. Prints one JSON decision on stdout.
// Usage: bun experiments/tools/h076/decide.mjs ENTRY TEST REPORTS_DIR
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';

const SEEDS = [20261125, 20261126];
const ROWS = ['R1', 'R2', 'R3', 'low_pressure'];
const BOOTSTRAP = 2000;
const fail = message => { throw new Error(message); };

function rngFrom(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN;
// Paired document bootstrap of the mean of per-document differences; 95% percentile interval.
function interval(diffs) {
  const point = mean(diffs);
  if (!diffs.length) return { point: NaN, lo: NaN, hi: NaN, n: 0 };
  const rng = rngFrom(20261125), means = new Float64Array(BOOTSTRAP);
  for (let b = 0; b < BOOTSTRAP; b++) {
    let s = 0;
    for (let i = 0; i < diffs.length; i++) s += diffs[(rng() * diffs.length) | 0];
    means[b] = s / diffs.length;
  }
  means.sort();
  return { point, lo: means[Math.floor(0.025 * (BOOTSTRAP - 1))], hi: means[Math.ceil(0.975 * (BOOTSTRAP - 1))], n: diffs.length };
}
const indices = (n, keep) => Array.from({ length: n }, (_, i) => i).filter(keep);

export function decideRows(reports) {
  const rows = {};
  for (const name of ROWS) {
    const per = reports.map(report => report.rows[name] ?? fail(`report lacks row ${name}`));
    const n = per[0].F.length;
    const natural = (s, arm, i) => per[s][arm].end[i] === 'natural';
    const pairedNatural = per.map((_, s) => indices(n, i => natural(s, 'comparison', i) && natural(s, 'treatment', i)));
    const notMeasured = pairedNatural.some(set => set.length < n / 2);
    const effect = (metric, s, set) => interval(set.map(i => per[s].treatment[metric][i] - per[s].comparison[metric][i]));
    const nullBound = (metric, quality) => Math.max(...['comparison', 'treatment'].map(arm => {
      const set = quality ? indices(n, i => natural(0, arm, i) && natural(1, arm, i)) : indices(n, () => true);
      const ci = interval(set.map(i => per[0][arm][metric][i] - per[1][arm][metric][i]));
      return Math.max(Math.abs(ci.lo), Math.abs(ci.hi));
    }).filter(Number.isFinite), 0);
    const judge = (metric, quality) => {
      const sets = per.map((_, s) => quality ? pairedNatural[s] : indices(n, () => true));
      const effects = per.map((_, s) => effect(metric, s, sets[s]));
      const bound = nullBound(metric, quality);
      const beyond = sign => effects.every(e => (sign > 0 ? e.lo > 0 : e.hi < 0) && Math.abs(e.point) > bound);
      return { effects, null_bound: bound, up: beyond(1), down: beyond(-1) };
    };
    const lost = judge('lost', true), empty = judge('empty', true), cost = judge('wSlotCalls', false);
    const worse = lost.up || empty.up;
    const outcome = notMeasured ? 'NOT_MEASURED'
      : worse ? (cost.down ? 'TRADE' : 'FAIL')
      : cost.up ? 'COSTLIER' : 'WIN';
    rows[name] = { outcome, paired_natural_stops: pairedNatural.map(set => set.length), documents: n,
      facts_lost: lost, empty_slots: empty, weighted_slot_calls: cost };
  }
  const outcomes = Object.values(rows).map(row => row.outcome);
  const verdict = outcomes.includes('NOT_MEASURED') ? 'NOT_MEASURED'
    : outcomes.every(o => o === 'WIN' || o === 'TRADE') ? 'SURVIVES' : 'KILLED';
  return { verdict, rows };
}

// Per law row, clock and seed: means over all documents, end counts, and the seed-to-seed gap of each mean.
export function table(reports) {
  const out = {};
  for (const name of [...ROWS, 'R4']) {
    out[name] = {};
    for (const arm of ['comparison', 'treatment']) {
      const bySeed = reports.map(report => {
        const a = report.rows[name][arm];
        const ends = a.end.reduce((m, e) => ({ ...m, [e]: (m[e] ?? 0) + 1 }), {});
        return Object.fromEntries([...['lost', 'empty', 'calls', 'slotCalls', 'wSlotCalls'].map(k => [k, mean(a[k])]), ['ends', ends]]);
      });
      const gap = Object.fromEntries(['lost', 'empty', 'calls', 'slotCalls', 'wSlotCalls'].map(k => [k, bySeed[0][k] - bySeed[1][k]]));
      out[name][arm] = { [SEEDS[0]]: bySeed[0], [SEEDS[1]]: bySeed[1], seed_gap: gap };
    }
  }
  return out;
}

// R4 closed forms with the toy's slot counting (slots present in a call include that call's births): the comparison
// opens one slot per call at levels (1 - 1/mu)^k, so sum (k+1)(1-1/mu)^k = mu^2; the treatment opens b = round(mu/2)
// per call at levels 2^-k, so sum (k+1) b 2^-k = 4b. Capacity truncation is ignored by both forms.
export function r4Check(report) {
  const mu = report.r4_law_mean, b = report.r4_treatment_births;
  const run = arm => mean(report.rows.R4[arm].wSlotCalls);
  return { law_mean: mu, comparison_closed_form: mu * mu, comparison_run: run('comparison'),
    treatment_closed_form: 4 * b, treatment_run: run('treatment') };
}

if (import.meta.main) {
  const [entryPath, test, reportsDir] = Bun.argv.slice(2);
  if (!entryPath || test !== '0' || !reportsDir) fail('usage: decide.mjs ENTRY 0 REPORTS_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const entrySha = createHash('sha256').update(await Bun.file(entryPath).bytes()).digest('hex');
  const paths = SEEDS.map(seed => join(reportsDir, `toy-seed-${seed}.json`));
  const texts = await Promise.all(paths.map(path => Bun.file(path).text()));
  const reports = texts.map(text => JSON.parse(text));
  const { verdict, rows } = decideRows(reports);
  console.log(JSON.stringify({
    id: entry.id, test_index: 0, tier: 1, verdict, decided_at: new Date().toISOString(),
    entry_commit: commit, entry_sha256: entrySha,
    reports: Object.fromEntries(SEEDS.map((seed, i) => [seed, { path: paths[i], sha256: createHash('sha256').update(texts[i]).digest('hex'), seconds: reports[i].seconds }])),
    bootstrap: { draws: BOOTSTRAP, seed: 20261125, interval: 'percentile 95%' },
    rows, table: table(reports), r4: SEEDS.map((seed, i) => ({ seed, ...r4Check(reports[i]) })),
  }));
}
