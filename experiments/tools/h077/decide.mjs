#!/usr/bin/env bun
// H077/H078 decisions for tiers 1 and 2 from the run directory copied back from dgx-christos
// (opening-trace.jsonl, train.json, metrics.jsonl). Prints one JSON decision on stdout. Tier 1 follows
// H078 (critic change T1-A): check (iii) on the counterfactual opening at n_hat = fact-target slots.
// Usage: bun experiments/tools/h077/decide.mjs ENTRY TEST REPORTS_DIR   (TEST 0 = tier 1, 1 = tier 2)
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';

const BOOTSTRAP = 2000;
const fail = message => { throw new Error(message); };
const lines = async path => (await Bun.file(path).exists() ? (await Bun.file(path).text()).split('\n').filter(Boolean).map(line => JSON.parse(line)) : []);
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
function rngFrom(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// Document (row) bootstrap of the mean; 95% percentile interval.
function interval(values) {
  if (!values.length) return { point: null, lo: null, hi: null, n: 0 };
  const rng = rngFrom(20261125), means = new Float64Array(BOOTSTRAP);
  for (let b = 0; b < BOOTSTRAP; b++) { let s = 0; for (let i = 0; i < values.length; i++) s += values[(rng() * values.length) | 0]; means[b] = s / values.length; }
  means.sort();
  return { point: mean(values), lo: means[Math.floor(0.025 * (BOOTSTRAP - 1))], hi: means[Math.ceil(0.975 * (BOOTSTRAP - 1))], n: values.length };
}

const BRANCHES = ['OPEN_ONE_N0', 'OPEN_SCALE_N', 'OPEN_TAIL', 'CONTINUE'];
const branchOf = t => t.branch === 'open_scale' ? (t.n_hat === 0 ? 'OPEN_ONE_N0' : 'OPEN_SCALE_N')
  : t.branch === 'open_tail' ? 'OPEN_TAIL' : t.branch === 'continue' ? 'CONTINUE' : null;

// The first own-trajectory microbatch: trace lines until a row restarts at call 0 after calls > 0 were seen.
export function firstMicrobatch(traces) {
  const out = []; let later = false;
  for (const t of traces) { if (later && t.call === 0) break; if (t.call > 0) later = true; out.push(t); }
  return out;
}

export function tier1(traces) {
  const batch = firstMicrobatch(traces);
  const rows = [...new Set(batch.map(t => t.row))].sort((a, b) => a - b);
  const perRow = rows.map(row => {
    const calls = batch.filter(t => t.row === row && t.call >= 1 && branchOf(t));
    const total = calls.reduce((s, t) => s + t.level, 0);
    const share = Object.fromEntries(BRANCHES.map(b => [b, total > 0 ? calls.filter(t => branchOf(t) === b).reduce((s, t) => s + t.level, 0) / total : 0]));
    const n0 = calls.filter(t => branchOf(t) === 'OPEN_ONE_N0');
    const w = n0.reduce((s, t) => s + t.level, 0);
    // Check (iii): how much further the level would fall at this call if n_hat were the fact-target slots.
    const fall = w > 0 ? n0.reduce((s, t) => s + t.level * ((t.next_level - t.cf_next_level) / t.level), 0) / w : null;
    return { row, calls_after_first: calls.length, share, extra_level_fall_on_open_one_n0: fall, open_one_n0_calls: n0.length };
  });
  const counted = perRow.filter(r => r.calls_after_first > 0);
  const listed = perRow.filter(r => r.calls_after_first === 0).map(r => r.row);
  if (!counted.length) return { verdict: 'NOT_MEASURED', reason: 'no row has a call after its first', rows: perRow, rows_without_later_calls: listed };
  const meanShare = Object.fromEntries(BRANCHES.map(b => [b, mean(counted.map(r => r.share[b]))]));
  const other = BRANCHES.filter(b => b !== 'OPEN_ONE_N0').sort((a, b) => meanShare[b] - meanShare[a])[0];
  const check1 = interval(counted.map(r => r.share.OPEN_ONE_N0 - r.share[other]));
  const used = counted.filter(r => r.extra_level_fall_on_open_one_n0 !== null);
  const check3 = interval(used.map(r => r.extra_level_fall_on_open_one_n0));
  const largest = BRANCHES.every(b => b === 'OPEN_ONE_N0' || meanShare.OPEN_ONE_N0 > meanShare[b]);
  const i = largest && check1.lo > 0, iii = check3.n > 0 && check3.lo > 0;
  return {
    verdict: i && iii ? 'SURVIVES' : 'KILLED', premise_holds: i && iii,
    check_i: { mean_weighted_share: meanShare, largest_other: other, open_one_n0_minus_largest_other: check1, rows_used: counted.map(r => r.row), holds: i },
    check_iii: { actual_minus_counterfactual_next_level_over_level_on_open_one_n0: check3, rows_used: used.map(r => r.row), holds: iii },
    key_sets: ['A (rng_seed 20261015) only; the A-minus-B null is not available in 5 minutes (registered)'],
    rows: perRow, rows_without_later_calls: listed,
    per_call: batch.map(t => ({ row: t.row, call: t.call, slots: t.slots, n_hat: t.n_hat, empty_mass: t.empty_mass, mu: t.mu,
      c_star: t.tail_cut, u: t.content_change, branch: branchOf(t) ?? t.branch, newborns: t.newborns, level: t.level,
      next_level: t.next_level, fact_target_slots: t.fact_target_slots, cf_mu: t.cf_mu, cf_c_star: t.cf_tail_cut,
      cf_branch: t.cf_branch, cf_newborns: t.cf_newborns, cf_next_level: t.cf_next_level })),
  };
}

export function tier2(run, metrics, traces, exposures) {
  const start = metrics.find(m => m.kind === 'start'), step = metrics.find(m => m.kind === 'step');
  const facts = { exit: run.exit, seconds: run.seconds, timed_out: run.timed_out, start_next_step: start?.step ?? null,
    step: step?.step ?? null, loss: step?.loss ?? null, gradient_norm: step?.gradient_norm ?? null, update_seconds: step?.seconds ?? null,
    own_trajectory_lines: traces.length + exposures.length };
  if (start?.step !== 8064) return { verdict: 'NOT_MEASURED', reason: 'first log line does not show next_step 8064', ...facts };
  if (run.timed_out) return { verdict: 'COST_AT_LEAST_900_S', reason: 'hang timeout reached: cost recorded as at least 900 s; tier 3 is re-registered', ...facts };
  if (facts.own_trajectory_lines) return { verdict: 'NOT_MEASURED', reason: 'the update ran own-trajectory documents', ...facts };
  const finite = Number.isFinite(step?.loss) && Number.isFinite(step?.gradient_norm);
  return { verdict: run.exit === 0 && step && finite ? 'SURVIVES' : 'KILLED', finite, ...facts };
}

if (import.meta.main) {
  const [entryPath, test, dir] = Bun.argv.slice(2);
  if (!entryPath || !['0', '1'].includes(test) || !dir) fail('usage: decide.mjs ENTRY 0|1 REPORTS_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const entrySha = createHash('sha256').update(await Bun.file(entryPath).bytes()).digest('hex');
  const traces = await lines(join(dir, 'opening-trace.jsonl'));
  const decision = test === '0' ? tier1(traces)
    : tier2(JSON.parse(await Bun.file(join(dir, 'train.json')).text()), await lines(join(dir, 'metrics.jsonl')), traces, await lines(join(dir, 'exposure-calls.jsonl')));
  console.log(JSON.stringify({ id: entry.id, test_index: Number(test), tier: Number(test) + 1, ...decision,
    decided_at: new Date().toISOString(), entry_commit: commit, entry_sha256: entrySha, reports_dir: dir }));
}
