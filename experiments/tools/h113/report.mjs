#!/usr/bin/env bun
// H113 tests[1] (tier 2) and tests[2] (tier 3) report, read as the entry registers them; nothing tuned after output.
// Arms, each a report.json and its DRE_COMPONENT_PROFILE=1 log (eval.err), named in OUT/manifest.json:
//   tier 2: package (this look), parent and h112 (archived looks on dgx-christos, cross-run, hashes recorded);
//   tier 3: package and parent, both run in the look.
// Per arm, document and trajectory (extract_opening and terminal_slot lines grouped as H112's report groups them;
// reveal_call lines carry their document):
//   terminal burden: the terminal_slot lines are the slots at the terminal call with each field's evidence just before
//     the terminal draw. Extraction supplies no field (rust/src/extract.rs: TrajectoryState::new with nothing supplied), so
//     every field is unsupplied and a field not hidden there was committed earlier. Realized fields: the relation alone
//     for a slot drawn EMPTY (relation 0), all five for a fact. terminal_realized_field_share = hidden realized fields
//     / realized fields, per trajectory; fact and EMPTY strata beside it. A trajectory with no realized field (no slot)
//     has no share and is listed apart; the document share is the mean of its defined trajectory shares.
//   stop: the trajectory's last extract_opening line. Exit label: cap_terminal -> call_cap; capacity_reached at a stop
//     -> capacity; other terminal or NaturalStop -> natural_stop; no stopping line -> deadline (no prediction).
//     Trigger: call cap; capacity; for the package's natural_stop the forward schedule (c* = 0 and the halved level at
//     or below every hidden reveal level, or nothing hidden); for the archived decoders stalled >= 2 (their
//     FUTILITY_PATIENCE, crates/dre-relations/src/slot_born.rs:92 at 769ebc16) -> patience, else c* = 0 and U < 1/2.
//   zero cuts: the first c* = 0 call, the number of c* = 0 calls and the calls with c* > 0 after the first zero cut.
//   nonterminal reveal_call lines: candidates, deferred, commits (selected), evictions, commits minus evictions,
//     changed and same returns.
//   terminal facts: fact slots, distinct (relation, subject, object), duplicates.
// From report.json per document: termination, calls, seconds, first/last-call [right, wrong, missed], emitted and
// unjudged slots of the last call, capacity_deficit = max(0, trusted - slots at the stop) with trusted = first right +
// missed (a reading, gate_replacements 1); per arm the peak CUDA and host memory.
// Tier 3 also: first, last and growth-free (settled readout) F1 = 2R / (2R + W + M); fixed-target and re-matched gold
// log probability at the first and last gold calls, averaged over the gold targets finite in both arms (common targets),
// with each arm's finite-target count.
// Pairs: decide.mjs's bootstrap by canonical document (h107/report.mjs paired: 2000 resamples, seed 20261106, 95%
// percentile interval; per-document values as means over documents, F1 and target means as ratios of summed counts).
// Censoring: a document a deadline ended, or absent, is no prediction: never zero, never substituted; it leaves every
// pair and makes the verdict INCOMPLETE; completed pairs stay descriptive. So does a document whose share is undefined.
// Tier 2 verdict on the primary pairs (package minus parent): IMPLEMENTATION_CHECK_FAILED (a package patience stop or
// an exit outside natural_stop, capacity, call_cap, deadline), INCOMPLETE, SIGNATURE_SHOWN (share interval wholly
// below zero, no guardrail interval wholly adverse), SIGNATURE_WITH_HARM (wholly below, a guardrail wholly adverse),
// NO_EFFECT (the interval crosses zero), OPPOSITE (wholly above). Tier 3 runs only on SIGNATURE_SHOWN.
// Tier 3 verdict (gate_replacements 2): INCOMPLETE; EFFECT_WITHOUT_F1_HARM (share interval wholly below zero, last-call
// F1 interval not wholly below); EFFECT_WITH_F1_HARM (both wholly adverse); UNRESOLVED (share crosses zero); OPPOSITE
// (share wholly above). Right, wrong, missed, gold log probabilities, capacity_deficit and cost are stated beside it.
// Gold likelihood off (tier 2): mechanism-only, not D9 validation.
// usage: bun report.mjs ENTRY OUT --tier 2|3 [--result FILE]
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { paired } from '../h107/report.mjs';
import { byDocument } from '../h112/report.mjs';

// The archived decoders' patience (slot_born.rs:92 at 769ebc16); the package has none.
const ARCHIVED_PATIENCE = 2;
const NO_RELATION = 0, FIELDS = 5;
const EXITS = ['natural_stop', 'capacity', 'call_cap', 'deadline'];
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = path => existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
const lines = path => existsSync(path) ? readFileSync(path, 'utf8').split('\n').filter(l => l.startsWith('{'))
  .map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : [];
const sum = xs => xs.reduce((a, b) => a + b, 0);
const mean = xs => xs.length ? sum(xs) / xs.length : null;
const defined = xs => xs.filter(v => v !== null && v !== undefined);

export function terminalBurden(terminal) {
  const b = { slots: terminal.length, fact_realized: 0, fact_hidden: 0, empty_realized: 0, empty_hidden: 0 };
  for (const s of terminal) {
    if (s.draw.relation === NO_RELATION) { b.empty_realized += 1; b.empty_hidden += s.hidden[0] ? 1 : 0; }
    else { b.fact_realized += FIELDS; b.fact_hidden += s.hidden.filter(Boolean).length; }
  }
  b.realized = b.fact_realized + b.empty_realized; b.hidden = b.fact_hidden + b.empty_hidden;
  b.share = b.realized ? b.hidden / b.realized : null;
  return b;
}

export function stopReading(line, arm) {
  if (!line) return { exit: 'deadline', trigger: 'none by the deadline' };
  if (line.cap_terminal) return { exit: 'call_cap', trigger: 'call cap' };
  if (line.capacity_reached) return { exit: 'capacity', trigger: 'capacity' };
  if (arm === 'package') return { exit: 'natural_stop', trigger: line.lowest_hidden === null || line.lowest_hidden === undefined ? 'schedule, nothing hidden' : 'schedule' };
  return { exit: 'natural_stop', trigger: line.stalled >= ARCHIVED_PATIENCE ? 'patience' : 'c* = 0 and U < 1/2' };
}

export function trajectoryReading(openings, terminal, reveals, arm) {
  const calls = [...openings].sort((a, b) => a.call - b.call);
  const last = calls.at(-1);
  const stopLine = last && (last.terminal || last.cap_terminal || last.decision === 'NaturalStop') ? last : null;
  const zero = calls.filter(l => l.c_star === 0), first = zero[0] ?? null;
  const facts = terminal.filter(s => s.draw.relation !== NO_RELATION);
  const distinct = new Set(facts.map(s => JSON.stringify([s.draw.relation, s.draw.subject, s.draw.object]))).size;
  const commits = sum(reveals.map(r => r.selected.length)), evictions = sum(reveals.map(r => r.evicted.length));
  return {
    ...stopReading(stopLine, arm), patience_stop: Boolean(stopLine && stopLine.decision === 'NaturalStop' && stopLine.stalled >= ARCHIVED_PATIENCE),
    stop_call: stopLine?.call ?? null, calls_seen: calls.length, level_at_stop: stopLine?.level ?? null, lowest_hidden_at_stop: stopLine?.lowest_hidden ?? null,
    first_zero_cut_call: first?.call ?? null, zero_cut_calls: zero.length,
    positive_cuts_after_first_zero: first ? calls.filter(l => l.call > first.call && l.c_star > 0).length : 0,
    burden: stopLine ? terminalBurden(terminal) : null, slots_at_stop: stopLine ? terminal.length : null,
    candidates: sum(reveals.map(r => r.candidates)), deferred: sum(reveals.map(r => r.deferred)), commits, evictions,
    commits_minus_evictions: commits - evictions,
    returned_changed: sum(reveals.map(r => r.returned_changed ?? 0)), returned_same: sum(reveals.map(r => r.returned_same ?? 0)),
    fact_slots: facts.length, distinct_facts: distinct, duplicate_fact_slots: facts.length - distinct,
  };
}

const f1 = c => c ? [2 * c[0], 2 * c[0] + c[1] + c[2]] : null;
// Gold targets of one gold call keyed by entity triple: [fixed log p, re-matched log p], each finite or null.
const targets = call => new Map((call?.targets ?? []).map(t => [JSON.stringify(t.entity_triple),
  [Number.isFinite(t.fixed?.log_p) ? t.fixed.log_p : null, Number.isFinite(t.rematched?.log_p) ? t.rematched.log_p : null]]));

// One arm: { report, log } paths; ids the documents it was scheduled on.
export function armReading(paths, ids, arm) {
  const report = json(paths.report), log = lines(paths.log), groups = byDocument(log);
  const mode = report?.modes?.proposed_entities, documents = mode?.documents ?? [];
  const gold = new Map((mode?.loss_stages?.documents ?? []).map(d => [d.id, d.gold_likelihood ?? null]));
  const rows = new Map();
  for (const id of ids) {
    const d = documents.find(x => x.id === id) ?? null, group = groups.get(id) ?? { opening: [], terminal: [] };
    const reveals = log.filter(l => l.kind === 'reveal_call' && l.document === id);
    const ts = [...new Set(group.opening.map(l => l.trajectory))].sort((a, b) => a - b);
    const trajectories = ts.map(t => ({ trajectory: t, ...trajectoryReading(group.opening.filter(l => l.trajectory === t),
      group.terminal.filter(s => s.trajectory === t), reveals.filter(r => r.trajectory === t), arm) }));
    const steps = d?.diffusion?.steps ?? [], settled = d?.diffusion?.settled_steps ?? [];
    const firstCounts = steps[0]?.counts ?? null, lastCounts = steps.at(-1)?.counts ?? null, lastStep = steps.at(-1) ?? {};
    const trusted = firstCounts ? firstCounts[0] + firstCounts[2] : null;
    const termination = d?.diffusion?.termination ?? null;
    const shares = defined(trajectories.map(t => t.burden?.share));
    const at = f => mean(defined(trajectories.map(f)));
    const totals = key => sum(trajectories.map(t => t.burden?.[key] ?? 0));
    const goldCalls = gold.get(id)?.calls ?? [];
    rows.set(id, {
      id, reported: Boolean(d), termination, trajectories: trajectories.length,
      no_prediction: !d || termination === 'deadline' || trajectories.some(t => t.exit === 'deadline'),
      terminal_realized_field_share: mean(shares), defined_trajectories: shares.length,
      trajectories_without_realized_fields: trajectories.filter(t => t.burden && !t.burden.realized).map(t => t.trajectory),
      realized: totals('realized'), hidden: totals('hidden'), fact_realized: totals('fact_realized'), fact_hidden: totals('fact_hidden'),
      empty_realized: totals('empty_realized'), empty_hidden: totals('empty_hidden'),
      exits: count(trajectories.map(t => t.exit)), triggers: count(trajectories.map(t => t.trigger)),
      patience_stops: trajectories.filter(t => t.patience_stop).length,
      calls: d?.diffusion?.calls ?? null, slots_at_stop: at(t => t.slots_at_stop), trusted,
      capacity_deficit: trusted === null ? null : at(t => t.slots_at_stop === null ? null : Math.max(0, trusted - t.slots_at_stop)),
      first_zero_cut_call: at(t => t.first_zero_cut_call), zero_cut_calls: at(t => t.zero_cut_calls), positive_cuts_after_first_zero: at(t => t.positive_cuts_after_first_zero),
      candidates: at(t => t.candidates), deferred: at(t => t.deferred), commits: at(t => t.commits), evictions: at(t => t.evictions),
      commits_minus_evictions: at(t => t.commits_minus_evictions), returned_changed: at(t => t.returned_changed), returned_same: at(t => t.returned_same),
      fact_slots: sum(trajectories.map(t => t.fact_slots)), distinct_facts: sum(trajectories.map(t => t.distinct_facts)),
      duplicate_fact_slots: sum(trajectories.map(t => t.duplicate_fact_slots)),
      first: firstCounts, last: lastCounts, growth_free: settled[0]?.counts ?? null,
      emitted: lastStep.emitted_slots ?? null, unjudged: lastStep.unjudged_slots ?? null, seconds: d?.seconds ?? null,
      gold_first: goldCalls.length ? targets(goldCalls[0]) : null, gold_last: goldCalls.length ? targets(goldCalls.at(-1)) : null,
      gold_calls: goldCalls.map(c => c.call),
      per_trajectory: trajectories,
    });
  }
  return { rows, report_sha256: existsSync(paths.report) ? sha(readFileSync(paths.report)) : null,
    log_sha256: existsSync(paths.log) ? sha(readFileSync(paths.log)) : null,
    gold_likelihood: report?.gold_likelihood ?? null,
    memory: { peak_cuda_bytes: report?.memory?.cuda_allocator?.peak_committed_bytes ?? null, peak_rss_bytes: report?.memory?.host?.process_peak_rss_bytes ?? null } };
}

function count(xs) { const o = {}; for (const x of xs) o[x] = (o[x] ?? 0) + 1; return o; }

const MEANS = {
  terminal_realized_field_share: r => r.terminal_realized_field_share,
  last_call_right: r => r.last?.[0] ?? null, last_call_wrong: r => r.last?.[1] ?? null, last_call_missed: r => r.last?.[2] ?? null,
  unjudged_emitted_per_document: r => r.unjudged ?? 0,
  first_call_right: r => r.first?.[0] ?? null, first_call_wrong: r => r.first?.[1] ?? null, first_call_missed: r => r.first?.[2] ?? null,
  emitted: r => r.emitted ?? 0, capacity_deficit: r => r.capacity_deficit, calls: r => r.calls, slots_at_stop: r => r.slots_at_stop,
  commits_minus_evictions: r => r.commits_minus_evictions, returned_changed: r => r.returned_changed, returned_same: r => r.returned_same,
  candidates: r => r.candidates, deferred: r => r.deferred, seconds: r => r.seconds ?? 0,
};
const RATIOS = {
  fact_field_hidden_share: r => [r.fact_hidden, r.fact_realized], empty_field_hidden_share: r => [r.empty_hidden, r.empty_realized],
  duplicate_fact_slot_share: r => [r.duplicate_fact_slots, r.fact_slots],
};
const GOLD_RATIOS = { last_call_f1: r => f1(r.last), first_call_f1: r => f1(r.first), growth_free_f1: r => f1(r.growth_free) };
export const GUARD = { last_call_right: 'not_down', last_call_wrong: 'not_up', last_call_missed: 'not_up', unjudged_emitted_per_document: 'not_up' };

// Common finite targets of one gold call in both arms: [control sum, n, treatment sum, n] for fixed (0) or re-matched (1).
function common(c, t, which) {
  if (!c || !t) return null;
  const keys = [...c.keys()].filter(k => c.get(k)[which] !== null && t.get(k)?.[which] != null);
  return [sum(keys.map(k => c.get(k)[which])), keys.length, sum(keys.map(k => t.get(k)[which])), keys.length];
}

export function pairs(control, treatment, ids, gold) {
  const out = {};
  const usable = ids.filter(id => [control, treatment].every(a => { const r = a.rows.get(id); return r?.reported && !r.no_prediction && r.terminal_realized_field_share !== null; }));
  const row = id => [control.rows.get(id), treatment.rows.get(id)];
  for (const [name, f] of Object.entries(MEANS)) {
    const keep = usable.filter(id => row(id).every(r => f(r) !== null && f(r) !== undefined));
    out[name] = paired(new Map(keep.map(id => { const [c, t] = row(id); return [id, [f(c), 1, f(t), 1]]; })), false);
  }
  for (const [name, f] of Object.entries({ ...RATIOS, ...(gold ? GOLD_RATIOS : {}) })) {
    const keep = usable.filter(id => row(id).every(r => f(r) !== null));
    out[name] = paired(new Map(keep.map(id => { const [c, t] = row(id); return [id, [...f(c), ...f(t)]]; })), false);
  }
  if (gold) for (const [name, at, which] of [['first_call_fixed_gold_log_p_common_targets', 'gold_first', 0], ['last_call_fixed_gold_log_p_common_targets', 'gold_last', 0],
    ['first_call_rematched_gold_log_p_common_targets', 'gold_first', 1], ['last_call_rematched_gold_log_p_common_targets', 'gold_last', 1]]) {
    const keep = usable.map(id => [id, common(row(id)[0][at], row(id)[1][at], which)]).filter(([, v]) => v && v[1] > 0);
    out[name] = paired(new Map(keep), false);
  }
  return { documents: usable, intervals: out };
}

const wholly = (ci, d) => ci && (d === 'down' ? ci[1] < 0 : ci[0] > 0);
const adverse = intervals => Object.entries(GUARD).filter(([n, d]) => { const ci = intervals[n]?.ci95; return ci && (d === 'not_down' ? ci[1] < 0 : ci[0] > 0); }).map(([n]) => n);
const missing = (arms, ids) => ids.flatMap(id => Object.entries(arms).flatMap(([name, a]) => {
  const r = a.rows.get(id);
  return !r?.reported ? [`${name}: no report for ${id}`] : r.no_prediction ? [`${name}: ${id} has no prediction (deadline)`]
    : r.terminal_realized_field_share === null ? [`${name}: ${id} has no defined share`] : [];
}));
const table = (arms, ids) => ids.map(id => ({ id, ...Object.fromEntries(Object.entries(arms).map(([n, a]) => {
  const r = a.rows.get(id); if (!r) return [n, null];
  const { gold_first, gold_last, ...rest } = r;
  const finite = m => m ? { targets: m.size, fixed_finite: [...m.values()].filter(v => v[0] !== null).length, rematched_finite: [...m.values()].filter(v => v[1] !== null).length } : null;
  return [n, { ...rest, gold_first: finite(gold_first), gold_last: finite(gold_last) }];
})) }));

export function tier2(root) {
  const manifest = json(join(root, 'manifest.json'));
  if (!manifest) return { verdict: 'INCOMPLETE', problems: ['no manifest: the look stopped before it ended'] };
  const ids = manifest.documents;
  const run = json(join(root, 'package', 'run.json'));
  const arms = { package: armReading({ report: join(root, 'package', 'report.json'), log: join(root, 'package', 'eval.err') }, ids, 'package'),
    parent: armReading(manifest.parent, ids, 'parent'), h112: armReading(manifest.h112, ids, 'h112') };
  const problems = [];
  if (!run) problems.push('package: no run.json'); else if (run.timed_out) problems.push('package: timed out'); else if (run.exit !== 0) problems.push(`package: exit ${run.exit}`);
  for (const name of ['parent', 'h112']) for (const k of ['report', 'log'])
    if (arms[name][`${k}_sha256`] !== manifest[name][`${k}_sha256`]) problems.push(`${name}: ${k} sha256 ${arms[name][`${k}_sha256`]} is not the pinned ${manifest[name][`${k}_sha256`]}`);
  const packageRows = [...arms.package.rows.values()];
  const implementation = {
    package_patience_stops_zero: sum(packageRows.map(r => r.patience_stops)) === 0,
    package_exits_schedule_capacity_cap_or_deadline_only: packageRows.every(r => r.termination === null || EXITS.includes(r.termination))
      && packageRows.every(r => r.per_trajectory.every(t => EXITS.includes(t.exit))),
    package_terminations: count(packageRows.map(r => r.termination)),
  };
  const gaps = missing({ package: arms.package, parent: arms.parent }, ids);
  const primary = pairs(arms.parent, arms.package, ids, false), secondary = pairs(arms.h112, arms.package, ids, false);
  const share = primary.intervals.terminal_realized_field_share?.ci95, harm = adverse(primary.intervals);
  let verdict;
  if (!implementation.package_patience_stops_zero || !implementation.package_exits_schedule_capacity_cap_or_deadline_only) verdict = 'IMPLEMENTATION_CHECK_FAILED';
  else if (problems.length || gaps.length || !share) verdict = 'INCOMPLETE';
  else verdict = wholly(share, 'down') ? (harm.length ? 'SIGNATURE_WITH_HARM' : 'SIGNATURE_SHOWN') : wholly(share, 'up') ? 'OPPOSITE' : 'NO_EFFECT';
  return { verdict, harm, tier3_runs: verdict === 'SIGNATURE_SHOWN', implementation,
    label: 'mechanism-only (gold likelihood off), not D9 validation; parent and h112 arms cross-run (archived looks)',
    primary: { comparison: 'package minus parent', ...primary }, secondary: { comparison: 'package minus h112 (descriptive, cross-run)', ...secondary },
    incomplete_pairs: gaps, problems, run, manifest,
    arms: Object.fromEntries(Object.entries(arms).map(([n, a]) => [n, { report_sha256: a.report_sha256, log_sha256: a.log_sha256, gold_likelihood: a.gold_likelihood, memory: a.memory }])),
    documents: table(arms, ids) };
}

export function tier3(root) {
  const manifest = json(join(root, 'manifest.json'));
  if (!manifest) return { verdict: 'INCOMPLETE', problems: ['no manifest: the look stopped before it ended'] };
  const ids = manifest.documents, problems = [];
  const arms = Object.fromEntries(['package', 'parent'].map(n => [n, armReading({ report: join(root, n, 'report.json'), log: join(root, n, 'eval.err') }, ids, n)]));
  for (const n of ['package', 'parent']) {
    const run = json(join(root, n, 'run.json'));
    if (!run) problems.push(`${n}: no run.json`); else if (run.timed_out) problems.push(`${n}: timed out`); else if (run.exit !== 0) problems.push(`${n}: exit ${run.exit}`);
    if (arms[n].gold_likelihood !== 'measured') problems.push(`${n}: gold likelihood ${arms[n].gold_likelihood}`);
  }
  const gaps = missing(arms, ids);
  const result = pairs(arms.parent, arms.package, ids, true);
  const share = result.intervals.terminal_realized_field_share?.ci95, f1ci = result.intervals.last_call_f1?.ci95;
  let verdict;
  if (problems.length || gaps.length || !share || !f1ci) verdict = 'INCOMPLETE';
  else if (wholly(share, 'down')) verdict = f1ci[1] < 0 ? 'EFFECT_WITH_F1_HARM' : 'EFFECT_WITHOUT_F1_HARM';
  else verdict = wholly(share, 'up') ? 'OPPOSITE' : 'UNRESOLVED';
  const fixed = result.intervals.last_call_fixed_gold_log_p_common_targets?.ci95;
  return { verdict, guardrails_wholly_adverse: adverse(result.intervals), fixed_target_gold_log_p_wholly_lower: Boolean(fixed && fixed[1] < 0),
    label: 'gold likelihood measured; both arms in this look', comparison: 'package minus parent', ...result, incomplete_pairs: gaps, problems, manifest,
    arms: Object.fromEntries(Object.entries(arms).map(([n, a]) => [n, { report_sha256: a.report_sha256, log_sha256: a.log_sha256, gold_likelihood: a.gold_likelihood, memory: a.memory }])),
    documents: table(arms, ids) };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), value = name => { const i = args.indexOf(name); return i < 0 ? null : args[i + 1]; };
  const [entryPath, root] = args, tier = value('--tier');
  if (!entryPath || !root || !['2', '3'].includes(tier)) throw new Error('usage: report.mjs ENTRY OUT --tier 2|3 [--result FILE]');
  const entryBytes = readFileSync(entryPath);
  const result = { entry: JSON.parse(entryBytes).id, entry_sha256: sha(entryBytes), test: Number(tier) - 1, ...(tier === '2' ? tier2(root) : tier3(root)) };
  const text = JSON.stringify(result, null, 1) + '\n';
  if (value('--result')) writeFileSync(value('--result'), text);
  console.log(`H113 tests[${result.test}]: ${result.verdict}; ${result.label ?? ''}`);
  for (const [label, block] of tier === '2' ? [['primary', result.primary], ['secondary', result.secondary]] : [['package minus parent', result]])
    for (const [name, s] of Object.entries(block?.intervals ?? {})) if (s)
      console.log(`  ${label} ${name}: control ${s.control.toFixed(4)} treatment ${s.treatment.toFixed(4)} difference ${s.difference.toFixed(4)} [${s.ci95.map(x => x.toFixed(4)).join(', ')}] (${s.documents} documents)`);
  for (const p of [...(result.incomplete_pairs ?? []), ...(result.problems ?? [])]) console.log(`  problem: ${p}`);
}
