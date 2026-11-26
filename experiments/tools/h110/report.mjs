#!/usr/bin/env bun
// H110 tests[1] report: the look's two arms (look.sh OUT) read as the entry registers them; nothing tuned after output.
// Inputs: OUT/manifest.json (the pinned roster), OUT/{treatment,control}/{run.json,report.json,eval.err}.
// Per arm and document (trajectories averaged within document; a document's trajectories = its first step's count):
//   From reveal_call lines (one per nonterminal trajectory-call; DRE_COMPONENT_PROFILE=1): held predictions H with
//   their held-row scores, the selected candidates S with their confidences, the evicted fields E. Survivors =
//   the held fields in the first |H| places of H ∪ S ranked by descending score, held first at equal score, then
//   field order (slot, field); a null score is -inf. Avoidable evictions = |E ∩ survivors|. In the treatment E must
//   equal H minus the survivors on every call (an oracle mismatch otherwise). Commits = |S|, deferrals, re-masks =
//   |E|, changed/same returns, net reveal = commits - re-masks, and the nonterminal trajectory-calls (denominator).
//   From terminal_slot lines (each trajectory's last call; assigned to the document of the next extract_readout):
//   slots at the stop, slots fully hidden (all five flags) and fully revealed (none).
//   From report.json: stop kinds (natural, futility, call cap, capacity), births (openings), calls, first-, last- and
//   growth-free (settled) call [right, wrong, missed] and F1 = 2R / (2R + W + M), last-call emitted, judged
//   (right + wrong + mixed slots) and unjudged slots, seconds.
// Paired treatment minus control over documents present in both arms, by decide.mjs's bootstrap (h107/report.mjs
// paired: 2000 resamples, seed 20261106, 95% percentile interval; per-document metrics as means over documents,
// shares as ratios of summed counts). Decision (tests[1]): INCOMPLETE if an arm timed out, failed, or misses a pinned
// document; else TREATMENT_ORACLE_MISMATCH if any treatment call's eviction set differs from the oracle; else
// NO_OBSERVED_AVOIDABLE_EVICTION if both arms have none; else SIGNATURE_SHOWN if the avoidable-evictions interval
// lies wholly below zero, otherwise UNRESOLVED. Any guardrail interval wholly adverse is reported as harm beside it.
// Gold likelihood off: mechanism-only, not D9 validation.
// usage: bun report.mjs ENTRY OUT --tier 2 [--result FILE]
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { paired } from '../h107/report.mjs';

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = path => existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
const lines = path => existsSync(path) ? readFileSync(path, 'utf8').split('\n').filter(l => l.startsWith('{'))
  .map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : [];
const sum = xs => xs.reduce((a, b) => a + b, 0);
const key = f => `${f[0]},${f[1]}`;
const score = s => s === null || s === undefined ? -Infinity : s;

// The held fields that keep their places against the selected candidates.
export function survivors(held, selected) {
  const ranked = [...held.map(([s, f, v]) => ({ v: score(v), held: true, slot: s, field: f })),
    ...selected.map(([s, f, v]) => ({ v: score(v), held: false, slot: s, field: f }))];
  // Descending score (equal infinite scores compare equal), then held first, then field order.
  const byScore = (a, b) => a.v === b.v ? 0 : b.v - a.v;
  ranked.sort((a, b) => byScore(a, b) || (Number(b.held) - Number(a.held)) || (a.slot - b.slot) || (a.field - b.field));
  return new Set(ranked.slice(0, held.length).filter(r => r.held).map(r => key([r.slot, r.field])));
}

export function callReading(line) {
  const keep = survivors(line.held, line.selected);
  const evicted = new Set(line.evicted.map(key));
  const oracleEvicted = new Set(line.held.map(h => key(h)).filter(k => !keep.has(k)));
  const avoidable = [...evicted].filter(k => keep.has(k)).length;
  const mismatch = evicted.size !== oracleEvicted.size || [...evicted].some(k => !oracleEvicted.has(k));
  return { avoidable, mismatch, commits: line.selected.length, deferrals: line.deferred, remasks: evicted.size,
    returned_changed: line.returned_changed, returned_same: line.returned_same };
}

const f1 = c => c ? (2 * c[0] + c[1] + c[2] === 0 ? 0 : 2 * c[0] / (2 * c[0] + c[1] + c[2])) : null;

export function armReading(dir, pinned) {
  const run = json(join(dir, 'run.json')), report = json(join(dir, 'report.json')), log = lines(join(dir, 'eval.err'));
  const problems = [];
  if (!run) problems.push('no run.json');
  else if (run.timed_out) problems.push('timed out');
  else if (run.exit !== 0) problems.push(`exit ${run.exit}`);
  const documents = report?.modes?.proposed_entities?.documents ?? [];
  // terminal_slot lines belong to the document of the next extract_readout line.
  const terminal = new Map(); let pending = [];
  for (const l of log) {
    if (l.kind === 'terminal_slot') pending.push(l);
    else if (l.kind === 'extract_readout') { if (pending.length) { terminal.set(l.document, [...(terminal.get(l.document) ?? []), ...pending]); pending = []; } }
  }
  const rows = new Map();
  for (const id of pinned) {
    const d = documents.find(x => x.id === id);
    if (!d) { problems.push(`no report for ${id}`); continue; }
    const steps = d.refinement?.steps ?? [], diffusion = d.diffusion ?? {}, dsteps = diffusion.steps ?? [];
    const trajectories = steps[0]?.trajectories ?? 0;
    const calls = log.filter(l => l.kind === 'reveal_call' && l.document === id).map(callReading);
    const total = k => sum(calls.map(c => c[k]));
    const perTrajectory = k => trajectories ? total(k) / trajectories : 0;
    const slots = terminal.get(id) ?? [];
    const byTrajectory = new Map();
    for (const s of slots) { const k = `${s.row},${s.trajectory}`; byTrajectory.set(k, [...(byTrajectory.get(k) ?? []), s]); }
    const stopSlots = [...byTrajectory.values()];
    const mean = f => stopSlots.length ? sum(stopSlots.map(f)) / stopSlots.length : 0;
    const first = dsteps[0]?.counts ?? null, last = dsteps[dsteps.length - 1]?.counts ?? null;
    const lastStep = dsteps[dsteps.length - 1] ?? {};
    const settled = diffusion.settled_steps?.[0]?.counts ?? null;
    rows.set(id, {
      id, trajectories, termination: diffusion.termination ?? null, calls: diffusion.calls ?? steps.length,
      trajectory_calls: calls.length, trajectory_calls_per_trajectory: trajectories ? calls.length / trajectories : 0,
      avoidable: perTrajectory('avoidable'), avoidable_total: total('avoidable'), oracle_mismatches: calls.filter(c => c.mismatch).length,
      commits: perTrajectory('commits'), deferrals: perTrajectory('deferrals'), remasks: perTrajectory('remasks'),
      returned_changed: perTrajectory('returned_changed'), returned_same: perTrajectory('returned_same'),
      net_reveals: perTrajectory('commits') - perTrajectory('remasks'),
      stop_trajectories: stopSlots.length,
      slots_at_stop: mean(t => t.length), fully_hidden_at_stop: mean(t => t.filter(s => s.hidden.every(Boolean)).length),
      fully_revealed_at_stop: mean(t => t.filter(s => s.hidden.every(h => !h)).length),
      stops: { natural: sum(steps.map(s => s.natural_stops ?? 0)), futility: sum(steps.map(s => s.futility_stops ?? 0)),
        call_cap: sum(steps.map(s => s.call_caps ?? 0)), capacity: sum(steps.map(s => s.capacity_exits ?? 0)) },
      births: sum(steps.map(s => s.openings ?? 0)) / (trajectories || 1),
      first, last, settled, first_f1: f1(first), last_f1: f1(last), settled_f1: f1(settled),
      emitted: lastStep.emitted_slots ?? null, judged: (lastStep.right_slots ?? 0) + (lastStep.wrong_slots ?? 0) + (lastStep.mixed_slots ?? 0),
      unjudged: lastStep.unjudged_slots ?? null, seconds: d.seconds ?? null,
    });
  }
  return { run, problems, rows, gold_likelihood: report?.modes?.proposed_entities?.gold_likelihood ?? null };
}

const PER_DOCUMENT = { avoidable_held_evictions_per_document: r => r.avoidable, last_call_right: r => r.last?.[0] ?? 0,
  last_call_wrong: r => r.last?.[1] ?? 0, last_call_missed: r => r.last?.[2] ?? 0, unjudged_emitted_per_document: r => r.unjudged ?? 0,
  commits_per_trajectory: r => r.commits, remasks_per_trajectory: r => r.remasks, deferrals_per_trajectory: r => r.deferrals,
  net_reveals_per_trajectory: r => r.net_reveals, calls: r => r.calls, slots_at_stop: r => r.slots_at_stop, births: r => r.births, seconds: r => r.seconds ?? 0 };
const RATIOS = { terminal_fully_hidden_slot_share: r => [r.fully_hidden_at_stop, r.slots_at_stop],
  terminal_fully_revealed_slot_share: r => [r.fully_revealed_at_stop, r.slots_at_stop],
  net_reveal_per_trajectory_call: r => [r.net_reveals, r.trajectory_calls_per_trajectory],
  first_call_f1: r => [2 * (r.first?.[0] ?? 0), sum(r.first ?? [0]) + (r.first?.[0] ?? 0)],
  last_call_f1: r => [2 * (r.last?.[0] ?? 0), sum(r.last ?? [0]) + (r.last?.[0] ?? 0)],
  growth_free_f1: r => [2 * (r.settled?.[0] ?? 0), sum(r.settled ?? [0]) + (r.settled?.[0] ?? 0)] };

export function tier2(root) {
  const manifest = json(join(root, 'manifest.json'));
  if (!manifest) return { verdict: 'INCOMPLETE', problems: ['no manifest: nothing started'] };
  const pinned = manifest.pinned;
  const arms = { treatment: armReading(join(root, 'treatment'), pinned), control: armReading(join(root, 'control'), pinned) };
  const problems = [...arms.treatment.problems.map(p => `treatment: ${p}`), ...arms.control.problems.map(p => `control: ${p}`)];
  const ids = pinned.filter(id => arms.treatment.rows.has(id) && arms.control.rows.has(id));
  const table = ids.map(id => ({ id, treatment: arms.treatment.rows.get(id), control: arms.control.rows.get(id) }));
  const intervals = {};
  for (const [name, f] of Object.entries(PER_DOCUMENT)) {
    const rows = new Map(ids.map(id => [id, [f(arms.control.rows.get(id)), 1, f(arms.treatment.rows.get(id)), 1]]));
    intervals[name] = paired(rows, false);
  }
  for (const [name, f] of Object.entries(RATIOS)) {
    const rows = new Map(ids.map(id => { const c = f(arms.control.rows.get(id)), t = f(arms.treatment.rows.get(id)); return [id, [c[0], c[1], t[0], t[1]]]; }));
    intervals[name] = paired(rows, false);
  }
  const mismatches = sum(ids.map(id => arms.treatment.rows.get(id).oracle_mismatches));
  const guard = { last_call_right: 'not_down', last_call_wrong: 'not_up', last_call_missed: 'not_up', unjudged_emitted_per_document: 'not_up',
    terminal_fully_hidden_slot_share: 'not_up' };
  const harm = Object.entries(guard).filter(([name, direction]) => { const ci = intervals[name]?.ci95;
    return ci && (direction === 'not_down' ? ci[1] < 0 : ci[0] > 0); }).map(([name]) => name);
  const signature = intervals.avoidable_held_evictions_per_document;
  const totals = arm => sum(ids.map(id => arms[arm].rows.get(id).avoidable_total));
  let verdict;
  if (problems.length || ids.length !== pinned.length || !ids.length) verdict = 'INCOMPLETE';
  else if (mismatches) verdict = 'TREATMENT_ORACLE_MISMATCH';
  else if (totals('treatment') === 0 && totals('control') === 0) verdict = 'NO_OBSERVED_AVOIDABLE_EVICTION';
  else verdict = signature?.ci95?.[1] < 0 ? 'SIGNATURE_SHOWN' : 'UNRESOLVED';
  return { verdict, harm: verdict === 'INCOMPLETE' ? null : harm, oracle_mismatches: mismatches,
    avoidable_totals: { treatment: totals('treatment'), control: totals('control') },
    label: arms.treatment.gold_likelihood === 'measured' && arms.control.gold_likelihood === 'measured' ? 'gold likelihood measured'
      : 'mechanism-only (gold likelihood off), not D9 validation',
    manifest, runs: { treatment: arms.treatment.run, control: arms.control.run }, problems, documents: table, intervals };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), value = name => { const i = args.indexOf(name); return i < 0 ? null : args[i + 1]; };
  const [entryPath, root] = args;
  if (!entryPath || !root || value('--tier') !== '2') throw new Error('usage: report.mjs ENTRY OUT --tier 2 [--result FILE]');
  const entryBytes = readFileSync(entryPath);
  const result = { entry: JSON.parse(entryBytes).id, entry_sha256: sha(entryBytes), test: 1, ...tier2(root) };
  const text = JSON.stringify(result, null, 1) + '\n';
  if (value('--result')) writeFileSync(value('--result'), text);
  console.log(`H110 tests[1]: ${result.verdict}${result.harm?.length ? `; harm: ${result.harm.join(', ')}` : ''}; ${result.label}`);
  for (const [name, s] of Object.entries(result.intervals ?? {})) if (s)
    console.log(`  ${name}: control ${s.control.toFixed(4)} treatment ${s.treatment.toFixed(4)} difference ${s.difference.toFixed(4)} [${s.ci95.map(x => x.toFixed(4)).join(', ')}] (${s.documents} documents)`);
  for (const p of result.problems ?? []) console.log(`  problem: ${p}`);
}
