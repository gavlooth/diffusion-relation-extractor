#!/usr/bin/env bun
// H112 tests[1] report: the look's two arms (look.sh OUT) read as the entry registers them; nothing tuned after output.
// Inputs: OUT/manifest.json (rosters, the saved control log for Tartu), OUT/{treatment,control}/{run.json,report.json,eval.err}.
// Per arm, document and trajectory, from the DRE_COMPONENT_PROFILE=1 log (extract_opening and terminal_slot lines belong
// to the document of the next extract_readout line; a document cut by its deadline after its last readout leaves
// opening lines with no readout after them, so lines pending when a trajectory's call-0 opening line arrives after a
// later call of the same trajectory belong to the document of the last readout):
//   extract_opening, one per trajectory-call: n = slots - empty_mass (the circuit's expected filled slots), n-hat, mu,
//   c*, U, stalled, the decision. First c* = 0 call; the calls from there to the stop with U and stalled; n/slots by call.
//   The stop: the trajectory's terminal line: cap_terminal -> call cap; capacity_reached -> capacity; NaturalStop with
//   stalled >= FUTILITY_PATIENCE -> futility; other NaturalStop -> natural (c* = 0 and U < 1/2). No terminal line:
//   'none by the deadline'.
//   terminal_slot, one per slot at the stop: slots, fully revealed (no hidden flag) and fully hidden (all five) slots;
//   fact slots (the draw's endpoints non-null), distinct facts (relation, subject, object), duplicate fact slots.
//   capacity_deficit = max(0, trusted - slots at the stop), trusted = first call's right + missed.
// From report.json: termination, calls, first- and last-call [right, wrong, missed], emitted and unjudged, seconds.
// Document values are means over its trajectories; shares are ratios of sums over its trajectories.
// Censoring (tests[1].censoring): a control document ended by its deadline, or absent after a timeout, is right-censored:
// its slots and calls are lower bounds, its stop kind is 'none by the deadline', and it leaves every paired estimate
// (listed, never zeros): it is not a treatment success. Tartu's control is the saved H110 log (cross-run): table only.
// A treatment document ended by its deadline makes its pair not evaluable and fails prediction 1.
// Paired treatment minus control over the documents left, by decide.mjs's bootstrap (h107/report.mjs paired: 2000
// resamples, seed 20261106, 95% percentile interval; shares as ratios of summed counts). Verdict: INCOMPLETE if the
// treatment process failed or lacks a document, or no pair is left; NOT_EVALUABLE if a treatment document hit its
// deadline; else per signature metric up (interval above zero), down (below) or unresolved: SIGNATURE_SHOWN if both
// are up, NO_EFFECT if both are unresolved, else MIXED. Harm: a guardrail interval wholly adverse, beside it.
// Gold likelihood off: mechanism-only, not D9 validation.
// usage: bun report.mjs ENTRY OUT --tier 2 [--result FILE]
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { paired } from '../h107/report.mjs';

// rust/crates/dre-relations/src/slot_born.rs:92: a row whose answer has not improved for this many passes stops.
const FUTILITY_PATIENCE = 2;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = path => existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
const lines = path => existsSync(path) ? readFileSync(path, 'utf8').split('\n').filter(l => l.startsWith('{'))
  .map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : [];
const sum = xs => xs.reduce((a, b) => a + b, 0);
const mean = xs => xs.length ? sum(xs) / xs.length : null;

// Log lines grouped by document: extract_opening and terminal_slot lines go to the next extract_readout's document;
// lines still pending when the next document's first call begins (a trajectory's opening line at call 0 while a later
// call of that trajectory is pending) go to the last readout's document.
export function byDocument(log) {
  const documents = new Map(); let pending = { opening: [], terminal: [] }, last = null;
  const flush = id => {
    const d = documents.get(id) ?? { opening: [], terminal: [] };
    d.opening.push(...pending.opening); d.terminal.push(...pending.terminal);
    documents.set(id, d); pending = { opening: [], terminal: [] };
  };
  for (const l of log) {
    if (l.kind === 'extract_opening') {
      if (l.call === 0 && last !== null && pending.opening.some(p => p.trajectory === l.trajectory && p.call > 0)) flush(last);
      pending.opening.push(l);
    } else if (l.kind === 'terminal_slot') pending.terminal.push(l);
    else if (l.kind === 'extract_readout') { flush(l.document); last = l.document; }
  }
  return documents;
}

export function stopKind(line) {
  if (!line) return 'none by the deadline';
  if (line.cap_terminal) return 'call_cap';
  if (line.capacity_reached && (line.terminal || line.decision === 'NaturalStop')) return 'capacity';
  if (line.decision === 'NaturalStop') return line.stalled >= FUTILITY_PATIENCE ? 'futility' : 'natural';
  return 'none by the deadline';
}

const fact = s => s.draw && s.draw.subject?.[0] !== null && s.draw.subject?.[0] !== undefined && s.draw.object?.[0] !== null && s.draw.object?.[0] !== undefined;

export function trajectoryReading(openings, terminal) {
  const calls = [...openings].sort((a, b) => a.call - b.call);
  const last = calls[calls.length - 1];
  const stop = last && (last.terminal || last.cap_terminal || last.decision === 'NaturalStop') ? last : null;
  const ceased = calls.find(l => l.c_star === 0) ?? null;
  const facts = terminal.filter(fact), distinct = new Set(facts.map(s => JSON.stringify([s.draw.relation, s.draw.subject, s.draw.object])));
  return {
    kind: stopKind(stop), stop_call: stop?.call ?? null, calls_seen: calls.length, last_call_seen: last?.call ?? null,
    first_cease_call: ceased?.call ?? null,
    ceased_before_futility: ceased !== null && (stopKind(stop) !== 'futility' || ceased.call < stop.call),
    after_cease: ceased ? calls.filter(l => l.call >= ceased.call).map(l => ({ call: l.call, u: l.u, stalled: l.stalled, c_star: l.c_star, decision: l.decision })) : [],
    by_call: calls.map(l => ({ call: l.call, slots: l.slots, n: l.slots - l.empty_mass, n_hat: l.n_hat, mu: l.mu, c_star: l.c_star, p_zero: l.p_zero,
      n_per_slot: l.slots ? (l.slots - l.empty_mass) / l.slots : null })),
    n_at_stop: stop ? stop.slots - stop.empty_mass : null, n_hat_at_stop: stop?.n_hat ?? null,
    openings: sum(calls.map(l => l.newborns ?? 0)),
    slots_at_stop: stop ? terminal.length : null,
    fully_revealed: terminal.filter(s => s.hidden.every(h => !h)).length, fully_hidden: terminal.filter(s => s.hidden.every(Boolean)).length,
    fact_slots: facts.length, distinct_facts: distinct.size, duplicate_fact_slots: facts.length - distinct.size,
  };
}

// One arm's document rows. `saved` maps a document to a log read in place of this arm's (cross-run, table only).
export function armReading(dir, pinned, saved = {}, trustedFrom = new Map()) {
  const run = json(join(dir, 'run.json')), report = json(join(dir, 'report.json'));
  const groups = byDocument(lines(join(dir, 'eval.err')));
  const savedGroups = Object.fromEntries(Object.entries(saved).map(([id, path]) => [id, byDocument(lines(path)).get(id) ?? { opening: [], terminal: [] }]));
  const problems = [];
  if (pinned.length) {
    if (!run) problems.push('no run.json');
    else if (run.timed_out) problems.push('timed out');
    else if (run.exit !== 0) problems.push(`exit ${run.exit}`);
  }
  const documents = report?.modes?.proposed_entities?.documents ?? [];
  const rows = new Map();
  for (const id of [...pinned, ...Object.keys(saved)]) {
    const cross = id in saved, d = cross ? null : documents.find(x => x.id === id);
    const group = cross ? savedGroups[id] : groups.get(id) ?? { opening: [], terminal: [] };
    const ids = [...new Set(group.opening.map(l => l.trajectory))].sort((a, b) => a - b);
    const trajectories = ids.map(t => ({ trajectory: t, ...trajectoryReading(group.opening.filter(l => l.trajectory === t), group.terminal.filter(s => s.trajectory === t)) }));
    const dsteps = d?.diffusion?.steps ?? [];
    const first = dsteps[0]?.counts ?? null, last = dsteps[dsteps.length - 1]?.counts ?? null, lastStep = dsteps[dsteps.length - 1] ?? {};
    const trusted = first ? first[0] + first[2] : trustedFrom.get(id) ?? null;
    const termination = d?.diffusion?.termination ?? null;
    const censored = cross || !d || termination === 'deadline' || trajectories.some(t => t.kind === 'none by the deadline');
    const stops = {}; for (const t of trajectories) stops[t.kind] = (stops[t.kind] ?? 0) + 1;
    const at = f => mean(trajectories.map(f).filter(v => v !== null));
    rows.set(id, {
      id, cross_run: cross, reported: Boolean(d), termination, censored, trajectories: trajectories.length, trusted, stops,
      calls: d?.diffusion?.calls ?? Math.max(-1, ...trajectories.map(t => t.last_call_seen ?? -1)) + 1,
      slots_at_stop: at(t => t.slots_at_stop ?? t.by_call.at(-1)?.slots ?? null),
      capacity_deficit: trusted === null ? null : at(t => Math.max(0, trusted - (t.slots_at_stop ?? t.by_call.at(-1)?.slots ?? 0))),
      n_at_stop: at(t => t.n_at_stop), n_hat_at_stop: at(t => t.n_hat_at_stop), openings: at(t => t.openings),
      first_cease_call: at(t => t.first_cease_call), never_ceased: trajectories.filter(t => t.first_cease_call === null).length,
      ceased_before_futility: trajectories.filter(t => t.ceased_before_futility).length,
      calls_from_cease_to_stop: at(t => t.first_cease_call !== null && t.stop_call !== null ? t.stop_call - t.first_cease_call : null),
      natural: trajectories.filter(t => t.kind === 'natural').length,
      slots: sum(trajectories.map(t => t.slots_at_stop ?? 0)), fully_revealed: sum(trajectories.map(t => t.fully_revealed)),
      fully_hidden: sum(trajectories.map(t => t.fully_hidden)), fact_slots: sum(trajectories.map(t => t.fact_slots)),
      distinct_facts: sum(trajectories.map(t => t.distinct_facts)), duplicate_fact_slots: sum(trajectories.map(t => t.duplicate_fact_slots)),
      first, last, emitted: lastStep.emitted_slots ?? null, unjudged: lastStep.unjudged_slots ?? null, seconds: d?.seconds ?? null,
      per_trajectory: trajectories,
    });
  }
  return { run, problems, rows, gold_likelihood: report?.modes?.proposed_entities?.gold_likelihood ?? null };
}

const share = (n, d) => d ? n / d : null;
const PER_DOCUMENT = { last_call_right: r => r.last[0], last_call_wrong: r => r.last[1], last_call_missed: r => r.last[2],
  unjudged_emitted_per_document: r => r.unjudged ?? 0, first_call_right: r => r.first[0], first_call_wrong: r => r.first[1], first_call_missed: r => r.first[2],
  slots_at_stop: r => r.slots_at_stop, capacity_deficit: r => r.capacity_deficit, calls: r => r.calls, seconds: r => r.seconds ?? 0 };
const RATIOS = { trajectory_natural_stop_share: r => [r.natural, r.trajectories], terminal_fully_revealed_slot_share: r => [r.fully_revealed, r.slots],
  terminal_fully_hidden_slot_share: r => [r.fully_hidden, r.slots], duplicate_fact_slot_share: r => [r.duplicate_fact_slots, r.fact_slots] };
const SIGNATURE = ['trajectory_natural_stop_share', 'terminal_fully_revealed_slot_share'];
const GUARD = { last_call_right: 'not_down', last_call_wrong: 'not_up', last_call_missed: 'not_up', unjudged_emitted_per_document: 'not_up',
  duplicate_fact_slot_share: 'not_up' };

export function tier2(root) {
  const manifest = json(join(root, 'manifest.json'));
  if (!manifest) return { verdict: 'INCOMPLETE', problems: ['no manifest: the look stopped before its arms ended'] };
  const treatment = armReading(join(root, 'treatment'), manifest.treatment_documents);
  const trusted = new Map([...treatment.rows].map(([id, r]) => [id, r.trusted]));
  const control = armReading(join(root, 'control'), manifest.control_documents, manifest.control_saved ?? {}, trusted);
  const problems = [...treatment.problems.map(p => `treatment: ${p}`), ...control.problems.map(p => `control: ${p}`)];
  for (const id of manifest.treatment_documents) if (!treatment.rows.get(id)?.reported) problems.push(`treatment: no report for ${id}`);
  const treatmentDeadline = manifest.treatment_documents.filter(id => treatment.rows.get(id)?.censored);
  const censored = [...control.rows.values()].filter(r => r.censored).map(r => ({ id: r.id, cross_run: r.cross_run, termination: r.termination,
    slots_at_stop_lower_bound: r.slots_at_stop, calls_lower_bound: r.calls }));
  const ids = manifest.treatment_documents.filter(id => treatment.rows.get(id)?.reported && !treatment.rows.get(id).censored
    && control.rows.get(id)?.reported && !control.rows.get(id).censored);
  const intervals = {};
  for (const [name, f] of Object.entries(PER_DOCUMENT))
    intervals[name] = paired(new Map(ids.map(id => [id, [f(control.rows.get(id)), 1, f(treatment.rows.get(id)), 1]])), false);
  for (const [name, f] of Object.entries(RATIOS))
    intervals[name] = paired(new Map(ids.map(id => { const c = f(control.rows.get(id)), t = f(treatment.rows.get(id)); return [id, [c[0], c[1], t[0], t[1]]]; })), false);
  const direction = ci => !ci ? null : ci[0] > 0 ? 'up' : ci[1] < 0 ? 'down' : 'unresolved';
  const signature = Object.fromEntries(SIGNATURE.map(name => [name, direction(intervals[name]?.ci95)]));
  const harm = Object.entries(GUARD).filter(([name, d]) => { const ci = intervals[name]?.ci95; return ci && (d === 'not_down' ? ci[1] < 0 : ci[0] > 0); }).map(([name]) => name);
  const all = [...treatment.rows.values()].flatMap(r => r.per_trajectory);
  const implementation = { trajectory_openings_ceased_before_futility_share: share(all.filter(t => t.ceased_before_futility).length, all.length),
    slots_at_stop_per_document: Object.fromEntries([...treatment.rows].map(([id, r]) => [id, { treatment: r.slots_at_stop, control: control.rows.get(id)?.slots_at_stop ?? null }])) };
  let verdict;
  if (problems.some(p => p.startsWith('treatment'))) verdict = 'INCOMPLETE';
  else if (treatmentDeadline.length) verdict = 'NOT_EVALUABLE';
  else if (!ids.length) verdict = 'INCOMPLETE';
  else verdict = SIGNATURE.every(n => signature[n] === 'up') ? 'SIGNATURE_SHOWN' : SIGNATURE.every(n => signature[n] === 'unresolved') ? 'NO_EFFECT' : 'MIXED';
  const table = manifest.treatment_documents.map(id => ({ id, treatment: treatment.rows.get(id) ?? null, control: control.rows.get(id) ?? null }));
  return { verdict, signature, harm: ['INCOMPLETE', 'NOT_EVALUABLE'].includes(verdict) ? null : harm, paired_documents: ids, censored,
    treatment_deadline_documents: treatmentDeadline, prediction_1_failed_by_deadline: treatmentDeadline.length > 0, implementation,
    label: treatment.gold_likelihood === 'measured' && control.gold_likelihood === 'measured' ? 'gold likelihood measured'
      : 'mechanism-only (gold likelihood off), not D9 validation',
    manifest, runs: { treatment: treatment.run, control: control.run }, problems, documents: table, intervals };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), value = name => { const i = args.indexOf(name); return i < 0 ? null : args[i + 1]; };
  const [entryPath, root] = args;
  if (!entryPath || !root || value('--tier') !== '2') throw new Error('usage: report.mjs ENTRY OUT --tier 2 [--result FILE]');
  const entryBytes = readFileSync(entryPath);
  const result = { entry: JSON.parse(entryBytes).id, entry_sha256: sha(entryBytes), test: 1, ...tier2(root) };
  const text = JSON.stringify(result, null, 1) + '\n';
  if (value('--result')) writeFileSync(value('--result'), text);
  console.log(`H112 tests[1]: ${result.verdict}${result.harm?.length ? `; harm: ${result.harm.join(', ')}` : ''}; ${result.label}`);
  for (const [name, s] of Object.entries(result.intervals ?? {})) if (s)
    console.log(`  ${name}: control ${s.control.toFixed(4)} treatment ${s.treatment.toFixed(4)} difference ${s.difference.toFixed(4)} [${s.ci95.map(x => x.toFixed(4)).join(', ')}] (${s.documents} documents)`);
  for (const c of result.censored ?? []) console.log(`  censored control: ${c.id}${c.cross_run ? ' (saved H110 log, table only)' : ''}`);
  for (const p of result.problems ?? []) console.log(`  problem: ${p}`);
}
