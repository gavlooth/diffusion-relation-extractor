#!/usr/bin/env bun
// H107 tests[2] report, candidate 1 against control at fixed final-A (run.sh outputs under OUT_ROOT). Every reading
// is computed as the entry writes it; nothing here is tuned after seeing output.
//
// Inputs (all pinned in PINS, hashes checked): shards.json and roster.json of the decision set; the validation
//   records and the trusted inventory (judging pooled facts); H105's four chunk reports (the reproduction check).
// Arms: control-decision, candidate-decision, control_seed4-decision (sensitivity only), control-cohort and
//   candidate-cohort (the 20 seen documents: reproduction and description only), replay_control-decision and
//   replay_candidate-decision (control's terminal frames through each binary's circuit).
// Admission of a shard (exactly one per roster document): run.json exit 0; report.json with one document whose
//   record_sha256 is the shard's; gold likelihood measured; model sha256 pinned; provenance (binary sha256 and source
//   commit, bundle model and config sha256, deadline map and inventory sha256, environment, arguments) as registered.
//   An arm with a shard unrun (budget pause), cut off or not admitted is unfinished: its comparisons are NOT_MEASURED;
//   a budget-stopped arm leaves the completed arms valid.
// Per document (deployment accounting: a deadline document scores its last completed readout, a document without a
//   readout scores [0, 0, missed]): first-call and last-call distinct right/wrong/missed (diffusion.steps[0], [-1]);
//   deadline and no-readout outcomes; drawn = terminal slots with draw.relation != 0 over the four trajectories;
//   pooled legal and emitted facts of the last extract_readout line, judged strictly (offline.mjs judge: right,
//   wrong, mixed = judged; unmapped = a span on no entity; distinct gold covered); seconds, frame-save milliseconds
//   (terminal_frame lines) and seconds without them; calls; slots at the last call; the component profile's seconds
//   of the circuit pass, draw and content pass; peak CUDA memory of the shard's process; GPU minutes.
// Quality (treatment minus control, paired by canonical document, decide.mjs's bootstrap: 2000 resamples, seed
//   20261106, 95% percentile interval, counts summed before ratios):
//   signature  last_call_f1 = 2R / (2R + W + M); last_call_distinct_right = R (additive);
//   guardrails last_call_rematched_gold_log_p_common_targets: the last call's re-matched log P averaged over gold
//              targets (entity triples) re-matched with a finite log P in both arms; last_call_assigned_gold_fraction:
//              re-matched targets over gold targets at the last call.
//   Outcome: BEATS (both signature intervals wholly above zero, no guardrail interval wholly below zero), else DOWN (a
//   signature interval wholly below zero), else GUARDRAIL_DOWN (signatures above, a guardrail wholly below), else
//   UNRESOLVED (a signature interval spans zero).
// Presence (T2_per_candidate): on control's decision documents that reached no deadline and returned a readout, at
//   every terminal slot whose relation is hidden and whose temperature-1 law has P1(E) < 1/2: per document the mean of
//   P_control(E) - P_candidate(E) from the two replays of the same frame; the interval is the bootstrap of the mean
//   over documents with such slots (same constants). Frame checks (any failure: presence NOT_MEASURED): every control
//   terminal trajectory in exactly one frame; each replay's slots are exactly the logged terminal slots; control's
//   replay reproduces the logged law and the logged temperature-1 law within 1e-6, and the hidden flag; both replays
//   exit 0. No eligible slot: NOT_MEASURED.
// Validity (T2_validity; any failure: NOT_MEASURED for the verdict): control and candidate decision arms admitted on
//   exactly the 47; control-cohort admitted on exactly the 20 and reproducing H105 per document (first- and last-call
//   right/wrong/missed exactly; first- and last-call fixed-target and re-matched log P sums within relative 1e-5).
// Verdict precedence: NOT_MEASURED, then KILLED (presence interval not wholly above zero), then SURVIVES. Quality is
//   reported beside it and never changes it. Seed 4 minus seed 20261015 and every cohort number are reported only.
// Usage: bun experiments/tools/h107/report.mjs ENTRY OUT_ROOT --tier 2 --pins PINS [--result FILE]
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, percentile, randomGenerator } from '../decide.mjs';
import { score } from './offline.mjs';

export const SIZES = { decision: 47, cohort: 20 };
export const FLAGS = '--max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents 1';
const PARITY = 1e-6, REPRODUCTION = 1e-5, ANSWER = 0.5, NO_RELATION = 0;
const BASE_ENVIRONMENT = 'CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1';
const PROFILE = ['extract_call_pass', 'extract_call_draw', 'extract_content_pass', 'extract_gold_measurement'];
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const json = path => existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
const lines = path => existsSync(path) ? readFileSync(path, 'utf8').split('\n').filter(l => l.startsWith('{')).map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : [];
const pad = i => String(i).padStart(2, '0');
const sum = xs => xs.reduce((a, b) => a + b, 0);

// decide.mjs's paired document bootstrap over per-document [control numerator, control denominator, treatment
// numerator, treatment denominator]; additive metrics use the numerators alone.
export function paired(rows, additive) {
  const keys = [...rows.keys()].sort();
  if (!keys.length) return null;
  const parts = keys.map(k => rows.get(k));
  const value = (n, d) => additive ? n : d === 0 ? 0 : n / d;
  const totals = parts.reduce((t, p) => t.map((x, i) => x + p[i]), [0, 0, 0, 0]);
  const random = randomGenerator(BOOTSTRAP_SEED), draws = new Array(BOOTSTRAP_RESAMPLES);
  for (let s = 0; s < draws.length; s++) {
    const t = [0, 0, 0, 0];
    for (let i = 0; i < parts.length; i++) { const p = parts[Math.floor(random() * parts.length)]; for (let j = 0; j < 4; j++) t[j] += p[j]; }
    draws[s] = value(t[2], t[3]) - value(t[0], t[1]);
  }
  draws.sort((a, b) => a - b);
  const control = value(totals[0], totals[1]), treatment = value(totals[2], totals[3]);
  return { control, treatment, difference: treatment - control, ci95: [percentile(draws, 0.025), percentile(draws, 0.975)], documents: keys.length };
}
// The same bootstrap of a mean over documents of one value each.
export function meanInterval(values) {
  if (!values.length) return null;
  const random = randomGenerator(BOOTSTRAP_SEED), draws = new Array(BOOTSTRAP_RESAMPLES);
  for (let s = 0; s < draws.length; s++) { let t = 0; for (let i = 0; i < values.length; i++) t += values[Math.floor(random() * values.length)]; draws[s] = t / values.length; }
  draws.sort((a, b) => a - b);
  return { mean: sum(values) / values.length, ci95: [percentile(draws, 0.025), percentile(draws, 0.975)], documents: values.length };
}
const above = ci => ci && ci[0] > 0, below = ci => ci && ci[1] < 0;

// One shard's outputs and whether it is admitted.
function shard(root, arm, set, entry, pins) {
  const dir = join(root, `${arm}-${set}`, pad(entry.index));
  const run = json(join(dir, 'run.json')), provenance = json(join(dir, 'provenance.json'));
  const out = { index: entry.index, id: entry.id, record_sha256: entry.record_sha256, dir, run, problems: [] };
  if (!run) { out.problems.push(existsSync(dir) ? 'cut off without run.json' : 'not run'); return out; }
  if (run.exit !== 0) { out.problems.push(`exit ${run.exit}${run.no_frames ? ' (no frames)' : ''}`); return out; }
  const binary = arm.endsWith('candidate') || arm === 'candidate' ? pins.binaries.candidate : pins.binaries.control;
  const bundle = arm === 'control_seed4' ? pins.bundles.seed4 : pins.bundles.final_a;
  const replay = arm.startsWith('replay_');
  const environment = BASE_ENVIRONMENT + (arm === 'control' && set === 'decision' ? ` DRE_TERMINAL_FRAMES=${dir}/frames` : '');
  const expected = { binary_sha256: binary.sha256, source_commit: binary.source_commit, shard_sha256: entry.sha256, record_sha256: entry.record_sha256,
    environment, ...(replay ? {} : { model_sha256: bundle.model_sha256, config_sha256: bundle.config_sha256,
      deadlines_sha256: pins.deadlines.sha256, inventory_sha256: pins.trusted_inventory.sha256 }) };
  for (const [k, v] of Object.entries(expected)) if (provenance?.[k] !== v) out.problems.push(`provenance ${k} ${provenance?.[k]} is not ${v}`);
  if (!replay && !(provenance?.args ?? '').startsWith(`--bundle ${bundle.dir} --output ${dir}/report.json ${FLAGS} --cohort `)
    || !replay && !(provenance?.args ?? '').endsWith(`--trusted-inventory ${pins.trusted_inventory.path} --trusted-inventory-sha256 ${pins.trusted_inventory.sha256} --deadlines ${pins.deadlines.path} --gold-likelihood on --modes proposed --threads 1`))
    out.problems.push('arguments differ from the registered flags');
  if (replay) { out.replay = lines(join(dir, 'replay.jsonl')); return out; }
  const report = json(join(dir, 'report.json')), mode = report?.modes?.proposed_entities, documents = mode?.documents ?? [];
  if (documents.length !== 1 || documents[0].record_sha256 !== entry.record_sha256) out.problems.push('report does not hold exactly the shard\'s document');
  if (report?.model_sha256 !== bundle.model_sha256) out.problems.push('report model sha256 differs');
  if (report?.gold_likelihood !== 'measured') out.problems.push('gold likelihood not measured');
  if ((mode?.failures ?? []).length) out.problems.push('the report lists a failure');
  out.document = documents[0] ?? null;
  out.gold = (mode?.loss_stages?.documents ?? []).find(d => d.id === entry.id)?.gold_likelihood ?? null;
  out.peak_cuda_bytes = report?.memory?.cuda_allocator?.peak_committed_bytes ?? null;
  out.log = lines(join(dir, 'eval.err'));
  return out;
}

function arm(root, name, set, pins, shards) {
  const entries = shards.filter(s => s.set === set);
  const rows = entries.map(e => shard(root, name, set, e, pins));
  const paused = json(join(root, `${name}-${set}`, 'paused.json'));
  const unadmitted = rows.filter(r => r.problems.length);
  return { name, set, rows, paused, finished: entries.length === SIZES[set] && !unadmitted.length,
    problems: [...(entries.length !== SIZES[set] ? [`${entries.length} ${set} shards, not ${SIZES[set]}`] : []),
      ...unadmitted.map(r => `shard ${r.index} (${r.id}): ${r.problems.join('; ')}`)] };
}

// The per-document measures of one admitted extraction shard.
function measures(row, records, trusted) {
  const d = row.document, steps = d.diffusion?.steps ?? [], none = d.diffusion?.missed_without_readout;
  const counts = step => step ? step.counts : [0, 0, none ?? 0];
  const first = counts(steps[0]), last = counts(steps[steps.length - 1]);
  const slots = row.log.filter(l => l.kind === 'terminal_slot');
  const readouts = row.log.filter(l => l.kind === 'extract_readout');
  const lastReadout = readouts.reduce((a, b) => (!a || b.call > a.call ? b : a), null);
  const record = records.get(row.record_sha256);
  const facts = trusted.get(row.record_sha256) ?? (record ? trusted.get(record.line_sha256) : undefined);
  const judge = list => record && facts ? score(list, record.record.entities, facts) : null;
  const pooled = lastReadout ? lastReadout.pooled.filter(p => p[4]) : [], emitted = lastReadout ? lastReadout.pooled.filter(p => p[5]) : [];
  const frameMs = sum(row.log.filter(l => l.kind === 'terminal_frame').map(l => l.milliseconds));
  const profile = Object.fromEntries(PROFILE.map(name => [name, sum(row.log.filter(l => l.kind === 'component_profile' && l.name === name).map(l => l.seconds))]));
  const lastCall = row.gold?.calls?.[row.gold.calls.length - 1] ?? null;
  const targets = new Map((lastCall?.targets ?? []).map(t => [JSON.stringify(t.entity_triple), Number.isFinite(t.rematched?.log_p) ? t.rematched.log_p : null]));
  const summary = l => l ? { facts: l.facts, judged: l.right + l.wrong + l.mixed, right: l.right, wrong: l.wrong, mixed: l.mixed, unmapped: l.unjudged, distinct_gold: l.distinct_gold } : null;
  return { id: d.id, record_sha256: row.record_sha256, first, last, termination: d.diffusion?.termination ?? null,
    deadline: d.diffusion?.termination === 'deadline', no_readout: none != null,
    drawn: slots.filter(s => s.draw?.relation !== NO_RELATION).length, terminal_slots: slots.length,
    pooled_legal: summary(judge(pooled)), emitted: summary(judge(emitted)), trusted: facts != null,
    seconds: d.seconds, frame_seconds: frameMs / 1000, seconds_without_frames: d.seconds - frameMs / 1000,
    calls: d.diffusion?.calls ?? null, slots: steps.length ? steps[steps.length - 1].slots ?? null : null,
    profile_seconds: profile, peak_cuda_bytes: row.peak_cuda_bytes, gpu_minutes: row.run.gpu_minutes,
    gold_targets: lastCall ? lastCall.targets.length : 0, rematched: targets };
}

// Quality of treatment against control over documents admitted in both (both arms finished).
export function quality(control, treatment) {
  const c = new Map(control.map(m => [m.record_sha256, m])), t = new Map(treatment.map(m => [m.record_sha256, m]));
  const keys = [...c.keys()].filter(k => t.has(k));
  const rows = f => new Map(keys.map(k => [k, f(c.get(k), t.get(k))]));
  const f1 = m => [2 * m.last[0], 2 * m.last[0] + m.last[1] + m.last[2]];
  const firstF1 = m => [2 * m.first[0], 2 * m.first[0] + m.first[1] + m.first[2]];
  const common = (a, b) => { const shared = [...a.rematched].filter(([k, v]) => v != null && b.rematched.get(k) != null).map(([k]) => k);
    return [sum(shared.map(k => a.rematched.get(k))), shared.length, sum(shared.map(k => b.rematched.get(k))), shared.length]; };
  const assigned = m => [[...m.rematched.values()].filter(v => v != null).length, m.gold_targets];
  const signature = {
    last_call_f1: paired(rows((a, b) => [...f1(a), ...f1(b)]), false),
    last_call_distinct_right: paired(rows((a, b) => [a.last[0], 0, b.last[0], 0]), true) };
  const guardrails = {
    last_call_rematched_gold_log_p_common_targets: paired(rows(common), false),
    last_call_assigned_gold_fraction: paired(rows((a, b) => [...assigned(a), ...assigned(b)]), false) };
  const sig = Object.values(signature).map(s => s?.ci95), guard = Object.values(guardrails).map(g => g?.ci95);
  const outcome = sig.some(ci => !ci) ? 'NOT_MEASURED' : sig.some(below) ? 'DOWN' : sig.every(above) ? (guard.some(below) ? 'GUARDRAIL_DOWN' : 'BEATS') : 'UNRESOLVED';
  const counts = pick => ({ control: [0, 1, 2].map(i => sum(keys.map(k => pick(c.get(k))[i]))), treatment: [0, 1, 2].map(i => sum(keys.map(k => pick(t.get(k))[i]))) });
  const contributions = keys.map(k => ({ id: c.get(k).id, last_right: [c.get(k).last[0], t.get(k).last[0]], last_wrong: [c.get(k).last[1], t.get(k).last[1]],
    last_missed: [c.get(k).last[2], t.get(k).last[2]], first: [c.get(k).first, t.get(k).first] }))
    .filter(r => r.last_right[0] !== r.last_right[1] || r.last_wrong[0] !== r.last_wrong[1]);
  return { outcome, signature, guardrails, documents: keys.length,
    first_call: { counts: counts(m => m.first), f1: paired(rows((a, b) => [...firstF1(a), ...firstF1(b)]), false),
      distinct_right: paired(rows((a, b) => [a.first[0], 0, b.first[0], 0]), true) },
    last_call: { counts: counts(m => m.last) }, contributions };
}

// Presence on control's frames: the two replays against control's logged terminal law.
export function presence(control, replayControl, replayCandidate) {
  const problems = [], perDocument = [];
  const byIndex = (a) => new Map(a.rows.map(r => [r.index, r]));
  const rc = byIndex(replayControl), rk = byIndex(replayCandidate);
  for (const row of control.rows) {
    if (row.problems.length) { problems.push(`control shard ${row.index} not admitted`); continue; }
    const d = row.document;
    if (d.diffusion?.termination === 'deadline' || d.diffusion?.missed_without_readout != null) { perDocument.push({ id: d.id, excluded: 'deadline or no readout' }); continue; }
    const logged = new Map(row.log.filter(l => l.kind === 'terminal_slot').map(l => [`${l.trajectory}:${l.slot}`, l]));
    const terminal = new Set([...logged.values()].map(l => l.trajectory));
    const framed = row.log.filter(l => l.kind === 'terminal_frame').flatMap(f => f.rows.filter(r => r.terminal && r.slots > 0).map(r => r.trajectory));
    for (const t of terminal) if (framed.filter(x => x === t).length !== 1) problems.push(`${d.id}: trajectory ${t} is in ${framed.filter(x => x === t).length} frames`);
    for (const t of framed) if (!terminal.has(t)) problems.push(`${d.id}: a frame names trajectory ${t}, which logged no terminal slot`);
    const replays = [['control', rc.get(row.index)], ['candidate', rk.get(row.index)]].map(([name, r]) => {
      if (!r || r.problems.length) { problems.push(`${d.id}: ${name} replay not admitted (${r?.problems.join('; ') ?? 'missing'})`); return null; }
      const slots = new Map();
      for (const l of r.replay.filter(l => l.kind === 'replay_slot')) {
        const k = `${l.trajectory}:${l.slot}`;
        if (slots.has(k)) problems.push(`${d.id}: ${name} replay has slot ${k} twice`);
        slots.set(k, l);
      }
      if (slots.size !== logged.size || [...logged.keys()].some(k => !slots.has(k))) problems.push(`${d.id}: ${name} replay slots differ from the logged terminal slots`);
      return slots;
    });
    if (replays.some(r => !r)) continue;
    const [pc, pk] = replays, differences = [];
    for (const [k, l] of logged) {
      const a = pc.get(k), b = pk.get(k);
      if (!a || !b) continue;
      if (Math.abs(a.p_no_relation - l.p_no_relation) > PARITY || Math.abs(a.unit_p_no_relation - l.unit.p_no_relation) > PARITY || a.relation_hidden !== l.hidden[0])
        problems.push(`${d.id}: control replay of slot ${k} differs from the logged law (${a.p_no_relation} vs ${l.p_no_relation}; unit ${a.unit_p_no_relation} vs ${l.unit.p_no_relation})`);
      if (l.hidden[0] && l.unit.p_no_relation < ANSWER) differences.push(a.p_no_relation - b.p_no_relation);
    }
    perDocument.push({ id: d.id, eligible_slots: differences.length, mean_difference: differences.length ? sum(differences) / differences.length : null });
  }
  const values = perDocument.filter(p => p.eligible_slots).map(p => p.mean_difference);
  const interval = problems.length ? null : meanInterval(values);
  const status = problems.length || !interval ? 'NOT_MEASURED' : above(interval.ci95) ? 'SURVIVES' : 'KILLED';
  return { status, interval, problems, per_document: perDocument };
}

// Control on the cohort against H105's per-document numbers.
export function reproduction(controlCohort, h105Documents) {
  const problems = [];
  const h105 = new Map(h105Documents.map(d => [d.record_sha256, d]));
  const close = (a, b) => a === b || (Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= REPRODUCTION * Math.abs(b));
  for (const row of controlCohort.rows) {
    if (row.problems.length) { problems.push(`cohort shard ${row.index} not admitted`); continue; }
    const d = row.document, h = h105.get(row.record_sha256);
    if (!h) { problems.push(`${d.id}: not in H105`); continue; }
    const steps = d.diffusion?.steps ?? [], hs = h.diffusion?.steps ?? [];
    if (!steps.length || !hs.length) { if (steps.length !== hs.length) problems.push(`${d.id}: readout presence differs from H105`); continue; }
    for (const [name, a, b] of [['first', steps[0], hs[0]], ['last', steps[steps.length - 1], hs[hs.length - 1]]]) {
      if (JSON.stringify(a.counts) !== JSON.stringify(b.counts)) problems.push(`${d.id}: ${name}-call counts ${JSON.stringify(a.counts)} vs H105 ${JSON.stringify(b.counts)}`);
      for (const k of ['labelled_log_p_sum', 'rematched_log_p_sum']) if (!close(a[k], b[k])) problems.push(`${d.id}: ${name}-call ${k} ${a[k]} vs H105 ${b[k]}`);
    }
  }
  if (h105.size !== SIZES.cohort) problems.push(`H105 holds ${h105.size} documents`);
  return { status: problems.length ? 'FAILED' : 'REPRODUCED', problems };
}

function totals(ms) {
  const add = f => sum(ms.map(f));
  return { documents: ms.length, first: [0, 1, 2].map(i => add(m => m.first[i])), last: [0, 1, 2].map(i => add(m => m.last[i])),
    deadline: ms.filter(m => m.deadline).length, no_readout: ms.filter(m => m.no_readout).length, drawn: add(m => m.drawn), terminal_slots: add(m => m.terminal_slots),
    pooled_legal: ['facts', 'judged', 'right', 'wrong', 'mixed', 'unmapped', 'distinct_gold'].reduce((o, k) => ({ ...o, [k]: add(m => m.pooled_legal?.[k] ?? 0) }), {}),
    emitted: ['facts', 'judged', 'right', 'wrong', 'mixed', 'unmapped', 'distinct_gold'].reduce((o, k) => ({ ...o, [k]: add(m => m.emitted?.[k] ?? 0) }), {}),
    untrusted_documents: ms.filter(m => !m.trusted).length,
    readout_drops_drawn_facts: ms.filter(m => (m.pooled_legal?.facts ?? 0) > 0 && (m.emitted?.facts ?? 0) === 0).length,
    seconds: add(m => m.seconds), seconds_without_frames: add(m => m.seconds_without_frames), frame_seconds: add(m => m.frame_seconds),
    calls: add(m => m.calls ?? 0), slots: add(m => m.slots ?? 0), gpu_minutes: add(m => m.gpu_minutes ?? 0),
    peak_cuda_bytes: Math.max(0, ...ms.map(m => m.peak_cuda_bytes ?? 0)),
    profile_seconds: Object.fromEntries(PROFILE.map(n => [n, add(m => m.profile_seconds[n])])) };
}

// Cost of treatment against control per document: seconds without frame saving, calls, slots.
function cost(control, treatment) {
  const c = new Map(control.map(m => [m.record_sha256, m])), keys = treatment.map(m => m.record_sha256).filter(k => c.has(k));
  const t = new Map(treatment.map(m => [m.record_sha256, m]));
  const per = f => paired(new Map(keys.map(k => [k, [f(c.get(k)), 0, f(t.get(k)), 0]])), true);
  const scale = r => r && { ...r, control: r.control / r.documents, treatment: r.treatment / r.documents, difference: r.difference / r.documents, ci95: r.ci95.map(x => x / r.documents) };
  return { per_document_mean: { seconds_without_frames: scale(per(m => m.seconds_without_frames)), seconds: scale(per(m => m.seconds)),
    calls: scale(per(m => m.calls ?? 0)), slots: scale(per(m => m.slots ?? 0)),
    circuit_pass_seconds: scale(per(m => m.profile_seconds.extract_call_pass)), content_pass_seconds: scale(per(m => m.profile_seconds.extract_content_pass)) },
    seconds_ratio_of_sums: sum(keys.map(k => t.get(k).seconds_without_frames)) / sum(keys.map(k => c.get(k).seconds_without_frames)),
    circuit_pass_ratio_of_sums: sum(keys.map(k => t.get(k).profile_seconds.extract_call_pass)) / sum(keys.map(k => c.get(k).profile_seconds.extract_call_pass)) };
}

export function tier2({ root, pins, shards, records, trusted, h105Documents }) {
  const arms = {};
  for (const [name, set] of [['control', 'decision'], ['candidate', 'decision'], ['control_seed4', 'decision'], ['control', 'cohort'], ['candidate', 'cohort'],
    ['replay_control', 'decision'], ['replay_candidate', 'decision']]) arms[`${name}-${set}`] = arm(root, name, set, pins, shards);
  const measured = key => arms[key].rows.filter(r => !r.problems.length && r.document).map(r => measures(r, records, trusted));
  const m = Object.fromEntries(['control-decision', 'candidate-decision', 'control_seed4-decision', 'control-cohort', 'candidate-cohort'].map(k => [k, measured(k)]));
  const validity = [];
  for (const k of ['control-decision', 'candidate-decision', 'control-cohort']) if (!arms[k].finished) validity.push(`${k} unfinished: ${arms[k].problems.join(' | ')}`);
  const repro = reproduction(arms['control-cohort'], h105Documents);
  if (repro.status !== 'REPRODUCED') validity.push(`control-cohort does not reproduce H105: ${repro.problems.join(' | ')}`);
  const present = arms['control-decision'].finished ? presence(arms['control-decision'], arms['replay_control-decision'], arms['replay_candidate-decision'])
    : { status: 'NOT_MEASURED', problems: ['control decision arm unfinished'] };
  const both = arms['control-decision'].finished && arms['candidate-decision'].finished;
  const q = both ? quality(m['control-decision'], m['candidate-decision']) : { outcome: 'NOT_MEASURED' };
  const verdict = validity.length ? 'NOT_MEASURED' : present.status;
  const seed4 = arms['control_seed4-decision'].finished && arms['control-decision'].finished
    ? quality(m['control-decision'], m['control_seed4-decision']) : { outcome: 'NOT_MEASURED', problems: arms['control_seed4-decision'].problems, paused: arms['control_seed4-decision'].paused };
  const cohortBoth = arms['control-cohort'].finished && arms['candidate-cohort'].finished;
  return { verdict, quality: q, presence: present, validity, reproduction: repro,
    sensitivity_seed4_minus_20261015: seed4,
    cohort_descriptive: { label: 'descriptive: the 20 report-cohort documents are already seen; nothing is decided on them',
      quality: cohortBoth ? quality(m['control-cohort'], m['candidate-cohort']) : { outcome: 'NOT_MEASURED' },
      totals: { control: totals(m['control-cohort']), candidate: totals(m['candidate-cohort']) } },
    totals: Object.fromEntries(Object.entries(m).map(([k, v]) => [k, totals(v)])),
    cost: both ? cost(m['control-decision'], m['candidate-decision']) : null,
    per_document: Object.fromEntries(Object.entries(m).map(([k, v]) => [k, v.map(({ rematched, ...rest }) => rest)])),
    arms: Object.fromEntries(Object.entries(arms).map(([k, a]) => [k, { finished: a.finished, paused: a.paused, problems: a.problems,
      gpu_minutes: sum(a.rows.map(r => r.run?.gpu_minutes ?? 0)) }])) };
}

// Pinned inputs: hashes checked, then read.
export function load(pins) {
  const pinned = (path, sha256) => { const bytes = readFileSync(path); if (sha(bytes) !== sha256) throw new Error(`${path} differs from its pin`); return bytes; };
  const shards = JSON.parse(pinned(join(pins.shards.dir, 'shards.json'), pins.shards.sha256)).shards;
  const roster = JSON.parse(pinned(join(pins.shards.dir, 'roster.json'), pins.shards.roster_sha256));
  const lineHashes = new Map([...roster.records, ...roster.cohort20].map(r => [r.line_sha256, r.record_sha256]));
  const records = new Map();
  for (const line of pinned(pins.records.path, pins.records.sha256).toString('utf8').split('\n').filter(l => l.trim())) {
    const rust = lineHashes.get(sha(line));
    if (rust) records.set(rust, { line_sha256: sha(line), record: JSON.parse(line) });
  }
  const trusted = new Map(JSON.parse(pinned(pins.trusted_inventory.path, pins.trusted_inventory.sha256)).records.map(r => [r.record_sha256, new Set(r.facts.map(f => f.join('|')))]));
  const h105Documents = pins.h105.reports.flatMap(r => JSON.parse(pinned(r.path, r.sha256)).modes.proposed_entities.documents);
  return { shards, records, trusted, h105Documents };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), value = name => { const i = args.indexOf(name); return i < 0 ? null : args[i + 1]; };
  const [entryPath, root] = args;
  if (!entryPath || !root || value('--tier') !== '2' || !value('--pins')) throw new Error('usage: report.mjs ENTRY OUT_ROOT --tier 2 --pins PINS [--result FILE]');
  const entryBytes = readFileSync(entryPath), pinsBytes = readFileSync(value('--pins'));
  const pins = JSON.parse(pinsBytes);
  const result = { entry: JSON.parse(entryBytes).id, entry_sha256: sha(entryBytes), pins_sha256: sha(pinsBytes), tier: 2, test: 2,
    ...tier2({ root, pins, ...load(pins) }) };
  const text = JSON.stringify(result, null, 1) + '\n';
  if (value('--result')) writeFileSync(value('--result'), text);
  const q = result.quality, line = (name, s) => s ? `${name}: control ${s.control.toFixed(4)} candidate ${s.treatment.toFixed(4)} difference ${s.difference.toFixed(4)} [${s.ci95.map(x => x.toFixed(4)).join(', ')}]` : `${name}: not measured`;
  console.log(`H107 tests[2] candidate 1 against control: ${result.verdict}; presence ${result.presence.status}${result.presence.interval ? ` mean ${result.presence.interval.mean.toFixed(4)} [${result.presence.interval.ci95.map(x => x.toFixed(4)).join(', ')}] over ${result.presence.interval.documents} documents` : ''}; quality ${q.outcome}`);
  for (const [k, s] of Object.entries(q.signature ?? {})) console.log(`  signature ${line(k, s)}`);
  for (const [k, s] of Object.entries(q.guardrails ?? {})) console.log(`  guardrail ${line(k, s)}`);
  for (const p of [...result.validity, ...(result.presence.problems ?? [])]) console.log(`  problem: ${p}`);
}
