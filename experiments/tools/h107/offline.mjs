#!/usr/bin/env bun
// H107 tests[0].offline_reading: report-only arithmetic on H106's archived control files. No hypothesis verdict:
// the result is MEASURED (descriptive numbers on documents already seen) or NOT_MEASURED (an input or join check
// failed; no numbers are reported then).
//
// Join: a terminal_slot line is keyed by (canonical document, trajectory, slot). The canonical document is the
//   report's record (source, language, id, record_sha256), joined to the log by id and to the record line by its
//   line sha256. A terminal slot belongs to its own trajectory's stop: the call of that trajectory's first
//   extract_opening line with terminal = true. The stop is joint when every extract_opening line at that call is
//   terminal (H106's rule, experiments/tools/h106/report.mjs `stops`), otherwise off-joint.
// Reading 1, per document, separately on joint and off-joint stops, over terminal slots whose relation field is
//   still hidden at the stop (hidden[0] = true): sum of P_gamma(EMPTY) - P_1(EMPTY), the decoding law's and the
//   same call's temperature-1 law's EMPTY probabilities under the stop's condition. It is the exact expected number
//   of additional non-EMPTY relation draws if that call drew at temperature 1 from the same frame (candidate 2), up
//   to the f32 logging. Beside it: the eligible slot count, sum(1 - P_gamma), sum(1 - P_1), the archived non-EMPTY
//   draws on those slots, and the slots whose relation was already revealed.
// Reading 2, per document: the last extract_readout line's pooled legal facts and emitted facts, scored strictly
//   (H105's accounting, rust/src/eval/diffusion.rs:239-275): a fact's subject and object byte spans map to the entities
//   with that exact mention span (rust/src/eval/modes.rs:320-325); a triple (A, B, predicate) is right when it is a
//   trusted fact of the record; a fact is unjudged when either span maps to no entity, right when it has right
//   triples only, wrong when it has wrong triples only, mixed otherwise. Distinct gold covered = union of right
//   triples.
// Checks (any failure: NOT_MEASURED): input hashes; record line hashes against the 20; the report's documents are
//   those 20; every report document has log lines and the log names no other document; terminal_slot fields and a
//   temperature of 0.1 at f32 precision; no (trajectory, slot) twice; no extract_opening (call, trajectory) twice;
//   every terminal slot's trajectory has a terminal opening; exactly the four trajectories 0-3 stopped; each stopped
//   trajectory's terminal slot count equals its opening's slots + newborns and is positive; an extract_readout line
//   exists; the emitted facts' distinct gold equals the report's last-call right count.
// Usage: bun experiments/tools/h107/offline.mjs --log EVAL_ERR --report REPORT_JSON --records RECORDS_JSONL --trusted TRUSTED_JSON
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { COHORT_HASHES, parseLog, stops } from '../h106/report.mjs';

export const PINS = {
  log: '634ed3e492cc04b435ae18637667e946dfd61ed3bc1ec0f079bed9e566c0b038',
  report: '9b27b5170adcc35db576ba5e6be16b9a854ed5a54ae9db4d55af1aa2dc76fcc5',
  trusted: 'bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1',
  records: COHORT_HASHES,
};
const GAMMA = Math.fround(0.1), TRAJECTORIES = 4, NO_RELATION = 0;
export const sha256 = text => createHash('sha256').update(text).digest('hex');

// Strict judgement of one pooled fact against a record and its trusted facts.
export function judge(fact, entities, trusted) {
  const [subject, predicate, object] = fact;
  const at = span => entities.filter(e => e.mentions.some(m => m.start === span[0] && m.end === span[1])).map(e => e.id);
  const subjects = at(subject), objects = at(object);
  if (!subjects.length || !objects.length) return { judgement: 'unjudged', right: [] };
  const right = [], wrong = [];
  for (const a of subjects) for (const b of objects) (trusted.has(`${a}|${b}|${predicate}`) ? right : wrong).push(`${a}|${b}|${predicate}`);
  return { judgement: right.length && wrong.length ? 'mixed' : right.length ? 'right' : 'wrong', right };
}

export function score(facts, entities, trusted) {
  const counts = { facts: facts.length, right: 0, wrong: 0, mixed: 0, unjudged: 0 }, gold = new Set();
  for (const fact of facts) { const j = judge(fact, entities, trusted); counts[j.judgement]++; for (const t of j.right) gold.add(t); }
  return { ...counts, distinct_gold: gold.size };
}

const emptySide = () => ({ trajectories: 0, terminal_slots: 0, eligible_hidden_relation: 0, revealed_relation: 0,
  expected_additional_positives: 0, expected_positives_gamma: 0, expected_positives_unit: 0, archived_positive_draws: 0 });

// inputs: { logText, reportText, recordLines: [string], trustedText }; pins: as PINS.
export function offlineReading(inputs, pins = PINS) {
  const problems = [];
  if (sha256(inputs.logText) !== pins.log) problems.push('eval.err differs from its pinned sha256');
  if (sha256(inputs.reportText) !== pins.report) problems.push('report.json differs from its pinned sha256');
  if (sha256(inputs.trustedText) !== pins.trusted) problems.push('trusted inventory differs from its pinned sha256');
  if (problems.length) return { status: 'NOT_MEASURED', problems };
  const records = new Map();
  for (const line of inputs.recordLines) {
    const hash = sha256(line);
    if (!pins.records.includes(hash)) { problems.push(`a record line (sha256 ${hash}) is not one of the pinned records`); continue; }
    if (records.has(hash)) { problems.push(`record line ${hash} given twice`); continue; }
    records.set(hash, JSON.parse(line));
  }
  if (records.size !== pins.records.length) problems.push(`${records.size} record lines match the ${pins.records.length} pinned records`);
  const trusted = new Map(JSON.parse(inputs.trustedText).records.map(r => [r.record_sha256, new Set(r.facts.map(f => f.join('|')))]));
  const report = JSON.parse(inputs.reportText), documents = report?.modes?.proposed_entities?.documents ?? [];
  const hashes = documents.map(d => d.record_sha256);
  if (hashes.length !== pins.records.length || new Set(hashes).size !== hashes.length || hashes.some(h => !pins.records.includes(h)))
    problems.push('the report\'s documents are not exactly the pinned records');
  const log = parseLog(inputs.logText);
  for (const id of log.keys()) if (!documents.some(d => d.id === id)) problems.push(`the log names document ${id}, which the report lacks`);
  const rows = [];
  for (const d of documents) {
    const record = records.get(d.record_sha256), facts = trusted.get(d.record_sha256), l = log.get(d.id);
    const where = `${d.id} (${d.record_sha256})`;
    if (!record) { problems.push(`${where}: no record line`); continue; }
    if (record.id !== d.id || record.source !== d.source && d.source !== undefined) problems.push(`${where}: record line names ${record.source}/${record.id}`);
    if (!facts) { problems.push(`${where}: no trusted facts`); continue; }
    if (!l) { problems.push(`${where}: no log lines`); continue; }
    if (!l.readouts.length) { problems.push(`${where}: no extract_readout line`); continue; }
    const seenOpening = new Set();
    for (const o of l.openings) { const k = `${o.call}:${o.trajectory}`; if (seenOpening.has(k)) problems.push(`${where}: extract_opening (call ${o.call}, trajectory ${o.trajectory}) twice`); seenOpening.add(k); }
    const stopped = stops(l.openings);
    const expected = [...Array(TRAJECTORIES).keys()];
    if (stopped.size !== TRAJECTORIES || expected.some(t => !stopped.has(t))) problems.push(`${where}: stopped trajectories ${JSON.stringify([...stopped.keys()])}, not 0-3`);
    const bySlot = new Map();
    for (const s of l.slots) {
      if (!Number.isInteger(s.trajectory) || !Number.isInteger(s.slot) || !Array.isArray(s.hidden) || s.hidden.length !== 5
        || typeof s.p_no_relation !== 'number' || typeof s.unit?.p_no_relation !== 'number' || typeof s.temperature !== 'number' || !s.draw) {
        problems.push(`${where}: a terminal_slot line lacks a required field`); continue;
      }
      if (Math.fround(s.temperature) !== GAMMA) problems.push(`${where}: terminal slot (trajectory ${s.trajectory}, slot ${s.slot}) logs temperature ${s.temperature}`);
      if (!stopped.has(s.trajectory)) { problems.push(`${where}: terminal slot names trajectory ${s.trajectory}, which has no terminal extract_opening`); continue; }
      const key = `${s.trajectory}:${s.slot}`;
      if (bySlot.has(key)) { problems.push(`${where}: terminal slot (trajectory ${s.trajectory}, slot ${s.slot}) logged twice`); continue; }
      bySlot.set(key, s);
    }
    const sides = { joint: emptySide(), off_joint: emptySide() }, trajectories = {};
    for (const [trajectory, stop] of stopped) {
      const slots = [...bySlot.values()].filter(s => s.trajectory === trajectory);
      if (!slots.length) problems.push(`${where}: stopped trajectory ${trajectory} has no terminal slots`);
      if (slots.length !== stop.slots) problems.push(`${where}: trajectory ${trajectory} logs ${slots.length} terminal slots against ${stop.slots} at its stop`);
      const side = sides[stop.joint ? 'joint' : 'off_joint'];
      side.trajectories++; side.terminal_slots += slots.length;
      trajectories[trajectory] = { stop_call: stop.call, joint: stop.joint, terminal_slots: slots.length };
      for (const s of slots) {
        if (!s.hidden[0]) { side.revealed_relation++; continue; }
        side.eligible_hidden_relation++;
        side.expected_additional_positives += s.p_no_relation - s.unit.p_no_relation;
        side.expected_positives_gamma += 1 - s.p_no_relation;
        side.expected_positives_unit += 1 - s.unit.p_no_relation;
        if (s.draw.relation !== NO_RELATION) side.archived_positive_draws++;
      }
    }
    const last = l.readouts.reduce((a, b) => (b.call > a.call ? b : a));
    const pooled = last.pooled.filter(p => p[4]), emitted = last.pooled.filter(p => p[5]);
    const steps = d.diffusion?.steps ?? [], reportLast = steps.length ? steps[steps.length - 1].counts : null;
    const emittedScore = score(emitted, record.entities, facts);
    if (!reportLast || emittedScore.distinct_gold !== reportLast[0]) problems.push(`${where}: emitted distinct gold ${emittedScore.distinct_gold} differs from the report's last-call right count ${reportLast?.[0]}`);
    rows.push({ document: d.id, record_sha256: d.record_sha256, trusted_facts: facts.size, readout_call: last.call, trajectories,
      joint: sides.joint, off_joint: sides.off_joint,
      expected_additional_positives: sides.joint.expected_additional_positives + sides.off_joint.expected_additional_positives,
      pooled_legal: score(pooled, record.entities, facts), emitted: emittedScore, report_last_counts: reportLast });
  }
  if (problems.length) return { status: 'NOT_MEASURED', problems };
  const total = key => rows.reduce((s, r) => s + key(r), 0);
  const side = name => Object.fromEntries(Object.keys(emptySide()).map(k => [k, total(r => r[name][k])]));
  return { status: 'MEASURED', label: 'descriptive: H106 control, documents already seen; no hypothesis verdict', documents: rows,
    totals: { joint: side('joint'), off_joint: side('off_joint'), expected_additional_positives: total(r => r.expected_additional_positives),
      pooled_legal_facts: total(r => r.pooled_legal.facts), pooled_legal_distinct_gold: total(r => r.pooled_legal.distinct_gold),
      emitted_facts: total(r => r.emitted.facts), emitted_distinct_gold: total(r => r.emitted.distinct_gold) } };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), arg = name => { const i = args.indexOf(name); if (i < 0 || !args[i + 1]) throw new Error(`usage: offline.mjs --log EVAL_ERR --report REPORT_JSON --records RECORDS_JSONL --trusted TRUSTED_JSON (missing ${name})`); return args[i + 1]; };
  const text = path => readFileSync(path, 'utf8');
  const result = offlineReading({ logText: text(arg('--log')), reportText: text(arg('--report')),
    recordLines: text(arg('--records')).split('\n').filter(line => line.trim()), trustedText: text(arg('--trusted')) });
  console.log(JSON.stringify(result, null, 1));
  if (result.status !== 'MEASURED') process.exitCode = 1;
}
