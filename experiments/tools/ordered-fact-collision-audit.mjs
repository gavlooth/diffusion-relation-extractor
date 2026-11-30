#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { keyed, parseLog } from './h106/report.mjs';

const logPath = '/home/christos/dre-scratch/experiments/slot-born-opbench/h110/look/control/eval.err';
const reportPath = '/home/christos/dre-scratch/experiments/slot-born-opbench/h110/look/control/report.json';
const expected = new Map([
  [logPath, '98a402737c16e0dc8591486dcabe654257d9e81c12142e42edce9885de4f8660'],
  [reportPath, 'c8760cb8f8ee14970c7cd57ffe77f69a759d6a43c3bf628d9eebb2d8d13b5013'],
]);
const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
const [entryPath, testIndex, reportsDir] = process.argv.slice(2);
if (!entryPath || testIndex !== '0' || !reportsDir) throw new Error('usage: ordered-fact-collision-audit.mjs ENTRY TEST REPORTS_DIR');

const [logBytes, reportBytes] = await Promise.all([readFile(logPath), readFile(reportPath)]);
for (const [path, bytes] of [[logPath, logBytes], [reportPath, reportBytes]]) {
  if (hash(bytes) !== expected.get(path)) throw new Error(`Pinned input changed: ${path}`);
}
const report = JSON.parse(reportBytes);
if (report.bundle !== '/home/christos/dre-scratch/experiments/slot-born-opbench/h096/run/final-A'
    || report.model_sha256 !== 'ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381'
    || report.evaluator_sha256 !== '2cd4a2887d85d8c9a2dae4e8ecabe6d6a244f96b05eab3938d1717725f1e5969') {
  throw new Error('Pinned H110 checkpoint or evaluator identity changed');
}
const cohort = report.cohort?.manifest?.records ?? [];
const documents = cohort.map(({ id }) => id);
if (report.cohort?.manifest_sha256 !== '401e999a3804fd44dd5c25856d7b940f1455b8b41a8476174cce979daf35aaca'
    || documents.join('\0') !== ['Tartu', 'Carey Business School', 'Ocean Waves (film)', 'Siberia Governorate', 'Glandularia'].join('\0')) {
  throw new Error('H110 control report has an unexpected pinned cohort');
}
const scored = report.modes?.proposed_entities?.by_language?.en?.counts;
if (!scored || !['tp', 'fp', 'fn_'].every((field) => Number.isFinite(scored[field]))) {
  throw new Error('Pinned report lacks scored TP/FP/FN counts');
}

const parsed = parseLog(logBytes.toString('utf8'));
if (parsed.size !== documents.length || documents.some((name) => !parsed.has(name))) {
  throw new Error('Terminal events do not join to the exact pinned document roster');
}

const perDraw = [];
const perDocument = new Map();
let terminalSlots = 0;
for (const [document, log] of parsed) {
  const validation = keyed(log);
  if (validation.problems.length || validation.count_mismatches.length) {
    throw new Error(`Invalid terminal-slot/opening join in ${document}: ${JSON.stringify(validation)}`);
  }
  const openingsByTrajectory = new Set(log.openings.map((opening) => opening.trajectory));
  const trajectoryFacts = new Map();
  const seenSlots = new Set();
  for (const event of log.slots) {
    if (!Number.isSafeInteger(event.trajectory) || !openingsByTrajectory.has(event.trajectory)
        || !Number.isSafeInteger(event.slot)) throw new Error(`Terminal slot lacks an unambiguous opening key in ${document}`);
    const slotKey = `${event.trajectory}:${event.slot}`;
    if (seenSlots.has(slotKey)) throw new Error(`Duplicate terminal slot key in ${document}: ${slotKey}`);
    seenSlots.add(slotKey);
    terminalSlots++;
    if (!trajectoryFacts.has(event.trajectory)) trajectoryFacts.set(event.trajectory, []);
    const draw = event.draw;
    if (!draw || !Number.isSafeInteger(draw.relation)) throw new Error('Malformed terminal draw');
    if (draw.relation !== 0) trajectoryFacts.get(event.trajectory).push(JSON.stringify([draw.relation, draw.subject, draw.object]));
  }
  const docFacts = new Map();
  for (const [trajectory, facts] of trajectoryFacts) {
    const distinct = new Set(facts);
    perDraw.push({ document, trajectory, positive_slots: facts.length, distinct_facts: distinct.size,
      duplicate_slots: facts.length - distinct.size });
    docFacts.set(trajectory, distinct);
  }
  if (!trajectoryFacts.size) throw new Error(`No terminal trajectories for ${document}`);
  perDocument.set(document, docFacts);
}
const crossDraw = [];
for (const [document, trajectories] of perDocument) {
  const appearances = new Map();
  for (const [trajectory, facts] of trajectories) for (const fact of facts) {
    if (!appearances.has(fact)) appearances.set(fact, new Set());
    appearances.get(fact).add(trajectory);
  }
  crossDraw.push({ document, facts_in_multiple_draws: [...appearances.values()].filter((ids) => ids.size > 1).length });
}
const withinDrawDuplicates = perDraw.reduce((sum, draw) => sum + draw.duplicate_slots, 0);
const positiveTerminalSlots = perDraw.reduce((sum, draw) => sum + draw.positive_slots, 0);
const distinctTerminalFacts = perDraw.reduce((sum, draw) => sum + draw.distinct_facts, 0);
const result = {
  verdict: withinDrawDuplicates > 0 ? 'SURVIVES' : 'KILLED',
  id: 'H121-ordered-law-within-draw-collisions',
  test_index: 0,
  evidence: {
    terminal_slots: terminalSlots,
    per_draw: perDraw,
    within_draw: { positive_slots: positiveTerminalSlots, distinct_facts: distinctTerminalFacts,
      duplicate_slot_excess: withinDrawDuplicates },
    cross_draw_agreement: crossDraw,
    scored_output_counts: { tp: scored.tp, fp: scored.fp, fn: scored.fn_ },
    interpretation: 'Duplicate-slot excess is terminal count overshoot; scored FP and FN are separate output diagnostics. No recall gain is inferred; cross-draw agreement is not a collision.',
    inputs: Object.fromEntries([...expected].map(([path, sha256]) => [path, { sha256 }])),
  },
};
await mkdir(reportsDir, { recursive: true });
await writeFile(join(reportsDir, 'result.json'), `${JSON.stringify(result, null, 2)}\n`);
console.log(JSON.stringify(result));
