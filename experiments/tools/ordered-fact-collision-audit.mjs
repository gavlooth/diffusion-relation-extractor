#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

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
const cohort = report.cohort?.manifest?.records ?? [];
const documents = cohort.map(({ id }) => id);
if (documents.join('\0') !== ['Tartu', 'Carey Business School', 'Ocean Waves (film)', 'Siberia Governorate', 'Glandularia'].join('\0')) {
  throw new Error('H110 control report has an unexpected five-document cohort');
}
const scored = report.modes?.proposed_entities?.by_language?.en?.counts;
if (!scored || !['tp', 'fp', 'fn_'].every((field) => Number.isFinite(scored[field]))) {
  throw new Error('Pinned report lacks scored TP/FP/FN counts');
}

const byDraw = new Map();
let activeDocument = null;
let terminalSlots = 0;
for (const line of logBytes.toString('utf8').split('\n')) {
  if (!line) continue;
  let event;
  try { event = JSON.parse(line); } catch { continue; }
  if (event.document) activeDocument = event.document;
  if (event.kind !== 'terminal_slot') continue;
  if (!activeDocument || !documents.includes(activeDocument)) throw new Error('Terminal slot without a pinned document identity');
  terminalSlots++;
  const draw = event.draw;
  if (!draw || !Number.isSafeInteger(draw.relation)) throw new Error('Malformed terminal draw');
  if (draw.relation === 0) continue;
  const fact = JSON.stringify([draw.relation, draw.subject, draw.object]);
  const groupKey = JSON.stringify([activeDocument, event.trajectory]);
  if (!byDraw.has(groupKey)) byDraw.set(groupKey, { document: activeDocument, trajectory: event.trajectory, facts: [] });
  byDraw.get(groupKey).facts.push(fact);
}
if (!terminalSlots || byDraw.size === 0) throw new Error('Pinned log has no positive terminal facts');

const perDraw = [...byDraw.values()].map(({ document, trajectory, facts }) => ({
  document, trajectory, positive_slots: facts.length, distinct_facts: new Set(facts).size,
  duplicate_slots: facts.length - new Set(facts).size,
}));
const perDocument = new Map();
for (const item of perDraw) {
  if (!perDocument.has(item.document)) perDocument.set(item.document, new Map());
  const trajectoryFacts = perDocument.get(item.document);
  const group = byDraw.get(JSON.stringify([item.document, item.trajectory]));
  trajectoryFacts.set(item.trajectory, new Set(group.facts));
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
const result = {
  verdict: withinDrawDuplicates > 0 ? 'SURVIVES' : 'KILLED',
  id: 'H121-ordered-law-within-draw-collisions',
  test_index: 0,
  evidence: {
    terminal_slots: terminalSlots,
    per_draw: perDraw,
    total_within_draw_duplicate_slots: withinDrawDuplicates,
    cross_draw_agreement: crossDraw,
    scored_output_counts: { tp: scored.tp, fp: scored.fp, fn: scored.fn_ },
    interpretation: 'Selected-output FP/FN counts are separate from terminal-draw duplicate excess. No recall gain is inferred; cross-draw agreement is not a collision.',
    inputs: Object.fromEntries([...expected].map(([path, sha256]) => [path, { sha256 }])),
  },
};
await mkdir(reportsDir, { recursive: true });
await writeFile(join(reportsDir, 'result.json'), `${JSON.stringify(result, null, 2)}\n`);
console.log(JSON.stringify(result));
