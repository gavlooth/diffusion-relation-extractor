#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import { keyed } from './h106/report.mjs';
import { spanKey, terminalSlotMatchesBlock } from './ordered-fact-collision-joins.mjs';

const paths = {
  log: '/home/christos/dre-scratch/experiments/slot-born-opbench/h110/look/control/eval.err',
  report: '/home/christos/dre-scratch/experiments/slot-born-opbench/h110/look/control/report.json',
  run: '/home/christos/dre-scratch/experiments/slot-born-opbench/h110/look/control/run.json',
  config: '/home/christos/dre-scratch/experiments/slot-born-opbench/h096/run/final-A/config.json',
  source: '/home/christos/data/dre/relations/prepared/redocred/en/validation.jsonl',
};
const pins = {
  log: '98a402737c16e0dc8591486dcabe654257d9e81c12142e42edce9885de4f8660',
  report: 'c8760cb8f8ee14970c7cd57ffe77f69a759d6a43c3bf628d9eebb2d8d13b5013',
  run: '2b187916c817e380df39c6ac5072f6557206e8f5c87a84ad9d7ed6dc49550ccd',
  config: '1c6a728898feb63e1ef8a36936a34bb8b9e64e3597b83b87fa8a3da0d7406d9c',
  source: '226982f6ee908615c67703727d391fec55248f8093ca87808f1cc97e1980412d',
};
const identity = {
  bundle: '/home/christos/dre-scratch/experiments/slot-born-opbench/h096/run/final-A',
  model_sha256: 'ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381',
  evaluator_sha256: '2cd4a2887d85d8c9a2dae4e8ecabe6d6a244f96b05eab3938d1717725f1e5969',
  cohort_sha256: '401e999a3804fd44dd5c25856d7b940f1455b8b41a8476174cce979daf35aaca',
  documents: ['Tartu', 'Carey Business School', 'Ocean Waves (film)', 'Siberia Governorate', 'Glandularia'],
  trajectories: [0, 1, 2, 3],
};
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const fail = (message) => { throw new Error(message); };
const [entryPath, testIndex, reportsDir] = process.argv.slice(2);
if (!entryPath || testIndex !== '0' || !reportsDir) fail('usage: ordered-fact-collision-audit.mjs ENTRY TEST REPORTS_DIR');

const entryBytes = await readFile(entryPath);
const entry = JSON.parse(entryBytes);
if (entry.id !== 'H121-ordered-law-within-draw-collisions'
    || !['registered', 'approved'].includes(entry.status)
    || entry.review?.status !== 'approved' || entry.tests?.[0]?.tier !== 1
    || entry.tests?.[0]?.command !== 'bun experiments/tools/ordered-fact-collision-audit.mjs ENTRY TEST REPORTS_DIR') {
  fail('The supplied entry is not the approved H121 registration for test zero');
}
const inputBytes = await Promise.all(Object.entries(paths).map(async ([key, path]) => [key, await readFile(path)]));
const bytes = Object.fromEntries(inputBytes);
for (const [key, expected] of Object.entries(pins)) {
  if (sha(bytes[key]) !== expected) fail(`Pinned input changed: ${paths[key]}`);
}
for (const [field, key] of [['control_log_sha256', 'log'], ['control_report_sha256', 'report'],
  ['control_run_sha256', 'run'], ['config_sha256', 'config'], ['source_sha256', 'source']]) {
  if (entry.source?.[field] !== pins[key]) fail(`Registration does not pin ${field}`);
}
if (entry.source?.model_sha256 !== identity.model_sha256 || entry.source?.evaluator_sha256 !== identity.evaluator_sha256
    || entry.source?.cohort_sha256 !== identity.cohort_sha256
    || JSON.stringify(entry.source?.trajectory_indices) !== JSON.stringify(identity.trajectories)) {
  fail('Registration identity pins do not match the audit');
}

const report = JSON.parse(bytes.report);
const run = JSON.parse(bytes.run);
const config = JSON.parse(bytes.config);
if (run.exit !== 0 || run.timed_out !== false
    || report.bundle !== identity.bundle || report.model_sha256 !== identity.model_sha256
    || report.evaluator_sha256 !== identity.evaluator_sha256
    || report.cohort?.manifest_sha256 !== identity.cohort_sha256) {
  fail('Pinned run, checkpoint, evaluator, or cohort identity is invalid');
}
const labels = config.ontology?.labels;
if (!Array.isArray(labels) || labels[0] !== 'NO_RELATION' || labels.length < 2) {
  fail('Pinned checkpoint ontology does not define EMPTY at relation index zero');
}
if (report.cohort.manifest?.source_file !== paths.source
    || report.cohort.manifest?.source_sha256 !== pins.source) {
  fail('Report manifest does not bind the exact pinned source file');
}
const manifestRecords = report.cohort?.manifest?.records ?? [];
const cohortRecords = report.cohort?.records ?? [];
if (manifestRecords.map(({ id }) => id).join('\0') !== identity.documents.join('\0')
    || cohortRecords.map(({ id }) => id).join('\0') !== identity.documents.join('\0')) {
  fail('Pinned report has an unexpected five-document roster');
}
const sourceRecords = new Map();
for (const line of bytes.source.toString('utf8').split('\n')) {
  if (!line) continue;
  const record = JSON.parse(line);
  if (identity.documents.includes(record.id)) {
    if (sourceRecords.has(record.id) || typeof record.text !== 'string'
        || typeof record.source !== 'string' || typeof record.language !== 'string') {
      fail(`Ambiguous or malformed source record ${record.id}`);
    }
    sourceRecords.set(record.id, {
      text_bytes: Buffer.byteLength(record.text, 'utf8'),
      source: record.source,
      language: record.language,
      line_sha256: sha(Buffer.from(line, 'utf8')),
    });
  }
}
if (sourceRecords.size !== identity.documents.length) fail('Pinned source does not contain every cohort document exactly once');
for (let i = 0; i < identity.documents.length; i++) {
  const manifestRecord = manifestRecords[i];
  const cohortRecord = cohortRecords[i];
  const sourceRecord = sourceRecords.get(identity.documents[i]);
  if (manifestRecord.source !== cohortRecord.source || manifestRecord.language !== cohortRecord.language
      || sourceRecord.source !== cohortRecord.source || sourceRecord.language !== cohortRecord.language
      || sourceRecord.line_sha256 !== manifestRecord.line_sha256
      || cohortRecord.line_sha256 !== manifestRecord.line_sha256
      || cohortRecord.record_sha256 !== manifestRecord.line_sha256) {
    fail(`Source, manifest, and canonical cohort identity differ for ${identity.documents[i]}`);
  }
}

const modes = report.modes?.proposed_entities;
const reportDocuments = modes?.documents;
if (!Array.isArray(reportDocuments) || reportDocuments.length !== identity.documents.length) {
  fail('Pinned report lacks exactly five per-document scored records');
}
const scoredByDocument = new Map();
for (let i = 0; i < identity.documents.length; i++) {
  const expectedDoc = cohortRecords[i];
  const scoredDoc = reportDocuments[i];
  if (scoredDoc.id !== expectedDoc.id || scoredDoc.source !== expectedDoc.source
      || scoredDoc.language !== expectedDoc.language || scoredDoc.record_sha256 !== expectedDoc.record_sha256) {
    fail(`Scored document identity mismatch at ${expectedDoc.id}`);
  }
  const counts = scoredDoc.counts;
  if (!counts || !['tp', 'fp', 'fn_'].every((field) => Number.isSafeInteger(counts[field]) && counts[field] >= 0)) {
    fail(`Invalid per-document TP/FP/FN counts for ${expectedDoc.id}`);
  }
  scoredByDocument.set(expectedDoc.id, counts);
}

for (const field of ['tp', 'fp', 'fn_']) {
  const sum = [...scoredByDocument.values()].reduce((total, counts) => total + counts[field], 0);
  if (sum !== modes.overall?.counts?.[field]) fail(`Per-document ${field} counts do not reconcile to the report aggregate`);
}

// H110 emits one extraction's opening and terminal events immediately before each readout.
// Preserve that block boundary rather than inferring document identity from terminal_slot.row.
const blocksByDocument = new Map();
let pending = [];
for (const [lineIndex, line] of bytes.log.toString('utf8').split('\n').entries()) {
  if (!line) continue;
  if (!line.startsWith('{')) {
    if (/^ProposedEntities \d+\/5 documents, \d+ s elapsed, about \d+ s remaining$/.test(line)) continue;
    const summaryPrefix = 'proposed_entities: ';
    if (line.startsWith(summaryPrefix)) {
      let summary;
      try { summary = JSON.parse(line.slice(summaryPrefix.length)); } catch { fail(`Malformed final report summary at line ${lineIndex + 1}`); }
      if (!summary || Array.isArray(summary)
          || !['f1', 'tp', 'fp', 'fn', 'precision', 'recall'].every((field) => summary[field])) {
        fail(`Invalid final report summary at line ${lineIndex + 1}`);
      }
      continue;
    }
    fail(`Unexpected non-JSON log line at ${lineIndex + 1}`);
  }
  let event;
  try { event = JSON.parse(line); } catch { fail(`Malformed JSON event at line ${lineIndex + 1}`); }
  if (event.kind === 'terminal_slot' || event.kind === 'extract_opening') {
    pending.push(event);
  } else if (event.kind === 'extract_readout') {
    if (!identity.documents.includes(event.document)) fail(`Readout outside the pinned cohort at line ${lineIndex + 1}`);
    if (!blocksByDocument.has(event.document)) blocksByDocument.set(event.document, []);
    blocksByDocument.get(event.document).push({
      readout: event,
      slots: pending.filter((item) => item.kind === 'terminal_slot'),
      openings: pending.filter((item) => item.kind === 'extract_opening'),
    });
    pending = [];
  }
}
if (pending.length) fail('Unconsumed terminal/opening events remain after the final readout');
if (blocksByDocument.size !== identity.documents.length
    || identity.documents.some((document) => !blocksByDocument.has(document))) {
  fail('Log readouts do not cover the exact pinned document roster');
}


const perDraw = [];
const crossDraw = [];
let terminalSlots = 0;
let incompletePositiveSlots = 0;
let malformedPositiveSpanSlots = 0;
let positiveTerminalSlots = 0;
let distinctTerminalFacts = 0;
const positiveSlotClassesByDocument = {};
for (const document of identity.documents) {
  const blocks = blocksByDocument.get(document);
  if (blocks.length === 0) fail(`No readout block for ${document}`);
  const openings = blocks.flatMap((block) => block.openings);
  const slots = blocks.flatMap((block) => block.slots);
  const readoutCalls = new Set();
  for (const block of blocks) {
    const call = block.readout.call;
    if (!Number.isSafeInteger(call) || call < 0 || readoutCalls.has(call)) {
      fail(`Invalid or repeated readout call in ${document}`);
    }
    readoutCalls.add(call);
  }
  for (const block of blocks) {
    for (const opening of block.openings) {
      if (!Number.isSafeInteger(opening.call) || opening.call < 0
          || opening.call !== block.readout.call
          || !identity.trajectories.includes(opening.trajectory)
          || !Number.isSafeInteger(opening.slots) || opening.slots < 0
          || !Number.isSafeInteger(opening.newborns) || opening.newborns < 0
          || typeof opening.terminal !== 'boolean') {
        fail(`Malformed opening identity or count in ${document}`);
      }
    }
  }
  const keyedResult = keyed({ openings, slots });
  if (keyedResult.problems.length || keyedResult.count_mismatches.length) {
    fail(`Terminal-slot/opening join failed for ${document}: ${JSON.stringify(keyedResult)}`);
  }
  const terminalOpenings = openings.filter((opening) => opening.terminal === true);
  const terminalTrajectories = new Set(terminalOpenings.map((opening) => opening.trajectory));
  const terminalByTrajectory = new Map(terminalOpenings.map((opening) => [opening.trajectory, opening]));
  if (terminalOpenings.length !== terminalTrajectories.size
      || terminalTrajectories.size !== keyedResult.stopped.size
      || [...terminalTrajectories].sort((a, b) => a - b).join(',') !== identity.trajectories.join(',')) {
    fail(`Terminal trajectory roster or stop call is absent or ambiguous for ${document}`);
  }
  for (const block of blocks) {
    for (const event of block.slots) {
      const opening = terminalByTrajectory.get(event.trajectory);
      if (!Number.isSafeInteger(event.trajectory) || !Number.isSafeInteger(event.slot) || event.slot < 0
          || !opening || !terminalSlotMatchesBlock(block, opening, event)) {
        fail(`Terminal slot is not grouped with its terminal opening in ${document}`);
      }
    }
  }
  const factsByTrajectory = new Map(identity.trajectories.map((trajectory) => [trajectory, []]));
  const seenSlots = new Set();
  let documentIncompletePositiveSlots = 0;
  let documentMalformedPositiveSpanSlots = 0;
  for (const event of slots) {
    if (!Number.isSafeInteger(event.trajectory) || !Number.isSafeInteger(event.slot) || event.slot < 0
        || !terminalTrajectories.has(event.trajectory)) fail(`Terminal slot lacks a terminal trajectory key in ${document}`);
    const slotKey = `${event.trajectory}:${event.slot}`;
    if (seenSlots.has(slotKey)) fail(`Duplicate terminal slot key ${slotKey} in ${document}`);
    seenSlots.add(slotKey);
    terminalSlots++;
    if (!factsByTrajectory.has(event.trajectory)) factsByTrajectory.set(event.trajectory, []);
    const draw = event.draw;
    if (!draw || !Number.isSafeInteger(draw.relation) || draw.relation < 0 || draw.relation >= labels.length) {
      fail(`Relation ID outside the pinned ontology in ${document}`);
    }
    if (draw.relation === 0) continue;
    const textBytes = sourceRecords.get(document).text_bytes;
    const subject = spanKey(draw.subject, textBytes);
    const object = spanKey(draw.object, textBytes);
    if (subject === undefined || object === undefined) {
      malformedPositiveSpanSlots++;
      documentMalformedPositiveSpanSlots++;
      continue;
    }
    if (subject === null || object === null) {
      incompletePositiveSlots++;
      documentIncompletePositiveSlots++;
      continue;
    }
    factsByTrajectory.get(event.trajectory).push(JSON.stringify([
      draw.relation, subject[0], subject[1], object[0], object[1],
    ]));
  }
  const appearances = new Map();
  for (const [trajectory, facts] of factsByTrajectory) {
    const distinct = new Set(facts);
    const duplicateSlots = facts.length - distinct.size;
    perDraw.push({ document, trajectory, complete_positive_fact_slots: facts.length,
      distinct_span_facts: distinct.size, duplicate_slots: duplicateSlots });
    positiveTerminalSlots += facts.length;
    distinctTerminalFacts += distinct.size;
    for (const fact of distinct) {
      if (!appearances.has(fact)) appearances.set(fact, new Set());
      appearances.get(fact).add(trajectory);
    }
  }
  positiveSlotClassesByDocument[document] = {
    complete_positive_fact_slots: [...factsByTrajectory.values()].reduce((sum, facts) => sum + facts.length, 0),
    incomplete_positive_relation_slots: documentIncompletePositiveSlots,
    malformed_positive_span_slots: documentMalformedPositiveSpanSlots,
  };
  crossDraw.push({ document, facts_in_multiple_draws: [...appearances.values()].filter((ids) => ids.size > 1).length });
}
const positiveSlotClassTotals = Object.values(positiveSlotClassesByDocument).reduce((totals, row) => ({
  complete: totals.complete + row.complete_positive_fact_slots,
  incomplete: totals.incomplete + row.incomplete_positive_relation_slots,
  malformed: totals.malformed + row.malformed_positive_span_slots,
}), { complete: 0, incomplete: 0, malformed: 0 });
if (positiveSlotClassTotals.complete !== positiveTerminalSlots
    || positiveSlotClassTotals.incomplete !== incompletePositiveSlots
    || positiveSlotClassTotals.malformed !== malformedPositiveSpanSlots) {
  fail('Per-document positive-slot classes do not reconcile to their aggregate totals');
}

const withinDrawDuplicates = perDraw.reduce((sum, draw) => sum + draw.duplicate_slots, 0);
const scoredCounts = Object.fromEntries(identity.documents.map((document) => {
  const counts = scoredByDocument.get(document);
  const signedCountError = counts.fp - counts.fn_;
  return [document, {
    tp: counts.tp, fp: counts.fp, fn: counts.fn_,
    scored_positive_outputs: counts.tp + counts.fp,
    labelled_gold: counts.tp + counts.fn_,
    signed_count_error: signedCountError,
    positive_count_overshoot: Math.max(0, signedCountError),
  }];
}));
const repoRoot = dirname(dirname(dirname(entryPath)));
const sourceRevision = {
  head: execFileSync('git', ['-C', repoRoot, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
  entry_commit: execFileSync('git', ['-C', repoRoot, 'log', '-1', '--format=%H', '--', relative(repoRoot, entryPath)],
    { encoding: 'utf8' }).trim(),
  audit_sha256: sha(await readFile(new URL(import.meta.url))),
  terminal_parser_sha256: sha(await readFile(new URL('./h106/report.mjs', import.meta.url))),
};
const result = {
  verdict: withinDrawDuplicates > 0 ? 'SURVIVES' : 'KILLED',
  id: entry.id,
  test_index: 0,
  registration_sha256: sha(entryBytes),
  source_revision: sourceRevision,
  evidence: {
    terminal_slots: terminalSlots,
    complete_positive_fact_slots: positiveTerminalSlots,
    incomplete_positive_relation_slots: incompletePositiveSlots,
    malformed_positive_span_slots: malformedPositiveSpanSlots,
    positive_slot_classes_by_document: positiveSlotClassesByDocument,
    distinct_span_facts_summed_within_draws: distinctTerminalFacts,
    duplicate_slot_excess_within_draws: withinDrawDuplicates,
    per_draw: perDraw,
    cross_draw_agreement: crossDraw,
    scored_output_counts_by_document: scoredCounts,
    interpretation: 'Duplicate-slot excess is complete positive fact slots minus distinct complete span-keyed facts within each draw; incomplete and malformed positive slots are separate, and this is not gold-relative count error. TP/FP/FN and signed count error describe separately scored selected outputs, not a terminal gold-candidate inventory. No recall gain is inferred.',
    inputs: Object.fromEntries(Object.entries(pins).map(([key, value]) => [paths[key], { sha256: value }])),
    checkpoint: { bundle: identity.bundle, model_sha256: identity.model_sha256 },
  },
};
await mkdir(reportsDir, { recursive: true });
await writeFile(join(reportsDir, 'result.json'), `${JSON.stringify(result, null, 2)}\n`);
console.log(JSON.stringify(result));
