#!/usr/bin/env bun
// H105 tier 2 merged D9 validation report: every finished chunk, pooled per document with H100's paired
// document bootstrap (d9Pooled, d9Table). Status:
//   NOT_MEASURED when no chunk finished; when a finished chunk fails a run check other than the readout
//   share (checkpoint, failed batch, gold likelihood measured; the chunk is named); when the merged
//   document ids are not distinct or a record hash is not in the cohort file; when more than a tenth of
//   the measured documents have no readout; or when a chunk ended without a report for another reason.
//   PARTIAL when some chunks finished and the cost or hang rule stopped (or never started) the others: the
//   measured documents are then a cost-selected subset, the unmeasured ones being the long ones.
//   MEASURED otherwise (all 20 documents).
// The result carries the run's provenance.json (command, eval_modes, model.bpk, cohort, inventory, source
// commit), locks.json and GPU minutes; the run's budget-line.json is appended once to
// $DRE_EXPERIMENTS_ROOT/budget.jsonl (the runner root used for this entry).
// Usage: DRE_EXPERIMENTS_ROOT=DIR bun experiments/tools/h105/report.mjs ENTRY OUT_DIR COHORT_JSON
import { join } from 'node:path';
import { appendFileSync, existsSync, readdirSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { validateEntryFile } from '../validate-entry.mjs';
import { COST_STOPS, d9Pooled, d9Table } from '../h100/report.mjs';

const COHORT_SHA256 = '018364de827b5406b626bfbb8c526dd71822ae3a93b2bd86bf3f63258c46797c';
const CHUNKS = 4;
const STOPPED_BY_COST = [...COST_STOPS, 'limit_before_start'];
const read = async (dir, name) => (await Bun.file(join(dir, name)).exists()) ? await Bun.file(join(dir, name)).json() : null;
const gold = async dir => ((await Bun.file(join(dir, 'eval.err')).exists()) ? await Bun.file(join(dir, 'eval.err')).text() : '')
  .split('\n').filter(l => l.startsWith('{') && l.includes('"kind":"gold_measurement"')).map(l => JSON.parse(l));
const load = async (dir, part) => {
  const report = await read(dir, 'report.json'), run = await read(dir, 'run.json');
  return { part, n: report?.cohort?.record_rows ?? null, report, run, projection: null, goldLines: await gold(dir) };
};

if (import.meta.main) {
  const [entryPath, out, cohortPath] = Bun.argv.slice(2);
  if (!entryPath || !out || !cohortPath) throw new Error('usage: report.mjs ENTRY OUT_DIR COHORT_JSON');
  const root = process.env.DRE_EXPERIMENTS_ROOT;
  if (!root) throw new Error('DRE_EXPERIMENTS_ROOT names the budget.jsonl the run is recorded in');
  const { entry, commit } = await validateEntryFile(entryPath);
  const cohortBytes = new Uint8Array(await Bun.file(cohortPath).arrayBuffer());
  if (createHash('sha256').update(cohortBytes).digest('hex') !== COHORT_SHA256) throw new Error('cohort file differs from the registered cohort');
  const cohortHashes = new Set(JSON.parse(new TextDecoder().decode(cohortBytes)).records.map(r => r.line_sha256));
  const names = readdirSync(out).filter(name => /^chunk-\d+$/.test(name)).sort((a, b) => +a.split('-')[1] - +b.split('-')[1]);
  const runStop = await read(out, 'stop.json');
  const runs = [], unfinished = [];
  for (const name of names) {
    const run = await load(join(out, name), name);
    if (run.run?.exit === 0 && !run.run?.stopped && run.report != null) runs.push(run);
    else unfinished.push({ chunk: name, run: run.run, by_cost: STOPPED_BY_COST.includes(run.run?.stopped),
      documents: (await read(join(out, name), 'cohort.json'))?.records?.map(r => r.id) ?? null,
      gold_lines: run.goldLines.map(g => ({ document: g.document, labelled_facts: g.labelled_facts, seconds: g.seconds })) });
  }
  for (let index = names.length + 1; index <= CHUNKS; index++) unfinished.push({ chunk: `chunk-${index}`, run: null, by_cost: runStop != null, documents: null, gold_lines: [] });
  const merged = d9Pooled({ runs });
  const documents = runs.flatMap(r => r.report?.modes?.proposed_entities?.documents ?? []);
  const ids = documents.map(d => d.id), hashes = documents.map(d => d.record_sha256);
  const problems = [];
  if (!runs.length) problems.push('no chunk finished');
  for (const [part, checks] of Object.entries(merged.checks ?? {})) {
    const failed = Object.entries(checks).filter(([name, ok]) => name !== 'at_most_a_tenth_without_readout' && !ok).map(([name]) => name);
    if (failed.length) problems.push(`${part} failed ${failed.join(', ')}`);
  }
  if (new Set(ids).size !== ids.length || new Set(hashes).size !== hashes.length) problems.push('merged document ids or record hashes repeat');
  const foreign = documents.filter(d => !cohortHashes.has(d.record_sha256)).map(d => d.id);
  if (foreign.length) problems.push(`record hashes not in the cohort: ${foreign.join(', ')}`);
  const withoutReadout = merged.without_readout ?? [];
  if (withoutReadout.length * 10 > documents.length) problems.push(`${withoutReadout.length} of ${documents.length} measured documents without a readout (more than a tenth)`);
  const otherFailures = unfinished.filter(u => !u.by_cost).map(u => u.chunk);
  if (otherFailures.length) problems.push(`chunks ended without a report not by the cost or hang rule: ${otherFailures.join(', ')}`);
  const status = problems.length ? 'NOT_MEASURED' : documents.length === cohortHashes.size ? 'MEASURED' : 'PARTIAL';
  merged.status = status;
  const coverage = `${documents.length} of ${cohortHashes.size} documents measured; chunks finished ${runs.length} of ${CHUNKS}; unfinished ${JSON.stringify(unfinished.map(u => ({ chunk: u.chunk, stopped: u.run?.stopped ?? (runStop ? runStop.stopped : null), exit: u.run?.exit ?? null, documents: u.documents })))}`
    + (status === 'PARTIAL' ? '; the measured documents are a cost-selected subset (the unmeasured ones are the long ones), not the cohort' : '')
    + (problems.length ? `; NOT_MEASURED because: ${problems.join('; ')}` : '');
  const budgetLine = await read(out, 'budget-line.json');
  const budgetPath = join(root, 'budget.jsonl');
  if (budgetLine) {
    const text = JSON.stringify(budgetLine);
    if (!(existsSync(budgetPath) && readFileSync(budgetPath, 'utf8').split('\n').includes(text))) appendFileSync(budgetPath, `${text}\n`);
  }
  console.error(d9Table(merged, `D9 validation report, H105 tier 2 merged chunks: ${status}; coverage ${coverage}`));
  console.log(JSON.stringify({ id: entry.id, test_index: 1, tier: 2, verdict: status, status, coverage, problems, merged, unfinished,
    chunk_runs: runs.map(r => ({ part: r.part, run: r.run, documents: r.report?.modes?.proposed_entities?.documents?.map(d => d.id) ?? [] })),
    run: await read(out, 'run.json'), provenance: await read(out, 'provenance.json'), locks: await read(out, 'locks.json'),
    gpu_minutes: budgetLine?.minutes ?? null, budget: { path: budgetPath, line: budgetLine }, run_stop: runStop, entry_commit: commit, decided_at: new Date().toISOString() }));
}
