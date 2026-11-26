#!/usr/bin/env bun
// H101 merged D9 validation report: H100's first three documents (tier 2 run) and every finished H101
// chunk, pooled per document with H100's paired document bootstrap (d9Pooled, d9Table); chunks that did
// not finish are listed with their stop, and the coverage is stated as documents measured of 20.
// Usage: bun experiments/tools/h101/report.mjs ENTRY H100_FIRST3_DIR H101_OUT_DIR
import { join } from 'node:path';
import { readdirSync } from 'node:fs';
import { validateEntryFile } from '../validate-entry.mjs';
import { d9Pooled, d9Table } from '../h100/report.mjs';

const read = async (dir, name) => (await Bun.file(join(dir, name)).exists()) ? await Bun.file(join(dir, name)).json() : null;
const gold = async dir => ((await Bun.file(join(dir, 'eval.err')).exists()) ? await Bun.file(join(dir, 'eval.err')).text() : '')
  .split('\n').filter(l => l.startsWith('{') && l.includes('"kind":"gold_measurement"')).map(l => JSON.parse(l));
const load = async (dir, part) => {
  const report = await read(dir, 'report.json'), run = await read(dir, 'run.json');
  return { part, n: report?.cohort?.record_rows ?? null, report, run, projection: null, goldLines: await gold(dir) };
};

if (import.meta.main) {
  const [entryPath, first3, out] = Bun.argv.slice(2);
  if (!entryPath || !first3 || !out) throw new Error('usage: report.mjs ENTRY H100_FIRST3_DIR H101_OUT_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const chunks = readdirSync(out).filter(name => /^chunk-\d+$/.test(name)).sort((a, b) => +a.split('-')[1] - +b.split('-')[1]);
  const runs = [await load(first3, 'h100-first3')];
  const unfinished = [];
  for (const name of chunks) {
    const run = await load(join(out, name), name);
    const finished = run.run?.exit === 0 && !run.run?.stopped && run.report != null;
    if (finished) runs.push(run);
    else unfinished.push({ chunk: name, run: run.run, documents_lost: (await read(join(out, name), 'cohort.json'))?.records?.map(r => r.id) ?? null,
      gold_lines: run.goldLines.map(g => ({ document: g.document, labelled_facts: g.labelled_facts, seconds: g.seconds })) });
  }
  const merged = d9Pooled({ runs });
  const measured = merged.documents ?? 0;
  const coverage = `${measured} of 20 documents measured; chunks finished ${runs.length - 1} of ${chunks.length}; unfinished ${JSON.stringify(unfinished.map(u => ({ chunk: u.chunk, stopped: u.run?.stopped ?? null, exit: u.run?.exit ?? null, documents: u.documents_lost })))}`;
  console.error(d9Table(merged, `D9 validation report, merged (H100 first three + H101 chunks): coverage ${coverage}`));
  console.log(JSON.stringify({ id: entry.id, coverage, merged, unfinished, chunk_runs: runs.map(r => ({ part: r.part, run: r.run, documents: r.report?.modes?.proposed_entities?.documents?.map(d => d.id) ?? [] })),
    run: await read(out, 'run.json'), entry_commit: commit, decided_at: new Date().toISOString() }));
}
