#!/usr/bin/env bun
// H083 tier 1: project the cohort's time from the first batch, and say whether tier 2 runs as registered.
// Usage: bun experiments/tools/h083/project.mjs ENTRY TIER1_DIR   (TIER1_DIR/{started.txt,first-batch.json,run.json})
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';

export const LIMIT_MINUTES = 120, DEADLINE_SECONDS = 900;
const PROGRESS = /^ProposedEntities (\d+)\/(\d+) documents, (\d+) s elapsed/;

// The first progress line's elapsed counts from the start of the proposed mode; everything before it
// (bundle load, cohort, relation encoding) is the fixed setup, taken from the process start.
export function project({ started, firstBatch }) {
  if (!firstBatch) return { verdict: 'NOT_MEASURED', reason: 'no batch finished before the tier-1 wrapper timeout' };
  const match = PROGRESS.exec(firstBatch.line);
  if (!match) return { verdict: 'NOT_MEASURED', reason: `unreadable progress line: ${firstBatch.line}` };
  const [done, total, elapsed] = match.slice(1).map(Number);
  const setup = firstBatch.unix - started - elapsed;
  const projectedSeconds = setup + elapsed * total / done;
  const facts = { first_batch_documents: done, documents: total, first_batch_seconds: elapsed, setup_seconds: setup,
    projected_seconds: projectedSeconds, projected_gpu_minutes: projectedSeconds / 60, hang_seconds: Math.ceil(2 * projectedSeconds) };
  // The frozen budget starts with the batch, so a batch at or past it may hold documents ended by the deadline:
  // their time is unknown and the projection is only a lower value.
  if (elapsed >= DEADLINE_SECONDS) return { verdict: 'RE_REGISTER_SMALLER', reason: 'the first batch reached the 900 s per-document budget; the cohort time is unknown', ...facts };
  if (facts.projected_gpu_minutes > LIMIT_MINUTES) return { verdict: 'RE_REGISTER_SMALLER', reason: `projection above ${LIMIT_MINUTES} GPU-minutes`, ...facts };
  return { verdict: 'RUN_TIER_2', reason: `projection within ${LIMIT_MINUTES} GPU-minutes`, ...facts };
}

if (import.meta.main) {
  const [entryPath, dir] = Bun.argv.slice(2);
  if (!entryPath || !dir) throw new Error('usage: project.mjs ENTRY TIER1_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const file = join(dir, 'first-batch.json');
  const firstBatch = (await Bun.file(file).exists()) ? await Bun.file(file).json() : null;
  const started = Number((await Bun.file(join(dir, 'started.txt')).text()).trim());
  console.log(JSON.stringify({ id: entry.id, tier: 1, ...project({ started, firstBatch }), entry_commit: commit, decided_at: new Date().toISOString() }));
}
